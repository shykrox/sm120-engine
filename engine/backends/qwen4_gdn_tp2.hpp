#pragma once

#include "qwen4_gdn_cuda.hpp"
#include <array>
#include <stdexcept>

namespace sm120 {

// Rank-local, contiguous head ranges. The producer owns all views until the
// returned events complete. Subsequent use must wait for downstream readers.
struct Qwen4GdnRankInput {
    Qwen4DeviceActivation q, k, v, alpha, beta, z;
};
struct Qwen4GdnTp2Output {
    std::array<Qwen4DeviceActivation, 2> recurrent, gated;
};
struct Qwen4GdnTp2Checkpoint {
    std::array<std::vector<float>, 2> rank;
};

// A primitive for a pair of existing per-head recurrence kernels, not a
// complete TP2 layer. Each rank owns half of the keys and value heads. Calls
// submit work to both CUDA streams without a host synchronization. The caller
// owns projection sharding, output reduction, and transactional recovery.
class Qwen4CudaGdnTp2 {
    std::array<int, 2> device_;
    size_t keys_, rows_, heads_, state_size_;
    bool prepared_ = false;
    std::array<std::unique_ptr<Qwen4CudaGdn>, 2> rank_;

    void validate(const Qwen4GdnRankInput& x, size_t rank) const {
        const auto check = [&](Qwen4DeviceActivation v, size_t expected) {
            if (!v.data || !v.ready || v.device != device_[rank] || v.size != expected)
                throw std::invalid_argument("invalid GDN TP2 rank input");
        };
        check(x.q, keys_); check(x.k, keys_); check(x.v, rows_);
        check(x.alpha, heads_); check(x.beta, heads_); check(x.z, rows_);
    }
public:
    Qwen4CudaGdnTp2(std::array<int, 2> device, size_t key_heads, size_t value_heads,
                    size_t key_width, size_t value_width)
        : device_(device), keys_(key_heads / 2 * key_width), rows_(value_heads / 2 * value_width),
          heads_(value_heads / 2), state_size_(rows_ * key_width) {
        if (device[0] < 0 || device[1] < 0 || device[0] == device[1] || !key_heads || !value_heads ||
            key_heads % 2 || value_heads % 2 || value_heads % key_heads || !key_width || !value_width ||
            key_heads > 64 || value_heads > 64 || key_width > 256 || value_width > 256)
            throw std::invalid_argument("unsupported GDN TP2 geometry");
        for (size_t r = 0; r < 2; ++r)
            rank_[r] = std::make_unique<Qwen4CudaGdn>(device_[r], key_heads / 2, value_heads / 2,
                                                      key_width, value_width);
    }
    void prepare_output(std::span<const float> norm, float epsilon) {
        if (prepared_) throw std::logic_error("GDN TP2 gate is already prepared");
        for (auto& r : rank_) r->prepare_output(norm, epsilon);
        prepared_ = true;
    }
    Qwen4GdnTp2Output step(const std::array<Qwen4GdnRankInput, 2>& inputs, float scale) {
        if (!prepared_) throw std::logic_error("GDN TP2 gate is not prepared");
        for (size_t r = 0; r < 2; ++r) validate(inputs[r], r);
        Qwen4GdnTp2Output result;
        try {
            for (size_t r = 0; r < 2; ++r) {
                const auto& x = inputs[r];
                result.recurrent[r] = rank_[r]->step_device(x.q, x.k, x.v, x.alpha, x.beta, scale);
                result.gated[r] = rank_[r]->gate_device(result.recurrent[r], x.z);
            }
        } catch (...) {
            // Enqueued work may have updated either state. Drain both streams;
            // the transaction owner must restore its checkpoint before retrying.
            synchronize();
            throw;
        }
        return result;
    }
    void wait_for_consumers(const std::array<Qwen4DeviceActivation, 2>& views) {
        for (size_t r = 0; r < 2; ++r)
            if (views[r].device != device_[r] || !views[r].ready)
                throw std::invalid_argument("invalid GDN TP2 consumer");
        for (size_t r = 0; r < 2; ++r) rank_[r]->wait_for_consumer(views[r]);
    }
    Qwen4GdnTp2Checkpoint checkpoint() const {
        Qwen4GdnTp2Checkpoint result;
        for (size_t r = 0; r < 2; ++r) result.rank[r] = rank_[r]->checkpoint();
        return result;
    }
    void restore(const Qwen4GdnTp2Checkpoint& snapshot) {
        for (const auto& state : snapshot.rank)
            if (state.size() != state_size_) throw std::invalid_argument("invalid GDN TP2 checkpoint");
        for (size_t r = 0; r < 2; ++r) rank_[r]->restore(snapshot.rank[r]);
    }
    void synchronize() noexcept { for (auto& r : rank_) r->synchronize(); }
};
} // namespace sm120
