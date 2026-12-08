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
struct Qwen4GdnTp2DeviceCheckpoint {
    std::shared_ptr<const unsigned char> owner;
    std::array<Qwen4DeviceSnapshotPtr, 2> rank;
};

// A primitive for a pair of existing per-head recurrence kernels, not a
// complete TP2 layer. Each rank owns half of the keys and value heads. Calls
// submit work to both CUDA streams without a host synchronization. The caller
// owns projection sharding, output reduction, and transactional recovery.
class Qwen4CudaGdnTp2 {
    friend class Qwen4CudaGdnLayerTp2;
    std::array<int, 2> device_;
    size_t keys_, rows_, heads_, state_size_;
    bool prepared_ = false, poisoned_ = false, unusable_ = false;
    const std::shared_ptr<const unsigned char> identity_ = std::make_shared<const unsigned char>(0);
#ifdef SM120_F013_GDN_INJECT
    int fail_rank_ = -1;
#endif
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
        if (prepared_ || unusable_) throw std::logic_error("GDN TP2 gate cannot be prepared");
        try { for (auto& r : rank_) r->prepare_output(norm, epsilon); }
        catch (...) { unusable_ = true; synchronize(); throw; }
        prepared_ = true;
    }
    Qwen4GdnTp2Output step(const std::array<Qwen4GdnRankInput, 2>& inputs, float scale) {
        if (!prepared_ || unusable_ || poisoned_) throw std::logic_error("GDN TP2 requires a valid checkpoint restore");
        for (size_t r = 0; r < 2; ++r) validate(inputs[r], r);
        Qwen4GdnTp2Output result;
        try {
            for (size_t r = 0; r < 2; ++r) {
                const auto& x = inputs[r];
                result.recurrent[r] = rank_[r]->step_device(x.q, x.k, x.v, x.alpha, x.beta, scale);
                result.gated[r] = rank_[r]->gate_device(result.recurrent[r], x.z);
#ifdef SM120_F013_GDN_INJECT
                if (int(r) == fail_rank_) { fail_rank_ = -1; throw std::runtime_error("injected GDN rank failure"); }
#endif
            }
        } catch (...) {
            // Enqueued work may have updated either state. Drain both streams;
            // the transaction owner must restore its checkpoint before retrying.
            poisoned_ = true;
            synchronize();
            throw;
        }
        return result;
    }
    // Both events are required: they may represent different consumer streams.
    void wait_for_consumers(const std::array<Qwen4DeviceActivation, 2>& recurrent,
                            const std::array<Qwen4DeviceActivation, 2>& gated) {
        if (poisoned_ || unusable_) throw std::logic_error("GDN TP2 is not usable");
        for (size_t r = 0; r < 2; ++r)
            if (recurrent[r].device != device_[r] || !recurrent[r].ready ||
                gated[r].device != device_[r] || !gated[r].ready)
                throw std::invalid_argument("invalid GDN TP2 consumer");
        try { for (size_t r = 0; r < 2; ++r) {
            rank_[r]->wait_for_consumer(recurrent[r]);
            rank_[r]->wait_for_consumer(gated[r]);
        }} catch (...) { poisoned_ = true; synchronize(); throw; }
    }
#ifdef SM120_F013_GDN_INJECT
    void test_fail_after_rank(int rank) { if (rank < 0 || rank > 1) throw std::invalid_argument("rank"); fail_rank_ = rank; }
#endif
    Qwen4GdnTp2Checkpoint checkpoint() const {
        if (poisoned_ || unusable_) throw std::logic_error("GDN TP2 checkpoint unavailable");
        Qwen4GdnTp2Checkpoint result;
        for (size_t r = 0; r < 2; ++r) result.rank[r] = rank_[r]->checkpoint();
        return result;
    }
    // Both rank images own their device storage. A failed or saturated pool
    // returns no partial checkpoint; no recurrent state is modified.
    Qwen4GdnTp2DeviceCheckpoint checkpoint_device() const {
        if (poisoned_ || unusable_) throw std::logic_error("GDN TP2 checkpoint unavailable");
        Qwen4GdnTp2DeviceCheckpoint result{identity_, {}};
        for (size_t r = 0; r < 2; ++r) {
            result.rank[r] = rank_[r]->checkpoint_device();
            if (!result.rank[r]) throw std::runtime_error("GDN TP2 device checkpoint pool exhausted");
        }
        return result;
    }
    // Restores are enqueued on their rank streams. The transaction owner must
    // call synchronize_checked before publishing if asynchronous errors matter.
    void restore_device(const Qwen4GdnTp2DeviceCheckpoint& snapshot) {
        if (snapshot.owner != identity_) throw std::invalid_argument("foreign GDN TP2 checkpoint");
        for (size_t r = 0; r < 2; ++r)
            if (!snapshot.rank[r] || qwen4_snapshot_device(snapshot.rank[r]) != device_[r] ||
                qwen4_snapshot_bytes(snapshot.rank[r]) != state_size_ * sizeof(float))
                throw std::invalid_argument("invalid GDN TP2 device checkpoint");
        if (unusable_) throw std::logic_error("GDN TP2 requires reconstruction");
        try { for (size_t r = 0; r < 2; ++r) rank_[r]->restore_device(snapshot.rank[r]); }
        catch (...) { unusable_ = true; poisoned_ = true; synchronize(); throw; }
        poisoned_ = false;
    }
private:
    // Called only by the layer owner after validating the enclosing graph checkpoint.
    void restore_device_parts(const std::array<Qwen4DeviceSnapshotPtr,2>& images) {
        restore_device(Qwen4GdnTp2DeviceCheckpoint{identity_, images});
    }
public:
    void synchronize_checked() {
        if (unusable_) throw std::logic_error("GDN TP2 requires reconstruction");
        try { for (auto& r : rank_) r->synchronize_checked(); }
        catch (...) { unusable_ = true; poisoned_ = true; synchronize(); throw; }
    }
    void restore(const Qwen4GdnTp2Checkpoint& snapshot) {
        for (const auto& state : snapshot.rank)
            if (state.size() != state_size_) throw std::invalid_argument("invalid GDN TP2 checkpoint");
        if (unusable_) throw std::logic_error("GDN TP2 requires reconstruction");
        try { for (size_t r = 0; r < 2; ++r) rank_[r]->restore(snapshot.rank[r]); }
        catch (...) { unusable_ = true; poisoned_ = true; synchronize(); throw; }
        poisoned_ = false;
    }
    Qwen4CudaGdn& rank(size_t index) { if (index >= 2) throw std::out_of_range("GDN TP2 rank"); return *rank_[index]; }
    void synchronize() noexcept { for (auto& r : rank_) r->synchronize(); }
};
} // namespace sm120
