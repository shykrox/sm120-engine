#pragma once

#include "qwen4_mtp_stem.hpp"
#include "qwen4_block.hpp"
#include "qwen4_qsa.hpp"
#include "qwen4_head.hpp"
#include "../moe/qwen4_experts.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace sm120 {

// Experimental A16 draft path. The QSA state is independent of the target;
// the caller supplies the target wide residual and the one-position-shifted ID.
class Qwen4MtpDraft {
    Qwen4MtpStem stem_;
    Qwen4Block block_;
    Qwen4Qsa attention_;
    Qwen4Experts experts_;
    Qwen4Head mixer_;
    Qwen4Nvfp4Projection* projection_;
    size_t revision_ = 0;
public:
    struct Checkpoint {
        const Qwen4MtpDraft* owner;
        size_t position;
        size_t revision;
        std::vector<std::byte> attention_state;
    };
    Qwen4MtpDraft(Qwen4Weights& pack, int device = -1, size_t capacity = 0,
                  Qwen4Nvfp4Projection* projection = nullptr)
        : stem_(pack, device), block_(pack, 0, device, true), attention_(pack, 0, device, false, true),
          experts_(pack, 0, true), mixer_(pack, "mtp/hc_head/", false), projection_(projection) {
#ifdef SM120_QWEN4_CUDA
        if (device >= 0) {
            if (!capacity) throw std::invalid_argument("MTP CUDA QSA requires a cache capacity");
            attention_.use_cuda_cache(device, capacity);
        }
#else
        (void)capacity;
#endif
    }
    size_t position() const noexcept { return attention_.size(); }
#if defined(SM120_QWEN4_CUDA) && defined(SM120_F019_CACHE_TRACE)
    std::vector<unsigned char> read_valid_cache() const { return attention_.read_valid_cache(); }
#endif
    Checkpoint checkpoint() {
        const auto state = attention_.transaction_state();
        return {this, position(), revision_, {state.begin(), state.end()}};
    }
private:
    void restore_impl(const Checkpoint& saved, bool invalidate) {
        if (saved.owner != this || saved.revision != revision_ || saved.position > position()) throw std::invalid_argument("invalid MTP checkpoint");
        auto state = attention_.transaction_state();
        if (state.size() != saved.attention_state.size()) throw std::logic_error("MTP state geometry changed");
        std::ranges::copy(saved.attention_state, state.begin());
        attention_.truncate(saved.position);
        if (invalidate) ++revision_;
    }
public:
    void restore(const Checkpoint& saved) { restore_impl(saved, true); }
    void append(std::span<const float> target_wide, uint64_t shifted_token) {
        auto saved = checkpoint();
        try {
            auto wide = stem_.forward(target_wide, shifted_token);
            block_.step_residual(std::move(wide), [&](auto x) { return attention_.forward(x); });
        } catch (...) {
            restore_impl(saved, false);
            throw;
        }
    }
    // Returns the MTP-wide continuation and its head input; the shared target
    // vocabulary matrix is deliberately supplied by the caller.
    std::pair<std::vector<float>, std::vector<float>> forward(std::span<const float> target_wide, uint64_t shifted_token) {
        auto saved = checkpoint();
        try {
            using Clock = std::chrono::steady_clock;
            const bool profiling = std::getenv("SM120_F022B_PROFILE") != nullptr;
            auto t0 = Clock::now();
            auto wide = stem_.forward(target_wide, shifted_token);
            auto t1 = Clock::now();
            double qsa_ms = 0;
            auto trace = block_.step_residual(std::move(wide), [&](auto x) {
                auto q0 = Clock::now();
                auto output = attention_.forward(x);
                qsa_ms += std::chrono::duration<double, std::milli>(Clock::now()-q0).count();
                return output;
            });
            auto t2 = Clock::now();
            const auto moe = experts_.forward(trace.ffn_input, projection_);
            auto t3 = Clock::now();
            auto result = std::move(trace.attention_residual);
            block_.combine(result, trace.ffn_inject, moe.output);
            auto activation = mixer_.collapse(result);
            auto t4 = Clock::now();
            if (profiling) {
                auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b-a).count(); };
                std::fprintf(stderr,"F022BPROFILE stem_ms=%.6f block_ms=%.6f qsa_ms=%.6f moe_ms=%.6f combine_head_ms=%.6f\n",ms(t0,t1),ms(t1,t2),qsa_ms,ms(t2,t3),ms(t3,t4));
            }
            return {std::move(result), std::move(activation)};
        } catch (...) {
            restore_impl(saved, false);
            throw;
        }
    }
};
} // namespace sm120
