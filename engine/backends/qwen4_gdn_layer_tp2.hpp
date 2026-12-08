#pragma once
#include "qwen4_device_snapshot.hpp"
#include "qwen4_gdn_cuda.hpp"
#include "qwen4_gdn_prepare_cuda.hpp"
#include "qwen4_gdn_tp2_layout.hpp"
#include "qwen4_hc_cuda.hpp"
#include "../model_formats/qwen4_weights.hpp"
#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace sm120 {

// Low-overhead experimental layer-zero resident GDN TP2 owner (F024B2).
// Uses one CUDA stream per GPU rank, push-based P2P transfers, zero local D2D
// staging copies, exact BF16 gated-half transport, and coalesced tiled
// recurrence while preserving bit-for-bit parity with the historical GPU0 path.
class Qwen4CudaGdnLayerTp2 {
    struct Storage;
    std::unique_ptr<Storage> state_;

public:
    class RankRecurrenceHandle {
        const Qwen4CudaGdnLayerTp2* owner_;
        size_t rank_;
    public:
        RankRecurrenceHandle(const Qwen4CudaGdnLayerTp2* owner, size_t rank) noexcept
            : owner_(owner), rank_(rank) {}
        std::vector<float> checkpoint() const { return owner_->checkpoint_recurrent(rank_); }
        Qwen4DeviceSnapshotPtr checkpoint_device() const { return owner_->checkpoint_recurrent_device(rank_); }
    };

    class RankPrepareHandle {
        const Qwen4CudaGdnLayerTp2* owner_;
        size_t rank_;
    public:
        RankPrepareHandle(const Qwen4CudaGdnLayerTp2* owner, size_t rank) noexcept
            : owner_(owner), rank_(rank) {}
        std::vector<float> checkpoint() const { return owner_->checkpoint_convolution(rank_); }
        Qwen4DeviceSnapshotPtr checkpoint_device() const { return owner_->checkpoint_convolution_device(rank_); }
    };

    Qwen4CudaGdnLayerTp2(Qwen4Weights& pack, size_t hidden, size_t key_heads, size_t value_heads,
                         size_t dk, size_t dv, size_t taps, float epsilon,
                         std::span<const float> convolution, std::span<const float> a_log,
                         std::span<const float> bias, std::span<const float> norm);
    ~Qwen4CudaGdnLayerTp2();

    Qwen4DeviceActivation step(Qwen4DeviceActivation x, float scale);

    // The graph validates checkpoint owner/revision before calling this method.
    void recover(const std::array<Qwen4DeviceSnapshotPtr, 2>& recurrent,
                 const std::array<Qwen4DeviceSnapshotPtr, 2>& convolution,
                 const std::array<std::vector<float>, 2>& host_recurrent,
                 const std::array<std::vector<float>, 2>& host_convolution);

    Qwen4DeviceSnapshotPtr checkpoint_recurrent_device(size_t rank) const;
    Qwen4DeviceSnapshotPtr checkpoint_convolution_device(size_t rank) const;
    std::vector<float> checkpoint_recurrent(size_t rank) const;
    std::vector<float> checkpoint_convolution(size_t rank) const;

    void restore_recurrent_device(size_t rank, const Qwen4DeviceSnapshotPtr& snapshot);
    void restore_convolution_device(size_t rank, const Qwen4DeviceSnapshotPtr& snapshot);
    void restore_recurrent(size_t rank, std::span<const float> state);
    void restore_convolution(size_t rank, std::span<const float> history);

#ifdef SM120_F024A2_INJECT
    void inject_p2p_error_once();
#endif

    bool failed() const noexcept;
    size_t key_width() const noexcept;
    size_t value_width() const noexcept;

    RankRecurrenceHandle rank_recurrence(size_t rank) const;
    RankPrepareHandle rank_prepare(size_t rank) const;

    void wait_for_consumer(Qwen4DeviceActivation consumer);
    void synchronize() noexcept;
};

} // namespace sm120
