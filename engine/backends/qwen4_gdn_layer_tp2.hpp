#pragma once
#include "qwen4_device_snapshot.hpp"
#include "qwen4_gdn_cuda.hpp"
#include "qwen4_gdn_prepare_cuda.hpp"
#include "qwen4_gdn_tp2_config.hpp"
#include "qwen4_gdn_tp2_layout.hpp"
#include "qwen4_hc_cuda.hpp"
#include "../model_formats/qwen4_weights.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace sm120 {

class Qwen4CudaGdnLayerTp2;

// Persistent shared workspace for multi-layer resident GDN TP2 (F024C).
// Owns one CUDA stream per physical GPU rank (GPU 0 and GPU 1), reusable
// per-rank scratch buffers for both owner directions (GPU 0 -> GPU 1 and
// GPU 1 -> GPU 0), and cross-layer ordering / failure recovery state.
class Qwen4CudaGdnTp2Workspace {
    struct Storage;
    std::unique_ptr<Storage> state_;
    friend class Qwen4CudaGdnLayerTp2;

public:
    Qwen4CudaGdnTp2Workspace(size_t hidden, size_t key_heads, size_t value_heads,
                             size_t dk, size_t dv, size_t taps);
    ~Qwen4CudaGdnTp2Workspace();

    Qwen4CudaGdnTp2Workspace(const Qwen4CudaGdnTp2Workspace&) = delete;
    Qwen4CudaGdnTp2Workspace& operator=(const Qwen4CudaGdnTp2Workspace&) = delete;

    // Non-throwing probe for bidirectional GPU0 <-> GPU1 P2P capability.
    static bool p2p_available() noexcept;

    bool failed() const noexcept;
    uint64_t generation() const noexcept;
    void synchronize() noexcept;

    // Coordinated multi-layer recovery sequence:
    //   1. begin_recovery() drains and atomically rebuilds fresh streams/events/scratch.
    //   2. Each TP2 layer calls restore_during_recovery(...).
    //   3. finish_recovery() synchronizes both ranks and clears the failed state.
    void begin_recovery();
    void finish_recovery();
};

// Low-overhead experimental resident GDN TP2 layer owner (F024B2 / F024C).
// Uses one persistent CUDA stream per physical GPU rank (shared across layers
// via Qwen4CudaGdnTp2Workspace), push-based P2P transfers in either owner GPU
// direction (owner_device 0 or 1), zero local D2D staging copies, exact BF16
// gated-half transport, and coalesced tiled recurrence while preserving
// bit-for-bit parity with the historical single-GPU path.
//
// Opt-in sublayer CUDA graph capture (SM120_F024C_GDN_TP2_GRAPH=1 or
// SM120_F024B2_GRAPH=1) is strictly experimental, disabled by default, and
// kept separate from graph-level SM120_F015_LAYER_GRAPH / use_cuda_layer0_graph().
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

    // F024C multi-layer / dual-owner constructor. Physical rank 0 always holds
    // the left head/row shard on GPU 0; physical rank 1 holds the right shard
    // on GPU 1. `owner_device` (0 or 1) selects which GPU provides input and
    // receives the assembled output.
    Qwen4CudaGdnLayerTp2(Qwen4Weights& pack, size_t layer_index, int owner_device,
                         size_t hidden, size_t key_heads, size_t value_heads,
                         size_t dk, size_t dv, size_t taps, float epsilon,
                         std::span<const float> convolution, std::span<const float> a_log,
                         std::span<const float> bias, std::span<const float> norm,
                         std::shared_ptr<Qwen4CudaGdnTp2Workspace> shared_workspace = nullptr);

    // Backward-compatible F024B2 layer-0 / GPU0-owner constructor.
    Qwen4CudaGdnLayerTp2(Qwen4Weights& pack, size_t hidden, size_t key_heads, size_t value_heads,
                         size_t dk, size_t dv, size_t taps, float epsilon,
                         std::span<const float> convolution, std::span<const float> a_log,
                         std::span<const float> bias, std::span<const float> norm);
    ~Qwen4CudaGdnLayerTp2();

    Qwen4DeviceActivation step(Qwen4DeviceActivation x, float scale);

    // Standalone single-layer recovery (rebuilds workspace and restores state).
    // The graph validates checkpoint owner/revision before calling this method.
    void recover(const std::array<Qwen4DeviceSnapshotPtr, 2>& recurrent,
                 const std::array<Qwen4DeviceSnapshotPtr, 2>& convolution,
                 const std::array<std::vector<float>, 2>& host_recurrent,
                 const std::array<std::vector<float>, 2>& host_convolution);

    // Coordinated multi-layer recovery onto a shared workspace after
    // workspace->begin_recovery() and before workspace->finish_recovery().
    void restore_during_recovery(const std::array<Qwen4DeviceSnapshotPtr, 2>& recurrent,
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
    size_t layer_index() const noexcept;
    int owner_device() const noexcept;
    size_t key_width() const noexcept;
    size_t value_width() const noexcept;
    size_t convolution_size() const noexcept;
    bool experimental_graph_enabled() const noexcept;
    const std::shared_ptr<Qwen4CudaGdnTp2Workspace>& workspace() const noexcept;

    RankRecurrenceHandle rank_recurrence(size_t rank) const;
    RankPrepareHandle rank_prepare(size_t rank) const;

    void wait_for_consumer(Qwen4DeviceActivation consumer);
    void synchronize() noexcept;
};

} // namespace sm120
