#pragma once

#include "qwen4_hc_cuda.hpp"
#include "qwen4_qsa_cuda.hpp"
#include "qwen4_qsa_tp2_config.hpp"
#include "../model_formats/qwen4_weights.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace sm120 {

class Qwen4CudaQsaLayerTp2;

// Persistent shared workspace for resident multi-layer QSA TP2 (F024D).
// Owns one non-blocking CUDA stream per physical GPU rank (GPU 0 and GPU 1),
// symmetric per-rank scratch buffers for both owner GPU directions
// (GPU 0 -> GPU 1 and GPU 1 -> GPU 0), CUB radix sort scratch, and
// cross-layer ordering / coordinated failure recovery state.
class Qwen4CudaQsaTp2Workspace {
    struct Storage;
    std::unique_ptr<Storage> state_;
    friend class Qwen4CudaQsaLayerTp2;

public:
    Qwen4CudaQsaTp2Workspace(size_t hidden, Qwen4CudaQsaCache::Shape shape);
    ~Qwen4CudaQsaTp2Workspace();

    Qwen4CudaQsaTp2Workspace(const Qwen4CudaQsaTp2Workspace&) = delete;
    Qwen4CudaQsaTp2Workspace& operator=(const Qwen4CudaQsaTp2Workspace&) = delete;

    // Non-throwing probe for bidirectional GPU0 <-> GPU1 P2P capability.
    static bool p2p_available() noexcept;

    bool failed() const noexcept;
    uint64_t generation() const noexcept;
    void synchronize() noexcept;
    void synchronize_checked();

    // Coordinated multi-layer recovery sequence:
    //   1. begin_recovery() drains and atomically rebuilds fresh streams/events/scratch.
    //   2. Each QSA TP2 layer calls restore_during_recovery().
    //   3. finish_recovery() synchronizes both ranks and clears the failed state.
    void begin_recovery();
    void finish_recovery();
};

// Experimental resident QSA TP2 layer owner (F024D).
// Shards Q, K, V, gate, KV cache, and output Q8 rows 50/50 across GPU 0
// (left heads / left output rows) and GPU 1 (right heads / right output rows)
// with zero full weight replication. Indexer weights, pools, raw index keys,
// block scoring, and CUB radix selection reside solely on `owner_device` (0 or 1),
// pushing only the retained block IDs on sparse positions. Output projection
// exchanges exact BF16-rounded gated halves and computes the exact historical
// full-K Q8 row contraction on each rank, preserving bit-for-bit parity with
// the historical single-GPU QSA path.
class Qwen4CudaQsaLayerTp2 {
    struct Storage;
    std::unique_ptr<Storage> state_;

public:
    Qwen4CudaQsaLayerTp2(Qwen4Weights& pack, size_t layer_index, int owner_device,
                         size_t hidden, Qwen4CudaQsaCache::Shape shape,
                         float epsilon, std::span<const float> frequencies,
                         std::span<const float> query_norm, std::span<const float> key_norm,
                         std::span<const float> index_query_norm,
                         std::span<const float> index_key_norm,
                         std::shared_ptr<Qwen4CudaQsaTp2Workspace> shared_workspace = nullptr);
    ~Qwen4CudaQsaLayerTp2();

    Qwen4DeviceActivation step(size_t position, Qwen4DeviceActivation x);

    // Standalone single-layer recovery (rebuilds workspace and clears layer failure).
    void recover();

    // Coordinated multi-layer recovery onto a shared workspace after
    // workspace->begin_recovery() and before workspace->finish_recovery().
    void restore_during_recovery();

    void read_pending_sum(size_t position, std::span<float> sum) const;
    void read_selection(size_t position, std::vector<size_t>& selected,
                        std::vector<float>& scores) const;
#ifdef SM120_F019_CACHE_TRACE
    std::vector<unsigned char> read_valid_cache(size_t position) const;
#endif

#ifdef SM120_F024A2_INJECT
    // stage: 0 = owner->peer gated BF16 push (default, dense & sparse),
    //        1 = owner->peer input x push,
    //        2 = owner->peer sparse selected block IDs push (sparse positions only),
    //        3 = peer->owner output half push.
    void inject_p2p_error_once(int stage = 0);
#endif

    bool failed() const noexcept;
    size_t layer_index() const noexcept;
    int owner_device() const noexcept;
    const Qwen4CudaQsaCache::Shape& shape() const noexcept;
    const std::shared_ptr<Qwen4CudaQsaTp2Workspace>& workspace() const noexcept;

    void wait_for_consumer(Qwen4DeviceActivation consumer);
    void synchronize() noexcept;
    void synchronize_checked();
};

} // namespace sm120
