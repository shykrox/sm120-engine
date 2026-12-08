#pragma once

#include "qwen4_hc_cuda.hpp"
#include "qwen4_device_snapshot.hpp"
#ifdef SM120_F007_GDN_ALPHA_TRACE
#include "qwen4_gdn_alpha_trace.hpp"
#endif

namespace sm120 {

struct Qwen4GdnResidentPrepareWeights { int device; const float *convolution, *scale, *bias; };
struct Qwen4CudaGdnPrepared {
    Qwen4DeviceActivation q, k, v, alpha, beta;
};

// Keeps the raw, pre-convolution QKV history for one sequence on its CUDA device.
class Qwen4CudaGdnPrepare {
    struct Storage;
    std::unique_ptr<Storage> storage_;

public:
#ifdef SM120_F015_LAYER_GRAPH
    void capture_join(void* root) ;
#endif
    Qwen4CudaGdnPrepare(int device, size_t key_heads, size_t key_dim, size_t value_width,
                        size_t taps, std::span<const float> convolution,
                        std::span<const float> a_log, std::span<const float> dt_bias);
    ~Qwen4CudaGdnPrepare();

    // The five projection views are A, B, Q, K, V in that order. The returned views
    // share one event. The caller must wait for consumers before reusing the inputs
    // or this object, or before destroying any of the associated owners.
    Qwen4CudaGdnPrepared prepare(std::span<const Qwen4DeviceActivation> projections);
#ifdef SM120_F007_GDN_ALPHA_TRACE
    std::vector<Qwen4GdnAlphaTrace> alpha_trace() const;
#endif
    // Order subsequent preparation after a previously enqueued output consumer.
    void wait_for_consumer(Qwen4DeviceActivation consumer);
    // Drain queued preparation work before unwinding a token that failed to enqueue.
    void synchronize() noexcept;
    void synchronize_checked();
    Qwen4GdnResidentPrepareWeights tree_weights() const;

    // Snapshots match the CPU representation: oldest tap first, Q then K then V.
    Qwen4DeviceSnapshotPtr checkpoint_device() const;
    void restore_device(const Qwen4DeviceSnapshotPtr& snapshot);
    std::vector<float> checkpoint() const;
    void restore(std::span<const float> history);
};

} // namespace sm120
