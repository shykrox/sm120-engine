#pragma once

#include "qwen4_hc_cuda.hpp"
#include "qwen4_device_snapshot.hpp"
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace sm120 {

// Maintains one sequence's FP32 delta state on a selected CUDA device.
class Qwen4CudaGdn {
    struct Storage;
    std::unique_ptr<Storage> storage_;

public:
#ifdef SM120_F015_LAYER_GRAPH
    void capture_join(void* root) ;
#endif
    Qwen4CudaGdn(int device, size_t key_heads, size_t value_heads, size_t key_width, size_t value_width);
    ~Qwen4CudaGdn();
    Qwen4DeviceSnapshotPtr checkpoint_device() const;
    void restore_device(const Qwen4DeviceSnapshotPtr& snapshot);
    std::vector<float> checkpoint() const;
    void restore(std::span<const float> state);
    std::vector<float> step(std::span<const float> q, std::span<const float> k, std::span<const float> v,
                            std::span<const float> alpha, std::span<const float> beta, float scale);
    // Each operand and the returned output are contiguous in chronological token order.
    std::vector<float> step_chunk(size_t tokens, std::span<const float> q, std::span<const float> k,
                                  std::span<const float> v, std::span<const float> alpha,
                                  std::span<const float> beta, float scale);

    void prepare_output(std::span<const float> norm, float epsilon);
    // Inputs and outputs are borrowed. Keep inputs valid until the returned
    // event and finish reading outputs before the corresponding buffer is reused.
    Qwen4DeviceActivation step_device(Qwen4DeviceActivation q, Qwen4DeviceActivation k,
                                      Qwen4DeviceActivation v, Qwen4DeviceActivation alpha,
                                      Qwen4DeviceActivation beta, float scale);
    Qwen4DeviceActivation gate_device(Qwen4DeviceActivation recurrent, Qwen4DeviceActivation z);
    // Order future recurrence/gate work after an asynchronous downstream reader.
    void wait_for_consumer(Qwen4DeviceActivation consumer);
    void synchronize() noexcept;
    void synchronize_checked();
    const float* tree_norm(int device) const;
};
} // namespace sm120
