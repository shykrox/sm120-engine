#pragma once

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
    Qwen4CudaGdn(int device, size_t key_heads, size_t value_heads, size_t key_width, size_t value_width);
    ~Qwen4CudaGdn();
    std::vector<float> checkpoint() const;
    void restore(std::span<const float> state);
    std::vector<float> step(std::span<const float> q, std::span<const float> k, std::span<const float> v,
                            std::span<const float> alpha, std::span<const float> beta, float scale);
};
} // namespace sm120
