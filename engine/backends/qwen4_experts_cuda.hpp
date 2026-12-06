#pragma once

#include "../moe/qwen4_experts.hpp"

#include <memory>

namespace sm120 {

// Reuses one projection's CUDA buffers for the routed matrices of a session.
class Qwen4CudaExperts final : public Qwen4Nvfp4Projection {
    struct Storage;
    std::unique_ptr<Storage> storage_;

public:
    Qwen4CudaExperts(const Qwen4Weights& pack, int device);
    ~Qwen4CudaExperts() override;

    std::vector<float> project(const Qwen4Nvfp4Matrix& matrix,
                               std::span<const float> input) override;
};

} // namespace sm120
