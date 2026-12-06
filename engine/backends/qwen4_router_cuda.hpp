#pragma once

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace sm120 {

struct Qwen4RouteResult {
    std::vector<float> logits;
    std::vector<size_t> expert_ids;
    std::vector<float> expert_weights;
    float shared_logit;
    float shared_weight;
};

class Qwen4RouteProjector {
public:
    virtual ~Qwen4RouteProjector() = default;
    virtual Qwen4RouteResult forward(std::span<const float> input) const = 0;
};

class Qwen4CudaRouter final : public Qwen4RouteProjector {
    struct Storage;
    std::unique_ptr<Storage> weights_;

public:
    Qwen4CudaRouter(int device, size_t experts, size_t hidden, size_t count,
                    std::span<const unsigned char> weights, std::span<const unsigned char> shared);
    ~Qwen4CudaRouter() override;
    Qwen4RouteResult forward(std::span<const float> input) const override;
};

} // namespace sm120
