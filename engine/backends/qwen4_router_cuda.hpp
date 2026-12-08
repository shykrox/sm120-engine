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

// All views are local to the submitting GPU and valid until the next routing call.
struct Qwen4DeviceRouteStatus {
    float shared_weight;
    int bad;
};

struct Qwen4DeviceRoute {
    const unsigned* ids;
    const float* weights;
    const Qwen4DeviceRouteStatus* status;
};

class Qwen4CudaRouter final : public Qwen4RouteProjector {
    struct Storage;
    std::unique_ptr<Storage> weights_;

public:
    Qwen4CudaRouter(int device, size_t experts, size_t hidden, size_t count,
                    std::span<const unsigned char> weights, std::span<const unsigned char> shared);
    ~Qwen4CudaRouter() override;
    bool matches(int device, size_t experts, size_t hidden, size_t count) const noexcept;
    Qwen4DeviceRoute enqueue(const float* device_input, void* stream) const;
#ifdef SM120_F016_GROUPED
    void enqueue_batch(const float* device_input, size_t tokens, unsigned* ids, float* weights,
                       Qwen4DeviceRouteStatus* statuses, void* stream) const;
#endif
    Qwen4RouteResult forward(std::span<const float> input) const override;
#ifdef SM120_F024A_ROUTE_TRACE
    void force_test_route(const Qwen4RouteResult* route);
#endif
};

} // namespace sm120
