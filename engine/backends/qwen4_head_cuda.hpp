#pragma once

#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace sm120 {

class Qwen4Head;

struct Qwen4CudaHeadBest {
    size_t id;
    float logit;
};

// GPU vocabulary projection for the CPU HC mixer. The source must outlive the session.
class Qwen4CudaHead {
    struct Storage;
    const Qwen4Head& head_;
    std::unique_ptr<Storage> weights_;

public:
    Qwen4CudaHead(const Qwen4Head& head, int device);
    Qwen4CudaHead(const Qwen4Head& head, int device, size_t first_row, size_t rows);
    ~Qwen4CudaHead();

    std::vector<float> project(std::span<const float> collapsed);
    std::vector<float> forward(std::span<const float> residual);

    void set_public_ids(const std::vector<bool>& global_mask);
    // Returns a global token ID, or nullopt if this shard has no public token.
    std::optional<Qwen4CudaHeadBest> greedy(std::span<const float> collapsed);
};

} // namespace sm120
