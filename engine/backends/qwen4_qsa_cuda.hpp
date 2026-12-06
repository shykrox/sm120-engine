#pragma once

#include <memory>
#include <span>
#include <vector>

namespace sm120 {

class Qwen4CudaQsaCache {
    struct Storage;
    std::unique_ptr<Storage> storage_;

public:
    struct Shape {
        size_t capacity, heads, kv_heads, head_dim, index_heads, index_dim;
        size_t block_size, block_budget, split_width;
    };

    Qwen4CudaQsaCache(int device, Shape shape);
    ~Qwen4CudaQsaCache();

    // The host cursor determines which cached positions are visible. A replay
    // overwrites the tentative token and any completed pool at that position.
    std::vector<float> attend(size_t position, std::span<const float> query,
                              std::span<const float> key, std::span<const float> value,
                              std::span<const float> index_query, std::span<const float> new_pool,
                              std::vector<size_t>* selected, std::vector<float>* scores);
};

} // namespace sm120
