#pragma once

#include "qwen4_hc_cuda.hpp"

#include <memory>
#include <span>
#include <vector>

namespace sm120 {

#ifdef SM120_F007_QSA_TRACE
struct Qwen4QsaTrace;
#endif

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

    void prepare_device(float epsilon, std::span<const float> frequencies,
                        std::span<const float> query_norm, std::span<const float> key_norm,
                        std::span<const float> index_query_norm, std::span<const float> index_key_norm);
    // Projections are ordered Q, K, V, gate, index key, and (sparse only) index query.
    Qwen4DeviceActivation attend_device(size_t position, std::span<const Qwen4DeviceActivation> projections
#ifdef SM120_F007_QSA_TRACE
                                       , bool capture = false
#endif
    );
#ifdef SM120_F007_QSA_TRACE
    void read_trace(Qwen4QsaTrace& trace) const;
#endif
    void wait_for_consumer(Qwen4DeviceActivation consumer);
    void synchronize() noexcept;
    void read_pending_sum(size_t position, std::span<float> sum);
#ifdef SM120_F019_CACHE_TRACE
    std::vector<unsigned char> read_valid_cache(size_t position) const;
#endif
    // Diagnostic for the last enqueued position. The caller serializes cache reuse.
    void read_selection(size_t position, std::vector<size_t>& selected, std::vector<float>& scores);

    // The host cursor determines which cached positions are visible. A replay
    // overwrites the tentative token and any completed pool at that position.
    std::vector<float> attend(size_t position, std::span<const float> query,
                              std::span<const float> key, std::span<const float> value,
                              std::span<const float> index_query, std::span<const float> new_pool,
                              std::vector<size_t>* selected, std::vector<float>* scores,
                              std::span<const float> raw_index_key = {});
};

} // namespace sm120
