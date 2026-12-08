#pragma once

#include "qwen4_hc_cuda.hpp"

#include <array>
#include <memory>
#include <cstdint>
#include <span>
#include <vector>

namespace sm120 {

struct Qwen4QsaTreePrefixView;
struct Qwen4QsaTreeCommitView;

#ifdef SM120_F007_QSA_TRACE
struct Qwen4QsaTrace;
#endif

class Qwen4CudaQsaCache {
    struct Storage;
    struct OwnedStorage;
    std::unique_ptr<Storage> storage_;

public:
    struct Shape {
        size_t capacity, heads, kv_heads, head_dim, index_heads, index_dim;
        size_t block_size, block_budget, split_width;

        bool operator==(const Shape&) const noexcept = default;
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
    void synchronize_checked();
    class OwnedTreeSuffix {
        friend class Qwen4CudaQsaCache;
        std::shared_ptr<OwnedStorage> storage_;
    public:
        // The borrowed view stays valid while this suffix is alive. For a pooled
        // suffix, finish_gated requires an event joining all consumers before release.
        Qwen4DeviceActivation gated() const;
        void finish_gated(Qwen4DeviceActivation consumer) const;
        // Only valid after the consumer stream has been drained on an error path.
        void cancel_gated_after_sync() const noexcept;
        bool matches(size_t prefix, std::span<const int> parents) const noexcept;
        explicit operator bool() const noexcept { return bool(storage_); }
    };
    OwnedTreeSuffix tree_forward_owned(size_t prefix, std::span<const int> parents,
                                       std::span<const size_t> positions,
                                       std::span<const Qwen4DeviceActivation> projections);
    void validate_tree_owned(const OwnedTreeSuffix& suffix, size_t prefix, std::span<const int> parents, std::span<const size_t> path) const;
    void commit_tree_owned(const OwnedTreeSuffix& suffix, std::span<const size_t> path);
    struct TreeHostResult {
        std::vector<float> gated, raw_index;
        std::vector<uint16_t> keys, values, pools;
        std::vector<unsigned> selected_blocks;
        size_t selected_stride = 0;
        OwnedTreeSuffix owned;
    };
    TreeHostResult tree_forward_host(size_t prefix, std::span<const int> parents,
                                    std::span<const size_t> positions,
                                    std::span<const std::vector<float>> projections);
    TreeHostResult tree_forward_device(size_t prefix, std::span<const int> parents,
                                      std::span<const size_t> positions,
                                      std::span<const Qwen4DeviceActivation> projections);
    TreeHostResult tree_forward_impl(size_t prefix, std::span<const int> parents,
                                    std::span<const size_t> positions,
                                    std::span<const std::vector<float>> host,
                                    std::span<const Qwen4DeviceActivation> device,
                                    OwnedTreeSuffix* owned = nullptr);
    void commit_tree_host(size_t prefix, std::span<const int> parents,
                          std::span<const size_t> path, const TreeHostResult& suffix);
    Qwen4QsaTreePrefixView tree_prefix_view(size_t prefix);
    // End a read-only loan by joining its final consumer onto the cache stream.
    // A caller which does not commit must call this even after invalidation.
    void finish_tree_read(Qwen4QsaTreePrefixView view, void* consumer_ready);
    void invalidate_tree_views() noexcept;
    // Copies only the selected ancestry beyond prefix. On error the caller's
    // logical cursor must remain at prefix; no committed prefix row is written.
    void commit_tree(size_t prefix, std::span<const int> parents,
                     std::span<const size_t> path, Qwen4QsaTreeCommitView suffix);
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

// Non-owning device views. The producer owns the storage until the cache has
// finished consuming it; ready is an event recorded on the producer device.
struct Qwen4QsaTreePrefixView {
    const void* keys = nullptr;
    const void* values = nullptr;
    const void* pools = nullptr;
    const float* raw_index = nullptr;
    size_t prefix = 0;
    uint64_t epoch = 0;
    const void* owner = nullptr;
    int device = -1;
    void* ready = nullptr;
    Qwen4CudaQsaCache::Shape shape{};
    size_t rotary_pairs = 0;
    float rms_epsilon = 0;
    uint64_t version = 0; // cache mutation generation, independent of read loans
};
struct Qwen4QsaTreeCommitView {
    const void* keys = nullptr;       // BF16 [kv_width][nodes]
    const void* values = nullptr;     // FP16 [nodes][kv_width]
    const void* pools = nullptr;      // FP16 [nodes][index_dim], closing slots
    const float* raw_index = nullptr; // FP32 [nodes][index_dim]
    const int* invalid = nullptr;     // int [nodes]
    size_t nodes = 0, prefix = 0;
    uint64_t epoch = 0;
    const void* owner = nullptr;
    int device = -1;
    void* ready = nullptr;
    std::array<int, 8> parents{}; // topology used to prepare the suffix
};

} // namespace sm120
