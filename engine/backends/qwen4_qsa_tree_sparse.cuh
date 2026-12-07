#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

namespace sm120 {

struct Qwen4QsaTreeSparseInput {
    size_t prefix, index_heads, index_dim, block_budget;
    std::span<const int> parents;
    std::span<const size_t> positions;
    // Device rows. Queries contain prepared (FP16-rounded) values widened to FP32.
    const float* index_queries;  // [nodes, index_heads * index_dim]
    const __half* prefix_pools;   // [prefix / 4, index_dim]
    const __half* node_pools;     // [nodes, index_dim], valid at positions ending a block
};

struct Qwen4QsaTreeSparseWorkspace {
    // Four disjoint device arrays of [nodes, stride] elements.
    float* scores;
    float* sorted_scores;
    unsigned* block_ids;
    unsigned* ranked_ids;
    void* sort_scratch;
    size_t sort_bytes;
};

namespace qwen4_qsa_tree_sparse_detail {

inline constexpr size_t block_size = 4, max_nodes = 8, max_position = (1u << 24) - 1;

struct Layout {
    size_t nodes, prefix_blocks, stride, index_heads, index_dim, budget;
    int parents[max_nodes];
    size_t positions[max_nodes];
};

inline Layout prepare(const Qwen4QsaTreeSparseInput& input) {
    const auto parents = input.parents;
    const auto positions = input.positions;
    if (parents.empty() || parents.size() > max_nodes || positions.size() != parents.size() ||
        parents.front() != -1 || positions.front() != input.prefix || input.prefix > max_position ||
        !input.index_heads || input.index_heads > 16 || !input.index_dim || input.index_dim > 256 ||
        !input.block_budget || input.block_budget > (max_position + 1) / block_size)
        throw std::invalid_argument("invalid Qwen4 QSA tree sparse geometry");
    for (size_t node = 1; node < parents.size(); ++node) {
        const int parent = parents[node];
        if (parent < 0 || static_cast<size_t>(parent) >= node ||
            positions[node] > max_position || positions[node] != positions[parent] + 1)
            throw std::invalid_argument("invalid Qwen4 QSA tree sparse parent or position");
    }
    const size_t stride = (*std::max_element(positions.begin(), positions.end()) + 1) / block_size;
    Layout result{positions.size(), input.prefix / block_size, stride, input.index_heads, input.index_dim,
                  input.block_budget, {}, {}};
    std::ranges::copy(parents, result.parents);
    std::ranges::copy(positions, result.positions);
    return result;
}

inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

static __global__ void score_blocks(const __grid_constant__ Layout layout,
                                    const float* queries, const __half* prefix_pools,
                                    const __half* node_pools, float divisor,
                                    float* scores, unsigned* ids) {
    const size_t node = blockIdx.y, block = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t complete = (layout.positions[node] + 1) / block_size;
    if (complete <= layout.budget || block >= complete)
        return;

    const __half* key;
    if (block < layout.prefix_blocks) {
        key = prefix_pools + block * layout.index_dim;
    } else {
        const size_t closing_position = (block + 1) * block_size - 1;
        size_t closing_node = node;
        while (layout.positions[closing_node] > closing_position)
            closing_node = static_cast<size_t>(layout.parents[closing_node]);
        key = node_pools + closing_node * layout.index_dim;
    }
    const auto* query = queries + node * layout.index_heads * layout.index_dim;
    float score = 0.0f;
    for (size_t head = 0; head < layout.index_heads; ++head) {
        float dot = 0.0f;
        for (size_t dim = 0; dim < layout.index_dim; ++dim)
            dot = __fadd_rn(dot, __fmul_rn(query[head * layout.index_dim + dim], __half2float(key[dim])));
        score = __fadd_rn(score, fmaxf(0.0f, dot));
    }
    scores[node * layout.stride + block] = __fdiv_rn(score, divisor);
    ids[node * layout.stride + block] = static_cast<unsigned>(block);
}

} // namespace qwen4_qsa_tree_sparse_detail

inline size_t qwen4_qsa_tree_sparse_stride(const Qwen4QsaTreeSparseInput& input) {
    return qwen4_qsa_tree_sparse_detail::prepare(input).stride;
}

// Query on the device and stream that will run the selector. The input's
// device pointers can be null for this size query.
inline size_t qwen4_qsa_tree_sparse_sort_bytes(const Qwen4QsaTreeSparseInput& input, cudaStream_t stream) {
    using namespace qwen4_qsa_tree_sparse_detail;
    const auto layout = prepare(input);
    if (layout.stride <= layout.budget)
        return 0;
    size_t key_bytes = 0, pair_bytes = 0;
    check(cub::DeviceRadixSort::SortKeys(nullptr, key_bytes, static_cast<const unsigned*>(nullptr),
                                       static_cast<unsigned*>(nullptr), static_cast<int>(layout.budget),
                                       0, 32, stream), "size Qwen4 QSA tree retained block sort");
    // Complete lengths can vary by row at a four-token boundary. Size for
    // every distinct sparse row length, so the rows can share one workspace.
    size_t sized[max_nodes]{}, sized_count = 0;
    for (size_t node = 0; node < layout.nodes; ++node) {
        const size_t complete = (layout.positions[node] + 1) / block_size;
        if (complete <= layout.budget || std::find(sized, sized + sized_count, complete) != sized + sized_count)
            continue;
        sized[sized_count++] = complete;
        size_t bytes = 0;
        check(cub::DeviceRadixSort::SortPairsDescending(nullptr, bytes, static_cast<const float*>(nullptr),
                  static_cast<float*>(nullptr), static_cast<const unsigned*>(nullptr), static_cast<unsigned*>(nullptr),
                  static_cast<int>(complete), 0, 32, stream), "size Qwen4 QSA tree score sort");
        pair_bytes = std::max(pair_bytes, bytes);
    }
    return std::max(key_bytes, pair_bytes);
}

// A sparse row publishes scores in logical block order and the first `block_budget`
// entries of its block_ids row in ascending logical order. The trailing incomplete
// block is handled by the attention caller. Dense rows leave the workspace untouched.
// All device buffers must stay alive and disjoint until the stream completes.
inline void launch_qwen4_qsa_tree_sparse(cudaStream_t stream, const Qwen4QsaTreeSparseInput& input,
                                        const Qwen4QsaTreeSparseWorkspace& workspace) {
    using namespace qwen4_qsa_tree_sparse_detail;
    const auto layout = prepare(input);
    if (layout.stride <= layout.budget)
        return;
    if (!input.index_queries || (layout.prefix_blocks && !input.prefix_pools) ||
        (layout.stride > layout.prefix_blocks && !input.node_pools) || !workspace.scores ||
        !workspace.sorted_scores || workspace.scores == workspace.sorted_scores || !workspace.block_ids ||
        !workspace.ranked_ids || workspace.block_ids == workspace.ranked_ids ||
        !workspace.sort_scratch || !workspace.sort_bytes)
        throw std::invalid_argument("missing or aliased Qwen4 QSA tree sparse buffers");
    constexpr unsigned threads = 128;
    const dim3 grid(static_cast<unsigned>((layout.stride + threads - 1) / threads),
                    static_cast<unsigned>(layout.nodes));
    score_blocks<<<grid, threads, 0, stream>>>(layout, input.index_queries, input.prefix_pools, input.node_pools,
        std::sqrt(static_cast<float>(layout.index_dim)), workspace.scores, workspace.block_ids);
    check(cudaGetLastError(), "score Qwen4 QSA tree blocks");
    for (size_t node = 0; node < layout.nodes; ++node) {
        const size_t complete = (layout.positions[node] + 1) / block_size;
        if (complete <= layout.budget)
            continue;
        const size_t offset = node * layout.stride;
        size_t bytes = workspace.sort_bytes;
        // CUB's stable descending sort keeps the smaller block ID at a score tie.
        check(cub::DeviceRadixSort::SortPairsDescending(workspace.sort_scratch, bytes,
                  workspace.scores + offset, workspace.sorted_scores + offset, workspace.block_ids + offset,
                  workspace.ranked_ids + offset, static_cast<int>(complete), 0, 32, stream),
              "sort Qwen4 QSA tree sparse scores");
        bytes = workspace.sort_bytes;
        check(cub::DeviceRadixSort::SortKeys(workspace.sort_scratch, bytes,
                  workspace.ranked_ids + offset, workspace.block_ids + offset,
                  static_cast<int>(layout.budget), 0, 32, stream), "sort Qwen4 QSA tree retained blocks");
    }
}

} // namespace sm120
