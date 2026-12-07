#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

namespace sm120 {

struct Qwen4QsaTreeQuery { size_t node, block_begin; };

enum class Qwen4QsaTreeSourceKind : size_t { invisible, prefix, node };

struct Qwen4QsaTreeSource {
    Qwen4QsaTreeSourceKind kind;
    size_t index;
};

namespace qwen4_qsa_tree_detail {

inline constexpr size_t block_size = 4;
inline constexpr size_t max_nodes = 32;
// With eight visible tree positions, at most three blocks overlap the suffix.
inline constexpr size_t max_queries = max_nodes * 3;

struct Input {
    size_t prefix, query_count;
    int parents[max_nodes];
    size_t positions[max_nodes];
    Qwen4QsaTreeQuery queries[max_queries];
};

inline Input prepare(size_t prefix, std::span<const int> parents, std::span<const size_t> positions,
                     std::span<const Qwen4QsaTreeQuery> queries) {
    if (parents.empty() || parents.size() > max_nodes || parents.size() != positions.size() ||
        parents.front() != -1 || positions.front() != prefix)
        throw std::invalid_argument("invalid Qwen4 QSA tree root or geometry");
    for (size_t node = 1; node < parents.size(); ++node) {
        const int parent = parents[node];
        if (parent < 0 || static_cast<size_t>(parent) >= node ||
            positions[parent] == std::numeric_limits<size_t>::max() || positions[node] != positions[parent] + 1)
            throw std::invalid_argument("invalid Qwen4 QSA tree parent or position");
    }
    if (queries.empty() || queries.size() > max_queries)
        throw std::invalid_argument("invalid Qwen4 QSA tree query count");
    for (const auto& query : queries)
        if (query.node >= positions.size() || query.block_begin % block_size ||
            query.block_begin > positions[query.node])
            throw std::invalid_argument("invalid Qwen4 QSA tree block query");

    Input input{};
    input.prefix = prefix;
    input.query_count = queries.size();
    std::ranges::copy(parents, input.parents);
    std::ranges::copy(positions, input.positions);
    std::ranges::copy(queries, input.queries);
    return input;
}

__host__ __device__ inline Qwen4QsaTreeSource resolve(const Input& input, Qwen4QsaTreeQuery query,
                                                     size_t offset) {
    using Kind = Qwen4QsaTreeSourceKind;
    if (offset > input.positions[query.node] - query.block_begin) return {Kind::invisible, 0};
    const size_t position = query.block_begin + offset;
    if (position < input.prefix) return {Kind::prefix, position};
    size_t node = query.node;
    while (input.positions[node] > position)
        node = static_cast<size_t>(input.parents[node]);
    return {Kind::node, node};
}

static __global__ void resolve_blocks(const __grid_constant__ Input input, Qwen4QsaTreeSource* output) {
    const size_t index = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t query = index / block_size;
    if (query < input.query_count)
        output[index] = resolve(input, input.queries[query], index % block_size);
}

} // namespace qwen4_qsa_tree_detail

// Parents and positions are host spans. The root is at `prefix` and has parent -1.
// Every other parent precedes its child and is one logical position earlier.
// Output is a device array of queries.size() * 4 entries, in query and key order.
// Prefix indices are logical positions and node indices are physical tree slots.
// Keep the output alive until stream completion. This resolves source identities.
inline void launch_qwen4_qsa_tree_sources(cudaStream_t stream, size_t prefix, std::span<const int> parents,
                                         std::span<const size_t> positions,
                                         std::span<const Qwen4QsaTreeQuery> queries, Qwen4QsaTreeSource* output) {
    using namespace qwen4_qsa_tree_detail;
    if (!output) throw std::invalid_argument("missing Qwen4 QSA tree output");
    const auto input = prepare(prefix, parents, positions, queries);
    constexpr size_t threads = 128;
    const size_t blocks = (input.query_count * block_size + threads - 1) / threads;
    resolve_blocks<<<blocks, threads, 0, stream>>>(input, output);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("launch CUDA QSA tree source resolution: ") + cudaGetErrorString(status));
}

} // namespace sm120
