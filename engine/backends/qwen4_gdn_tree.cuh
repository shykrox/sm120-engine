#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>

namespace sm120 {

struct Qwen4GdnTreeShape {
    size_t key_heads, value_heads, key_width, value_width;
};

struct Qwen4GdnTreeBuffers {
    const float* root_state; // [value_heads * value_width, key_width]
    const float* q;
    const float* k;         // q and k: [nodes, key_heads * key_width]
    const float* v;         // [nodes, value_heads * value_width]
    const float* alpha;
    const float* beta;      // alpha and beta: [nodes, value_heads]
    float* node_states;     // [nodes, value_heads * value_width, key_width]
    float* output;          // [nodes, value_heads * value_width]
};

namespace qwen4_gdn_tree_detail {

inline constexpr size_t max_nodes = 32;
inline constexpr size_t tile_rows = 16;
inline constexpr size_t tile_stride = tile_rows + 1;

struct Edge {
    int node, parent;
};

struct Frontier {
    Edge edges[max_nodes];
};

static __global__ void recurrence_frontier(Qwen4GdnTreeShape shape, Qwen4GdnTreeBuffers buffers,
                                           Frontier frontier, float scale) {
    extern __shared__ float tile[];
    const auto [node, parent] = frontier.edges[blockIdx.z];
    const size_t head = blockIdx.y;
    const size_t local_row = blockIdx.x * tile_rows;
    const size_t row_begin = head * shape.value_width + local_row;
    const size_t active_rows = min(tile_rows, shape.value_width - local_row);
    const size_t rows = shape.value_heads * shape.value_width;
    const size_t state_width = rows * shape.key_width;
    const float* parent_state = parent < 0 ? buffers.root_state : buffers.node_states + parent * state_width;
    const float* parent_tile = parent_state + row_begin * shape.key_width;
    float* node_tile = buffers.node_states + node * state_width + row_begin * shape.key_width;

    for (size_t i = threadIdx.x; i < active_rows * shape.key_width; i += blockDim.x)
        tile[(i % shape.key_width) * tile_stride + i / shape.key_width] = parent_tile[i];
    __syncthreads();

    if (threadIdx.x < active_rows) {
        const size_t heads_per_key = shape.value_heads / shape.key_heads;
        const size_t key = (node * shape.key_heads + head / heads_per_key) * shape.key_width;
        const size_t value = node * rows + row_begin + threadIdx.x;
        const size_t control = node * shape.value_heads + head;
        float* state_row = tile + threadIdx.x;
        const float decay = buffers.alpha[control], beta = buffers.beta[control];

        // Match the single-token CUDA recurrence's FP32 operation and reduction order.
        float correction = 0.0f;
        for (size_t column = 0; column < shape.key_width; ++column)
            correction = __fadd_rn(correction, __fmul_rn(state_row[column * tile_stride], buffers.k[key + column]));
        const float delta = __fmul_rn(beta, __fsub_rn(buffers.v[value], __fmul_rn(decay, correction)));

        float result = 0.0f;
        for (size_t column = 0; column < shape.key_width; ++column) {
            float& element = state_row[column * tile_stride];
            element = __fadd_rn(__fmul_rn(decay, element), __fmul_rn(delta, buffers.k[key + column]));
            result = __fadd_rn(result, __fmul_rn(element, buffers.q[key + column]));
        }
        buffers.output[value] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(scale, result)));
    }
    __syncthreads();

    for (size_t i = threadIdx.x; i < active_rows * shape.key_width; i += blockDim.x)
        node_tile[i] = tile[(i % shape.key_width) * tile_stride + i / shape.key_width];
}

} // namespace qwen4_gdn_tree_detail

// Node 0 consumes the committed state, using parent -1. Every other node must
// name an earlier parent. All device buffers must be disjoint, on the selected
// device, and remain valid until stream completion. Order the stream after
// producing the prepared Q/K/V and controls, and before consuming the outputs.
inline void launch_qwen4_gdn_tree(cudaStream_t stream, Qwen4GdnTreeShape shape, std::span<const int> parents,
                                 Qwen4GdnTreeBuffers buffers, float scale) {
    using namespace qwen4_gdn_tree_detail;
    if (parents.empty() || parents.size() > max_nodes || parents.front() != -1)
        throw std::invalid_argument("invalid CUDA GDN tree root or node count");
    if (!shape.key_heads || !shape.value_heads || shape.value_heads % shape.key_heads ||
        !shape.key_width || !shape.value_width || shape.key_heads > 64 || shape.value_heads > 64 ||
        shape.key_width > 256 || shape.value_width > 256)
        throw std::invalid_argument("unsupported CUDA GDN tree geometry");
    if (!buffers.root_state || !buffers.q || !buffers.k || !buffers.v || !buffers.alpha ||
        !buffers.beta || !buffers.node_states || !buffers.output)
        throw std::invalid_argument("missing CUDA GDN tree buffer");

    std::array<Frontier, max_nodes> frontiers{};
    std::array<size_t, max_nodes> depths{}, sizes{};
    size_t max_depth = 0;
    frontiers[0].edges[sizes[0]++] = {0, -1};
    for (size_t node = 1; node < parents.size(); ++node) {
        const int parent = parents[node];
        if (parent < 0 || static_cast<size_t>(parent) >= node)
            throw std::invalid_argument("CUDA GDN tree parents must precede their children");
        const size_t depth = depths[parent] + 1;
        depths[node] = depth;
        frontiers[depth].edges[sizes[depth]++] = {static_cast<int>(node), parent};
        if (depth > max_depth)
            max_depth = depth;
    }

    const size_t shared_bytes = tile_stride * shape.key_width * sizeof(float);
    for (size_t depth = 0; depth <= max_depth; ++depth) {
        const dim3 blocks((shape.value_width + tile_rows - 1) / tile_rows, shape.value_heads, sizes[depth]);
        recurrence_frontier<<<blocks, 32, shared_bytes, stream>>>(shape, buffers, frontiers[depth], scale);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("launch CUDA GDN tree recurrence: ") + cudaGetErrorString(status));
    }
}

} // namespace sm120
