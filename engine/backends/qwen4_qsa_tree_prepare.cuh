#pragma once

#include "qwen4_qsa_tree.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cmath>

namespace sm120 {

struct Qwen4QsaTreePrepareShape {
    size_t heads, kv_heads, head_dim, index_heads, index_dim, block_budget;
};

struct Qwen4QsaTreePrepareWeights {
    const float *frequencies, *query_norm, *key_norm, *index_query_norm, *index_key_norm;
    size_t pairs;
    float epsilon;
};

struct Qwen4QsaTreePrepareInput {
    const float *query, *key, *value, *gate, *index_key, *index_query, *prefix_raw_index;
};

struct Qwen4QsaTreePrepareOutput {
    float* query;
    __nv_bfloat16* key;
    __half* value;
    float* index_query;
    float* raw_index;
    __half* pools;
    int* invalid;
};

namespace qwen4_qsa_tree_prepare_detail {

using qwen4_qsa_tree_detail::block_size;
inline constexpr size_t max_nodes = 8;

struct Layout {
    size_t positions[max_nodes];
    size_t pool_slots[max_nodes];
    Qwen4QsaTreeSource pool_sources[max_nodes][block_size];
};

enum class RowType { attention, pool, index_query };

__host__ __device__ inline bool sparse(size_t position, size_t block_budget) {
    return (position + 1) / block_size > block_budget;
}

__device__ inline float round_bf16(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

// Match the ordered RMS reduction and the explicit FP32 rounding in prepare_rows.
template<RowType type>
__device__ inline float prepare_component(const float* input, const float* norm, size_t width,
                                          Qwen4QsaTreePrepareWeights weights, size_t position,
                                          float& inverse, float* normalized) {
    const size_t dim = threadIdx.x;
    if (dim == 0) {
        float squares = 0;
        for (size_t i = 0; i < width; ++i)
            squares = __fadd_rn(squares, __fmul_rn(input[i], input[i]));
        inverse = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(squares, float(width)), weights.epsilon)));
    }
    __syncthreads();
    const float value = __fmul_rn(input[dim], __fmul_rn(inverse, __fadd_rn(1.0f, norm[dim])));
    normalized[dim] = type == RowType::attention ? round_bf16(value) : value;
    __syncthreads();

    float rotated = normalized[dim];
    if (dim < 2 * weights.pairs) {
        const bool first = dim < weights.pairs;
        const size_t pair = first ? dim : dim - weights.pairs;
        const double angle = __fmul_rn(float(position), weights.frequencies[pair]);
        double sine64, cosine64;
        sincos(angle, &sine64, &cosine64);
        const float other = normalized[first ? dim + weights.pairs : pair];
        const float scaled = __fmul_rn(rotated, float(cosine64));
        const float cross = __fmul_rn(other, float(sine64));
        rotated = first ? __fsub_rn(scaled, cross) : __fadd_rn(scaled, cross);
    }
    if constexpr (type != RowType::index_query)
        rotated = round_bf16(rotated);
    return rotated;
}

static __global__ void prepare_attention(const __grid_constant__ Layout layout,
                                         Qwen4QsaTreePrepareShape shape, Qwen4QsaTreePrepareWeights weights,
                                         Qwen4QsaTreePrepareInput input, Qwen4QsaTreePrepareOutput output) {
    const size_t slot = blockIdx.y, row = blockIdx.x, width = shape.head_dim;
    const bool query = row < shape.heads;
    const size_t head = query ? row : row - shape.heads;
    const size_t component = head * width + threadIdx.x;
    const size_t offset = (slot * (query ? shape.heads : shape.kv_heads) + head) * width;
    const float* source = query ? input.query : input.key;
    const float* norm = query ? weights.query_norm : weights.key_norm;
    __shared__ float inverse, normalized[256];
    const float value = prepare_component<RowType::attention>(source + offset, norm, width, weights,
                                                               layout.positions[slot], inverse, normalized);
    if (!isfinite(value)) atomicExch(output.invalid + slot, 1);
    if (query)
        output.query[slot * shape.heads * width + component] = value;
    else
        output.key[component * gridDim.y + slot] = __float2bfloat16_rn(value);
}

static __global__ void store_values_and_raw_index(Qwen4QsaTreePrepareShape shape,
                                                  Qwen4QsaTreePrepareInput input,
                                                  Qwen4QsaTreePrepareOutput output) {
    const size_t slot = blockIdx.y, dim = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t kv_width = shape.kv_heads * shape.head_dim;
    if (dim < kv_width) {
        const size_t offset = slot * kv_width + dim;
        const __half value = __float2half_rn(input.value[offset]);
        output.value[offset] = value;
        if (!isfinite(__half2float(value))) atomicExch(output.invalid + slot, 1);
    }
    if (dim < shape.index_dim) {
        const size_t offset = slot * shape.index_dim + dim;
        const float raw_key = input.index_key[offset];
        output.raw_index[offset] = raw_key;
        if (!isfinite(raw_key)) atomicExch(output.invalid + slot, 1);
    }
}

static __global__ void prepare_pools(const __grid_constant__ Layout layout,
                                     Qwen4QsaTreePrepareShape shape, Qwen4QsaTreePrepareWeights weights,
                                     const float* prefix_raw_index, Qwen4QsaTreePrepareOutput output) {
    const size_t slot = layout.pool_slots[blockIdx.x], dim = threadIdx.x;
    const size_t position = layout.positions[slot];
    float sum = 0.0f;
    for (const auto& source : layout.pool_sources[blockIdx.x]) {
        const float* raw = source.kind == Qwen4QsaTreeSourceKind::prefix ? prefix_raw_index : output.raw_index;
        sum = __fadd_rn(sum, raw[source.index * shape.index_dim + dim]);
    }
    __shared__ float average[256], inverse, normalized[256];
    average[dim] = round_bf16(__fdiv_rn(sum, float(block_size)));
    __syncthreads();
    const float value = prepare_component<RowType::pool>(average, weights.index_key_norm, shape.index_dim, weights,
                                                          position - (block_size - 1), inverse, normalized);
    const __half stored = __float2half_rn(value);
    if (!isfinite(__half2float(stored))) atomicExch(output.invalid + slot, 1);
    output.pools[slot * shape.index_dim + dim] = stored;
}

static __global__ void prepare_index_queries(const __grid_constant__ Layout layout,
                                             Qwen4QsaTreePrepareShape shape, Qwen4QsaTreePrepareWeights weights,
                                             const float* queries, Qwen4QsaTreePrepareOutput output) {
    const size_t slot = blockIdx.y, position = layout.positions[slot];
    if (!sparse(position, shape.block_budget)) return;
    const size_t row = slot * shape.index_heads + blockIdx.x;
    __shared__ float inverse, normalized[256];
    const float value = prepare_component<RowType::index_query>(queries + row * shape.index_dim,
                                                                 weights.index_query_norm, shape.index_dim, weights,
                                                                 position, inverse, normalized);
    const float stored = __half2float(__float2half_rn(value));
    if (!isfinite(stored)) atomicExch(output.invalid + slot, 1);
    output.index_query[row * shape.index_dim + threadIdx.x] = stored;
}

inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

} // namespace qwen4_qsa_tree_prepare_detail

// Input projections are FP32 [slot][component], with the gate retained by its
// caller. Prefix raw index keys are FP32 [position][index_dim], read-only.
// Output K is BF16 [kv_component][slot]; V and pools are FP16 [slot][component].
// Q and index Q are widened BF16 and FP16 respectively, with FP32 raw index keys.
// Pools are written only for slots closing a logical block. Index queries are
// written only for sparse slots. Other rows in those buffers are left untouched.
// All device buffers must stay alive and disjoint through stream completion.
inline void launch_qwen4_qsa_tree_prepare(cudaStream_t stream, Qwen4QsaTreePrepareShape shape,
                                         Qwen4QsaTreePrepareWeights weights, size_t prefix,
                                         std::span<const int> parents, std::span<const size_t> positions,
                                         Qwen4QsaTreePrepareInput input, Qwen4QsaTreePrepareOutput output) {
    using namespace qwen4_qsa_tree_prepare_detail;
    if (!shape.heads || shape.heads > 64 || !shape.kv_heads || shape.heads % shape.kv_heads ||
        !shape.head_dim || shape.head_dim > 256 || !shape.index_heads || shape.index_heads > 16 ||
        !shape.index_dim || shape.index_dim > 256 || !shape.block_budget || shape.block_budget > (1u << 22))
        throw std::invalid_argument("invalid CUDA QSA tree preparation geometry");
    const size_t nodes = parents.size();
    if (!nodes || nodes > max_nodes || nodes != positions.size())
        throw std::invalid_argument("invalid CUDA QSA tree preparation node count");

    Qwen4QsaTreeQuery queries[max_nodes];
    for (size_t slot = 0; slot < nodes; ++slot) {
        const size_t position = positions[slot];
        if (position >= (1u << 24))
            throw std::invalid_argument("CUDA QSA tree logical position exceeds the cache limit");
        queries[slot] = {slot, position - position % block_size};
    }
    const auto sources = qwen4_qsa_tree_detail::prepare(prefix, parents, positions, {queries, nodes});

    Layout layout{};
    size_t pool_count = 0;
    bool any_sparse = false, reads_prefix = false;
    for (size_t slot = 0; slot < nodes; ++slot) {
        const size_t position = layout.positions[slot] = positions[slot];
        any_sparse |= sparse(position, shape.block_budget);
        if (position % block_size == block_size - 1) {
            layout.pool_slots[pool_count] = slot;
            reads_prefix |= queries[slot].block_begin < prefix;
            for (size_t i = 0; i < block_size; ++i)
                layout.pool_sources[pool_count][i] = qwen4_qsa_tree_detail::resolve(sources, queries[slot], i);
            ++pool_count;
        }
    }
    if (!weights.frequencies || !weights.query_norm || !weights.key_norm || !weights.pairs ||
        weights.pairs > std::min(shape.head_dim, shape.index_dim) / 2 ||
        !std::isfinite(weights.epsilon) || weights.epsilon <= 0 || !input.query || !input.key || !input.value ||
        !input.gate || !input.index_key || !output.query || !output.key || !output.value ||
        !output.raw_index || !output.invalid || (reads_prefix && !input.prefix_raw_index) ||
        (pool_count && (!weights.index_key_norm || !output.pools)) ||
        (any_sparse && (!weights.index_query_norm || !input.index_query || !output.index_query)))
        throw std::invalid_argument("missing CUDA QSA tree preparation buffer or weights");

    check(cudaMemsetAsync(output.invalid, 0, nodes * sizeof(int), stream), "reset CUDA QSA tree preparation status");
    prepare_attention<<<dim3(shape.heads + shape.kv_heads, nodes), shape.head_dim, 0, stream>>>(
        layout, shape, weights, input, output);
    check(cudaGetLastError(), "prepare CUDA QSA tree queries and keys");
    constexpr size_t threads = 128;
    const size_t width = std::max(shape.kv_heads * shape.head_dim, shape.index_dim);
    store_values_and_raw_index<<<dim3((width + threads - 1) / threads, nodes), threads, 0, stream>>>(
        shape, input, output);
    check(cudaGetLastError(), "store CUDA QSA tree values and raw index keys");
    if (pool_count) {
        prepare_pools<<<pool_count, shape.index_dim, 0, stream>>>(layout, shape, weights, input.prefix_raw_index, output);
        check(cudaGetLastError(), "prepare CUDA QSA tree index pools");
    }
    if (any_sparse) {
        prepare_index_queries<<<dim3(shape.index_heads, nodes), shape.index_dim, 0, stream>>>(
            layout, shape, weights, input.index_query, output);
        check(cudaGetLastError(), "prepare CUDA QSA tree index queries");
    }
}

} // namespace sm120
