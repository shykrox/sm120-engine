#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>

namespace sm120 {

struct Qwen4QsaTreeShape {
    size_t prefix_size, prefix_capacity;
    size_t heads, kv_heads, head_dim;
    size_t block_size, block_budget, split_width;
};

// All array pointers refer to device storage. kv_width = kv_heads * head_dim.
struct Qwen4QsaTreeBuffers {
    const __nv_bfloat16* prefix_keys; // [kv_width, prefix_capacity]
    const __half* prefix_values;     // [prefix_capacity, kv_width]
    const float* query;              // [nodes, heads * head_dim], BF16-rounded after RoPE
    const float* key;                // [nodes, kv_width], BF16-rounded after RoPE, optional
    const float* value;              // [nodes, kv_width], value projection, optional
    const unsigned* selected_blocks; // [nodes, selected_block_stride], first block_budget IDs in order
    __nv_bfloat16* suffix_keys;       // [kv_width, nodes]
    __half* suffix_values;            // [nodes, kv_width]
    float* output;                    // [nodes, heads * head_dim], BF16-rounded before gating
    float* scratch;
    size_t scratch_floats;
    size_t selected_block_stride = 0; // 0 uses block_budget.
};

namespace qwen4_qsa_tree_attention_detail {

inline constexpr size_t max_nodes = 8;
inline constexpr size_t tile_keys = 32;
inline constexpr unsigned threads = 128;

struct Row {
    size_t visible, selected, splits;
    size_t ancestors[max_nodes]; // Index by logical depth to obtain the physical suffix slot.
    bool sparse;
};

struct Plan {
    Row rows[max_nodes];
    size_t node_count, max_selected, max_splits;
    bool requires_blocks;
};

inline size_t ceil_div(size_t size, size_t unit) {
    return size / unit + (size % unit != 0);
}

inline Plan prepare(Qwen4QsaTreeShape shape, std::span<const int> parents) {
    if (parents.empty() || parents.size() > max_nodes || parents.front() != -1)
        throw std::invalid_argument("invalid CUDA QSA tree root or node count");
    if (shape.prefix_size > shape.prefix_capacity || shape.prefix_capacity > (1u << 24) ||
        !shape.heads || shape.heads > 64 || !shape.kv_heads || shape.heads % shape.kv_heads ||
        !shape.head_dim || shape.head_dim > 256 || shape.block_size != 4 ||
        !shape.block_budget || shape.block_budget > (1u << 22) || !shape.split_width)
        throw std::invalid_argument("invalid CUDA QSA tree geometry");

    Plan plan{};
    plan.node_count = parents.size();
    for (size_t node = 0; node < plan.node_count; ++node) {
        const int parent = parents[node];
        if (node && (parent < 0 || static_cast<size_t>(parent) >= node))
            throw std::invalid_argument("CUDA QSA tree parents must precede their children");
        Row& row = plan.rows[node];
        size_t depth = 0;
        if (node) {
            const Row& source = plan.rows[parent];
            depth = source.visible - shape.prefix_size;
            std::copy_n(source.ancestors, depth, row.ancestors);
        }
        row.ancestors[depth] = node;
        row.visible = shape.prefix_size + depth + 1;
        const size_t complete = row.visible / shape.block_size;
        row.sparse = complete > shape.block_budget;
        row.selected = row.sparse ? shape.block_budget * shape.block_size + row.visible % shape.block_size
                                  : row.visible;
        row.splits = ceil_div(row.selected, shape.split_width);
        plan.max_selected = std::max(plan.max_selected, row.selected);
        plan.max_splits = std::max(plan.max_splits, row.splits);
        plan.requires_blocks |= row.sparse;
    }
    if (plan.max_splits > 256)
        throw std::invalid_argument("invalid CUDA QSA tree split count");
    return plan;
}

inline size_t scratch_floats(Qwen4QsaTreeShape shape, const Plan& plan) {
    return plan.node_count * shape.heads * (plan.max_selected + plan.max_splits * (shape.head_dim + 2));
}

__host__ __device__ inline size_t logical_token(Qwen4QsaTreeShape shape, const Row& row,
                                               const unsigned* blocks, size_t index) {
    if (!row.sparse)
        return index;
    const size_t full = shape.block_budget * shape.block_size;
    const size_t complete = row.visible / shape.block_size;
    if (index >= full)
        return complete * shape.block_size + (index - full);
    const size_t rank = index / shape.block_size;
    const unsigned block = blocks[rank];
    // Fail the row closed if the producer supplies duplicate, unordered or future block IDs.
    if (block >= complete || (rank && blocks[rank - 1] >= block))
        return row.visible;
    return size_t(block) * shape.block_size + index % shape.block_size;
}

static __global__ void store_suffix(Qwen4QsaTreeShape shape, size_t nodes, Qwen4QsaTreeBuffers buffers) {
    const size_t kv_width = shape.kv_heads * shape.head_dim;
    const size_t dim = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t node = blockIdx.y;
    if (dim < kv_width) {
        const size_t index = node * kv_width + dim;
        buffers.suffix_keys[dim * nodes + node] = __float2bfloat16_rn(buffers.key[index]);
        buffers.suffix_values[index] = __float2half_rn(buffers.value[index]);
    }
}

static __global__ void attention_logits(Qwen4QsaTreeShape shape, const __grid_constant__ Plan plan,
                                        Qwen4QsaTreeBuffers buffers, float scale) {
    const size_t node = blockIdx.z, head = blockIdx.y;
    const Row& row = plan.rows[node];
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= row.selected)
        return;
    const size_t row_index = node * shape.heads + head;
    const unsigned* blocks = row.sparse ? buffers.selected_blocks + node * buffers.selected_block_stride : nullptr;
    const size_t position = logical_token(shape, row, blocks, index);
    float* logits = buffers.scratch + row_index * plan.max_selected;
    if (position == row.visible) {
        logits[index] = CUDART_NAN_F;
        return;
    }
    const size_t kv_offset = head / (shape.heads / shape.kv_heads) * shape.head_dim;
    const bool prefix = position < shape.prefix_size;
    const size_t stride = prefix ? shape.prefix_capacity : plan.node_count;
    const size_t slot = prefix ? position : row.ancestors[position - shape.prefix_size];
    const __nv_bfloat16* keys = prefix ? buffers.prefix_keys : buffers.suffix_keys;
    const __nv_bfloat16* key = keys + kv_offset * stride + slot;
    const float* query = buffers.query + row_index * shape.head_dim;
    float dot = 0;
    for (size_t dim = 0; dim < shape.head_dim; ++dim)
        dot = __fadd_rn(dot, __fmul_rn(query[dim], __bfloat162float(key[dim * stride])));
    logits[index] = __fmul_rn(dot, scale);
}

static __global__ void attend_splits(Qwen4QsaTreeShape shape, const __grid_constant__ Plan plan,
                                     Qwen4QsaTreeBuffers buffers, float* partials) {
    const size_t node = blockIdx.z, head = blockIdx.y, split = blockIdx.x, dim = threadIdx.x;
    const Row& row = plan.rows[node];
    if (split >= row.splits)
        return;
    const size_t row_index = node * shape.heads + head;
    const size_t split_begin = split * shape.split_width;
    const size_t split_end = split_begin + min(shape.split_width, row.selected - split_begin);
    const size_t kv_width = shape.kv_heads * shape.head_dim;
    const size_t kv_offset = head / (shape.heads / shape.kv_heads) * shape.head_dim;
    const unsigned* blocks = row.sparse ? buffers.selected_blocks + node * buffers.selected_block_stride : nullptr;
    const float* logits = buffers.scratch + row_index * plan.max_selected;

    // Preserve the sequential CUDA QSA tile order and FP16 numerator weights.
    __shared__ float probabilities[tile_keys], rescale;
    __shared__ size_t positions[tile_keys];
    float maximum = -CUDART_INF_F, denominator = 0, numerator = 0;
    for (size_t tile = split_begin; tile < split_end; tile += tile_keys) {
        const size_t length = min(tile_keys, split_end - tile);
        if (dim == 0) {
            float next_max = maximum;
            for (size_t i = 0; i < length; ++i)
                next_max = fmaxf(next_max, logits[tile + i]);
            rescale = expf(__fsub_rn(maximum, next_max));
            denominator = __fmul_rn(denominator, rescale);
            for (size_t i = 0; i < length; ++i) {
                const float p = expf(__fsub_rn(logits[tile + i], next_max));
                denominator = __fadd_rn(denominator, p);
                probabilities[i] = __half2float(__float2half_rn(p));
                positions[i] = logical_token(shape, row, blocks, tile + i);
            }
            maximum = next_max;
        }
        __syncthreads();
        numerator = __fmul_rn(numerator, rescale);
        for (size_t i = 0; i < length; ++i) {
            const size_t position = positions[i];
            float value = 0;
            if (position < shape.prefix_size) {
                value = __half2float(buffers.prefix_values[position * kv_width + kv_offset + dim]);
            } else if (position < row.visible) {
                const size_t slot = row.ancestors[position - shape.prefix_size];
                value = __half2float(buffers.suffix_values[slot * kv_width + kv_offset + dim]);
            }
            numerator = __fadd_rn(numerator, __fmul_rn(probabilities[i], value));
        }
        __syncthreads();
    }
    float* partial = partials + (row_index * plan.max_splits + split) * (shape.head_dim + 2);
    partial[dim] = numerator;
    if (dim == 0) {
        partial[shape.head_dim] = maximum;
        partial[shape.head_dim + 1] = denominator;
    }
}

static __global__ void merge_splits(Qwen4QsaTreeShape shape, const __grid_constant__ Plan plan,
                                   const float* partials, float* output) {
    const size_t node = blockIdx.y, head = blockIdx.x, dim = threadIdx.x;
    const size_t row_index = node * shape.heads + head;
    const size_t splits = plan.rows[node].splits;
    const size_t stride = shape.head_dim + 2;
    const float* partial = partials + row_index * plan.max_splits * stride;
    extern __shared__ float scales[];
    __shared__ float denominator;
    if (dim == 0) {
        float maximum = -CUDART_INF_F;
        for (size_t i = 0; i < splits; ++i)
            maximum = fmaxf(maximum, partial[i * stride + shape.head_dim]);
        float sum = 0;
        for (size_t i = 0; i < splits; ++i) {
            const float* row = partial + i * stride;
            scales[i] = expf(__fsub_rn(row[shape.head_dim], maximum));
            sum = __fadd_rn(sum, __fmul_rn(scales[i], row[shape.head_dim + 1]));
        }
        denominator = sum;
    }
    __syncthreads();
    float result = 0;
    for (size_t i = 0; i < splits; ++i)
        result = __fadd_rn(result, __fmul_rn(scales[i], partial[i * stride + dim]));
    output[row_index * shape.head_dim + dim] =
        __bfloat162float(__float2bfloat16_rn(__fdiv_rn(result, denominator)));
}

inline void check_launch(const char* operation) {
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

} // namespace qwen4_qsa_tree_attention_detail

inline size_t qwen4_qsa_tree_scratch_floats(Qwen4QsaTreeShape shape, std::span<const int> parents) {
    using namespace qwen4_qsa_tree_attention_detail;
    return scratch_floats(shape, prepare(shape, parents));
}

// Parent metadata is on the host. Node 0 has parent -1 and position prefix_size.
// All other nodes follow their parent by one logical position. Buffers must be
// disjoint and stay alive until stream completion. The caller orders this
// stream after Q/K/V and sparse selection are ready and before output consumers.
// Prefix pointers may be null for an empty prefix; selection may be null if all
// rows are dense. A malformed sparse selection produces NaNs in the affected row.
// Provide both key and value to pack suffixes here, or leave both null to use
// suffix_keys and suffix_values prepared by an earlier operation on the stream.
// Q/K preparation, block pooling and ranking, output gating and cache commit are
// supplied by the caller.
inline void launch_qwen4_qsa_tree_attention(cudaStream_t stream, Qwen4QsaTreeShape shape,
                                           std::span<const int> parents, Qwen4QsaTreeBuffers buffers) {
    using namespace qwen4_qsa_tree_attention_detail;
    const auto plan = prepare(shape, parents);
    if (!buffers.selected_block_stride)
        buffers.selected_block_stride = shape.block_budget;
    if ((shape.prefix_size && (!buffers.prefix_keys || !buffers.prefix_values)) ||
        (plan.requires_blocks && (!buffers.selected_blocks || buffers.selected_block_stride < shape.block_budget ||
                                  buffers.selected_block_stride > std::numeric_limits<size_t>::max() / plan.node_count)) ||
        (bool(buffers.key) != bool(buffers.value)) || !buffers.query || !buffers.suffix_keys || !buffers.suffix_values ||
        !buffers.output || !buffers.scratch || buffers.scratch_floats < scratch_floats(shape, plan))
        throw std::invalid_argument("missing or undersized CUDA QSA tree buffer");

    if (buffers.key) {
        const dim3 store_grid(ceil_div(shape.kv_heads * shape.head_dim, threads), plan.node_count);
        store_suffix<<<store_grid, threads, 0, stream>>>(shape, plan.node_count, buffers);
        check_launch("store CUDA QSA tree suffix");
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(shape.head_dim));
    const dim3 logits_grid(ceil_div(plan.max_selected, threads), shape.heads, plan.node_count);
    attention_logits<<<logits_grid, threads, 0, stream>>>(shape, plan, buffers, scale);
    check_launch("compute CUDA QSA tree logits");
    float* partials = buffers.scratch + plan.node_count * shape.heads * plan.max_selected;
    const dim3 splits_grid(plan.max_splits, shape.heads, plan.node_count);
    attend_splits<<<splits_grid, shape.head_dim, 0, stream>>>(shape, plan, buffers, partials);
    check_launch("compute CUDA QSA tree splits");
    const dim3 merge_grid(shape.heads, plan.node_count);
    merge_splits<<<merge_grid, shape.head_dim, plan.max_splits * sizeof(float), stream>>>(
        shape, plan, partials, buffers.output);
    check_launch("merge CUDA QSA tree splits");
}

} // namespace sm120
