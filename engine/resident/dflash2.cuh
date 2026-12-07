#pragma once

#include "kernels.cuh"
#include "tp2_block.cuh"
#include "dflash2_qwen4_precision.cuh"
#include "../speculative/dflash2_config.hpp"

#include <cublas_v2.h>
#include <cub/block/block_radix_sort.cuh>
#include <array>
#include <climits>
#include <memory>
#include <span>
#include <utility>

namespace sm120::resident::dflash2 {

using speculative::DFlash2Config;

inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

inline void check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": cuBLAS " + std::to_string(int(status)));
}

inline unsigned grid(std::size_t n, unsigned lanes = block) { return unsigned((n + lanes - 1) / lanes); }

__device__ float rounded(float value) { return __bfloat162float(__float2bfloat16_rn(value)); }

__global__ void bf16_to_f32(const BF16* input, float* output, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = __bfloat162float(input[i]);
}
__global__ void f32_to_bf16(const float* input, BF16* output, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) output[i] = __float2bfloat16_rn(input[i]);
}

__global__ void capture(const float* residual, BF16* features, size_t position, size_t slot,
                        size_t hidden, size_t feature_width, size_t rows) {
    const size_t channel = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel < hidden) {
        const size_t row = (position + blockIdx.y) % rows;
        features[row * feature_width + slot * hidden + channel] =
            __float2bfloat16_rn(residual[blockIdx.y * hidden + channel]);
    }
}

__global__ void embed(const BF16* table, BF16* residual, size_t hidden, int anchor, int mask) {
    const size_t channel = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel < hidden)
        residual[blockIdx.y * hidden + channel] = table[size_t(blockIdx.y ? mask : anchor) * hidden + channel];
}

__device__ float rms_scale(const BF16* input, size_t width, float epsilon, float* work) {
    float sum = 0;
    for (size_t i = threadIdx.x; i < width; i += block) {
        const float x = __bfloat162float(input[i]);
        sum = fmaf(x, x, sum);
    }
    return rsqrtf(block_reduce(sum, work) / float(width) + epsilon);
}

__global__ void normalize(const BF16* input, const BF16* weight, BF16* output,
                          size_t width, float epsilon, BF16* residual = nullptr) {
    __shared__ float work[block / warp];
    const size_t offset = size_t(blockIdx.x) * width;
    input += offset;
    output += offset;
    if (residual) {
        residual += offset;
        for (size_t i = threadIdx.x; i < width; i += block)
            residual[i] = __float2bfloat16_rn(__bfloat162float(residual[i]) + __bfloat162float(input[i]));
        __syncthreads();
        input = residual;
    }
    const float inverse = rms_scale(input, width, epsilon, work);
    for (size_t i = threadIdx.x; i < width; i += block)
        output[i] = __float2bfloat16_rn(__bfloat162float(input[i]) * inverse * __bfloat162float(weight[i]));
}

__global__ void convolve(const BF16* input, const BF16* delta, const BF16* base, BF16* output,
                         size_t hidden, size_t taps, size_t group, size_t side) {
    const size_t channel = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel >= hidden) return;
    const size_t row = blockIdx.y, groups = hidden / group;
    delta += ((row * 2 + side) * taps) * groups + channel / group;
    base += side * taps * hidden + channel;
    float value = 0;
    for (size_t tap = 0; tap < taps && tap <= row; ++tap) {
        const float coefficient = __bfloat162float(base[tap * hidden]) + __bfloat162float(delta[tap * groups]);
        value = fmaf(coefficient, __bfloat162float(input[(row - tap) * hidden + channel]), value);
    }
    output[row * hidden + channel] = __float2bfloat16_rn(value);
}

// Qwen4 Basalt retains the dynamic projection in FP32. Other numerical
// boundaries in this legacy path remain unchanged and require qualification.
__global__ void convolve_float_delta(const BF16* input, const float* delta, const BF16* base, BF16* output,
                                     size_t hidden, size_t taps, size_t group, size_t side) {
    const size_t channel = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel >= hidden) return;
    const size_t row = blockIdx.y, groups = hidden / group;
    delta += ((row * 2 + side) * taps) * groups + channel / group;
    base += side * taps * hidden + channel;
    float value = 0;
    for (size_t tap = 0; tap < taps && tap <= row; ++tap) {
        const float coefficient = __bfloat162float(base[tap * hidden]) + delta[tap * groups];
        value = fmaf(coefficient, __bfloat162float(input[(row - tap) * hidden + channel]), value);
    }
    output[row * hidden + channel] = __float2bfloat16_rn(value);
}

__global__ void normalize_rotate(const BF16* input, const BF16* weight, BF16* output,
                                 const float2* coefficients, size_t dim, float epsilon,
                                 size_t position, size_t ring) {
    const size_t row = blockIdx.y, head = blockIdx.x, width = size_t(gridDim.x) * dim;
    input += row * width + head * dim;
    output += ((position + row) % ring) * width + head * dim;
    coefficients += row * (dim / 2);
    __shared__ float work[block / warp];
    const float inverse = rms_scale(input, dim, epsilon, work);
    const size_t i = threadIdx.x;
    if (i < dim / 2) {
        const float a = rounded(__bfloat162float(input[i]) * inverse * __bfloat162float(weight[i]));
        const float b = rounded(__bfloat162float(input[i + dim / 2]) * inverse * __bfloat162float(weight[i + dim / 2]));
        const float2 cs = coefficients[i];
        output[i] = __float2bfloat16_rn(a * cs.x - b * cs.y);
        output[i + dim / 2] = __float2bfloat16_rn(b * cs.x + a * cs.y);
    }
}

__global__ void copy_to_ring(const BF16* input, BF16* output, size_t width, size_t position, size_t ring) {
    const size_t channel = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel < width)
        output[((position + blockIdx.y) % ring) * width + channel] = input[blockIdx.y * width + channel];
}

__global__ void attention_scores(const BF16* queries, const BF16* keys, float* out, size_t dim,
                                 size_t kv_heads, size_t ratio, size_t base, size_t len,
                                 size_t ring, size_t position, size_t left_window, bool causal) {
    const size_t token = size_t(blockIdx.x) * warps + threadIdx.x / warp;
    if (token >= len) return;
    const size_t slot = blockIdx.z, head = blockIdx.y, lane = threadIdx.x % warp;
    const size_t key_position = base + token;
    float score = -CUDART_INF_F;
    if (key_position + left_window >= position + slot && (!causal || key_position <= position + slot)) {
        const BF16* query = queries + (slot * gridDim.y + head) * dim;
        const BF16* key = keys + ((key_position % ring) * kv_heads + head / ratio) * dim;
        float dot = 0;
        for (size_t i = lane; i < dim; i += warp)
            dot = fmaf(__bfloat162float(query[i]), __bfloat162float(key[i]), dot);
        score = warp_reduce(dot) * rsqrtf(float(dim));
    }
    if (!lane) out[(slot * gridDim.y + head) * len + token] = score;
}

__global__ void attention_values(const float* scores, const BF16* values, BF16* out, size_t dim,
                                 size_t kv_heads, size_t ratio, size_t base, size_t len, size_t ring) {
    const size_t row = blockIdx.x, head = row % (kv_heads * ratio), channel = threadIdx.x;
    if (channel >= dim) return;
    const float* prob = scores + row * len;
    const size_t offset = head / ratio * dim + channel;
    float sum = 0;
    for (size_t token = 0; token < len; ++token) {
        const size_t idx = ((base + token) % ring) * kv_heads * dim + offset;
        sum = fmaf(prob[token], __bfloat162float(values[idx]), sum);
    }
    out[row * dim + channel] = __float2bfloat16_rn(sum);
}

__global__ void swiglu(BF16* gate, const BF16* up, size_t length) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= length) return;
    const float g = __bfloat162float(gate[i]);
    gate[i] = __float2bfloat16_rn((g / (1.0f + expf(-g))) * __bfloat162float(up[i]));
}

constexpr int candidate_tile_shift = 11;
constexpr int candidate_tile_size = 1 << candidate_tile_shift;

__global__ void top_candidate_tiles(const BF16* logits, int* ids, int vocab, int top_k) {
    constexpr int items = candidate_tile_size / block;
    constexpr unsigned tile_mask = candidate_tile_size - 1;
    using Sort = cub::BlockRadixSort<unsigned, block, items>;
    __shared__ Sort::TempStorage storage;
    unsigned keys[items];
    const size_t base = size_t(blockIdx.x) * candidate_tile_size;
    logits += size_t(blockIdx.y) * vocab;
    for (int item = 0; item < items; ++item) {
        const unsigned local = threadIdx.x * items + item;
        const size_t id = base + local;
        unsigned key = 0;
        if (id < size_t(vocab)) {
            const unsigned bits = __bfloat16_as_ushort(logits[id]);
            if ((bits & 0x7f80u) != 0x7f80u) {
                // Sort finite BF16 scores numerically, treating signed zeros as equal.
                const unsigned order = (bits & 0x7fffu) == 0 ? 0x8000u :
                    (bits & 0x8000u) ? (bits ^ 0xffffu) : (bits ^ 0x8000u);
                key = (order << candidate_tile_shift) | (tile_mask - local);
            }
        }
        keys[item] = key;
    }
    Sort(storage).SortDescending(keys, 0, 16 + candidate_tile_shift);
    ids += (size_t(blockIdx.y) * gridDim.x + blockIdx.x) * top_k;
    for (int item = 0; item < items; ++item) {
        const int sorted = threadIdx.x * items + item;
        if (sorted < top_k) {
            const unsigned key = keys[item];
            ids[sorted] = key ? int(base + tile_mask - (key & tile_mask)) : -1;
        }
    }
}

template<bool Tiled>
__global__ void top_candidates(const BF16* logits, int* ids, float* unary, int vocab, int top_k,
                               const int* tile_ids = nullptr, int tile_entries = 0) {
    __shared__ float scores[block];
    __shared__ int indices[block];
    logits += size_t(blockIdx.x) * vocab;
    if constexpr (Tiled) tile_ids += size_t(blockIdx.x) * tile_entries;
    const int entries = Tiled ? tile_entries : vocab;
    float previous = CUDART_INF_F;
    int previous_id = -1;
    for (int k = 0; k < top_k; ++k) {
        float best = -CUDART_INF_F;
        int best_id = INT_MAX;
        for (int entry = threadIdx.x; entry < entries; entry += block) {
            const int id = Tiled ? tile_ids[entry] : entry;
            if (id < 0) continue;
            const float score = __bfloat162float(logits[id]);
            if (isfinite(score) && better(previous, previous_id, score, id) && better(score, id, best, best_id)) {
                best = score;
                best_id = id;
            }
        }
        scores[threadIdx.x] = best;
        indices[threadIdx.x] = best_id;
        __syncthreads();
        for (unsigned stride = block / 2; stride; stride /= 2) {
            const unsigned i = threadIdx.x, j = i + stride;
            if (i < stride && better(scores[j], indices[j], scores[i], indices[i])) {
                scores[i] = scores[j];
                indices[i] = indices[j];
            }
            __syncthreads();
        }
        previous = scores[0];
        previous_id = indices[0];
        if (threadIdx.x == 0) {
            const size_t offset = size_t(blockIdx.x) * top_k + k;
            ids[offset] = previous_id == INT_MAX ? -1 : previous_id;
            unary[offset] = previous;
        }
        __syncthreads();
    }
}

// A greedy walk needs only the outgoing scores for the predecessor it selected.
__global__ void select_path(const BF16* hidden, const BF16* predecessor, const BF16* successor,
                            const int* ids, const float* unary, int* result, int anchor,
                            size_t rank, int top_k, size_t slots) {
    __shared__ float scores[32];
    __shared__ int next;
    const int candidate = threadIdx.x / warp, lane = threadIdx.x % warp;
    int previous = anchor;
    for (size_t slot = 0; slot < slots; ++slot) {
        const size_t offset = slot * top_k + candidate;
        const int id = ids[offset];
        float dot = 0;
        if (previous >= 0 && id >= 0) {
            for (size_t i = lane; i < rank; i += warp) {
                const float interaction = rounded(__bfloat162float(predecessor[previous * rank + i]) *
                                                  __bfloat162float(hidden[slot * rank + i]));
                dot = fmaf(interaction, __bfloat162float(successor[id * rank + i]), dot);
            }
            dot = rounded(warp_reduce(dot));
        }
        if (lane == 0) scores[candidate] = previous >= 0 && id >= 0 ? unary[offset] + dot : -CUDART_INF_F;
        __syncthreads();
        if (threadIdx.x == 0) {
            float best = -CUDART_INF_F;
            next = -1;
            for (int k = 0; k < top_k; ++k) {
                if (scores[k] > best) {
                    best = scores[k];
                    next = ids[slot * top_k + k];
                }
            }
            result[slot] = next;
        }
        __syncthreads();
        previous = next;
        __syncthreads();
    }
}

// Outgoing scores for a specific predecessor and speculative slot.
__global__ void outgoing_scores(const BF16* hidden, const BF16* predecessor, const BF16* successor,
                                const int* ids, const float* unary, float* output, int previous,
                                size_t rank, int top_k, size_t slot) {
    const int candidate=threadIdx.x/warp, lane=threadIdx.x%warp;
    if(candidate>=top_k) return;
    const size_t offset=slot*top_k+candidate;
    const int id=ids[offset]; float dot=0;
    if(id>=0) for(size_t i=lane;i<rank;i+=warp) {
        const float interaction=rounded(__bfloat162float(predecessor[size_t(previous)*rank+i]) *
                                        __bfloat162float(hidden[slot*rank+i]));
        dot=fmaf(interaction,__bfloat162float(successor[size_t(id)*rank+i]),dot);
    }
    dot=rounded(warp_reduce(dot));
    if(!lane) output[candidate]=id>=0 ? unary[offset]+dot : -CUDART_INF_F;
}

__global__ void select_path_float(const float* hidden, const BF16* predecessor, const BF16* successor,
                                  const int* ids, const float* unary, int* result, int anchor,
                                  size_t rank, int top_k, size_t slots) {
    __shared__ float scores[32]; __shared__ int next;
    const int candidate=threadIdx.x/warp, lane=threadIdx.x%warp; int previous=anchor;
    for(size_t slot=0;slot<slots;++slot) {
        const size_t offset=slot*top_k+candidate; const int id=ids[offset]; float dot=0;
        if(previous>=0 && id>=0) {
            for(size_t i=lane;i<rank;i+=warp) {
                const float interaction=__fmul_rn(__bfloat162float(predecessor[size_t(previous)*rank+i]),hidden[slot*rank+i]);
                dot=__fmaf_rn(interaction,__bfloat162float(successor[size_t(id)*rank+i]),dot);
            }
            dot=warp_reduce(dot);
        }
        if(!lane) scores[candidate]=previous>=0 && id>=0 ? unary[offset]+dot : -CUDART_INF_F;
        __syncthreads();
        if(!threadIdx.x) {float best=-CUDART_INF_F;next=-1;for(int k=0;k<top_k;++k) if(scores[k]>best){best=scores[k];next=ids[slot*top_k+k];}result[slot]=next;}
        __syncthreads(); previous=next; __syncthreads();
    }
}
__global__ void outgoing_scores_float(const float* hidden, const BF16* predecessor, const BF16* successor,
                                      const int* ids, const float* unary, float* output, int previous,
                                      size_t rank, int top_k, size_t slot) {
    const int candidate=threadIdx.x/warp,lane=threadIdx.x%warp;
    if(candidate>=top_k)return;
    const size_t offset=slot*top_k+candidate;const int id=ids[offset];float dot=0;
    if(id>=0)for(size_t i=lane;i<rank;i+=warp){
        const float interaction=__fmul_rn(__bfloat162float(predecessor[size_t(previous)*rank+i]),hidden[slot*rank+i]);
        dot=__fmaf_rn(interaction,__bfloat162float(successor[size_t(id)*rank+i]),dot);
    }
    dot=warp_reduce(dot);if(!lane)output[candidate]=id>=0?unary[offset]+dot:-CUDART_INF_F;
}

struct ConditionalCandidate { int token; double log_probability; };
struct Proposal {
    std::vector<int> tokens;
    std::vector<int> candidates;
    std::vector<float> unary;
    std::vector<uint16_t> selector_hidden;
    std::vector<uint16_t> conditioning_input, conditioned, full_logits, head_input, layer_norms, first_layer_stages;
    std::vector<float> selector_hidden_f32;
    std::vector<uint16_t> all_layer_stages;
    std::vector<uint16_t> conditioning_history;
    std::vector<uint16_t> diagnostic_kv;
};

template<class Rank> class Runtime {
    template<class T> using Device = decltype(std::declval<Rank&>().template allocate<T>(1));
    struct Convolution { Device<BF16> base, projection; };
    struct Layer {
        Device<BF16> pre, post, q, k, v, o, qnorm, knorm, gate, up, down, keys, values;
        Convolution attention_conv, mlp_conv;
    };
    struct BlasDeleter {
        void operator()(std::remove_pointer_t<cublasHandle_t>* handle) const noexcept { cublasDestroy(handle); }
    };

    const DFlash2Config c;
    Rank& rank;
    const size_t block_rows, ring, feature_width, kv_width, delta_width;
    const cudaStream_t stream;
    const unsigned candidate_tiles;
    std::unique_ptr<std::remove_pointer_t<cublasHandle_t>, BlasDeleter> blas;
    size_t materialized = 0, conditioned_rows = 0;
    std::vector<Layer> layers;
    Device<BF16> conditioner, hidden_norm, final_norm, projection, predecessor, successor;
    Device<BF16> captures, context, residual, norm, conv, update, delta, query, rotated, key, value;
    Device<BF16> gate, up, logits, selector_hidden;
    Device<float> frequency, scores, unary, outgoing, delta_float;
    Device<float> residual_float, norm_float, update_float, gate_float, up_float, context_float;
    Device<float> query_float, rotated_float, key_float, value_float, selector_hidden_float;
    Device<float2> coefficients;
    Device<int> candidate_ids, predictions, tile_ids;

    template<class T> Device<T> allocate(size_t count) { return rank.template allocate<T>(count); }

    void project(const BF16* input, const BF16* weight, BF16* output,
                 size_t count, size_t rows, size_t width) const {
        const float alpha = 1, beta = 0;
        check(cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, int(rows), int(count), int(width),
                           &alpha, weight, CUDA_R_16BF, int(width), input, CUDA_R_16BF, int(width),
                           &beta, output, CUDA_R_16BF, int(rows), CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT_TENSOR_OP), "project DFlash2 BF16 matrix");
    }

    void project_float(const BF16* input, const BF16* weight, float* output,
                       size_t count, size_t rows, size_t width) const {
        const float alpha = 1, beta = 0;
        check(cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, int(rows), int(count), int(width),
                           &alpha, weight, CUDA_R_16BF, int(width), input, CUDA_R_16BF, int(width),
                           &beta, output, CUDA_R_32F, int(rows), CUBLAS_COMPUTE_32F,
                           CUBLAS_GEMM_DEFAULT_TENSOR_OP), "project DFlash2 BF16 to FP32");
    }

    void positions(size_t from, size_t count) const {
        rope_coefficients_block<<<dim3(grid(c.dim / 2), count), block, 0, stream>>>(
            frequency.get(), coefficients.get(), c.dim / 2, from);
    }

    void write_kv(const Layer& layer, const BF16* input, size_t from, size_t count) const {
        if (c.qwen4) {
            project_float(input, layer.k.get(), key_float.get(), count, kv_width, c.hidden);
            project_float(input, layer.v.get(), value_float.get(), count, kv_width, c.hidden);
            qwen4_precision::rotate<<<dim3(c.kv_heads, count), block, 0, stream>>>(
                key_float.get(), layer.knorm.get(), nullptr, reinterpret_cast<__half*>(layer.keys.get()),
                coefficients.get(), c.dim, c.epsilon, from, ring);
            qwen4_precision::values_to_half<<<dim3(grid(kv_width), count), block, 0, stream>>>(
                value_float.get(), reinterpret_cast<__half*>(layer.values.get()), kv_width, from, ring);
            return;
        }
        project(input, layer.k.get(), key.get(), count, kv_width, c.hidden);
        project(input, layer.v.get(), value.get(), count, kv_width, c.hidden);
        normalize_rotate<<<dim3(c.kv_heads, count), block, 0, stream>>>(
            key.get(), layer.knorm.get(), layer.keys.get(), coefficients.get(), c.dim, c.epsilon, from, ring);
        copy_to_ring<<<dim3(grid(kv_width), count), block, 0, stream>>>(
            value.get(), layer.values.get(), kv_width, from, ring);
    }

    void condition(size_t position) {
        // Rows after the logical end may contain target scratch from rejected proposals.
        for (size_t start = std::max(materialized, c.prefix_start(position)); start < position;) {
            const size_t slot = start % ring;
            const size_t count = std::min({block_rows, c.conditioning_batch, ring - slot, position - start});
            if (c.qwen4) {
                project_float(captures.get() + slot * feature_width, conditioner.get(), context_float.get(),
                              count, c.hidden, feature_width);
                qwen4_precision::normalize<<<count, qwen4_precision::normalization_threads, 0, stream>>>(
                    context_float.get(), hidden_norm.get(), nullptr, context.get(), c.hidden, c.epsilon);
            } else {
                project(captures.get() + slot * feature_width, conditioner.get(), context.get(),
                        count, c.hidden, feature_width);
                normalize<<<count, block, 0, stream>>>(context.get(), hidden_norm.get(), context.get(), c.hidden, c.epsilon);
            }
            positions(start, count);
            for (const auto& layer : layers) write_kv(layer, context.get(), start, count);
            conditioned_rows += count;
            start += count;
        }
        materialized = position;
    }

    void apply_conv(const Convolution& params, const BF16* input, BF16* out, size_t side) {
        if (c.qwen4) {
            if (side == 0) {
                const float alpha = 1, beta = 0;
                check(cublasGemmEx(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, int(delta_width), int(c.block_size), int(c.hidden),
                                   &alpha, params.projection.get(), CUDA_R_16BF, int(c.hidden), input, CUDA_R_16BF, int(c.hidden),
                                   &beta, delta_float.get(), CUDA_R_32F, int(delta_width), CUBLAS_COMPUTE_32F,
                                   CUBLAS_GEMM_DEFAULT_TENSOR_OP), "project DFlash2 FP32 convolution coefficients");
            }
            convolve_float_delta<<<dim3(grid(c.hidden), c.block_size), block, 0, stream>>>(
                input, delta_float.get(), params.base.get(), out, c.hidden, c.taps, c.group, side);
            return;
        }
        if (side == 0)
            project(input, params.projection.get(), delta.get(), c.block_size, delta_width, c.hidden);
        convolve<<<dim3(grid(c.hidden), c.block_size), block, 0, stream>>>(
            input, delta.get(), params.base.get(), out, c.hidden, c.taps, c.group, side);
    }

public:
    Runtime(Rank& device, const Model& model, DFlash2Config config, size_t capacity, bool tiled_top_k)
        : c(std::move(config)), rank(device), block_rows(std::max(size_t(64), c.block_size)),
          ring(std::min(capacity, c.window) + c.block_size), feature_width(c.hidden * c.boundaries.size()),
          kv_width(c.kv_heads * c.dim), delta_width(2 * c.taps * (c.hidden / c.group)), stream(rank.stream),
          candidate_tiles(tiled_top_k ? grid(c.vocab, candidate_tile_size) : 0) {
        rank.select();
        cublasHandle_t handle = nullptr;
        check(cublasCreate(&handle), "create DFlash2 cuBLAS handle");
        blas.reset(handle);
        check(cublasSetStream(handle, stream), "bind DFlash2 cuBLAS stream");
        std::vector<unsigned char> staging(2 * 1024 * 1024);
        const auto load = [&](const std::string& name, const std::vector<size_t>& shape) {
            return rank.load(model, name, shape, staging);
        };
        conditioner = load("fc.weight", {c.hidden, feature_width});
        hidden_norm = load("hidden_norm.weight", {c.hidden});
        final_norm = load("norm.weight", {c.hidden});
        projection = load("candidate_selector.hidden_projection.weight", {c.rank, c.hidden});
        predecessor = load("candidate_selector.predecessor_codebook", {c.vocab, c.rank});
        successor = load("candidate_selector.successor_codebook", {c.vocab, c.rank});
        layers.resize(c.layers);
        for (size_t i = 0; i < c.layers; ++i) {
            const auto prefix = "layers." + std::to_string(i) + ".";
            auto& layer = layers[i];
            layer.pre = load(prefix + "input_layernorm.weight", {c.hidden});
            layer.post = load(prefix + "post_attention_layernorm.weight", {c.hidden});
            layer.q = load(prefix + "self_attn.q_proj.weight", {c.hidden, c.hidden});
            layer.k = load(prefix + "self_attn.k_proj.weight", {kv_width, c.hidden});
            layer.v = load(prefix + "self_attn.v_proj.weight", {kv_width, c.hidden});
            layer.o = load(prefix + "self_attn.o_proj.weight", {c.hidden, c.hidden});
            layer.qnorm = load(prefix + "self_attn.q_norm.weight", {c.dim});
            layer.knorm = load(prefix + "self_attn.k_norm.weight", {c.dim});
            layer.gate = load(prefix + "mlp.gate_proj.weight", {c.intermediate, c.hidden});
            layer.up = load(prefix + "mlp.up_proj.weight", {c.intermediate, c.hidden});
            layer.down = load(prefix + "mlp.down_proj.weight", {c.hidden, c.intermediate});
            const auto convolution = [&](const std::string& name) {
                return Convolution{load(prefix + name + ".base_kernel", {2, c.taps, c.hidden}),
                    load(prefix + name + ".kernel_projection.weight", {delta_width, c.hidden})};
            };
            layer.attention_conv = convolution("attention_conv");
            layer.mlp_conv = convolution("mlp_conv");
            layer.keys = allocate<BF16>(ring * kv_width);
            layer.values = allocate<BF16>(ring * kv_width);
        }
        captures = allocate<BF16>(ring * feature_width);
        context = allocate<BF16>(block_rows * c.hidden);
        residual = allocate<BF16>(c.block_size * c.hidden);
        norm = allocate<BF16>(c.block_size * c.hidden);
        conv = allocate<BF16>(c.block_size * c.hidden);
        update = allocate<BF16>(c.block_size * c.hidden);
        delta = allocate<BF16>(c.block_size * delta_width);
        if (c.qwen4) delta_float = allocate<float>(c.block_size * delta_width);
        if (c.qwen4) {
            if (c.taps != 2) throw std::invalid_argument("Qwen4 precision path requires two convolution taps");
            residual_float = allocate<float>(c.block_size * c.hidden);
            norm_float = allocate<float>(c.block_size * c.hidden);
            update_float = allocate<float>(c.block_size * c.hidden);
            gate_float = allocate<float>(c.block_size * c.intermediate);
            up_float = allocate<float>(c.block_size * c.intermediate);
            context_float = allocate<float>(block_rows * c.hidden);
            query_float = allocate<float>(c.block_size * c.hidden);
            rotated_float = allocate<float>(c.block_size * c.hidden);
            key_float = allocate<float>(block_rows * kv_width);
            value_float = allocate<float>(block_rows * kv_width);
            selector_hidden_float = allocate<float>((c.block_size - 1) * c.rank);
        }
        query = allocate<BF16>(c.block_size * c.hidden);
        rotated = allocate<BF16>(c.block_size * c.hidden);
        key = allocate<BF16>(block_rows * kv_width);
        value = allocate<BF16>(block_rows * kv_width);
        gate = allocate<BF16>(c.block_size * c.intermediate);
        up = allocate<BF16>(c.block_size * c.intermediate);
        logits = allocate<BF16>((c.block_size - 1) * c.vocab);
        selector_hidden = allocate<BF16>((c.block_size - 1) * c.rank);
        frequency = allocate<float>(c.dim / 2);
        scores = allocate<float>(c.block_size * c.heads * ring);
        unary = allocate<float>((c.block_size - 1) * c.top_k);
        outgoing = allocate<float>(c.top_k);
        coefficients = allocate<float2>(block_rows * (c.dim / 2));
        candidate_ids = allocate<int>((c.block_size - 1) * c.top_k);
        if (candidate_tiles)
            tile_ids = allocate<int>((c.block_size - 1) * c.top_k * candidate_tiles);
        predictions = allocate<int>(c.block_size - 1);
        rope_frequencies<<<grid(c.dim / 2), block, 0, stream>>>(frequency.get(), c.dim / 2, c.theta);
        check(cudaGetLastError(), "initialize DFlash2 RoPE");
    }

    ~Runtime() {
        (void)cudaSetDevice(rank.id);
        (void)cudaStreamSynchronize(stream);
    }

    size_t block_size() const { return c.block_size; }
    size_t top_k() const { return c.top_k; }
    size_t conditioned() const { return conditioned_rows; }
    // Rebuild conditioned KV from retained captures on the next proposal.
    void reset_conditioning() { materialized = 0; }
    // Diagnostic snapshot of only the valid prefix; rejected scratch is excluded.
    std::vector<uint16_t> prefix_cache(size_t position) const {
        if (position != materialized) throw std::invalid_argument("DFlash cache position is not materialized");
        rank.select();
        check(cudaStreamSynchronize(stream), "synchronize DFlash cache read");
        const size_t base=c.prefix_start(position), rows=position-base;
        std::vector<uint16_t> out(layers.size()*2*rows*kv_width);
        size_t offset=0;
        for (const auto& layer:layers) for(const BF16* source:{layer.keys.get(),layer.values.get()}) {
            size_t current=base;
            while(current<position) {
                const size_t slot=current%ring, count=std::min(position-current,ring-slot);
                check(cudaMemcpy(out.data()+offset,source+slot*kv_width,count*kv_width*sizeof(BF16),cudaMemcpyDeviceToHost), "read DFlash valid KV");
                current+=count; offset+=count*kv_width;
            }
        }
        return out;
    }

    // Trace-only bounded view, in logical order; words are FP16 for Qwen4.
    std::vector<uint16_t> diagnostic_cache(size_t from, size_t count) const {
        if(!c.qwen4 || count > 64 || count > ring) throw std::invalid_argument("invalid diagnostic draft cache range");
        rank.select(); check(cudaStreamSynchronize(stream), "synchronize diagnostic draft cache");
        std::vector<uint16_t> out(layers.size()*2*count*kv_width); size_t dst=0;
        for(const auto& layer:layers) for(const BF16* source:{layer.keys.get(),layer.values.get()}) {
            for(size_t row=0;row<count;++row) {
                check(cudaMemcpy(out.data()+dst,source+((from+row)%ring)*kv_width,kv_width*sizeof(BF16),cudaMemcpyDeviceToHost), "return diagnostic draft KV");
                dst+=kv_width;
            }
        }
        return out;
    }

    void capture_boundary(size_t boundary, size_t position, const float* hidden, size_t count = 1) {
        const auto capture_slot = std::lower_bound(c.boundaries.begin(), c.boundaries.end(), boundary);
        if (capture_slot == c.boundaries.end() || *capture_slot != boundary) return;
        capture<<<dim3(grid(c.hidden), count), block, 0, stream>>>(
            hidden, captures.get(), position, size_t(capture_slot - c.boundaries.begin()), c.hidden, feature_width, ring);
        check(cudaGetLastError(), "capture DFlash2 target boundary");
    }

    std::vector<ConditionalCandidate> conditional_candidates(size_t slot,int previous) {
        if(slot>=c.block_size-1 || previous<0 || size_t(previous)>=c.vocab)
            throw std::invalid_argument("invalid DFlash2 conditional candidate request");
        rank.select();
        if(c.qwen4) outgoing_scores_float<<<1,c.top_k*warp,0,stream>>>(selector_hidden_float.get(),predecessor.get(),successor.get(),
            candidate_ids.get(),unary.get(),outgoing.get(),previous,c.rank,int(c.top_k),slot);
        else outgoing_scores<<<1,c.top_k*warp,0,stream>>>(selector_hidden.get(),predecessor.get(),successor.get(),
            candidate_ids.get(),unary.get(),outgoing.get(),previous,c.rank,int(c.top_k),slot);
        check(cudaGetLastError(),"score DFlash2 outgoing candidates");
        std::vector<float> raw(c.top_k); std::vector<int> ids(c.top_k);
        check(cudaMemcpyAsync(raw.data(),outgoing.get(),raw.size()*sizeof(float),cudaMemcpyDeviceToHost,stream),"read conditional scores");
        check(cudaMemcpyAsync(ids.data(),candidate_ids.get()+slot*c.top_k,ids.size()*sizeof(int),cudaMemcpyDeviceToHost,stream),"read conditional candidates");
        check(cudaStreamSynchronize(stream),"finish conditional scoring");
        double maximum=-std::numeric_limits<double>::infinity();
        for(size_t i=0;i<raw.size();++i) if(ids[i]>=0 && std::isfinite(raw[i])) maximum=std::max(maximum,double(raw[i]));
        if(!std::isfinite(maximum)) throw std::runtime_error("no finite DFlash2 candidate scores");
        double sum=0; for(size_t i=0;i<raw.size();++i) if(ids[i]>=0 && std::isfinite(raw[i])) sum+=std::exp(double(raw[i])-maximum);
        const double normalizer=maximum+std::log(sum);
        std::vector<ConditionalCandidate> result;
        for(size_t i=0;i<raw.size();++i) if(ids[i]>=0 && std::isfinite(raw[i])) result.push_back({ids[i],double(raw[i])-normalizer});
        return result;
    }

    Proposal propose(int anchor, size_t position, bool trace) {
        rank.select();
        condition(position);
        const size_t count = c.block_size, slots = count - 1;
        std::vector<uint16_t> trace_layers;
        if(trace) trace_layers.resize(c.layers*count*c.hidden);
        std::vector<uint16_t> trace_stages;
        if(trace) trace_stages.resize(8*count*c.hidden);
        std::vector<uint16_t> trace_all_stages;
        if(trace) trace_all_stages.resize(c.layers*8*count*c.hidden);
        size_t trace_layer=0;
        const auto stage=[&](size_t index,const BF16* source) {
            if(trace) {
                check(cudaMemcpyAsync(trace_all_stages.data()+(trace_layer*8+index)*count*c.hidden,source,count*c.hidden*sizeof(BF16),cudaMemcpyDeviceToHost,stream), "trace DFlash layer stage");
                if(!trace_layer) check(cudaMemcpyAsync(trace_stages.data()+index*count*c.hidden,source,count*c.hidden*sizeof(BF16),cudaMemcpyDeviceToHost,stream), "trace DFlash first-layer stage");
            }
        };
        const size_t base = c.prefix_start(position), length = position - base + count;
        if constexpr (requires { rank.embed_draft(anchor, int(c.mask_token), residual.get(), c.hidden, count); }) {
            rank.embed_draft(anchor, int(c.mask_token), residual.get(), c.hidden, count);
        } else {
            embed<<<dim3(grid(c.hidden), count), block, 0, stream>>>(
                rank.embedding.get(), residual.get(), c.hidden, anchor, int(c.mask_token));
        }
        positions(position, count);
        if (c.qwen4) {
            bf16_to_f32<<<grid(count * c.hidden), block, 0, stream>>>(residual.get(), residual_float.get(), count * c.hidden);
            qwen4_precision::normalize<<<count, qwen4_precision::normalization_threads, 0, stream>>>(
                residual_float.get(), layers.front().pre.get(), norm_float.get(), norm.get(), c.hidden, c.epsilon);
        } else normalize<<<count, block, 0, stream>>>(residual.get(), layers.front().pre.get(), norm.get(), c.hidden, c.epsilon);
        for (size_t i = 0; i < layers.size(); ++i) {
            trace_layer=i; stage(0,norm.get());
            const auto& layer = layers[i];
            if (c.qwen4) {
                project_float(norm.get(), layer.attention_conv.projection.get(), delta_float.get(), count, delta_width, c.hidden);
                qwen4_precision::convolve_pack<<<dim3(grid(c.hidden), count), block, 0, stream>>>(
                    norm_float.get(), delta_float.get(), layer.attention_conv.base.get(), conv.get(), c.hidden, c.group, 0);
            } else apply_conv(layer.attention_conv, norm.get(), conv.get(), 0);
            stage(1,conv.get());
            if (c.qwen4) {
                project_float(conv.get(), layer.q.get(), query_float.get(), count, c.hidden, c.hidden);
                if (trace) f32_to_bf16<<<grid(count * c.hidden), block, 0, stream>>>(query_float.get(), query.get(), count * c.hidden);
            } else project(conv.get(), layer.q.get(), query.get(), count, c.hidden, c.hidden);
            stage(2,query.get());
            if (c.qwen4) qwen4_precision::rotate<<<dim3(c.heads, count), block, 0, stream>>>(
                query_float.get(), layer.qnorm.get(), rotated_float.get(), nullptr, coefficients.get(), c.dim, c.epsilon, 0, count);
            else normalize_rotate<<<dim3(c.heads, count), block, 0, stream>>>(
                query.get(), layer.qnorm.get(), rotated.get(), coefficients.get(), c.dim, c.epsilon, 0, count);
            write_kv(layer, conv.get(), position, count);
            if (c.qwen4) {
                qwen4_precision::scores<<<dim3(grid(length, warps), c.heads, count), warp * warps, 0, stream>>>(
                    rotated_float.get(), reinterpret_cast<const __half*>(layer.keys.get()), scores.get(), c.dim,
                    c.heads/c.kv_heads, base, length, ring, position, c.window-1, c.causal);
                qwen4_precision::attention<<<count*c.heads, block, 0, stream>>>(scores.get(),
                    reinterpret_cast<const __half*>(layer.values.get()), conv.get(), c.dim, c.kv_heads,
                    c.heads/c.kv_heads, base, length, ring);
            } else {
                attention_scores<<<dim3(grid(length, warps), c.heads, count), warp * warps, 0, stream>>>(
                    rotated.get(), layer.keys.get(), scores.get(), c.dim, c.kv_heads, c.heads / c.kv_heads,
                    base, length, ring, position, c.window - 1, c.causal);
                sm120::resident::softmax<<<count * c.heads, block, 0, stream>>>(scores.get(), length);
                attention_values<<<count * c.heads, block, 0, stream>>>(
                    scores.get(), layer.values.get(), conv.get(), c.dim, c.kv_heads, c.heads / c.kv_heads, base, length, ring);
            }
            stage(3,conv.get());
            if (c.qwen4) {
                project_float(conv.get(), layer.o.get(), update_float.get(), count, c.hidden, c.hidden);
                qwen4_precision::convolve_add<<<dim3(grid(c.hidden), count), block, 0, stream>>>(
                    update_float.get(), delta_float.get(), layer.attention_conv.base.get(), residual_float.get(), c.hidden, c.group, 1);
                qwen4_precision::normalize<<<count, qwen4_precision::normalization_threads, 0, stream>>>(
                    residual_float.get(), layer.post.get(), norm_float.get(), norm.get(), c.hidden, c.epsilon);
            } else {
                project(conv.get(), layer.o.get(), update.get(), count, c.hidden, c.hidden);
                apply_conv(layer.attention_conv, update.get(), conv.get(), 1);
                normalize<<<count, block, 0, stream>>>(
                    conv.get(), layer.post.get(), norm.get(), c.hidden, c.epsilon, residual.get());
            }
            stage(4,norm.get());
            if (c.qwen4) {
                project_float(norm.get(), layer.mlp_conv.projection.get(), delta_float.get(), count, delta_width, c.hidden);
                qwen4_precision::convolve_pack<<<dim3(grid(c.hidden), count), block, 0, stream>>>(
                    norm_float.get(), delta_float.get(), layer.mlp_conv.base.get(), conv.get(), c.hidden, c.group, 0);
            } else apply_conv(layer.mlp_conv, norm.get(), conv.get(), 0);
            stage(5,conv.get());
            if (c.qwen4) {
                project_float(conv.get(), layer.gate.get(), gate_float.get(), count, c.intermediate, c.hidden);
                project_float(conv.get(), layer.up.get(), up_float.get(), count, c.intermediate, c.hidden);
                qwen4_precision::swiglu<<<grid(count * c.intermediate), block, 0, stream>>>(
                    gate_float.get(), up_float.get(), gate.get(), count * c.intermediate);
                project_float(gate.get(), layer.down.get(), update_float.get(), count, c.hidden, c.intermediate);
                if (trace) f32_to_bf16<<<grid(count * c.hidden), block, 0, stream>>>(update_float.get(), update.get(), count * c.hidden);
            } else {
                project(conv.get(), layer.gate.get(), gate.get(), count, c.intermediate, c.hidden);
                project(conv.get(), layer.up.get(), up.get(), count, c.intermediate, c.hidden);
                swiglu<<<grid(count * c.intermediate), block, 0, stream>>>(gate.get(), up.get(), count * c.intermediate);
                project(gate.get(), layer.down.get(), update.get(), count, c.hidden, c.intermediate);
            }
            stage(6,update.get());
            const auto* weight = i + 1 == layers.size() ? final_norm.get() : layers[i + 1].pre.get();
            if (c.qwen4) {
                qwen4_precision::convolve_add<<<dim3(grid(c.hidden), count), block, 0, stream>>>(
                    update_float.get(), delta_float.get(), layer.mlp_conv.base.get(), residual_float.get(), c.hidden, c.group, 1);
                qwen4_precision::normalize<<<count, qwen4_precision::normalization_threads, 0, stream>>>(
                    residual_float.get(), weight, norm_float.get(), norm.get(), c.hidden, c.epsilon);
            } else {
                apply_conv(layer.mlp_conv, update.get(), conv.get(), 1);
                normalize<<<count, block, 0, stream>>>(conv.get(), weight, norm.get(), c.hidden, c.epsilon, residual.get());
            }
            stage(7,norm.get());
            if(trace) check(cudaMemcpyAsync(trace_layers.data()+i*count*c.hidden,norm.get(),count*c.hidden*sizeof(BF16),cudaMemcpyDeviceToHost,stream), "trace DFlash layer norms");
        }
        const auto* hidden = norm.get() + c.hidden;
        bool resident_top16 = false;
        if constexpr (requires {
            rank.project_draft_top16(hidden, slots, c.vocab, c.hidden,
                                     candidate_ids.get(), unary.get(), logits.get());
        }) {
            if (c.qwen4 && c.top_k == 16)
                resident_top16 = rank.project_draft_top16(hidden, slots, c.vocab, c.hidden,
                                                          candidate_ids.get(), unary.get(),
                                                          trace ? logits.get() : nullptr);
        }
        if (!resident_top16) {
            if constexpr (requires { rank.project_draft_logits(hidden, logits.get(), slots, c.vocab, c.hidden); }) {
                rank.project_draft_logits(hidden, logits.get(), slots, c.vocab, c.hidden);
            } else {
                project(hidden, rank.head ? rank.head.get() : rank.embedding.get(), logits.get(), slots, c.vocab, c.hidden);
            }
        }
        if(c.qwen4) project_float(hidden, projection.get(), selector_hidden_float.get(), slots, c.rank, c.hidden);
        else project(hidden, projection.get(), selector_hidden.get(), slots, c.rank, c.hidden);
        if (!resident_top16 && candidate_tiles) {
            top_candidate_tiles<<<dim3(candidate_tiles, slots), block, 0, stream>>>(
                logits.get(), tile_ids.get(), int(c.vocab), int(c.top_k));
            const int tile_entries = int(candidate_tiles * c.top_k);
            top_candidates<true><<<slots, block, 0, stream>>>(
                logits.get(), candidate_ids.get(), unary.get(), int(c.vocab), int(c.top_k), tile_ids.get(), tile_entries);
        } else if (!resident_top16) {
            top_candidates<false><<<slots, block, 0, stream>>>(
                logits.get(), candidate_ids.get(), unary.get(), int(c.vocab), int(c.top_k));
        }
        if(c.qwen4) select_path_float<<<1, c.top_k * warp, 0, stream>>>(selector_hidden_float.get(), predecessor.get(), successor.get(),
            candidate_ids.get(), unary.get(), predictions.get(), anchor, c.rank, int(c.top_k), slots);
        else select_path<<<1, c.top_k * warp, 0, stream>>>(selector_hidden.get(), predecessor.get(), successor.get(),
            candidate_ids.get(), unary.get(), predictions.get(), anchor, c.rank, int(c.top_k), slots);
        check(cudaGetLastError(), "launch DFlash2 backbone and selector");
        check(cudaStreamSynchronize(stream), "complete DFlash2 draft proposal");
        Proposal result{std::vector<int>(slots), {}, {}, {}, {}, {}, {}, {}, std::move(trace_layers), std::move(trace_stages), {}, std::move(trace_all_stages), {}, {}};
        check(cudaMemcpy(result.tokens.data(), predictions.get(), slots * sizeof(int), cudaMemcpyDeviceToHost),
              "return DFlash2 proposal IDs");
        if (std::any_of(result.tokens.begin(), result.tokens.end(), [](int id) { return id < 0; }))
            throw std::runtime_error("DFlash2 selector produced a non-finite score");
        if (trace) {
            // Bounded diagnostic capture: ordinary inference never downloads taps.
            if(c.qwen4 && position <= 64 && position < ring) {
                result.conditioning_history.resize(position * feature_width);
                check(cudaMemcpy(result.conditioning_history.data(), captures.get(), result.conditioning_history.size()*sizeof(BF16), cudaMemcpyDeviceToHost), "return DFlash2 conditioning history");
            }
            if(c.qwen4 && position+c.block_size<=64)
                result.diagnostic_kv=diagnostic_cache(0,position+c.block_size);
            result.candidates.resize(slots * c.top_k);
            check(cudaMemcpy(result.candidates.data(), candidate_ids.get(), result.candidates.size() * sizeof(int),
                             cudaMemcpyDeviceToHost), "return DFlash2 candidate IDs");
            if (position == 1) {
                result.conditioning_input.resize(feature_width);
                result.conditioned.resize(c.hidden);
                check(cudaMemcpy(result.conditioning_input.data(), captures.get(), feature_width*sizeof(BF16), cudaMemcpyDeviceToHost), "return DFlash2 conditioning input");
                check(cudaMemcpy(result.conditioned.data(), context.get(), c.hidden*sizeof(BF16), cudaMemcpyDeviceToHost), "return DFlash2 conditioned row");
            }
            result.head_input.resize(slots*c.hidden);
            check(cudaMemcpy(result.head_input.data(), hidden, result.head_input.size()*sizeof(BF16), cudaMemcpyDeviceToHost), "return DFlash2 head input");
            result.full_logits.resize(slots*c.vocab);
            check(cudaMemcpy(result.full_logits.data(), logits.get(), result.full_logits.size()*sizeof(BF16), cudaMemcpyDeviceToHost), "return DFlash2 full logits");
            result.unary.resize(slots*c.top_k);
            result.selector_hidden.resize(slots*c.rank);
            check(cudaMemcpy(result.unary.data(), unary.get(), result.unary.size()*sizeof(float), cudaMemcpyDeviceToHost), "return DFlash2 candidate scores");
            if(c.qwen4) {
                result.selector_hidden_f32.resize(slots*c.rank);
                check(cudaMemcpy(result.selector_hidden_f32.data(), selector_hidden_float.get(), result.selector_hidden_f32.size()*sizeof(float), cudaMemcpyDeviceToHost), "return FP32 DFlash2 selector features");
                f32_to_bf16<<<grid(slots*c.rank), block, 0, stream>>>(selector_hidden_float.get(), selector_hidden.get(), slots*c.rank);
                check(cudaStreamSynchronize(stream), "complete selector trace conversion");
            }
            check(cudaMemcpy(result.selector_hidden.data(), selector_hidden.get(), result.selector_hidden.size()*sizeof(uint16_t), cudaMemcpyDeviceToHost), "return DFlash2 selector features");
        }
        return result;
    }
};

} // namespace sm120::resident::dflash2
