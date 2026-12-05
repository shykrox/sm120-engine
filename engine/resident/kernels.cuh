#pragma once

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace sm120::resident {

using BF16 = __nv_bfloat16;
constexpr int warp = 32;
constexpr int warps = 4;
constexpr int block = 256;
constexpr int nvfp4_group = 16;

struct DecodeStep {
    size_t position;
    int token;
};

__global__ void set_decode_step(DecodeStep* step, size_t position, int token) {
    *step = {position, token};
}

struct NVFP4Block {
    __nv_fp4x2_storage_t values[nvfp4_group / 2];
    __nv_fp8_e4m3 scale;
};
static_assert(sizeof(NVFP4Block) == 9);

__device__ void quantize_block(const float* x, NVFP4Block& out) {
    float maximum = 0;
    bool finite = true;
    for (int j = 0; j < nvfp4_group; ++j) {
        finite &= isfinite(x[j]);
        maximum = fmaxf(maximum, fabsf(x[j]));
    }
    // Global scale is 1. E4M3FN's smallest positive subnormal is 2^-9.
    const float scale = maximum > 0 ? fmaxf(maximum / 6.0f, 0x1p-9f) : 0;
    out.scale = __nv_fp8_e4m3(finite ? scale : CUDART_NAN_F);
    const float rounded = float(out.scale);
    const float inverse = finite && rounded > 0 ? 1.0f / rounded : 0;
    for (int j = 0; j < nvfp4_group; j += 2)
        out.values[j / 2] = __nv_fp4x2_e2m1(make_float2(x[j] * inverse, x[j + 1] * inverse)).__x;
}

__global__ void store_nvfp4(const float* key, const float* value, NVFP4Block* keys, NVFP4Block* values,
                            size_t groups) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= groups) return;
    if (keys) quantize_block(key + i * nvfp4_group, keys[i]);
    if (values) quantize_block(value + i * nvfp4_group, values[i]);
}

__device__ float cached(const float* cache, size_t i) { return cache[i]; }

__device__ float cached(const NVFP4Block* cache, size_t i) {
    const NVFP4Block& group = cache[i / nvfp4_group];
    const auto pair = group.values[i % nvfp4_group / 2];
    __nv_fp4_e2m1 value;
    value.__x = (pair >> (4 * (i % 2))) & 0x0F;
    return float(value) * float(group.scale);
}

template<bool Maximum = false>
__device__ float warp_reduce(float value) {
    for (int d = warp / 2; d; d /= 2) {
        const float other = __shfl_down_sync(0xffffffffu, value, d);
        value = Maximum ? fmaxf(value, other) : value + other;
    }
    return value;
}

template<bool Maximum = false>
__device__ float block_reduce(float value, float* work) {
    const unsigned lane = threadIdx.x % warp;
    const unsigned group = threadIdx.x / warp;
    value = warp_reduce<Maximum>(value);
    if (!lane) work[group] = value;
    __syncthreads();
    if (!group) {
        value = lane < block / warp ? work[lane] : (Maximum ? -CUDART_INF_F : 0.0f);
        value = warp_reduce<Maximum>(value);
        if (!lane) work[0] = value;
    }
    __syncthreads();
    value = work[0];
    __syncthreads();
    return value;
}

__global__ void embed(const BF16* table, float* out, size_t width, int token, const DecodeStep* step = nullptr) {
    if (step) token = step->token;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < width) out[i] = __bfloat162float(table[size_t(token) * width + i]);
}

__device__ __forceinline__ void project_row(const float* x, const BF16* weight, float* y,
                                           size_t row, size_t width) {
    const unsigned lane = threadIdx.x % warp;
    const auto* w = weight + row * width;
    float sum = 0;
    for (size_t i = lane; i < width; i += warp)
        sum = fmaf(__bfloat162float(w[i]), x[i], sum);
    sum = warp_reduce(sum);
    if (!lane) y[row] = sum;
}

__global__ void linear(const float* x, const BF16* weight, float* y, size_t rows, size_t width,
                       const DecodeStep* step = nullptr) {
    if (step) y += step->position * rows;
    const size_t row = size_t(blockIdx.x) * warps + threadIdx.x / warp;
    if (row < rows) project_row(x, weight, y, row, width);
}

struct ProjectionRows {
    const BF16* weight = nullptr;
    float* output = nullptr;
    size_t rows = 0;
};

__global__ void linear_fused(const float* x, size_t width,
                             ProjectionRows first, ProjectionRows second, ProjectionRows third,
                             const DecodeStep* value_step = nullptr) {
    if (value_step) third.output += value_step->position * third.rows;
    size_t row = size_t(blockIdx.x) * warps + threadIdx.x / warp;
    if (row < first.rows) {
        project_row(x, first.weight, first.output, row, width);
        return;
    }
    row -= first.rows;
    if (row < second.rows) {
        project_row(x, second.weight, second.output, row, width);
        return;
    }
    row -= second.rows;
    if (row < third.rows) project_row(x, third.weight, third.output, row, width);
}

__device__ float rms_scale(const float* x, size_t width, float epsilon, float* work) {
    float sum = 0;
    for (size_t i = threadIdx.x; i < width; i += block)
        sum = fmaf(x[i], x[i], sum);
    return rsqrtf(block_reduce(sum, work) / float(width) + epsilon);
}

__global__ void rms(const float* x, const BF16* weight, float* y, size_t width, float epsilon) {
    __shared__ float work[block / warp];
    const float inv = rms_scale(x, width, epsilon, work);
    for (size_t i = threadIdx.x; i < width; i += block)
        y[i] = x[i] * inv * __bfloat162float(weight[i]);
}

__global__ void rope_frequencies(float* frequency, size_t half_dim, float theta) {
    const size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j < half_dim) frequency[j] = powf(theta, -float(j) / float(half_dim));
}

__global__ void rope_coefficients(const float* frequency, float2* coefficients,
                                  size_t half_dim, size_t position, const DecodeStep* step = nullptr) {
    if (step) position = step->position;
    const size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j < half_dim) {
        float s, c;
        sincosf(float(position) * frequency[j], &s, &c);
        coefficients[j] = make_float2(c, s);
    }
}

__global__ void prepare_heads(float* q, const float* k, const BF16* qnorm, const BF16* knorm,
                              float* key_slot, const float2* coefficients, size_t dim,
                              size_t heads, float epsilon, const DecodeStep* step = nullptr) {
    if (step) key_slot += step->position * (gridDim.x - heads) * dim;
    const bool is_query = blockIdx.x < heads;
    const size_t head = is_query ? blockIdx.x : blockIdx.x - heads;
    const float* x = (is_query ? q : k) + head * dim;
    const BF16* weight = is_query ? qnorm : knorm;
    float* out = (is_query ? q : key_slot) + head * dim;
    __shared__ float work[block / warp];
    const float inv = rms_scale(x, dim, epsilon, work);
    for (size_t j = threadIdx.x; j < dim / 2; j += block) {
        const size_t other = j + dim / 2;
        const float a = x[j] * inv * __bfloat162float(weight[j]);
        const float b = x[other] * inv * __bfloat162float(weight[other]);
        const float2 cs = coefficients[j];
        out[j] = a * cs.x - b * cs.y;
        out[other] = b * cs.x + a * cs.y;
    }
}

template<class Cache>
__global__ void attention_scores(const float* q, const Cache* key_cache, float* scores,
                                 size_t dim, size_t kv_heads, size_t group_size, size_t length,
                                 const DecodeStep* step = nullptr) {
    if (step) length = step->position + 1;
    const size_t head = blockIdx.y;
    const size_t token = size_t(blockIdx.x) * warps + threadIdx.x / warp;
    if (token >= length) return;
    const unsigned lane = threadIdx.x % warp;
    const float* query = q + head * dim;
    const size_t key = (token * kv_heads + head / group_size) * dim;
    float sum = 0;
    for (size_t i = lane; i < dim; i += warp)
        sum = fmaf(query[i], cached(key_cache, key + i), sum);
    sum = warp_reduce(sum);
    if (!lane) scores[head * length + token] = sum * rsqrtf(float(dim));
}

__global__ void softmax(float* scores, size_t length, const DecodeStep* step = nullptr) {
    if (step) length = step->position + 1;
    float* row = scores + size_t(blockIdx.x) * length;
    __shared__ float work[block / warp];
    float largest = -CUDART_INF_F;
    for (size_t i = threadIdx.x; i < length; i += block) largest = fmaxf(largest, row[i]);
    largest = block_reduce<true>(largest, work);
    float sum = 0;
    for (size_t i = threadIdx.x; i < length; i += block) {
        const float s = expf(row[i] - largest);
        row[i] = s;
        sum += s;
    }
    const float inv = 1.0f / block_reduce(sum, work);
    for (size_t i = threadIdx.x; i < length; i += block) row[i] *= inv;
}

template<class Cache>
__global__ void attention_values(const float* scores, const Cache* value_cache, float* out,
                                 size_t dim, size_t kv_heads, size_t group_size, size_t length,
                                 const DecodeStep* step = nullptr) {
    if (step) length = step->position + 1;
    const size_t head = blockIdx.x;
    const float* row = scores + head * length;
    const size_t value = head / group_size * dim;
    for (size_t d = threadIdx.x; d < dim; d += block) {
        float sum = 0;
        for (size_t t = 0; t < length; ++t)
            sum = fmaf(row[t], cached(value_cache, value + t * kv_heads * dim + d), sum);
        out[head * dim + d] = sum;
    }
}

__global__ void add_residual(float* x, const float* update, size_t width) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < width) x[i] += update[i];
}

__global__ void swiglu(float* gate, const float* up, size_t width) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < width) gate[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i];
}

__device__ bool better(float score, int id, float best_score, int best_id) {
    return score > best_score || (score == best_score && id < best_id);
}

__global__ void greedy(const float* logits, int vocab, int* result) {
    __shared__ float scores[block];
    __shared__ int ids[block];
    const int lane = threadIdx.x;
    float best = -CUDART_INF_F;
    int id = vocab;
    for (int i = lane; i < vocab; i += block) {
        const float score = logits[i];
        if (!isfinite(score)) {
            best = CUDART_INF_F;
            id = -1;
        } else if (better(score, i, best, id)) {
            best = score;
            id = i;
        }
    }
    scores[lane] = best;
    ids[lane] = id;
    __syncthreads();
    for (int offset = block / 2; offset; offset /= 2) {
        if (lane < offset && better(scores[lane + offset], ids[lane + offset], scores[lane], ids[lane])) {
            scores[lane] = scores[lane + offset];
            ids[lane] = ids[lane + offset];
        }
        __syncthreads();
    }
    if (!lane) *result = ids[0];
}

}
