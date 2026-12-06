#pragma once

#include "kernels.cuh"

namespace sm120::resident {

// The block axis is the speculative input position. Each row is independent in
// RMS, projection, and MLP work; attention alone is causal across that axis.
__global__ void embed_block(const BF16* table, float* out, size_t width,
                            const int* tokens, size_t count) {
    const size_t token = blockIdx.y;
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (token < count && i < width)
        out[token * width + i] = __bfloat162float(table[size_t(tokens[token]) * width + i]);
}

__global__ void rope_coefficients_block(const float* frequency, float2* coefficients,
                                        size_t half_dim, size_t base_position) {
    const size_t token = blockIdx.y;
    const size_t j = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (j < half_dim) {
        float s, c;
        sincosf(float(base_position + token) * frequency[j], &s, &c);
        coefficients[token * half_dim + j] = make_float2(c, s);
    }
}

__global__ void linear_block(const float* x, const BF16* weight, float* y,
                             size_t rows, size_t width) {
    const size_t token = blockIdx.y;
    const size_t row = size_t(blockIdx.x) * warps + threadIdx.x / warp;
    if (row < rows)
        project_row(x + token * width, weight, y + token * rows, row, width);
}

__global__ void pack_bf16_block(const float* source, BF16* target, BF16* low, size_t elements) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    const float value = source[i];
    const BF16 high = __float2bfloat16_rn(value);
    target[i] = high;
    if (low) low[i] = __float2bfloat16_rn(value - __bfloat162float(high));
}

__global__ void linear_fused_block(const float* x, size_t width,
                                   ProjectionRows first, ProjectionRows second,
                                   ProjectionRows third = {}) {
    const size_t token = blockIdx.y;
    size_t row = size_t(blockIdx.x) * warps + threadIdx.x / warp;
    if (row < first.rows) {
        project_row(x + token * width, first.weight, first.output + token * first.rows, row, width);
        return;
    }
    row -= first.rows;
    if (row < second.rows) {
        project_row(x + token * width, second.weight, second.output + token * second.rows, row, width);
        return;
    }
    row -= second.rows;
    if (row < third.rows)
        project_row(x + token * width, third.weight, third.output + token * third.rows, row, width);
}

__global__ void rms_block(const float* x, const BF16* weight, float* y,
                          size_t width, float epsilon) {
    __shared__ float work[block / warp];
    const size_t token = blockIdx.y;
    const float* row = x + token * width;
    const float inv = rms_scale(row, width, epsilon, work);
    for (size_t i = threadIdx.x; i < width; i += block)
        y[token * width + i] = row[i] * inv * __bfloat162float(weight[i]);
}

__global__ void prepare_heads_block(float* query, const float* key,
                                    const BF16* qnorm, const BF16* knorm,
                                    float* key_cache, const float2* coefficients,
                                    size_t dim, size_t heads, size_t kv_heads,
                                    size_t base_position, float epsilon) {
    const size_t token = blockIdx.y;
    const bool is_query = blockIdx.x < heads;
    const size_t head = is_query ? blockIdx.x : blockIdx.x - heads;
    const float* x = (is_query ? query + token * heads * dim : key + token * kv_heads * dim) + head * dim;
    const BF16* weight = is_query ? qnorm : knorm;
    float* out = is_query
        ? query + (token * heads + head) * dim
        : key_cache + ((base_position + token) * kv_heads + head) * dim;
    __shared__ float work[block / warp];
    const float inv = rms_scale(x, dim, epsilon, work);
    const float2* token_coefficients = coefficients + token * (dim / 2);
    for (size_t j = threadIdx.x; j < dim / 2; j += block) {
        const size_t other = j + dim / 2;
        const float a = x[j] * inv * __bfloat162float(weight[j]);
        const float b = x[other] * inv * __bfloat162float(weight[other]);
        const float2 cs = token_coefficients[j];
        out[j] = a * cs.x - b * cs.y;
        out[other] = b * cs.x + a * cs.y;
    }
}

template<class Cache>
__global__ void attention_scores_block(const float* query, const Cache* key_cache,
                                       float* scores, size_t dim, size_t kv_heads,
                                       size_t group_size, size_t capacity,
                                       size_t base_position) {
    const size_t head = blockIdx.y;
    const size_t query_token = blockIdx.z;
    const size_t token = size_t(blockIdx.x) * warps + threadIdx.x / warp;
    const size_t length = base_position + query_token + 1;
    if (token >= length) return;
    const unsigned lane = threadIdx.x % warp;
    const float* q = query + (query_token * gridDim.y + head) * dim;
    const size_t key = (token * kv_heads + head / group_size) * dim;
    float sum = 0;
    for (size_t i = lane; i < dim; i += warp)
        sum = fmaf(q[i], cached(key_cache, key + i), sum);
    sum = warp_reduce(sum);
    if (!lane)
        scores[(query_token * gridDim.y + head) * capacity + token] = sum * rsqrtf(float(dim));
}

__global__ void softmax_block(float* scores, size_t capacity, size_t base_position) {
    const size_t token = blockIdx.y;
    const size_t head = blockIdx.x;
    const size_t length = base_position + token + 1;
    float* row = scores + (token * gridDim.x + head) * capacity;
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
__global__ void attention_values_block(const float* scores, const Cache* value_cache,
                                       float* out, size_t dim, size_t kv_heads,
                                       size_t group_size, size_t capacity,
                                       size_t base_position) {
    const size_t head = blockIdx.x;
    const size_t query_token = blockIdx.y;
    const size_t length = base_position + query_token + 1;
    const float* row = scores + (query_token * gridDim.x + head) * capacity;
    const size_t value = head / group_size * dim;
    for (size_t d = threadIdx.x; d < dim; d += block) {
        float sum = 0;
        for (size_t t = 0; t < length; ++t)
            sum = fmaf(row[t], cached(value_cache, value + t * kv_heads * dim + d), sum);
        out[(query_token * gridDim.x + head) * dim + d] = sum;
    }
}

__global__ void swiglu_block(float* gate, const float* up, size_t width, size_t count) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = width * count;
    if (i < total) gate[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i];
}

__global__ void greedy_block(const float* logits, int vocab, int* result, size_t count) {
    __shared__ float scores[block];
    __shared__ int ids[block];
    const int lane = threadIdx.x;
    const size_t token = blockIdx.x;
    const float* row = logits + token * vocab;
    float best = -CUDART_INF_F;
    int id = vocab;
    for (int i = lane; i < vocab; i += block) {
        const float score = row[i];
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
    if (!lane && token < count) result[token] = ids[0];
}

} // namespace sm120::resident
