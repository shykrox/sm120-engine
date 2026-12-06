#pragma once

#include "kernels.cuh"

namespace sm120::resident {

// Partition output is [query, head, part, dim + 2]: local max, sum, and PV numerator.
__global__ void partition_causal_attention(const float* query, const float* keys,
                                           const float* values, float* partial,
                                           size_t dim, size_t kv_heads, size_t group_size,
                                           size_t base_position, size_t tile) {
    const size_t head = blockIdx.y, row = blockIdx.z, part = blockIdx.x;
    const size_t first = part * tile, length = base_position + row + 1;
    const size_t n = first < length ? (tile < length - first ? tile : length - first) : 0;
    float* dest = partial + ((row * gridDim.y + head) * gridDim.x + part) * (dim + 2);
    if (!n) {
        if (threadIdx.x == 0) {
            dest[0] = -CUDART_INF_F;
            dest[1] = 0.0f;
        }
        return;
    }
    const size_t kv_head = head / group_size;
    const float* q = query + (row * gridDim.y + head) * dim;
    const unsigned lane = threadIdx.x % warp;
    extern __shared__ float probabilities[];
    __shared__ float reduction[block / warp];
    for (size_t t = threadIdx.x / warp; t < n; t += block / warp) {
        const float* key = keys + ((first + t) * kv_heads + kv_head) * dim;
        float product = 0.0f;
        for (size_t d = lane; d < dim; d += warp) product = fmaf(q[d], key[d], product);
        product = warp_reduce(product);
        if (!lane) probabilities[t] = product * rsqrtf(float(dim));
    }
    __syncthreads();
    float maximum = -CUDART_INF_F;
    for (size_t t = threadIdx.x; t < n; t += block) maximum = fmaxf(maximum, probabilities[t]);
    maximum = block_reduce<true>(maximum, reduction);
    float sum = 0.0f;
    for (size_t t = threadIdx.x; t < n; t += block) {
        const float p = expf(probabilities[t] - maximum);
        sum += p;
        probabilities[t] = p;
    }
    sum = block_reduce(sum, reduction);
    if (threadIdx.x == 0) {
        dest[0] = maximum;
        dest[1] = sum;
    }
    for (size_t d = threadIdx.x; d < dim; d += block) {
        float numerator = 0.0f;
        for (size_t t = 0; t < n; ++t)
            numerator = fmaf(probabilities[t], values[((first + t) * kv_heads + kv_head) * dim + d], numerator);
        dest[d + 2] = numerator;
    }
}

__global__ void merge_causal_attention(const float* partial, float* output, size_t dim,
                                       size_t parts) {
    const size_t row_head = size_t(blockIdx.y) * gridDim.x + blockIdx.x;
    const float* first = partial + row_head * parts * (dim + 2);
    __shared__ float coefficient[32], inverse;
    if (threadIdx.x == 0) {
        float maximum = first[0];
        for (size_t p = 1; p < parts; ++p) maximum = fmaxf(maximum, first[p * (dim + 2)]);
        float sum = 0.0f;
        for (size_t p = 0; p < parts; ++p) {
            const float* entry = first + p * (dim + 2);
            coefficient[p] = expf(entry[0] - maximum);
            sum = fmaf(coefficient[p], entry[1], sum);
        }
        inverse = 1.0f / sum;
    }
    __syncthreads();
    for (size_t d = threadIdx.x; d < dim; d += block) {
        float value = 0.0f;
        for (size_t p = 0; p < parts; ++p) {
            if (coefficient[p] != 0.0f)
                value = fmaf(coefficient[p], first[p * (dim + 2) + d + 2], value);
        }
        output[row_head * dim + d] = value * inverse;
    }
}

constexpr size_t attention_parts(size_t length) {
    const size_t count = (length + 255) / 256;
    return count < 32 ? count : 32;
}

} // namespace sm120::resident
