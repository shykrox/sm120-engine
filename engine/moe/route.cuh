#pragma once

#include <cuda_runtime.h>
#include <math_constants.h>

namespace sm120::moe {

// One row of raw router scores per token. Output weights are normalized over
// the selected experts. Invalid rows are reported through the device status.
template<unsigned Experts, unsigned Selected>
__global__ void select_experts(const float* logits, int* experts, float* weights, int* status) {
    static_assert(Experts && !(Experts & (Experts - 1)) && Experts <= 1024);
    static_assert(Selected && Selected <= Experts);
    __shared__ float scores[Experts];
    __shared__ unsigned candidates[Experts];
    __shared__ float selected_scores[Selected];
    __shared__ int invalid;

    const unsigned lane = threadIdx.x;
    const unsigned row = blockIdx.x;
    const float score = logits[size_t(row) * Experts + lane];
    if (!lane) invalid = 0;
    __syncthreads();
    if (!isfinite(score)) atomicExch(&invalid, 1);
    scores[lane] = score;
    __syncthreads();
    if (invalid) {
        if (!lane) status[row] = 1;
        if (lane < Selected) {
            experts[size_t(row) * Selected + lane] = -1;
            weights[size_t(row) * Selected + lane] = 0;
        }
        return;
    }
    for (unsigned rank = 0; rank < Selected; ++rank) {
        candidates[lane] = lane;
        __syncthreads();
        for (unsigned stride = Experts / 2; stride; stride /= 2) {
            if (lane < stride) {
                unsigned current = candidates[lane], other = candidates[lane + stride];
                if (scores[other] > scores[current] ||
                    (scores[other] == scores[current] && other < current))
                    candidates[lane] = other;
            }
            __syncthreads();
        }
        if (!lane) {
            const unsigned winner = candidates[0];
            experts[size_t(row) * Selected + rank] = int(winner);
            selected_scores[rank] = scores[winner];
            scores[winner] = -CUDART_INF_F;
        }
        __syncthreads();
    }
    if (!lane) {
        status[row] = 0;
        const float maximum = selected_scores[0];
        float sum = 0;
        for (unsigned rank = 0; rank < Selected; ++rank) {
            selected_scores[rank] = expf(selected_scores[rank] - maximum);
            sum += selected_scores[rank];
        }
        for (unsigned rank = 0; rank < Selected; ++rank)
            weights[size_t(row) * Selected + rank] = selected_scores[rank] / sum;
    }
}


// Stable per-expert grouping for a small verification block. Each expert
// owns one row of capacity tokens; a route can appear at most once per token.
template<unsigned Experts, unsigned Selected>
__global__ void group_routes(const int* experts, const float* weights, unsigned tokens,
                             unsigned* counts, unsigned* positions, float* routed_weights, unsigned* route_slots) {
    const unsigned expert = blockIdx.x * blockDim.x + threadIdx.x;
    if (expert >= Experts) return;
    unsigned count = 0;
    for (unsigned token = 0; token < tokens; ++token) {
        for (unsigned index = 0; index < Selected; ++index) {
            const size_t route = size_t(token) * Selected + index;
            if (experts[route] == int(expert)) {
                const size_t slot = size_t(expert) * tokens + count++;
                positions[slot] = token;
                route_slots[route] = unsigned(slot);
                routed_weights[slot] = weights[route];
                break;
            }
        }
    }
    counts[expert] = count;
}


// Expert output uses the same fixed grouped slots returned by group_routes.
// The shared branch is supplied separately and gated by its router logit.
template<unsigned Selected>
__global__ void combine_routes(const unsigned* route_slots, const float* route_weights,
                               const int* status, const float* expert_output, const float* shared_output,
                               const float* shared_logits, unsigned width, float* output) {
    const unsigned channel = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned token = blockIdx.y;
    if (channel >= width) return;
    const size_t element = size_t(token) * width + channel;
    if (status[token]) {
        output[element] = 0;
        return;
    }
    float value = 0;
    for (unsigned index = 0; index < Selected; ++index) {
        const size_t route = size_t(token) * Selected + index;
        value = fmaf(route_weights[route], expert_output[size_t(route_slots[route]) * width + channel], value);
    }
    const float gate = 1.0f / (1.0f + expf(-shared_logits[token]));
    output[element] = fmaf(gate, shared_output[element], value);
}

}
