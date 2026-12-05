#pragma once

#include "../model_formats/fouroversix.hpp"

#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace sm120::fouroversix {

struct DeviceCandidate {
    std::uint8_t data[group_width / 2];
    std::uint8_t scale;
    float error;
};

__device__ inline float reconstruction_error(float q, float scale, float maximum, float source) {
    const float restored = __fdiv_rn(q * scale * maximum, scale_denominator);
    const float difference = restored - source;
    return difference * difference;
}

__device__ inline DeviceCandidate activation_candidate(const float* source, TensorScale global, float scale) {
    DeviceCandidate result{};
    const __nv_fp8_e4m3 e4m3(scale);
    result.scale = e4m3.__x;
    const float rounded = float(e4m3);
    const float inverse = rounded > 0 ? __fdiv_rn(1.0f, global.decode * rounded) : 0.0f;
#pragma unroll
    for (std::size_t pair = 0; pair < group_width / 2; ++pair) {
        const float lo = source[pair * 2];
        const float hi = source[pair * 2 + 1];
        const auto fp4 = __nv_fp4x2_e2m1(make_float2(lo * inverse, hi * inverse));
        const auto decoded = static_cast<float2>(fp4);
        result.data[pair] = rounded > 0 ? fp4.__x : 0;
        result.error = __fadd_rn(result.error, reconstruction_error(decoded.x, rounded, global.maximum, lo));
        result.error = __fadd_rn(result.error, reconstruction_error(decoded.y, rounded, global.maximum, hi));
    }
    return result;
}

// Pack one contiguous activation row using the cuBLASLt vector-16 scale layout.
// The caller initializes the unused rows of the scale tiles to zero.
static __global__ void pack_activation_kernel(std::uint8_t* payload, std::uint8_t* scales,
                                               const float* source, std::size_t width, TensorScale global) {
    const std::size_t group = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (group >= width / group_width) return;
    const float* values = source + group * group_width;
    float peak = 0;
#pragma unroll
    for (std::size_t i = 0; i < group_width; ++i)
        peak = fmaxf(peak, fabsf(values[i]));

    DeviceCandidate result{};
    if (peak > 0) {
        const float scale_six = __fdiv_rn(peak, 6.0f) * global.encode;
        const auto six = activation_candidate(values, global, scale_six);
        const auto four = activation_candidate(values, global, scale_six * 1.5f);
        result = four.error < six.error ? four : six;
    }
    scales[group / 4 * 512 + group % 4] = result.scale;
#pragma unroll
    for (std::size_t i = 0; i < group_width / 2; ++i)
        payload[group * group_width / 2 + i] = result.data[i];
}

inline cudaError_t pack_activation(void* payload, void* scales, const void* source,
                                   std::size_t width, TensorScale global) {
    constexpr unsigned threads = 128;
    const auto blocks = static_cast<unsigned>((width / group_width + threads - 1) / threads);
    pack_activation_kernel<<<blocks, threads>>>(static_cast<std::uint8_t*>(payload),
                                                static_cast<std::uint8_t*>(scales),
                                                static_cast<const float*>(source), width, global);
    return cudaGetLastError();
}

} // namespace sm120::fouroversix
