#pragma once

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace sm120::nvfp4_cuda {

inline constexpr std::size_t row_tile = 128;
inline constexpr std::size_t column_tile = 64;
inline constexpr std::size_t group_width = 16;
inline constexpr std::size_t scale_tile_bytes = row_tile * column_tile / group_width;

static __global__ void pack(std::uint8_t* payload, std::uint8_t* scales, const float* source,
                     std::size_t rows, std::size_t width, float tensor_scale, bool round_bf16) {
    const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t groups_per_row = width / group_width;
    if (index >= rows * groups_per_row) return;

    const std::size_t row = index / groups_per_row;
    const std::size_t group = index % groups_per_row;
    const std::size_t base = index * group_width;
    float values[group_width];
    float maximum = 0.0f;
#pragma unroll
    for (std::size_t i = 0; i < group_width; ++i) {
        float value = source[base + i];
        if (round_bf16) value = __bfloat162float(__float2bfloat16_rn(value));
        values[i] = value / tensor_scale;
        maximum = fmaxf(maximum, fabsf(values[i]));
    }
    const __nv_fp8_e4m3 scale(maximum / 6.0f);
    const float rounded_scale = float(scale);
    const float inverse_scale = rounded_scale > 0.0f ? 1.0f / rounded_scale : 0.0f;
    const std::size_t tile = (row / row_tile) * (width / column_tile) + group / 4;
    const std::size_t within_tile = (row % 32) * 16 + (row % row_tile / 32) * 4 + group % 4;
    scales[tile * scale_tile_bytes + within_tile] = scale.__x;
#pragma unroll
    for (std::size_t i = 0; i < group_width; i += 2)
        payload[(base + i) / 2] = __nv_fp4x2_e2m1(make_float2(values[i] * inverse_scale,
                                                           values[i + 1] * inverse_scale)).__x;
}

}
