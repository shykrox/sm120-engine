#include "qwen4_experts_w4a4.cuh"
#include "nvfp4_pack.cuh"

#include <cfloat>
#include <limits>

namespace sm120 {
namespace {

using nvfp4_cuda::column_tile;
using nvfp4_cuda::group_width;
using nvfp4_cuda::row_tile;
using nvfp4_cuda::scale_tile_bytes;

constexpr unsigned warp_size = 32;
constexpr unsigned quantize_threads = 128;
constexpr unsigned projection_warps = 4;
constexpr unsigned mma_rows = 16;

__device__ float warp_max(float value) {
    for (unsigned offset = warp_size / 2; offset; offset /= 2)
        value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
    return value;
}

__global__ void quantize_activation(const __nv_bfloat16* input, Qwen4W4A4Activation packed,
                                     size_t columns) {
    __shared__ float maxima[quantize_threads / warp_size];
    __shared__ float inverse_factor;
    const size_t groups = columns / group_width;
    const unsigned lane = threadIdx.x % warp_size;
    const unsigned warp = threadIdx.x / warp_size;
    const size_t vector = blockIdx.x;
    const auto* source = input + vector * columns;

    float local_max = 0;
    for (size_t column = threadIdx.x; column < columns; column += blockDim.x)
        local_max = fmaxf(local_max, fabsf(__bfloat162float(source[column])));
    local_max = warp_max(local_max);
    if (lane == 0)
        maxima[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        const float maximum = warp_max(lane < quantize_threads / warp_size ? maxima[lane] : 0.F);
        if (lane == 0) {
            // E2M1 covers ±6 and unsigned E4M3FN covers [0,448].
            const float factor = maximum > 0.F ? fmaxf(maximum / (6.F * 448.F), FLT_MIN) : 1.F;
            packed.factors[vector] = factor;
            inverse_factor = 1.F / factor;
        }
    }
    __syncthreads();

    for (size_t group = threadIdx.x; group < groups; group += blockDim.x) {
        const size_t column = group * group_width;
        float values[group_width];
        float maximum = 0;
#pragma unroll
        for (size_t i = 0; i < group_width; ++i) {
            values[i] = __bfloat162float(source[column + i]) * inverse_factor;
            maximum = fmaxf(maximum, fabsf(values[i]));
        }
        const __nv_fp8_e4m3 scale(maximum / 6.F);
        packed.scales[vector * groups + group] = scale.__x;
        const float rounded_scale = float(scale);
        const float inverse_scale = rounded_scale > 0.F ? 1.F / rounded_scale : 0.F;
#pragma unroll
        for (size_t i = 0; i < group_width; i += 2) {
            const auto code = __nv_fp4x2_e2m1(make_float2(values[i] * inverse_scale,
                                                         values[i + 1] * inverse_scale));
            packed.codes[(vector * columns + column + i) / 2] = code.__x;
        }
    }
}

template<bool GateUp>
__global__ void routed_w4a4(const unsigned char* banks, const Qwen4RoutedMatrix* matrices,
                            const uint32_t* experts, Qwen4W4A4Activation packed, float* output,
                            size_t rows, size_t columns) {
    const unsigned group = threadIdx.x % warp_size / 4;
    const unsigned lane = threadIdx.x % 4;
    const size_t first_row = (size_t(blockIdx.x) * projection_warps + threadIdx.x / warp_size) * mma_rows;
    if (first_row >= rows)
        return;

    const size_t selection = GateUp ? blockIdx.y / 2 : blockIdx.y;
    const size_t term = GateUp ? blockIdx.y % 2 : 2;
    const auto matrix = matrices[experts[selection] * 3 + term];
    const size_t vector = GateUp ? 0 : selection;
    const size_t stride = columns / 2;
    const size_t row = first_row + group;
    const auto* a0 = reinterpret_cast<const uint32_t*>(banks + matrix.code_offset + row * stride);
    const auto* a1 = a0 + 8 * stride / sizeof(uint32_t);
    const auto* b = reinterpret_cast<const uint32_t*>(packed.codes + vector * stride);
    const auto* scale_b = reinterpret_cast<const uint32_t*>(
        packed.scales + vector * (columns / group_width));

    // Selector {0,0}: quad lanes 0 and 1 supply the four K16 scales for
    // their respective A rows. Within each 128-row tile, four K16 scales
    // already occupy one contiguous little-endian word in the source pack.
    const size_t scale_row = row + 8 * (lane % 2);
    const size_t tiles_k = columns / column_tile;
    const auto* scale_a = reinterpret_cast<const uint32_t*>(
        banks + matrix.scale_offset + scale_row / row_tile * tiles_k * scale_tile_bytes +
        (scale_row % 32) * 16 + (scale_row % row_tile / 32) * 4);
    const uint16_t selector = 0;
    float d0 = 0.F, d1 = 0.F, d2 = 0.F, d3 = 0.F;
    for (size_t tile = 0; tile < tiles_k; ++tile) {
        const size_t word = tile * 8 + lane;
        // All eight B columns take the same decode vector. Only the first
        // column's accumulators are written, by quad lane 0.
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
            "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9},"
            " {%0, %1, %2, %3}, {%10}, {%12, %12}, {%11}, {%12, %12};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0[word]), "r"(a1[word]), "r"(a0[word + 4]), "r"(a1[word + 4]),
              "r"(b[word]), "r"(b[word + 4]),
              "r"(scale_a[tile * (scale_tile_bytes / sizeof(uint32_t))]), "r"(scale_b[tile]), "h"(selector));
    }
    if (lane == 0) {
        const float divisor = *reinterpret_cast<const float*>(banks + matrix.divisor_offset);
        const float factor = packed.factors[vector];
        auto* result = output + size_t(blockIdx.y) * rows + row;
        result[0] = __bfloat162float(__float2bfloat16_rn(d0 / divisor * factor));
        result[8] = __bfloat162float(__float2bfloat16_rn(d2 / divisor * factor));
    }
}

} // namespace

cudaError_t qwen4_w4a4_quantize(const __nv_bfloat16* input, Qwen4W4A4Activation packed,
                               size_t columns, size_t vectors, cudaStream_t stream) {
    if (!columns || columns % column_tile || !vectors || vectors > 256)
        return cudaErrorInvalidValue;
    quantize_activation<<<vectors, quantize_threads, 0, stream>>>(input, packed, columns);
    return cudaGetLastError();
}

cudaError_t qwen4_w4a4_project(const unsigned char* banks, const Qwen4RoutedMatrix* matrices,
                              const uint32_t* experts, Qwen4W4A4Activation packed, float* output,
                              size_t rows, size_t columns, size_t top_k, bool gate_up,
                              cudaStream_t stream) {
    if (!rows || rows % mma_rows || rows > std::numeric_limits<unsigned>::max() ||
        !columns || columns % column_tile || !top_k || top_k > 256)
        return cudaErrorInvalidValue;
    constexpr unsigned tile_rows = mma_rows * projection_warps;
    const auto tiles = (rows + tile_rows - 1) / tile_rows;
    const dim3 grid(tiles, gate_up ? 2 * top_k : top_k);
    if (gate_up)
        routed_w4a4<true><<<grid, warp_size * projection_warps, 0, stream>>>(
            banks, matrices, experts, packed, output, rows, columns);
    else
        routed_w4a4<false><<<grid, warp_size * projection_warps, 0, stream>>>(
            banks, matrices, experts, packed, output, rows, columns);
    return cudaGetLastError();
}

} // namespace sm120
