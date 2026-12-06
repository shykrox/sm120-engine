#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

namespace sm120 {
// One warp per row. The rank-local sum remains FP32; no BF16 conversion here.
static __global__ void q8_row_parallel_partial(const unsigned char* codes, const unsigned char* scales,
                                                const float* input, size_t rows, size_t columns,
                                                size_t code_stride, size_t scale_stride, float* output) {
    const size_t row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    if (row >= rows) return;
    float sum = 0;
    for (size_t c = lane; c < columns; c += 32) {
        const size_t s = row * scale_stride + (c / 32) * 2;
        const unsigned short bits = static_cast<unsigned short>(scales[s] | (unsigned(scales[s+1]) << 8));
        const float scale = __half2float(__ushort_as_half(bits));
        const int8_t code = static_cast<int8_t>(codes[row * code_stride + c]);
        sum = fmaf(float(code) * scale, input[c], sum);
    }
    for (unsigned offset=16; offset; offset/=2) sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!lane) output[row]=sum;
}
static __global__ void q8_row_parallel_finish(const float* first, const float* second,
                                               size_t rows, float* sum, float* rounded) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) { const float x=first[i]+second[i]; sum[i]=x; rounded[i]=__bfloat162float(__float2bfloat16_rn(x)); }
}
}
