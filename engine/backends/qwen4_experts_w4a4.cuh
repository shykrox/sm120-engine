#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace sm120 {

struct Qwen4RoutedMatrix {
    std::size_t code_offset, scale_offset, divisor_offset;
};

struct Qwen4W4A4Activation {
    unsigned char* codes;  // vectors * columns / 2 bytes
    unsigned char* scales; // vectors * columns / 16 bytes, in natural K order
    float* factors;        // one FP32 factor per vector
};

// All operands point to device memory. Columns must be a positive multiple of 64.
cudaError_t qwen4_w4a4_quantize(const __nv_bfloat16* input, Qwen4W4A4Activation packed,
                               std::size_t columns, std::size_t vectors, cudaStream_t stream);

// Each matrix uses the original Feyd89 packed planes and one FP32 divisor.
// Gate/Up consumes one vector, Down consumes one per selected expert.
// Output is BF16-rounded FP32, ordered by selection, then term (Gate/Up), then row.
cudaError_t qwen4_w4a4_project(const unsigned char* banks, const Qwen4RoutedMatrix* matrices,
                              const uint32_t* experts, Qwen4W4A4Activation packed, float* output,
                              std::size_t rows, std::size_t columns, std::size_t top_k,
                              bool gate_up, cudaStream_t stream);

} // namespace sm120
