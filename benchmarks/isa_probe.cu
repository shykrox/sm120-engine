// Compile-only probe for NVFP4 warp MMA lowering. No host launch is provided.
#include <cstdint>

extern "C" __global__ void sm120_nvfp4_warp(const std::uint32_t* words, float* results) {
    const std::uint32_t* input = words + threadIdx.x * 8;
    float d0, d1, d2, d3;
    const float zero = 0.0f;
    const std::uint16_t scale_selector = 0;

    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9},"
        " {%10, %11, %12, %13}, {%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(input[0]), "r"(input[1]), "r"(input[2]), "r"(input[3]),
          "r"(input[4]), "r"(input[5]), "f"(zero), "f"(zero), "f"(zero), "f"(zero),
          "r"(input[6]), "h"(scale_selector), "h"(scale_selector),
          "r"(input[7]), "h"(scale_selector), "h"(scale_selector));

    float* output = results + threadIdx.x * 4;
    output[0] = d0;
    output[1] = d1;
    output[2] = d2;
    output[3] = d3;
}
