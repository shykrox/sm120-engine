#pragma once

#include "../backends/nvfp4_pack.cuh"
#include "../backends/qwen4_experts_w4a4.cuh"

#include <array>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace sm120::grouped_w4a16 {

inline constexpr unsigned hidden = 2048;
inline constexpr unsigned intermediate = 512;
inline constexpr unsigned expert_count = 256;
inline constexpr unsigned top_k = 8;
inline constexpr unsigned missing_slot = std::numeric_limits<unsigned>::max();
inline constexpr unsigned warp_size = 32;
inline constexpr unsigned warps = 8;

struct Tile {
    unsigned expert, first_slot, second_slot;
    bool operator==(const Tile&) const = default;
};

inline std::vector<Tile> make_tiles(std::span<const unsigned> experts, bool pair_routes = true) {
    std::array<unsigned, expert_count> pending;
    pending.fill(missing_slot);
    std::vector<Tile> tiles;
    tiles.reserve(experts.size());
    for (unsigned slot = 0; slot < experts.size(); ++slot) {
        const unsigned expert = experts[slot];
        if (expert >= expert_count)
            throw std::invalid_argument("invalid Qwen4 grouped expert ID");
        auto& next = pending[expert];
        if (pair_routes && next != missing_slot) {
            tiles[next].second_slot = slot;
            next = missing_slot;
        } else {
            next = tiles.size();
            tiles.push_back({expert, slot, missing_slot});
        }
    }
    return tiles;
}

// Preserve the host dispatch order and original route slots without a D2H round trip.
// A fixed-size output allows the following projection grid to stay host-independent.
__global__ void build_tiles(const unsigned* ids, unsigned routes, Tile* tiles,
                            unsigned* count, int* bad) {
    if (blockIdx.x || threadIdx.x) return;
    unsigned pending[expert_count];
    for (unsigned expert = 0; expert < expert_count; ++expert) pending[expert] = missing_slot;
    for (unsigned slot = 0; slot < routes; ++slot) tiles[slot] = {missing_slot, missing_slot, missing_slot};
    unsigned used = 0;
    *bad = 0;
    for (unsigned slot = 0; slot < routes; ++slot) {
        unsigned expert = ids[slot];
        if (expert >= expert_count) { *bad = 1; continue; }
        unsigned& next = pending[expert];
        if (next != missing_slot) {
            tiles[next].second_slot = slot;
            next = missing_slot;
        } else {
            next = used;
            tiles[used++] = {expert, slot, missing_slot};
        }
    }
    *count = used;
}

template<bool GateUp, unsigned Tokens>
__device__ __forceinline__ void project_tile(const unsigned char* banks, const Qwen4RoutedMatrix& matrix,
        const __nv_bfloat16* input, float* output, const unsigned (&slots)[2], unsigned term) {
    using namespace nvfp4_cuda;
    constexpr unsigned cols = GateUp ? hidden : intermediate;
    constexpr unsigned rows = GateUp ? intermediate : hidden;
    constexpr unsigned terms = GateUp ? 2 : 1;
    const unsigned lane = threadIdx.x % warp_size;
    const unsigned row = blockIdx.x * warps + threadIdx.x / warp_size;
    const unsigned scale_row = (row / row_tile) * (cols / column_tile) * scale_tile_bytes +
                               (row % 32) * 16 + (row % row_tile / 32) * 4;
    float sums[Tokens]{};
    const __nv_bfloat16* vectors[Tokens];
#pragma unroll
    for (unsigned m = 0; m < Tokens; ++m)
        vectors[m] = input + (GateUp ? slots[m] / top_k : slots[m]) * cols;
#pragma unroll
    for (unsigned group = lane; group < cols / group_width; group += warp_size) {
        __nv_fp8_e4m3 scale;
        scale.__x = banks[matrix.scale_offset + scale_row + group / 4 * scale_tile_bytes + group % 4];
        const auto* group_codes = banks + matrix.code_offset + row * (cols / 2) + group * sizeof(uint2);
        uint2 packed;
        asm("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(packed.x), "=r"(packed.y) : "l"(group_codes));
        float dots[Tokens]{};
#pragma unroll
        for (unsigned pair = 0; pair < group_width / 2; ++pair) {
            __nv_fp4x2_e2m1 code;
            code.__x = (pair < 4 ? packed.x : packed.y) >> (8 * (pair % 4));
            const auto weights = static_cast<float2>(code);
#pragma unroll
            for (unsigned m = 0; m < Tokens; ++m) {
                const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(vectors[m] + group * group_width);
                const auto values = __bfloat1622float2(pairs[pair]);
                dots[m] = fmaf(weights.x, values.x, dots[m]);
                dots[m] = fmaf(weights.y, values.y, dots[m]);
            }
        }
#pragma unroll
        for (unsigned m = 0; m < Tokens; ++m)
            sums[m] = fmaf(dots[m], float(scale), sums[m]);
    }
#pragma unroll
    for (unsigned m = 0; m < Tokens; ++m) {
        for (int offset = warp_size / 2; offset; offset /= 2)
            sums[m] += __shfl_down_sync(0xffffffffu, sums[m], offset);
        if (lane == 0) {
            const auto divisor = *reinterpret_cast<const float*>(banks + matrix.divisor_offset);
            output[(slots[m] * terms + term) * rows + row] =
                __bfloat162float(__float2bfloat16_rn(sums[m] / divisor));
        }
    }
}

template<bool GateUp, bool Paired>
__global__ void project(const unsigned char* banks, const Qwen4RoutedMatrix* matrices,
                        const Tile* tiles, const __nv_bfloat16* input, float* output) {
    const auto tile = tiles[GateUp ? blockIdx.y / 2 : blockIdx.y];
    if (tile.expert == missing_slot) return;
    const unsigned term = GateUp ? blockIdx.y % 2 : 0;
    const auto& matrix = matrices[tile.expert * 3 + (GateUp ? term : 2)];
    const unsigned slots[2]{tile.first_slot, tile.second_slot};
    if constexpr (Paired) {
        if (tile.second_slot != missing_slot) {
            project_tile<GateUp, 2>(banks, matrix, input, output, slots, term);
            return;
        }
    }
    project_tile<GateUp, 1>(banks, matrix, input, output, slots, term);
}

__global__ void aggregate(const float* down, const float* weights, float* output) {
    const unsigned channel = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned expert_slot = blockIdx.y * top_k;
    float sum = 0;
    for (unsigned slot = 0; slot < top_k; ++slot)
        sum = fmaf(weights[expert_slot + slot], down[(expert_slot + slot) * hidden + channel], sum);
    output[blockIdx.y * hidden + channel] = sum;
}

} // namespace sm120::grouped_w4a16
