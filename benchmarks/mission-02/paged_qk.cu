// Mission 02 correctness probe for native NVFP4 QK with paged K on SM120a.
#include <cuda_runtime.h>
#include <math_constants.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string_view>

namespace {
using Word = std::uint32_t;
constexpr int kHeadDim = 128;
constexpr int kKvHeads = 8;
constexpr int kGqa = 4;
constexpr int kTileRows = 16;
constexpr int kTileCols = 8;
constexpr int kPageSize = 16;
constexpr int kPhysicalPages = 4;
constexpr int kLogicalPages = 3;
constexpr int kCapacity = kLogicalPages * kPageSize;
constexpr int kSeqLen = 38;
constexpr std::array<int, kLogicalPages> kPageTable = {2, 0, 3};
// Position 40 exercises the length mask independently of the causal mask.
constexpr std::array<int, kTileRows / kGqa> kQueryPositions = {15, 16, 32, 40};
constexpr float kQGlobal = 0.5f;
constexpr float kKGlobal = 0.25f;
constexpr float kMasked = -std::numeric_limits<float>::infinity();
const float kScoreScale = kQGlobal * kKGlobal / std::sqrt(float(kHeadDim));

struct PackedRow {
    Word values[kHeadDim / 8];
    Word scales[kHeadDim / 64];
};

struct Inputs {
    PackedRow queries[kKvHeads * kTileRows];
    PackedRow keys[kPhysicalPages * kKvHeads * kPageSize];
    int page_table[kLogicalPages];
    int query_positions[kTileRows / kGqa];
};

struct State {
    Inputs input;
    float scores[kKvHeads * kTileRows * kCapacity];
};

Word random_bits(Word& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

PackedRow make_row(Word seed) {
    constexpr Word factors[] = {0x28, 0x2c, 0x30, 0x34, 0x38, 0x3a, 0x3c, 0x40};
    PackedRow row{};
    for (Word& word : row.values) {
        word = random_bits(seed);
    }
    for (Word& word : row.scales) {
        for (int byte = 0; byte < 4; ++byte) {
            word |= factors[random_bits(seed) >> 29] << (8 * byte);
        }
    }
    return row;
}

PackedRow logical_key(int head, int token) {
    return make_row(0xc748b621u + 7919u * head + 52711u * token);
}

float decode(const PackedRow& row, int d) {
    constexpr float magnitudes[] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const Word code = (row.values[d / 8] >> (4 * (d % 8))) & 0xf;
    const Word scale = (row.scales[d / 64] >> (8 * ((d / 16) % 4))) & 0xff;
    const float factor = std::ldexp(1.0f + float(scale & 7) / 8.0f, int(scale >> 3) - 7);
    return (code & 8 ? -magnitudes[code & 7] : magnitudes[code & 7]) * factor;
}

float oracle(const PackedRow& query, int head, int token) {
    // Generate the key in logical order, independently of physical pages and fragments.
    const PackedRow key = logical_key(head, token);
    float dot = 0.0f;
    for (int d = 0; d < kHeadDim; ++d) {
        dot += decode(query, d) * decode(key, d);
    }
    return dot * kScoreScale;
}

int check_scores(const State& host) {
    int finite = 0;
    int masked = 0;
    int errors = 0;
    float max_abs = 0.0f;
    for (int head = 0; head < kKvHeads; ++head) {
        for (int row = 0; row < kTileRows; ++row) {
            const int query = head * kTileRows + row;
            const int position = kQueryPositions[row / kGqa];
            for (int token = 0; token < kCapacity; ++token) {
                const bool valid = token < kSeqLen && token <= position;
                const float expected = valid ? oracle(host.input.queries[query], head, token) : kMasked;
                const float actual = host.scores[query * kCapacity + token];
                bool match;
                if (valid) {
                    ++finite;
                    const float abs_error = std::abs(actual - expected);
                    if (std::isfinite(actual)) {
                        max_abs = std::fmax(max_abs, abs_error);
                    }
                    match = std::isfinite(actual) && abs_error <= 2e-5f + 1e-6f * std::abs(expected);
                } else {
                    ++masked;
                    match = actual == kMasked;
                }
                if (!match && errors++ == 0) {
                    std::fprintf(stderr, "head=%d q_pos=%d q_head=%d k_pos=%d got=%.9g expected=%.9g\n",
                                 head, position, head * kGqa + row % kGqa, token, actual, expected);
                }
            }
        }
    }
    std::puts("head_dim,kv_heads,gqa,q_positions,page_size,logical_pages,seq_len,finite,masked,errors,max_abs,status");
    std::printf("%d,%d,%d,%zu,%d,%d,%d,%d,%d,%d,%.9g,%s\n", kHeadDim, kKvHeads, kGqa,
                kQueryPositions.size(), kPageSize, kLogicalPages, kSeqLen, finite, masked, errors, max_abs,
                errors == 0 ? "PASS" : "FAIL");
    return errors == 0 ? 0 : 1;
}

void make_inputs(Inputs& input) {
    for (int row = 0; row < kKvHeads * kTileRows; ++row) {
        input.queries[row] = make_row(0xf5ea9193u + 2027u * row);
    }
    for (int row = 0; row < kPhysicalPages * kKvHeads * kPageSize; ++row) {
        input.keys[row] = make_row(0x711cb39du + 1229u * row);
    }
    for (int logical = 0; logical < kLogicalPages; ++logical) {
        const int physical = kPageTable[logical];
        input.page_table[logical] = physical;
        for (int head = 0; head < kKvHeads; ++head) {
            for (int slot = 0; slot < kPageSize; ++slot) {
                const int token = logical * kPageSize + slot;
                if (token < kSeqLen) {
                    input.keys[(physical * kKvHeads + head) * kPageSize + slot] = logical_key(head, token);
                }
            }
        }
    }
    for (int i = 0; i < int(kQueryPositions.size()); ++i) {
        input.query_positions[i] = kQueryPositions[i];
    }
}

__global__ void paged_qk(State* state, int seq_len, float score_scale) {
    const int group = threadIdx.x / 4;
    const int lane_in_group = threadIdx.x % 4;
    const int head = blockIdx.y;
    const int token_base = blockIdx.x * kTileCols;
    const int physical = state->input.page_table[token_base / kPageSize];
    const int key_slot = token_base % kPageSize + group;
    const PackedRow& key = state->input.keys[(physical * kKvHeads + head) * kPageSize + key_slot];
    const PackedRow* query = state->input.queries + head * kTileRows;
    const PackedRow& q0 = query[group];
    const PackedRow& q1 = query[group + 8];
    // Selector {0,0}: quad lanes 0 and 1 supply SF_A for rows group and group+8.
    // Quad lane 0 supplies the four SF_B bytes for the group's key column.
    const PackedRow& scale_q = query[group + 8 * (lane_in_group % 2)];
    const std::uint16_t selector = 0;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
    for (int half = 0; half < kHeadDim / 64; ++half) {
        const int part = half * 8 + lane_in_group;
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
            "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9},"
            " {%0, %1, %2, %3}, {%10}, {%12, %12}, {%11}, {%12, %12};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(q0.values[part]), "r"(q1.values[part]), "r"(q0.values[part + 4]),
              "r"(q1.values[part + 4]), "r"(key.values[part]), "r"(key.values[part + 4]),
              "r"(scale_q.scales[half]), "r"(key.scales[half]), "h"(selector));
    }
    const float accumulators[] = {d0, d1, d2, d3};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = group + (i >= 2 ? 8 : 0);
        const int token = token_base + 2 * lane_in_group + (i & 1);
        const int position = state->input.query_positions[row / kGqa];
        const bool valid = token < seq_len && token <= position;
        state->scores[(head * kTileRows + row) * kCapacity + token] =
            valid ? accumulators[i] * score_scale : -CUDART_INF_F;
    }
}

bool cuda_ok(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(result));
    }
    return result == cudaSuccess;
}

bool run_gpu(State& host, int ordinal) {
    State* device = nullptr;
    if (!cuda_ok(cudaSetDevice(ordinal), "cudaSetDevice") ||
        !cuda_ok(cudaMalloc(&device, sizeof(State)), "cudaMalloc")) {
        return false;
    }
    bool ok = cuda_ok(cudaMemcpy(&device->input, &host.input, sizeof(host.input), cudaMemcpyHostToDevice),
                      "upload paged K and Q") &&
              cuda_ok(cudaMemset(device->scores, 0xff, sizeof(host.scores)), "fill scores with NaN");
    if (ok) {
        paged_qk<<<dim3(kCapacity / kTileCols, kKvHeads), 32>>>(device, kSeqLen, kScoreScale);
        ok = cuda_ok(cudaGetLastError(), "launch paged_qk") &&
             cuda_ok(cudaMemcpy(host.scores, device->scores, sizeof(host.scores), cudaMemcpyDeviceToHost),
                     "download paged QK scores");
    }
    return cuda_ok(cudaFree(device), "cudaFree") && ok;
}
}  // namespace

int main(int argc, char** argv) {
    int ordinal = 0;
    if (argc == 2 && (std::string_view(argv[1]) == "0" || std::string_view(argv[1]) == "1")) {
        ordinal = argv[1][0] - '0';
    } else if (argc != 1) {
        std::fprintf(stderr, "usage: %s [0|1]\n", argv[0]);
        return 2;
    }
    State host{};
    make_inputs(host.input);
    return run_gpu(host, ordinal) ? check_scores(host) : 1;
}
