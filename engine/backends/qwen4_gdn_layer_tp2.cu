#include "qwen4_gdn_layer_tp2.hpp"
#include "qwen4_device_snapshot.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sm120 {
namespace {

void ck(cudaError_t status, const char* where) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
}

class DeviceScope {
    int previous_;
    int current_;

public:
    explicit DeviceScope(int device) : current_(device) {
        ck(cudaGetDevice(&previous_), "query CUDA device");
        if (previous_ != current_)
            ck(cudaSetDevice(current_), "select GDN TP2 CUDA device");
    }
    ~DeviceScope() {
        if (previous_ != current_)
            cudaSetDevice(previous_);
    }
};

constexpr unsigned warp_size = 32;
constexpr unsigned q8_warps = 8;
constexpr unsigned max_q8_group = 6;

struct Q8GroupEntry {
    const signed char* codes;
    const __half* scales;
    float* output;
    unsigned rows, warps, first_block, block_count;
};

struct Q8Group {
    Q8GroupEntry entries[max_q8_group];
    unsigned count;
    unsigned total_blocks;
};

template<unsigned Columns>
__global__ void q8_rows_grouped(Q8Group group, const float* input) {
    unsigned entry = 0;
    while (entry < group.count &&
           blockIdx.x >= group.entries[entry].first_block + group.entries[entry].block_count)
        ++entry;
    if (entry == group.count)
        return;
    const auto item = group.entries[entry];
    const unsigned warp = threadIdx.x / warp_size;
    const unsigned lane = threadIdx.x % warp_size;
    if (warp >= item.warps)
        return;
    const unsigned row = (blockIdx.x - item.first_block) * item.warps + warp;
    if (row >= item.rows)
        return;
    constexpr unsigned groups = Columns / warp_size;
    const auto* codes = item.codes + size_t(row) * Columns + lane;
    const auto* scales = item.scales + size_t(row) * groups;
    float sum = 0.0f;
    #pragma unroll 4
    for (unsigned g = 0; g < groups; ++g) {
        const unsigned offset = g * warp_size;
        const float weight = static_cast<float>(codes[offset]) * __half2float(scales[g]);
        sum = fmaf(weight, input[offset + lane], sum);
    }
    for (int offset = warp_size / 2; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!lane)
        item.output[row] = __bfloat162float(__float2bfloat16_rn(sum));
}

__global__ void q8_rows_generic(const signed char* codes, const __half* scales, const float* input,
                                float* output, size_t rows, size_t columns, size_t code_stride,
                                size_t scale_stride) {
    const size_t row = size_t(blockIdx.x) * q8_warps + threadIdx.x / warp_size;
    const unsigned lane = threadIdx.x % warp_size;
    if (row >= rows)
        return;
    codes += row * code_stride;
    scales += row * scale_stride;
    float sum = 0.0f;
    for (size_t column = lane; column < columns; column += warp_size) {
        const float weight = static_cast<float>(codes[column]) * __half2float(scales[column / warp_size]);
        sum = fmaf(weight, input[column], sum);
    }
    for (int offset = warp_size / 2; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!lane)
        output[row] = __bfloat162float(__float2bfloat16_rn(sum));
}

template<unsigned Columns, unsigned Warps>
__global__ void q8_rows_aligned_bf16(const signed char* codes, const __half* scales,
                                     const __nv_bfloat16* input, float* output, size_t rows) {
    constexpr unsigned groups = Columns / warp_size;
    const unsigned row = blockIdx.x * Warps + threadIdx.x / warp_size;
    const unsigned lane = threadIdx.x % warp_size;
    if (row >= rows)
        return;
    input += lane;
    codes += size_t(row) * Columns + lane;
    scales += size_t(row) * groups;
    float sum = 0.0f;
    // Exact FMA and warp-reduction order matching q8_rows_aligned; input is BF16-exact.
    #pragma unroll 4
    for (unsigned group = 0; group < groups; ++group) {
        const unsigned offset = group * warp_size;
        const float weight = static_cast<float>(codes[offset]) * __half2float(scales[group]);
        sum = fmaf(weight, __bfloat162float(input[offset]), sum);
    }
    for (int offset = warp_size / 2; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!lane)
        output[row] = __bfloat162float(__float2bfloat16_rn(sum));
}

__global__ void q8_rows_bf16_generic(const signed char* codes, const __half* scales,
                                     const __nv_bfloat16* input, float* output, size_t rows,
                                     size_t columns, size_t code_stride, size_t scale_stride) {
    const size_t row = size_t(blockIdx.x) * q8_warps + threadIdx.x / warp_size;
    const unsigned lane = threadIdx.x % warp_size;
    if (row >= rows)
        return;
    codes += row * code_stride;
    scales += row * scale_stride;
    float sum = 0.0f;
    for (size_t column = lane; column < columns; column += warp_size) {
        const float weight = static_cast<float>(codes[column]) * __half2float(scales[column / warp_size]);
        sum = fmaf(weight, __bfloat162float(input[column]), sum);
    }
    for (int offset = warp_size / 2; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!lane)
        output[row] = __bfloat162float(__float2bfloat16_rn(sum));
}

__device__ float round_bf16(float value) {
    const unsigned bits = __float_as_uint(value);
    return __uint_as_float((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

__device__ float exp_fp32(float value) {
    return static_cast<float>(exp(static_cast<double>(value)));
}

__device__ float sigmoid_gdn(float value) {
    return __fdiv_rn(1.0f, 1.0f + exp_fp32(-value));
}

__global__ void convolve(const float* q, const float* k, const float* v,
                         const float* weights, float* history, float* activated,
                         size_t key_width, size_t channels, size_t taps) {
    const size_t channel = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (channel >= channels)
        return;
    float current;
    if (channel < key_width)
        current = q[channel];
    else if (channel < 2 * key_width)
        current = k[channel - key_width];
    else
        current = v[channel - 2 * key_width];

    float total = 0.0f;
    for (size_t tap = 0; tap + 1 < taps; ++tap) {
        const size_t index = tap * channels + channel;
        const float previous = history[index];
        total += weights[index] * previous;
        if (tap)
            history[index - channels] = previous;
    }
    total += weights[(taps - 1) * channels + channel] * current;
    if (taps > 1)
        history[(taps - 2) * channels + channel] = current;
    activated[channel] = round_bf16(total * sigmoid_gdn(total));
}

__global__ void normalize_and_control(float* qk, const float* a, const float* b,
                                      const float* a_scale, const float* dt_bias,
                                      float* alpha, float* beta,
                                      size_t key_heads, size_t key_dim, size_t value_heads) {
    if (blockIdx.x == 2 * key_heads) {
        const size_t head = threadIdx.x;
        if (head < value_heads) {
            const float control = a[head] + dt_bias[head];
            const float inner_exp = exp_fp32(-fabsf(control));
            const float correction = static_cast<float>(log1p(double(inner_exp)));
            const float softplus = (control < 0.0f ? 0.0f : control) + correction;
            const float scale = a_scale[head];
            const float decay = scale * softplus;
            alpha[head] = exp_fp32(decay);
            beta[head] = sigmoid_gdn(b[head]);
        }
        return;
    }

    float* head = qk + size_t(blockIdx.x) * key_dim;
    __shared__ float inverse;
    if (threadIdx.x == 0) {
        float squares = 0.0f;
        for (size_t col = 0; col < key_dim; ++col)
            squares += head[col] * head[col];
        inverse = __fdiv_rn(1.0f, sqrtf(squares + 1e-6f));
    }
    __syncthreads();
    for (size_t col = threadIdx.x; col < key_dim; col += blockDim.x)
        head[col] *= inverse;
}

// Coalesced shared-memory transpose for dk=128, dv%32==0.
// Preserves the exact IEEE-754 __fmul_rn / __fadd_rn / __fsub_rn accumulation order.
__global__ void recurrence(float* state, const float* q, const float* k, const float* v,
                           const float* alpha, const float* beta, float scale, float* output,
                           size_t value_width, size_t heads_per_key) {
    constexpr unsigned k_dim = 128;
    constexpr unsigned tile_rows = 32;
    constexpr unsigned tile_stride = tile_rows + 1;
    __shared__ float tile[k_dim * tile_stride];
    __shared__ float q_s[k_dim];
    __shared__ float k_s[k_dim];

    const unsigned tid = threadIdx.x; // 0..127
    const size_t row_begin = size_t(blockIdx.x) * tile_rows;
    const size_t head = row_begin / value_width;
    const size_t key_offset = (head / heads_per_key) * k_dim;

    q_s[tid] = q[key_offset + tid];
    k_s[tid] = k[key_offset + tid];

    float* base = state + row_begin * k_dim;
    #pragma unroll 4
    for (unsigned r = 0; r < tile_rows; ++r)
        tile[tid * tile_stride + r] = base[size_t(r) * k_dim + tid];
    __syncthreads();

    if (tid < tile_rows) {
        const size_t row = row_begin + tid;
        const float decay = alpha[head];
        const float b = beta[head];
        const float v_row = v[row];
        float* row_tile = tile + tid;

        float correction = 0.0f;
        #pragma unroll 4
        for (unsigned col = 0; col < k_dim; ++col)
            correction = __fadd_rn(correction, __fmul_rn(row_tile[col * tile_stride], k_s[col]));
        const float delta = __fmul_rn(b, __fsub_rn(v_row, __fmul_rn(decay, correction)));

        float result = 0.0f;
        #pragma unroll 4
        for (unsigned col = 0; col < k_dim; ++col) {
            float& element = row_tile[col * tile_stride];
            const float updated = __fadd_rn(__fmul_rn(decay, element), __fmul_rn(delta, k_s[col]));
            element = updated;
            result = __fadd_rn(result, __fmul_rn(updated, q_s[col]));
        }
        output[row] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(scale, result)));
    }
    __syncthreads();

    #pragma unroll 4
    for (unsigned r = 0; r < tile_rows; ++r)
        base[size_t(r) * k_dim + tid] = tile[tid * tile_stride + r];
}

__global__ void recurrence_generic(float* state, const float* q, const float* k, const float* v,
                                   const float* alpha, const float* beta, float scale, float* output,
                                   size_t rows, size_t key_width, size_t value_width,
                                   size_t heads_per_key) {
    const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    const size_t head = row / value_width;
    const size_t key_offset = (head / heads_per_key) * key_width;
    float* matrix_row = state + row * key_width;
    const float* qh = q + key_offset;
    const float* kh = k + key_offset;
    const float decay = alpha[head];
    const float b = beta[head];

    float correction = 0.0f;
    for (size_t col = 0; col < key_width; ++col)
        correction = __fadd_rn(correction, __fmul_rn(matrix_row[col], kh[col]));
    const float delta = __fmul_rn(b, __fsub_rn(v[row], __fmul_rn(decay, correction)));

    float result = 0.0f;
    for (size_t col = 0; col < key_width; ++col) {
        const float updated = __fadd_rn(__fmul_rn(decay, matrix_row[col]), __fmul_rn(delta, kh[col]));
        matrix_row[col] = updated;
        result = __fadd_rn(result, __fmul_rn(updated, qh[col]));
    }
    output[row] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(scale, result)));
}

// Writes BF16 directly into the rank's half of gated_bf16; mathematically lossless
// because the historical gate already rounds every output element to BF16.
__global__ void rms_gate(const float* recurrent, const float* z, const float* norm, float epsilon,
                         size_t value_width, __nv_bfloat16* output) {
    const size_t start = size_t(blockIdx.x) * value_width;
    __shared__ float inverse_rms;
    if (threadIdx.x == 0) {
        float squared = 0.0f;
        for (size_t d = 0; d < value_width; ++d) {
            const float value = recurrent[start + d];
            squared = __fadd_rn(squared, __fmul_rn(value, value));
        }
        const float mean = __fdiv_rn(squared, static_cast<float>(value_width));
        inverse_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean, epsilon)));
    }
    __syncthreads();
    for (size_t d = threadIdx.x; d < value_width; d += blockDim.x) {
        const size_t row = start + d;
        const float exp_z = static_cast<float>(exp(-static_cast<double>(z[row])));
        const float sigmoid = __fdiv_rn(1.0f, __fadd_rn(1.0f, exp_z));
        const float weighted = __fmul_rn(__fmul_rn(recurrent[row], inverse_rms), norm[d]);
        output[row] = __float2bfloat16_rn(__fmul_rn(weighted, sigmoid));
    }
}

void validate_q8_shard(const Qwen4Weights::Q8Rows& part) {
    if (!part.rows || part.rows > 262144 || !part.columns || part.columns > 65536 ||
        part.code_stride != (part.columns + 127) / 128 * 128 ||
        part.scale_stride != part.code_stride / 16 ||
        part.codes.size() != part.rows * part.code_stride ||
        part.scales.size() != part.rows * part.scale_stride)
        throw std::invalid_argument("invalid GDN TP2 Q8 shard");
    for (size_t i = 0; i < part.scales.size(); i += 2)
        if ((part.scales[i + 1] & 0x7c) == 0x7c)
            throw std::invalid_argument("non-finite GDN TP2 Q8 scale");
}

void enable_bidirectional_p2p() {
    for (int d = 0; d < 2; ++d) {
        DeviceScope scope(d);
        int capable = 0;
        ck(cudaDeviceCanAccessPeer(&capable, d, 1 - d), "query GDN TP2 peer access");
        if (!capable)
            throw std::runtime_error("GDN TP2 requires bidirectional GPU P2P");
        const auto status = cudaDeviceEnablePeerAccess(1 - d, 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled)
            cudaGetLastError();
        else
            ck(status, "enable GDN TP2 peer access");
    }
}

struct Q8WeightDevice {
    signed char* codes = nullptr;
    __half* scales = nullptr;
    size_t rows = 0, columns = 0, code_stride = 0, scale_stride = 0;
};

struct Workspace {
    struct RankWork {
        cudaStream_t stream = nullptr;
        cudaEvent_t gated_pushed = nullptr;
        float* proj_buf = nullptr;
        float* prep_buf = nullptr;
        float* recurrent_buf = nullptr;
        __nv_bfloat16* gated_bf16 = nullptr;
        Q8Group input_group{};
        bool grouped_aligned = false;
    };

    std::array<RankWork, 2> rank{};
    cudaEvent_t x_pushed = nullptr;
    cudaEvent_t output_ready = nullptr;
    cudaEvent_t out_pushed = nullptr;
    cudaEvent_t rank1_restored = nullptr;
    float* peer_input = nullptr; // GPU1
    float* output = nullptr;     // GPU0
    float* out_half = nullptr;   // GPU1
    cudaGraphExec_t graph_exec = nullptr;
    const float* graph_input = nullptr;
    float graph_scale = 0.0f;

    Workspace() = default;
    Workspace(const Workspace&) = delete;
    Workspace& operator=(const Workspace&) = delete;

    Workspace(Workspace&& other) noexcept { *this = std::move(other); }
    Workspace& operator=(Workspace&& other) noexcept {
        if (this == &other)
            return *this;
        release();
        rank = other.rank;
        other.rank = {};
        x_pushed = std::exchange(other.x_pushed, nullptr);
        output_ready = std::exchange(other.output_ready, nullptr);
        out_pushed = std::exchange(other.out_pushed, nullptr);
        rank1_restored = std::exchange(other.rank1_restored, nullptr);
        peer_input = std::exchange(other.peer_input, nullptr);
        output = std::exchange(other.output, nullptr);
        out_half = std::exchange(other.out_half, nullptr);
        graph_exec = std::exchange(other.graph_exec, nullptr);
        graph_input = std::exchange(other.graph_input, nullptr);
        graph_scale = std::exchange(other.graph_scale, 0.0f);
        return *this;
    }

    void drain() noexcept {
        int old = 0;
        if (cudaGetDevice(&old) != cudaSuccess)
            return;
        for (int r = 0; r < 2; ++r) {
            if (cudaSetDevice(r) == cudaSuccess && rank[r].stream)
                cudaStreamSynchronize(rank[r].stream);
        }
        cudaSetDevice(old);
    }

    void release() noexcept {
        drain();
        int old = 0;
        if (cudaGetDevice(&old) != cudaSuccess)
            return;
        if (cudaSetDevice(0) == cudaSuccess) {
            if (graph_exec) {
                cudaGraphExecDestroy(graph_exec);
                graph_exec = nullptr;
            }
            if (x_pushed) { cudaEventDestroy(x_pushed); x_pushed = nullptr; }
            if (output_ready) { cudaEventDestroy(output_ready); output_ready = nullptr; }
            if (rank[0].gated_pushed) { cudaEventDestroy(rank[0].gated_pushed); rank[0].gated_pushed = nullptr; }
            if (rank[0].stream) { cudaStreamDestroy(rank[0].stream); rank[0].stream = nullptr; }
            cudaFree(output); output = nullptr;
            cudaFree(rank[0].gated_bf16); rank[0].gated_bf16 = nullptr;
            cudaFree(rank[0].recurrent_buf); rank[0].recurrent_buf = nullptr;
            cudaFree(rank[0].prep_buf); rank[0].prep_buf = nullptr;
            cudaFree(rank[0].proj_buf); rank[0].proj_buf = nullptr;
        }
        if (cudaSetDevice(1) == cudaSuccess) {
            if (out_pushed) { cudaEventDestroy(out_pushed); out_pushed = nullptr; }
            if (rank1_restored) { cudaEventDestroy(rank1_restored); rank1_restored = nullptr; }
            if (rank[1].gated_pushed) { cudaEventDestroy(rank[1].gated_pushed); rank[1].gated_pushed = nullptr; }
            if (rank[1].stream) { cudaStreamDestroy(rank[1].stream); rank[1].stream = nullptr; }
            cudaFree(out_half); out_half = nullptr;
            cudaFree(peer_input); peer_input = nullptr;
            cudaFree(rank[1].gated_bf16); rank[1].gated_bf16 = nullptr;
            cudaFree(rank[1].recurrent_buf); rank[1].recurrent_buf = nullptr;
            cudaFree(rank[1].prep_buf); rank[1].prep_buf = nullptr;
            cudaFree(rank[1].proj_buf); rank[1].proj_buf = nullptr;
        }
        cudaSetDevice(old);
        graph_input = nullptr;
        graph_scale = 0.0f;
    }

    ~Workspace() noexcept { release(); }
};

} // namespace

struct Qwen4CudaGdnLayerTp2::Storage {
    struct RankWeights {
        std::array<Q8WeightDevice, 6> input{};
        Q8WeightDevice output{};
        float* conv_weights = nullptr;
        float* controls = nullptr;
        float* norm = nullptr;
        float* conv_history = nullptr;
        float* state = nullptr;
        Qwen4SnapshotPool state_snapshots;
        Qwen4SnapshotPool conv_snapshots;
    };

    size_t hidden = 0, key_heads = 0, value_heads = 0, dk = 0, dv = 0, taps = 0;
    size_t key_width = 0, value_width = 0;
    size_t rank_key_heads = 0, rank_value_heads = 0, rank_kw = 0, rank_vw = 0;
    size_t rank_channels = 0, rank_history_size = 0, rank_state_size = 0, rank_out_rows = 0;
    size_t proj_total = 0;
    float epsilon = 0.0f;

    std::array<RankWeights, 2> rank{};
    Workspace work;

    const float* last_validated_input = nullptr;
    bool failed = false;
    bool graph_enabled = false;
    bool graph_launched = false;
    bool rank1_restore_pending = false;
#ifdef SM120_F024A2_INJECT
    bool inject = false;
#endif

    Workspace create_workspace() const {
        Workspace w;
        enable_bidirectional_p2p();
        for (int r = 0; r < 2; ++r) {
            DeviceScope scope(r);
            auto& rw = w.rank[r];
            ck(cudaStreamCreateWithFlags(&rw.stream, cudaStreamNonBlocking), "create GDN TP2 stream");
            ck(cudaEventCreateWithFlags(&rw.gated_pushed, cudaEventDisableTiming), "create GDN TP2 gated event");
            ck(cudaMalloc(&rw.proj_buf, proj_total * sizeof(float)), "allocate GDN TP2 projection scratch");
            ck(cudaMalloc(&rw.prep_buf, (rank_channels + 2 * rank_value_heads) * sizeof(float)),
               "allocate GDN TP2 prepare scratch");
            ck(cudaMalloc(&rw.recurrent_buf, rank_vw * sizeof(float)), "allocate GDN TP2 recurrent scratch");
            ck(cudaMalloc(&rw.gated_bf16, value_width * sizeof(__nv_bfloat16)), "allocate GDN TP2 gated BF16");

            const std::array<size_t, 6> offsets{
                0,
                rank_value_heads,
                2 * rank_value_heads,
                2 * rank_value_heads + rank_kw,
                2 * rank_value_heads + 2 * rank_kw,
                2 * rank_value_heads + 2 * rank_kw + rank_vw,
            };
            rw.input_group = {};
            rw.grouped_aligned = (hidden == 512 || hidden == 2048 || hidden == 4096);
            unsigned blocks = 0;
            for (size_t i = 0; i < 6; ++i) {
                const auto& m = rank[r].input[i];
                rw.grouped_aligned &= (m.rows <= (1u << 24) && m.code_stride == hidden);
                const unsigned group_warps =
                    (hidden == 2048 && m.rows <= 128) ? 1u :
                    (hidden == 2048 && m.rows <= 512) ? 4u : q8_warps;
                const unsigned count = static_cast<unsigned>((m.rows + group_warps - 1) / group_warps);
                rw.input_group.entries[i] = {m.codes, m.scales, rw.proj_buf + offsets[i],
                                             static_cast<unsigned>(m.rows), group_warps, blocks, count};
                blocks += count;
            }
            rw.input_group.count = 6;
            rw.input_group.total_blocks = blocks;

            if (r == 0) {
                ck(cudaEventCreateWithFlags(&w.x_pushed, cudaEventDisableTiming), "create GDN TP2 x event");
                ck(cudaEventCreateWithFlags(&w.output_ready, cudaEventDisableTiming), "create GDN TP2 output event");
                ck(cudaMalloc(&w.output, hidden * sizeof(float)), "allocate GDN TP2 output");
            } else {
                ck(cudaEventCreateWithFlags(&w.out_pushed, cudaEventDisableTiming), "create GDN TP2 out push event");
                ck(cudaEventCreateWithFlags(&w.rank1_restored, cudaEventDisableTiming), "create GDN TP2 restore event");
                ck(cudaMalloc(&w.peer_input, hidden * sizeof(float)), "allocate GDN TP2 peer input");
                ck(cudaMalloc(&w.out_half, rank_out_rows * sizeof(float)), "allocate GDN TP2 peer output half");
            }
        }
        return w;
    }

    void launch_input_group(int r, const float* input_ptr) const {
        const auto& rw = work.rank[r];
        if (rw.grouped_aligned) {
            if (hidden == 512)
                q8_rows_grouped<512><<<rw.input_group.total_blocks, warp_size * q8_warps, 0, rw.stream>>>(
                    rw.input_group, input_ptr);
            else if (hidden == 2048)
                q8_rows_grouped<2048><<<rw.input_group.total_blocks, warp_size * q8_warps, 0, rw.stream>>>(
                    rw.input_group, input_ptr);
            else
                q8_rows_grouped<4096><<<rw.input_group.total_blocks, warp_size * q8_warps, 0, rw.stream>>>(
                    rw.input_group, input_ptr);
            ck(cudaGetLastError(), "launch GDN TP2 grouped input Q8");
            return;
        }
        for (size_t i = 0; i < 6; ++i) {
            const auto& m = rank[r].input[i];
            const auto& e = rw.input_group.entries[i];
            const unsigned blocks = static_cast<unsigned>((m.rows + q8_warps - 1) / q8_warps);
            q8_rows_generic<<<blocks, warp_size * q8_warps, 0, rw.stream>>>(
                m.codes, m.scales, input_ptr, e.output, m.rows, m.columns,
                m.code_stride, m.scale_stride / sizeof(__half));
            ck(cudaGetLastError(), "launch GDN TP2 generic input Q8");
        }
    }

    void launch_rank_middle(int r, float scale) const {
        const auto& rw = work.rank[r];
        const auto& wt = rank[r];
        const float* a_ptr = rw.input_group.entries[0].output;
        const float* b_ptr = rw.input_group.entries[1].output;
        const float* q_in = rw.input_group.entries[2].output;
        const float* k_in = rw.input_group.entries[3].output;
        const float* v_in = rw.input_group.entries[4].output;
        const float* z_in = rw.input_group.entries[5].output;

        float* q_prep = rw.prep_buf;
        float* k_prep = q_prep + rank_kw;
        float* v_prep = k_prep + rank_kw;
        float* alpha_prep = rw.prep_buf + rank_channels;
        float* beta_prep = alpha_prep + rank_value_heads;

        constexpr unsigned conv_threads = 128;
        convolve<<<static_cast<unsigned>((rank_channels + conv_threads - 1) / conv_threads),
                   conv_threads, 0, rw.stream>>>(
            q_in, k_in, v_in, wt.conv_weights, wt.conv_history, rw.prep_buf,
            rank_kw, rank_channels, taps);
        ck(cudaGetLastError(), "launch GDN TP2 convolution");

        normalize_and_control<<<static_cast<unsigned>(2 * rank_key_heads + 1), 64, 0, rw.stream>>>(
            rw.prep_buf, a_ptr, b_ptr, wt.controls, wt.controls + rank_value_heads,
            alpha_prep, beta_prep, rank_key_heads, dk, rank_value_heads);
        ck(cudaGetLastError(), "launch GDN TP2 normalize and control");

        const size_t heads_per_key = value_heads / key_heads;
        if (dk == 128 && (dv % 32) == 0) {
            recurrence<<<static_cast<unsigned>(rank_vw / 32), 128, 0, rw.stream>>>(
                wt.state, q_prep, k_prep, v_prep, alpha_prep, beta_prep, scale,
                rw.recurrent_buf, dv, heads_per_key);
        } else {
            constexpr unsigned rec_threads = 128;
            recurrence_generic<<<static_cast<unsigned>((rank_vw + rec_threads - 1) / rec_threads),
                                 rec_threads, 0, rw.stream>>>(
                wt.state, q_prep, k_prep, v_prep, alpha_prep, beta_prep, scale,
                rw.recurrent_buf, rank_vw, dk, dv, heads_per_key);
        }
        ck(cudaGetLastError(), "launch GDN TP2 recurrence");

        __nv_bfloat16* gated_dst = rw.gated_bf16 + (r ? rank_vw : 0);
        rms_gate<<<static_cast<unsigned>(rank_value_heads), 128, 0, rw.stream>>>(
            rw.recurrent_buf, z_in, wt.norm, epsilon, dv, gated_dst);
        ck(cudaGetLastError(), "launch GDN TP2 rms_gate");
    }

    void launch_output_shard(int r, float* dst) const {
        const auto& rw = work.rank[r];
        const auto& m = rank[r].output;
        if (m.code_stride == value_width && value_width == 4096) {
            const unsigned blocks = static_cast<unsigned>((m.rows + q8_warps - 1) / q8_warps);
            q8_rows_aligned_bf16<4096, q8_warps><<<blocks, warp_size * q8_warps, 0, rw.stream>>>(
                m.codes, m.scales, rw.gated_bf16, dst, m.rows);
        } else if (m.code_stride == value_width && value_width == 2048) {
            const unsigned blocks = static_cast<unsigned>((m.rows + q8_warps - 1) / q8_warps);
            q8_rows_aligned_bf16<2048, q8_warps><<<blocks, warp_size * q8_warps, 0, rw.stream>>>(
                m.codes, m.scales, rw.gated_bf16, dst, m.rows);
        } else {
            const unsigned blocks = static_cast<unsigned>((m.rows + q8_warps - 1) / q8_warps);
            q8_rows_bf16_generic<<<blocks, warp_size * q8_warps, 0, rw.stream>>>(
                m.codes, m.scales, rw.gated_bf16, dst, m.rows, m.columns,
                m.code_stride, m.scale_stride / sizeof(__half));
        }
        ck(cudaGetLastError(), "launch GDN TP2 output Q8");
    }

    // Assumes current CUDA device is 0 and rank[0].stream already waited on input.ready.
    void enqueue_body(const float* input_data, float scale, bool allow_inject) {
        const size_t x_bytes = hidden * sizeof(float);
        const size_t gated_half_bytes = rank_vw * sizeof(__nv_bfloat16);
        const size_t out_half_bytes = rank_out_rows * sizeof(float);
        cudaStream_t s0 = work.rank[0].stream;
        cudaStream_t s1 = work.rank[1].stream;

        // 1. GPU0 pushes input activation to GPU1 and launches GPU0 input projections.
        ck(cudaMemcpyPeerAsync(work.peer_input, 1, input_data, 0, x_bytes, s0),
           "push GDN TP2 input to GPU1");
        ck(cudaEventRecord(work.x_pushed, s0), "record GDN TP2 input push");
        launch_input_group(0, input_data);

        // 2. Immediately submit GPU1's full pre-exchange pipeline while GPU0 runs Q8.
        {
            DeviceScope d1(1);
            ck(cudaStreamWaitEvent(s1, work.x_pushed, 0), "wait GDN TP2 input push on GPU1");
            launch_input_group(1, work.peer_input);
            launch_rank_middle(1, scale);
            ck(cudaMemcpyPeerAsync(work.rank[0].gated_bf16 + rank_vw, 0,
                                   work.rank[1].gated_bf16 + rank_vw, 1, gated_half_bytes, s1),
               "push GDN TP2 right gated BF16 to GPU0");
            ck(cudaEventRecord(work.rank[1].gated_pushed, s1), "record GDN TP2 right gated push");
        }

        // 3. Submit GPU0's middle stages, push GPU0 gated half, then run GPU0 output shard.
        launch_rank_middle(0, scale);
#ifdef SM120_F024A2_INJECT
        if (allow_inject && inject) {
            inject = false;
            ck(cudaMemcpyPeerAsync(nullptr, 1, work.rank[0].gated_bf16, 0, gated_half_bytes, s0),
               "injected invalid GDN TP2 peer copy");
            throw std::logic_error("invalid peer copy unexpectedly succeeded");
        }
#else
        (void)allow_inject;
#endif
        ck(cudaMemcpyPeerAsync(work.rank[1].gated_bf16, 1,
                               work.rank[0].gated_bf16, 0, gated_half_bytes, s0),
           "push GDN TP2 left gated BF16 to GPU1");
        ck(cudaEventRecord(work.rank[0].gated_pushed, s0), "record GDN TP2 left gated push");
        ck(cudaStreamWaitEvent(s0, work.rank[1].gated_pushed, 0), "wait GDN TP2 right gated on GPU0");
        launch_output_shard(0, work.output);

        // 4. Submit GPU1's output shard and push GPU1 output half directly into GPU0 output.
        {
            DeviceScope d1(1);
            ck(cudaStreamWaitEvent(s1, work.rank[0].gated_pushed, 0), "wait GDN TP2 left gated on GPU1");
            launch_output_shard(1, work.out_half);
            ck(cudaMemcpyPeerAsync(work.output + rank_out_rows, 0, work.out_half, 1, out_half_bytes, s1),
               "push GDN TP2 right output half to GPU0");
            ck(cudaEventRecord(work.out_pushed, s1), "record GDN TP2 right output push");
        }

        // 5. Join GPU1 output push on GPU0 stream.
        ck(cudaStreamWaitEvent(s0, work.out_pushed, 0), "wait GDN TP2 right output on GPU0");
    }

    void sync_rank1_after_graph() const {
        if (graph_launched)
            ck(cudaStreamWaitEvent(work.rank[1].stream, work.output_ready, 0),
               "order GDN TP2 rank1 state op after graph");
    }

    void drain() noexcept { work.drain(); }

    ~Storage() noexcept {
        work.release();
        int old = 0;
        if (cudaGetDevice(&old) != cudaSuccess)
            return;
        for (int r = 0; r < 2; ++r) {
            if (cudaSetDevice(r) != cudaSuccess)
                continue;
            auto& wt = rank[r];
            for (auto& m : wt.input) {
                cudaFree(m.codes); m.codes = nullptr;
                cudaFree(m.scales); m.scales = nullptr;
            }
            cudaFree(wt.output.codes); wt.output.codes = nullptr;
            cudaFree(wt.output.scales); wt.output.scales = nullptr;
            cudaFree(wt.conv_weights); wt.conv_weights = nullptr;
            cudaFree(wt.controls); wt.controls = nullptr;
            cudaFree(wt.norm); wt.norm = nullptr;
            cudaFree(wt.conv_history); wt.conv_history = nullptr;
            cudaFree(wt.state); wt.state = nullptr;
        }
        cudaSetDevice(old);
    }
};

Qwen4CudaGdnLayerTp2::Qwen4CudaGdnLayerTp2(
    Qwen4Weights& pack, size_t hidden, size_t key_heads, size_t value_heads,
    size_t dk, size_t dv, size_t taps, float epsilon,
    std::span<const float> convolution, std::span<const float> a_log,
    std::span<const float> bias, std::span<const float> norm)
    : state_(std::make_unique<Storage>()) {
    auto& s = *state_;
    if (!hidden || hidden % 2 || hidden > 65536 ||
        !key_heads || key_heads % 2 || key_heads > 64 ||
        !value_heads || value_heads % 2 || value_heads > 64 || value_heads % key_heads ||
        !dk || dk > 256 || !dv || dv > 256 || !taps || taps > 32 ||
        !std::isfinite(epsilon) || epsilon <= 0.0f ||
        a_log.size() != value_heads || bias.size() != value_heads || norm.size() != dv)
        throw std::invalid_argument("invalid GDN TP2 layer geometry");

    const size_t kw = key_heads * dk;
    const size_t vw = value_heads * dv;
    if (convolution.size() != taps * (2 * kw + vw))
        throw std::invalid_argument("invalid GDN TP2 convolution geometry");

    s.hidden = hidden;
    s.key_heads = key_heads;
    s.value_heads = value_heads;
    s.dk = dk;
    s.dv = dv;
    s.taps = taps;
    s.key_width = kw;
    s.value_width = vw;
    s.rank_key_heads = key_heads / 2;
    s.rank_value_heads = value_heads / 2;
    s.rank_kw = kw / 2;
    s.rank_vw = vw / 2;
    s.rank_channels = 2 * s.rank_kw + s.rank_vw;
    s.rank_history_size = (taps - 1) * s.rank_channels;
    s.rank_state_size = s.rank_vw * dk;
    s.rank_out_rows = hidden / 2;
    s.proj_total = 2 * s.rank_value_heads + 2 * s.rank_kw + 2 * s.rank_vw;
    s.epsilon = epsilon;

    if (const char* env = std::getenv("SM120_F024B2_GRAPH"); env && env[0] == '1' && env[1] == '\0')
        s.graph_enabled = true;

    const auto upload_q8 = [](int dev, const Qwen4Weights::Q8Rows& part, Q8WeightDevice& dst) {
        validate_q8_shard(part);
        DeviceScope scope(dev);
        dst.rows = part.rows;
        dst.columns = part.columns;
        dst.code_stride = part.code_stride;
        dst.scale_stride = part.scale_stride;
        ck(cudaMalloc(&dst.codes, part.codes.size()), "allocate GDN TP2 Q8 codes");
        ck(cudaMalloc(&dst.scales, part.scales.size()), "allocate GDN TP2 Q8 scales");
        ck(cudaMemcpy(dst.codes, part.codes.data(), part.codes.size(), cudaMemcpyHostToDevice),
           "upload GDN TP2 Q8 codes");
        ck(cudaMemcpy(dst.scales, part.scales.data(), part.scales.size(), cudaMemcpyHostToDevice),
           "upload GDN TP2 Q8 scales");
    };

    const std::array<const char*, 6> names{"a_projection", "b_projection", "query", "key", "value", "z"};
    const std::array<size_t, 6> rows{value_heads, value_heads, kw, kw, vw, vw};
    for (size_t i = 0; i < names.size(); ++i) {
        const auto whole = pack.packed_q8_rows(std::string("text/layers/0/gdn/") + names[i], rows[i], hidden);
        for (int r = 0; r < 2; ++r) {
            const auto part = Qwen4Weights::q8_row_shard(whole, r * rows[i] / 2, (r + 1) * rows[i] / 2);
            upload_q8(r, part, s.rank[r].input[i]);
        }
    }

    const auto out_whole = pack.packed_q8_rows("text/layers/0/gdn/output", hidden, vw);
    for (int r = 0; r < 2; ++r) {
        const auto part = Qwen4Weights::q8_row_shard(out_whole, r * hidden / 2, (r + 1) * hidden / 2);
        upload_q8(r, part, s.rank[r].output);
    }

    const auto conv_parts = gdn_split_qkv_taps(convolution, taps, kw, vw);
    for (int r = 0; r < 2; ++r) {
        std::vector<float> controls;
        controls.reserve(2 * s.rank_value_heads);
        const auto a_sub = a_log.subspan(r * s.rank_value_heads, s.rank_value_heads);
        const auto b_sub = bias.subspan(r * s.rank_value_heads, s.rank_value_heads);
        for (float v : a_sub)
            controls.push_back(-std::exp(v));
        controls.insert(controls.end(), b_sub.begin(), b_sub.end());

        DeviceScope scope(r);
        auto& wt = s.rank[r];
        ck(cudaMalloc(&wt.conv_weights, conv_parts[r].size() * sizeof(float)), "allocate GDN TP2 conv weights");
        ck(cudaMalloc(&wt.controls, controls.size() * sizeof(float)), "allocate GDN TP2 control weights");
        ck(cudaMalloc(&wt.norm, norm.size_bytes()), "allocate GDN TP2 norm weights");
        if (s.rank_history_size)
            ck(cudaMalloc(&wt.conv_history, s.rank_history_size * sizeof(float)), "allocate GDN TP2 conv history");
        ck(cudaMalloc(&wt.state, s.rank_state_size * sizeof(float)), "allocate GDN TP2 recurrent state");

        ck(cudaMemcpy(wt.conv_weights, conv_parts[r].data(), conv_parts[r].size() * sizeof(float),
                      cudaMemcpyHostToDevice), "upload GDN TP2 conv weights");
        ck(cudaMemcpy(wt.controls, controls.data(), controls.size() * sizeof(float),
                      cudaMemcpyHostToDevice), "upload GDN TP2 control weights");
        ck(cudaMemcpy(wt.norm, norm.data(), norm.size_bytes(), cudaMemcpyHostToDevice),
           "upload GDN TP2 norm weights");
        if (s.rank_history_size)
            ck(cudaMemset(wt.conv_history, 0, s.rank_history_size * sizeof(float)),
               "zero GDN TP2 conv history");
        ck(cudaMemset(wt.state, 0, s.rank_state_size * sizeof(float)), "zero GDN TP2 recurrent state");
        ck(cudaStreamSynchronize(nullptr), "complete GDN TP2 initialization");
    }

    s.work = s.create_workspace();
}

Qwen4CudaGdnLayerTp2::~Qwen4CudaGdnLayerTp2() = default;

Qwen4DeviceActivation Qwen4CudaGdnLayerTp2::step(Qwen4DeviceActivation x, float scale) {
    auto& s = *state_;
    if (s.failed)
        throw std::logic_error("GDN TP2 layer requires restoration or reconstruction");
    if (!x.data || !x.ready || x.device != 0 || x.size != s.hidden)
        throw std::invalid_argument("invalid GDN TP2 input");

    if (x.data != s.last_validated_input) {
        DeviceScope d0(0);
        cudaPointerAttributes a{};
        const auto status = cudaPointerGetAttributes(&a, x.data);
        if (status != cudaSuccess) {
            cudaGetLastError();
            throw std::invalid_argument("invalid GDN TP2 input pointer");
        }
        if (a.type != cudaMemoryTypeDevice || a.device != 0)
            throw std::invalid_argument("GDN TP2 input must belong to GPU0");
        s.last_validated_input = x.data;
    }

    try {
        DeviceScope d0(0);
        cudaStream_t s0 = s.work.rank[0].stream;
        if (s.rank1_restore_pending) {
            ck(cudaStreamWaitEvent(s0, s.work.rank1_restored, 0), "wait GDN TP2 rank1 restore");
            s.rank1_restore_pending = false;
        }
        ck(cudaStreamWaitEvent(s0, static_cast<cudaEvent_t>(x.ready), 0), "wait GDN TP2 input producer");

        bool use_graph = s.graph_enabled;
#ifdef SM120_F024A2_INJECT
        if (s.inject)
            use_graph = false;
#endif
        if (use_graph) {
            const bool same_sig = s.work.graph_exec && s.work.graph_input == x.data &&
                std::bit_cast<uint32_t>(s.work.graph_scale) == std::bit_cast<uint32_t>(scale);
            if (!same_sig) {
                if (s.work.graph_exec) {
                    ck(cudaStreamSynchronize(s0), "drain GDN TP2 before graph update");
                    ck(cudaGraphExecDestroy(s.work.graph_exec), "destroy stale GDN TP2 graph");
                    s.work.graph_exec = nullptr;
                }
                ck(cudaStreamBeginCapture(s0, cudaStreamCaptureModeThreadLocal),
                   "begin GDN TP2 graph capture");
                cudaGraph_t graph = nullptr;
                try {
                    s.enqueue_body(x.data, scale, false);
                } catch (...) {
                    cudaStreamEndCapture(s0, &graph);
                    if (graph)
                        cudaGraphDestroy(graph);
                    throw;
                }
                ck(cudaStreamEndCapture(s0, &graph), "end GDN TP2 graph capture");
                const auto inst = cudaGraphInstantiate(&s.work.graph_exec, graph, 0);
                cudaGraphDestroy(graph);
                ck(inst, "instantiate GDN TP2 graph");
                s.work.graph_input = x.data;
                s.work.graph_scale = scale;
            }
            ck(cudaGraphLaunch(s.work.graph_exec, s0), "launch GDN TP2 graph");
            ck(cudaEventRecord(s.work.output_ready, s0), "record GDN TP2 graph output");
            s.graph_launched = true;
            return {s.work.output, s.hidden, 0, s.work.output_ready};
        }

        s.enqueue_body(x.data, scale, true);
        ck(cudaEventRecord(s.work.output_ready, s0), "record GDN TP2 output");
        s.graph_launched = false;
        return {s.work.output, s.hidden, 0, s.work.output_ready};
    } catch (...) {
        s.failed = true;
        s.drain();
        throw;
    }
}

void Qwen4CudaGdnLayerTp2::recover(const std::array<Qwen4DeviceSnapshotPtr, 2>& recurrent,
                                   const std::array<Qwen4DeviceSnapshotPtr, 2>& convolution,
                                   const std::array<std::vector<float>, 2>& host_recurrent,
                                   const std::array<std::vector<float>, 2>& host_convolution) {
    auto& s = *state_;
    if (!s.failed)
        return;
    s.drain();
    auto next_work = s.create_workspace();
    for (size_t r = 0; r < 2; ++r) {
        DeviceScope scope(static_cast<int>(r));
        cudaStream_t stream = next_work.rank[r].stream;
        auto& wt = s.rank[r];
        if (convolution[r]) {
            Qwen4SnapshotPool::restore(static_cast<int>(r), wt.conv_history,
                                       s.rank_history_size * sizeof(float), stream, convolution[r]);
        } else {
            if (host_convolution[r].size() != s.rank_history_size)
                throw std::invalid_argument("invalid GDN TP2 host convolution checkpoint");
            if (s.rank_history_size)
                ck(cudaMemcpyAsync(wt.conv_history, host_convolution[r].data(),
                                   host_convolution[r].size() * sizeof(float),
                                   cudaMemcpyHostToDevice, stream),
                   "restore GDN TP2 host convolution");
        }
        if (recurrent[r]) {
            Qwen4SnapshotPool::restore(static_cast<int>(r), wt.state,
                                       s.rank_state_size * sizeof(float), stream, recurrent[r]);
        } else {
            if (host_recurrent[r].size() != s.rank_state_size)
                throw std::invalid_argument("invalid GDN TP2 host recurrent checkpoint");
            ck(cudaMemcpyAsync(wt.state, host_recurrent[r].data(),
                               host_recurrent[r].size() * sizeof(float),
                               cudaMemcpyHostToDevice, stream),
               "restore GDN TP2 host recurrent");
        }
        ck(cudaStreamSynchronize(stream), "complete GDN TP2 recovery");
    }
    s.work = std::move(next_work);
    s.last_validated_input = nullptr;
    s.graph_launched = false;
    s.rank1_restore_pending = false;
    s.failed = false;
}

Qwen4DeviceSnapshotPtr Qwen4CudaGdnLayerTp2::checkpoint_recurrent_device(size_t rank) const {
    auto& s = *state_;
    if (rank >= 2)
        throw std::out_of_range("GDN TP2 rank");
    if (s.failed)
        throw std::logic_error("failed GDN TP2 requires reconstruction");
    DeviceScope scope(static_cast<int>(rank));
    if (rank == 1)
        s.sync_rank1_after_graph();
    return s.rank[rank].state_snapshots.save(
        static_cast<int>(rank), s.rank[rank].state, s.rank_state_size * sizeof(float),
        s.work.rank[rank].stream);
}

Qwen4DeviceSnapshotPtr Qwen4CudaGdnLayerTp2::checkpoint_convolution_device(size_t rank) const {
    auto& s = *state_;
    if (rank >= 2)
        throw std::out_of_range("GDN TP2 rank");
    if (s.failed)
        throw std::logic_error("failed GDN TP2 requires reconstruction");
    if (!s.rank_history_size)
        return {};
    DeviceScope scope(static_cast<int>(rank));
    if (rank == 1)
        s.sync_rank1_after_graph();
    return s.rank[rank].conv_snapshots.save(
        static_cast<int>(rank), s.rank[rank].conv_history, s.rank_history_size * sizeof(float),
        s.work.rank[rank].stream);
}

std::vector<float> Qwen4CudaGdnLayerTp2::checkpoint_recurrent(size_t rank) const {
    auto& s = *state_;
    if (rank >= 2)
        throw std::out_of_range("GDN TP2 rank");
    if (s.failed)
        throw std::logic_error("failed GDN TP2 requires reconstruction");
    DeviceScope scope(static_cast<int>(rank));
    if (rank == 1)
        s.sync_rank1_after_graph();
    std::vector<float> out(s.rank_state_size);
    cudaStream_t stream = s.work.rank[rank].stream;
    ck(cudaMemcpyAsync(out.data(), s.rank[rank].state, out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost, stream), "read GDN TP2 recurrent checkpoint");
    ck(cudaStreamSynchronize(stream), "complete GDN TP2 recurrent checkpoint");
    return out;
}

std::vector<float> Qwen4CudaGdnLayerTp2::checkpoint_convolution(size_t rank) const {
    auto& s = *state_;
    if (rank >= 2)
        throw std::out_of_range("GDN TP2 rank");
    if (s.failed)
        throw std::logic_error("failed GDN TP2 requires reconstruction");
    if (!s.rank_history_size)
        return {};
    DeviceScope scope(static_cast<int>(rank));
    if (rank == 1)
        s.sync_rank1_after_graph();
    std::vector<float> out(s.rank_history_size);
    cudaStream_t stream = s.work.rank[rank].stream;
    ck(cudaMemcpyAsync(out.data(), s.rank[rank].conv_history, out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost, stream), "read GDN TP2 convolution checkpoint");
    ck(cudaStreamSynchronize(stream), "complete GDN TP2 convolution checkpoint");
    return out;
}

void Qwen4CudaGdnLayerTp2::restore_recurrent_device(size_t rank, const Qwen4DeviceSnapshotPtr& snapshot) {
    auto& s = *state_;
    if (rank >= 2)
        throw std::out_of_range("GDN TP2 rank");
    if (s.failed)
        throw std::logic_error("failed GDN TP2 requires reconstruction");
    DeviceScope scope(static_cast<int>(rank));
    if (rank == 1)
        s.sync_rank1_after_graph();
    Qwen4SnapshotPool::restore(static_cast<int>(rank), s.rank[rank].state,
                               s.rank_state_size * sizeof(float), s.work.rank[rank].stream, snapshot);
    if (rank == 1) {
        ck(cudaEventRecord(s.work.rank1_restored, s.work.rank[1].stream), "record GDN TP2 rank1 restore");
        s.rank1_restore_pending = true;
    }
}

void Qwen4CudaGdnLayerTp2::restore_convolution_device(size_t rank, const Qwen4DeviceSnapshotPtr& snapshot) {
    auto& s = *state_;
    if (rank >= 2)
        throw std::out_of_range("GDN TP2 rank");
    if (s.failed)
        throw std::logic_error("failed GDN TP2 requires reconstruction");
    if (!s.rank_history_size && !snapshot)
        return;
    DeviceScope scope(static_cast<int>(rank));
    if (rank == 1)
        s.sync_rank1_after_graph();
    Qwen4SnapshotPool::restore(static_cast<int>(rank), s.rank[rank].conv_history,
                               s.rank_history_size * sizeof(float), s.work.rank[rank].stream, snapshot);
    if (rank == 1) {
        ck(cudaEventRecord(s.work.rank1_restored, s.work.rank[1].stream), "record GDN TP2 rank1 restore");
        s.rank1_restore_pending = true;
    }
}

void Qwen4CudaGdnLayerTp2::restore_recurrent(size_t rank, std::span<const float> state) {
    auto& s = *state_;
    if (rank >= 2)
        throw std::out_of_range("GDN TP2 rank");
    if (s.failed)
        throw std::logic_error("failed GDN TP2 requires reconstruction");
    if (state.size() != s.rank_state_size)
        throw std::invalid_argument("invalid GDN TP2 recurrent checkpoint geometry");
    DeviceScope scope(static_cast<int>(rank));
    if (rank == 1)
        s.sync_rank1_after_graph();
    cudaStream_t stream = s.work.rank[rank].stream;
    ck(cudaMemcpyAsync(s.rank[rank].state, state.data(), state.size_bytes(),
                       cudaMemcpyHostToDevice, stream), "upload GDN TP2 recurrent checkpoint");
    ck(cudaStreamSynchronize(stream), "complete GDN TP2 recurrent restore");
}

void Qwen4CudaGdnLayerTp2::restore_convolution(size_t rank, std::span<const float> history) {
    auto& s = *state_;
    if (rank >= 2)
        throw std::out_of_range("GDN TP2 rank");
    if (s.failed)
        throw std::logic_error("failed GDN TP2 requires reconstruction");
    if (history.size() != s.rank_history_size)
        throw std::invalid_argument("invalid GDN TP2 convolution checkpoint geometry");
    if (history.empty())
        return;
    DeviceScope scope(static_cast<int>(rank));
    if (rank == 1)
        s.sync_rank1_after_graph();
    cudaStream_t stream = s.work.rank[rank].stream;
    ck(cudaMemcpyAsync(s.rank[rank].conv_history, history.data(), history.size_bytes(),
                       cudaMemcpyHostToDevice, stream), "upload GDN TP2 convolution checkpoint");
    ck(cudaStreamSynchronize(stream), "complete GDN TP2 convolution restore");
}

#ifdef SM120_F024A2_INJECT
void Qwen4CudaGdnLayerTp2::inject_p2p_error_once() { state_->inject = true; }
#endif

bool Qwen4CudaGdnLayerTp2::failed() const noexcept { return state_->failed; }
size_t Qwen4CudaGdnLayerTp2::key_width() const noexcept { return state_->key_width; }
size_t Qwen4CudaGdnLayerTp2::value_width() const noexcept { return state_->value_width; }

Qwen4CudaGdnLayerTp2::RankRecurrenceHandle Qwen4CudaGdnLayerTp2::rank_recurrence(size_t rank) const {
    if (rank >= 2)
        throw std::out_of_range("GDN TP2 rank");
    return RankRecurrenceHandle(this, rank);
}

Qwen4CudaGdnLayerTp2::RankPrepareHandle Qwen4CudaGdnLayerTp2::rank_prepare(size_t rank) const {
    if (rank >= 2)
        throw std::out_of_range("GDN TP2 rank");
    return RankPrepareHandle(this, rank);
}

void Qwen4CudaGdnLayerTp2::wait_for_consumer(Qwen4DeviceActivation consumer) {
    auto& s = *state_;
    if (s.failed)
        throw std::logic_error("GDN TP2 layer requires restoration or reconstruction");
    if (consumer.device != 0 || !consumer.ready)
        throw std::invalid_argument("invalid GDN TP2 consumer");
    try {
        DeviceScope d0(0);
        // Ordering rank[0].stream after consumer.ready transitively protects both
        // GPU0's direct write to output[0..hidden/2) and GPU1's push to output[hidden/2..hidden)
        // because rank[1].stream waits on rank[0].x_pushed before running the next step.
        ck(cudaStreamWaitEvent(s.work.rank[0].stream, static_cast<cudaEvent_t>(consumer.ready), 0),
           "wait GDN TP2 output consumer");
    } catch (...) {
        s.failed = true;
        s.drain();
        throw;
    }
}

void Qwen4CudaGdnLayerTp2::synchronize() noexcept { state_->drain(); }

} // namespace sm120
