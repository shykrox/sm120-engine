#include "qwen4_qsa_layer_tp2.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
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
            ck(cudaSetDevice(current_), "select QSA TP2 CUDA device");
    }
    ~DeviceScope() {
        if (previous_ != current_)
            cudaSetDevice(previous_);
    }
};

constexpr unsigned warp_size = 32;
constexpr unsigned q8_warps = 8;
constexpr unsigned max_q8_group = 6;
constexpr unsigned qsa_threads = 128;
constexpr unsigned tile_keys = 32;

size_t ceil_div(size_t size, size_t unit) {
    return (size + unit - 1) / unit;
}

void decode_selection(std::vector<size_t>& selected, std::span<const unsigned> blocks,
                      size_t visible, size_t block_size) {
    if (blocks.empty()) {
        selected.resize(visible);
        std::iota(selected.begin(), selected.end(), size_t{0});
        return;
    }
    const size_t tail = visible % block_size;
    selected.resize(blocks.size() * block_size + tail);
    auto next = selected.begin();
    for (const auto block : blocks) {
        std::iota(next, next + block_size, size_t(block) * block_size);
        next += block_size;
    }
    std::iota(next, selected.end(), visible - tail);
}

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
__global__ void qsa_q8_rows_grouped(Q8Group group, const float* input) {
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

__global__ void qsa_q8_rows_generic(const signed char* codes, const __half* scales,
                                    const float* input, float* output, size_t rows,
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
        sum = fmaf(weight, input[column], sum);
    }
    for (int offset = warp_size / 2; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!lane)
        output[row] = __bfloat162float(__float2bfloat16_rn(sum));
}

template<unsigned Columns, unsigned Warps>
__global__ void qsa_q8_rows_aligned_bf16(const signed char* codes, const __half* scales,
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
    // Exact FMA and warp-reduction order matching historical q8_rows_aligned; input is BF16-exact.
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

__global__ void qsa_q8_rows_bf16_generic(const signed char* codes, const __half* scales,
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
    return __bfloat162float(__float2bfloat16_rn(value));
}

__device__ float round_fp16(float value) {
    return __half2float(__float2half_rn(value));
}

enum class RowType { attention, pool, index_query };

// Exact historical RMSNorm + text-only M-RoPE preparation kernel (matches qwen4_qsa_cuda.cu).
__global__ void qsa_prepare_rows(const float* input, const float* norm, const float* frequencies,
                                 float* output, size_t width, size_t pairs, size_t position,
                                 float epsilon, RowType type, int* invalid) {
    const size_t row = blockIdx.x, dim = threadIdx.x;
    input += row * width;
    output += row * width;
    __shared__ float inverse;
    __shared__ float normalized[256];
    if (dim == 0) {
        float squares = 0;
        for (size_t i = 0; i < width; ++i)
            squares = __fadd_rn(squares, __fmul_rn(input[i], input[i]));
        inverse = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(squares, float(width)), epsilon)));
    }
    __syncthreads();
    float value = __fmul_rn(input[dim], __fmul_rn(inverse, __fadd_rn(1.0f, norm[dim])));
    normalized[dim] = type == RowType::attention ? round_bf16(value) : value;
    __syncthreads();
    value = normalized[dim];
    if (dim < 2 * pairs) {
        const size_t pair = dim < pairs ? dim : dim - pairs;
        const double angle = __fmul_rn(float(position), frequencies[pair]);
        double sine64, cosine64;
        sincos(angle, &sine64, &cosine64);
        const float cosine = float(cosine64), sine = float(sine64);
        const float other = normalized[dim < pairs ? dim + pairs : pair];
        const float scaled = __fmul_rn(value, cosine), cross = __fmul_rn(other, sine);
        value = dim < pairs ? __fsub_rn(scaled, cross) : __fadd_rn(scaled, cross);
    }
    if (type != RowType::index_query)
        value = round_bf16(value);
    if (type != RowType::attention)
        value = round_fp16(value);
    if (!isfinite(value))
        atomicExch(invalid, 1);
    output[dim] = value;
}

__global__ void qsa_append_index_key(const float* input, float* raw, float* pool, size_t position,
                                     size_t width, size_t block_size, bool publish, int* invalid) {
    const size_t dim = threadIdx.x;
    const float key = input[dim];
    raw[position * width + dim] = key;
    if (publish) {
        float sum = 0.0f;
        for (size_t i = position + 1 - block_size; i < position; ++i)
            sum = __fadd_rn(sum, raw[i * width + dim]);
        sum = __fadd_rn(sum, key);
        pool[dim] = round_bf16(__fdiv_rn(sum, float(block_size)));
    }
    if (!isfinite(key))
        atomicExch(invalid, 1);
}

__global__ void qsa_store_token(__nv_bfloat16* keys, __half* values, __half* pools,
                                const float* key, const float* value, const float* pool,
                                size_t position, size_t capacity, size_t kv_width,
                                size_t pool_position, size_t pool_width, int* invalid) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < kv_width) {
        keys[i * capacity + position] = __float2bfloat16_rn(key[i]);
        values[position * kv_width + i] = __float2half_rn(value[i]);
        if (invalid && !isfinite(__half2float(values[position * kv_width + i])))
            atomicExch(invalid, 1);
    }
    if (i < pool_width)
        pools[pool_position * pool_width + i] = __float2half_rn(pool[i]);
}

__global__ void qsa_score_blocks(const float* query, const __half* pool, float* scores, unsigned* ids,
                                 size_t blocks, size_t index_heads, size_t index_dim, float divisor) {
    const size_t block = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (block >= blocks)
        return;
    const auto* key = pool + block * index_dim;
    float score = 0;
    for (size_t head = 0; head < index_heads; ++head) {
        float dot = 0;
        for (size_t dim = 0; dim < index_dim; ++dim)
            dot = __fadd_rn(dot, __fmul_rn(query[head * index_dim + dim], __half2float(key[dim])));
        score = __fadd_rn(score, fmaxf(0.0f, dot));
    }
    ids[block] = static_cast<unsigned>(block);
    scores[block] = __fdiv_rn(score, divisor);
}

struct Selection {
    const unsigned* blocks;
    size_t block_size, full_tokens, tail_start;

    __device__ size_t token(size_t i) const {
        if (!blocks)
            return i;
        if (i >= full_tokens)
            return tail_start + (i - full_tokens);
        return size_t(blocks[i / block_size]) * block_size + i % block_size;
    }
};

__global__ void qsa_attention_logits(const float* query, const __nv_bfloat16* keys, float* logits,
                                     Selection selection, size_t selected, size_t capacity,
                                     size_t head_dim, size_t group_width, float scale) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= selected)
        return;
    const size_t head = blockIdx.y;
    const size_t kv_offset = head / group_width * head_dim;
    const auto* q = query + head * head_dim;
    const auto* key = keys + kv_offset * capacity + selection.token(i);
    float dot = 0;
    for (size_t dim = 0; dim < head_dim; ++dim)
        dot = __fadd_rn(dot, __fmul_rn(q[dim], __bfloat162float(key[dim * capacity])));
    logits[head * selected + i] = __fmul_rn(dot, scale);
}

__global__ void qsa_attend_splits(const float* logits, const __half* values, float* partial,
                                  float* maxima, float* sums, Selection selection, size_t selected,
                                  size_t split_width, size_t head_dim, size_t kv_width, size_t group) {
    const size_t head = blockIdx.y, split = blockIdx.x, dim = threadIdx.x;
    const size_t split_begin = split * split_width;
    const size_t split_end = min(selected, split_begin + split_width);
    const size_t out = head * gridDim.x + split;
    const size_t kv_offset = head / group * head_dim;
    const float* scores = logits + head * selected;
    __shared__ float probabilities[tile_keys], rescale;
    __shared__ size_t positions[tile_keys];
    float maximum = -CUDART_INF_F, denominator = 0, numerator = 0;
    for (size_t tile = split_begin; tile < split_end; tile += tile_keys) {
        const size_t length = min(size_t(tile_keys), split_end - tile);
        if (dim == 0) {
            float next_max = maximum;
            for (size_t i = 0; i < length; ++i)
                next_max = fmaxf(next_max, scores[tile + i]);
            rescale = expf(__fsub_rn(maximum, next_max));
            denominator = __fmul_rn(denominator, rescale);
            for (size_t i = 0; i < length; ++i) {
                const float p = expf(__fsub_rn(scores[tile + i], next_max));
                denominator = __fadd_rn(denominator, p);
                probabilities[i] = __half2float(__float2half_rn(p));
                positions[i] = selection.token(tile + i);
            }
            maximum = next_max;
        }
        __syncthreads();
        numerator = __fmul_rn(numerator, rescale);
        for (size_t i = 0; i < length; ++i) {
            const float v = __half2float(values[positions[i] * kv_width + kv_offset + dim]);
            numerator = __fadd_rn(numerator, __fmul_rn(probabilities[i], v));
        }
        __syncthreads();
    }
    partial[out * head_dim + dim] = numerator;
    if (dim == 0) {
        maxima[out] = maximum;
        sums[out] = denominator;
    }
}

__global__ void qsa_merge_splits(const float* partial, const float* maxima, const float* sums,
                                 float* output, size_t splits, size_t head_dim) {
    const size_t head = blockIdx.x, dim = threadIdx.x;
    maxima += head * splits;
    sums += head * splits;
    partial += head * splits * head_dim;
    extern __shared__ float scales[];
    __shared__ float denominator;
    if (dim == 0) {
        float maximum = -CUDART_INF_F;
        for (size_t i = 0; i < splits; ++i)
            maximum = fmaxf(maximum, maxima[i]);
        float sum = 0;
        for (size_t i = 0; i < splits; ++i) {
            scales[i] = expf(__fsub_rn(maxima[i], maximum));
            sum = __fadd_rn(sum, __fmul_rn(scales[i], sums[i]));
        }
        denominator = sum;
    }
    __syncthreads();
    float out = 0;
    for (size_t i = 0; i < splits; ++i)
        out = __fadd_rn(out, __fmul_rn(scales[i], partial[i * head_dim + dim]));
    output[head * head_dim + dim] = __bfloat162float(__float2bfloat16_rn(__fdiv_rn(out, denominator)));
}

// Writes BF16 directly into the rank's half of gated_bf16; mathematically lossless
// because historical gate_output already rounds every element to BF16.
// If *invalid is non-zero, writes canonical quiet NaN so both ranks' full-K output
// Q8 contractions contaminate all hidden output channels identically to historical QSA.
__global__ void qsa_gate_output_bf16(const float* attn_out, const float* gate,
                                     __nv_bfloat16* gated_bf16, size_t size, const int* invalid) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size) {
        if (*invalid) {
            gated_bf16[i] = __float2bfloat16_rn(CUDART_NAN_F);
        } else {
            const float exponential = float(exp(-double(gate[i])));
            gated_bf16[i] = __float2bfloat16_rn(__fdiv_rn(attn_out[i], __fadd_rn(1.0f, exponential)));
        }
    }
}

void validate_qsa_tp2_geometry(size_t hidden, const Qwen4CudaQsaCache::Shape& s) {
    (void)validate_qsa_tp2_head_plan(hidden, s.heads, s.kv_heads, s.head_dim);
    if (!s.capacity || s.capacity > (1u << 24) || !s.index_heads || s.index_heads > 16 ||
        !s.index_dim || s.index_dim > 256 || s.block_size != 4 ||
        !s.block_budget || s.block_budget > (1u << 22) || !s.split_width)
        throw std::invalid_argument("invalid QSA TP2 geometry");
    const size_t max_selected = std::min(s.capacity, (s.block_budget + 1) * s.block_size - 1);
    const size_t splits = ceil_div(max_selected, s.split_width);
    if (splits > 256)
        throw std::invalid_argument("invalid QSA TP2 split count");
}

void validate_q8_shard(const Qwen4Weights::Q8Rows& part) {
    if (!part.rows || part.rows > 262144 || !part.columns || part.columns > 65536 ||
        part.code_stride != (part.columns + 127) / 128 * 128 ||
        part.scale_stride != part.code_stride / 16 ||
        part.codes.size() != part.rows * part.code_stride ||
        part.scales.size() != part.rows * part.scale_stride)
        throw std::invalid_argument("invalid QSA TP2 Q8 shard");
    for (size_t i = 0; i < part.scales.size(); i += 2)
        if ((part.scales[i + 1] & 0x7c) == 0x7c)
            throw std::invalid_argument("non-finite QSA TP2 Q8 scale");
}

void enable_bidirectional_p2p() {
    int count = 0;
    ck(cudaGetDeviceCount(&count), "query QSA TP2 CUDA devices");
    if (count < 2)
        throw std::runtime_error("QSA TP2 requires two CUDA GPUs");
    for (int d = 0; d < 2; ++d) {
        DeviceScope scope(d);
        int capable = 0;
        ck(cudaDeviceCanAccessPeer(&capable, d, 1 - d), "query QSA TP2 peer access");
        if (!capable)
            throw std::runtime_error("QSA TP2 requires bidirectional GPU P2P");
        const auto status = cudaDeviceEnablePeerAccess(1 - d, 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled)
            cudaGetLastError();
        else
            ck(status, "enable QSA TP2 peer access");
    }
}

struct Q8WeightDevice {
    signed char* codes = nullptr;
    __half* scales = nullptr;
    size_t rows = 0, columns = 0, code_stride = 0, scale_stride = 0;
};

struct QsaWorkspaceResources {
    struct RankWork {
        cudaStream_t stream = nullptr;
        cudaEvent_t x_pushed = nullptr;
        cudaEvent_t ids_pushed = nullptr;
        cudaEvent_t gated_pushed = nullptr;
        cudaEvent_t out_pushed = nullptr;
        cudaEvent_t output_ready = nullptr;

        float* proj_buf = nullptr;
        float* attn_arena = nullptr;
        float *query_prep = nullptr, *key_prep = nullptr, *index_query_prep = nullptr, *pool = nullptr;
        float *sorted_scores = nullptr, *logits = nullptr;
        float *partial = nullptr, *maxima = nullptr, *sums = nullptr, *attn_out = nullptr;
        unsigned* sorted_ids = nullptr;
        unsigned* peer_ids = nullptr;
        void* sort_scratch = nullptr;
        size_t sort_bytes = 0;
        int* invalid = nullptr;
        __nv_bfloat16* gated_bf16 = nullptr;
        float* peer_input = nullptr; // Used when this rank acts as peer
        float* output = nullptr;     // Used when this rank acts as owner
        float* out_half = nullptr;   // Used when this rank acts as peer
    };

    std::array<RankWork, 2> rank{};

    QsaWorkspaceResources() = default;
    QsaWorkspaceResources(const QsaWorkspaceResources&) = delete;
    QsaWorkspaceResources& operator=(const QsaWorkspaceResources&) = delete;

    QsaWorkspaceResources(QsaWorkspaceResources&& other) noexcept { *this = std::move(other); }
    QsaWorkspaceResources& operator=(QsaWorkspaceResources&& other) noexcept {
        if (this == &other)
            return *this;
        release();
        rank = other.rank;
        other.rank = {};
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
        for (int r = 0; r < 2; ++r) {
            if (cudaSetDevice(r) != cudaSuccess)
                continue;
            auto& rw = rank[r];
            if (rw.x_pushed) { cudaEventDestroy(rw.x_pushed); rw.x_pushed = nullptr; }
            if (rw.ids_pushed) { cudaEventDestroy(rw.ids_pushed); rw.ids_pushed = nullptr; }
            if (rw.gated_pushed) { cudaEventDestroy(rw.gated_pushed); rw.gated_pushed = nullptr; }
            if (rw.out_pushed) { cudaEventDestroy(rw.out_pushed); rw.out_pushed = nullptr; }
            if (rw.output_ready) { cudaEventDestroy(rw.output_ready); rw.output_ready = nullptr; }
            if (rw.stream) { cudaStreamDestroy(rw.stream); rw.stream = nullptr; }
            cudaFree(rw.out_half); rw.out_half = nullptr;
            cudaFree(rw.output); rw.output = nullptr;
            cudaFree(rw.peer_input); rw.peer_input = nullptr;
            cudaFree(rw.gated_bf16); rw.gated_bf16 = nullptr;
            cudaFree(rw.invalid); rw.invalid = nullptr;
            cudaFree(rw.sort_scratch); rw.sort_scratch = nullptr;
            cudaFree(rw.peer_ids); rw.peer_ids = nullptr;
            cudaFree(rw.sorted_ids); rw.sorted_ids = nullptr;
            cudaFree(rw.attn_arena); rw.attn_arena = nullptr;
            cudaFree(rw.proj_buf); rw.proj_buf = nullptr;
            rw.query_prep = rw.key_prep = rw.index_query_prep = rw.pool = nullptr;
            rw.sorted_scores = rw.logits = rw.partial = rw.maxima = rw.sums = rw.attn_out = nullptr;
            rw.sort_bytes = 0;
        }
        cudaSetDevice(old);
    }

    ~QsaWorkspaceResources() noexcept { release(); }
};

} // namespace

struct Qwen4CudaQsaTp2Workspace::Storage {
    size_t hidden = 0;
    Qwen4CudaQsaCache::Shape shape{};
    QsaTp2HeadPlan plan{};
    size_t index_width = 0;
    size_t max_blocks = 0;
    size_t scored_blocks = 0;
    size_t max_selected = 0;
    size_t splits = 0;
    size_t proj_total = 0;

    QsaWorkspaceResources res;
    uint64_t generation = 1;
    bool failed = false;
    bool has_last_step = false;
    int last_owner = 0;

    QsaWorkspaceResources create_resources() const {
        QsaWorkspaceResources w;
        enable_bidirectional_p2p();
        const size_t arena_elements =
            plan.rank_query_width + plan.rank_kv_width + index_width + shape.index_dim +
            scored_blocks + plan.rank_heads * (max_selected + splits * (shape.head_dim + 2)) +
            plan.rank_query_width;
        for (int r = 0; r < 2; ++r) {
            DeviceScope scope(r);
            auto& rw = w.rank[r];
            ck(cudaStreamCreateWithFlags(&rw.stream, cudaStreamNonBlocking), "create QSA TP2 stream");
            ck(cudaEventCreateWithFlags(&rw.x_pushed, cudaEventDisableTiming), "create QSA TP2 x event");
            ck(cudaEventCreateWithFlags(&rw.ids_pushed, cudaEventDisableTiming), "create QSA TP2 ids event");
            ck(cudaEventCreateWithFlags(&rw.gated_pushed, cudaEventDisableTiming), "create QSA TP2 gated event");
            ck(cudaEventCreateWithFlags(&rw.out_pushed, cudaEventDisableTiming), "create QSA TP2 out push event");
            ck(cudaEventCreateWithFlags(&rw.output_ready, cudaEventDisableTiming), "create QSA TP2 output event");

            ck(cudaMalloc(&rw.proj_buf, proj_total * sizeof(float)), "allocate QSA TP2 projection scratch");
            ck(cudaMalloc(&rw.attn_arena, arena_elements * sizeof(float)), "allocate QSA TP2 attention scratch");
            rw.query_prep = rw.attn_arena;
            rw.key_prep = rw.query_prep + plan.rank_query_width;
            rw.index_query_prep = rw.key_prep + plan.rank_kv_width;
            rw.pool = rw.index_query_prep + index_width;
            rw.sorted_scores = rw.pool + shape.index_dim;
            rw.logits = rw.sorted_scores + scored_blocks;
            rw.partial = rw.logits + plan.rank_heads * max_selected;
            rw.maxima = rw.partial + plan.rank_heads * splits * shape.head_dim;
            rw.sums = rw.maxima + plan.rank_heads * splits;
            rw.attn_out = rw.sums + plan.rank_heads * splits;

            if (scored_blocks) {
                ck(cudaMalloc(&rw.sorted_ids, scored_blocks * sizeof(unsigned)),
                   "allocate QSA TP2 sorted block IDs");
                ck(cudaMalloc(&rw.peer_ids, shape.block_budget * sizeof(unsigned)),
                   "allocate QSA TP2 peer block IDs");
                size_t descending = 0, ascending = 0;
                ck(cub::DeviceRadixSort::SortPairsDescending(
                       nullptr, descending, rw.sorted_scores, rw.sorted_scores,
                       rw.sorted_ids, rw.sorted_ids, scored_blocks, 0, 32, rw.stream),
                   "size QSA TP2 score sort");
                ck(cub::DeviceRadixSort::SortKeys(
                       nullptr, ascending, rw.sorted_ids, rw.peer_ids,
                       shape.block_budget, 0, 32, rw.stream),
                   "size QSA TP2 causal order sort");
                rw.sort_bytes = std::max(descending, ascending);
                if (rw.sort_bytes)
                    ck(cudaMalloc(&rw.sort_scratch, rw.sort_bytes), "allocate QSA TP2 sort scratch");
            }

            ck(cudaMalloc(&rw.invalid, sizeof(int)), "allocate QSA TP2 status");
            ck(cudaMalloc(&rw.gated_bf16, plan.query_width * sizeof(__nv_bfloat16)),
               "allocate QSA TP2 gated BF16");
            ck(cudaMalloc(&rw.peer_input, hidden * sizeof(float)), "allocate QSA TP2 peer input");
            ck(cudaMalloc(&rw.output, hidden * sizeof(float)), "allocate QSA TP2 output");
            ck(cudaMalloc(&rw.out_half, plan.rank_output_rows * sizeof(float)),
               "allocate QSA TP2 peer output half");
        }
        return w;
    }

    bool matches_geometry(size_t h, const Qwen4CudaQsaCache::Shape& s) const noexcept {
        return hidden == h && shape == s;
    }
};

Qwen4CudaQsaTp2Workspace::Qwen4CudaQsaTp2Workspace(size_t hidden, Qwen4CudaQsaCache::Shape shape)
    : state_(std::make_unique<Storage>()) {
    validate_qsa_tp2_geometry(hidden, shape);
    auto& s = *state_;
    s.hidden = hidden;
    s.shape = shape;
    s.plan = validate_qsa_tp2_head_plan(hidden, shape.heads, shape.kv_heads, shape.head_dim);
    s.index_width = shape.index_heads * shape.index_dim;
    s.max_blocks = shape.capacity / shape.block_size;
    s.scored_blocks = s.max_blocks > shape.block_budget ? s.max_blocks : 0;
    s.max_selected = std::min(shape.capacity, (shape.block_budget + 1) * shape.block_size - 1);
    s.splits = ceil_div(s.max_selected, shape.split_width);
    s.proj_total = 2 * s.plan.rank_query_width + 2 * s.plan.rank_kv_width +
                   shape.index_dim + s.index_width;
    s.res = s.create_resources();
}

Qwen4CudaQsaTp2Workspace::~Qwen4CudaQsaTp2Workspace() = default;

bool Qwen4CudaQsaTp2Workspace::p2p_available() noexcept {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 2) {
        cudaGetLastError();
        return false;
    }
    int c01 = 0, c10 = 0;
    if (cudaDeviceCanAccessPeer(&c01, 0, 1) != cudaSuccess ||
        cudaDeviceCanAccessPeer(&c10, 1, 0) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return c01 != 0 && c10 != 0;
}

bool Qwen4CudaQsaTp2Workspace::failed() const noexcept { return state_->failed; }
uint64_t Qwen4CudaQsaTp2Workspace::generation() const noexcept { return state_->generation; }
void Qwen4CudaQsaTp2Workspace::synchronize() noexcept { state_->res.drain(); }

void Qwen4CudaQsaTp2Workspace::synchronize_checked() {
    auto& s = *state_;
    if (s.failed)
        throw std::logic_error("QSA TP2 workspace requires recovery");
    for (int r = 0; r < 2; ++r) {
        DeviceScope scope(r);
        ck(cudaStreamSynchronize(s.res.rank[r].stream), "synchronize QSA TP2 workspace");
    }
}

void Qwen4CudaQsaTp2Workspace::begin_recovery() {
    auto& s = *state_;
    s.res.drain();
    auto next = s.create_resources();
    s.res = std::move(next);
    ++s.generation;
    s.has_last_step = false;
    s.last_owner = 0;
    s.failed = true;
}

void Qwen4CudaQsaTp2Workspace::finish_recovery() {
    auto& s = *state_;
    for (int r = 0; r < 2; ++r) {
        DeviceScope scope(r);
        ck(cudaStreamSynchronize(s.res.rank[r].stream), "complete QSA TP2 workspace recovery");
    }
    s.has_last_step = false;
    s.failed = false;
}

struct Qwen4CudaQsaLayerTp2::Storage {
    struct RankState {
        // Order: 0 = query, 1 = key, 2 = value, 3 = gate.
        std::array<Q8WeightDevice, 4> input{};
        Q8WeightDevice output{};
        __nv_bfloat16* keys = nullptr;
        __half* values = nullptr;
        float* prep_weights = nullptr; // [frequency (pairs), q_norm (head_dim), k_norm (head_dim)]
        float* frequency = nullptr;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
    };

    size_t layer_index = 0;
    int owner_device = 0;
    size_t hidden = 0;
    Qwen4CudaQsaCache::Shape shape{};
    QsaTp2HeadPlan plan{};
    size_t index_width = 0;
    size_t max_blocks = 0;
    size_t scored_blocks = 0;
    size_t pairs = 0;
    float epsilon = 0.0f;

    std::shared_ptr<Qwen4CudaQsaTp2Workspace> work;
    std::array<RankState, 2> rank{};

    // Indexer weights, norms, pools, raw index keys, and per-layer selection buffers
    // live ONLY on `owner_device` (zero weight or indexer state replication).
    Q8WeightDevice owner_index_key{};
    Q8WeightDevice owner_index_query{};
    float* owner_index_norms = nullptr; // [iq_norm (index_dim), ik_norm (index_dim)]
    float* owner_iq_norm = nullptr;
    float* owner_ik_norm = nullptr;
    __half* owner_pools = nullptr;
    float* owner_raw_index = nullptr;
    float* owner_scores = nullptr;
    unsigned* owner_ids = nullptr;

    Q8Group owner_dense_group{};
    Q8Group owner_sparse_group{};
    Q8Group peer_group{};
    bool owner_dense_aligned = false;
    bool owner_sparse_aligned = false;
    bool peer_aligned = false;
    uint64_t bound_workspace_gen = 0;

    const float* last_validated_input = nullptr;
    bool failed = false;
#ifdef SM120_F024A2_INJECT
    int inject_stage = -1;
#endif

    void bind_workspace_groups() {
        auto& ws = *work->state_;
        if (bound_workspace_gen == ws.generation)
            return;
        const size_t rq = plan.rank_query_width;
        const size_t rkv = plan.rank_kv_width;
        const std::array<size_t, 6> offsets{
            0,
            rq,
            rq + rkv,
            rq + 2 * rkv,
            2 * rq + 2 * rkv,
            2 * rq + 2 * rkv + shape.index_dim,
        };
        const auto build_group = [&](int dev, std::span<const Q8WeightDevice* const> mats,
                                     Q8Group& group, bool& aligned) {
            group = {};
            aligned = (hidden == 512 || hidden == 2048 || hidden == 4096);
            unsigned blocks = 0;
            for (size_t i = 0; i < mats.size(); ++i) {
                const auto& m = *mats[i];
                aligned &= (m.rows <= (1u << 24) && m.code_stride == hidden);
                const unsigned group_warps =
                    (hidden == 2048 && m.rows <= 128) ? 1u :
                    (hidden == 2048 && m.rows <= 512) ? 4u : q8_warps;
                const unsigned count = static_cast<unsigned>((m.rows + group_warps - 1) / group_warps);
                group.entries[i] = {m.codes, m.scales, ws.res.rank[dev].proj_buf + offsets[i],
                                    static_cast<unsigned>(m.rows), group_warps, blocks, count};
                blocks += count;
            }
            group.count = static_cast<unsigned>(mats.size());
            group.total_blocks = blocks;
        };

        const int owner = owner_device;
        const int peer = 1 - owner;
        const std::array<const Q8WeightDevice*, 5> owner_dense_mats{
            &rank[owner].input[0], &rank[owner].input[1], &rank[owner].input[2],
            &rank[owner].input[3], &owner_index_key};
        const std::array<const Q8WeightDevice*, 6> owner_sparse_mats{
            &rank[owner].input[0], &rank[owner].input[1], &rank[owner].input[2],
            &rank[owner].input[3], &owner_index_key, &owner_index_query};
        const std::array<const Q8WeightDevice*, 4> peer_mats{
            &rank[peer].input[0], &rank[peer].input[1], &rank[peer].input[2],
            &rank[peer].input[3]};

        build_group(owner, owner_dense_mats, owner_dense_group, owner_dense_aligned);
        build_group(owner, owner_sparse_mats, owner_sparse_group, owner_sparse_aligned);
        build_group(peer, peer_mats, peer_group, peer_aligned);
        bound_workspace_gen = ws.generation;
    }

    void launch_q8_group(int dev, const Q8Group& group, bool aligned,
                         std::span<const Q8WeightDevice* const> mats,
                         const float* input_ptr) const {
        const auto& rw = work->state_->res.rank[dev];
        if (aligned) {
            if (hidden == 512)
                qsa_q8_rows_grouped<512><<<group.total_blocks, warp_size * q8_warps, 0, rw.stream>>>(
                    group, input_ptr);
            else if (hidden == 2048)
                qsa_q8_rows_grouped<2048><<<group.total_blocks, warp_size * q8_warps, 0, rw.stream>>>(
                    group, input_ptr);
            else
                qsa_q8_rows_grouped<4096><<<group.total_blocks, warp_size * q8_warps, 0, rw.stream>>>(
                    group, input_ptr);
            ck(cudaGetLastError(), "launch QSA TP2 grouped input Q8");
            return;
        }
        for (size_t i = 0; i < mats.size(); ++i) {
            const auto& m = *mats[i];
            const auto& e = group.entries[i];
            const unsigned blocks = static_cast<unsigned>((m.rows + q8_warps - 1) / q8_warps);
            qsa_q8_rows_generic<<<blocks, warp_size * q8_warps, 0, rw.stream>>>(
                m.codes, m.scales, input_ptr, e.output, m.rows, m.columns,
                m.code_stride, m.scale_stride / sizeof(__half));
            ck(cudaGetLastError(), "launch QSA TP2 generic input Q8");
        }
    }

    void launch_rank_attention_and_gate(int r, size_t position, bool sparse,
                                        const float* gate_proj, const unsigned* block_ids) const {
        const auto& rw = work->state_->res.rank[r];
        const auto& rs = rank[r];
        const size_t visible = position + 1;
        const size_t complete = visible / shape.block_size;
        const size_t selected = sparse ? shape.block_budget * shape.block_size + visible % shape.block_size
                                       : visible;
        const Selection selection{sparse ? block_ids : nullptr, shape.block_size,
                                  shape.block_budget * shape.block_size, complete * shape.block_size};
        const size_t splits = ceil_div(selected, shape.split_width);
        const float scale = 1.0f / std::sqrt(static_cast<float>(shape.head_dim));
        const dim3 logit_grid(static_cast<unsigned>(ceil_div(selected, qsa_threads)),
                              static_cast<unsigned>(plan.rank_heads));
        qsa_attention_logits<<<logit_grid, qsa_threads, 0, rw.stream>>>(
            rw.query_prep, rs.keys, rw.logits, selection, selected, shape.capacity,
            shape.head_dim, plan.group_width, scale);
        ck(cudaGetLastError(), "compute QSA TP2 attention logits");

        const dim3 split_grid(static_cast<unsigned>(splits), static_cast<unsigned>(plan.rank_heads));
        qsa_attend_splits<<<split_grid, static_cast<unsigned>(shape.head_dim), 0, rw.stream>>>(
            rw.logits, rs.values, rw.partial, rw.maxima, rw.sums, selection, selected,
            shape.split_width, shape.head_dim, plan.rank_kv_width, plan.group_width);
        ck(cudaGetLastError(), "compute QSA TP2 attention splits");

        qsa_merge_splits<<<static_cast<unsigned>(plan.rank_heads), static_cast<unsigned>(shape.head_dim),
                           splits * sizeof(float), rw.stream>>>(
            rw.partial, rw.maxima, rw.sums, rw.attn_out, splits, shape.head_dim);
        ck(cudaGetLastError(), "merge QSA TP2 attention splits");

        __nv_bfloat16* gated_dst = rw.gated_bf16 + (r ? plan.rank_query_width : 0);
        qsa_gate_output_bf16<<<static_cast<unsigned>(ceil_div(plan.rank_query_width, qsa_threads)),
                               qsa_threads, 0, rw.stream>>>(
            rw.attn_out, gate_proj, gated_dst, plan.rank_query_width, rw.invalid);
        ck(cudaGetLastError(), "gate QSA TP2 attention output");
    }

    void launch_output_shard(int r, float* dst) const {
        const auto& rw = work->state_->res.rank[r];
        const auto& m = rank[r].output;
        const size_t qw = plan.query_width;
        const unsigned blocks = static_cast<unsigned>((m.rows + q8_warps - 1) / q8_warps);
        if (m.code_stride == qw && qw == 4096) {
            qsa_q8_rows_aligned_bf16<4096, q8_warps><<<blocks, warp_size * q8_warps, 0, rw.stream>>>(
                m.codes, m.scales, rw.gated_bf16, dst, m.rows);
        } else if (m.code_stride == qw && qw == 2048) {
            qsa_q8_rows_aligned_bf16<2048, q8_warps><<<blocks, warp_size * q8_warps, 0, rw.stream>>>(
                m.codes, m.scales, rw.gated_bf16, dst, m.rows);
        } else if (m.code_stride == qw && qw == 512) {
            qsa_q8_rows_aligned_bf16<512, q8_warps><<<blocks, warp_size * q8_warps, 0, rw.stream>>>(
                m.codes, m.scales, rw.gated_bf16, dst, m.rows);
        } else {
            qsa_q8_rows_bf16_generic<<<blocks, warp_size * q8_warps, 0, rw.stream>>>(
                m.codes, m.scales, rw.gated_bf16, dst, m.rows, m.columns,
                m.code_stride, m.scale_stride / sizeof(__half));
        }
        ck(cudaGetLastError(), "launch QSA TP2 output Q8");
    }

    // Assumes current CUDA device is `owner_device` and owner's stream already waited on x.ready.
    void enqueue_body(size_t position, const float* input_data) {
        auto& res = work->state_->res;
        const int owner = owner_device;
        const int peer = 1 - owner;
        const size_t visible = position + 1;
        const size_t complete = visible / shape.block_size;
        const bool sparse = complete > shape.block_budget;
        const bool publish_pool = visible % shape.block_size == 0;
        const size_t x_bytes = hidden * sizeof(float);
        const size_t gated_half_bytes = plan.rank_query_width * sizeof(__nv_bfloat16);
        const size_t out_half_bytes = plan.rank_output_rows * sizeof(float);
        const size_t owner_gated_off = owner ? plan.rank_query_width : 0;
        const size_t peer_gated_off = peer ? plan.rank_query_width : 0;
        const size_t owner_out_off = owner ? plan.rank_output_rows : 0;
        const size_t peer_out_off = peer ? plan.rank_output_rows : 0;

        auto& rw_owner = res.rank[owner];
        auto& rw_peer = res.rank[peer];
        const auto& rs_owner = rank[owner];
        const auto& rs_peer = rank[peer];
        cudaStream_t s_owner = rw_owner.stream;
        cudaStream_t s_peer = rw_peer.stream;

#ifdef SM120_F024A2_INJECT
        const int active_inject = inject_stage;
        inject_stage = -1;
#endif

        // 1. Owner GPU pushes input activation to peer GPU, runs owner input Q8,
        //    RoPE/RMSNorm, KV store, index pool update, and (if sparse) CUB block selection + ids push.
#ifdef SM120_F024A2_INJECT
        if (active_inject == 1) {
            ck(cudaMemcpyPeerAsync(nullptr, peer, input_data, owner, x_bytes, s_owner),
               "injected invalid QSA TP2 input peer copy");
            throw std::logic_error("invalid peer copy unexpectedly succeeded");
        }
#endif
        ck(cudaMemcpyPeerAsync(rw_peer.peer_input, peer, input_data, owner, x_bytes, s_owner),
           "push QSA TP2 input to peer");
        ck(cudaEventRecord(rw_owner.x_pushed, s_owner), "record QSA TP2 input push");

        if (sparse) {
            const std::array<const Q8WeightDevice*, 6> mats{
                &rs_owner.input[0], &rs_owner.input[1], &rs_owner.input[2],
                &rs_owner.input[3], &owner_index_key, &owner_index_query};
            launch_q8_group(owner, owner_sparse_group, owner_sparse_aligned, mats, input_data);
        } else {
            const std::array<const Q8WeightDevice*, 5> mats{
                &rs_owner.input[0], &rs_owner.input[1], &rs_owner.input[2],
                &rs_owner.input[3], &owner_index_key};
            launch_q8_group(owner, owner_dense_group, owner_dense_aligned, mats, input_data);
        }
        const auto& og = sparse ? owner_sparse_group : owner_dense_group;
        ck(cudaMemsetAsync(rw_owner.invalid, 0, sizeof(int), s_owner), "reset QSA TP2 owner status");
        qsa_prepare_rows<<<static_cast<unsigned>(plan.rank_heads), static_cast<unsigned>(shape.head_dim),
                           0, s_owner>>>(
            og.entries[0].output, rs_owner.q_norm, rs_owner.frequency, rw_owner.query_prep,
            shape.head_dim, pairs, position, epsilon, RowType::attention, rw_owner.invalid);
        ck(cudaGetLastError(), "prepare QSA TP2 owner query");
        qsa_prepare_rows<<<static_cast<unsigned>(plan.rank_kv_heads), static_cast<unsigned>(shape.head_dim),
                           0, s_owner>>>(
            og.entries[1].output, rs_owner.k_norm, rs_owner.frequency, rw_owner.key_prep,
            shape.head_dim, pairs, position, epsilon, RowType::attention, rw_owner.invalid);
        ck(cudaGetLastError(), "prepare QSA TP2 owner key");
        qsa_append_index_key<<<1, static_cast<unsigned>(shape.index_dim), 0, s_owner>>>(
            og.entries[4].output, owner_raw_index, rw_owner.pool, position, shape.index_dim,
            shape.block_size, publish_pool, rw_owner.invalid);
        ck(cudaGetLastError(), "append QSA TP2 raw index key");
        if (publish_pool) {
            qsa_prepare_rows<<<1, static_cast<unsigned>(shape.index_dim), 0, s_owner>>>(
                rw_owner.pool, owner_ik_norm, rs_owner.frequency, rw_owner.pool, shape.index_dim,
                pairs, position + 1 - shape.block_size, epsilon, RowType::pool, rw_owner.invalid);
            ck(cudaGetLastError(), "prepare QSA TP2 index pool");
        }
        if (sparse) {
            qsa_prepare_rows<<<static_cast<unsigned>(shape.index_heads),
                               static_cast<unsigned>(shape.index_dim), 0, s_owner>>>(
                og.entries[5].output, owner_iq_norm, rs_owner.frequency, rw_owner.index_query_prep,
                shape.index_dim, pairs, position, epsilon, RowType::index_query, rw_owner.invalid);
            ck(cudaGetLastError(), "prepare QSA TP2 index query");
        }
        const size_t pool_width = publish_pool ? shape.index_dim : 0;
        qsa_store_token<<<static_cast<unsigned>(ceil_div(std::max(plan.rank_kv_width, pool_width), qsa_threads)),
                          qsa_threads, 0, s_owner>>>(
            rs_owner.keys, rs_owner.values, owner_pools, rw_owner.key_prep, og.entries[2].output,
            rw_owner.pool, position, shape.capacity, plan.rank_kv_width,
            publish_pool ? complete - 1 : 0, pool_width, rw_owner.invalid);
        ck(cudaGetLastError(), "store QSA TP2 owner token and pool");

        if (sparse) {
            qsa_score_blocks<<<static_cast<unsigned>(ceil_div(complete, qsa_threads)), qsa_threads, 0, s_owner>>>(
                rw_owner.index_query_prep, owner_pools, owner_scores, owner_ids, complete,
                shape.index_heads, shape.index_dim, std::sqrt(static_cast<float>(shape.index_dim)));
            ck(cudaGetLastError(), "score QSA TP2 blocks");
            size_t bytes = rw_owner.sort_bytes;
            ck(cub::DeviceRadixSort::SortPairsDescending(
                   rw_owner.sort_scratch, bytes, owner_scores, rw_owner.sorted_scores,
                   owner_ids, rw_owner.sorted_ids, complete, 0, 32, s_owner),
               "sort QSA TP2 block candidates");
            bytes = rw_owner.sort_bytes;
            ck(cub::DeviceRadixSort::SortKeys(
                   rw_owner.sort_scratch, bytes, rw_owner.sorted_ids, owner_ids,
                   shape.block_budget, 0, 32, s_owner),
               "sort retained QSA TP2 blocks by position");
#ifdef SM120_F024A2_INJECT
            if (active_inject == 2) {
                ck(cudaMemcpyPeerAsync(nullptr, peer, owner_ids, owner,
                                       shape.block_budget * sizeof(unsigned), s_owner),
                   "injected invalid QSA TP2 sparse ids peer copy");
                throw std::logic_error("invalid peer copy unexpectedly succeeded");
            }
#endif
            ck(cudaMemcpyPeerAsync(rw_peer.peer_ids, peer, owner_ids, owner,
                                   shape.block_budget * sizeof(unsigned), s_owner),
               "push QSA TP2 selected block IDs to peer");
            ck(cudaEventRecord(rw_owner.ids_pushed, s_owner), "record QSA TP2 ids push");
        }

        // 2. Immediately submit peer's full pre-exchange pipeline (Q8, prep, KV store,
        //    [wait ids], attention, gate, push gated half) while owner runs attention.
        {
            DeviceScope dp(peer);
            ck(cudaStreamWaitEvent(s_peer, rw_owner.x_pushed, 0), "wait QSA TP2 input push on peer");
            const std::array<const Q8WeightDevice*, 4> peer_mats{
                &rs_peer.input[0], &rs_peer.input[1], &rs_peer.input[2], &rs_peer.input[3]};
            launch_q8_group(peer, peer_group, peer_aligned, peer_mats, rw_peer.peer_input);
            ck(cudaMemsetAsync(rw_peer.invalid, 0, sizeof(int), s_peer), "reset QSA TP2 peer status");
            qsa_prepare_rows<<<static_cast<unsigned>(plan.rank_heads), static_cast<unsigned>(shape.head_dim),
                               0, s_peer>>>(
                peer_group.entries[0].output, rs_peer.q_norm, rs_peer.frequency, rw_peer.query_prep,
                shape.head_dim, pairs, position, epsilon, RowType::attention, rw_peer.invalid);
            ck(cudaGetLastError(), "prepare QSA TP2 peer query");
            qsa_prepare_rows<<<static_cast<unsigned>(plan.rank_kv_heads), static_cast<unsigned>(shape.head_dim),
                               0, s_peer>>>(
                peer_group.entries[1].output, rs_peer.k_norm, rs_peer.frequency, rw_peer.key_prep,
                shape.head_dim, pairs, position, epsilon, RowType::attention, rw_peer.invalid);
            ck(cudaGetLastError(), "prepare QSA TP2 peer key");
            qsa_store_token<<<static_cast<unsigned>(ceil_div(plan.rank_kv_width, qsa_threads)),
                              qsa_threads, 0, s_peer>>>(
                rs_peer.keys, rs_peer.values, nullptr, rw_peer.key_prep, peer_group.entries[2].output,
                nullptr, position, shape.capacity, plan.rank_kv_width, 0, 0, rw_peer.invalid);
            ck(cudaGetLastError(), "store QSA TP2 peer token");
            if (sparse)
                ck(cudaStreamWaitEvent(s_peer, rw_owner.ids_pushed, 0), "wait QSA TP2 selected IDs on peer");
            launch_rank_attention_and_gate(peer, position, sparse, peer_group.entries[3].output,
                                           rw_peer.peer_ids);
            ck(cudaMemcpyPeerAsync(rw_owner.gated_bf16 + peer_gated_off, owner,
                                   rw_peer.gated_bf16 + peer_gated_off, peer,
                                   gated_half_bytes, s_peer),
               "push QSA TP2 peer gated BF16 to owner");
            ck(cudaEventRecord(rw_peer.gated_pushed, s_peer), "record QSA TP2 peer gated push");
        }

        // 3. Submit owner's attention, gate, gated BF16 push, and owner output Q8 shard.
        launch_rank_attention_and_gate(owner, position, sparse, og.entries[3].output, owner_ids);
#ifdef SM120_F024A2_INJECT
        if (active_inject == 0) {
            ck(cudaMemcpyPeerAsync(nullptr, peer, rw_owner.gated_bf16 + owner_gated_off,
                                   owner, gated_half_bytes, s_owner),
               "injected invalid QSA TP2 gated peer copy");
            throw std::logic_error("invalid peer copy unexpectedly succeeded");
        }
#endif
        ck(cudaMemcpyPeerAsync(rw_peer.gated_bf16 + owner_gated_off, peer,
                               rw_owner.gated_bf16 + owner_gated_off, owner,
                               gated_half_bytes, s_owner),
           "push QSA TP2 owner gated BF16 to peer");
        ck(cudaEventRecord(rw_owner.gated_pushed, s_owner), "record QSA TP2 owner gated push");
        ck(cudaStreamWaitEvent(s_owner, rw_peer.gated_pushed, 0), "wait QSA TP2 peer gated on owner");
        launch_output_shard(owner, rw_owner.output + owner_out_off);

        // 4. Submit peer's output Q8 shard and push peer output half directly into owner output.
        {
            DeviceScope dp(peer);
            ck(cudaStreamWaitEvent(s_peer, rw_owner.gated_pushed, 0),
               "wait QSA TP2 owner gated on peer");
            launch_output_shard(peer, rw_peer.out_half);
#ifdef SM120_F024A2_INJECT
            if (active_inject == 3) {
                ck(cudaMemcpyPeerAsync(nullptr, owner, rw_peer.out_half, peer,
                                       out_half_bytes, s_peer),
                   "injected invalid QSA TP2 output peer copy");
                throw std::logic_error("invalid peer copy unexpectedly succeeded");
            }
#endif
            ck(cudaMemcpyPeerAsync(rw_owner.output + peer_out_off, owner,
                                   rw_peer.out_half, peer, out_half_bytes, s_peer),
               "push QSA TP2 peer output half to owner");
            ck(cudaEventRecord(rw_peer.out_pushed, s_peer), "record QSA TP2 peer output push");
        }

        // 5. Join peer output push on owner stream.
        ck(cudaStreamWaitEvent(s_owner, rw_peer.out_pushed, 0), "wait QSA TP2 peer output on owner");
    }

    void drain() noexcept {
        if (work)
            work->synchronize();
    }

    ~Storage() noexcept {
        drain();
        int old = 0;
        if (cudaGetDevice(&old) != cudaSuccess)
            return;
        for (int r = 0; r < 2; ++r) {
            if (cudaSetDevice(r) != cudaSuccess)
                continue;
            auto& rs = rank[r];
            for (auto& m : rs.input) {
                cudaFree(m.codes); m.codes = nullptr;
                cudaFree(m.scales); m.scales = nullptr;
            }
            cudaFree(rs.output.codes); rs.output.codes = nullptr;
            cudaFree(rs.output.scales); rs.output.scales = nullptr;
            cudaFree(rs.keys); rs.keys = nullptr;
            cudaFree(rs.values); rs.values = nullptr;
            cudaFree(rs.prep_weights); rs.prep_weights = nullptr;
            rs.frequency = rs.q_norm = rs.k_norm = nullptr;
        }
        if (cudaSetDevice(owner_device) == cudaSuccess) {
            cudaFree(owner_index_key.codes); owner_index_key.codes = nullptr;
            cudaFree(owner_index_key.scales); owner_index_key.scales = nullptr;
            cudaFree(owner_index_query.codes); owner_index_query.codes = nullptr;
            cudaFree(owner_index_query.scales); owner_index_query.scales = nullptr;
            cudaFree(owner_index_norms); owner_index_norms = nullptr;
            owner_iq_norm = owner_ik_norm = nullptr;
            cudaFree(owner_pools); owner_pools = nullptr;
            cudaFree(owner_raw_index); owner_raw_index = nullptr;
            cudaFree(owner_scores); owner_scores = nullptr;
            cudaFree(owner_ids); owner_ids = nullptr;
        }
        cudaSetDevice(old);
    }
};

Qwen4CudaQsaLayerTp2::Qwen4CudaQsaLayerTp2(
    Qwen4Weights& pack, size_t layer_index, int owner_device,
    size_t hidden, Qwen4CudaQsaCache::Shape shape,
    float epsilon, std::span<const float> frequencies,
    std::span<const float> query_norm, std::span<const float> key_norm,
    std::span<const float> index_query_norm, std::span<const float> index_key_norm,
    std::shared_ptr<Qwen4CudaQsaTp2Workspace> shared_workspace)
    : state_(std::make_unique<Storage>()) {
    auto& s = *state_;
    validate_qsa_tp2_geometry(hidden, shape);
    if (owner_device != 0 && owner_device != 1)
        throw std::invalid_argument("QSA TP2 owner device must be 0 or 1");
    if (!std::isfinite(epsilon) || epsilon <= 0.0f || frequencies.empty() ||
        2 * frequencies.size() > std::min(shape.head_dim, shape.index_dim) ||
        query_norm.size() != shape.head_dim || key_norm.size() != shape.head_dim ||
        index_query_norm.size() != shape.index_dim || index_key_norm.size() != shape.index_dim)
        throw std::invalid_argument("invalid QSA TP2 preparation parameters");

    if (shared_workspace) {
        if (!shared_workspace->state_->matches_geometry(hidden, shape))
            throw std::invalid_argument("shared QSA TP2 workspace geometry mismatch");
        s.work = std::move(shared_workspace);
    } else {
        s.work = std::make_shared<Qwen4CudaQsaTp2Workspace>(hidden, shape);
    }

    s.layer_index = layer_index;
    s.owner_device = owner_device;
    s.hidden = hidden;
    s.shape = shape;
    s.plan = validate_qsa_tp2_head_plan(hidden, shape.heads, shape.kv_heads, shape.head_dim);
    s.index_width = shape.index_heads * shape.index_dim;
    s.max_blocks = shape.capacity / shape.block_size;
    s.scored_blocks = s.max_blocks > shape.block_budget ? s.max_blocks : 0;
    s.pairs = frequencies.size();
    s.epsilon = epsilon;

    const auto upload_q8 = [](int dev, const Qwen4Weights::Q8Rows& part, Q8WeightDevice& dst) {
        validate_q8_shard(part);
        DeviceScope scope(dev);
        dst.rows = part.rows;
        dst.columns = part.columns;
        dst.code_stride = part.code_stride;
        dst.scale_stride = part.scale_stride;
        ck(cudaMalloc(&dst.codes, part.codes.size()), "allocate QSA TP2 Q8 codes");
        ck(cudaMalloc(&dst.scales, part.scales.size()), "allocate QSA TP2 Q8 scales");
        ck(cudaMemcpy(dst.codes, part.codes.data(), part.codes.size(), cudaMemcpyHostToDevice),
           "upload QSA TP2 Q8 codes");
        ck(cudaMemcpy(dst.scales, part.scales.data(), part.scales.size(), cudaMemcpyHostToDevice),
           "upload QSA TP2 Q8 scales");
    };

    const std::string base = "text/layers/" + std::to_string(layer_index) + "/attention/";
    const std::array<const char*, 4> sharded_names{"query", "key", "value", "gate"};
    const std::array<size_t, 4> sharded_rows{
        s.plan.query_width, s.plan.kv_width, s.plan.kv_width, s.plan.query_width};
    for (size_t i = 0; i < sharded_names.size(); ++i) {
        const auto whole = pack.packed_q8_rows(base + sharded_names[i], sharded_rows[i], hidden);
        for (int r = 0; r < 2; ++r) {
            const auto part = Qwen4Weights::q8_row_shard(
                whole, r * sharded_rows[i] / 2, (r + 1) * sharded_rows[i] / 2);
            upload_q8(r, part, s.rank[r].input[i]);
        }
    }

    const auto out_whole = pack.packed_q8_rows(base + "output", hidden, s.plan.query_width);
    for (int r = 0; r < 2; ++r) {
        const auto part = Qwen4Weights::q8_row_shard(out_whole, r * hidden / 2, (r + 1) * hidden / 2);
        upload_q8(r, part, s.rank[r].output);
    }

    // Indexer projections live solely on owner_device (zero weight replication).
    upload_q8(owner_device, pack.packed_q8_rows(base + "indexer_key", shape.index_dim, hidden),
              s.owner_index_key);
    upload_q8(owner_device, pack.packed_q8_rows(base + "indexer_query", s.index_width, hidden),
              s.owner_index_query);

    for (int r = 0; r < 2; ++r) {
        DeviceScope scope(r);
        auto& rs = s.rank[r];
        ck(cudaMalloc(&rs.keys, shape.capacity * s.plan.rank_kv_width * sizeof(__nv_bfloat16)),
           "allocate QSA TP2 rank keys");
        ck(cudaMalloc(&rs.values, shape.capacity * s.plan.rank_kv_width * sizeof(__half)),
           "allocate QSA TP2 rank values");
        ck(cudaMalloc(&rs.prep_weights, (s.pairs + 2 * shape.head_dim) * sizeof(float)),
           "allocate QSA TP2 rank prep weights");
        rs.frequency = rs.prep_weights;
        rs.q_norm = rs.frequency + s.pairs;
        rs.k_norm = rs.q_norm + shape.head_dim;
        ck(cudaMemcpy(rs.frequency, frequencies.data(), frequencies.size_bytes(), cudaMemcpyHostToDevice),
           "upload QSA TP2 rotary frequencies");
        ck(cudaMemcpy(rs.q_norm, query_norm.data(), query_norm.size_bytes(), cudaMemcpyHostToDevice),
           "upload QSA TP2 query norm");
        ck(cudaMemcpy(rs.k_norm, key_norm.data(), key_norm.size_bytes(), cudaMemcpyHostToDevice),
           "upload QSA TP2 key norm");
        ck(cudaStreamSynchronize(nullptr), "complete QSA TP2 rank initialization");
    }

    {
        DeviceScope scope(owner_device);
        ck(cudaMalloc(&s.owner_index_norms, 2 * shape.index_dim * sizeof(float)),
           "allocate QSA TP2 indexer norms");
        s.owner_iq_norm = s.owner_index_norms;
        s.owner_ik_norm = s.owner_iq_norm + shape.index_dim;
        ck(cudaMemcpy(s.owner_iq_norm, index_query_norm.data(), index_query_norm.size_bytes(),
                      cudaMemcpyHostToDevice),
           "upload QSA TP2 indexer query norm");
        ck(cudaMemcpy(s.owner_ik_norm, index_key_norm.data(), index_key_norm.size_bytes(),
                      cudaMemcpyHostToDevice),
           "upload QSA TP2 indexer key norm");
        if (s.max_blocks)
            ck(cudaMalloc(&s.owner_pools, s.max_blocks * shape.index_dim * sizeof(__half)),
               "allocate QSA TP2 owner pools");
        ck(cudaMalloc(&s.owner_raw_index, shape.capacity * shape.index_dim * sizeof(float)),
           "allocate QSA TP2 owner raw index");
        if (s.scored_blocks) {
            ck(cudaMalloc(&s.owner_scores, s.scored_blocks * sizeof(float)),
               "allocate QSA TP2 owner block scores");
            ck(cudaMalloc(&s.owner_ids, s.scored_blocks * sizeof(unsigned)),
               "allocate QSA TP2 owner block IDs");
        }
        ck(cudaStreamSynchronize(nullptr), "complete QSA TP2 owner indexer initialization");
    }

    s.bind_workspace_groups();
}

Qwen4CudaQsaLayerTp2::~Qwen4CudaQsaLayerTp2() = default;

Qwen4DeviceActivation Qwen4CudaQsaLayerTp2::step(size_t position, Qwen4DeviceActivation x) {
    auto& s = *state_;
    auto& ws = *s.work->state_;
    if (s.failed || ws.failed)
        throw std::logic_error("QSA TP2 layer requires recovery or reconstruction");
    const int owner = s.owner_device;
    if (position >= s.shape.capacity || !x.data || !x.ready || x.device != owner || x.size != s.hidden)
        throw std::invalid_argument("invalid QSA TP2 input or position");
#ifdef SM120_F024A2_INJECT
    const bool sparse = (position + 1) / s.shape.block_size > s.shape.block_budget;
    if (s.inject_stage == 2 && !sparse) {
        s.inject_stage = -1;
        throw std::invalid_argument("QSA TP2 sparse ids P2P injection requires a sparse position");
    }
#endif

    if (x.data != s.last_validated_input) {
        DeviceScope d_owner(owner);
        cudaPointerAttributes a{};
        const auto status = cudaPointerGetAttributes(&a, x.data);
        if (status != cudaSuccess) {
            cudaGetLastError();
            throw std::invalid_argument("invalid QSA TP2 input pointer");
        }
        if (a.type != cudaMemoryTypeDevice || a.device != owner)
            throw std::invalid_argument("QSA TP2 input must belong to owner GPU");
        s.last_validated_input = x.data;
    }

    try {
        s.bind_workspace_groups();
        DeviceScope d_owner(owner);
        cudaStream_t s_owner = ws.res.rank[owner].stream;
        if (ws.has_last_step && ws.last_owner != owner) {
            ck(cudaStreamWaitEvent(s_owner, ws.res.rank[ws.last_owner].output_ready, 0),
               "order QSA TP2 owner switch after previous layer");
        }
        ck(cudaStreamWaitEvent(s_owner, static_cast<cudaEvent_t>(x.ready), 0),
           "wait QSA TP2 input producer");

        s.enqueue_body(position, x.data);
        ck(cudaEventRecord(ws.res.rank[owner].output_ready, s_owner), "record QSA TP2 output");
        ws.has_last_step = true;
        ws.last_owner = owner;
        return {ws.res.rank[owner].output, s.hidden, owner, ws.res.rank[owner].output_ready};
    } catch (...) {
        s.failed = true;
        ws.failed = true;
        ws.res.drain();
        throw;
    }
}

void Qwen4CudaQsaLayerTp2::restore_during_recovery() {
    auto& s = *state_;
    auto& ws = *s.work->state_;
    try {
        s.bind_workspace_groups();
        s.last_validated_input = nullptr;
#ifdef SM120_F024A2_INJECT
        s.inject_stage = -1;
#endif
        s.failed = false;
    } catch (...) {
        s.failed = true;
        ws.failed = true;
        ws.res.drain();
        throw;
    }
}

void Qwen4CudaQsaLayerTp2::recover() {
    auto& s = *state_;
    auto& ws = *s.work->state_;
    if (!s.failed && !ws.failed)
        return;
    s.work->begin_recovery();
    restore_during_recovery();
    s.work->finish_recovery();
}

void Qwen4CudaQsaLayerTp2::read_pending_sum(size_t position, std::span<float> sum) const {
    const auto& s = *state_;
    const auto& ws = *s.work->state_;
    if (s.failed || ws.failed)
        throw std::logic_error("failed QSA TP2 requires recovery");
    if (position > s.shape.capacity || sum.size() != s.shape.index_dim)
        throw std::invalid_argument("invalid QSA TP2 pending index prefix");
    const size_t count = position % s.shape.block_size;
    std::ranges::fill(sum, 0.0f);
    if (!count)
        return;
    std::vector<float> rows(count * s.shape.index_dim);
    const DeviceScope current(s.owner_device);
    cudaStream_t stream = ws.res.rank[s.owner_device].stream;
    try {
        ck(cudaMemcpyAsync(rows.data(), s.owner_raw_index + (position - count) * s.shape.index_dim,
                           rows.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
           "read QSA TP2 pending index keys");
        ck(cudaStreamSynchronize(stream), "finish reading QSA TP2 pending index keys");
    } catch (...) {
        cudaStreamSynchronize(stream);
        throw;
    }
    for (size_t i = 0; i < count; ++i)
        for (size_t dim = 0; dim < s.shape.index_dim; ++dim)
            sum[dim] += rows[i * s.shape.index_dim + dim];
}

void Qwen4CudaQsaLayerTp2::read_selection(size_t position, std::vector<size_t>& selected,
                                          std::vector<float>& scores) const {
    const auto& s = *state_;
    const auto& ws = *s.work->state_;
    if (s.failed || ws.failed)
        throw std::logic_error("failed QSA TP2 requires recovery");
    if (position >= s.shape.capacity)
        throw std::invalid_argument("invalid QSA TP2 selection position");
    const size_t visible = position + 1;
    const size_t complete = visible / s.shape.block_size;
    std::vector<unsigned> selected_blocks;
    scores.clear();
    if (complete > s.shape.block_budget) {
        selected_blocks.resize(s.shape.block_budget);
        scores.resize(complete);
        const DeviceScope current(s.owner_device);
        cudaStream_t stream = ws.res.rank[s.owner_device].stream;
        try {
            ck(cudaMemcpyAsync(selected_blocks.data(), s.owner_ids,
                               selected_blocks.size() * sizeof(unsigned),
                               cudaMemcpyDeviceToHost, stream),
               "read QSA TP2 selected blocks");
            ck(cudaMemcpyAsync(scores.data(), s.owner_scores, scores.size() * sizeof(float),
                               cudaMemcpyDeviceToHost, stream),
               "read QSA TP2 block scores");
            ck(cudaStreamSynchronize(stream), "finish reading QSA TP2 selection");
        } catch (...) {
            cudaStreamSynchronize(stream);
            throw;
        }
    }
    decode_selection(selected, selected_blocks, visible, s.shape.block_size);
}

#ifdef SM120_F019_CACHE_TRACE
std::vector<unsigned char> Qwen4CudaQsaLayerTp2::read_valid_cache(size_t position) const {
    const auto& s = *state_;
    const auto& ws = *s.work->state_;
    if (s.failed || ws.failed)
        throw std::logic_error("failed QSA TP2 requires recovery");
    if (position > s.shape.capacity)
        throw std::invalid_argument("invalid QSA TP2 cache snapshot prefix");
    const size_t kv_bytes = position * s.plan.kv_width * sizeof(__nv_bfloat16);
    const size_t half_kv_bytes = position * s.plan.rank_kv_width * sizeof(__nv_bfloat16);
    const size_t pool_bytes = (position / s.shape.block_size) * s.shape.index_dim * sizeof(__half);
    const size_t raw_bytes = position * s.shape.index_dim * sizeof(float);
    std::vector<unsigned char> result(2 * kv_bytes + pool_bytes + raw_bytes);

    for (int r = 0; r < 2; ++r) {
        DeviceScope scope(r);
        ck(cudaStreamSynchronize(ws.res.rank[r].stream), "synchronize QSA TP2 cache snapshot");
        if (position) {
            ck(cudaMemcpy2D(result.data() + static_cast<size_t>(r) * half_kv_bytes,
                            position * sizeof(__nv_bfloat16), s.rank[r].keys,
                            s.shape.capacity * sizeof(__nv_bfloat16),
                            position * sizeof(__nv_bfloat16), s.plan.rank_kv_width,
                            cudaMemcpyDeviceToHost),
               "read QSA TP2 strided cached keys");
            ck(cudaMemcpy2D(result.data() + kv_bytes + static_cast<size_t>(r) * s.plan.rank_kv_width * sizeof(__half),
                            s.plan.kv_width * sizeof(__half), s.rank[r].values,
                            s.plan.rank_kv_width * sizeof(__half),
                            s.plan.rank_kv_width * sizeof(__half), position,
                            cudaMemcpyDeviceToHost),
               "read QSA TP2 cached values");
        }
    }
    {
        DeviceScope scope(s.owner_device);
        if (pool_bytes)
            ck(cudaMemcpy(result.data() + 2 * kv_bytes, s.owner_pools, pool_bytes, cudaMemcpyDeviceToHost),
               "read QSA TP2 cached pools");
        if (raw_bytes)
            ck(cudaMemcpy(result.data() + 2 * kv_bytes + pool_bytes, s.owner_raw_index, raw_bytes,
                          cudaMemcpyDeviceToHost),
               "read QSA TP2 cached raw index");
    }
    return result;
}
#endif

#ifdef SM120_F024A2_INJECT
void Qwen4CudaQsaLayerTp2::inject_p2p_error_once(int stage) {
    if (stage < 0 || stage > 3)
        throw std::invalid_argument("invalid QSA TP2 P2P error injection stage (expected 0..3)");
    state_->inject_stage = stage;
}
#endif

bool Qwen4CudaQsaLayerTp2::failed() const noexcept {
    return state_->failed || (state_->work && state_->work->failed());
}
size_t Qwen4CudaQsaLayerTp2::layer_index() const noexcept { return state_->layer_index; }
int Qwen4CudaQsaLayerTp2::owner_device() const noexcept { return state_->owner_device; }
const Qwen4CudaQsaCache::Shape& Qwen4CudaQsaLayerTp2::shape() const noexcept { return state_->shape; }
const std::shared_ptr<Qwen4CudaQsaTp2Workspace>& Qwen4CudaQsaLayerTp2::workspace() const noexcept {
    return state_->work;
}

void Qwen4CudaQsaLayerTp2::wait_for_consumer(Qwen4DeviceActivation consumer) {
    auto& s = *state_;
    auto& ws = *s.work->state_;
    if (s.failed || ws.failed)
        throw std::logic_error("QSA TP2 layer requires recovery or reconstruction");
    const int owner = s.owner_device;
    if (consumer.device != owner || !consumer.ready)
        throw std::invalid_argument("invalid QSA TP2 consumer");
    try {
        DeviceScope d_owner(owner);
        // Ordering owner's stream after consumer.ready transitively protects both
        // owner's direct write to output[owner_out_off..] and peer's push to
        // output[peer_out_off..] because peer's stream waits on owner's x_pushed
        // before running the next step.
        ck(cudaStreamWaitEvent(ws.res.rank[owner].stream, static_cast<cudaEvent_t>(consumer.ready), 0),
           "wait QSA TP2 output consumer");
    } catch (...) {
        s.failed = true;
        ws.failed = true;
        ws.res.drain();
        throw;
    }
}

void Qwen4CudaQsaLayerTp2::synchronize() noexcept { state_->drain(); }

void Qwen4CudaQsaLayerTp2::synchronize_checked() {
    auto& s = *state_;
    if (s.failed)
        throw std::logic_error("QSA TP2 layer requires recovery");
    s.work->synchronize_checked();
}

} // namespace sm120
