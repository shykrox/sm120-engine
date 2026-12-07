#include "qwen4_head_cuda.hpp"
#include "qwen4_hc_cuda.hpp"
#include "../runtime/qwen4_head.hpp"

#include <cub/device/device_reduce.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>

#include <cfloat>

namespace sm120 {
namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

class DeviceScope {
    int previous_ = 0;
    const int device_;

public:
    explicit DeviceScope(int device) : device_(device) {
        check(cudaGetDevice(&previous_), "get CUDA device");
        if (previous_ != device_)
            check(cudaSetDevice(device_), "set CUDA device");
    }

    ~DeviceScope() {
        if (previous_ != device_)
            cudaSetDevice(previous_);
    }
};

constexpr int warp_size = 32;
constexpr int warps = 8;
constexpr int values_per_lane = 8;
constexpr int group_width = 64;
constexpr int hc_threads = 128;
constexpr int hc_streams = 4;
constexpr size_t head_batch_capacity = 8;

__global__ void head_normalize(const float* residual, const float* norm, float* normalized,
                               float* down_input, int* invalid, size_t hidden, float epsilon) {
    extern __shared__ float squared[];
    __shared__ float inverse_rms;
    const size_t token_offset = size_t(blockIdx.y) * hc_streams * hidden;
    residual += token_offset;
    normalized += token_offset;
    down_input += token_offset;
    const size_t start = size_t(blockIdx.x) * hidden;
    bool finite = true;
    for (size_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        const float value = residual[start + h];
        finite &= isfinite(value);
        squared[h] = __fmul_rn(value, value);
    }
    if (__syncthreads_count(!finite) && threadIdx.x == 0)
        atomicExch(invalid, 1);
    if (threadIdx.x == 0) {
        float sum = 0;
        #pragma unroll 8
        for (size_t h = 0; h < hidden; ++h)
            sum = __fadd_rn(sum, squared[h]);
        inverse_rms = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum, float(hidden)), epsilon)));
    }
    __syncthreads();
    for (size_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        const size_t i = start + h;
        const float value = __fmul_rn(__fmul_rn(residual[i], inverse_rms), __fadd_rn(1.0f, norm[i]));
        normalized[i] = value;
        down_input[i] = __half2float(__float2half_rn(value));
    }
}

__device__ float head_sigmoid(float value) {
    const float exponential = float(exp(-double(value)));
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, exponential));
}

// Coalesce weights across rows and keep the accumulation order within each row.
__device__ float head_dot(const float* weights, const float* input, size_t row,
                          size_t rows, size_t columns) {
    float sum = 0;
    for (size_t column = 0; column < columns; ++column)
        sum = __fadd_rn(sum, __fmul_rn(weights[column * rows + row], input[column]));
    return sum;
}

__global__ void head_down(const float* down, const float* input, float* lowrank,
                          size_t width, size_t rank) {
    input += size_t(blockIdx.y) * width;
    lowrank += size_t(blockIdx.y) * rank;
    const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < rank) {
        const float value = __fdiv_rn(head_dot(down, input, row, rank, width), float(hc_streams));
        lowrank[row] = __half2float(__float2half_rn(__fmul_rn(value, head_sigmoid(value))));
    }
}

__global__ void head_up(const float* up, const float* lowrank, const float* normalized,
                        float* activation, size_t hidden, size_t rank) {
    lowrank += size_t(blockIdx.y) * rank;
    normalized += size_t(blockIdx.y) * hc_streams * hidden;
    activation += size_t(blockIdx.y) * hidden;
    const size_t h = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (h >= hidden)
        return;
    float sum = 0;
    for (size_t stream = 0; stream < hc_streams; ++stream) {
        const size_t row = stream * hidden + h;
        const float gate = head_sigmoid(head_dot(up, lowrank, row, hc_streams * hidden, rank));
        sum = __fadd_rn(sum, __fmul_rn(normalized[row], gate));
    }
    activation[h] = __bfloat162float(__float2bfloat16_rn(__fdiv_rn(sum, float(hc_streams))));
}

void upload_matrix(float* target, std::span<const float> source, size_t rows, size_t columns,
                   std::span<float> transposed) {
    for (size_t row = 0; row < rows; ++row)
        for (size_t column = 0; column < columns; ++column)
            transposed[column * rows + row] = source[row * columns + column];
    check(cudaMemcpy(target, transposed.data(), source.size_bytes(), cudaMemcpyHostToDevice),
          "upload CUDA head HC projection");
}

template<size_t Tokens>
__global__ void q6_vocabulary(const float* __restrict__ activation,
                              const uint32_t* __restrict__ low_codes,
                              const uint16_t* __restrict__ high_codes,
                              const __half* __restrict__ scales,
                              float* __restrict__ logits, size_t rows, size_t columns) {
    const unsigned lane = threadIdx.x % warp_size;
    const size_t row = size_t(blockIdx.x) * warps + threadIdx.x / warp_size;
    if (row >= rows)
        return;
    float sum[Tokens]{};
    for (size_t column = lane * values_per_lane; column < columns;
         column += warp_size * values_per_lane) {
        const size_t index = row * columns + column;
        const uint32_t low = low_codes[index / values_per_lane];
        const uint16_t high = high_codes[index / values_per_lane];
        const float scale = __half2float(scales[index / group_width]);
#pragma unroll
        for (int i = 0; i < values_per_lane; ++i) {
            const int bits = ((low >> (4 * i)) & 15) | (((high >> (2 * i)) & 3) << 4);
            const float weight = ((bits ^ 32) - 32) * scale;
            // Each token uses the scalar path's coordinate and reduction order.
#pragma unroll
            for (size_t t = 0; t < Tokens; ++t)
                sum[t] = fmaf(weight, activation[t * columns + column + i], sum[t]);
        }
    }
#pragma unroll
    for (size_t t = 0; t < Tokens; ++t) {
        for (int offset = warp_size / 2; offset; offset /= 2)
            sum[t] += __shfl_down_sync(0xffffffffu, sum[t], offset);
        if (lane == 0)
            logits[t * rows + row] = __bfloat162float(__float2bfloat16_rn(sum[t]));
    }
}

constexpr unsigned missing_row = 0xffffffffu;

struct Candidate {
    float logit = -FLT_MAX;
    unsigned row = missing_row;
    unsigned nonfinite = 0;
};

struct ReadCandidate {
    const float* logits;
    const unsigned char* public_ids;

    __device__ Candidate operator()(unsigned row) const {
        const float logit = logits[row];
        if (!isfinite(logit))
            return {-FLT_MAX, missing_row, 1};
        if (public_ids[row])
            return {logit, row, 0};
        return {};
    }
};

struct ChooseBest {
    __host__ __device__ Candidate operator()(Candidate a, Candidate b) const {
        Candidate best = a.logit > b.logit || (a.logit == b.logit && a.row < b.row) ? a : b;
        best.nonfinite = a.nonfinite | b.nonfinite;
        return best;
    }
};

} // namespace

struct Qwen4CudaHead::Storage {
    const int device;
    size_t first_row = 0, rows = 0, columns = 0;
    unsigned char* packed = nullptr;
    uint32_t* low = nullptr;
    uint16_t* high = nullptr;
    __half* scales = nullptr;
    float* input = nullptr;
    float* output = nullptr;
    unsigned char* public_ids = nullptr;
    Candidate* best = nullptr;
    void* reduce_scratch = nullptr;
    size_t reduce_bytes = 0;
    bool mask_ready = false;
    cudaStream_t stream = nullptr;

    Storage* resident_peer = nullptr;
    size_t rank = 0;
    float epsilon = 0;
    float* mixer_arena = nullptr;
    int* invalid_residual = nullptr;
    cudaEvent_t collapse_ready = nullptr;
    float* logits_read = nullptr;
    Candidate* best_read = nullptr;
    int* invalid_read = nullptr;

    float* batch_input = nullptr;
    float* batch_output = nullptr;
    float* batch_mixer = nullptr;
    float* batch_logits_read = nullptr;
    Candidate* batch_best = nullptr;
    Candidate* batch_best_read = nullptr;

    explicit Storage(int gpu) : device(gpu) {}

    template<size_t Tokens>
    void launch_projection(const float* activation, float* logits) const {
        q6_vocabulary<Tokens><<<(rows + warps - 1) / warps, warp_size * warps, 0, stream>>>(
            activation, low, high, scales, logits, rows, columns);
        check(cudaGetLastError(), "launch Qwen4 Q6 vocabulary projection");
    }

    void launch_projection() const { launch_projection<1>(input, output); }

    void launch_projection(std::span<const float> collapsed) const {
        check(cudaMemcpyAsync(input, collapsed.data(), collapsed.size_bytes(),
                              cudaMemcpyHostToDevice, stream), "upload Qwen4 Q6 activation");
        launch_projection();
    }

    void reduce(const float* logits, Candidate* destination, void* scratch, size_t& bytes) const {
        const auto candidates = thrust::make_transform_iterator(thrust::make_counting_iterator(0u),
                                                                ReadCandidate{logits, public_ids});
        check(cub::DeviceReduce::Reduce(scratch, bytes, candidates, destination, rows, ChooseBest{}, Candidate{}, stream),
              "reduce CUDA Q6 vocabulary shard");
    }

    void reduce(void* scratch, size_t& bytes) const { reduce(output, best, scratch, bytes); }

    std::optional<Qwen4CudaHeadBest> candidate(Candidate result) const {
        if (result.nonfinite)
            throw std::runtime_error("non-finite Qwen4 logit");
        if (result.row == missing_row)
            return std::nullopt;
        return Qwen4CudaHeadBest{first_row + result.row, result.logit};
    }

    Qwen4CudaHeadBest merge_best(const Storage& peer, Candidate left, Candidate right) const {
        const auto local = candidate(left);
        const auto remote = peer.candidate(right);
        if (!local && !remote)
            throw std::logic_error("empty public vocabulary on CUDA");
        if (!remote || (local && (local->logit > remote->logit ||
                                 (local->logit == remote->logit && local->id < remote->id))))
            return *local;
        return *remote;
    }

    void prepare_resident_output() {
        const DeviceScope current(device);
        if (!logits_read)
            check(cudaMallocHost(&logits_read, rows * sizeof(float)), "allocate pinned Qwen4 logits");
        if (!best_read)
            check(cudaMallocHost(&best_read, sizeof(Candidate)), "allocate pinned Qwen4 best candidate");
    }

    void read_resident_output(bool greedy) const {
        const DeviceScope current(device);
        if (greedy) {
            size_t bytes = reduce_bytes;
            reduce(reduce_scratch, bytes);
            check(cudaMemcpyAsync(best_read, best, sizeof(Candidate), cudaMemcpyDeviceToHost, stream),
                  "read CUDA Q6 best candidate");
        } else {
            check(cudaMemcpyAsync(logits_read, output, rows * sizeof(float), cudaMemcpyDeviceToHost, stream),
                  "read CUDA Q6 logits");
        }
    }

    void prepare_batch(bool greedy) {
        const DeviceScope current(device);
        if (!batch_input)
            check(cudaMalloc(&batch_input, head_batch_capacity * columns * sizeof(float)),
                  "allocate Qwen4 head batch activations");
        if (!batch_output)
            check(cudaMalloc(&batch_output, head_batch_capacity * rows * sizeof(float)),
                  "allocate Qwen4 head batch logits");
        if (greedy) {
            if (!batch_best)
                check(cudaMalloc(&batch_best, head_batch_capacity * sizeof(Candidate)),
                      "allocate Qwen4 head batch best candidates");
            if (!batch_best_read)
                check(cudaMallocHost(&batch_best_read, head_batch_capacity * sizeof(Candidate)),
                      "allocate pinned Qwen4 head batch best candidates");
        } else if (!batch_logits_read) {
            check(cudaMallocHost(&batch_logits_read, head_batch_capacity * rows * sizeof(float)),
                  "allocate pinned Qwen4 head batch logits");
        }
    }

    void launch_batch(size_t count) const {
        switch (count) {
        case 1: launch_projection<1>(batch_input, batch_output); break;
        case 2: launch_projection<2>(batch_input, batch_output); break;
        case 3: launch_projection<3>(batch_input, batch_output); break;
        case 4: launch_projection<4>(batch_input, batch_output); break;
        case 5: launch_projection<5>(batch_input, batch_output); break;
        case 6: launch_projection<6>(batch_input, batch_output); break;
        case 7: launch_projection<7>(batch_input, batch_output); break;
        case 8: launch_projection<8>(batch_input, batch_output); break;
        default: throw std::logic_error("invalid Qwen4 head batch size");
        }
    }

    void read_batch_output(size_t count, bool greedy) const {
        const DeviceScope current(device);
        if (greedy) {
            for (size_t t = 0; t < count; ++t) {
                size_t bytes = reduce_bytes;
                reduce(batch_output + t * rows, batch_best + t, reduce_scratch, bytes);
            }
            check(cudaMemcpyAsync(batch_best_read, batch_best, count * sizeof(Candidate),
                                  cudaMemcpyDeviceToHost, stream), "read Qwen4 head batch best candidates");
        } else {
            check(cudaMemcpyAsync(batch_logits_read, batch_output, count * rows * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream), "read Qwen4 head batch logits");
        }
    }

    void launch_collapse(Qwen4DeviceActivation residual, size_t count, float* scratch, float* activation) const {
        const size_t width = hc_streams * columns;
        const float* norm = mixer_arena;
        const float* down = norm + width;
        const float* up = down + width * rank;
        float* normalized = scratch;
        float* down_input = normalized + count * width;
        float* lowrank = down_input + count * width;
        check(cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(residual.ready), 0), "wait for Qwen4 head residual");
        check(cudaMemsetAsync(invalid_residual, 0, sizeof(int), stream), "reset CUDA head residual status");
        head_normalize<<<dim3(hc_streams, count), hc_threads, columns * sizeof(float), stream>>>(
            residual.data, norm, normalized, down_input, invalid_residual, columns, epsilon);
        check(cudaGetLastError(), "launch CUDA head RMSNorm");
        head_down<<<dim3((rank + hc_threads - 1) / hc_threads, count), hc_threads, 0, stream>>>(
            down, down_input, lowrank, width, rank);
        check(cudaGetLastError(), "launch CUDA head HC Down");
        head_up<<<dim3((columns + hc_threads - 1) / hc_threads, count), hc_threads, 0, stream>>>(
            up, lowrank, normalized, activation, columns, rank);
        check(cudaGetLastError(), "launch CUDA head HC Up and collapse");
        check(cudaEventRecord(collapse_ready, stream), "publish CUDA head activation");
    }

    cudaError_t synchronize() const {
        const DeviceScope current(device);
        return cudaStreamSynchronize(stream);
    }

    ~Storage() {
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess ||
            (previous != device && cudaSetDevice(device) != cudaSuccess))
            return;
        if (stream) {
            if (logits_read || collapse_ready)
                cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        if (collapse_ready)
            cudaEventDestroy(collapse_ready);
        if (logits_read)
            cudaFreeHost(logits_read);
        if (best_read)
            cudaFreeHost(best_read);
        if (invalid_read)
            cudaFreeHost(invalid_read);
        if (batch_best_read)
            cudaFreeHost(batch_best_read);
        if (batch_logits_read)
            cudaFreeHost(batch_logits_read);
        if (batch_best)
            cudaFree(batch_best);
        if (batch_mixer)
            cudaFree(batch_mixer);
        if (batch_output)
            cudaFree(batch_output);
        if (batch_input)
            cudaFree(batch_input);
        cudaFree(invalid_residual);
        cudaFree(mixer_arena);
        cudaFree(reduce_scratch);
        cudaFree(best);
        cudaFree(public_ids);
        cudaFree(output);
        cudaFree(input);
        cudaFree(packed);
        if (previous != device)
            cudaSetDevice(previous);
    }
};

Qwen4CudaHead::Qwen4CudaHead(const Qwen4Head& head, int device)
    : Qwen4CudaHead(head, device, 0, head.projection().rows) {}

Qwen4CudaHead::Qwen4CudaHead(const Qwen4Head& head, int device, size_t first_row, size_t rows)
    : head_(head), weights_(std::make_unique<Storage>(device)) {
    const auto source = head.projection();
    if (!rows || first_row > source.rows || rows > source.rows - first_row)
        throw std::invalid_argument("invalid Q6 vocabulary shard");
    const DeviceScope current(device);
    auto& w = *weights_;
    w.first_row = first_row;
    w.rows = rows;
    w.columns = source.columns;
    const auto low = source.low_codes.subspan(first_row * w.columns / 2, rows * w.columns / 2);
    const auto high = source.high_codes.subspan(first_row * w.columns / 4, rows * w.columns / 4);
    const auto scales_fp32 = source.scales.subspan(first_row * w.columns / group_width,
                                                  rows * w.columns / group_width);
    const size_t packed_bytes = low.size_bytes() + high.size_bytes() + scales_fp32.size() * sizeof(__half);
    check(cudaMalloc(&w.packed, packed_bytes), "allocate Q6 vocabulary on CUDA device");
    w.low = reinterpret_cast<uint32_t*>(w.packed);
    w.high = reinterpret_cast<uint16_t*>(w.packed + low.size_bytes());
    w.scales = reinterpret_cast<__half*>(w.packed + low.size_bytes() + high.size_bytes());
    check(cudaMemcpy(w.low, low.data(), low.size_bytes(), cudaMemcpyHostToDevice), "upload Q6 low codes");
    check(cudaMemcpy(w.high, high.data(), high.size_bytes(), cudaMemcpyHostToDevice), "upload Q6 high codes");
    std::vector<__half> scales(scales_fp32.size());
    std::transform(scales_fp32.begin(), scales_fp32.end(), scales.begin(),
                   [](float value) { return __float2half_rn(value); });
    check(cudaMemcpy(w.scales, scales.data(), scales.size() * sizeof(__half), cudaMemcpyHostToDevice),
          "upload Q6 scales");
    check(cudaMalloc(&w.input, w.columns * sizeof(float)), "allocate CUDA Q6 input");
    check(cudaMalloc(&w.output, w.rows * sizeof(float)), "allocate CUDA Q6 logits");
    check(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking), "create CUDA Q6 stream");
}

Qwen4CudaHead::~Qwen4CudaHead() = default;

std::vector<float> Qwen4CudaHead::project(std::span<const float> collapsed) {
    const auto& w = *weights_;
    if (collapsed.size() != w.columns)
        throw std::runtime_error("invalid Qwen4 CUDA head activation size");
    const DeviceScope current(w.device);
    std::vector<float> logits(w.rows);
    try {
        w.launch_projection(collapsed);
        check(cudaMemcpyAsync(logits.data(), w.output, logits.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, w.stream), "read Qwen4 Q6 logits");
        check(cudaStreamSynchronize(w.stream), "finish Qwen4 Q6 vocabulary projection");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    return logits;
}

std::vector<float> Qwen4CudaHead::forward(std::span<const float> residual) {
    return project(head_.collapse(residual));
}

void Qwen4CudaHead::set_public_ids(const std::vector<bool>& global_mask) {
    auto& w = *weights_;
    if (global_mask.size() != head_.projection().rows)
        throw std::invalid_argument("invalid Qwen4 public vocabulary mask size");
    std::vector<unsigned char> local_mask(w.rows);
    for (size_t row = 0; row < w.rows; ++row)
        local_mask[row] = global_mask[w.first_row + row];
    const DeviceScope current(w.device);
    if (!w.public_ids)
        check(cudaMalloc(&w.public_ids, w.rows), "allocate CUDA Q6 public vocabulary mask");
    if (!w.best)
        check(cudaMalloc(&w.best, sizeof(Candidate)), "allocate CUDA Q6 best candidate");
    if (!w.reduce_scratch) {
        w.reduce(nullptr, w.reduce_bytes);
        check(cudaMalloc(&w.reduce_scratch, w.reduce_bytes), "allocate CUDA Q6 reduction scratch");
    }
    w.mask_ready = false;
    try {
        check(cudaMemcpyAsync(w.public_ids, local_mask.data(), local_mask.size(), cudaMemcpyHostToDevice,
                              w.stream), "upload CUDA Q6 public vocabulary mask");
        check(cudaStreamSynchronize(w.stream), "finish CUDA Q6 public vocabulary mask upload");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    w.mask_ready = true;
}

std::optional<Qwen4CudaHeadBest> Qwen4CudaHead::greedy(std::span<const float> collapsed) {
    const auto& w = *weights_;
    if (collapsed.size() != w.columns)
        throw std::runtime_error("invalid Qwen4 CUDA head activation size");
    if (!w.mask_ready)
        throw std::logic_error("CUDA Q6 greedy requires a public vocabulary mask");
    const DeviceScope current(w.device);
    Candidate best;
    try {
        w.launch_projection(collapsed);
        size_t bytes = w.reduce_bytes;
        w.reduce(w.reduce_scratch, bytes);
        check(cudaMemcpyAsync(&best, w.best, sizeof(best), cudaMemcpyDeviceToHost, w.stream),
              "read CUDA Q6 best candidate");
        check(cudaStreamSynchronize(w.stream), "finish CUDA Q6 vocabulary reduction");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    return w.candidate(best);
}

void Qwen4CudaHead::enable_resident(Qwen4CudaHead& peer) {
    auto& w = *weights_;
    auto& other = *peer.weights_;
    if (&head_ != &peer.head_ || w.device == other.device ||
        w.rows + other.rows != head_.projection().rows ||
        (w.first_row ? other.first_row != 0 || other.rows != w.first_row
                     : other.first_row != w.rows))
        throw std::invalid_argument("invalid Qwen4 resident head shards");
    if (w.resident_peer == &other)
        return;
    if (w.resident_peer)
        throw std::logic_error("Qwen4 resident head already has a peer");

    const DeviceScope current(w.device);
    {
        const DeviceScope receiving(other.device);
        int accessible = 0;
        check(cudaDeviceCanAccessPeer(&accessible, other.device, w.device), "query Qwen4 head P2P");
        if (!accessible)
            throw std::runtime_error("Qwen4 resident head requires GPU P2P");
        const auto enabled = cudaDeviceEnablePeerAccess(w.device, 0);
        if (enabled == cudaErrorPeerAccessAlreadyEnabled)
            cudaGetLastError();
        else
            check(enabled, "enable Qwen4 head P2P");
    }
    const auto mixer = head_.mixer();
    const size_t width = hc_streams * w.columns;
    const size_t matrix_elements = width * mixer.rank;
    if (!w.mixer_arena)
        check(cudaMalloc(&w.mixer_arena, (3 * width + 2 * matrix_elements + mixer.rank) * sizeof(float)),
              "allocate CUDA head HC weights and scratch");
    if (!w.invalid_residual)
        check(cudaMalloc(&w.invalid_residual, sizeof(int)), "allocate CUDA head residual status");
    if (!w.invalid_read)
        check(cudaMallocHost(&w.invalid_read, sizeof(int)), "allocate pinned CUDA head residual status");
    if (!w.collapse_ready)
        check(cudaEventCreateWithFlags(&w.collapse_ready, cudaEventDisableTiming), "create CUDA head event");
    check(cudaMemcpy(w.mixer_arena, mixer.norm.data(), mixer.norm.size_bytes(), cudaMemcpyHostToDevice),
          "upload CUDA head HC norm");
    std::vector<float> transposed(matrix_elements);
    upload_matrix(w.mixer_arena + width, mixer.down, mixer.rank, width, transposed);
    upload_matrix(w.mixer_arena + width + matrix_elements, mixer.up, width, mixer.rank, transposed);
    check(cudaStreamSynchronize(nullptr), "finish CUDA head HC weight uploads");
    w.prepare_resident_output();
    other.prepare_resident_output();
    w.rank = mixer.rank;
    w.epsilon = mixer.epsilon;
    w.resident_peer = &other;
}

Qwen4DeviceActivation Qwen4CudaHead::collapse_device(Qwen4DeviceActivation residual) {
    const auto& w = *weights_;
    const size_t width = hc_streams * w.columns;
    if (!w.resident_peer || residual.device != w.device || residual.size != width ||
        !residual.data || !residual.ready)
        throw std::invalid_argument("invalid Qwen4 device head residual");
    const DeviceScope current(w.device);
    w.launch_collapse(residual, 1, w.mixer_arena + width * (1 + 2 * w.rank), w.input);
    return {w.input, w.columns, w.device, w.collapse_ready};
}

Qwen4CudaHeadResult Qwen4CudaHead::evaluate_resident(Qwen4DeviceActivation residual, Qwen4CudaHead& peer,
                                                     bool greedy, std::span<const uint64_t> stop_ids) {
    const auto& w = *weights_;
    const auto& other = *peer.weights_;
    if (w.resident_peer != &other)
        throw std::logic_error("Qwen4 resident head was not prepared with these shards");
    if (greedy && (!w.mask_ready || !other.mask_ready))
        throw std::logic_error("CUDA Q6 greedy requires a public vocabulary mask");
    const DeviceScope current(w.device);
    Qwen4CudaHeadResult result;
    const auto finish = [&] {
        const auto local_status = w.synchronize();
        const auto peer_status = other.synchronize();
        check(local_status, "finish local Qwen4 head");
        check(peer_status, "finish peer Qwen4 head");
    };
    try {
        collapse_device(residual);
        check(cudaMemcpyAsync(w.invalid_read, w.invalid_residual, sizeof(int), cudaMemcpyDeviceToHost, w.stream),
              "read CUDA head residual status");
        w.launch_projection();
        {
            const DeviceScope receiving(other.device);
            check(cudaStreamWaitEvent(other.stream, w.collapse_ready, 0), "wait for Qwen4 peer head activation");
            check(cudaMemcpyPeerAsync(other.input, other.device, w.input, w.device, w.columns * sizeof(float),
                                      other.stream), "copy Qwen4 head activation to peer");
            other.launch_projection();
        }
        w.read_resident_output(greedy);
        other.read_resident_output(greedy);
        finish();
        if (*w.invalid_read)
            throw std::runtime_error("invalid Qwen4 head residual");
        if (greedy) {
            result.best = w.merge_best(other, *w.best_read, *other.best_read);
            if (std::ranges::find(stop_ids, result.best->id) == stop_ids.end())
                return result;
            w.read_resident_output(false);
            other.read_resident_output(false);
            finish();
        }
        result.logits.resize(w.rows + other.rows);
        std::copy_n(w.logits_read, w.rows, result.logits.begin() + w.first_row);
        std::copy_n(other.logits_read, other.rows, result.logits.begin() + other.first_row);
    } catch (...) {
        // Drain both streams before a retried head can reuse either shard's buffers.
        cudaStreamSynchronize(w.stream);
        try {
            other.synchronize();
        } catch (...) {}
        throw;
    }
    return result;
}

std::vector<Qwen4CudaHeadResult> Qwen4CudaHead::evaluate_resident_batch(Qwen4DeviceActivation residuals,
                                                                     size_t count, Qwen4CudaHead& peer,
                                                                     bool greedy) {
    auto& w = *weights_;
    auto& other = *peer.weights_;
    const size_t width = hc_streams * w.columns;
    if (w.resident_peer != &other)
        throw std::logic_error("Qwen4 resident head was not prepared with these shards");
    if (!count || count > head_batch_capacity || residuals.size != count * width ||
        residuals.device != w.device || !residuals.data || !residuals.ready)
        throw std::invalid_argument("invalid Qwen4 device head residual batch");
    if (greedy && (!w.mask_ready || !other.mask_ready))
        throw std::logic_error("CUDA Q6 greedy requires a public vocabulary mask");

    const DeviceScope current(w.device);
    w.prepare_batch(greedy);
    other.prepare_batch(greedy);
    if (!w.batch_mixer)
        check(cudaMalloc(&w.batch_mixer, head_batch_capacity * (2 * width + w.rank) * sizeof(float)),
              "allocate Qwen4 head batch HC scratch");
    std::vector<Qwen4CudaHeadResult> result(count);
    try {
        w.launch_collapse(residuals, count, w.batch_mixer, w.batch_input);
        check(cudaMemcpyAsync(w.invalid_read, w.invalid_residual, sizeof(int), cudaMemcpyDeviceToHost, w.stream),
              "read CUDA head residual status");
        w.launch_batch(count);
        {
            const DeviceScope receiving(other.device);
            check(cudaStreamWaitEvent(other.stream, w.collapse_ready, 0), "wait for Qwen4 peer head activations");
            check(cudaMemcpyPeerAsync(other.batch_input, other.device, w.batch_input, w.device,
                                      count * w.columns * sizeof(float), other.stream),
                  "copy Qwen4 head batch activations to peer");
            other.launch_batch(count);
        }
        w.read_batch_output(count, greedy);
        other.read_batch_output(count, greedy);
        const auto local_status = w.synchronize();
        const auto peer_status = other.synchronize();
        check(local_status, "finish local Qwen4 batch head");
        check(peer_status, "finish peer Qwen4 batch head");
        if (*w.invalid_read)
            throw std::runtime_error("invalid Qwen4 head residual");
        for (size_t t = 0; t < count; ++t) {
            if (greedy) {
                result[t].best = w.merge_best(other, w.batch_best_read[t], other.batch_best_read[t]);
            } else {
                auto& logits = result[t].logits;
                logits.resize(w.rows + other.rows);
                std::copy_n(w.batch_logits_read + t * w.rows, w.rows, logits.begin() + w.first_row);
                std::copy_n(other.batch_logits_read + t * other.rows, other.rows, logits.begin() + other.first_row);
            }
        }
    } catch (...) {
        // A failed submission may leave the peer copy or local reads in flight.
        cudaStreamSynchronize(w.stream);
        try {
            other.synchronize();
        } catch (...) {}
        throw;
    }
    return result;
}

} // namespace sm120
