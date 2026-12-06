#include "qwen4_head_cuda.hpp"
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

__global__ void q6_vocabulary(const float* activation, const uint32_t* low_codes,
                              const uint16_t* high_codes, const __half* scales,
                              float* logits, size_t rows, size_t columns) {
    const unsigned lane = threadIdx.x % warp_size;
    const size_t row = size_t(blockIdx.x) * warps + threadIdx.x / warp_size;
    if (row >= rows)
        return;
    float sum = 0;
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
            sum = fmaf(weight, activation[column + i], sum);
        }
    }
    for (int offset = warp_size / 2; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0)
        logits[row] = __bfloat162float(__float2bfloat16_rn(sum));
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

    explicit Storage(int gpu) : device(gpu) {}

    void launch_projection(std::span<const float> collapsed) const {
        check(cudaMemcpyAsync(input, collapsed.data(), collapsed.size_bytes(),
                              cudaMemcpyHostToDevice, stream), "upload Qwen4 Q6 activation");
        q6_vocabulary<<<(rows + warps - 1) / warps, warp_size * warps, 0, stream>>>(
            input, low, high, scales, output, rows, columns);
        check(cudaGetLastError(), "launch Qwen4 Q6 vocabulary projection");
    }

    void reduce(void* scratch, size_t& bytes) const {
        const auto candidates = thrust::make_transform_iterator(thrust::make_counting_iterator(0u),
                                                                ReadCandidate{output, public_ids});
        check(cub::DeviceReduce::Reduce(scratch, bytes, candidates, best, rows, ChooseBest{}, Candidate{}, stream),
              "reduce CUDA Q6 vocabulary shard");
    }

    ~Storage() {
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess ||
            (previous != device && cudaSetDevice(device) != cudaSuccess))
            return;
        if (stream)
            cudaStreamDestroy(stream);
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
    if (best.nonfinite)
        throw std::runtime_error("non-finite Qwen4 logit");
    if (best.row == missing_row)
        return std::nullopt;
    return Qwen4CudaHeadBest{w.first_row + best.row, best.logit};
}

} // namespace sm120
