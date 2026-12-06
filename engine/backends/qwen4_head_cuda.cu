#include "qwen4_head_cuda.hpp"
#include "../runtime/qwen4_head.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

} // namespace

struct Qwen4CudaHead::Storage {
    const int device;
    size_t rows = 0, columns = 0;
    unsigned char* packed = nullptr;
    uint32_t* low = nullptr;
    uint16_t* high = nullptr;
    __half* scales = nullptr;
    float* input = nullptr;
    float* output = nullptr;
    cudaStream_t stream = nullptr;

    explicit Storage(int gpu) : device(gpu) {}

    ~Storage() {
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess ||
            (previous != device && cudaSetDevice(device) != cudaSuccess))
            return;
        if (stream)
            cudaStreamDestroy(stream);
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
        check(cudaMemcpyAsync(w.input, collapsed.data(), collapsed.size_bytes(),
                              cudaMemcpyHostToDevice, w.stream), "upload Qwen4 Q6 activation");
        q6_vocabulary<<<(w.rows + warps - 1) / warps, warp_size * warps, 0, w.stream>>>(
            w.input, w.low, w.high, w.scales, w.output, w.rows, w.columns);
        check(cudaGetLastError(), "launch Qwen4 Q6 vocabulary projection");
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

} // namespace sm120
