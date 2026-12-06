#include "qwen4_experts_cuda.hpp"
#include "nvfp4_pack.cuh"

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
using nvfp4_cuda::column_tile;
using nvfp4_cuda::group_width;
using nvfp4_cuda::row_tile;
using nvfp4_cuda::scale_tile_bytes;

__global__ void w4a16_projection(const unsigned char* codes, const unsigned char* scales,
                                 const __nv_bfloat16* input, float* output,
                                 size_t rows, size_t columns, float divisor) {
    const unsigned lane = threadIdx.x % warp_size;
    const size_t row = size_t(blockIdx.x) * warps + threadIdx.x / warp_size;
    if (row >= rows)
        return;
    const size_t groups = columns / group_width;
    const size_t scale_row = (row / row_tile) * (columns / column_tile) * scale_tile_bytes +
                             (row % 32) * 16 + (row % row_tile / 32) * 4;
    float sum = 0;
    for (size_t group = lane; group < groups; group += warp_size) {
        __nv_fp8_e4m3 scale;
        scale.__x = scales[scale_row + group / 4 * scale_tile_bytes + group % 4];
        float dot = 0;
#pragma unroll
        for (size_t pair = 0; pair < group_width / 2; ++pair) {
            __nv_fp4x2_e2m1 packed;
            packed.__x = codes[row * (columns / 2) + group * (group_width / 2) + pair];
            const auto weights = static_cast<float2>(packed);
            const size_t col = group * group_width + pair * 2;
            dot = fmaf(weights.x, __bfloat162float(input[col]), dot);
            dot = fmaf(weights.y, __bfloat162float(input[col + 1]), dot);
        }
        sum = fmaf(dot, float(scale), sum);
    }
    for (int offset = warp_size / 2; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0)
        output[row] = __bfloat162float(__float2bfloat16_rn(sum / divisor));
}

} // namespace

struct Qwen4CudaExperts::Storage {
    const int device;
    size_t width = 0, elements = 0;
    unsigned char* codes = nullptr;
    unsigned char* scales = nullptr;
    __nv_bfloat16* input = nullptr;
    float* output = nullptr;
    cudaStream_t stream = nullptr;
    std::vector<__nv_bfloat16> input_staging;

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
        cudaFree(scales);
        cudaFree(codes);
        if (previous != device)
            cudaSetDevice(previous);
    }
};

Qwen4CudaExperts::Qwen4CudaExperts(const Qwen4Weights& pack, int device)
    : storage_(std::make_unique<Storage>(device)) {
    const size_t hidden = pack.hidden_size();
    const size_t intermediate = pack.configuration().at("moe_intermediate_size").integer();
    if (!hidden || !intermediate || hidden % row_tile || intermediate % row_tile || intermediate > 4096)
        throw std::runtime_error("unsupported Qwen4 CUDA MoE geometry");
    const DeviceScope current(device);
    auto& w = *storage_;
    w.width = std::max(hidden, intermediate);
    w.elements = hidden * intermediate;
    w.input_staging.resize(w.width);
    check(cudaMalloc(&w.codes, w.elements / 2), "allocate Qwen4 CUDA expert codes");
    check(cudaMalloc(&w.scales, w.elements / group_width), "allocate Qwen4 CUDA expert scales");
    check(cudaMalloc(&w.input, w.width * sizeof(__nv_bfloat16)), "allocate Qwen4 CUDA expert input");
    check(cudaMalloc(&w.output, w.width * sizeof(float)), "allocate Qwen4 CUDA expert output");
    check(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking), "create Qwen4 CUDA expert stream");
}

Qwen4CudaExperts::~Qwen4CudaExperts() = default;

std::vector<float> Qwen4CudaExperts::project(const Qwen4Nvfp4Matrix& matrix,
                                             std::span<const float> input) {
    auto& w = *storage_;
    if (!matrix.rows || matrix.rows > w.width || matrix.rows % row_tile ||
        !matrix.columns || matrix.columns > w.width || matrix.columns % column_tile ||
        matrix.rows * matrix.columns > w.elements || input.size() != matrix.columns ||
        matrix.codes.size() != matrix.rows * matrix.columns / 2 ||
        matrix.scales.size() != matrix.rows * matrix.columns / group_width ||
        !(matrix.divisor > 0) || !std::isfinite(matrix.divisor) ||
        std::ranges::any_of(matrix.scales, [](auto code) { return code > 126; }))
        throw std::runtime_error("invalid Qwen4 CUDA NVFP4 matrix");
    const DeviceScope current(w.device);
    std::transform(input.begin(), input.end(), w.input_staging.begin(),
                   [](float value) { return __float2bfloat16_rn(value); });
    std::vector<float> output(matrix.rows);
    try {
        check(cudaMemcpyAsync(w.codes, matrix.codes.data(), matrix.codes.size_bytes(),
                              cudaMemcpyHostToDevice, w.stream), "upload Qwen4 expert codes");
        check(cudaMemcpyAsync(w.scales, matrix.scales.data(), matrix.scales.size_bytes(),
                              cudaMemcpyHostToDevice, w.stream), "upload Qwen4 expert scales");
        check(cudaMemcpyAsync(w.input, w.input_staging.data(), matrix.columns * sizeof(__nv_bfloat16),
                              cudaMemcpyHostToDevice, w.stream), "upload Qwen4 expert input");
        w4a16_projection<<<(matrix.rows + warps - 1) / warps, warp_size * warps, 0, w.stream>>>(
            w.codes, w.scales, w.input, w.output, matrix.rows, matrix.columns, matrix.divisor);
        check(cudaGetLastError(), "launch Qwen4 CUDA W4A16 projection");
        check(cudaMemcpyAsync(output.data(), w.output, output.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, w.stream), "read Qwen4 CUDA expert output");
        check(cudaStreamSynchronize(w.stream), "finish Qwen4 CUDA W4A16 projection");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    if (std::ranges::any_of(output, [](float value) { return !std::isfinite(value); }))
        throw std::runtime_error("non-finite Qwen4 CUDA expert output");
    return output;
}

} // namespace sm120
