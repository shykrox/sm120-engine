#include "qwen4_hc_cuda.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

namespace sm120 {
namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
}

class DeviceScope {
    int previous_;
    int device_;

public:
    explicit DeviceScope(int device) : device_(device) {
        check(cudaGetDevice(&previous_), "query CUDA device");
        if (previous_ != device_)
            check(cudaSetDevice(device_), "select CUDA HC device");
    }

    ~DeviceScope() {
        if (previous_ != device_)
            cudaSetDevice(previous_);
    }
};

constexpr unsigned threads = 128;

__device__ float bf16(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

__device__ float sigmoid(float value) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-value)));
}

__global__ void normalize(const float* residual, const float* norm, float* normalized,
                          size_t hidden, float epsilon) {
    const size_t start = size_t(blockIdx.x) * hidden;
    __shared__ float inverse_rms;
    if (threadIdx.x == 0) {
        float squared = 0;
        for (size_t h = 0; h < hidden; ++h)
            squared = __fadd_rn(squared, __fmul_rn(residual[start + h], residual[start + h]));
        inverse_rms = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(squared, float(hidden)), epsilon)));
    }
    __syncthreads();
    for (size_t h = threadIdx.x; h < hidden; h += blockDim.x) {
        const size_t i = start + h;
        const float scaled = __fmul_rn(residual[i], inverse_rms);
        normalized[i] = bf16(__fmul_rn(scaled, __fadd_rn(1.0f, norm[i])));
    }
}

// Column-major weights coalesce across rows while preserving each CPU dot's accumulation order.
__device__ float project_row(const float* weights, const float* input, size_t row,
                             size_t rows, size_t columns) {
    float sum = 0;
    for (size_t c = 0; c < columns; ++c)
        sum = __fadd_rn(sum, __fmul_rn(weights[c * rows + row], input[c]));
    return bf16(sum);
}

__global__ void down_and_inject(const float* down, const float* inject, const float* normalized,
                                float* lowrank, float* injection, size_t streams, size_t rank,
                                size_t width) {
    const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < rank) {
        const float x = __fdiv_rn(project_row(down, normalized, row, rank, width), float(streams));
        lowrank[row] = bf16(__fmul_rn(x, sigmoid(x)));
    }
    if (row < streams) {
        const float x = project_row(inject, normalized, row, streams, width);
        injection[row] = 2.0f * sigmoid(__fdiv_rn(x, float(streams)));
    }
}

__global__ void up_and_collapse(const float* up, const float* lowrank, const float* normalized,
                                float* mixed, size_t hidden, size_t streams, size_t rank) {
    const size_t h = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (h >= hidden)
        return;
    const size_t width = hidden * streams;
    float sum = 0;
    for (size_t stream = 0; stream < streams; ++stream) {
        const size_t row = stream * hidden + h;
        const float gate = sigmoid(project_row(up, lowrank, row, width, rank));
        sum = __fadd_rn(sum, __fmul_rn(gate, normalized[row]));
    }
    mixed[h] = bf16(__fdiv_rn(sum, float(streams)));
}

__global__ void prepare_gates(float* lowrank, float* injection, size_t rank, size_t streams) {
    const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < rank) {
        const float x = __fdiv_rn(bf16(lowrank[row]), float(streams));
        lowrank[row] = bf16(__fmul_rn(x, sigmoid(x)));
    }
    if (row < streams)
        injection[row] = 2.0f * sigmoid(__fdiv_rn(bf16(injection[row]), float(streams)));
}

__global__ void collapse_gates(const float* logits, const float* normalized, float* mixed,
                               size_t hidden, size_t streams) {
    const size_t col = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col >= hidden)
        return;

    float sum = 0;
    for (size_t stream = 0; stream < streams; ++stream) {
        const size_t i = stream * hidden + col;
        sum = __fadd_rn(sum, __fmul_rn(sigmoid(bf16(logits[i])), normalized[i]));
    }
    mixed[col] = bf16(__fdiv_rn(sum, float(streams)));
}

__global__ void combine_residual(float* residual, const float* injection, const float* output,
                                 size_t hidden, size_t width) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < width)
        residual[i] = bf16(__fadd_rn(residual[i], __fmul_rn(injection[i / hidden], output[i % hidden])));
}

void upload_matrix(float* target, std::span<const float> source, size_t rows, size_t columns,
                   std::span<float> transposed) {
    for (size_t row = 0; row < rows; ++row)
        for (size_t column = 0; column < columns; ++column)
            transposed[column * rows + row] = source[row * columns + column];
    check(cudaMemcpy(target, transposed.data(), source.size_bytes(), cudaMemcpyHostToDevice),
          "upload CUDA HC projection");
}

} // namespace

struct Qwen4CudaHc::Storage {
    struct Projections {
        float *norm, *down, *up, *inject;
    };

    int device;
    size_t hidden, streams, rank;
    float epsilon;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    float* arena = nullptr;
    std::array<Projections, 2> weights{};
    float *residual = nullptr, *normalized = nullptr, *lowrank = nullptr;
    float *mixed = nullptr, *injection = nullptr, *logits = nullptr;

    Storage(int device, size_t hidden, size_t streams, size_t rank, float epsilon)
        : device(device), hidden(hidden), streams(streams), rank(rank), epsilon(epsilon) {}

    size_t width() const { return hidden * streams; }
    size_t projection_elements() const { return width() * (1 + 2 * rank + streams); }
    size_t scratch_elements() const { return 2 * width() + rank + hidden + streams; }

    ~Storage() {
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess ||
            (previous != device && cudaSetDevice(device) != cudaSuccess))
            return;
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
        cudaFree(arena);
        if (previous != device)
            cudaSetDevice(previous);
    }
};

Qwen4CudaHc::Qwen4CudaHc(int device, size_t hidden, size_t streams, size_t rank, float epsilon,
                         Qwen4HcWeightsView attention, Qwen4HcWeightsView ffn, bool fast)
    : storage_(std::make_unique<Storage>(device, hidden, streams, rank, epsilon)) {
    if (!hidden || hidden > 2048 || streams != 4 || !rank || rank > 1024 ||
        !std::isfinite(epsilon) || epsilon <= 0)
        throw std::invalid_argument("invalid CUDA HC geometry");
    auto& w = *storage_;
    const size_t width = w.width();
    for (const auto& source : {attention, ffn})
        if (source.norm.size() != width || source.down.size() != rank * width ||
            source.up.size() != width * rank || source.inject.size() != streams * width)
            throw std::invalid_argument("invalid CUDA HC weight shapes");

    const DeviceScope current(device);
    check(cudaMalloc(&w.arena, (2 * w.projection_elements() + w.scratch_elements() +
                               (fast ? width : 0)) * sizeof(float)),
          "allocate CUDA HC weights and scratch");
    check(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking), "create CUDA HC stream");
    if (fast) {
        check(cublasCreate(&w.blas), "create CUDA HC cuBLAS handle");
        check(cublasSetStream(w.blas, w.stream), "select CUDA HC cuBLAS stream");
        check(cublasSetMathMode(w.blas, CUBLAS_PEDANTIC_MATH), "select CUDA HC FP32 math");
    }
    std::vector<float> transposed(width * std::max(rank, streams));
    const std::array sources{attention, ffn};
    for (size_t i = 0; i < sources.size(); ++i) {
        const auto& source = sources[i];
        auto& target = w.weights[i];
        target.norm = w.arena + i * w.projection_elements();
        target.down = target.norm + width;
        target.up = target.down + rank * width;
        target.inject = target.up + width * rank;
        check(cudaMemcpy(target.norm, source.norm.data(), source.norm.size_bytes(), cudaMemcpyHostToDevice),
              "upload CUDA HC norm");
        upload_matrix(target.down, source.down, rank, width, transposed);
        upload_matrix(target.up, source.up, width, rank, transposed);
        upload_matrix(target.inject, source.inject, streams, width, transposed);
    }
    check(cudaStreamSynchronize(nullptr), "finish CUDA HC weight uploads");
    w.residual = w.arena + 2 * w.projection_elements();
    w.normalized = w.residual + width;
    w.lowrank = w.normalized + width;
    w.mixed = w.lowrank + rank;
    w.injection = w.mixed + hidden;
    if (fast)
        w.logits = w.injection + streams;
}

Qwen4CudaHc::~Qwen4CudaHc() = default;

void Qwen4CudaHc::mix(bool ffn, std::span<const float> residual, std::vector<float>& mixed,
                       std::vector<float>& injection) {
    const auto& w = *storage_;
    if (residual.size() != w.width())
        throw std::invalid_argument("invalid CUDA HC residual shape");
    mixed.resize(w.hidden);
    injection.resize(w.streams);
    const auto& weights = w.weights[ffn];
    const DeviceScope current(w.device);
    try {
        check(cudaMemcpyAsync(w.residual, residual.data(), residual.size_bytes(), cudaMemcpyHostToDevice,
                              w.stream), "upload CUDA HC residual");
        normalize<<<w.streams, threads, 0, w.stream>>>(w.residual, weights.norm, w.normalized,
                                                     w.hidden, w.epsilon);
        check(cudaGetLastError(), "launch CUDA HC normalization");
        if (w.blas) {
            const auto project = [&](const float* matrix, size_t rows, size_t columns,
                                     const float* x, float* y) {
                constexpr float scale = 1, beta = 0;
                check(cublasSgemv(w.blas, CUBLAS_OP_N, rows, columns, &scale, matrix, rows,
                                  x, 1, &beta, y, 1), "CUDA HC SGEMV");
            };
            project(weights.down, w.rank, w.width(), w.normalized, w.lowrank);
            project(weights.inject, w.streams, w.width(), w.normalized, w.injection);
            prepare_gates<<<(std::max(w.rank, w.streams) + threads - 1) / threads, threads, 0, w.stream>>>(
                w.lowrank, w.injection, w.rank, w.streams);
            check(cudaGetLastError(), "launch CUDA HC gates");
            project(weights.up, w.width(), w.rank, w.lowrank, w.logits);
            collapse_gates<<<(w.hidden + threads - 1) / threads, threads, 0, w.stream>>>(
                w.logits, w.normalized, w.mixed, w.hidden, w.streams);
            check(cudaGetLastError(), "launch CUDA HC collapse");
        } else {
            down_and_inject<<<(std::max(w.rank, w.streams) + threads - 1) / threads, threads, 0, w.stream>>>(
                weights.down, weights.inject, w.normalized, w.lowrank, w.injection, w.streams, w.rank, w.width());
            check(cudaGetLastError(), "launch CUDA HC down projection and injection gate");
            up_and_collapse<<<(w.hidden + threads - 1) / threads, threads, 0, w.stream>>>(
                weights.up, w.lowrank, w.normalized, w.mixed, w.hidden, w.streams, w.rank);
            check(cudaGetLastError(), "launch CUDA HC up projection and stream collapse");
        }
        check(cudaMemcpyAsync(mixed.data(), w.mixed, mixed.size() * sizeof(float), cudaMemcpyDeviceToHost,
                              w.stream), "read CUDA HC mixed input");
        check(cudaMemcpyAsync(injection.data(), w.injection, injection.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, w.stream), "read CUDA HC injection gates");
        check(cudaStreamSynchronize(w.stream), "finish CUDA HC mixing");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
}

void Qwen4CudaHc::combine(std::span<float> residual, std::span<const float> injection,
                           std::span<const float> output) {
    const auto& w = *storage_;
    if (residual.size() != w.width() || injection.size() != w.streams || output.size() != w.hidden)
        throw std::invalid_argument("invalid CUDA HC combine shapes");
    const DeviceScope current(w.device);
    try {
        check(cudaMemcpyAsync(w.residual, residual.data(), residual.size_bytes(), cudaMemcpyHostToDevice,
                              w.stream), "upload CUDA HC residual");
        check(cudaMemcpyAsync(w.injection, injection.data(), injection.size_bytes(), cudaMemcpyHostToDevice,
                              w.stream), "upload CUDA HC injection gates");
        check(cudaMemcpyAsync(w.mixed, output.data(), output.size_bytes(), cudaMemcpyHostToDevice,
                              w.stream), "upload CUDA HC sublayer output");
        combine_residual<<<(w.width() + threads - 1) / threads, threads, 0, w.stream>>>(
            w.residual, w.injection, w.mixed, w.hidden, w.width());
        check(cudaGetLastError(), "launch CUDA HC residual combine");
        check(cudaMemcpyAsync(residual.data(), w.residual, residual.size_bytes(), cudaMemcpyDeviceToHost,
                              w.stream), "read CUDA HC updated residual");
        check(cudaStreamSynchronize(w.stream), "finish CUDA HC residual combine");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
}

} // namespace sm120
