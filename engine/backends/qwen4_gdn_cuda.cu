#include "qwen4_gdn_cuda.hpp"

#include "../profiling/qwen4_cuda_events.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace sm120 {
namespace {
void check(cudaError_t result, const char* message) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(result));
}

class DeviceScope {
    int previous_;
    int current_;

public:
    explicit DeviceScope(int device) : current_(device) {
        check(cudaGetDevice(&previous_), "query CUDA device");
        if (previous_ != current_)
            check(cudaSetDevice(current_), "select GDN CUDA device");
    }
    ~DeviceScope() {
        if (previous_ != current_)
            cudaSetDevice(previous_);
    }
};

__global__ void recurrence(float* state, const float* q, const float* k, const float* v,
                           const float* alpha, const float* beta, float scale, float* output,
                           size_t rows, size_t key_width, size_t value_width, size_t heads_per_key) {
    const size_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    const size_t head = row / value_width;
    const size_t key_head = head / heads_per_key;
    float* matrix_row = state + row * key_width;
    q += key_head * key_width;
    k += key_head * key_width;

    float correction = 0;
    for (size_t column = 0; column < key_width; ++column)
        correction = __fadd_rn(correction, __fmul_rn(matrix_row[column], k[column]));
    const float decay = alpha[head];
    const float delta = __fmul_rn(beta[head], __fsub_rn(v[row], __fmul_rn(decay, correction)));

    float result = 0;
    for (size_t column = 0; column < key_width; ++column) {
        const float updated = __fadd_rn(__fmul_rn(decay, matrix_row[column]), __fmul_rn(delta, k[column]));
        matrix_row[column] = updated;
        result = __fadd_rn(result, __fmul_rn(updated, q[column]));
    }
    output[row] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(scale, result)));
}
} // namespace

struct Qwen4CudaGdn::Storage {
    int device;
    size_t key_heads, value_heads, key_width, value_width;
    float *state = nullptr, *inputs = nullptr, *output = nullptr;
    cudaStream_t stream = nullptr;
    qwen4_profile::CudaEvents events;

    Storage(int device, size_t kh, size_t vh, size_t kw, size_t vw)
        : device(device), key_heads(kh), value_heads(vh), key_width(kw), value_width(vw) {}

    size_t rows() const { return value_heads * value_width; }
    size_t keys() const { return key_heads * key_width; }

    ~Storage() {
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess)
            return;
        events.release();
        if (stream)
            cudaStreamDestroy(stream);
        cudaFree(output);
        cudaFree(inputs);
        cudaFree(state);
        cudaSetDevice(previous);
    }
};

Qwen4CudaGdn::Qwen4CudaGdn(int device, size_t key_heads, size_t value_heads,
                           size_t key_width, size_t value_width)
    : storage_(std::make_unique<Storage>(device, key_heads, value_heads, key_width, value_width)) {
    if (!key_heads || !value_heads || value_heads % key_heads || !key_width || !value_width ||
        key_heads > 64 || value_heads > 64 || key_width > 256 || value_width > 256)
        throw std::invalid_argument("unsupported CUDA GDN geometry");
    auto& w = *storage_;
    DeviceScope device_scope(w.device);
    const size_t state_bytes = w.rows() * key_width * sizeof(float);
    check(cudaMalloc(&w.state, state_bytes), "allocate GDN state");
    check(cudaMalloc(&w.inputs, (2 * w.keys() + w.rows() + 2 * value_heads) * sizeof(float)),
          "allocate CUDA GDN inputs");
    check(cudaMalloc(&w.output, w.rows() * sizeof(float)), "allocate CUDA GDN output");
    check(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking), "create CUDA GDN stream");
    w.events.initialize();
    check(cudaMemsetAsync(w.state, 0, state_bytes, w.stream), "zero GDN state");
    check(cudaStreamSynchronize(w.stream), "finish CUDA GDN initialization");
}

Qwen4CudaGdn::~Qwen4CudaGdn() = default;

std::vector<float> Qwen4CudaGdn::checkpoint() const {
    const auto& w = *storage_;
    DeviceScope device_scope(w.device);
    std::vector<float> snapshot(w.rows() * w.key_width);
    check(cudaMemcpyAsync(snapshot.data(), w.state, snapshot.size() * sizeof(float),
                          cudaMemcpyDeviceToHost, w.stream), "read CUDA GDN checkpoint");
    check(cudaStreamSynchronize(w.stream), "complete CUDA GDN checkpoint copy");
    return snapshot;
}

void Qwen4CudaGdn::restore(std::span<const float> checkpoint) {
    auto& w = *storage_;
    if (checkpoint.size() != w.rows() * w.key_width)
        throw std::invalid_argument("invalid CUDA GDN checkpoint geometry");
    DeviceScope device_scope(w.device);
    check(cudaMemcpyAsync(w.state, checkpoint.data(), checkpoint.size_bytes(),
                          cudaMemcpyHostToDevice, w.stream), "upload CUDA GDN checkpoint");
    check(cudaStreamSynchronize(w.stream), "complete CUDA GDN checkpoint restore");
}

std::vector<float> Qwen4CudaGdn::step(std::span<const float> q, std::span<const float> k,
                                    std::span<const float> v, std::span<const float> alpha,
                                    std::span<const float> beta, float scale) {
    auto& w = *storage_;
    if (q.size() != w.keys() || k.size() != w.keys() || v.size() != w.rows() ||
        alpha.size() != w.value_heads || beta.size() != w.value_heads)
        throw std::invalid_argument("CUDA GDN input has wrong dimensions");
    DeviceScope device_scope(w.device);
    std::vector<float> output(w.rows());
    try {
        w.events.start(w.stream);
        float* end = w.inputs;
        for (auto values : {q, k, v, alpha, beta}) {
            check(cudaMemcpyAsync(end, values.data(), values.size_bytes(), cudaMemcpyHostToDevice, w.stream),
                  "copy CUDA GDN inputs");
            end += values.size();
        }
        constexpr size_t threads = 128;
        recurrence<<<(w.rows() + threads - 1) / threads, threads, 0, w.stream>>>(
            w.state, w.inputs, w.inputs + w.keys(), w.inputs + 2 * w.keys(),
            w.inputs + 2 * w.keys() + w.rows(), w.inputs + 2 * w.keys() + w.rows() + w.value_heads,
            scale, w.output, w.rows(), w.key_width, w.value_width, w.value_heads / w.key_heads);
        check(cudaGetLastError(), "launch CUDA GDN recurrence");
        check(cudaMemcpyAsync(output.data(), w.output, output.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, w.stream), "read CUDA GDN output");
        w.events.finish(w.stream);
        check(cudaStreamSynchronize(w.stream), "complete CUDA GDN recurrence");
        w.events.report("gdn", w.device);
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    return output;
}
} // namespace sm120
