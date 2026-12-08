#include "qwen4_gdn_prepare_cuda.hpp"
#include "qwen4_device_snapshot.cuh"

#include <cuda_runtime.h>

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

class DeviceScope {
    int previous_;
    int device_;

public:
    explicit DeviceScope(int device) : device_(device) {
        check(cudaGetDevice(&previous_), "query CUDA GDN preparation device");
        if (previous_ != device_)
            check(cudaSetDevice(device_), "select CUDA GDN preparation device");
    }

    ~DeviceScope() {
        if (previous_ != device_)
            cudaSetDevice(previous_);
    }
};

__device__ float round_bf16(float value) {
    const unsigned bits = __float_as_uint(value);
    return __uint_as_float((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

// Evaluate the transcendental in FP64 while keeping the original FP32 rounding boundaries.
__device__ float exp_fp32(float value) {
    return static_cast<float>(exp(static_cast<double>(value)));
}

__device__ float sigmoid(float value) {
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
    activated[channel] = round_bf16(total * sigmoid(total));
}

__global__ void normalize_and_control(float* qk, const float* a, const float* b,
                                      const float* a_scale, const float* dt_bias,
                                      float* alpha, float* beta,
#ifdef SM120_F007_GDN_ALPHA_TRACE
                                      Qwen4GdnAlphaTrace* alpha_trace,
#endif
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
#ifdef SM120_F007_GDN_ALPHA_TRACE
            alpha_trace[head] = {control, inner_exp, correction, softplus, scale, decay, alpha[head]};
#endif
            beta[head] = sigmoid(b[head]);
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

} // namespace

struct Qwen4CudaGdnPrepare::Storage {
    int device;
    size_t key_heads, key_dim, value_width, value_heads, taps;
    float *weights = nullptr, *controls = nullptr, *history = nullptr, *output = nullptr;
#ifdef SM120_F007_GDN_ALPHA_TRACE
    Qwen4GdnAlphaTrace* alpha_trace = nullptr;
#endif
    Qwen4SnapshotPool snapshots;
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;

    Storage(int device, size_t key_heads, size_t key_dim, size_t value_width, size_t value_heads, size_t taps)
        : device(device), key_heads(key_heads), key_dim(key_dim), value_width(value_width),
          value_heads(value_heads), taps(taps) {}

    size_t keys() const { return key_heads * key_dim; }
    size_t channels() const { return 2 * keys() + value_width; }
    size_t history_size() const { return (taps - 1) * channels(); }

    ~Storage() {
        if (!weights)
            return;
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess)
            return;
        if (stream)
            cudaStreamSynchronize(stream);
        if (ready)
            cudaEventDestroy(ready);
        if (stream)
            cudaStreamDestroy(stream);
        cudaFree(output);
#ifdef SM120_F007_GDN_ALPHA_TRACE
        cudaFree(alpha_trace);
#endif
        cudaFree(history);
        cudaFree(controls);
        cudaFree(weights);
        cudaSetDevice(previous);
    }
};

Qwen4CudaGdnPrepare::Qwen4CudaGdnPrepare(int device, size_t key_heads, size_t key_dim,
                                         size_t value_width, size_t taps, std::span<const float> convolution,
                                         std::span<const float> a_log, std::span<const float> dt_bias)
    : storage_(std::make_unique<Storage>(device, key_heads, key_dim, value_width, a_log.size(), taps)) {
    auto& w = *storage_;
    if (device < 0 || !key_heads || key_heads > 64 || !key_dim || key_dim > 256 ||
        !value_width || value_width > 64 * 256 || !w.value_heads || w.value_heads > 64 ||
        !taps || taps > 32 || dt_bias.size() != w.value_heads || convolution.size() != taps * w.channels())
        throw std::invalid_argument("invalid CUDA GDN preparation geometry");
    std::vector<float> controls;
    controls.reserve(2 * w.value_heads);
    for (float value : a_log)
        controls.push_back(-std::exp(value));
    controls.insert(controls.end(), dt_bias.begin(), dt_bias.end());

    DeviceScope current(device);
    check(cudaMalloc(&w.weights, convolution.size_bytes()), "allocate CUDA GDN convolution weights");
    check(cudaMalloc(&w.controls, controls.size() * sizeof(float)), "allocate CUDA GDN control weights");
    if (w.history_size())
        check(cudaMalloc(&w.history, w.history_size() * sizeof(float)), "allocate CUDA GDN convolution history");
    check(cudaMalloc(&w.output, (w.channels() + 2 * w.value_heads) * sizeof(float)),
          "allocate CUDA GDN prepared output");
#ifdef SM120_F007_GDN_ALPHA_TRACE
    check(cudaMalloc(&w.alpha_trace, w.value_heads * sizeof(Qwen4GdnAlphaTrace)),
          "allocate CUDA GDN alpha trace");
#endif
    check(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking), "create CUDA GDN preparation stream");
    check(cudaEventCreateWithFlags(&w.ready, cudaEventDisableTiming), "create CUDA GDN preparation event");
    try {
        check(cudaMemcpyAsync(w.weights, convolution.data(), convolution.size_bytes(),
                              cudaMemcpyHostToDevice, w.stream), "upload CUDA GDN convolution weights");
        check(cudaMemcpyAsync(w.controls, controls.data(), controls.size() * sizeof(float),
                              cudaMemcpyHostToDevice, w.stream), "upload CUDA GDN control weights");
        if (w.history_size())
            check(cudaMemsetAsync(w.history, 0, w.history_size() * sizeof(float), w.stream),
                  "zero CUDA GDN convolution history");
        check(cudaStreamSynchronize(w.stream), "complete CUDA GDN preparation initialization");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
}

Qwen4CudaGdnPrepare::~Qwen4CudaGdnPrepare() = default;

#ifdef SM120_F015_LAYER_GRAPH
void Qwen4CudaGdnPrepare::capture_join(void* root)  {
    auto& w = *storage_;
    DeviceScope device_scope(w.device);
    check(cudaEventRecord(w.ready, w.stream), "record F015 capture join");
    check(cudaStreamWaitEvent(static_cast<cudaStream_t>(root), w.ready, 0), "join F015 stream");
}
#endif

Qwen4CudaGdnPrepared Qwen4CudaGdnPrepare::prepare(std::span<const Qwen4DeviceActivation> projections) {
    auto& w = *storage_;
    const std::array widths{w.value_heads, w.value_heads, w.keys(), w.keys(), w.value_width};
    if (projections.size() != widths.size())
        throw std::invalid_argument("invalid CUDA GDN preparation projection count");
    for (size_t i = 0; i < widths.size(); ++i) {
        const auto& view = projections[i];
        if (view.device != w.device || view.size != widths[i] || !view.data || !view.ready)
            throw std::invalid_argument("CUDA GDN projection belongs to another device or has wrong width");
    }

    DeviceScope current(w.device);
    float* alpha = w.output + w.channels();
    float* beta = alpha + w.value_heads;
    try {
        for (const auto& view : projections)
            check(cudaStreamWaitEvent(w.stream, static_cast<cudaEvent_t>(view.ready), 0),
                  "wait for CUDA GDN projection");
        constexpr unsigned threads = 128;
        convolve<<<(w.channels() + threads - 1) / threads, threads, 0, w.stream>>>(
            projections[2].data, projections[3].data, projections[4].data,
            w.weights, w.history, w.output, w.keys(), w.channels(), w.taps);
        check(cudaGetLastError(), "launch CUDA GDN convolution");
        normalize_and_control<<<2 * w.key_heads + 1, 64, 0, w.stream>>>(
            w.output, projections[0].data, projections[1].data, w.controls, w.controls + w.value_heads,
            alpha, beta,
#ifdef SM120_F007_GDN_ALPHA_TRACE
            w.alpha_trace,
#endif
            w.key_heads, w.key_dim, w.value_heads);
        check(cudaGetLastError(), "launch CUDA GDN normalization and control");
        check(cudaEventRecord(w.ready, w.stream), "publish CUDA GDN prepared output");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    const auto view = [&](const float* data, size_t size) -> Qwen4DeviceActivation {
        return {data, size, w.device, w.ready};
    };
    return {view(w.output, w.keys()), view(w.output + w.keys(), w.keys()),
            view(w.output + 2 * w.keys(), w.value_width), view(alpha, w.value_heads), view(beta, w.value_heads)};
}

#ifdef SM120_F007_GDN_ALPHA_TRACE
std::vector<Qwen4GdnAlphaTrace> Qwen4CudaGdnPrepare::alpha_trace() const {
    const auto& w = *storage_;
    DeviceScope current(w.device);
    std::vector<Qwen4GdnAlphaTrace> result(w.value_heads);
    check(cudaMemcpyAsync(result.data(), w.alpha_trace, result.size() * sizeof(Qwen4GdnAlphaTrace),
                          cudaMemcpyDeviceToHost, w.stream), "read CUDA GDN alpha trace");
    check(cudaStreamSynchronize(w.stream), "complete CUDA GDN alpha trace");
    return result;
}
#endif

void Qwen4CudaGdnPrepare::wait_for_consumer(Qwen4DeviceActivation consumer) {
    const auto& w = *storage_;
    if (consumer.device != w.device || !consumer.ready)
        throw std::invalid_argument("invalid CUDA GDN preparation consumer event");
    DeviceScope current(w.device);
    check(cudaStreamWaitEvent(w.stream, static_cast<cudaEvent_t>(consumer.ready), 0),
          "wait for CUDA GDN prepared output consumer");
}

Qwen4GdnResidentPrepareWeights Qwen4CudaGdnPrepare::tree_weights() const {
    const auto& w=*storage_;
    return {w.device,w.weights,w.controls,w.controls+w.value_heads};
}

void Qwen4CudaGdnPrepare::synchronize_checked() {
    const auto& w = *storage_;
    DeviceScope current(w.device);
    check(cudaStreamSynchronize(w.stream), "synchronize GDN transaction");
}

void Qwen4CudaGdnPrepare::synchronize() noexcept {
    const auto& w = *storage_;
    int previous;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(w.device) != cudaSuccess)
        return;
    cudaStreamSynchronize(w.stream);
    cudaSetDevice(previous);
}

Qwen4DeviceSnapshotPtr Qwen4CudaGdnPrepare::checkpoint_device() const {
    auto& w = *storage_; DeviceScope scope(w.device);
    return w.snapshots.save(w.device, w.history, w.history_size() * sizeof(float), w.stream);
}
void Qwen4CudaGdnPrepare::restore_device(const Qwen4DeviceSnapshotPtr& snapshot) {
    auto& w = *storage_; DeviceScope scope(w.device);
    Qwen4SnapshotPool::restore(w.device, w.history, w.history_size() * sizeof(float), w.stream, snapshot);
}

std::vector<float> Qwen4CudaGdnPrepare::checkpoint() const {
    const auto& w = *storage_;
    if (!w.history_size())
        return {};
    DeviceScope current(w.device);
    std::vector<float> history(w.history_size());
    check(cudaMemcpyAsync(history.data(), w.history, history.size() * sizeof(float),
                          cudaMemcpyDeviceToHost, w.stream), "read CUDA GDN convolution history");
    check(cudaStreamSynchronize(w.stream), "complete CUDA GDN convolution checkpoint");
    return history;
}

void Qwen4CudaGdnPrepare::restore(std::span<const float> history) {
    const auto& w = *storage_;
    if (history.size() != w.history_size())
        throw std::invalid_argument("invalid CUDA GDN convolution checkpoint geometry");
    if (history.empty())
        return;
    DeviceScope current(w.device);
    check(cudaMemcpyAsync(w.history, history.data(), history.size_bytes(),
                          cudaMemcpyHostToDevice, w.stream), "upload CUDA GDN convolution history");
    check(cudaStreamSynchronize(w.stream), "complete CUDA GDN convolution restore");
}

} // namespace sm120
