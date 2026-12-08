#include "qwen4_gdn_cuda.hpp"
#include "qwen4_device_snapshot.cuh"

#include "../profiling/qwen4_cuda_events.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <limits>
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

template<size_t stride>
__device__ float update_row(float* matrix_row, const float* q, const float* k, float v,
                            float decay, float beta, float scale, size_t key_width) {
    float correction = 0;
    for (size_t column = 0; column < key_width; ++column)
        correction = __fadd_rn(correction, __fmul_rn(matrix_row[column * stride], k[column]));
    const float delta = __fmul_rn(beta, __fsub_rn(v, __fmul_rn(decay, correction)));

    float result = 0;
    for (size_t column = 0; column < key_width; ++column) {
        float& element = matrix_row[column * stride];
        const float updated = __fadd_rn(__fmul_rn(decay, element), __fmul_rn(delta, k[column]));
        element = updated;
        result = __fadd_rn(result, __fmul_rn(updated, q[column]));
    }
    return __bfloat162float(__float2bfloat16_rn(__fmul_rn(scale, result)));
}

__global__ void recurrence(float* state, const float* q, const float* k, const float* v,
                           const float* alpha, const float* beta, float scale, float* output,
                           size_t rows, size_t key_width, size_t value_width, size_t heads_per_key) {
    const size_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    const size_t head = row / value_width;
    const size_t key_offset = head / heads_per_key * key_width;
    output[row] = update_row<1>(state + row * key_width, q + key_offset, k + key_offset,
                                v[row], alpha[head], beta[head], scale, key_width);
}

constexpr size_t tile_rows = 16;
constexpr size_t tile_stride = tile_rows + 1;

// Transpose each state tile into shared memory. Each lane then owns one state row
// for all tokens, with the same accumulation order as the single-token kernel.
__global__ void recurrence_chunk(float* state, const float* q, const float* k, const float* v,
                                 const float* alpha, const float* beta, float scale, float* output,
                                 size_t tokens, size_t keys, size_t rows, size_t value_heads,
                                 size_t key_width, size_t value_width, size_t heads_per_key) {
    extern __shared__ float tile[];
    const size_t head = blockIdx.y;
    const size_t local_row = blockIdx.x * tile_rows;
    const size_t row_begin = head * value_width + local_row;
    const size_t active_rows = min(tile_rows, value_width - local_row);
    float* global = state + row_begin * key_width;

    for (size_t i = threadIdx.x; i < active_rows * key_width; i += blockDim.x)
        tile[(i % key_width) * tile_stride + i / key_width] = global[i];
    __syncthreads();

    if (threadIdx.x < active_rows) {
        const size_t row = row_begin + threadIdx.x;
        const size_t key_offset = head / heads_per_key * key_width;
        for (size_t token = 0; token < tokens; ++token) {
            const size_t value = token * rows + row;
            const size_t key = token * keys + key_offset;
            const size_t control = token * value_heads + head;
            output[value] = update_row<tile_stride>(tile + threadIdx.x, q + key, k + key,
                                                   v[value], alpha[control], beta[control], scale, key_width);
        }
    }
    __syncthreads();
    for (size_t i = threadIdx.x; i < active_rows * key_width; i += blockDim.x)
        global[i] = tile[(i % key_width) * tile_stride + i / key_width];
}

__global__ void rms_gate(const float* recurrent, const float* z, const float* norm, float epsilon,
                         size_t value_width, float* output) {
    const size_t start = blockIdx.x * value_width;
    __shared__ float inverse_rms;
    if (threadIdx.x == 0) {
        // Match the host accumulation and rounding order before the BF16 boundary.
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
        // Round the exponential to FP32 before the add and division in sigmoid.
        const float exp_z = static_cast<float>(exp(-static_cast<double>(z[row])));
        const float sigmoid = __fdiv_rn(1.0f, __fadd_rn(1.0f, exp_z));
        const float weighted = __fmul_rn(__fmul_rn(recurrent[row], inverse_rms), norm[d]);
        output[row] = __bfloat162float(__float2bfloat16_rn(__fmul_rn(weighted, sigmoid)));
    }
}
} // namespace

struct Qwen4CudaGdn::Storage {
    int device;
    size_t key_heads, value_heads, key_width, value_width;
    float *state = nullptr, *inputs = nullptr, *output = nullptr;
    float* gate_buffer = nullptr;
    float epsilon = 0;
    size_t reserved = 0;
    Qwen4SnapshotPool snapshots;
    cudaStream_t stream = nullptr;
    cudaEvent_t recurrent_ready = nullptr, gated_ready = nullptr;
    qwen4_profile::CudaEvents events;

    Storage(int device, size_t kh, size_t vh, size_t kw, size_t vw)
        : device(device), key_heads(kh), value_heads(vh), key_width(kw), value_width(vw) {}

    size_t rows() const { return value_heads * value_width; }
    size_t keys() const { return key_heads * key_width; }
    size_t input_size() const { return 2 * keys() + rows() + 2 * value_heads; }

    void require(Qwen4DeviceActivation input, size_t width) const {
        if (!input.data || !input.ready || input.device != device || input.size != width)
            throw std::invalid_argument("invalid CUDA GDN device activation");
    }

    void wait(cudaEvent_t event) const {
        if (event != recurrent_ready && event != gated_ready)
            check(cudaStreamWaitEvent(stream, event, 0), "wait for CUDA GDN device dependency");
    }

    void launch(size_t tokens, const float* q, const float* k, const float* v,
                const float* alpha, const float* beta, float scale) const {
        const size_t heads_per_key = value_heads / key_heads;
        if (tokens == 1) {
            constexpr size_t threads = 128;
            recurrence<<<(rows() + threads - 1) / threads, threads, 0, stream>>>(
                state, q, k, v, alpha, beta, scale, output, rows(), key_width, value_width, heads_per_key);
        } else {
            const dim3 blocks((value_width + tile_rows - 1) / tile_rows, value_heads);
            const size_t shared_bytes = tile_stride * key_width * sizeof(float);
            recurrence_chunk<<<blocks, 32, shared_bytes, stream>>>(
                state, q, k, v, alpha, beta, scale, output, tokens, keys(), rows(),
                value_heads, key_width, value_width, heads_per_key);
        }
        check(cudaGetLastError(), "launch CUDA GDN recurrence");
    }

    void reserve(size_t tokens) {
        if (tokens <= reserved)
            return;
        float* new_inputs = nullptr;
        float* new_output = nullptr;
        check(cudaMalloc(&new_inputs, tokens * input_size() * sizeof(float)), "allocate CUDA GDN inputs");
        const auto status = cudaMalloc(&new_output, tokens * rows() * sizeof(float));
        if (status != cudaSuccess) {
            cudaFree(new_inputs);
            check(status, "allocate CUDA GDN outputs");
        }
        cudaFree(inputs);
        cudaFree(output);
        inputs = new_inputs;
        output = new_output;
        reserved = tokens;
    }

    ~Storage() {
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess)
            return;
        if (stream)
            cudaStreamSynchronize(stream);
        events.release();
        if (gated_ready)
            cudaEventDestroy(gated_ready);
        if (recurrent_ready)
            cudaEventDestroy(recurrent_ready);
        if (stream)
            cudaStreamDestroy(stream);
        cudaFree(gate_buffer);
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
    w.reserve(1);
    check(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking), "create CUDA GDN stream");
    check(cudaEventCreateWithFlags(&w.recurrent_ready, cudaEventDisableTiming), "create CUDA GDN result event");
    w.events.initialize();
    check(cudaMemsetAsync(w.state, 0, state_bytes, w.stream), "zero GDN state");
    check(cudaStreamSynchronize(w.stream), "finish CUDA GDN initialization");
}

Qwen4CudaGdn::~Qwen4CudaGdn() = default;

#ifdef SM120_F015_LAYER_GRAPH
void Qwen4CudaGdn::capture_join(void* root)  {
    auto& w = *storage_;
    DeviceScope device_scope(w.device);
    check(cudaEventRecord(w.gated_ready, w.stream), "record F015 capture join");
    check(cudaStreamWaitEvent(static_cast<cudaStream_t>(root), w.gated_ready, 0), "join F015 stream");
}
#endif

void Qwen4CudaGdn::prepare_output(std::span<const float> norm, float epsilon) {
    auto& w = *storage_;
    if (norm.size() != w.value_width || !std::isfinite(epsilon) || epsilon <= 0)
        throw std::invalid_argument("invalid CUDA GDN output gate geometry");
    if (w.gate_buffer)
        throw std::logic_error("CUDA GDN output gate is already prepared");
    DeviceScope device_scope(w.device);
    float* buffer = nullptr;
    cudaEvent_t ready = nullptr;
    check(cudaMalloc(&buffer, (w.value_width + w.rows()) * sizeof(float)), "allocate CUDA GDN gate buffers");
    try {
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "create CUDA GDN gate event");
        check(cudaMemcpyAsync(buffer, norm.data(), norm.size_bytes(), cudaMemcpyHostToDevice, w.stream),
              "upload CUDA GDN gate weights");
        check(cudaStreamSynchronize(w.stream), "complete CUDA GDN gate setup");
    } catch (...) {
        if (ready)
            cudaEventDestroy(ready);
        cudaFree(buffer);
        throw;
    }
    w.gate_buffer = buffer;
    w.gated_ready = ready;
    w.epsilon = epsilon;
}

Qwen4DeviceActivation Qwen4CudaGdn::step_device(Qwen4DeviceActivation q, Qwen4DeviceActivation k,
                                               Qwen4DeviceActivation v, Qwen4DeviceActivation alpha,
                                               Qwen4DeviceActivation beta, float scale) {
    auto& w = *storage_;
    w.require(q, w.keys());
    w.require(k, w.keys());
    w.require(v, w.rows());
    w.require(alpha, w.value_heads);
    w.require(beta, w.value_heads);
    DeviceScope device_scope(w.device);
    try {
        cudaEvent_t previous = nullptr;
        for (const auto& input : {q, k, v, alpha, beta}) {
            const auto ready = static_cast<cudaEvent_t>(input.ready);
            if (ready != previous)
                w.wait(ready);
            previous = ready;
        }
        w.launch(1, q.data, k.data, v.data, alpha.data, beta.data, scale);
        check(cudaEventRecord(w.recurrent_ready, w.stream), "publish CUDA GDN recurrence");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    return {w.output, w.rows(), w.device, w.recurrent_ready};
}

Qwen4DeviceActivation Qwen4CudaGdn::gate_device(Qwen4DeviceActivation recurrent, Qwen4DeviceActivation z) {
    auto& w = *storage_;
    if (!w.gate_buffer)
        throw std::logic_error("CUDA GDN output gate requires preparation");
    w.require(recurrent, w.rows());
    w.require(z, w.rows());
    DeviceScope device_scope(w.device);
    float* result = w.gate_buffer + w.value_width;
    try {
        w.wait(static_cast<cudaEvent_t>(recurrent.ready));
        if (z.ready != recurrent.ready)
            w.wait(static_cast<cudaEvent_t>(z.ready));
        constexpr unsigned threads = 128;
        rms_gate<<<w.value_heads, threads, 0, w.stream>>>(
            recurrent.data, z.data, w.gate_buffer, w.epsilon, w.value_width, result);
        check(cudaGetLastError(), "launch CUDA GDN output gate");
        check(cudaEventRecord(w.gated_ready, w.stream), "publish CUDA GDN gated output");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    return {result, w.rows(), w.device, w.gated_ready};
}

void Qwen4CudaGdn::wait_for_consumer(Qwen4DeviceActivation consumer) {
    auto& w = *storage_;
    if (consumer.device != w.device || !consumer.ready)
        throw std::invalid_argument("invalid CUDA GDN consumer event");
    DeviceScope device_scope(w.device);
    w.wait(static_cast<cudaEvent_t>(consumer.ready));
}

const float* Qwen4CudaGdn::tree_norm(int device) const {
    const auto& w=*storage_;
    if(device!=w.device || !w.gate_buffer)throw std::invalid_argument("invalid resident GDN norm owner");
    return w.gate_buffer;
}

void Qwen4CudaGdn::synchronize_checked() {
    const auto& w = *storage_;
    DeviceScope current(w.device);
    check(cudaStreamSynchronize(w.stream), "synchronize GDN transaction");
}

void Qwen4CudaGdn::synchronize() noexcept {
    auto& w = *storage_;
    int previous;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(w.device) != cudaSuccess)
        return;
    cudaStreamSynchronize(w.stream);
    if (previous != w.device)
        cudaSetDevice(previous);
}

Qwen4DeviceSnapshotPtr Qwen4CudaGdn::checkpoint_device() const {
    auto& w = *storage_; DeviceScope scope(w.device);
    return w.snapshots.save(w.device, w.state, w.rows() * w.key_width * sizeof(float), w.stream);
}
void Qwen4CudaGdn::restore_device(const Qwen4DeviceSnapshotPtr& snapshot) {
    auto& w = *storage_; DeviceScope scope(w.device);
    Qwen4SnapshotPool::restore(w.device, w.state, w.rows() * w.key_width * sizeof(float), w.stream, snapshot);
}
void qwen4_snapshot_wait(const Qwen4DeviceSnapshotPtr& snapshot) {
    if (!snapshot) return;
    DeviceScope scope(snapshot->device);
    snapshot_check(cudaEventSynchronize(snapshot->ready), "wait for device checkpoint");
}
int qwen4_snapshot_device(const Qwen4DeviceSnapshotPtr& snapshot) noexcept {
    return snapshot ? snapshot->device : -1;
}
std::vector<float> qwen4_snapshot_read(const Qwen4DeviceSnapshotPtr& snapshot) {
    if (!snapshot) return {};
    DeviceScope scope(snapshot->device);
    snapshot_check(cudaEventSynchronize(snapshot->ready), "wait for checkpoint read");
    std::vector<float> result(snapshot->bytes / sizeof(float));
    snapshot_check(cudaMemcpy(result.data(), snapshot->data, snapshot->bytes, cudaMemcpyDeviceToHost), "read device checkpoint");
    return result;
}
size_t qwen4_snapshot_bytes(const Qwen4DeviceSnapshotPtr& snapshot) noexcept { return snapshot ? snapshot->bytes : 0; }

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
    return step_chunk(1, q, k, v, alpha, beta, scale);
}

std::vector<float> Qwen4CudaGdn::step_chunk(size_t tokens, std::span<const float> q, std::span<const float> k,
                                          std::span<const float> v, std::span<const float> alpha,
                                          std::span<const float> beta, float scale) {
    auto& w = *storage_;
    if (!tokens || tokens > std::numeric_limits<size_t>::max() / sizeof(float) / w.input_size() ||
        q.size() != tokens * w.keys() || k.size() != q.size() || v.size() != tokens * w.rows() ||
        alpha.size() != tokens * w.value_heads || beta.size() != alpha.size())
        throw std::invalid_argument("CUDA GDN input has wrong dimensions");
    DeviceScope device_scope(w.device);
    w.reserve(tokens);
    std::vector<float> output(v.size());
    try {
        w.events.start(w.stream);
        float* end = w.inputs;
        for (auto values : {q, k, v, alpha, beta}) {
            check(cudaMemcpyAsync(end, values.data(), values.size_bytes(), cudaMemcpyHostToDevice, w.stream),
                  "copy CUDA GDN inputs");
            end += values.size();
        }
        const float* q_device = w.inputs;
        const float* k_device = q_device + q.size();
        const float* v_device = k_device + k.size();
        const float* alpha_device = v_device + v.size();
        const float* beta_device = alpha_device + alpha.size();
        w.launch(tokens, q_device, k_device, v_device, alpha_device, beta_device, scale);
        check(cudaMemcpyAsync(output.data(), w.output, output.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, w.stream), "read CUDA GDN output");
        w.events.finish(w.stream);
        check(cudaStreamSynchronize(w.stream), "complete CUDA GDN recurrence");
        w.events.report(tokens == 1 ? "gdn" : "gdn-chunk", w.device);
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    return output;
}
} // namespace sm120
