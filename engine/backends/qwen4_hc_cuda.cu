#include "qwen4_hc_cuda.hpp"
#include "qwen4_device_snapshot.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace sm120 {
namespace {
std::atomic<size_t> hc_peer_copies{0}, hc_peer_bytes{0};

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
constexpr unsigned feyd_hidden = 2048;

#ifdef SM120_F009_HC_INJECT
constexpr unsigned feyd_streams = 4;
constexpr unsigned feyd_rank = 256;
constexpr unsigned feyd_width = feyd_hidden * feyd_streams;
constexpr unsigned warp_size = 32;

bool feyd_geometry(size_t hidden, size_t streams, size_t rank) {
    return hidden == feyd_hidden && streams == feyd_streams && rank == feyd_rank;
}
#endif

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

#if defined(SM120_F008_HC_NORMALIZE) && !defined(SM120_F009_HC_NORMALIZE)
__global__ void normalize_feyd(const float* residual, const float* norm, float* normalized,
                               float epsilon) {
    constexpr unsigned per_thread = feyd_hidden / threads;
    const unsigned start = blockIdx.x * feyd_hidden + threadIdx.x;
    __shared__ float squared[feyd_hidden], inverse_rms;
    float values[per_thread];
    #pragma unroll
    for (unsigned i = 0; i < per_thread; ++i) {
        const unsigned offset = i * threads;
        values[i] = residual[start + offset];
        squared[threadIdx.x + offset] = __fmul_rn(values[i], values[i]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        // Preserve the F007 summation order. Only the loads and squares move to other lanes.
        float sum = 0;
        #pragma unroll 8
        for (unsigned h = 0; h < feyd_hidden; ++h)
            sum = __fadd_rn(sum, squared[h]);
        inverse_rms = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, float(feyd_hidden)), epsilon)));
    }
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < per_thread; ++i) {
        const unsigned index = start + i * threads;
        const float scaled = __fmul_rn(values[i], inverse_rms);
        normalized[index] = bf16(__fmul_rn(scaled, __fadd_rn(1.0f, norm[index])));
    }
}
#endif

#ifdef SM120_F009_HC_NORMALIZE
__device__ float scale_normalized(float value, float norm, float inverse_rms) {
    return bf16(__fmul_rn(__fmul_rn(value, inverse_rms), __fadd_rn(1.0f, norm)));
}

__global__ void normalize_feyd_vectorized(const float4* residual, const float4* norm,
                                         float4* normalized, float epsilon) {
    constexpr unsigned vectors = feyd_hidden / 4;
    constexpr unsigned per_thread = vectors / threads;
    const unsigned start = blockIdx.x * vectors + threadIdx.x;
    __shared__ float4 squared[vectors];
    __shared__ float inverse_rms;
    float4 values[per_thread];

    #pragma unroll
    for (unsigned i = 0; i < per_thread; ++i) {
        const unsigned offset = i * threads;
        const auto v = residual[start + offset];
        values[i] = v;
        squared[threadIdx.x + offset] = make_float4(__fmul_rn(v.x, v.x), __fmul_rn(v.y, v.y),
                                                   __fmul_rn(v.z, v.z), __fmul_rn(v.w, v.w));
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0;
        // Group the loads without regrouping any of the additions.
        #pragma unroll 8
        for (unsigned i = 0; i < vectors; ++i) {
            const auto v = squared[i];
            sum = __fadd_rn(sum, v.x);
            sum = __fadd_rn(sum, v.y);
            sum = __fadd_rn(sum, v.z);
            sum = __fadd_rn(sum, v.w);
        }
        inverse_rms = __fdiv_rn(1.0f, sqrtf(__fadd_rn(__fdiv_rn(sum, float(feyd_hidden)), epsilon)));
    }
    __syncthreads();

    #pragma unroll
    for (unsigned i = 0; i < per_thread; ++i) {
        const auto v = values[i];
        const unsigned index = start + i * threads;
        const auto n = norm[index];
        normalized[index] = make_float4(scale_normalized(v.x, n.x, inverse_rms),
                                        scale_normalized(v.y, n.y, inverse_rms),
                                        scale_normalized(v.z, n.z, inverse_rms),
                                        scale_normalized(v.w, n.w, inverse_rms));
    }
}
#endif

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

__device__ float lowrank_gate(float projection, float streams) {
    const float x = __fdiv_rn(bf16(projection), streams);
    return bf16(__fmul_rn(x, sigmoid(x)));
}

__device__ float injection_gate(float projection, float streams) {
    return 2.0f * sigmoid(__fdiv_rn(bf16(projection), streams));
}

__global__ void prepare_gates(float* lowrank, float* injection, size_t rank, size_t streams) {
    const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < rank)
        lowrank[row] = lowrank_gate(lowrank[row], float(streams));
    if (row < streams)
        injection[row] = injection_gate(injection[row], float(streams));
}

#ifdef SM120_F009_HC_INJECT
__global__ void inject_and_prepare_feyd(const float4* inject, const float4* normalized,
                                       float* lowrank, float* injection) {
    const unsigned row = blockIdx.x;
    const unsigned lane = threadIdx.x;
    if (row >= feyd_streams) {
        const unsigned rank_row = (row - feyd_streams) * warp_size + lane;
        lowrank[rank_row] = lowrank_gate(lowrank[rank_row], float(feyd_streams));
        return;
    }

    // Match the pinned F008 cuBLAS gemvNSP kernel's four consecutive FMAs per
    // lane, 128-column stride, and reduction tree. The row-major weights
    // let each warp load consecutive 128-bit vectors from a separate row.
    constexpr unsigned columns = feyd_width / 4;
    const float4* weights = inject + row * columns;
    float sum = 0;
    #pragma unroll 4
    for (unsigned c = lane; c < columns; c += warp_size) {
        const auto w = weights[c];
        const auto x = normalized[c];
        sum = __fmaf_rn(w.x, x.x, sum);
        sum = __fmaf_rn(w.y, x.y, sum);
        sum = __fmaf_rn(w.z, x.z, sum);
        sum = __fmaf_rn(w.w, x.w, sum);
    }
    for (int step = warp_size / 2; step; step /= 2)
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, step));
    if (lane == 0)
        injection[row] = injection_gate(sum, float(feyd_streams));
}
#endif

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

void qwen4_hc_peer_traffic_reset() noexcept { hc_peer_copies = 0; hc_peer_bytes = 0; }
Qwen4HcPeerTraffic qwen4_hc_peer_traffic() noexcept { return {hc_peer_copies.load(), hc_peer_bytes.load()}; }

struct Qwen4CudaHc::Storage {
    struct Projections {
        float *norm, *down, *up, *inject;
    };

    int device;
    size_t hidden, streams, rank;
    float epsilon;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    cudaEvent_t residual_ready = nullptr;
#ifdef SM120_F015_LAYER_GRAPH
    cudaGraphExec_t layer_graph = nullptr;
    bool capturing = false, first_replay = true;
    std::chrono::steady_clock::time_point capture_start;
#ifdef SM120_F015_MEMORY_PROFILE
    size_t graph_free_before = 0;
#endif
#endif
    float* pinned_output = nullptr;
#ifdef SM120_F019B_RESIDENT_MOE
    float *batch_residual = nullptr, *batch_injection = nullptr, *batch_input = nullptr;
    float *attention_residual = nullptr, *attention_injection = nullptr, *attention_input = nullptr;
    Qwen4SnapshotPool attention_snapshots;
    size_t batch_count = 0;
#endif

    void enqueue_mix(bool ffn) const;
    void enqueue_combine() const;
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
        if (stream) cudaStreamSynchronize(stream);
#ifdef SM120_F015_LAYER_GRAPH
        if (layer_graph) cudaGraphExecDestroy(layer_graph);
#endif
        if (residual_ready) cudaEventDestroy(residual_ready);
        if (pinned_output)
            cudaFreeHost(pinned_output);
        if (blas)
            cublasDestroy(blas);
        if (stream)
            cudaStreamDestroy(stream);
#ifdef SM120_F019B_RESIDENT_MOE
        cudaFree(batch_residual); cudaFree(batch_injection); cudaFree(batch_input);
        cudaFree(attention_residual); cudaFree(attention_injection); cudaFree(attention_input);
#endif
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
#ifdef SM120_F009_HC_INJECT
        if (fast && feyd_geometry(hidden, streams, rank))
            check(cudaMemcpy(target.inject, source.inject.data(), source.inject.size_bytes(),
                             cudaMemcpyHostToDevice), "upload row-major CUDA HC injection projection");
        else
#endif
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

#ifdef SM120_F015_LAYER_GRAPH
void* Qwen4CudaHc::capture_stream() const noexcept { return storage_->stream; }
bool Qwen4CudaHc::has_layer_graph() const noexcept { return storage_->layer_graph != nullptr; }
void Qwen4CudaHc::begin_layer_capture() {
    auto& w = *storage_; const DeviceScope device(w.device);
    if (w.layer_graph || w.capturing) throw std::logic_error("F015 capture already exists");
#ifdef SM120_F015_MEMORY_PROFILE
    size_t total = 0; check(cudaMemGetInfo(&w.graph_free_before, &total), "query F015 memory before capture");
#endif
    w.capture_start = std::chrono::steady_clock::now();
    check(cudaStreamBeginCapture(w.stream, cudaStreamCaptureModeThreadLocal), "begin F015 layer capture");
    w.capturing = true;
}
void Qwen4CudaHc::abort_layer_capture() noexcept {
    auto& w = *storage_; if (!w.capturing) return;
    int previous; if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(w.device) != cudaSuccess) return;
    cudaGraph_t graph = nullptr; if (cudaStreamEndCapture(w.stream, &graph) != cudaSuccess) cudaGetLastError();
    if (graph) cudaGraphDestroy(graph); w.capturing = false; cudaSetDevice(previous);
}
void Qwen4CudaHc::finish_layer_capture() {
    auto& w = *storage_; const DeviceScope device(w.device); cudaGraph_t graph = nullptr;
    const auto status = cudaStreamEndCapture(w.stream, &graph);
    if (status != cudaSuccess) {
        // A failed API submission can leave the stream capturing. Try to end it
        // before any outer recovery drains the streams, then propagate the error.
        abort_layer_capture();
        if (graph) cudaGraphDestroy(graph);
        check(status, "end F015 layer capture");
    }
    w.capturing = false;
    const auto captured = std::chrono::steady_clock::now();
    size_t nodes = 0;
    const auto count_status = cudaGraphGetNodes(graph, nullptr, &nodes);
    if (count_status != cudaSuccess) { cudaGraphDestroy(graph); check(count_status, "count F015 graph nodes"); }
    auto result = cudaGraphInstantiate(&w.layer_graph, graph, 0); cudaGraphDestroy(graph);
    if (result != cudaSuccess && w.layer_graph) { cudaGraphExecDestroy(w.layer_graph); w.layer_graph = nullptr; }
    check(result, "instantiate F015 layer graph");
    const auto instantiated = std::chrono::steady_clock::now();
#ifdef SM120_F015_MEMORY_PROFILE
    size_t free_after = 0, total = 0; check(cudaMemGetInfo(&free_after, &total), "query F015 memory after capture");
    std::fprintf(stderr, "F015_MEMORY free_before=%zu free_after=%zu total=%zu\n", w.graph_free_before, free_after, total);
#endif
    std::fprintf(stderr, "F015_CAPTURE nodes=%zu capture_us=%.3f instantiate_us=%.3f\n", nodes,
        std::chrono::duration<double, std::micro>(captured - w.capture_start).count(),
        std::chrono::duration<double, std::micro>(instantiated - captured).count());
}
void Qwen4CudaHc::replay_layer_graph() {
    auto& w = *storage_; const DeviceScope device(w.device);
    if (!w.layer_graph) throw std::logic_error("F015 layer graph is missing");
    const auto started = std::chrono::steady_clock::now();
    check(cudaGraphLaunch(w.layer_graph, w.stream), "launch F015 layer graph");
    check(cudaEventRecord(w.residual_ready, w.stream), "publish F015 layer output");
    if (w.first_replay) { w.first_replay = false; std::fprintf(stderr, "F015_FIRST_ENQUEUE us=%.3f\n",
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - started).count()); }
}
#endif


void Qwen4CudaHc::Storage::enqueue_mix(bool ffn) const {
    const auto& projections = weights[ffn];
#ifdef SM120_F009_HC_NORMALIZE
    if (hidden == feyd_hidden)
        normalize_feyd_vectorized<<<streams, threads, 0, stream>>>(
            reinterpret_cast<const float4*>(residual), reinterpret_cast<const float4*>(projections.norm),
            reinterpret_cast<float4*>(normalized), epsilon);
    else
#elif defined(SM120_F008_HC_NORMALIZE)
    if (hidden == feyd_hidden)
        normalize_feyd<<<streams, threads, 0, stream>>>(residual, projections.norm, normalized, epsilon);
    else
#endif
        normalize<<<streams, threads, 0, stream>>>(residual, projections.norm, normalized, hidden, epsilon);
    check(cudaGetLastError(), "launch CUDA HC normalization");
    if (blas) {
        const auto project = [&](const float* matrix, size_t rows, size_t columns,
                                 const float* x, float* y) {
            constexpr float scale = 1, beta = 0;
            check(cublasSgemv(blas, CUBLAS_OP_N, rows, columns, &scale, matrix, rows,
                              x, 1, &beta, y, 1), "CUDA HC SGEMV");
        };
        project(projections.down, rank, width(), normalized, lowrank);
#ifdef SM120_F009_HC_INJECT
        if (feyd_geometry(hidden, streams, rank))
            inject_and_prepare_feyd<<<feyd_streams + feyd_rank / warp_size, warp_size, 0, stream>>>(
                reinterpret_cast<const float4*>(projections.inject),
                reinterpret_cast<const float4*>(normalized), lowrank, injection);
        else
#endif
        {
            project(projections.inject, streams, width(), normalized, injection);
            prepare_gates<<<(std::max(rank, streams) + threads - 1) / threads, threads, 0, stream>>>(
                lowrank, injection, rank, streams);
        }
        check(cudaGetLastError(), "launch CUDA HC gates");
        project(projections.up, width(), rank, lowrank, logits);
        collapse_gates<<<(hidden + threads - 1) / threads, threads, 0, stream>>>(
            logits, normalized, mixed, hidden, streams);
        check(cudaGetLastError(), "launch CUDA HC collapse");
    } else {
        down_and_inject<<<(std::max(rank, streams) + threads - 1) / threads, threads, 0, stream>>>(
            projections.down, projections.inject, normalized, lowrank, injection, streams, rank, width());
        check(cudaGetLastError(), "launch CUDA HC down projection and injection gate");
        up_and_collapse<<<(hidden + threads - 1) / threads, threads, 0, stream>>>(
            projections.up, lowrank, normalized, mixed, hidden, streams, rank);
        check(cudaGetLastError(), "launch CUDA HC up projection and stream collapse");
    }
}

void Qwen4CudaHc::Storage::enqueue_combine() const {
    combine_residual<<<(width() + threads - 1) / threads, threads, 0, stream>>>(
        residual, injection, mixed, hidden, width());
    check(cudaGetLastError(), "launch CUDA HC residual combine");
}

void Qwen4CudaHc::synchronize() noexcept {
    const auto& w = *storage_;
    int previous;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(w.device) != cudaSuccess)
        return;
    cudaStreamSynchronize(w.stream);
    cudaSetDevice(previous);
}

void Qwen4CudaHc::prepare_resident(const Qwen4CudaHc* predecessor) {
    auto& w = *storage_;
    const DeviceScope current(w.device);
    if (w.residual_ready)
        return;
    if (predecessor && predecessor->storage_->device != w.device) {
        const auto peer = predecessor->storage_->device;
        int available = 0;
        check(cudaDeviceCanAccessPeer(&available, w.device, peer), "query Qwen4 residual P2P");
        if (!available)
            throw std::runtime_error("Qwen4 resident residuals require bidirectional GPU P2P");
        const auto result = cudaDeviceEnablePeerAccess(peer, 0);
        if (result == cudaErrorPeerAccessAlreadyEnabled)
            cudaGetLastError();
        else
            check(result, "enable Qwen4 residual P2P");
    }
    cudaEvent_t ready;
    check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming), "allocate Qwen4 residual event");
    const auto pinned = cudaMallocHost(&w.pinned_output, w.hidden * sizeof(float));
    if (pinned != cudaSuccess)
        cudaEventDestroy(ready);
    check(pinned, "allocate pinned Qwen4 sublayer output");
    w.residual_ready = ready;
}

void Qwen4CudaHc::upload_residual(std::span<const float> input) {
    const auto& w = *storage_;
    if (input.size() != w.width())
        throw std::invalid_argument("invalid Qwen4 resident residual width");
    const DeviceScope current(w.device);
    check(cudaMemcpyAsync(w.residual, input.data(), input.size_bytes(), cudaMemcpyHostToDevice, w.stream),
          "upload Qwen4 residual boundary");
}

void Qwen4CudaHc::receive_residual(const Qwen4CudaHc& predecessor) {
    const auto& w = *storage_;
    const auto& source = *predecessor.storage_;
    if (source.width() != w.width() || !source.residual_ready)
        throw std::invalid_argument("invalid Qwen4 residual predecessor");
    const DeviceScope current(w.device);
    check(cudaStreamWaitEvent(w.stream, source.residual_ready, 0), "wait for Qwen4 residual producer");
    if (w.device == source.device)
        check(cudaMemcpyAsync(w.residual, source.residual, w.width() * sizeof(float), cudaMemcpyDeviceToDevice,
                              w.stream), "copy Qwen4 device residual");
    else
        check(cudaMemcpyPeerAsync(w.residual, w.device, source.residual, source.device, w.width() * sizeof(float),
                                  w.stream), "copy Qwen4 peer residual");
}

std::vector<float> Qwen4CudaHc::download_residual() {
    const auto& w = *storage_;
    const DeviceScope current(w.device);
    std::vector<float> output(w.width());
    try {
        check(cudaMemcpyAsync(output.data(), w.residual, output.size() * sizeof(float), cudaMemcpyDeviceToHost,
                              w.stream), "download Qwen4 residual boundary");
        check(cudaStreamSynchronize(w.stream), "finish Qwen4 residual download");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    return output;
}

Qwen4DeviceActivation Qwen4CudaHc::residual_device() const {
    const auto& w = *storage_;
    if (!w.residual_ready)
        throw std::logic_error("Qwen4 resident HC is not initialized");
    return {w.residual, w.width(), w.device, w.residual_ready};
}

std::vector<float> qwen4_download_activation(Qwen4DeviceActivation activation) {
    if (!activation.data || !activation.ready || !activation.size || activation.device < 0)
        throw std::invalid_argument("invalid Qwen4 activation view");
    const DeviceScope current(activation.device);
    check(cudaEventSynchronize(static_cast<cudaEvent_t>(activation.ready)), "wait for Qwen4 tap producer");
    std::vector<float> result(activation.size);
    check(cudaMemcpy(result.data(), activation.data, activation.size * sizeof(float), cudaMemcpyDeviceToHost),
          "download Qwen4 attention tap");
    return result;
}

Qwen4DeviceActivation Qwen4CudaHc::mix_device(bool ffn) {
    const auto& w = *storage_;
    if (!w.residual_ready)
        throw std::logic_error("Qwen4 resident HC is not initialized");
    const DeviceScope current(w.device);
    w.enqueue_mix(ffn);
    check(cudaEventRecord(w.residual_ready, w.stream), "publish Qwen4 HC activation");
    return {w.mixed, w.hidden, w.device, w.residual_ready};
}

Qwen4DeviceActivation Qwen4CudaHc::mix_device_ffn() {
    return mix_device(true);
}

void Qwen4CudaHc::mix_resident(bool ffn, std::vector<float>& mixed) {
    const auto& w = *storage_;
    const DeviceScope current(w.device);
    try {
        mixed.resize(w.hidden);
        w.enqueue_mix(ffn);
        check(cudaMemcpyAsync(mixed.data(), w.mixed, mixed.size() * sizeof(float), cudaMemcpyDeviceToHost, w.stream),
              "read Qwen4 mixed input from resident residual");
        check(cudaStreamSynchronize(w.stream), "finish resident Qwen4 mixing");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
}

Qwen4DeviceActivation Qwen4CudaHc::combine_device(Qwen4DeviceActivation output) {
    const auto& w = *storage_;
    if (!w.residual_ready || output.device != w.device || output.size != w.hidden || !output.ready)
        throw std::invalid_argument("invalid Qwen4 device MoE output");
    const DeviceScope current(w.device);
    check(cudaStreamWaitEvent(w.stream, static_cast<cudaEvent_t>(output.ready), 0), "wait for Qwen4 MoE output");
    check(cudaMemcpyAsync(w.mixed, output.data, output.size * sizeof(float), cudaMemcpyDeviceToDevice, w.stream),
          "copy Qwen4 MoE output");
    check(cudaEventRecord(w.residual_ready, w.stream), "publish Qwen4 MoE consumption");
    w.enqueue_combine();
    check(cudaEventRecord(w.residual_ready, w.stream), "publish Qwen4 residual");
    return {w.mixed, w.hidden, w.device, w.residual_ready};
}

#ifdef SM120_F019B_RESIDENT_MOE
void Qwen4CudaHc::begin_attention_batch(size_t count) {
    auto& w = *storage_;
    if (!w.residual_ready || !count || count > 8) throw std::invalid_argument("invalid resident attention batch");
    const DeviceScope current(w.device);
    if (!w.attention_residual) check(cudaMalloc(&w.attention_residual, 8*w.width()*sizeof(float)), "allocate attention residual batch");
    if (!w.attention_injection) check(cudaMalloc(&w.attention_injection, 8*w.streams*sizeof(float)), "allocate attention injection batch");
    if (!w.attention_input) check(cudaMalloc(&w.attention_input, 8*w.hidden*sizeof(float)), "allocate attention activation batch");
    w.batch_count = count;
}
void Qwen4CudaHc::save_attention_batch_row(size_t row) {
    auto& w = *storage_;
    if (row >= w.batch_count || !w.attention_input) throw std::invalid_argument("invalid attention batch row");
    const DeviceScope current(w.device);
    w.enqueue_mix(false);
    check(cudaMemcpyAsync(w.attention_residual+row*w.width(), w.residual, w.width()*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "save attention residual");
    check(cudaMemcpyAsync(w.attention_injection+row*w.streams, w.injection, w.streams*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "save attention injection");
    check(cudaMemcpyAsync(w.attention_input+row*w.hidden, w.mixed, w.hidden*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "save attention activation");
    check(cudaEventRecord(w.residual_ready, w.stream), "publish attention batch row");
}
Qwen4DeviceActivation Qwen4CudaHc::attention_batch_input() const {
    const auto& w = *storage_;
    if (!w.batch_count || !w.attention_input) throw std::logic_error("attention batch unavailable");
    return {w.attention_input, w.batch_count*w.hidden, w.device, w.residual_ready};
}
Qwen4DeviceSnapshotPtr Qwen4CudaHc::snapshot_attention_batch() {
    auto& w = *storage_;
    if (!w.batch_count || w.batch_count > 8 || !w.attention_input) throw std::logic_error("attention tap batch unavailable");
    const DeviceScope current(w.device);
    auto snapshot = w.attention_snapshots.save(w.device, w.attention_input, 8*w.hidden*sizeof(float), w.stream);
    if (!snapshot) throw std::runtime_error("attention tap snapshot pool exhausted");
    return snapshot;
}
Qwen4DeviceActivation Qwen4CudaHc::snapshot_attention_row(const Qwen4DeviceSnapshotPtr& snapshot, size_t row, size_t width) {
    if (!snapshot || row >= 8 || !width || snapshot->bytes != 8*width*sizeof(float)) throw std::invalid_argument("invalid attention tap snapshot row");
    return {static_cast<const float*>(snapshot->data)+row*width, width, snapshot->device, snapshot->ready};
}
void Qwen4CudaHc::combine_attention_batch_row(size_t row, Qwen4DeviceActivation output) {
    auto& w = *storage_;
    if (row >= w.batch_count || !output.data || !output.ready || output.device != w.device || output.size != w.batch_count*w.hidden)
        throw std::invalid_argument("invalid attention batch output");
    const DeviceScope current(w.device);
    check(cudaStreamWaitEvent(w.stream, static_cast<cudaEvent_t>(output.ready), 0), "wait for attention batch output");
    check(cudaMemcpyAsync(w.residual, w.attention_residual+row*w.width(), w.width()*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "restore attention residual");
    check(cudaMemcpyAsync(w.injection, w.attention_injection+row*w.streams, w.streams*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "restore attention injection");
    check(cudaMemcpyAsync(w.mixed, output.data+row*w.hidden, w.hidden*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "consume attention output");
    w.enqueue_combine();
    check(cudaEventRecord(w.residual_ready, w.stream), "publish attention batch combine");
}
void Qwen4CudaHc::begin_ffn_batch(size_t count) {
    auto& w = *storage_;
    if (!w.residual_ready || !count || count > 64) throw std::invalid_argument("invalid resident FFN batch");
    const DeviceScope current(w.device);
    if (!w.batch_residual) check(cudaMalloc(&w.batch_residual, 64*w.width()*sizeof(float)), "allocate FFN residual batch");
    if (!w.batch_injection) check(cudaMalloc(&w.batch_injection, 64*w.streams*sizeof(float)), "allocate FFN injection batch");
    if (!w.batch_input) check(cudaMalloc(&w.batch_input, 64*w.hidden*sizeof(float)), "allocate FFN input batch");
    w.batch_count = count;
}
void Qwen4CudaHc::save_ffn_batch_row(size_t row) {
    auto& w = *storage_;
    if (row >= w.batch_count || !w.batch_input) throw std::invalid_argument("invalid FFN batch row");
    const DeviceScope current(w.device);
    w.enqueue_mix(true);
    check(cudaMemcpyAsync(w.batch_residual+row*w.width(), w.residual, w.width()*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "save FFN residual");
    check(cudaMemcpyAsync(w.batch_injection+row*w.streams, w.injection, w.streams*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "save FFN injection");
    check(cudaMemcpyAsync(w.batch_input+row*w.hidden, w.mixed, w.hidden*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "save FFN activation");
    check(cudaEventRecord(w.residual_ready, w.stream), "publish FFN batch row");
}
Qwen4DeviceActivation Qwen4CudaHc::ffn_batch_input() const {
    const auto& w = *storage_;
    if (!w.batch_count || !w.batch_input) throw std::logic_error("FFN batch unavailable");
    return {w.batch_input, w.batch_count*w.hidden, w.device, w.residual_ready};
}
#ifdef SM120_F019C_DEVICE_CHAIN
void Qwen4CudaHc::load_resident_batch_row(Qwen4DeviceActivation source, size_t row) {
    auto& w = *storage_;
    if (!source.data || !source.ready || row >= w.batch_count || source.size != w.batch_count*w.width())
        throw std::invalid_argument("invalid resident residual batch input");
    const DeviceScope current(w.device);
    check(cudaStreamWaitEvent(w.stream, static_cast<cudaEvent_t>(source.ready), 0), "wait for residual batch producer");
    if (source.device == w.device)
        check(cudaMemcpyAsync(w.residual, source.data+row*w.width(), w.width()*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "copy resident residual row");
    else {
        check(cudaMemcpyPeerAsync(w.residual, w.device, source.data+row*w.width(), source.device, w.width()*sizeof(float), w.stream), "copy peer residual row");
        static const bool instrument = std::getenv("SM120_F023D9C_P2P_STATS") != nullptr;
        if (instrument) { hc_peer_copies.fetch_add(1, std::memory_order_relaxed); hc_peer_bytes.fetch_add(w.width()*sizeof(float), std::memory_order_relaxed); }
    }
}
Qwen4DeviceActivation Qwen4CudaHc::finish_ffn_batch_device(Qwen4DeviceActivation output) {
    auto& w = *storage_;
    if (!output.data || !output.ready || output.device != w.device || output.size != w.batch_count*w.hidden)
        throw std::invalid_argument("invalid resident FFN batch output");
    const DeviceScope current(w.device);
    try {
        check(cudaStreamWaitEvent(w.stream, static_cast<cudaEvent_t>(output.ready), 0), "wait for grouped MoE output");
        for (size_t i=0; i<w.batch_count; ++i) {
            check(cudaMemcpyAsync(w.residual, w.batch_residual+i*w.width(), w.width()*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "restore FFN residual");
            check(cudaMemcpyAsync(w.injection, w.batch_injection+i*w.streams, w.streams*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "restore FFN injection");
            check(cudaMemcpyAsync(w.mixed, output.data+i*w.hidden, w.hidden*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "consume grouped MoE output");
            w.enqueue_combine();
            check(cudaMemcpyAsync(w.batch_residual+i*w.width(), w.residual, w.width()*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "save combined residual");
        }
        check(cudaEventRecord(w.residual_ready, w.stream), "publish combined residual batch");
    } catch (...) { cudaStreamSynchronize(w.stream); throw; }
    return {w.batch_residual, w.batch_count*w.width(), w.device, w.residual_ready};
}
void Qwen4CudaHc::wait_for_batch_consumer(Qwen4DeviceActivation consumer) {
    auto& w = *storage_;
    if (!consumer.ready || consumer.device < 0) throw std::invalid_argument("invalid residual batch consumer");
    const DeviceScope current(w.device);
    check(cudaStreamWaitEvent(w.stream, static_cast<cudaEvent_t>(consumer.ready), 0), "join residual batch consumer");
}
std::vector<std::vector<float>> Qwen4CudaHc::download_resident_batch(Qwen4DeviceActivation source) {
    auto& w = *storage_;
    if (!source.data || !source.ready || source.device != w.device || !source.size || source.size % w.width())
        throw std::invalid_argument("invalid resident residual batch download");
    const size_t count = source.size/w.width();
    if (count > 64) throw std::invalid_argument("oversized resident residual batch");
    std::vector<std::vector<float>> result(count, std::vector<float>(w.width()));
    const DeviceScope current(w.device);
    try {
        check(cudaStreamWaitEvent(w.stream, static_cast<cudaEvent_t>(source.ready), 0), "wait for residual batch download");
        for (size_t i=0;i<count;++i)
            check(cudaMemcpyAsync(result[i].data(), source.data+i*w.width(), w.width()*sizeof(float), cudaMemcpyDeviceToHost, w.stream), "download resident residual batch");
        check(cudaStreamSynchronize(w.stream), "finish residual batch download");
    } catch (...) { cudaStreamSynchronize(w.stream); throw; }
    return result;
}
#endif

std::vector<std::vector<float>> Qwen4CudaHc::finish_ffn_batch(Qwen4DeviceActivation output) {
    auto& w = *storage_;
    if (!output.data || !output.ready || output.device != w.device || output.size != w.batch_count*w.hidden)
        throw std::invalid_argument("invalid resident FFN batch output");
    const DeviceScope current(w.device);
    std::vector<std::vector<float>> result(w.batch_count, std::vector<float>(w.width()));
    try {
        check(cudaStreamWaitEvent(w.stream, static_cast<cudaEvent_t>(output.ready), 0), "wait for grouped MoE output");
        for (size_t i=0; i<w.batch_count; ++i) {
            check(cudaMemcpyAsync(w.residual, w.batch_residual+i*w.width(), w.width()*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "restore FFN residual");
            check(cudaMemcpyAsync(w.injection, w.batch_injection+i*w.streams, w.streams*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "restore FFN injection");
            check(cudaMemcpyAsync(w.mixed, output.data+i*w.hidden, w.hidden*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "consume grouped MoE output");
            w.enqueue_combine();
            check(cudaMemcpyAsync(result[i].data(), w.residual, w.width()*sizeof(float), cudaMemcpyDeviceToHost, w.stream), "download layer residual");
        }
        check(cudaEventRecord(w.residual_ready, w.stream), "publish grouped FFN consumption");
        check(cudaStreamSynchronize(w.stream), "finish grouped FFN residuals");
    } catch (...) { cudaStreamSynchronize(w.stream); throw; }
    w.batch_count = 0;
    return result;
}
#endif

void Qwen4CudaHc::combine_resident(std::span<const float> output) {
    const auto& w = *storage_;
    if (!w.residual_ready || output.size() != w.hidden)
        throw std::invalid_argument("invalid Qwen4 resident residual combine");
    const DeviceScope current(w.device);
    std::ranges::copy(output, w.pinned_output);
    check(cudaMemcpyAsync(w.mixed, w.pinned_output, output.size_bytes(), cudaMemcpyHostToDevice, w.stream),
          "upload Qwen4 sublayer result to resident residual");
    w.enqueue_combine();
    check(cudaEventRecord(w.residual_ready, w.stream), "publish Qwen4 residual");
}

void Qwen4CudaHc::mix(bool ffn, std::span<const float> residual, std::vector<float>& mixed,
                       std::vector<float>& injection) {
    const auto& w = *storage_;
    if (residual.size() != w.width())
        throw std::invalid_argument("invalid CUDA HC residual shape");
    mixed.resize(w.hidden);
    injection.resize(w.streams);
    const DeviceScope current(w.device);
    try {
        check(cudaMemcpyAsync(w.residual, residual.data(), residual.size_bytes(), cudaMemcpyHostToDevice,
                              w.stream), "upload CUDA HC residual");
        w.enqueue_mix(ffn);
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
        w.enqueue_combine();
        check(cudaMemcpyAsync(residual.data(), w.residual, residual.size_bytes(), cudaMemcpyDeviceToHost,
                              w.stream), "read CUDA HC updated residual");
        check(cudaStreamSynchronize(w.stream), "finish CUDA HC residual combine");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
}

} // namespace sm120
