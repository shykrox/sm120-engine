#include "qwen4_router_cuda.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace sm120 {
namespace {
constexpr int max_experts = 256;
constexpr int max_top_k = 32;
struct RoutingPacket {
    float logits[max_experts + 1];
    unsigned ids[max_top_k];
    float weights[max_top_k];
    Qwen4DeviceRouteStatus status;
};

void check(cudaError_t code, const char* message) {
    if (code != cudaSuccess)
        throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(code));
}

class DeviceScope {
    int previous_;
    int current_;

public:
    explicit DeviceScope(int device) : current_(device) {
        check(cudaGetDevice(&previous_), "query CUDA router device");
        if (previous_ != current_)
            check(cudaSetDevice(current_), "select CUDA router device");
    }
    ~DeviceScope() {
        if (previous_ != current_)
            cudaSetDevice(previous_);
    }
};

__global__ void score_router(const __nv_bfloat16* weights, const float* input, RoutingPacket* packet,
                              size_t rows, size_t width) {
    const size_t row = size_t(blockIdx.x) * 4 + threadIdx.x / 32;
    const unsigned lane = threadIdx.x % 32;
    if (row >= rows)
        return;

    double score = 0;
    for (size_t column = lane; column < width; column += 32)
        score += double(__bfloat162float(weights[row * width + column])) * input[column];
    for (int step = 16; step; step /= 2)
        score += __shfl_down_sync(0xffffffffu, score, step);
    if (!lane)
        packet->logits[row] = static_cast<float>(score);
}

__global__ void select_router(RoutingPacket* packet, unsigned experts, unsigned count) {
    packet->status.bad = 0;
    for (unsigned id = 0; id <= experts; ++id) {
        if (!isfinite(packet->logits[id])) {
            packet->status.bad = 1;
            for (unsigned i = 0; i < count; ++i) {
                packet->ids[i] = 0;
                packet->weights[i] = 0;
            }
            return;
        }
    }

    bool selected[max_experts] = {};
    for (unsigned i = 0; i < count; ++i) {
        unsigned best = experts;
        for (unsigned id = 0; id < experts; ++id)
            if (!selected[id] && (best == experts || packet->logits[id] > packet->logits[best]))
                best = id;
        selected[best] = true;
        packet->ids[i] = best;
    }

    const float top = packet->logits[packet->ids[0]];
    float total = 0;
    for (unsigned i = 0; i < count; ++i) {
        packet->weights[i] = expf(packet->logits[packet->ids[i]] - top);
        total += packet->weights[i];
    }
    for (unsigned i = 0; i < count; ++i)
        packet->weights[i] /= total;
    packet->status.shared_weight = 1.0f / (1.0f + expf(-packet->logits[experts]));
}
} // namespace

struct Qwen4CudaRouter::Storage {
    int device;
    size_t experts, hidden, count;
    __nv_bfloat16* weights = nullptr;
    float* input = nullptr;
    RoutingPacket* output = nullptr;
    cudaStream_t stream = nullptr;

    Storage(int device, size_t experts, size_t hidden, size_t count)
        : device(device), experts(experts), hidden(hidden), count(count) {}

    ~Storage() {
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess)
            return;
        if (stream)
            cudaStreamDestroy(stream);
        cudaFree(output);
        cudaFree(input);
        cudaFree(weights);
        cudaSetDevice(previous);
    }
};

Qwen4CudaRouter::Qwen4CudaRouter(int device, size_t experts, size_t hidden, size_t count,
                                std::span<const unsigned char> weights, std::span<const unsigned char> shared)
    : weights_(std::make_unique<Storage>(device, experts, hidden, count)) {
    if (!experts || experts > max_experts || !count || count > experts || count > max_top_k ||
        !hidden || hidden > 4096 || weights.size() != experts * hidden * 2 || shared.size() != hidden * 2)
        throw std::invalid_argument("invalid Qwen4 CUDA router geometry");
    auto& w = *weights_;
    DeviceScope current(device);
    check(cudaMalloc(&w.weights, weights.size_bytes() + shared.size_bytes()), "allocate CUDA router weights");
    check(cudaMalloc(&w.input, hidden * sizeof(float)), "allocate CUDA router activation");
    check(cudaMalloc(&w.output, sizeof(RoutingPacket)), "allocate CUDA routing result");
    check(cudaMemset(w.output, 0, sizeof(RoutingPacket)), "initialize CUDA routing result");
    check(cudaMemcpy(w.weights, weights.data(), weights.size_bytes(), cudaMemcpyHostToDevice),
          "upload CUDA router weights");
    check(cudaMemcpy(w.weights + experts * hidden, shared.data(), shared.size_bytes(), cudaMemcpyHostToDevice),
          "upload CUDA shared score weights");
    check(cudaStreamSynchronize(nullptr), "complete CUDA router weight upload");
    check(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking), "create CUDA router stream");
}
Qwen4CudaRouter::~Qwen4CudaRouter() = default;

bool Qwen4CudaRouter::matches(int device, size_t experts, size_t hidden, size_t count) const noexcept {
    const auto& w = *weights_;
    return w.device == device && w.experts == experts && w.hidden == hidden && w.count == count;
}

Qwen4DeviceRoute Qwen4CudaRouter::enqueue(const float* device_input, void* stream_handle) const {
    const auto& w = *weights_;
    auto stream = static_cast<cudaStream_t>(stream_handle);
    score_router<<<(w.experts + 4) / 4, 128, 0, stream>>>(
        w.weights, device_input, w.output, w.experts + 1, w.hidden);
    check(cudaGetLastError(), "launch CUDA router scores");
    select_router<<<1, 1, 0, stream>>>(w.output, w.experts, w.count);
    check(cudaGetLastError(), "launch CUDA router selection");
    return {w.output->ids, w.output->weights, &w.output->status};
}

Qwen4RouteResult Qwen4CudaRouter::forward(std::span<const float> input) const {
    const auto& w = *weights_;
    if (input.size() != w.hidden)
        throw std::invalid_argument("invalid Qwen4 CUDA router activation");
    DeviceScope current(w.device);
    RoutingPacket packet{};
    try {
        check(cudaMemcpyAsync(w.input, input.data(), input.size_bytes(), cudaMemcpyHostToDevice, w.stream),
              "upload CUDA router activation");
        enqueue(w.input, w.stream);
        check(cudaMemcpyAsync(&packet, w.output, sizeof(packet), cudaMemcpyDeviceToHost, w.stream),
              "read CUDA routing result");
        check(cudaStreamSynchronize(w.stream), "complete CUDA routing");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    if (packet.status.bad)
        throw std::runtime_error("non-finite CUDA router score");
    return {{packet.logits, packet.logits + w.experts},
            {packet.ids, packet.ids + w.count},
            {packet.weights, packet.weights + w.count},
            packet.logits[w.experts], packet.status.shared_weight};
}
} // namespace sm120
