#include "qwen4_router_cuda.hpp"

#if defined(SM120_F016_GROUPED) && !defined(SM120_F008_ROUTER)
#error "F016 grouped routing requires F008 router"
#endif

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

#if defined(SM120_F008_ROUTER_AUDIT) && !defined(SM120_F008_ROUTER)
#error "SM120_F008_ROUTER_AUDIT requires SM120_F008_ROUTER"
#endif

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
    packet += blockIdx.y;
    input += size_t(blockIdx.y) * width;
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

__device__ __forceinline__ void router_probabilities(RoutingPacket* packet, unsigned experts, unsigned count) {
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

#if !defined(SM120_F008_ROUTER) || defined(SM120_F008_ROUTER_TEST) || defined(SM120_F008_ROUTER_AUDIT)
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

    router_probabilities(packet, experts, count);
}
#endif

#if defined(SM120_F008_ROUTER) || defined(SM120_F008_ROUTER_TEST)
__global__ void select_router_parallel(RoutingPacket* packet, unsigned experts, unsigned count) {
    packet += blockIdx.x;
    constexpr unsigned warp_size = 32;
    constexpr unsigned warps = max_experts / warp_size;
    constexpr unsigned active = 0xffffffffu;
    constexpr unsigned sign = 0x80000000u;
    __shared__ unsigned warp_scores[warps], warp_ids[warps], winner;
    const unsigned id = threadIdx.x;
    const unsigned warp = id / warp_size;
    const unsigned lane = id % warp_size;
    const bool valid_id = id < experts;
    const float logit = valid_id ? packet->logits[id] : 0.0f;
    const bool invalid = !isfinite(logit) || (id == 0 && !isfinite(packet->logits[experts]));
    if (__syncthreads_or(invalid)) {
        if (id == 0)
            packet->status.bad = 1;
        if (id < count) {
            packet->ids[id] = 0;
            packet->weights[id] = 0;
        }
        return;
    }
    if (id == 0)
        packet->status.bad = 0;

    // Order finite IEEE-754 scores as unsigned integers. Use one key for both
    // signs of zero and reserve zero for experts that cannot be selected.
    unsigned bits = __float_as_uint(logit);
    if ((bits & ~sign) == 0)
        bits = 0;
    unsigned score = valid_id ? bits ^ ((bits & sign) ? active : sign) : 0;

    for (unsigned i = 0; i < count; ++i) {
        const unsigned warp_best = __reduce_max_sync(active, score);
        const unsigned warp_id = __reduce_min_sync(active, score == warp_best ? id : max_experts);
        if (lane == 0) {
            warp_scores[warp] = warp_best;
            warp_ids[warp] = warp_id;
        }
        __syncthreads();
        if (warp == 0) {
            const unsigned local_score = lane < warps ? warp_scores[lane] : 0;
            const unsigned best = __reduce_max_sync(active, local_score);
            const unsigned local_id = lane < warps && local_score == best ? warp_ids[lane] : max_experts;
            const unsigned best_id = __reduce_min_sync(active, local_id);
            if (lane == 0)
                packet->ids[i] = winner = best_id;
        }
        __syncthreads();
        if (winner == id)
            score = 0;
    }
    if (id == 0)
        router_probabilities(packet, experts, count);
}
#endif

#ifdef SM120_F016_GROUPED
__global__ void compact_router_packets(const RoutingPacket* packet, unsigned tokens, unsigned count,
                                       unsigned* ids, float* weights, Qwen4DeviceRouteStatus* statuses) {
    const unsigned token = blockIdx.x;
    if (token >= tokens) return;
    if (threadIdx.x < count) {
        ids[token * count + threadIdx.x] = packet[token].ids[threadIdx.x];
        weights[token * count + threadIdx.x] = packet[token].weights[threadIdx.x];
    }
    if (!threadIdx.x) statuses[token] = packet[token].status;
}
#endif

#ifdef SM120_F008_ROUTER_AUDIT
__global__ void audit_router(const RoutingPacket* candidate, const RoutingPacket* reference,
                             unsigned experts, unsigned count, int device) {
    unsigned id_differences = 0, weight_differences = 0;
    for (unsigned i = 0; i < count; ++i) {
        id_differences += candidate->ids[i] != reference->ids[i];
        weight_differences += __float_as_uint(candidate->weights[i]) != __float_as_uint(reference->weights[i]);
    }
    const unsigned status_differences = (candidate->status.bad != reference->status.bad) +
        (__float_as_uint(candidate->status.shared_weight) != __float_as_uint(reference->status.shared_weight));
    double margin = -1;
    if (!reference->status.bad && count < experts) {
        unsigned next = experts;
        for (unsigned id = 0; id < experts; ++id) {
            bool selected = false;
            for (unsigned i = 0; i < count; ++i)
                selected |= reference->ids[i] == id;
            if (!selected && (next == experts || reference->logits[id] > reference->logits[next]))
                next = id;
        }
        margin = double(reference->logits[reference->ids[count - 1]]) - double(reference->logits[next]);
    }
    printf("F008ROUTE,%d,%u,%u,%u,%d,%u,%.17g\n", device, id_differences, weight_differences,
           status_differences, reference->status.bad, count, margin);
}
#endif
} // namespace

struct Qwen4CudaRouter::Storage {
    int device;
    size_t experts, hidden, count;
#ifdef SM120_F024A_ROUTE_TRACE
    std::vector<unsigned> forced_ids;
    std::vector<float> forced_weights;
#endif
    __nv_bfloat16* weights = nullptr;
    float* input = nullptr;
    RoutingPacket* output = nullptr;
#ifdef SM120_F016_GROUPED
    RoutingPacket* batch_output = nullptr;
#endif
#ifdef SM120_F008_ROUTER_AUDIT
    RoutingPacket* audit = nullptr;
#endif
    cudaStream_t stream = nullptr;

    Storage(int device, size_t experts, size_t hidden, size_t count)
        : device(device), experts(experts), hidden(hidden), count(count) {}

    ~Storage() {
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess)
            return;
        if (stream)
            cudaStreamDestroy(stream);
#ifdef SM120_F008_ROUTER_AUDIT
        cudaFree(audit);
#endif
#ifdef SM120_F016_GROUPED
        cudaFree(batch_output);
#endif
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
#ifdef SM120_F016_GROUPED
    check(cudaMalloc(&w.batch_output, 64 * sizeof(RoutingPacket)), "allocate CUDA grouped routing results");
#endif
    check(cudaMemset(w.output, 0, sizeof(RoutingPacket)), "initialize CUDA routing result");
#ifdef SM120_F008_ROUTER_AUDIT
    check(cudaMalloc(&w.audit, sizeof(RoutingPacket)), "allocate CUDA routing audit packet");
#endif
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
#ifdef SM120_F008_ROUTER
    select_router_parallel<<<1, max_experts, 0, stream>>>(w.output, w.experts, w.count);
#else
    select_router<<<1, 1, 0, stream>>>(w.output, w.experts, w.count);
#endif
    check(cudaGetLastError(), "launch CUDA router selection");
#ifdef SM120_F024A_ROUTE_TRACE
    if (!w.forced_ids.empty()) {
        check(cudaMemcpyAsync(w.output->ids,w.forced_ids.data(),w.count*sizeof(unsigned),cudaMemcpyHostToDevice,stream),"inject diagnostic expert IDs");
        check(cudaMemcpyAsync(w.output->weights,w.forced_weights.data(),w.count*sizeof(float),cudaMemcpyHostToDevice,stream),"inject diagnostic expert coefficients");
    }
#endif
#ifdef SM120_F008_ROUTER_AUDIT
    check(cudaMemcpyAsync(w.audit, w.output, sizeof(RoutingPacket), cudaMemcpyDeviceToDevice, stream),
          "copy CUDA routing audit packet");
    select_router<<<1, 1, 0, stream>>>(w.audit, w.experts, w.count);
    check(cudaGetLastError(), "launch CUDA routing audit reference");
    audit_router<<<1, 1, 0, stream>>>(w.output, w.audit, w.experts, w.count, w.device);
    check(cudaGetLastError(), "launch CUDA routing audit comparison");
#endif
    return {w.output->ids, w.output->weights, &w.output->status};
}

#ifdef SM120_F024A_ROUTE_TRACE
void Qwen4CudaRouter::force_test_route(const Qwen4RouteResult* route) {
    auto& w=*weights_;
    w.forced_ids.clear();w.forced_weights.clear();
    if (!route) return;
    if (route->expert_ids.size()!=w.count || route->expert_weights.size()!=w.count)
        throw std::invalid_argument("invalid diagnostic route");
    for (auto id:route->expert_ids) {if(id>=w.experts)throw std::invalid_argument("invalid diagnostic expert");w.forced_ids.push_back(unsigned(id));}
    w.forced_weights=route->expert_weights;
}
#endif

#ifdef SM120_F016_GROUPED
void Qwen4CudaRouter::enqueue_batch(const float* input, size_t tokens, unsigned* ids, float* weights,
                                    Qwen4DeviceRouteStatus* statuses, void* stream_handle) const {
    const auto& w = *weights_;
    if (!tokens || tokens > 64 || !input || !ids || !weights || !statuses)
        throw std::invalid_argument("invalid CUDA grouped routing request");
    auto stream = static_cast<cudaStream_t>(stream_handle);
    score_router<<<dim3((w.experts + 4) / 4, tokens), 128, 0, stream>>>(
        w.weights, input, w.batch_output, w.experts + 1, w.hidden);
    check(cudaGetLastError(), "launch CUDA grouped router scores");
    select_router_parallel<<<tokens, max_experts, 0, stream>>>(w.batch_output, w.experts, w.count);
    check(cudaGetLastError(), "launch CUDA grouped router selection");
    compact_router_packets<<<tokens, 32, 0, stream>>>(w.batch_output, tokens, w.count, ids, weights, statuses);
    check(cudaGetLastError(), "compact CUDA grouped routes");
}
#endif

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
