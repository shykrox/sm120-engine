#include "../runtime/qwen4_inference.hpp"
#include <cuda_runtime.h>
#include <array>
#include <atomic>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

struct ExpertStreams {
    cudaStream_t primary = nullptr;
    cudaStream_t shared = nullptr;
};
ExpertStreams* constructed_expert_streams = nullptr;
struct Fault {
    cudaStream_t expert_stream = nullptr;
    bool skip_fork = false;
    cudaEvent_t output_ready = nullptr;
    std::atomic<bool> release{false};
    bool injected = false;

    void unblock() noexcept {
        release.store(true);
        release.notify_one();
    }
};
Fault* fault = nullptr;

void CUDART_CB wait_for_drain(void* data) {
    static_cast<Fault*>(data)->release.wait(false);
}

} // namespace

// Wrap only the CUDA calls needed to hold the real producer and fail its HC consumer's first wait.
extern "C" cudaError_t __real_cudaStreamCreateWithFlags(cudaStream_t*, unsigned int);
extern "C" cudaError_t __real_cudaEventRecord(cudaEvent_t, cudaStream_t);
extern "C" cudaError_t __real_cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int);
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);

extern "C" cudaError_t __wrap_cudaStreamCreateWithFlags(cudaStream_t* stream, unsigned int flags) {
    const auto status = __real_cudaStreamCreateWithFlags(stream, flags);
    if (status == cudaSuccess && constructed_expert_streams) {
        auto& streams = *constructed_expert_streams;
        if (!streams.primary)
            streams.primary = *stream;
        else
            streams.shared = *stream;
    }
    return status;
}

extern "C" cudaError_t __wrap_cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    if (fault && stream == fault->expert_stream && !fault->output_ready) {
        if (fault->skip_fork) {
            fault->skip_fork = false;
            return __real_cudaEventRecord(event, stream);
        }
        const auto status = cudaLaunchHostFunc(stream, wait_for_drain, fault);
        if (status != cudaSuccess)
            return status;
        fault->output_ready = event;
    }
    return __real_cudaEventRecord(event, stream);
}

extern "C" cudaError_t __wrap_cudaStreamWaitEvent(cudaStream_t stream, cudaEvent_t event, unsigned int flags) {
    if (fault && fault->output_ready && event == fault->output_ready &&
        stream != fault->expert_stream && !fault->injected) {
        fault->injected = true;
        return cudaErrorInvalidResourceHandle;
    }
    return __real_cudaStreamWaitEvent(stream, event, flags);
}

extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    if (fault && stream == fault->expert_stream)
        fault->unblock();
    return __real_cudaStreamSynchronize(stream);
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) return 2;
    const bool quick = argc == 3 && std::string_view(argv[2]) == "--quick";
    if (argc == 3 && !quick) return 2;
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    const size_t depth = pack.configuration().at("num_hidden_layers").integer();
    std::array<std::vector<size_t>, 2> placement;
    for (size_t layer = 0; layer < depth; ++layer)
        placement[layer % placement.size()].push_back(layer);
    std::array<ExpertStreams, 2> expert_streams{};
    constructed_expert_streams = &expert_streams[0];
    sm120::Qwen4CudaExperts rank0(pack, 0, placement[0], true);
    constructed_expert_streams = &expert_streams[1];
    sm120::Qwen4CudaExperts rank1(pack, 1, placement[1], true);
    constructed_expert_streams = nullptr;
    if (!expert_streams[0].primary || !expert_streams[1].primary)
        throw std::runtime_error("Qwen4 expert streams were not captured");

    sm120::Qwen4Head head(pack);
    for (bool capture : {false, true}) {
        sm120::Qwen4CpuGraph graph(pack, depth, &rank0, &rank1, true, true, true, true);
        graph.use_cuda_recurrence_tp2(true);
        graph.use_cuda_hc_tp2(true);
        graph.use_cuda_device_route(capture, true);
        graph.use_cuda_residuals();
        graph.use_cuda_gdn_device();
        graph.use_cuda_qsa_tp2(128, true);
        for (auto id : {2229, 5631, 1725}) graph.step(id);
        for (int device : {0, 1}) {
            if (quick && device == 1) continue;
            const auto saved = graph.checkpoint();
            const auto position = graph.position();
            const auto expected = graph.step(42);
            const auto expected_state = graph.checkpoint();
            graph.restore(saved);
            const auto error_checkpoint = graph.checkpoint();
            Fault wait_failure{expert_streams[device].primary, !capture && expert_streams[device].shared};
            fault = &wait_failure;
            bool rejected_wait = false;
            try {
                graph.step(42);
            } catch (const std::exception& error) {
                rejected_wait = std::string_view(error.what()).starts_with("wait for Qwen4 MoE output: ");
            }
            fault = nullptr;
            const auto status = wait_failure.output_ready ? cudaEventQuery(wait_failure.output_ready) : cudaErrorUnknown;
            // Release the callback on the failing baseline before reporting or destroying graph resources.
            wait_failure.unblock();
            if (wait_failure.output_ready && cudaEventSynchronize(wait_failure.output_ready) != cudaSuccess)
                throw std::runtime_error("Qwen4 expert test event failed to complete");
            if (!wait_failure.injected || !rejected_wait || graph.position() != position)
                throw std::runtime_error("Qwen4 did not propagate the HC CUDA wait failure at the original position");
            if (status != cudaSuccess) {
                std::cerr << "Qwen4 left expert work pending after the HC CUDA wait failure\n";
                return 1;
            }
            graph.restore(error_checkpoint);
            const auto actual = graph.step(42);
            if (actual != expected || head.forward(actual) != head.forward(expected) ||
                !graph.checkpoint().equivalent(expected_state))
                throw std::runtime_error("Qwen4 HC wait recovery changed residual, state or logits");
            std::cout << "capture=" << capture << " device=" << device << " position=" << position
                      << " HC wait failure drained and recovered\n";
        }
    }
}
