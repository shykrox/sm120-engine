#include "../backends/qwen4_dense_cuda.hpp"
#include "../backends/qwen4_experts_cuda.hpp"
#include "../backends/qwen4_router_cuda.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
struct Fault {
    cudaStream_t primary = nullptr;
    cudaStream_t shared = nullptr;
    bool shared_drained = false;
};
Fault* fault = nullptr;
}

extern "C" cudaError_t __real_cudaEventRecord(cudaEvent_t, cudaStream_t);
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);

extern "C" cudaError_t __wrap_cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
    if (fault) {
        if (!fault->primary) {
            fault->primary = stream;
        } else if (stream != fault->primary && !fault->shared) {
            // Fail the secondary completion event after real shared kernels are submitted.
            fault->shared = stream;
            return cudaErrorInvalidResourceHandle;
        }
    }
    return __real_cudaEventRecord(event, stream);
}

extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    const auto status = __real_cudaStreamSynchronize(stream);
    if (fault && stream == fault->shared && status == cudaSuccess)
        fault->shared_drained = true;
    return status;
}

int main(int argc, char** argv) try {
    if (argc != 2)
        return 2;
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    const auto hidden = pack.hidden_size();
    std::vector<float> first(hidden), second(hidden);
    for (size_t i = 0; i < hidden; ++i) {
        first[i] = float(int((i * 193) % 521) - 260) / 512;
        second[i] = float(int((i * 173 + 11) % 521) - 260) / 512;
    }
    const auto same_bits = [](float a, float b) {
        return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
    };
    for (const int gpu : {0, 1}) {
        if (cudaSetDevice(gpu) != cudaSuccess)
            throw std::runtime_error("Qwen4 overlap test requires two CUDA devices");
        const auto layer = static_cast<size_t>(gpu);
        const auto weights = sm120::Qwen4Experts(pack, layer).router_weights();
        sm120::Qwen4CudaRouter router(gpu, weights.experts, weights.hidden, weights.selected,
                                    weights.weights, weights.shared);
        sm120::Qwen4CudaShared shared(pack, layer, gpu);
        sm120::Qwen4CudaExperts experts(pack, gpu, std::array{layer}, true);
        const auto expected = experts.project_device_route(layer, router, shared, second, false);
        for (const bool capture : {false, true}) {
            Fault injected{};
            fault = &injected;
            bool rejected = false;
            try {
                experts.project_device_route(layer, router, shared, first, capture);
            } catch (const std::exception& error) {
                rejected = std::string_view(error.what()).starts_with("publish Qwen4 shared expert output: ");
            }
            fault = nullptr;
            if (!injected.shared || !rejected)
                throw std::runtime_error("Qwen4 did not reject the pre-join submission fault");
            if (!capture && !injected.shared_drained)
                throw std::runtime_error("Qwen4 left shared work pending after the submission fault");
            for (const auto stream : {injected.primary, injected.shared}) {
                cudaStreamCaptureStatus state;
                if (cudaStreamIsCapturing(stream, &state) != cudaSuccess || state != cudaStreamCaptureStatusNone)
                    throw std::runtime_error("Qwen4 left a stream in capture after the submission fault");
            }
            const auto retry = experts.project_device_route(layer, router, shared, second, capture);
            if (!std::ranges::equal(retry, expected, same_bits))
                throw std::runtime_error("Qwen4 MoE output differs after pre-join submission fault");
            std::cout << "gpu=" << gpu << " capture=" << capture << " pre-join recovery PASS\n";
        }
        experts.release_device_route(layer, router);
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
