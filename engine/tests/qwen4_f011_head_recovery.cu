#include "../backends/qwen4_head_cuda.hpp"
#include "../runtime/qwen4_inference.hpp"
#include <cuda_runtime.h>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace {
bool inject = false;
void check(cudaError_t s) { if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s)); }
void require(bool v, const char* m) { if (!v) throw std::runtime_error(m); }
bool same(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}
}

extern "C" cudaError_t CUDARTAPI __real_cudaMemcpyPeerAsync(void*, int, const void*, int, size_t, cudaStream_t);
extern "C" cudaError_t CUDARTAPI __wrap_cudaMemcpyPeerAsync(void* dst, int dst_device, const void* src,
                                                            int src_device, size_t bytes, cudaStream_t stream) {
    if (inject) { inject = false; return cudaErrorInvalidValue; }
    return __real_cudaMemcpyPeerAsync(dst, dst_device, src, src_device, bytes, stream);
}

int main(int argc, char** argv) try {
    require(argc == 2, "usage: test-qwen4-f011-head-recovery PACK");
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    const sm120::Qwen4Head head(pack);
    const sm120::Qwen4TokenPolicy policy(pack);
    const size_t vocab = pack.vocab_size(), half = vocab / 2, width = 4 * pack.hidden_size();
    sm120::Qwen4CudaHead low(head, 0, 0, half), high(head, 1, half, vocab - half);
    low.set_public_ids(policy.public_ids); high.set_public_ids(policy.public_ids);
    low.enable_resident(high); high.enable_resident(low);
    std::vector<float> residual(width);
    for (size_t i = 0; i < width; ++i) residual[i] = float(int(i % 37) - 18) / 32.0f;
    for (int device : {0, 1}) {
        check(cudaSetDevice(device));
        float* input = nullptr; cudaEvent_t ready = nullptr;
        check(cudaMalloc(&input, 2 * residual.size() * sizeof(float)));
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        check(cudaMemcpy(input, residual.data(), residual.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(input + width, residual.data(), residual.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaEventRecord(ready));
        const sm120::Qwen4DeviceActivation view{input, width, device, ready};
        auto& current = device == 0 ? low : high;
        auto& peer = device == 0 ? high : low;
        const auto expected = current.evaluate_resident(view, peer, false);
        const auto expected_greedy = current.evaluate_resident(view, peer, true);
        for (bool greedy : {false, true}) {
            inject = true; bool rejected = false;
            try { (void) current.evaluate_resident(view, peer, greedy); }
            catch (const std::runtime_error&) { rejected = true; }
            require(rejected && !inject, "peer transfer failure was not rejected");
            const auto retry = current.evaluate_resident(view, peer, false);
            require(same(retry.logits, expected.logits), "logits differ after failed peer submission");
            const auto next = current.evaluate_resident(view, peer, true);
            require(next.best && expected_greedy.best && next.best->id == expected_greedy.best->id &&
                    next.best->logit == expected_greedy.best->logit, "greedy differs after failed peer submission");
            std::cout << "device=" << device << " greedy=" << greedy << " P2P API failure recovery PASS\n";
        }
        const sm120::Qwen4DeviceActivation batch{input, 2 * width, device, ready};
        for (bool greedy : {false, true}) {
            inject = true; bool rejected = false;
            try { (void)current.evaluate_resident_batch(batch, 2, peer, greedy); }
            catch (const std::runtime_error&) { rejected = true; }
            require(rejected && !inject, "batch peer transfer failure was not rejected");
            const auto retry = current.evaluate_resident_batch(batch, 2, peer, greedy);
            for (const auto& row : retry) {
                if (greedy) require(row.best && expected_greedy.best && row.best->id == expected_greedy.best->id &&
                                    row.best->logit == expected_greedy.best->logit,
                                    "batch greedy differs after failed peer submission");
                else require(same(row.logits, expected.logits), "batch logits differ after failed peer submission");
            }
            std::cout << "device=" << device << " greedy=" << greedy << " batch P2P API failure recovery PASS\n";
        }
        check(cudaEventDestroy(ready)); check(cudaFree(input));
    }
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
