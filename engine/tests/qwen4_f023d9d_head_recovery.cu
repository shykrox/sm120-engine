#include "../backends/qwen4_head_cuda.hpp"
#include "../runtime/qwen4_inference.hpp"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace {
bool inject = false;
int inject_destination = -1;
void check(cudaError_t s) { if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s)); }
void require(bool v, const char* m) { if (!v) throw std::runtime_error(m); }
bool same(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}
}

extern "C" cudaError_t CUDARTAPI __real_cudaMemcpyPeerAsync(void*, int, const void*, int, size_t, cudaStream_t);
extern "C" cudaError_t CUDARTAPI __wrap_cudaMemcpyPeerAsync(void* dst, int dst_device, const void* src,
                                                            int src_device, size_t bytes, cudaStream_t stream) {
    if (inject && (inject_destination < 0 || inject_destination == dst_device)) {
        inject = false; return cudaErrorInvalidValue;
    }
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
        inject_destination=device; inject=true; bool merge_rejected=false;
        try {(void)current.evaluate_resident_batch(batch,2,peer,true);} catch(const std::runtime_error&) {merge_rejected=true;}
        require(merge_rejected && !inject,"candidate P2P failure was not rejected");
        const auto retried=current.evaluate_resident_batch(batch,2,peer,true);
        for(const auto& row:retried) require(row.best && expected_greedy.best && row.best->id==expected_greedy.best->id && row.best->logit==expected_greedy.best->logit,"candidate P2P recovery differs");
        inject_destination=-1;std::cout<<"device="<<device<<" candidate merge P2P recovery PASS\n";
        check(cudaEventDestroy(ready)); check(cudaFree(input));
    }
    check(cudaSetDevice(0));
    __nv_bfloat16* activations = nullptr; int* ids = nullptr; float* scores = nullptr;
    cudaStream_t stream = nullptr;
    check(cudaMalloc(&activations, 7 * pack.hidden_size() * sizeof(__nv_bfloat16)));
    check(cudaMalloc(&ids, 7 * 16 * sizeof(int)));
    check(cudaMalloc(&scores, 7 * 16 * sizeof(float)));
    check(cudaMemset(activations, 0, 7 * pack.hidden_size() * sizeof(__nv_bfloat16)));
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int destination : {0, 1}) {
        inject_destination = destination; inject = true; bool rejected = false;
        try { low.project_draft_top16(activations, 7, vocab, pack.hidden_size(), stream, high, ids, scores); }
        catch (const std::runtime_error&) { rejected = true; }
        require(rejected && !inject, "draft peer transfer failure was not rejected");
        inject_destination = -1;
        low.project_draft_top16(activations, 7, vocab, pack.hidden_size(), stream, high, ids, scores);
        std::vector<int> got(7 * 16);
        check(cudaMemcpy(got.data(), ids, got.size() * sizeof(int), cudaMemcpyDeviceToHost));
        for (size_t t = 0; t < 7; ++t) for (int k = 0; k < 16; ++k)
            require(got[t * 16 + k] == k, "draft peer retry changed top-16");
        std::cout << "draft P2P destination=" << destination << " recovery PASS\n";
    }
    check(cudaStreamDestroy(stream)); check(cudaFree(scores)); check(cudaFree(ids)); check(cudaFree(activations));
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
