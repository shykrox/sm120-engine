#include "../moe/qwen4_experts.hpp"
#include <cuda_runtime.h>
#include <array>
#include <bit>
#include <iostream>
#include <stdexcept>

using namespace sm120;
static void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n) { check(cudaMalloc(&p, n*sizeof(T))); }
    ~Buffer() { cudaFree(p); }
};
static void run(Qwen4Weights& pack, int gpu, size_t layer) {
    check(cudaSetDevice(gpu));
    Qwen4Experts source(pack, layer);
    const auto weights = source.router_weights();
    Qwen4CudaRouter router(gpu, weights.experts, weights.hidden, weights.selected, weights.weights, weights.shared);
    constexpr size_t n = 64;
    const size_t h = weights.hidden, k = weights.selected;
    std::vector<float> input(n*h);
    for (size_t t = 0; t < n; ++t) for (size_t c = 0; c < h; ++c)
        input[t*h+c] = float(int((t*521+c*97)%1009)-504)/257.0f;
    Buffer<float> x(n*h), probabilities(n*k);
    Buffer<unsigned> ids(n*k);
    Buffer<Qwen4DeviceRouteStatus> status(n);
    check(cudaMemcpy(x.p, input.data(), input.size()*sizeof(float), cudaMemcpyHostToDevice));
    for (const size_t count : {2,4,8,16,32,64}) {
        std::vector<unsigned> got_ids(count*k);
        std::vector<float> got_weights(count*k);
        std::vector<Qwen4DeviceRouteStatus> got_status(count);
        router.enqueue_batch(x.p, count, ids.p, probabilities.p, status.p, nullptr);
        check(cudaMemcpy(got_ids.data(), ids.p, got_ids.size()*sizeof(unsigned), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_weights.data(), probabilities.p, got_weights.size()*sizeof(float), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(got_status.data(), status.p, got_status.size()*sizeof(Qwen4DeviceRouteStatus), cudaMemcpyDeviceToHost));
        for (size_t t = 0; t < count; ++t) {
            auto reference = router.forward(std::span(input).subspan(t*h,h));
            if (got_status[t].bad || std::bit_cast<uint32_t>(got_status[t].shared_weight) != std::bit_cast<uint32_t>(reference.shared_weight))
                throw std::runtime_error("grouped router status/shared mismatch");
            for (size_t j = 0; j < k; ++j)
                if (got_ids[t*k+j] != reference.expert_ids[j] ||
                    std::bit_cast<uint32_t>(got_weights[t*k+j]) != std::bit_cast<uint32_t>(reference.expert_weights[j]))
                    throw std::runtime_error("grouped router IDs/weights mismatch");
        }
        std::cout << "gpu=" << gpu << " layer=" << layer << " tokens=" << count << " exact routes PASS\n";
    }
    input[0] = std::numeric_limits<float>::quiet_NaN();
    check(cudaMemcpy(x.p, input.data(), input.size()*sizeof(float), cudaMemcpyHostToDevice));
    router.enqueue_batch(x.p, 2, ids.p, probabilities.p, status.p, nullptr);
    Qwen4DeviceRouteStatus got[2];
    check(cudaMemcpy(got, status.p, sizeof(got), cudaMemcpyDeviceToHost));
    if (!got[0].bad || got[1].bad) throw std::runtime_error("grouped router NaN status not isolated");
}
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        Qwen4Weights pack(argv[1], Qwen4Weights::Tensor::embedding);
        run(pack, 0, 0); run(pack, 1, 39);
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
