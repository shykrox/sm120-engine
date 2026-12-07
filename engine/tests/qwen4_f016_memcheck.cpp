#include "../runtime/qwen4_inference.hpp"
#include <array>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
        std::array<std::vector<size_t>,2> placement{{{0,2},{1,3}}};
        sm120::Qwen4CudaExperts rank0(pack,0,placement[0],true), rank1(pack,1,placement[1],true);
        sm120::Qwen4CpuGraph graph(pack,4,&rank0,&rank1,true,true,true,true);
        graph.use_cuda_recurrence_tp2(true); graph.use_cuda_hc_tp2(true);
        graph.use_cuda_device_route(true,true); graph.use_cuda_residuals();
        graph.use_cuda_gdn_device(); graph.use_cuda_qsa_tp2(32,true);
        graph.step(2229); graph.step(5631);
        auto saved = graph.checkpoint();
        constexpr std::array<uint64_t,2> ids{1725,42};
        const auto first = graph.step_chunk(ids);
        graph.restore(saved);
        if (first != graph.step_chunk(ids)) throw std::runtime_error("grouped replay mismatch");
        graph.step(17);
        const auto start = graph.position();
        const std::array<uint64_t,2> proposals{42, 17};
        const auto project = [](const std::vector<float>&) { return std::vector<float>{42}; };
        const auto greedy = [](const std::vector<float>& x) { return uint64_t(x.at(0)); };
        const auto stop = [](uint64_t) { return false; };
        const auto result = sm120::qwen4_verify_greedy(graph, std::vector<float>{42}, proposals, project, greedy, stop);
        if (result.accepted != 1 || !result.used_prefix_snapshot || graph.position() != start+1)
            throw std::runtime_error("sanitizer prefix restore was not exercised");
        std::cout << "four real layers, both GPUs, grouped chunk, prefix snapshot and restore PASS\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
