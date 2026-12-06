#include "../runtime/qwen4_inference.hpp"

#include <array>
#include <iostream>

static std::vector<std::vector<float>> run(sm120::Qwen4Weights& pack, sm120::Qwen4CudaExperts& rank0,
                                            sm120::Qwen4CudaExperts& rank1, size_t depth, bool speculative, bool capture) {
    sm120::Qwen4CpuGraph graph(pack, depth, &rank0, &rank1, true, true, true, true);
    graph.use_cuda_recurrence_tp2();
    graph.use_cuda_hc_tp2(true);
    graph.use_cuda_device_route(capture, true);
    graph.use_cuda_residuals();
    graph.use_cuda_qsa_tp2(64);
    for (auto id : {2229, 5631, 1725})
        graph.step(id);

    constexpr std::array proposals{56485, 13, 1900, 5631};
    std::vector<std::vector<float>> output;
    for (const size_t accepted : {0, 1, 4, 0}) {
        const auto start = graph.position();
        if (speculative) {
            const auto checkpoint = graph.checkpoint();
            for (auto id : {198, 129, 404, 919})
                graph.step(id);
            graph.restore(checkpoint);
            if (graph.position() != start)
                throw std::runtime_error("Qwen4 restore did not recover its position");
            std::cout << "layers=" << depth << " accepted=" << accepted << " device_bytes="
                      << checkpoint.device_bytes() << '\n';
        }
        for (size_t i = 0; i < accepted; ++i)
            output.push_back(graph.step(proposals[i]));
        output.push_back(graph.step(42));
        if (graph.position() != start + accepted + 1)
            throw std::runtime_error("Qwen4 resident transaction changed its position");
    }
    return output;
}

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    const auto depth = pack.configuration().at("num_hidden_layers").integer();
    std::array<std::vector<size_t>, 2> placement;
    for (size_t layer = 0; layer < depth; ++layer)
        placement[layer % 2].push_back(layer);
    sm120::Qwen4CudaExperts rank0(pack, 0, placement[0], true);
    sm120::Qwen4CudaExperts rank1(pack, 1, placement[1], true);
    for (const bool capture : {false, true}) {
        const auto expected = run(pack, rank0, rank1, depth, false, capture);
        const auto actual = run(pack, rank0, rank1, depth, true, capture);
        if (actual != expected)
            throw std::runtime_error("Qwen4 resident rollback changed accepted-only residuals");
        std::cout << actual.size() << " clean and speculative residuals exact, capture="
                  << capture << " PASS\n";
    }
}
