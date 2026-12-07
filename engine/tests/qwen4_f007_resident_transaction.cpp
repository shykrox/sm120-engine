#include "../runtime/qwen4_inference.hpp"

#include <array>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>

static constexpr size_t depth = 40;
static constexpr size_t gdn_state_bytes = 30 * 32 * 128 * 128 * sizeof(float);

static std::vector<std::vector<float>> run(sm120::Qwen4Weights& pack, sm120::Qwen4CudaExperts& rank0,
                                           sm120::Qwen4CudaExperts& rank1, bool speculative, bool capture,
                                           bool qsa_tp2) {
    sm120::Qwen4CpuGraph graph(pack, depth, &rank0, &rank1, true, true, true, true, qsa_tp2);
    graph.use_cuda_recurrence_tp2(true);
    graph.use_cuda_hc_tp2(true);
    graph.use_cuda_device_route(capture, true);
    graph.use_cuda_residuals();
    graph.use_cuda_gdn_device();
#ifdef SM120_F015_LAYER_GRAPH
    if (speculative) graph.use_cuda_layer0_graph();
#endif
    graph.use_cuda_qsa_tp2(64, true);
    for (auto id : {2229, 5631, 1725})
        graph.step(id);

    constexpr std::array proposals{56485, 13, 1900, 5631};
    std::vector<std::vector<float>> output;
    for (const size_t accepted : {0, 1, 4, 0}) {
        const auto start = graph.position();
        if (speculative) {
            const auto checkpoint = graph.checkpoint();
            if (checkpoint.device_bytes() != gdn_state_bytes)
                throw std::runtime_error("Qwen4 checkpoint is missing device GDN state");
            for (auto id : proposals)
                graph.step(id);
            graph.restore(checkpoint);
            if (graph.position() != start)
                throw std::runtime_error("Qwen4 restore did not recover its position");
            bool stale = false;
            try {
                graph.restore(checkpoint);
            } catch (const std::invalid_argument&) {
                stale = true;
            }
            if (!stale)
                throw std::runtime_error("Qwen4 accepted a stale checkpoint");
            std::cout << "layers=" << depth << " capture=" << capture << " accepted=" << accepted
                      << " device_bytes=" << checkpoint.device_bytes() << '\n';
        }
        for (size_t i = 0; i < accepted; ++i)
            output.push_back(graph.step(proposals[i]));
        output.push_back(graph.step(42));
        if (graph.position() != start + accepted + 1)
            throw std::runtime_error("Qwen4 resident transaction changed its position");
    }

    constexpr std::array<uint64_t, 2> chunk{17, 13};
    constexpr std::array<uint64_t, 1> singleton{1900};
    const auto start = graph.position();
    if (speculative) {
        const auto checkpoint = graph.checkpoint();
        auto batched = graph.step_chunk(chunk);
        if (batched.size() != chunk.size() || graph.position() != start + chunk.size())
            throw std::runtime_error("Qwen4 GDN device to chunk transition changed its position");
        auto continuation = graph.step(42);
        graph.restore(checkpoint);
        if (graph.position() != start)
            throw std::runtime_error("Qwen4 restore did not recover its position after a chunk and decode");
        for (size_t i = 0; i < chunk.size(); ++i) {
            if (graph.step(chunk[i]) != batched[i])
                throw std::runtime_error("Qwen4 chunk residual differs from single-token replay");
            output.push_back(std::move(batched[i]));
        }
        if (graph.step(42) != continuation)
            throw std::runtime_error("Qwen4 decode after a chunk differs from single-token replay");
        output.push_back(std::move(continuation));
        auto single = graph.step_chunk(singleton);
        if (single.size() != singleton.size())
            throw std::runtime_error("Qwen4 singleton chunk did not return one residual");
        output.push_back(std::move(single.front()));
    } else {
        for (auto id : chunk)
            output.push_back(graph.step(id));
        output.push_back(graph.step(42));
        output.push_back(graph.step(singleton.front()));
    }
    output.push_back(graph.step(5631));
    if (graph.position() != start + chunk.size() + singleton.size() + 2)
        throw std::runtime_error("Qwen4 chunk and decode replay changed its final position");
    return output;
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && std::string_view(argv[2]) != "--qsa-tp2"))
        return 2;
    const bool qsa_tp2 = argc == 3;
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    if (pack.configuration().at("num_hidden_layers").integer() != depth)
        throw std::runtime_error("F007 rollback requires a 40-layer Qwen4 pack");
    std::array<std::vector<size_t>, 2> placement;
    for (size_t layer = 0; layer < depth; ++layer)
        placement[layer % 2].push_back(layer);
    sm120::Qwen4CudaExperts rank0(pack, 0, placement[0], true);
    sm120::Qwen4CudaExperts rank1(pack, 1, placement[1], true);
    for (const bool capture : {false, true}) {
        const auto expected = run(pack, rank0, rank1, false, capture, false);
        const auto actual = run(pack, rank0, rank1, true, capture, qsa_tp2);
        if (actual != expected)
            throw std::runtime_error("Qwen4 resident rollback changed accepted-only residuals");
        std::cout << actual.size() << " residuals exact after rollback, chunk and decode, capture="
                  << capture << " PASS\n";
    }
}
