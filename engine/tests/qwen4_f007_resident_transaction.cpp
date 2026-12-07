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
#ifdef SM120_F016_GROUPED
    graph.use_cuda_qsa_tp2(256, true);
#else
    graph.use_cuda_qsa_tp2(64, true);
#endif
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
#ifdef SM120_F016_GROUPED
    if (speculative && !std::getenv("SM120_F016_STRICT_SEGMENTATION")) {
        for (const size_t count : {2, 4, 8, 16, 32, 64}) {
            std::vector<uint64_t> ids(count);
            for (size_t i = 0; i < count; ++i) ids[i] = 17 + (i % 7);
            auto before = graph.checkpoint();
            graph.use_grouped_chunk(false);
            const auto reference = graph.step_chunk(ids);
            auto after = graph.checkpoint();
            const auto reference_continuation = graph.step(42);
            graph.restore(before);
            graph.use_grouped_chunk(true);
            const auto actual = graph.step_chunk(ids);
            if (actual.size() != reference.size()) throw std::runtime_error("F016 chunk size differs");
            for (size_t i = 0; i < count; ++i) for (size_t j = 0; j < actual[i].size(); ++j)
                if (std::bit_cast<uint32_t>(actual[i][j]) != std::bit_cast<uint32_t>(reference[i][j]))
                    throw std::runtime_error("F016 grouped residual differs bitwise from reference chunk");
            if (!graph.checkpoint().bitwise_equivalent(after))
                throw std::runtime_error("F016 grouped states differ bitwise from reference chunk");
            const auto continuation = graph.step(42);
            for (size_t j = 0; j < continuation.size(); ++j)
                if (std::bit_cast<uint32_t>(continuation[j]) != std::bit_cast<uint32_t>(reference_continuation[j]))
                    throw std::runtime_error("F016 grouped decode after chunk differs bitwise");
            std::cout << "F016 grouped chunk=" << count << " residuals and states bitwise PASS\n";
        }
    }
#endif
#ifdef SM120_F016_GROUPED
    if (speculative && std::getenv("SM120_F016_STRICT_SEGMENTATION")) {
        for (const size_t count : {2, 4, 8, 16, 32, 64}) {
#ifdef SM120_F017_DIAG_TARGET
            if (count > 2) break;
#endif
            std::vector<uint64_t> ids(count);
            for (size_t i = 0; i < count; ++i) ids[i] = 17 + (i % 7);
            auto before = graph.checkpoint();
            const auto batched = graph.step_chunk(ids);
            auto after = graph.checkpoint();
            graph.restore(before);
            for (size_t i = 0; i < count; ++i)
                {
                    const auto sequential = graph.step(ids[i]);
                    if (sequential.size() != batched[i].size()) throw std::runtime_error("F016 residual size differs");
                    for (size_t j = 0; j < sequential.size(); ++j)
                        if (std::bit_cast<uint32_t>(sequential[j]) != std::bit_cast<uint32_t>(batched[i][j]))
                            throw std::runtime_error("F016 chunk residual differs bitwise from sequential replay");
                }
            auto actual_state = graph.checkpoint();
            if (!actual_state.bitwise_equivalent(after)) {
                std::cerr << "F016 state mismatch at chunk=" << count << " capture=" << capture
                          << " " << actual_state.first_difference(after) << '\n';
                throw std::runtime_error("F016 chunk states differ from sequential replay");
            }
            std::cout << "F016 chunk=" << count << " residuals and states PASS\n";
        }
    }
#endif
    return output;
}

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) return 2;
    const bool qsa_tp2 = argc == 3 && std::string_view(argv[2]) == "--qsa-tp2";
#ifdef SM120_F016_GROUPED
    const bool strict_segmentation = argc == 3 && std::string_view(argv[2]) == "--strict-segmentation";
    if (strict_segmentation) setenv("SM120_F016_STRICT_SEGMENTATION", "1", 1);
    if (argc == 3 && !qsa_tp2 && !strict_segmentation) return 2;
#else
    if (argc == 3 && !qsa_tp2) return 2;
#endif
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
#ifdef SM120_F019B_RESIDENT_MOE
    if (!rank0.traffic().resident_batches || !rank1.traffic().resident_batches)
        throw std::runtime_error("F019B resident layers were not exercised on both GPUs");
    std::cout << "F019B resident layer zero batches=" << rank0.traffic().resident_batches << " PASS\n";
#endif
}
