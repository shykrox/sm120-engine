#include "../runtime/qwen4_inference.hpp"
#include <array>
#include <iostream>
#include <stdexcept>
#include <string_view>

static constexpr size_t depth = 40;
static constexpr size_t gdn_state_bytes = 30 * 32 * 128 * 128 * sizeof(float);

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) return 2;
    const bool quick = argc == 3 && std::string_view(argv[2]) == "--quick";
    if (argc == 3 && !quick) return 2;
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    if (pack.configuration().at("num_hidden_layers").integer() != depth)
        throw std::runtime_error("F007 recovery requires a 40-layer Qwen4 pack");
    std::array<std::vector<size_t>, 2> placement;
    for (size_t i = 0; i < depth; ++i) placement[i % 2].push_back(i);
    sm120::Qwen4CudaExperts rank0(pack, 0, placement[0], true), rank1(pack, 1, placement[1], true);
    for (bool capture : {false, true}) {
        sm120::Qwen4CpuGraph graph(pack, depth, &rank0, &rank1, true, true, true, true);
        graph.use_cuda_recurrence_tp2(true);
        graph.use_cuda_hc_tp2(true);
        graph.use_cuda_device_route(capture, true);
        graph.use_cuda_residuals();
        graph.use_cuda_gdn_device();
#ifdef SM120_F015_LAYER_GRAPH
        graph.use_cuda_layer0_graph();
#endif
        graph.use_cuda_qsa_tp2(128, true);
        for (auto id : {2229, 5631, 1725}) graph.step(id);
        sm120::Qwen4Head head(pack);
        for (int layer : {0, 1, 18, 19, 38, 39}) {
            if (quick && layer > 1) continue;
            for (int kind : {1, 2, 3}) {
                if (quick && kind > 1) continue;
                auto saved = graph.checkpoint();
                if (saved.device_bytes() != gdn_state_bytes)
                    throw std::runtime_error("Qwen4 checkpoint is missing device GDN state");
                const auto position = graph.position();
                const auto expected = graph.step(42);
                const auto expected_logits = head.forward(expected);
                const auto expected_state = graph.checkpoint();
                graph.restore(saved);
                auto error_checkpoint = graph.checkpoint();
                auto& rank = layer % 2 ? rank1 : rank0;
                rank.inject_test_error(layer, kind);
                bool threw = false;
                try {
                    graph.step(42);
                } catch (const std::exception& error) {
                    const std::string_view message = error.what();
                    threw = message == "invalid Qwen4 device routing or expert output" ||
                            (kind != 1 && (message == "non-finite Qwen4 QSA input" ||
                                           message == "non-finite Qwen4 QSA activation" ||
                                           message == "non-finite Qwen4 PLE residual"));
                    std::cout << "capture=" << capture << " layer=" << layer << " kind=" << kind
                              << " detected=" << message << '\n';
                }
                rank.inject_test_error(-1, 0);
                if (!threw || graph.position() != position)
                    throw std::runtime_error("Qwen4 did not reject the injected fault at the original position");
                graph.restore(error_checkpoint);
                const auto actual = graph.step(42);
                const auto actual_state = graph.checkpoint();
                if (actual != expected || head.forward(actual) != expected_logits || !actual_state.equivalent(expected_state))
                    throw std::runtime_error("fault recovery differs from clean residual, state or logits");
                graph.step(17);
                auto next = graph.checkpoint();
                const auto continuation = graph.step(13);
                graph.restore(next);
                if (graph.step(13) != continuation)
                    throw std::runtime_error("continuation state differs after replay");
                std::cout << "capture=" << capture << " layer=" << layer << " kind=" << kind
                          << " position=" << position << " recovery PASS\n";
            }
        }
#ifdef SM120_F016_GROUPED
        constexpr std::array<uint64_t, 2> chunk{42, 17};
        for (int layer : {0, 1}) for (int kind : {1, 2, 3}) {
            auto before = graph.checkpoint();
            const auto position = graph.position();
            const auto expected = graph.step_chunk(chunk);
            auto expected_state = graph.checkpoint();
            graph.restore(before);
            auto saved = graph.checkpoint();
            auto& rank = layer % 2 ? rank1 : rank0;
            rank.inject_test_error(layer, kind);
            bool rejected = false;
            try { graph.step_chunk(chunk); }
            catch (const std::exception&) { rejected = true; }
            rank.inject_test_error(-1, 0);
            if (!rejected || graph.position() != position)
                throw std::runtime_error("grouped chunk failed to reject injected fault");
            graph.restore(saved);
            if (graph.step_chunk(chunk) != expected || !graph.checkpoint().equivalent(expected_state))
                throw std::runtime_error("grouped chunk recovery changed residuals or states");
            std::cout << "grouped chunk error recovery layer=" << layer << " kind=" << kind << " PASS\n";
            auto verifier_state = graph.checkpoint();
            const auto verifier_position = graph.position();
            rank.inject_test_error(layer, kind);
            bool verifier_rejected = false;
            try {
                const auto project = [](const std::vector<float>&) { return std::vector<float>{42}; };
                const auto greedy = [](const std::vector<float>& x) { return uint64_t(x.at(0)); };
                const auto stop = [](uint64_t) { return false; };
                sm120::qwen4_verify_greedy(graph, std::vector<float>{42}, chunk, project, greedy, stop);
            } catch (const std::exception&) { verifier_rejected = true; }
            rank.inject_test_error(-1, 0);
            if (!verifier_rejected || graph.position() != verifier_position ||
                !graph.checkpoint().equivalent(verifier_state))
                throw std::runtime_error("verifier exception did not restore checkpoint");
            std::cout << "prefix verifier error recovery layer=" << layer << " kind=" << kind << " PASS\n";

        }
#endif
    }
}
