#include "../memory/state_transaction.hpp"
#include "../runtime/qwen4_inference.hpp"

#include <cassert>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    sm120::Qwen4CpuGraph graph(pack, 4), sequential(pack, 4);
    for (auto* branch : {&graph, &sequential}) {
#ifdef SM120_QWEN4_CUDA
        branch->use_cuda_recurrence_tp2();
        branch->use_cuda_qsa_tp2(64);
#endif
        for (auto id : {2229, 5631, 1725})
            branch->step(id);
    }

    constexpr std::array<uint64_t, 4> proposals{56485, 13, 1900, 5631};
#ifdef SM120_QWEN4_CUDA
    const auto saved = graph.checkpoint();
#else
    sm120::StateTransaction saved(sm120::StateTransaction::Cache(graph), graph.transaction_state(), 1);
#endif
    const auto abandoned = graph.step_chunk(proposals);
    assert(abandoned.size() == proposals.size());
#ifdef SM120_QWEN4_CUDA
    graph.restore(saved);
#else
    saved.restore(0);
#endif
    assert(graph.position() == 3);

    // An invalid token after a valid token must be detected before advancing any state.
    const std::array<uint64_t, 2> invalid{proposals.front(), pack.vocab_size()};
    bool rejected = false;
    try {
        graph.step_chunk(invalid);
    } catch (const std::runtime_error& error) {
        rejected = std::string_view(error.what()) == "token ID outside Qwen4 vocabulary";
    }
    assert(rejected);
    graph.validate_cache_position();
    assert(graph.position() == 3);

    for (const auto ids : {std::span(proposals).first(3), std::span(proposals).last(1)}) {
        const auto residuals = graph.step_chunk(ids);
        assert(residuals.size() == ids.size());
        for (size_t i = 0; i < ids.size(); ++i)
            assert(residuals[i] == sequential.step(ids[i]));
        assert(graph.position() == sequential.position());
        graph.validate_cache_position();
    }
    // Decode must reuse the convolution history, the GDN state, the PLE state and
    // the QSA cache after restoring and committing the replacement chunks.
    for (auto id : {42, 17, 248044, 2229})
        assert(graph.step(id) == sequential.step(id));
    std::cout << "Feyd89 four layers: chunk 4 rollback, chunks 3+1, 4 decode residuals exact PASS\n";
}
