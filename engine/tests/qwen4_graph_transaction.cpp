#include "../memory/state_transaction.hpp"
#include "../runtime/qwen4_inference.hpp"

#include <cassert>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: test-qwen4-graph-transaction FEYD89_PACK\n";
        return 2;
    }
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    constexpr std::array prefix{2229, 5631, 1725};
    constexpr std::array proposals{56485, 13, 1900, 5631};
    for (size_t accepted : {0, 1, 4}) {
        sm120::Qwen4CpuGraph graph(pack, 4), reference(pack, 4);
        for (auto id : prefix) {
            graph.step(id);
            reference.step(id);
        }
        sm120::StateTransaction journal(sm120::StateTransaction::Cache(graph),
                                         graph.transaction_state(), proposals.size());
        for (size_t index = 0; index < proposals.size(); ++index) {
            graph.step(proposals[index]);
            journal.checkpoint();
            if (index < accepted)
                reference.step(proposals[index]);
        }
        journal.restore(accepted);
        graph.validate_cache_position();
        assert(graph.position() == reference.position());
        const auto actual_state = graph.transaction_state();
        const auto expected_state = reference.transaction_state();
        size_t bytes = 0;
        assert(actual_state.size() == expected_state.size());
        for (size_t i = 0; i < actual_state.size(); ++i) {
            assert(std::ranges::equal(actual_state[i], expected_state[i]));
            bytes += actual_state[i].size();
        }
        // Check a divergent continuation through a pooled QSA block boundary.
        for (auto id : {42, 17, 248044, 2229})
            assert(graph.step(id) == reference.step(id));

        const auto base = graph.position();
        sm120::StateTransaction interrupted(sm120::StateTransaction::Cache(graph),
                                             graph.transaction_state(), 1);
        try {
            graph.step(42, [](size_t layer, const auto&, const auto&, const auto&) {
                if (layer == 3)
                    throw std::runtime_error("interrupted graph");
            });
            assert(false);
        } catch (const std::runtime_error& error) {
            assert(std::string_view(error.what()) == "interrupted graph");
        }
        interrupted.restore(0);
        graph.validate_cache_position();
        assert(graph.position() == base);
        assert(graph.step(17) == reference.step(17));
        std::cout << "accepted=" << accepted << " mutable_bytes=" << bytes
                  << " and interrupted step: GDN, PLE, QSA continuation PASS\n";
    }
}
