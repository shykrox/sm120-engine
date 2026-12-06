#include "../memory/state_transaction.hpp"
#include "../moe/qwen4_experts.hpp"
#include "../runtime/qwen4_block.hpp"

#include <array>
#include <cassert>
#include <iostream>

using sm120::PagedKV;
using sm120::Qwen4FirstBlock;
using sm120::Qwen4Weights;
using sm120::StateTransaction;

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: test-qwen4-transaction FEYD89_PACK\n";
        return 2;
    }
    Qwen4Weights pack(argv[1], Qwen4Weights::Tensor::embedding);
    sm120::Qwen4Experts experts(pack);
    constexpr std::array prefix{2229, 5631, 1725, 56485, 13};
    constexpr std::array proposals{1900, 5631, 1725, 56485};
    constexpr int next = 13;
    for (size_t accepted : {0, 2, 4}) {
        Qwen4FirstBlock speculative(pack), reference(pack);
        PagedKV cursor;
        cursor.configure(1, prefix.size() + proposals.size() + 1);
        // Layer zero uses GDN and has no KV. This cursor exercises the journal's
        // position contract without requiring a later QSA layer.
        const std::vector<float> marker{0};
        for (auto id : prefix) {
            speculative.step(id);
            reference.step(id);
            cursor.append(marker, marker);
        }
        StateTransaction journal({&cursor}, speculative.transaction_state(), proposals.size());
        for (size_t i = 0; i < proposals.size(); ++i) {
            speculative.step(proposals[i]);
            cursor.append(marker, marker);
            journal.checkpoint();
            if (i < accepted)
                reference.step(proposals[i]);
        }
        journal.restore(accepted);
        assert(cursor.size() == prefix.size() + accepted);
        const auto actual_state = speculative.transaction_state();
        const auto expected_state = reference.transaction_state();
        assert(actual_state.size() == expected_state.size());
        size_t bytes = 0;
        for (size_t i = 0; i < actual_state.size(); ++i) {
            assert(std::ranges::equal(actual_state[i], expected_state[i]));
            bytes += actual_state[i].size();
        }
        auto actual = speculative.step(next);
        auto expected = reference.step(next);
        assert(actual.gdn_convolution == expected.gdn_convolution);
        assert(actual.gdn_recurrent == expected.gdn_recurrent);
        assert(actual.attention_residual == expected.attention_residual);
        assert(actual.ffn_input == expected.ffn_input);
        const auto actual_moe = experts.forward(actual.ffn_input);
        const auto expected_moe = experts.forward(expected.ffn_input);
        assert(actual_moe.logits == expected_moe.logits);
        assert(actual_moe.expert_ids == expected_moe.expert_ids);
        speculative.combine(actual.attention_residual, actual.ffn_inject, actual_moe.output);
        reference.combine(expected.attention_residual, expected.ffn_inject, expected_moe.output);
        assert(actual.attention_residual == expected.attention_residual);
        std::cout << "accepted=" << accepted << " state_bytes=" << bytes
                  << " next convolution, recurrence, FFN input, routing and final residual PASS\n";
    }
}
