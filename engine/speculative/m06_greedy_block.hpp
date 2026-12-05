#pragma once

#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace sm120::speculative::m06 {

// Greedy target verification for a block of proposed token IDs. target_after[i]
// is argmax(logits after consuming proposal[i]); seed_prediction is the argmax
// already produced by the final committed context token.
struct GreedyBlockDecision {
    std::size_t accepted = 0;
    std::size_t committed = 0;
    int next_token = -1;
    bool stopped_on_eos = false;
    std::vector<int> emitted;
};

inline GreedyBlockDecision decide_greedy_block(std::span<const int> proposals,
                                               std::span<const int> target_after,
                                               int seed_prediction,
                                               int eos_token = -1,
                                               int additional_eos_token = -1) {
    if (proposals.empty() || proposals.size() != target_after.size() || seed_prediction < 0)
        throw std::invalid_argument("greedy block needs equal nonempty proposal and target spans");
    for (const int token : proposals)
        if (token < 0) throw std::invalid_argument("greedy block contains an invalid proposal");
    for (const int token : target_after)
        if (token < 0) throw std::invalid_argument("greedy block contains invalid target output");

    GreedyBlockDecision result;
    for (std::size_t i = 0; i < proposals.size(); ++i) {
        const int expected = i ? target_after[i - 1] : seed_prediction;
        if (proposals[i] != expected) {
            result.accepted = i;
            result.next_token = expected;
            break;
        }
    }
    if (result.next_token < 0) {
        result.accepted = proposals.size();
        result.next_token = target_after.back();
    }
    result.emitted.assign(proposals.begin(), proposals.begin() + result.accepted);
    result.emitted.push_back(result.next_token);
    result.committed = result.accepted;
    for (std::size_t i = 0; i < result.emitted.size(); ++i) {
        const int token = result.emitted[i];
        if (token != eos_token && token != additional_eos_token) continue;
        result.stopped_on_eos = true;
        result.emitted.resize(i + 1);
        if (i < result.accepted) result.committed = i + 1;
        break;
    }
    return result;
}

} // namespace sm120::speculative::m06
