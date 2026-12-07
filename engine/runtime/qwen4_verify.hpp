#pragma once

#include <chrono>
#include <cstdlib>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace sm120 {

struct Qwen4GreedyVerification {
    size_t accepted = 0;
    bool stopped = false;
    bool used_prefix_snapshot = false;
    double prefix_snapshots_ms = 0, replay_ms = 0;
    std::optional<uint64_t> correction;
    // logits[i] predicts proposals[i]; next_logits predicts the token after the accepted prefix.
    std::vector<std::vector<float>> logits;
    std::vector<float> next_logits;
    double checkpoint_ms = 0, verification_ms = 0, rollback_ms = 0;
};

// The caller supplies logits for the prefix immediately preceding the proposals.
// A partial rejection restores a captured prefix where available; incompatible
// configurations restore the initial checkpoint and replay accepted IDs.
// The caller remains responsible for qualifying chunk/sequential numerical parity.
template<class Graph, class Project, class Greedy, class Stop>
Qwen4GreedyVerification qwen4_verify_greedy(Graph& graph, const std::vector<float>& prefix_logits,
                                             std::span<const uint64_t> proposals,
                                             Project project, Greedy greedy, Stop stop,
                                             typename Graph::Checkpoint* ancestor = nullptr) {
    using Clock = std::chrono::steady_clock;
    const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b-a).count(); };
    if (proposals.empty() || prefix_logits.empty()) throw std::invalid_argument("empty Qwen4 verification block");
    Qwen4GreedyVerification result;
    const auto start = Clock::now();
    auto saved = graph.checkpoint();
    const auto saved_at = Clock::now();
    result.checkpoint_ms = ms(start, saved_at);
    bool restored = false;
    const auto restore = [&](const auto& checkpoint) {
        if constexpr (requires { graph.restore_preserving_ancestor(checkpoint, *ancestor); }) {
            if (ancestor) { graph.restore_preserving_ancestor(checkpoint, *ancestor); return; }
        }
        graph.restore(checkpoint);
    };
    try {
        std::vector<typename Graph::Checkpoint> prefixes;
        bool capture_attempted = false;
        auto states = [&] {
            if constexpr (requires { graph.step_chunk_with_prefixes(proposals, prefixes); }) {
                if ((proposals.size() == 2 || proposals.size() == 4 || proposals.size() == 8) &&
                    !std::getenv("SM120_F021B_REPLAY")) {
                    capture_attempted = true;
                    return graph.step_chunk_with_prefixes(proposals, prefixes);
                }
            }
            return graph.step_chunk(proposals);
        }();
        if constexpr (requires { graph.prefix_capture_ms(); })
            if (capture_attempted) result.prefix_snapshots_ms = graph.prefix_capture_ms();
        if (states.size() != proposals.size()) throw std::runtime_error("invalid Qwen4 verification state count");
        std::vector<std::vector<float>> after;
        after.reserve(states.size());
        for (const auto& state : states) after.push_back(project(state));
        result.logits.reserve(proposals.size());
        result.logits.push_back(prefix_logits);
        for (size_t i = 1; i < proposals.size(); ++i) result.logits.push_back(after[i-1]);
        for (size_t i = 0; i < proposals.size(); ++i) {
            const uint64_t target = greedy(result.logits[i]);
            if (target != proposals[i]) { result.correction = target; break; }
            ++result.accepted;
            if (stop(target)) { result.stopped = true; break; }
        }
        result.next_logits = result.accepted ? after[result.accepted-1] : prefix_logits;
        const auto verified_at = Clock::now();
        result.verification_ms = ms(saved_at, verified_at);
        if (result.accepted < proposals.size()) {
            if (result.accepted && prefixes.size() == proposals.size() - 1) {
                restore(prefixes[result.accepted - 1]);
                restored = true;
                result.used_prefix_snapshot = true;
            } else if (!result.accepted) {
                restore(saved);
                restored = true;
            } else {
                restore(saved);
                restored = true;
                auto replay_saved = graph.checkpoint();
                const auto replay_start = Clock::now();
                try {
                    for (size_t i = 0; i < result.accepted; ++i) {
                        auto state = graph.step(proposals[i]);
                        if (i + 1 == result.accepted) result.next_logits = project(state);
                    }
                    result.replay_ms = ms(replay_start, Clock::now());
                    if (!result.stopped) result.correction = greedy(result.next_logits);
                } catch (...) {
                    graph.restore(replay_saved);
                    throw;
                }
            }
            result.rollback_ms = ms(verified_at, Clock::now());
        }
        return result;
    } catch (...) {
        if (!restored) restore(saved);
        throw;
    }
}

} // namespace sm120
