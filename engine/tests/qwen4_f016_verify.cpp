#include "../runtime/qwen4_verify.hpp"
#include <cassert>
#include <stdexcept>
#include <vector>

struct FakeGraph {
    size_t cursor = 0;
    size_t revision = 0;
    struct Checkpoint { size_t cursor, revision; };
    Checkpoint checkpoint() const { return {cursor, revision}; }
    void restore(const Checkpoint& saved) {
        if (saved.revision != revision) throw std::invalid_argument("stale Qwen4 checkpoint");
        cursor = saved.cursor;
        ++revision;
    }
    void restore_preserving_ancestor(const Checkpoint& saved, Checkpoint& ancestor) {
        if (ancestor.revision != revision || ancestor.cursor > saved.cursor)
            throw std::invalid_argument("invalid enclosing Qwen4 transaction");
        restore(saved);
        ancestor.revision = revision;
    }
    std::vector<std::vector<float>> step_chunk(std::span<const uint64_t> ids) {
        std::vector<std::vector<float>> out;
        for (auto id : ids) out.push_back(step(id));
        return out;
    }
    std::vector<float> step(uint64_t id) { ++cursor; return {float(id)}; }
};
struct PrefixGraph : FakeGraph {
    size_t replay_steps = 0;
    bool saturated = false;
    std::vector<std::vector<float>> step_chunk_with_prefixes(std::span<const uint64_t> ids, std::vector<Checkpoint>& snapshots) {
        std::vector<std::vector<float>> out;
        for (size_t i = 0; i < ids.size(); ++i) {
            out.push_back(FakeGraph::step(ids[i]));
            if (!saturated && i + 1 < ids.size()) snapshots.push_back(checkpoint());
        }
        return out;
    }
    std::vector<float> step(uint64_t id) { ++replay_steps; return FakeGraph::step(id); }
};
int main() {
    const auto project = [](const std::vector<float>& x) { return std::vector<float>{x[0] + 1}; };
    const auto greedy = [](const std::vector<float>& x) { return uint64_t(x.at(0)); };
    const auto eos = [](uint64_t id) { return id == 3; };
    for (const auto& test : std::vector<std::vector<uint64_t>>{{1,2},{1,9},{9,2},{1,2,3,4}}) {
        FakeGraph graph;
        const auto result = sm120::qwen4_verify_greedy(graph, std::vector<float>{1}, test, project, greedy, eos);
        const size_t expected = test[0] == 9 ? 0 : test[1] == 9 ? 1 : test.size() == 4 ? 3 : 2;
        assert(result.accepted == expected && graph.cursor == expected);
        assert(result.logits.size() == test.size());
        assert(result.stopped == (test.size() == 4));
        if (!result.stopped && result.accepted != test.size()) assert(result.correction == expected + 1);
    }
    for (bool saturated : {false, true}) {
        PrefixGraph graph; graph.saturated = saturated;
        const auto result = sm120::qwen4_verify_greedy(graph, std::vector<float>{1},
            std::vector<uint64_t>{1,2,9,4}, project, greedy, [](uint64_t){return false;});
        assert(result.accepted == 2 && graph.cursor == 2);
        assert(result.used_prefix_snapshot == !saturated);
        assert(graph.replay_steps == (saturated ? 2 : 0));
    }
    FakeGraph graph;
    bool caught = false;
    try {
        const auto broken = [](const std::vector<float>&) -> std::vector<float> { throw std::runtime_error("head error"); };
        sm120::qwen4_verify_greedy(graph, std::vector<float>{1}, std::vector<uint64_t>{1,2}, broken, greedy, eos);
    } catch (const std::runtime_error&) { caught = true; }
    assert(caught && graph.cursor == 0);

    struct ReplayHeadError {};
    auto ancestor = graph.checkpoint();
    graph.step(0);
    caught = false;
    const auto fail_during_replay = [&](const std::vector<float>& residual) {
        if (graph.cursor == 2) throw ReplayHeadError{};
        return project(residual);
    };
    try {
        sm120::qwen4_verify_greedy(graph, std::vector<float>{1}, std::vector<uint64_t>{1,9},
                                   fail_during_replay, greedy, eos, &ancestor);
    } catch (const ReplayHeadError&) { caught = true; }
    assert(caught && graph.cursor == 1);
    graph.restore(ancestor);
    assert(graph.cursor == 0);
}
