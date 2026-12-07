#pragma once
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <unordered_set>
#include <vector>
#include <algorithm>

namespace sm120::speculative {
struct TreeCandidate { uint64_t token; double log_probability; };
struct ConditionalTreeNode { uint64_t token; size_t parent, depth; double score; };

// Best-first prefix tree. The score callback receives the actual ancestor path,
// including the anchor; this is essential for a predecessor-conditioned draft.
// The budget includes the anchor. Scores must be normalized log-probabilities,
// hence extensions cannot improve a prefix score. This is a builder only: it
// does not claim to verify a tree or maintain any model state.
template<class Score>
std::vector<ConditionalTreeNode> conditional_tree(uint64_t anchor, size_t budget,
                                                  size_t max_depth, Score score) {
    if (!budget || budget > 32 || !max_depth || max_depth > 32)
        throw std::invalid_argument("invalid conditional tree geometry");
    struct Pending { uint64_t token; size_t parent, depth, order; double score; };
    struct Compare { bool operator()(const Pending& a, const Pending& b) const {
        return a.score == b.score ? a.order > b.order : a.score < b.score;
    }};
    std::priority_queue<Pending,std::vector<Pending>,Compare> queue;
    std::vector<ConditionalTreeNode> nodes{{anchor,0,0,0}};
    size_t order=0;
    auto expand = [&](size_t parent) {
        if (nodes[parent].depth >= max_depth) return;
        std::vector<uint64_t> path;
        for (size_t cursor=parent;;cursor=nodes[cursor].parent) {
            path.push_back(nodes[cursor].token);
            if (!cursor) break;
        }
        std::reverse(path.begin(),path.end());
        std::unordered_set<uint64_t> seen;
        for (auto candidate : score(path)) {
            if (!std::isfinite(candidate.log_probability) || candidate.log_probability > 0 ||
                !seen.insert(candidate.token).second)
                throw std::invalid_argument("invalid conditional tree candidate");
            const double value=nodes[parent].score+candidate.log_probability;
            if (!std::isfinite(value)) throw std::invalid_argument("invalid conditional tree score");
            queue.push({candidate.token,parent,nodes[parent].depth+1,order++,value});
        }
    };
    if (budget>1) expand(0);
    while (nodes.size()<budget && !queue.empty()) {
        const auto candidate=queue.top(); queue.pop();
        nodes.push_back({candidate.token,candidate.parent,candidate.depth,candidate.score});
        if (nodes.size()<budget) expand(nodes.size()-1);
    }
    return nodes;
}
} // namespace sm120::speculative
