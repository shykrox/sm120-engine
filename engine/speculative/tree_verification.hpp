#pragma once

#include "conditional_tree.hpp"
#include <limits>
#include <optional>
#include <span>

namespace sm120::speculative {

// Node identity is a physical suffix slot; position is its logical RoPE/QSA
// position. A mask includes the node itself and precisely its ancestors.
struct TreeLayoutNode { size_t slot, position; uint32_t ancestors; };
struct TreeQsaSource { bool prefix; size_t index; };

inline std::vector<TreeLayoutNode> tree_layout(std::span<const ConditionalTreeNode> nodes, size_t prefix) {
    if (nodes.empty() || nodes.size()>32 || nodes[0].parent!=0 || nodes[0].depth!=0 || nodes[0].score!=0)
        throw std::invalid_argument("invalid speculative tree root or budget");
    std::vector<TreeLayoutNode> layout; layout.reserve(nodes.size());
    for (size_t i=0;i<nodes.size();++i) {
        const auto& node=nodes[i];
        if (!std::isfinite(node.score) || node.depth>7 ||
            (i && (node.parent>=i || node.depth!=nodes[node.parent].depth+1 ||
                   node.score>nodes[node.parent].score)))
            throw std::invalid_argument("invalid speculative tree topology");
        if (node.depth>std::numeric_limits<size_t>::max()-prefix)
            throw std::overflow_error("speculative tree position overflow");
        for (size_t j=1;j<i;++j)
            if (nodes[j].parent==node.parent && nodes[j].token==node.token)
                throw std::invalid_argument("duplicate speculative sibling token");
        const uint32_t ancestor = i ? layout[node.parent].ancestors : 0;
        layout.push_back({i,prefix+node.depth,ancestor | (uint32_t(1)<<i)});
    }
    return layout;
}

// Resolve a logical block to shared-prefix offsets or branch-local node slots.
// This only describes the sources; QSA pooling/attention must still consume it.
inline std::vector<TreeQsaSource> tree_qsa_block(std::span<const ConditionalTreeNode> nodes,
                                                size_t prefix, size_t node, size_t block_begin,
                                                size_t block_size) {
    auto layout=tree_layout(nodes,prefix);
    if (node>=nodes.size() || !block_size || block_begin%block_size || block_begin>layout[node].position)
        throw std::invalid_argument("invalid speculative QSA block");
    const size_t visible=layout[node].position;
    std::vector<TreeQsaSource> sources;
    for (size_t offset=0;offset<block_size && offset<=visible-block_begin;++offset) {
        const size_t position=block_begin+offset;
        if (position<prefix) { sources.push_back({true,position}); continue; }
        const size_t depth=position-prefix;
        size_t cursor=node;
        while (nodes[cursor].depth>depth) cursor=nodes[cursor].parent;
        if (nodes[cursor].depth!=depth) throw std::logic_error("missing QSA ancestor");
        sources.push_back({false,cursor});
    }
    return sources;
}

struct TreeGreedySelection {
    std::vector<size_t> path;
    std::optional<uint64_t> correction;
    bool stopped=false; // only an accepted node; caller emits/checks an EOS correction
};

// predictions[i] is the greedy target token *after* node i. The caller is
// responsible for executing the model and producing these predictions.
template<class Stop>
TreeGreedySelection select_tree_greedy(std::span<const ConditionalTreeNode> nodes,
                                       uint64_t prefix_prediction,
                                       std::span<const uint64_t> predictions, Stop stop) {
    (void)tree_layout(nodes,0);
    if (predictions.size()!=nodes.size()) throw std::invalid_argument("invalid tree predictions");
    TreeGreedySelection result;
    if (prefix_prediction!=nodes[0].token) { result.correction=prefix_prediction; return result; }
    size_t cursor=0;
    for (;;) {
        result.path.push_back(cursor);
        if (stop(nodes[cursor].token)) { result.stopped=true; return result; }
        // The F023C3 commit window contains the anchor and at most seven
        // proposals. Do not emit a ninth token as a correction in this cycle.
        if (result.path.size()==8) return result;
        const uint64_t target=predictions[cursor];
        size_t child=nodes.size();
        for (size_t i=1;i<nodes.size();++i)
            if (nodes[i].parent==cursor && nodes[i].token==target) { child=i; break; }
        if (child==nodes.size()) { result.correction=target; return result; }
        cursor=child;
    }
}
} // namespace sm120::speculative
