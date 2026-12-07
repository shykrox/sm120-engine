#pragma once

#include "../speculative/tree_verification.hpp"
#include <limits>
#include <map>
#include <utility>

namespace sm120 {
struct Qwen4Dflash2Tree {
    std::vector<int> linear;
    std::vector<speculative::ConditionalTreeNode> nodes;
    std::vector<speculative::TreeLayoutNode> layout;
};

// Draft conditionals depend on slot and immediate predecessor, not the other
// ancestors. This constructs metadata only; it does not verify or commit it.
template<class Draft, class Stop>
Qwen4Dflash2Tree qwen4_build_dflash2_tree(Draft& draft, uint64_t anchor, size_t position, Stop stop) {
    if (anchor>uint64_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument("invalid DFlash2 tree anchor");
    Qwen4Dflash2Tree result;
    if (!stop(anchor)) {
        result.linear=draft.propose(int(anchor),position);
        if (result.linear.size()!=7) throw std::runtime_error("DFlash2 tree requires seven draft slots");
        for (int id : result.linear) if (id<0) throw std::runtime_error("invalid DFlash2 draft token");
    }
    std::map<std::pair<size_t,int>,std::vector<speculative::TreeCandidate>> cache;
    result.nodes=speculative::conditional_tree(anchor,8,7,[&](const std::vector<uint64_t>& path) {
        if (stop(path.back())) return std::vector<speculative::TreeCandidate>{};
        if (path.back()>uint64_t(std::numeric_limits<int>::max()))
            throw std::invalid_argument("invalid DFlash2 tree predecessor");
        const auto key=std::pair{path.size()-1,int(path.back())};
        if (auto it=cache.find(key);it!=cache.end()) return it->second;
        std::vector<speculative::TreeCandidate> candidates;
        for (const auto& candidate:draft.conditional_candidates(key.first,key.second)) {
            if (candidate.token<0) throw std::runtime_error("invalid DFlash2 tree candidate");
            candidates.push_back({uint64_t(candidate.token),candidate.log_probability});
        }
        cache.emplace(key,candidates);
        return candidates;
    });
    result.layout=speculative::tree_layout(result.nodes,position);
    return result;
}
} // namespace sm120
