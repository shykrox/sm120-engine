#include "../speculative/conditional_tree.hpp"
#include <cassert>
#include <cmath>
#include <stdexcept>
#include <vector>
using namespace sm120::speculative;
int main() {
    size_t calls=0;
    const auto count_scorer=[&](const auto&) { ++calls; return std::vector<TreeCandidate>{{7,-.1}}; };
    assert(conditional_tree(1,1,7,count_scorer).size()==1 && calls==0);
    assert(conditional_tree(1,2,7,count_scorer).size()==2 && calls==1);
    auto scorer = [](const std::vector<uint64_t>& path) {
        if (path.size()==1) return std::vector<TreeCandidate>{{10,-0.1},{20,-0.2}};
        if (path.size()==2 && path.back()==10) return std::vector<TreeCandidate>{{30,-0.9},{40,-1.0}};
        if (path.size()==2 && path.back()==20) return std::vector<TreeCandidate>{{50,-0.01},{60,-2.0}};
        return std::vector<TreeCandidate>{};
    };
    auto tree = conditional_tree(1,5,3,scorer);
    assert(tree.size()==5 && tree[0].token==1 && tree[0].parent==0);
    assert(tree[1].token==10 && tree[1].parent==0);
    assert(tree[2].token==20 && tree[2].parent==0);
    assert(tree[3].token==50 && tree[3].parent==2 && tree[3].depth==2);
    assert(std::abs(tree[3].score + .21)<1e-12);
    assert(tree[4].token==30 && tree[4].parent==1);
    bool bad=false;
    try { conditional_tree(1,3,2,[](auto const&) { return std::vector<TreeCandidate>{{2,0.1}}; }); }
    catch(const std::invalid_argument&) { bad=true; }
    assert(bad);
    for (size_t budget : {size_t(8),size_t(16),size_t(32)}) {
        auto binary = conditional_tree(1,budget,8,[](const auto& path) {
            return std::vector<TreeCandidate>{{uint64_t(path.size()*2),-.1},{uint64_t(path.size()*2+1),-.2}};
        });
        assert(binary.size()==budget);
        for (size_t i=1;i<binary.size();++i) {
            assert(binary[i].parent<i && binary[i].depth==binary[binary[i].parent].depth+1);
            assert(binary[i].score <= binary[binary[i].parent].score);
        }
    }
    bad=false;
    try { conditional_tree(1,3,2,[](auto const&) { return std::vector<TreeCandidate>{{2,-.1},{2,-.2}}; }); }
    catch(const std::invalid_argument&) { bad=true; }
    assert(bad);
}
