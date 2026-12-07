#include "../speculative/tree_verification.hpp"
#include "../runtime/qwen4_ddtree.hpp"
#include <cassert>
#include <limits>

using namespace sm120::speculative;
struct FakeDraft {
    struct Candidate { int token; double log_probability; };
    int calls=0,proposals=0;
    std::vector<int> propose(int,size_t) { ++proposals; return {10,11,12,13,14,15,16}; }
    std::vector<Candidate> conditional_candidates(size_t slot,int predecessor) {
        ++calls;
        return {{int(10+slot),std::log(.6)},{int(20+slot+predecessor),std::log(.4)}};
    }
};
int main() {
    std::vector<ConditionalTreeNode> n{{9,0,0,0},{10,0,1,-.1},{20,0,1,-.2},
                                        {21,2,2,-.3},{11,1,2,-.4}};
    const auto layout = tree_layout(n, 100);
    assert(layout.size()==5 && layout[3].position==102 && layout[3].slot==3);
    assert(layout[3].ancestors==((1u<<0)|(1u<<2)|(1u<<3)));
    assert(!(layout[3].ancestors & (1u<<1)) && !(layout[1].ancestors & (1u<<2)));
    auto block=tree_qsa_block(n,101,3,100,4);
    assert(block.size()==4 && block[0].prefix && block[0].index==100);
    assert(!block[1].prefix && block[1].index==0 && block[2].index==2 && block[3].index==3);
    auto sibling=tree_qsa_block(n,101,4,100,4);
    assert(sibling[2].index==1 && sibling[3].index==4);
    auto incomplete=tree_qsa_block(n,101,1,100,4);
    assert(incomplete.size()==3 && incomplete[2].index==1);
    auto stop=[](uint64_t id){return id==21;};
    auto x=select_tree_greedy(n, 9, std::vector<uint64_t>{20,11,21,5,6}, stop);
    assert((x.path==std::vector<size_t>{0,2,3}) && x.stopped && !x.correction);
    x=select_tree_greedy(n, 9, std::vector<uint64_t>{10,77,21,5,6}, stop);
    assert((x.path==std::vector<size_t>{0,1}) && x.correction==77 && !x.stopped);
    x=select_tree_greedy(n, 42, std::vector<uint64_t>{20,11,21,5,6}, stop);
    assert(x.path.empty() && x.correction==42);
    auto bad=n; bad[3].parent=4;
    bool rejected=false; try { (void)tree_layout(bad,0); } catch(const std::invalid_argument&) { rejected=true; }
    assert(rejected);
    std::vector<ConditionalTreeNode> wide{{1,0,0,0}};
    for (size_t i=1;i<32;++i) wide.push_back({i+1,0,1,-std::log(31.0)});
    const auto wide_layout=tree_layout(wide,0);
    assert(wide_layout[31].ancestors==((uint32_t(1)<<31)|1u));
    std::vector<ConditionalTreeNode> chain{{100,0,0,0}};
    for (size_t i=1;i<8;++i) chain.push_back({100+i,i-1,i,-double(i)});
    const std::vector<uint64_t> chain_prediction{101,102,103,104,105,106,107,108};
    const auto full=select_tree_greedy(chain,100,chain_prediction,[](uint64_t){return false;});
    assert(full.path.size()==8 && !full.correction && !full.stopped);
    auto shared=n; shared[4].token=21;
    assert(tree_layout(shared,0).size()==5); // same token under distinct parents
    bad=n; bad[2].token=10;
    rejected=false; try { (void)tree_layout(bad,0); } catch(const std::invalid_argument&) { rejected=true; }
    assert(rejected);
    rejected=false; try { (void)tree_layout(n,std::numeric_limits<size_t>::max()); }
    catch(const std::overflow_error&) { rejected=true; }
    assert(rejected);
    FakeDraft draft;
    const auto built=sm120::qwen4_build_dflash2_tree(draft,9,100,[](uint64_t t){return t==12;});
    assert(built.nodes.size()==8 && built.linear.size()==7 && built.layout.size()==8);
    for (size_t i=1;i<built.nodes.size();++i)
        assert(built.nodes[built.nodes[i].parent].token!=12);
    const int before=draft.proposals;
    const auto terminal=sm120::qwen4_build_dflash2_tree(draft,12,100,[](uint64_t t){return t==12;});
    assert(terminal.nodes.size()==1 && terminal.linear.empty() && draft.proposals==before);
}
