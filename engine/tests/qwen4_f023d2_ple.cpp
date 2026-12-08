#include "../runtime/qwen4_ple.hpp"
#include <array>
#include <cstring>
#include <iostream>
#include <limits>

using namespace sm120;
static void require(bool v,const char* why){if(!v)throw std::runtime_error(why);}
static auto snapshot(Qwen4Ple& ple){std::vector<std::vector<std::byte>> x;for(auto s:ple.transaction_state())x.emplace_back(s.begin(),s.end());return x;}
static void restore(Qwen4Ple& ple,const std::vector<std::vector<std::byte>>& state){auto r=ple.transaction_state();for(size_t i=0;i<r.size();++i)std::ranges::copy(state[i],r[i].begin());}
int main(int argc,char** argv) try {
    if(argc!=2)throw std::invalid_argument("expected PACK");
    Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding); Qwen4Ple ple(pack);
    const size_t width=pack.hidden_size()*pack.configuration().at("hc_count").integer();
    const std::array<int,8> parents{-1,0,0,1,2,3,4,0};
    const std::array<uint64_t,8> ids{2229,5631,1725,pack.configuration().at("eos_token_id").integer(),13,1900,271,13682};
    std::vector<float> rows(width*ids.size()); for(size_t i=0;i<rows.size();++i)rows[i]=float(int(i%53)-26)/128.f;
    auto initial=snapshot(ple); std::vector<std::vector<std::vector<std::byte>>> expected;
    std::vector<float> output(rows.size()); std::vector<Qwen4Ple::Trace> traces(ids.size());
    for(size_t i=0;i<ids.size();++i){restore(ple,parents[i]<0?initial:expected[parents[i]]); auto row=std::span(output).subspan(i*width,width); std::ranges::copy(std::span(rows).subspan(i*width,width),row.begin()); ple.apply(ids[i],row,&traces[i]); expected.push_back(snapshot(ple));}
    restore(ple,initial);
    auto tree=ple.forward_tree(parents,ids,rows);
    require(snapshot(ple)==initial,"tree modified common prefix");
    require(tree.output.size()==output.size() && std::memcmp(tree.output.data(),output.data(),output.size()*sizeof(float))==0,"branch residual differs bitwise");
    for(size_t i=0;i<ids.size();++i) require(tree.traces[i].rows==traces[i].rows,"branch ngram rows differ");
    for(size_t node=0;node<ids.size();++node) {
        restore(ple,initial); auto trial=ple.forward_tree(parents,ids,rows);
        ple.commit_tree(trial,node); require(snapshot(ple)==expected[node],"committed state differs");
        auto next=std::vector<float>(rows.begin(),rows.begin()+width); Qwen4Ple::Trace actual;
        ple.apply(ids[0],next,&actual); auto next_state=snapshot(ple);
        restore(ple,expected[node]); auto reference=std::vector<float>(rows.begin(),rows.begin()+width); Qwen4Ple::Trace target;
        ple.apply(ids[0],reference,&target);
        require(std::memcmp(next.data(),reference.data(),width*sizeof(float))==0 && actual.rows==target.rows && next_state==snapshot(ple),"continuation differs");
    }
    bool stale=false;try{ple.commit_tree(tree,1);}catch(const std::invalid_argument&){stale=true;}require(stale,"stale tree committed");
    auto before=snapshot(ple); auto invalid_ids=ids; invalid_ids[4]=std::numeric_limits<uint64_t>::max();
    bool rejected=false;try{(void)ple.forward_tree(parents,invalid_ids,rows);}catch(const std::runtime_error&){rejected=true;}
    require(rejected && snapshot(ple)==before,"invalid node changed the prefix");
    auto badparents=parents;badparents[3]=3;rejected=false;try{(void)ple.forward_tree(badparents,ids,rows);}catch(const std::invalid_argument&){rejected=true;}
    require(rejected && snapshot(ple)==before,"invalid parent changed the prefix");
    std::cout<<"F023D2_PLE_REAL siblings=8 direct_commits=8 eos=1 bitwise=1 PASS\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
