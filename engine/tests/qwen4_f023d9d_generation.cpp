#include "../runtime/qwen4_inference.hpp"
#include "../runtime/qwen4_ddtree_generation.hpp"
#include "../backends/qwen4_dflash2_cuda.hpp"
#include "../speculative/dflash2_config.hpp"
#include "../speculative/conditional_tree.hpp"
#include <array>
#include <bit>
#include <chrono>
#include <iostream>
using namespace sm120;
struct DraftTap final : Qwen4AttentionTap {
    Qwen4CudaDflash2& draft;
    explicit DraftTap(Qwen4CudaDflash2& d):draft(d) {}
    bool wants(size_t l) const override { return l==20 || l==24 || l==28 || l==32 || l==36; }
    void capture(size_t position,size_t layer,Qwen4DeviceActivation x) override { draft.capture(layer,position,x); }
};
static bool equal_bits(const std::vector<float>& a,const std::vector<float>& b) {
    if(a.size()!=b.size()) return false;
    for(size_t i=0;i<a.size();++i) if(std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i])) return false;
    return true;
}
int main(int argc,char** argv) {
    if(argc<4 || argc>6) return 2;
    try {
        const size_t prefix=argc>=5?std::stoull(argv[4]):1; const bool reverse=argc==6 && std::string_view(argv[5])=="--reverse"; constexpr size_t count=128;
        if(!prefix || prefix>8192) throw std::invalid_argument("invalid prefix");
        Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);
        auto config=detail::parse(detail::read_text(argv[3]));
        auto dc=speculative::DFlash2Config::read_qwen4(config,2048,248320,40);
        Model model(argv[2],45359300608ULL,790326352ULL,config);
        std::array<std::vector<size_t>,2> placement; for(size_t i=0;i<40;++i) placement[i%2].push_back(i);
        Qwen4CudaExperts rank0(pack,0,placement[0],true),rank1(pack,1,placement[1],true);
        Qwen4CpuGraph graph(pack,40,&rank0,&rank1,true,true,true,true);
        graph.use_cuda_recurrence_tp2(true); graph.use_cuda_hc_tp2(true);
        graph.use_cuda_device_route(true,true); graph.use_cuda_residuals(); graph.use_cuda_gdn_device();
        graph.use_cuda_qsa_tp2(128+count+16,true);
        Qwen4Head head(pack); Qwen4TokenPolicy policy(pack);
        auto rows=head.projection().rows;
        Qwen4CudaHead left(head,0,0,rows/2),right(head,1,rows/2,rows-rows/2);
        auto project=[&](const std::vector<float>& residual) { auto x=head.collapse(residual); auto a=left.project(x), b=right.project(x);a.insert(a.end(),b.begin(),b.end());return a; };
        auto greedy=[&](const std::vector<float>& logits) {return uint64_t(policy.greedy(logits));};
        left.set_public_ids(policy.public_ids);right.set_public_ids(policy.public_ids);right.enable_resident(left);
        struct Value {std::vector<float> full;std::optional<uint64_t> best;operator std::vector<float>() const {if(full.empty())throw std::logic_error("diagnostic logits unavailable");return full;}};
        struct ResidentHead {decltype(project)& fn;Qwen4CudaHead& owner;Qwen4CudaHead& peer;Qwen4TokenPolicy& policy;size_t batches=0, full_calls=0, single_calls=0;
          Value forward(const std::vector<float>& x){++full_calls;return {fn(x),std::nullopt};}
          Value from_full(const std::vector<float>& x){return {x,std::nullopt};}
          uint64_t greedy_full(const std::vector<float>& x){return uint64_t(policy.greedy(x));}
          Value from_prediction(uint64_t id){return {{},id};}
          bool resident_tree_enabled() const {return std::getenv("SM120_F023D9D_RESIDENT_HEAD") != nullptr;}
          auto resident_tree_batch(Qwen4DeviceActivation x,size_t n,bool diagnostic){++batches;return owner.evaluate_resident_batch(x,n,peer,!diagnostic);}
          Value resident_single(Qwen4DeviceActivation x){++single_calls;auto v=owner.evaluate_resident_batch(x,1,peer,true);if(v.size()!=1||!v[0].best)throw std::runtime_error("missing compact prediction");return {{},v[0].best->id};}
        } resident_head{project,right,left,policy};
        auto choose=[&](const Value& x){return x.best ? *x.best : uint64_t(policy.greedy(x.full));};
        auto stop=[&](uint64_t id) {return std::ranges::find(policy.stop_ids,id)!=policy.stop_ids.end();};
        std::vector<uint64_t> input; switch(prefix) {case 1: input={7734,264,12654,709,421,78161,1330,10300,11140,321,10033,1141,22373,13}; break;case 2: input={9419,0,23870,728,883,449,6821,11991,17789,303,4145,3992,13}; break;case 3: input={32,5257,33060,220,16,17,15,12754,303,1330,3979,11,1179,220,24,15,12754,303,799,6258,13,79091,1141,5289,4478,13}; break;case 4: input={5423,264,4566,1576,440,2250,6265,11,1754,8222,264,2192,11,3049,11,321,1007,13}; break;default: throw std::invalid_argument("unknown prompt");} std::vector<uint64_t> expected; std::vector<std::vector<float>> expected_logits;
        Qwen4CudaDflash2 draft(pack,model,dc,left,right,128+count+16,0);
        DraftTap tap(draft); auto root=graph.checkpoint();
        graph.set_attention_tap(&tap);
        (void)qwen4_generate_ddtree(graph,draft,input,8,resident_head,choose,stop);
        graph.restore_benchmark_prefix(root); draft.rewind(0); graph.set_attention_tap(nullptr);
        double greedy_ms=0; std::vector<float> logits; Qwen4TreeGeneration out; std::vector<uint16_t> expected_draft_cache;
        std::optional<Qwen4CpuGraph::Checkpoint> expected_state, actual_state;
#ifdef SM120_F019_CACHE_TRACE
        std::vector<std::vector<unsigned char>> expected_qsa, actual_qsa;
#endif
        auto baseline=[&] {
            graph.set_attention_tap(&tap); std::vector<float> wide;
            for(auto id:input) wide=graph.step(id);
            logits=project(wide); auto t0=std::chrono::steady_clock::now();
            for(size_t i=0;i<count;++i) {auto id=greedy(logits);expected.push_back(id);expected_logits.push_back(logits);wide=graph.step(id);logits=project(wide);if(stop(id)) break;}
            greedy_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
            draft.synchronize_prefix(graph.position());
            (void)draft.propose(int(greedy(logits)),graph.position());
            expected_draft_cache=draft.prefix_cache(graph.position());
            draft.rewind(0);
            expected_state.emplace(graph.checkpoint());
#ifdef SM120_F019_CACHE_TRACE
            expected_qsa=graph.read_valid_qsa_caches();
#endif
        };
        auto speculative=[&] {
            graph.set_attention_tap(&tap);
            out=qwen4_generate_ddtree(graph,draft,input,count,resident_head,choose,stop,std::getenv("SM120_F023D9D_DIAGNOSTIC") != nullptr);
            actual_state.emplace(graph.checkpoint());
#ifdef SM120_F019_CACHE_TRACE
            actual_qsa=graph.read_valid_qsa_caches();
#endif
        };
        if(reverse) throw std::invalid_argument("draft-cache comparison requires greedy-first order");
        baseline();
        graph.restore_benchmark_prefix(root);
        speculative();
        if(out.ids!=expected || (resident_head.resident_tree_enabled() && (!resident_head.batches || !resident_head.single_calls || (!std::getenv("SM120_F023D9D_DIAGNOSTIC") && resident_head.full_calls)))) throw std::runtime_error("DFlash generation differs from greedy");
        if(std::getenv("SM120_F023D9D_DIAGNOSTIC")) {if(out.emitted_logits.size()!=expected_logits.size())throw std::runtime_error("diagnostic count differs");for(size_t i=0;i<expected_logits.size();++i) if(!equal_bits(out.emitted_logits[i],expected_logits[i]))throw std::runtime_error("diagnostic logits differ");} else if(!out.emitted_logits.empty())throw std::runtime_error("unexpected full logits");
        if(!actual_state->bitwise_equivalent(*expected_state)) throw std::runtime_error("DFlash target state differs from greedy");
#ifdef SM120_F019_CACHE_TRACE
        if(actual_qsa!=expected_qsa) throw std::runtime_error("DFlash target QSA differs from greedy");
#endif
        if(!out.cycles) throw std::runtime_error("DFlash did not run a real speculative cycle");
        const int next_anchor=int(greedy(logits));
        const auto next_proposals=draft.propose(next_anchor,graph.position());
        if(draft.prefix_cache(graph.position())!=expected_draft_cache)throw std::runtime_error("draft conditioned cache differs from sequential taps");
        int previous=next_anchor;
        for(size_t slot=0;slot<7;++slot) {
            auto candidates=draft.conditional_candidates(slot,previous);
            double sum=0; for(auto candidate:candidates) sum+=std::exp(candidate.log_probability);
            if(std::abs(sum-1)>1e-10) throw std::runtime_error("conditional probabilities are not normalized");
            auto best=std::max_element(candidates.begin(),candidates.end(),[](auto a,auto b){return a.log_probability<b.log_probability;});
            if(best==candidates.end() || best->token!=next_proposals[slot]) throw std::runtime_error("conditional score disagrees with draft path");
            previous=best->token;
        }
        auto tree=speculative::conditional_tree(uint64_t(next_anchor),16,7,[&](const std::vector<uint64_t>& path) {
            auto source=draft.conditional_candidates(path.size()-1,int(path.back()));
            std::vector<speculative::TreeCandidate> result;
            for(auto candidate:source) result.push_back({uint64_t(candidate.token),candidate.log_probability});
            return result;
        });
        if(tree.size()!=16 || tree[1].token!=uint64_t(next_proposals[0])) throw std::runtime_error("actual DFlash scores did not build DDTree");
        std::cout << "F023D9D_WARM generation order=" << (reverse?"mtp-first":"greedy-first") << " prefix=" << prefix << " ids=";for(auto id:out.ids) std::cout << id << ',';
        std::cout << " nonlinear_cycles=" << out.nonlinear_cycles << " cycles=" << out.cycles << " proposed=" << out.proposed << " accepted=" << out.accepted
                  << " draft_ms=" << out.draft_ms << " tree_ms=" << out.tree_ms
                  << " verify_ms=" << out.forward_ms << " transaction_ms=" << out.commit_ms
                  << " maintenance_ms=" << out.maintenance_ms << " decode_ms=" << out.decode_ms << " greedy_ms=" << greedy_ms
                  << " logits=" << out.emitted_logits.size() << " conditional_tree_nodes=" << tree.size() << " PASS\n";
    } catch(const std::exception& e){std::cerr << e.what() << '\n';return 1;}
}
