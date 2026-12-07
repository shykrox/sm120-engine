#include "../runtime/qwen4_inference.hpp"
#include "../runtime/qwen4_dflash2_generation.hpp"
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
struct TargetProjector {
    const Qwen4Head& head;
    Qwen4CudaHead& left;
    Qwen4CudaHead& right;
    size_t& resident_batches;

    std::vector<float> operator()(const std::vector<float>& residual) const {
        const auto activation = head.collapse(residual);
        auto logits = left.project(activation);
        const auto tail = right.project(activation);
        logits.insert(logits.end(), tail.begin(), tail.end());
        return logits;
    }
#ifdef SM120_F019C_DEVICE_CHAIN
    bool resident_enabled() const { return true; }
    std::vector<std::vector<float>> resident_batch(Qwen4DeviceActivation view, size_t count) const {
        auto projected = right.evaluate_resident_batch(view, count, left, false);
        std::vector<std::vector<float>> logits;
        logits.reserve(projected.size());
        for (auto& row : projected) logits.push_back(std::move(row.logits));
        ++resident_batches;
        return logits;
    }
#endif
};
static bool equal_bits(const std::vector<float>& a,const std::vector<float>& b) {
    if(a.size()!=b.size()) return false;
    for(size_t i=0;i<a.size();++i) if(std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i])) return false;
    return true;
}
int main(int argc,char** argv) {
    if(argc<4 || argc>6) return 2;
    try {
        const size_t prefix=argc>=5?std::stoull(argv[4]):1; const bool reverse=argc==6 && std::string_view(argv[5])=="--reverse"; constexpr size_t count=16;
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
        graph.use_cuda_qsa_tp2(prefix+count+16,true);
        Qwen4Head head(pack); Qwen4TokenPolicy policy(pack);
        auto rows=head.projection().rows;
        Qwen4CudaHead left(head,0,0,rows/2),right(head,1,rows/2,rows-rows/2);
#ifdef SM120_F019C_DEVICE_CHAIN
        right.enable_resident(left);
#endif
        size_t resident_batches = 0;
        const TargetProjector project{head, left, right, resident_batches};
        auto greedy=[&](const std::vector<float>& logits) {return uint64_t(policy.greedy(logits));};
        auto stop=[&](uint64_t id) {return std::ranges::find(policy.stop_ids,id)!=policy.stop_ids.end();};
        std::vector<uint64_t> input(prefix,78768), expected; std::vector<std::vector<float>> expected_logits;
        Qwen4CudaDflash2 draft(pack,model,dc,left,right,prefix+count+16,0);
        DraftTap tap(draft); auto root=graph.checkpoint();
        graph.set_attention_tap(&tap); (void)graph.step(input.front()); (void)draft.propose(11,graph.position());
        graph.restore_preserving_ancestor(root,root); draft.rewind(0); graph.set_attention_tap(nullptr);
        double greedy_ms=0; std::vector<float> logits; Qwen4Dflash2Generation out;
        std::optional<Qwen4CpuGraph::Checkpoint> expected_state, actual_state;
        std::vector<float> expected_continuation, actual_continuation;
#ifdef SM120_F019_CACHE_TRACE
        std::vector<std::vector<unsigned char>> expected_qsa, actual_qsa;
#endif
        const auto continuation = [&](const Qwen4CpuGraph::Checkpoint& state) {
            graph.set_attention_tap(nullptr);
            auto residual = graph.step(42);
            graph.restore(state);
            return residual;
        };
        auto baseline=[&] {
            graph.set_attention_tap(nullptr); std::vector<float> wide;
            for(auto id:input) wide=graph.step(id);
            logits=project(wide); auto t0=std::chrono::steady_clock::now();
            for(size_t i=0;i<count;++i) {auto id=greedy(logits);expected.push_back(id);expected_logits.push_back(logits);wide=graph.step(id);logits=project(wide);if(stop(id)) break;}
            greedy_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t0).count();
            expected_state.emplace(graph.checkpoint());
#ifdef SM120_F019_CACHE_TRACE
            expected_qsa=graph.read_valid_qsa_caches();
#endif
            expected_continuation = continuation(*expected_state);
        };
        auto speculative=[&] {
            graph.set_attention_tap(&tap);
            out=qwen4_generate_dflash2(graph,draft,input,count,project,greedy,stop,true);
            actual_state.emplace(graph.checkpoint());
#ifdef SM120_F019_CACHE_TRACE
            actual_qsa=graph.read_valid_qsa_caches();
#endif
            actual_continuation = continuation(*actual_state);
        };
        if(reverse) speculative(); else baseline();
        graph.restore_benchmark_prefix(root);
        if(reverse) baseline(); else speculative();
        if(out.ids!=expected || out.emitted_logits.size()!=expected_logits.size()) throw std::runtime_error("DFlash generated IDs differ from greedy");
        for(size_t i=0;i<expected_logits.size();++i) if(!equal_bits(out.emitted_logits[i],expected_logits[i])) throw std::runtime_error("DFlash emitted logits differ from greedy");
        if(!actual_state->bitwise_equivalent(*expected_state)) throw std::runtime_error("DFlash target state differs from greedy");
        if(!equal_bits(actual_continuation, expected_continuation)) throw std::runtime_error("DFlash continuation residual differs from greedy");
#ifdef SM120_F019_CACHE_TRACE
        if(actual_qsa!=expected_qsa) throw std::runtime_error("DFlash target QSA differs from greedy");
#endif
        if(!out.cycles) throw std::runtime_error("DFlash did not run a real speculative cycle");
#ifdef SM120_F019C_DEVICE_CHAIN
        if(resident_batches != out.cycles) throw std::runtime_error("DFlash did not project every verification block on the resident head");
#endif
        const int next_anchor=int(greedy(logits));
        const auto next_proposals=draft.propose(next_anchor,graph.position());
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
        std::cout << "DFlash generation order=" << (reverse?"mtp-first":"greedy-first") << " prefix=" << prefix << " ids=";for(auto id:out.ids) std::cout << id << ',';
        std::cout << " cycles=" << out.cycles << " proposed=" << out.proposed << " accepted=" << out.accepted
                  << " direct=" << out.direct_restores << " replay=" << out.replay_rollbacks << " draft_ms=" << out.draft_ms
                  << " verify_ms=" << out.verification_ms << " transaction_ms=" << out.transaction_ms
                  << " maintenance_ms=" << out.maintenance_ms << " decode_ms=" << out.decode_ms << " greedy_ms=" << greedy_ms
                  << " logits=" << out.emitted_logits.size() << " conditional_tree_nodes=" << tree.size()
                  << " resident_batches=" << resident_batches << " continuation_residual_bitwise=1 PASS\n";
    } catch(const std::exception& e){std::cerr << e.what() << '\n';return 1;}
}
