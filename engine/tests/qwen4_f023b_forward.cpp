#include "../runtime/qwen4_inference.hpp"
#include "../backends/qwen4_dflash2_cuda.hpp"
#include "../speculative/dflash2_config.hpp"
#include <array>
#include <chrono>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <iostream>
using namespace sm120;
template<class T> static bool identical_bits(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size()==b.size() && (!a.size() || std::memcmp(a.data(),b.data(),a.size()*sizeof(T))==0);
}
struct DraftTap final : Qwen4AttentionTap {
    Qwen4CudaDflash2& draft; size_t count=0;
    explicit DraftTap(Qwen4CudaDflash2& d):draft(d) {}
    bool wants(size_t l) const override { return l==20 || l==24 || l==28 || l==32 || l==36; }
    void capture(size_t position,size_t layer,Qwen4DeviceActivation input) override {
        draft.capture(layer,position,input); ++count;
    }
};
static float round_bf16(float value) {
    const uint32_t bits=std::bit_cast<uint32_t>(value);
    return std::bit_cast<float>((bits+0x7fffU+((bits>>16)&1U))&0xffff0000U);
}
static void check_selector(const Model& model, int anchor, const Qwen4Dflash2Trace& trace, Qwen4CudaDflash2& draft) {
    constexpr size_t vocab=248320,rank=256,top=16,slots=7;
    if(trace.tokens.size()!=slots || trace.candidates.size()!=slots*top || trace.unary.size()!=slots*top || trace.selector_hidden.size()!=slots*rank)
        throw std::runtime_error("invalid selector trace");
    if(trace.full_logits.size()!=slots*vocab) throw std::runtime_error("missing draft full logits");
    for(size_t slot=0;slot<slots;++slot) {
        std::vector<int> ids(vocab); std::iota(ids.begin(),ids.end(),0);
        auto value=[&](int id){ return std::bit_cast<float>(uint32_t(trace.full_logits[slot*vocab+size_t(id)])<<16); };
        for(int id:ids) if(!std::isfinite(value(id))) throw std::runtime_error("nonfinite draft logits");
        auto compare=[&](int a,int b){ const float x=value(a),y=value(b); return x==y ? a<b : x>y; };
        std::partial_sort(ids.begin(),ids.begin()+top,ids.end(),compare);
        for(size_t k=0;k<top;++k) if(ids[k]!=trace.candidates[slot*top+k] || value(ids[k])!=trace.unary[slot*top+k])
            throw std::runtime_error("independent candidate top-k mismatch");
    }
    const auto pred=model.tensor("candidate_selector.predecessor_codebook",{vocab,rank});
    const auto succ=model.tensor("candidate_selector.successor_codebook",{vocab,rank});
    for(size_t slot=0;slot<slots;++slot) {
        float best=-std::numeric_limits<float>::infinity(); int selected=-1;
        std::array<float,top> scores{};
        for(size_t k=0;k<top;++k) {
            const int id=trace.candidates[slot*top+k];
            if(id<0 || size_t(id)>=vocab) throw std::runtime_error("invalid selector candidate");
            std::array<float,32> lane{};
            for(size_t t=0;t<32;++t) for(size_t i=t;i<rank;i+=32) {
                const float hidden=trace.selector_hidden_f32.empty() ? std::bit_cast<float>(uint32_t(trace.selector_hidden[slot*rank+i])<<16) : trace.selector_hidden_f32[slot*rank+i];
                const float interaction=pred[size_t(anchor)*rank+i]*hidden;
                lane[t]=std::fma(trace.selector_hidden_f32.empty()?round_bf16(interaction):interaction,succ[size_t(id)*rank+i],lane[t]);
            }
            for(size_t offset=16;offset;offset/=2) for(size_t t=0;t<offset;++t) lane[t]+=lane[t+offset];
            const float value=trace.unary[slot*top+k]+(trace.selector_hidden_f32.empty()?round_bf16(lane[0]):lane[0]);
            scores[k]=value;
            if(value>best) { best=value; selected=id; }
        }
        double sum=0; for(float value:scores)sum+=std::exp(double(value)-double(best));
        const double normalizer=double(best)+std::log(sum);
        const auto actual=draft.conditional_candidates(slot,anchor);
        if(actual.size()!=top) throw std::runtime_error("conditional score count mismatch");
        for(size_t k=0;k<top;k++)
            if(actual[k].token!=trace.candidates[slot*top+k] || std::abs(actual[k].log_probability-(double(scores[k])-normalizer))>5e-5)
                throw std::runtime_error("conditional score mismatch");
        if(selected!=trace.tokens[slot]) throw std::runtime_error("independent conditional selector mismatch");
        anchor=selected;
    }
}
// FP64 oracle for the 112 logits retained by top-k; full-vocabulary
// ordering is checked separately against the produced logits.
static std::pair<double,double> check_candidate_logits(const Qwen4Head& head,const Qwen4Dflash2Trace& trace) {
    constexpr size_t width=2048, vocab=248320, slots=7, top=16, group_width=64;
    if(trace.head_input.size()!=slots*width) throw std::runtime_error("missing draft head inputs");
    const auto weights=head.projection(); double max_error=0, square=0;
    for(size_t slot=0;slot<slots;++slot) for(size_t k=0;k<top;++k) {
        const size_t row=size_t(trace.candidates[slot*top+k]); double sum=0;
        for(size_t group=0;group<width/group_width;++group) {
            const size_t index=row*(width/group_width)+group;
            const auto* low=weights.low_codes.data()+index*(group_width/2);
            const auto* high=weights.high_codes.data()+index*(group_width/4);
            double inner=0;
            for(size_t i=0;i<group_width;++i) {
                const int code=((low[i/2]>>(4*(i%2)))&15)|(((high[i/4]>>(2*(i%4)))&3)<<4);
                const float v=std::bit_cast<float>(uint32_t(trace.head_input[slot*width+group*group_width+i])<<16);
                inner+=double((code^32)-32)*v;
            }
            sum+=inner*weights.scales[index];
        }
        const float ref=round_bf16(float(sum));
        const float got=std::bit_cast<float>(uint32_t(trace.full_logits[slot*vocab+row])<<16);
        const double e=std::abs(double(ref)-got); max_error=std::max(max_error,e); square+=e*e;
    }
    return {max_error,std::sqrt(square/double(slots*top))};
}
// Independent scalar FP64 accumulation, followed by the BF16 projection and
// normalization points. Tolerance was fixed before running this comparison.
static double check_conditioner(const Model& model, const Qwen4Dflash2Trace& trace) {
    constexpr size_t width=2048, in=10240;
    if(trace.conditioning_input.size()!=in || trace.conditioned.size()!=width)
        throw std::runtime_error("missing conditioning trace");
    const auto weight=model.tensor("fc.weight",{width,in});
    const auto norm=model.tensor("hidden_norm.weight",{width});
    std::vector<float> projection(width);
    for(size_t row=0;row<width;++row) {
        double sum=0;
        for(size_t i=0;i<in;++i)
            sum+=double(weight[row*in+i])*std::bit_cast<float>(uint32_t(trace.conditioning_input[i])<<16);
        projection[row]=round_bf16(float(sum));
    }
    double square=0; for(float value:projection) square+=double(value)*value;
    const float inverse=float(1.0/std::sqrt(square/double(width)+1e-6));
    double error=0,base=0;
    for(size_t i=0;i<width;++i) {
        const float ref=round_bf16(projection[i]*inverse*norm[i]);
        const float got=std::bit_cast<float>(uint32_t(trace.conditioned[i])<<16);
        if(!std::isfinite(got)) throw std::runtime_error("nonfinite conditioned value");
        error+=double(ref-got)*(ref-got); base+=double(ref)*ref;
    }
    if(base <= 1e-20) throw std::runtime_error("degenerate independent conditioning reference");
    const double relative=std::sqrt(error/base);
    if(relative>0.02) throw std::runtime_error("independent conditioner exceeds predeclared 2% L2 gate");
    return relative;
}
int main(int argc,char** argv) {
    if(argc<4 || argc>6) return 2;
    try {
        const size_t prefix=argc>=5 ? std::stoull(argv[4]) : 1;
        const bool dump=argc==6 && std::string_view(argv[5])=="--oracle-dump";
        if(!prefix || prefix>8192) throw std::invalid_argument("invalid test prefix");
        Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);
        auto config=detail::parse(detail::read_text(argv[3]));
        auto draft_config=speculative::DFlash2Config::read_qwen4(config,2048,248320,40);
        if(!draft_config.causal) throw std::runtime_error("Qwen4 draft must use causal attention");
        Model model(argv[2],45359300608ULL,790326352ULL,config);
        std::array<std::vector<size_t>,2> placement;
        for(size_t i=0;i<40;++i) placement[i%2].push_back(i);
        Qwen4CudaExperts rank0(pack,0,placement[0],true),rank1(pack,1,placement[1],true);
        Qwen4CpuGraph graph(pack,40,&rank0,&rank1,true,true,true,true);
        graph.use_cuda_recurrence_tp2(true); graph.use_cuda_hc_tp2(true);
        graph.use_cuda_device_route(true,true); graph.use_cuda_residuals();
        graph.use_cuda_gdn_device(); graph.use_cuda_qsa_tp2(prefix+16,true);
        Qwen4Head head(pack); Qwen4TokenPolicy policy(pack);
        const auto rows=head.projection().rows;
        Qwen4CudaHead left(head,0,0,rows/2),right(head,1,rows/2,rows-rows/2);
        Qwen4CudaDflash2 draft(pack,model,draft_config,left,right,prefix+16,0);
        bool missing=false; try { draft.propose(11,1); } catch(const std::logic_error&) { missing=true; }
        if(!missing) throw std::runtime_error("draft accepted missing target taps");
        DraftTap tap(draft); graph.set_attention_tap(&tap);
        std::vector<float> residual;
        for(size_t i=0;i<prefix;++i) residual=graph.step(78768);
        if(tap.count!=5*prefix) throw std::runtime_error("missing actual target taps");
        auto activation=head.collapse(residual); auto logits=left.project(activation), tail=right.project(activation);
        logits.insert(logits.end(),tail.begin(),tail.end());
        const int anchor=policy.greedy(logits);
        auto before_proposal=graph.checkpoint();
        // Alternate both implementations against the very same real target
        // taps and committed draft prefix. Rewind forces reconstruction of
        // the sliding-window conditioning/KV before the resident proposal.
        unsetenv("SM120_F023C3_DRAFT_HEAD");
        const auto legacy_traffic_before=draft.traffic();
        const auto start=std::chrono::steady_clock::now();
        const auto trace=draft.propose_trace(anchor,graph.position());
        const auto& first=trace.tokens;
        const auto end=std::chrono::steady_clock::now();
        const auto cache_before=draft.prefix_cache(graph.position());
        const auto legacy_traffic_after=draft.traffic();
        if(legacy_traffic_after.head_hidden_d2h<=legacy_traffic_before.head_hidden_d2h ||
           legacy_traffic_after.head_logits_h2d<=legacy_traffic_before.head_logits_h2d)
            throw std::runtime_error("historical draft head was not exercised");
        std::array<std::vector<Qwen4Dflash2Candidate>,7> conditional_reference;
        int predecessor=anchor;
        for(size_t slot=0;slot<7;++slot) {
            conditional_reference[slot]=draft.conditional_candidates(slot,predecessor);
            predecessor=trace.tokens.at(slot);
        }
        draft.rewind(graph.position());
        setenv("SM120_F023C3_DRAFT_HEAD","1",1);
        const auto resident_traffic_before=draft.traffic();
        const auto resident=draft.propose_trace(anchor,graph.position());
        const auto resident_traffic_after=draft.traffic();
        if(resident_traffic_after.head_hidden_d2h!=resident_traffic_before.head_hidden_d2h ||
           resident_traffic_after.head_logits_h2d!=resident_traffic_before.head_logits_h2d)
            throw std::runtime_error("resident draft head still used the historical host transfers");
        if(trace.tokens!=resident.tokens || trace.candidates!=resident.candidates ||
           !identical_bits(trace.unary,resident.unary) || trace.full_logits!=resident.full_logits ||
           trace.head_input!=resident.head_input || trace.selector_hidden!=resident.selector_hidden ||
           !identical_bits(trace.selector_hidden_f32,resident.selector_hidden_f32))
            throw std::runtime_error("resident draft head differs from historical logits, candidates, scores or proposals");
        if(cache_before!=draft.prefix_cache(graph.position()))
            throw std::runtime_error("resident draft prefix cache differs from historical head");
        predecessor=anchor;
        for(size_t slot=0;slot<7;++slot) {
            const auto actual=draft.conditional_candidates(slot,predecessor);
            const auto& expected=conditional_reference[slot];
            if(actual.size()!=expected.size()) throw std::runtime_error("resident conditional candidate count differs");
            for(size_t k=0;k<actual.size();++k)
                if(actual[k].token!=expected[k].token ||
                   std::bit_cast<uint64_t>(actual[k].log_probability)!=std::bit_cast<uint64_t>(expected[k].log_probability))
                    throw std::runtime_error("resident DDTree conditional scores differ");
            predecessor=resident.tokens.at(slot);
        }
        std::cout << "resident draft differential full_logits=" << trace.full_logits.size()
                  << " top16_slots=7 conditional_scores=112 prefix_kv=bitwise PASS\n";
        graph.step(size_t(first.front()));
        draft.commit_prefix(graph.position());
        (void)draft.propose(first.front(),graph.position());
        bool stale=false;
        try { (void)draft.propose(anchor,graph.position()-1); } catch(const std::logic_error&) { stale=true; }
        if(!stale) throw std::runtime_error("draft accepted rewind without explicit restoration");
        graph.restore(before_proposal);
        draft.rewind(graph.position());
        const auto replay=draft.propose(anchor,graph.position());
        if(draft.prefix_cache(graph.position()) != cache_before) throw std::runtime_error("DFlash valid KV differs after rollback");
        check_selector(model,anchor,trace,draft);
        const auto [head_max_error,head_rms_error]=check_candidate_logits(head,trace);
        const double conditioner_error = prefix==1 ? check_conditioner(model,trace) : -1;
        if(first.size()!=7 || first!=replay) throw std::runtime_error("invalid or unstable draft proposals");
        for(int token:first) if(token<0 || size_t(token)>=pack.vocab_size()) throw std::runtime_error("invalid proposed ID");
        std::cout << "actual Qwen4 target taps DFlash2 prefix=" << prefix << " anchor=" << anchor
                  << " draft_ms=" << std::chrono::duration<double,std::milli>(end-start).count() << " ids=";
        for(int token:first) std::cout << token << ',';
        if(dump) {
            if(prefix!=1) throw std::invalid_argument("oracle dump requires prefix 1");
            auto a=pack.embedding_row(size_t(anchor)), m=pack.embedding_row(draft_config.mask_token);
            auto print16=[](const auto& values) { std::cout << '[';size_t i=0;for(auto v:values)std::cout << (i++?",":"") << v;std::cout << ']'; };
            std::vector<uint16_t> ab(a.size()),mb(m.size());
            for(size_t i=0;i<a.size();++i) {ab[i]=uint16_t(std::bit_cast<uint32_t>(round_bf16(a[i]))>>16);mb[i]=uint16_t(std::bit_cast<uint32_t>(round_bf16(m[i]))>>16);}
            std::cout << "F023C_ORACLE_JSON={\"features\":";print16(trace.conditioning_input);
            std::cout << ",\"anchor_embedding\":";print16(ab);
            std::cout << ",\"mask_embedding\":";print16(mb);
            std::cout << ",\"layer_norms\":";print16(trace.layer_norms);
            std::cout << ",\"first_layer_stages\":";print16(trace.first_layer_stages);
            std::cout << ",\"all_layer_stages\":";print16(trace.all_layer_stages);std::cout << "}\n";
        }
        const auto traffic=draft.traffic();
        std::cout << " weights_h2d=" << traffic.weights_h2d << " embedding_h2d=" << traffic.embedding_h2d
                  << " head_hidden_d2h=" << traffic.head_hidden_d2h << " head_logits_h2d=" << traffic.head_logits_h2d
                  << " captures=" << traffic.captures << " conditioner_rel_l2=" << conditioner_error
                  << " candidate_logit_max_abs=" << head_max_error << " candidate_logit_rms=" << head_rms_error
                  << " valid_kv_exact replay independent_selector PASS\n";
    } catch(const std::exception& e) {std::cerr << e.what() << '\n'; return 1;}
}
