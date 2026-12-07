#include "../runtime/qwen4_inference.hpp"
#include "../runtime/qwen4_dflash2_generation.hpp"
#include "../backends/qwen4_dflash2_cuda.hpp"
#include "../speculative/dflash2_config.hpp"
#include <array>
#include <bit>
#include <iostream>
#include <map>
using namespace sm120;
using Key=std::pair<size_t,size_t>;
struct RecordingTap final:Qwen4AttentionTap {
    Qwen4CudaDflash2& draft; std::map<Key,std::vector<float>> values;
    explicit RecordingTap(Qwen4CudaDflash2& d):draft(d) {}
    bool wants(size_t l) const override{return l==20||l==24||l==28||l==32||l==36;}
    void capture(size_t p,size_t l,Qwen4DeviceActivation x) override {draft.capture(l,p,x);values[{p,l}]=qwen4_download_activation(x);}
};
struct ControlledDraft {
    Qwen4CudaDflash2& draft; const std::vector<uint64_t>& expected;size_t mismatch;
    void synchronize_prefix(size_t p){draft.synchronize_prefix(p);} void discard_uncommitted(size_t p){draft.discard_uncommitted(p);}
    void commit_prefix(size_t p){draft.commit_prefix(p);}void rewind(size_t p){draft.rewind(p);}
    std::vector<int> propose(int a,size_t p){auto actual=draft.propose(a,p);if(actual.size()!=7)throw std::runtime_error("real draft failed");
        for(size_t i=0;i<7;++i) actual[i]=int(expected[i+1]);
        if(mismatch<7) actual[mismatch]=0;
        return actual;
    }
};
static bool equal_bits(const std::vector<float>& a,const std::vector<float>& b){if(a.size()!=b.size())return false;for(size_t i=0;i<a.size();++i)if(std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i]))return false;return true;}
int main(int argc,char** argv){if(argc!=4)return 2;try {
 Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);auto config=detail::parse(detail::read_text(argv[3]));
 auto dc=speculative::DFlash2Config::read_qwen4(config,2048,248320,40);Model model(argv[2],45359300608ULL,790326352ULL,config);
 std::array<std::vector<size_t>,2> placement;for(size_t i=0;i<40;++i)placement[i%2].push_back(i);
 Qwen4CudaExperts rank0(pack,0,placement[0],true),rank1(pack,1,placement[1],true);
 Qwen4CpuGraph graph(pack,40,&rank0,&rank1,true,true,true,true);graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);
 graph.use_cuda_device_route(true,true);graph.use_cuda_residuals();graph.use_cuda_gdn_device();graph.use_cuda_qsa_tp2(32,true);
 Qwen4Head head(pack);Qwen4TokenPolicy policy(pack);auto rows=head.projection().rows;
 Qwen4CudaHead left(head,0,0,rows/2),right(head,1,rows/2,rows-rows/2);
 auto project=[&](const std::vector<float>& r){auto x=head.collapse(r);auto a=left.project(x),b=right.project(x);a.insert(a.end(),b.begin(),b.end());return a;};
 auto ordinary=[&](const std::vector<float>& x){return uint64_t(policy.greedy(x));};
 Qwen4CudaDflash2 draft(pack,model,dc,left,right,32,0);RecordingTap tap(draft);graph.set_attention_tap(&tap);auto root=graph.checkpoint();
 for(bool eos:{false,true}) {
  std::vector<uint64_t> expected;std::vector<std::vector<float>> reference_logits;std::vector<float> logits;tap.values.clear();
  auto w=graph.step(78768);logits=project(w);
  for(size_t i=0;i<8;++i){auto id=ordinary(logits);if(eos&&i==2)id=248046;reference_logits.push_back(logits);expected.push_back(id);w=graph.step(id);logits=project(w);if(eos&&i==2)break;}
  // Pad test-only candidate sequence; accepted EOS stops before these entries.
  while(expected.size()<8) expected.push_back(1);
  const size_t emitted=eos?3:8;const auto expected_next=logits;auto expected_state=graph.checkpoint();
#ifdef SM120_F019_CACHE_TRACE
  const auto expected_qsa=graph.read_valid_qsa_caches();
#endif
  const auto baseline_taps=tap.values;draft.rewind(0);graph.restore_benchmark_prefix(root);
  for(size_t mismatch=0;mismatch<=7;++mismatch){
    tap.values.clear();ControlledDraft proxy{draft,expected,mismatch};size_t seen=0;
    auto forced_greedy=[&](const std::vector<float>& x){auto id=ordinary(x);if(eos && equal_bits(x,reference_logits[2]))return uint64_t(248046);return id;};
    auto stop=[&](uint64_t id){return eos&&id==248046;};
    auto out=qwen4_generate_dflash2(graph,proxy,std::vector<uint64_t>{78768},8,project,forced_greedy,stop,true);
    if(out.ids.size()!=emitted || !std::equal(out.ids.begin(),out.ids.end(),expected.begin()))throw std::runtime_error("forced acceptance IDs differ");
    for(size_t i=0;i<emitted;++i)if(!equal_bits(out.emitted_logits[i],reference_logits[i]))throw std::runtime_error("forced acceptance logits differ");
    if(!graph.checkpoint().bitwise_equivalent(expected_state))throw std::runtime_error("forced acceptance target state differs");
#ifdef SM120_F019_CACHE_TRACE
    if(graph.read_valid_qsa_caches()!=expected_qsa)throw std::runtime_error("forced acceptance QSA differs");
#endif
    const auto accepted_taps=tap.values;
    for(const auto& [key,value]:baseline_taps)if(key.first<emitted+1){auto it=accepted_taps.find(key);if(it==accepted_taps.end()||!equal_bits(value,it->second))throw std::runtime_error("accepted taps differ");++seen;}
    const int next=int(ordinary(expected_next));(void)draft.propose(next,graph.position());const auto actual_cache=draft.prefix_cache(graph.position());
    draft.rewind(0);graph.restore_benchmark_prefix(root);tap.values.clear();graph.step(78768);
    for(size_t i=0;i<emitted;++i)graph.step(expected[i]);
    draft.synchronize_prefix(graph.position());(void)draft.propose(next,graph.position());
    const auto sequential_cache=draft.prefix_cache(graph.position());
    if(sequential_cache!=actual_cache) {
        size_t differences=0, first=actual_cache.size();
        for(size_t i=0;i<actual_cache.size();++i) if(actual_cache[i]!=sequential_cache[i]) { if(first==actual_cache.size())first=i; ++differences; }
        std::cerr << "cache mismatch=" << mismatch << " eos=" << eos << " elements=" << actual_cache.size()
                  << " differences=" << differences << " first=" << first << " actual=" << actual_cache[first]
                  << " sequential=" << sequential_cache[first] << '\n';
        throw std::runtime_error("draft KV differs from sequential reference");
    }
    std::cout << "DFlash controlled mismatch=" << mismatch << " eos=" << eos << " emitted=" << emitted << " taps=" << seen << " PASS\n";
    draft.rewind(0);graph.restore_benchmark_prefix(root);
  }
 }
} catch(const std::exception& e){std::cerr << e.what() << '\n';return 1;}}
