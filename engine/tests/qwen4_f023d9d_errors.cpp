#include "../runtime/qwen4_inference.hpp"
#include "../runtime/qwen4_ddtree_generation.hpp"
#include "../backends/qwen4_dflash2_cuda.hpp"
#include "../speculative/dflash2_config.hpp"
#include <array>
#include <iostream>
#include <optional>
using namespace sm120;
struct Tap final : Qwen4AttentionTap {
 Qwen4CudaDflash2& draft; explicit Tap(Qwen4CudaDflash2& d):draft(d){}
 bool wants(size_t l) const override{return l==20||l==24||l==28||l==32||l==36;}
 void capture(size_t p,size_t l,Qwen4DeviceActivation x) override{draft.capture(l,p,x);}
};
struct FaultDraft {
 Qwen4CudaDflash2& draft; Qwen4CpuGraph& graph;
 std::optional<Qwen4CpuGraph::Checkpoint> expected;
 std::vector<std::vector<unsigned char>> caches; std::vector<uint16_t> draft_cache; size_t position=0; bool armed=true; bool correction=false; int commits=0;
 void synchronize_prefix(size_t p){draft.synchronize_prefix(p);} void discard_uncommitted(size_t p){draft.discard_uncommitted(p);}
 void commit_prefix(size_t p){draft.commit_prefix(p);if(correction && ++commits==2)throw std::runtime_error("injected correction maintenance failure");} void rewind(size_t p){draft.rewind(p);}
 auto propose(int anchor,size_t p){position=p;expected.emplace(graph.checkpoint());caches=graph.read_valid_qsa_caches();auto x=draft.propose(anchor,p);draft_cache=draft.prefix_cache(p);return x;}
 auto conditional_candidates(size_t s,int t){if(correction)return std::vector<Qwen4Dflash2Candidate>{{0,0.0}};return draft.conditional_candidates(s,t);}
 void capture_host(size_t l,size_t p,std::span<const float> x){draft.capture_host(l,p,x);if(armed && !correction){armed=false;throw std::runtime_error("injected accepted tap failure");}}
 void capture(size_t l,size_t p,Qwen4DeviceActivation x){draft.capture(l,p,x);if(armed && !correction){armed=false;throw std::runtime_error("injected accepted tap failure");}}
};
int main(int argc,char** argv) try {
 if(argc!=4 && argc!=5)throw std::invalid_argument("expected target draft config [correction]");
 Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);auto config=detail::parse(detail::read_text(argv[3]));
 auto dc=speculative::DFlash2Config::read_qwen4(config,2048,248320,40);Model model(argv[2],45359300608ULL,790326352ULL,config);
 std::array<std::vector<size_t>,2> placement;for(size_t i=0;i<40;++i)placement[i%2].push_back(i);
 Qwen4CudaExperts a(pack,0,placement[0],true),b(pack,1,placement[1],true);Qwen4CpuGraph graph(pack,40,&a,&b,true,true,true,true);
 graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);graph.use_cuda_device_route(true,true);graph.use_cuda_residuals();graph.use_cuda_gdn_device();graph.use_cuda_qsa_tp2(32,true);
 Qwen4Head head(pack);Qwen4TokenPolicy policy(pack);const size_t rows=head.projection().rows;Qwen4CudaHead left(head,0,0,rows/2),right(head,1,rows/2,rows-rows/2);
 left.set_public_ids(policy.public_ids);right.set_public_ids(policy.public_ids);right.enable_resident(left);
 Qwen4CudaDflash2 draft(pack,model,dc,left,right,32,0);Tap tap(draft);graph.set_attention_tap(&tap);FaultDraft fault{draft,graph};fault.correction=argc==5 && std::string_view(argv[4])=="1";
 struct Value {std::vector<float> full;std::optional<uint64_t> best;operator std::vector<float>() const {if(full.empty())throw std::logic_error("logits unavailable");return full;}};
 struct Head {Qwen4Head& h;Qwen4CudaHead& a;Qwen4CudaHead& b;Qwen4TokenPolicy& policy;bool inject_head=false;
  Value forward(const std::vector<float>& x){auto z=h.collapse(x);auto y=a.project(z),t=b.project(z);y.insert(y.end(),t.begin(),t.end());return {std::move(y),std::nullopt};}
  Value from_full(const std::vector<float>& x){return {x,std::nullopt};} uint64_t greedy_full(const std::vector<float>& x){return uint64_t(policy.greedy(x));}Value from_prediction(uint64_t id){return {{},id};}
  bool resident_tree_enabled() const {return true;}
  auto resident_tree_batch(Qwen4DeviceActivation x,size_t n,bool diagnostic){auto result=b.evaluate_resident_batch(x,n,a,!diagnostic);if(inject_head){inject_head=false;throw std::runtime_error("injected tree head failure");}return result;}
  Value resident_single(Qwen4DeviceActivation x){auto v=b.evaluate_resident_batch(x,1,a,true);if(v.size()!=1||!v[0].best)throw std::runtime_error("missing prediction");return {{},v[0].best->id};}
 } project{head,left,right,policy,argc==5 && std::string_view(argv[4])=="3"};
 auto greedy=[&](const Value& x){return x.best ? *x.best : uint64_t(policy.greedy(x.full));};auto stop=[&](uint64_t x){return std::ranges::find(policy.stop_ids,x)!=policy.stop_ids.end();};
 if(argc==5 && std::string_view(argv[4])=="2") {
  auto forced_stop=[](uint64_t id){return id==11;};
  auto result=qwen4_generate_ddtree(graph,fault,std::array<uint64_t,1>{78768},16,project,greedy,forced_stop);
  if(result.ids!=std::vector<uint64_t>{11} || graph.position()!=2 || result.cycles!=0)throw std::runtime_error("EOS anchor handling failed");
  std::cout<<"DDTree forced EOS anchor stops after one verified token PASS\n";return 0;
 }
 bool failed=false;try{(void)qwen4_generate_ddtree(graph,fault,std::array<uint64_t,1>{78768},16,project,greedy,stop);}catch(const std::runtime_error& e){failed=std::string_view(e.what())==(argc==5 && std::string_view(argv[4])=="3" ? "injected tree head failure" : fault.correction?"injected correction maintenance failure":"injected accepted tap failure");}
 if(!failed||!fault.expected||graph.position()!=fault.position||!fault.expected->bitwise_equivalent(graph.checkpoint())||graph.read_valid_qsa_caches()!=fault.caches)throw std::runtime_error("rollback after accepted tap failed");
 auto next=draft.propose(11,graph.position());if(draft.prefix_cache(fault.position)!=fault.draft_cache)throw std::runtime_error("draft cache differs after reconstruction");if(next.size()!=7)throw std::runtime_error("draft did not recover");
 std::cout<<"DDTree target/draft rollback after target commit and injected failure PASS\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
