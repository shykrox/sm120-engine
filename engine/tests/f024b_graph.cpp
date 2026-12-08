#include "../runtime/qwen4_inference.hpp"
#include "../backends/qwen4_head_cuda.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
using namespace sm120;
static bool same(std::span<const float> a,std::span<const float> b){return std::ranges::equal(a,b,[](float x,float y){return std::bit_cast<uint32_t>(x)==std::bit_cast<uint32_t>(y);});}
int main(int argc,char** argv) try {
 if(argc<2||argc>3)throw std::invalid_argument("expected checkpoint and optional prefix length");
 const size_t prefix=argc==3?std::stoull(argv[2]):0;if(prefix>8192)throw std::invalid_argument("prefix too long");
 Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);std::vector<size_t> p0,p1;for(size_t i=0;i<40;++i)(i%2?p1:p0).push_back(i);
 Qwen4CudaExperts a(pack,0,p0,true),b(pack,1,p1,true);Qwen4CpuGraph graph(pack,40,&a,&b,true,true,true,false);
 graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);graph.use_cuda_device_route(false,true);graph.use_cuda_residuals();graph.use_cuda_gdn_device();graph.use_cuda_qsa_tp2(prefix+32,true);
 Qwen4Head head(pack);Qwen4CudaHead cuda_head(head,0);Qwen4TokenPolicy policy(pack);const std::array<uint64_t,4> ids{2229,5631,1725,13};
 auto root=graph.checkpoint();for(size_t i=0;i<prefix;++i)graph.step(ids[i%ids.size()]);std::vector<std::vector<float>> reference,ref_logits;
 std::vector<Qwen4ResidentResidualTrace> traces;
 for(size_t t=0;t<ids.size();++t){Qwen4ResidentResidualTrace trace{prefix+t,{},{},{}};graph.observe_resident_residuals(trace);reference.push_back(graph.step(ids[t]));ref_logits.push_back(cuda_head.forward(reference.back()));traces.push_back(std::move(trace));}
 auto reference_final=graph.checkpoint();auto reference_caches=graph.read_valid_qsa_caches();
 graph.restore_benchmark_prefix(root);graph.use_cuda_full_gdn_tp2_layer0();traces.back().position=std::numeric_limits<size_t>::max();graph.observe_resident_residuals(traces.back());for(size_t i=0;i<prefix;++i)graph.step(ids[i%ids.size()]);auto start=graph.checkpoint();
 std::vector<std::vector<float>> output;double diff2=0,base2=0,max_abs=0;size_t changed=0,top1=0;
 for(size_t t=0;t<ids.size();++t){Qwen4ResidentResidualTrace trace{prefix+t,{},{},{}};graph.observe_resident_residuals(trace);output.push_back(graph.step(ids[t]));auto logits=cuda_head.forward(output.back());
  if(trace.layers.size()!=40||trace.attention.size()!=40||trace.routes.size()!=40)throw std::runtime_error("incomplete 40-layer trace");
  for(size_t l=0;l<40;++l){const auto& a=trace.routes[l];const auto& b=traces[t].routes[l];if(!same(trace.layers[l],traces[t].layers[l])||!same(trace.attention[l],traces[t].attention[l])||a.expert_ids!=b.expert_ids||!same(a.expert_weights,b.expert_weights)||!same(a.logits,b.logits))throw std::runtime_error("layer trace or route differs");}
  top1+=policy.greedy(logits)!=policy.greedy(ref_logits[t]);for(size_t i=0;i<logits.size();++i){double delta=double(logits[i])-ref_logits[t][i];diff2+=delta*delta;base2+=double(ref_logits[t][i])*ref_logits[t][i];max_abs=std::max(max_abs,std::abs(delta));changed+=std::bit_cast<uint32_t>(logits[i])!=std::bit_cast<uint32_t>(ref_logits[t][i]);}}
 if(changed || top1)throw std::runtime_error("output-sharded TP2 logits differ");
 traces.back().position=std::numeric_limits<size_t>::max();graph.observe_resident_residuals(traces.back());auto final=graph.checkpoint();auto caches=graph.read_valid_qsa_caches();graph.restore(start);
 if(!reference_final.bitwise_equivalent(final)||reference_caches!=caches)throw std::runtime_error("baseline state differs");
 for(size_t t=0;t<ids.size();++t)if(!same(graph.step(ids[t]),output[t]))throw std::runtime_error("TP2 replay differs");
 if(!final.bitwise_equivalent(graph.checkpoint())||caches!=graph.read_valid_qsa_caches())throw std::runtime_error("TP2 rollback state differs");
#ifdef SM120_F024A2_INJECT
 auto pre_error=graph.checkpoint();auto expected_after=graph.step(ids[0]);auto expected_state=graph.checkpoint();
 graph.restore(pre_error);auto before_failure=graph.checkpoint();const auto pos=graph.position();
 graph.inject_full_gdn_tp2_p2p_failure();bool rejected=false;try{(void)graph.step(ids[0]);}catch(const std::exception&){rejected=true;}
 if(!rejected||graph.position()!=pos)throw std::runtime_error("P2P failure advanced or published a token");
 graph.restore(before_failure);if(!same(graph.step(ids[0]),expected_after)||!expected_state.bitwise_equivalent(graph.checkpoint()))
  throw std::runtime_error("P2P failure recovery differs");
 std::cout<<"F024B injected P2P failure and graph checkpoint recovery PASS\n";
#endif
 std::cout<<"F024B output-sharded TP2 prefix="<<prefix<<" positions="<<ids.size()<<" logits_changed="<<changed<<" top1_changed="<<top1<<" relative_l2="<<std::sqrt(diff2/base2)<<" max_abs="<<max_abs<<" rollback=exact bitwise=PASS\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
