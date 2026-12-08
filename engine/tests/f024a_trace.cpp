#include "../runtime/qwen4_inference.hpp"
#include "../backends/qwen4_head_cuda.hpp"
#include <array>
#include <algorithm>
#include <iomanip>
#include <bit>
#include <cmath>
#include <iostream>
using namespace sm120;
static bool same(std::span<const float> a,std::span<const float> b){return std::ranges::equal(a,b,[](float x,float y){return std::bit_cast<uint32_t>(x)==std::bit_cast<uint32_t>(y);});}
int main(int argc,char** argv) try {
 if(argc!=2)throw std::invalid_argument("expected checkpoint");
 Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);std::vector<size_t> p0,p1;for(size_t i=0;i<40;++i)(i%2?p1:p0).push_back(i);
 Qwen4CudaExperts a(pack,0,p0,true),b(pack,1,p1,true);Qwen4CpuGraph graph(pack,40,&a,&b,true,true,true,false);
 graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);graph.use_cuda_device_route(false,true);graph.use_cuda_residuals();graph.use_cuda_gdn_device();graph.use_cuda_qsa_tp2(32,true);
 Qwen4Head head(pack);Qwen4CudaHead cuda_head(head,0);Qwen4TokenPolicy policy(pack);const std::array<uint64_t,4> ids{2229,5631,1725,13};
 auto root=graph.checkpoint();std::vector<std::vector<float>> reference,ref_logits;
 std::vector<Qwen4ResidentResidualTrace> traces_ref, traces_tp;
 for(size_t t=0;t<ids.size();++t){Qwen4ResidentResidualTrace trace{t,{},{},{}};graph.observe_resident_residuals(trace);reference.push_back(graph.step(ids[t]));ref_logits.push_back(cuda_head.forward(reference.back()));traces_ref.push_back(std::move(trace));}
 graph.restore_benchmark_prefix(root);graph.use_cuda_gdn_tp2_output_layer0();auto start=graph.checkpoint();
 std::vector<std::vector<float>> output;double diff2=0,base2=0,max_abs=0;size_t changed=0,top1=0;
 for(size_t t=0;t<ids.size();++t){Qwen4ResidentResidualTrace trace{t,{},{},{}};graph.observe_resident_residuals(trace);output.push_back(graph.step(ids[t]));traces_tp.push_back(std::move(trace));auto logits=cuda_head.forward(output.back());
  top1+=policy.greedy(logits)!=policy.greedy(ref_logits[t]);for(size_t i=0;i<logits.size();++i){double delta=double(logits[i])-ref_logits[t][i];diff2+=delta*delta;base2+=double(ref_logits[t][i])*ref_logits[t][i];max_abs=std::max(max_abs,std::abs(delta));changed+=std::bit_cast<uint32_t>(logits[i])!=std::bit_cast<uint32_t>(ref_logits[t][i]);}}
 graph.observe_resident_residuals(traces_tp.back()); traces_tp.back().position=std::numeric_limits<size_t>::max();
 std::cout<<std::setprecision(9);
 for(size_t t=0;t<ids.size();++t)for(size_t l=0;l<40;++l){const auto& a=traces_ref[t];const auto& b=traces_tp[t];
 auto stats=[](const auto& x,const auto& y){size_t n=0;double sum=0,base=0,mx=0;for(size_t i=0;i<x.size();++i){double d=double(x[i])-y[i];n+=std::bit_cast<uint32_t>(x[i])!=std::bit_cast<uint32_t>(y[i]);sum+=d*d;base+=double(x[i])*x[i];mx=std::max(mx,std::abs(d));}return std::array<double,3>{double(n),std::sqrt(sum/(base?base:1)),mx};};
 auto a1=stats(a.attention[l],b.attention[l]);auto a2=stats(a.layers[l],b.layers[l]);auto x=a.routes[l].expert_ids,y=b.routes[l].expert_ids;std::sort(x.begin(),x.end());std::sort(y.begin(),y.end());auto scores=a.routes[l].logits;std::sort(scores.begin(),scores.end(),std::greater<>());
 std::cout<<"TRACE position="<<t<<" layer="<<l<<" attn_changed="<<a1[0]<<" attn_l2="<<a1[1]<<" attn_max="<<a1[2]<<" residual_changed="<<a2[0]<<" residual_l2="<<a2[1]<<" residual_max="<<a2[2]<<" route_changed="<<(x!=y)<<" router_margin="<<(scores[7]-scores[8])<<" ref_ids=";for(auto id:x)std::cout<<id<<",";std::cout<<" tp_ids=";for(auto id:y)std::cout<<id<<",";std::cout<<"\n";
 }
 auto final=graph.checkpoint();auto caches=graph.read_valid_qsa_caches();graph.restore(start);
 for(size_t t=0;t<ids.size();++t)if(!same(graph.step(ids[t]),output[t]))throw std::runtime_error("TP2 replay differs");
 if(!final.bitwise_equivalent(graph.checkpoint())||caches!=graph.read_valid_qsa_caches())throw std::runtime_error("TP2 rollback state differs");
 graph.restore_benchmark_prefix(start);double forced_diff2=0,forced_base2=0,forced_max=0;size_t forced_top1=0,forced_changed=0;
 for(size_t t=0;t<ids.size();++t){graph.force_test_routes(&traces_ref[t].routes);auto logits=cuda_head.forward(graph.step(ids[t]));forced_top1+=policy.greedy(logits)!=policy.greedy(ref_logits[t]);
  for(size_t i=0;i<logits.size();++i){double d=double(logits[i])-ref_logits[t][i];forced_diff2+=d*d;forced_base2+=double(ref_logits[t][i])*ref_logits[t][i];forced_max=std::max(forced_max,std::abs(d));forced_changed+=std::bit_cast<uint32_t>(logits[i])!=std::bit_cast<uint32_t>(ref_logits[t][i]);}}
 graph.force_test_routes(nullptr);
 std::cout<<"FORCED_ROUTE logits_changed="<<forced_changed<<" top1_changed="<<forced_top1<<" relative_l2="<<std::sqrt(forced_diff2/forced_base2)<<" max_abs="<<forced_max<<"\n";
 std::cout<<"F024 layer0 output TP2 positions="<<ids.size()<<" logits_changed="<<changed<<" top1_changed="<<top1<<" relative_l2="<<std::sqrt(diff2/base2)<<" max_abs="<<max_abs<<" rollback=exact diagnostic=complete numerical_qualification=not_established\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
