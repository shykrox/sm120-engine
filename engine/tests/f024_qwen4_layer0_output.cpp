#include "../runtime/qwen4_inference.hpp"
#include "../backends/qwen4_head_cuda.hpp"
#include <array>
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
 for(auto id:ids){reference.push_back(graph.step(id));ref_logits.push_back(cuda_head.forward(reference.back()));}
 graph.restore_benchmark_prefix(root);graph.use_cuda_gdn_tp2_output_layer0();auto start=graph.checkpoint();
 std::vector<std::vector<float>> output;double diff2=0,base2=0,max_abs=0;size_t changed=0,top1=0;
 for(size_t t=0;t<ids.size();++t){output.push_back(graph.step(ids[t]));auto logits=cuda_head.forward(output.back());
  top1+=policy.greedy(logits)!=policy.greedy(ref_logits[t]);for(size_t i=0;i<logits.size();++i){double delta=double(logits[i])-ref_logits[t][i];diff2+=delta*delta;base2+=double(ref_logits[t][i])*ref_logits[t][i];max_abs=std::max(max_abs,std::abs(delta));changed+=std::bit_cast<uint32_t>(logits[i])!=std::bit_cast<uint32_t>(ref_logits[t][i]);}}
 auto final=graph.checkpoint();auto caches=graph.read_valid_qsa_caches();graph.restore(start);
 for(size_t t=0;t<ids.size();++t)if(!same(graph.step(ids[t]),output[t]))throw std::runtime_error("TP2 replay differs");
 if(!final.bitwise_equivalent(graph.checkpoint())||caches!=graph.read_valid_qsa_caches())throw std::runtime_error("TP2 rollback state differs");
 std::cout<<"F024 layer0 output TP2 positions="<<ids.size()<<" logits_changed="<<changed<<" top1_changed="<<top1<<" relative_l2="<<std::sqrt(diff2/base2)<<" max_abs="<<max_abs<<" rollback=exact diagnostic=complete numerical_qualification=not_established\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
