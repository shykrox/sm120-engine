#include "../runtime/qwen4_inference.hpp"
#include "../backends/qwen4_head_cuda.hpp"
#include <array>
#include <bit>
#include <chrono>
#include <cstdlib>
#include <iostream>
static bool equal_bits(std::span<const float> a,std::span<const float> b){return std::ranges::equal(a,b,[](float x,float y){return std::bit_cast<uint32_t>(x)==std::bit_cast<uint32_t>(y);});}
int main(int argc,char** argv) try {
 if(argc!=3)throw std::invalid_argument("expected PACK PREFIX");
 const size_t prefix=std::stoull(argv[2]);if(!prefix||prefix>8192)throw std::invalid_argument("invalid prefix");
 sm120::Qwen4Weights pack(argv[1],sm120::Qwen4Weights::Tensor::embedding);std::vector<size_t> p0,p1;for(size_t i=0;i<40;++i)(i%2?p1:p0).push_back(i);
 sm120::Qwen4CudaExperts rank0(pack,0,p0,true),rank1(pack,1,p1,true);sm120::Qwen4CpuGraph graph(pack,40,&rank0,&rank1,true,true,true,false);
 graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);graph.use_cuda_device_route(false,true);graph.use_cuda_residuals();graph.use_cuda_gdn_device();graph.use_cuda_qsa_tp2(prefix+16,true);
 const std::array<uint64_t,4> history{2229,5631,1725,13};for(size_t i=0;i<prefix;++i)graph.step(history[i%history.size()]);
 auto root=graph.checkpoint();const auto caches=graph.read_valid_qsa_caches();const std::array<uint64_t,8> ids{5631,1725,56485,13,1900,271,13682,59};const std::array<int,8> parents{-1,0,0,1,2,3,4,0};
 sm120::Qwen4Head head(pack);sm120::Qwen4CudaHead cuda_head(head,0);
 struct Observed { std::vector<std::vector<float>> residuals, logits; double ms; };
 auto run=[&](int mode){
  unsetenv("SM120_F023D9B_HOST_QSA");
  setenv("SM120_F023D9B4_OWNED","1",1);setenv("SM120_F023D9B5_SCRATCH","1",1);setenv("SM120_F023D9B5_POOL","1",1);
  for(const char* flag : {"SM120_F023D9C_GDN","SM120_F023D9C_QSA","SM120_F023D9C_CHAIN"}) {
   if(mode)setenv(flag,"1",1);else unsetenv(flag);
  }
  unsetenv("SM120_F023D9C_TRACE");
  auto start=std::chrono::steady_clock::now();auto result=graph.tree_forward(parents,ids,cuda_head);
  Observed observed;observed.ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  for(const auto& row:result.tree.layers.back().residuals) observed.residuals.push_back(row);
  observed.logits=std::move(result.logits);return observed;
 };
 for(int i=0;i<3;++i)for(int mode=0;mode<2;++mode){auto warm=run(mode);}
 std::array<std::array<double,3>,2> ms{};
 for(size_t trial=0;trial<3;++trial){
  auto first=run(trial%2?1:0);auto last=run(trial%2?0:1);
  const auto& base=trial%2?last:first;const auto& device=trial%2?first:last;
  ms[0][trial]=base.ms;ms[1][trial]=device.ms;
  if(base.residuals.size()!=device.residuals.size())throw std::runtime_error("paired residual count differs");
  for(size_t i=0;i<base.residuals.size();++i) if(!equal_bits(base.residuals[i],device.residuals[i]))throw std::runtime_error("paired residual differs");
  for(size_t node=0;node<ids.size();++node)if(!equal_bits(base.logits[node],device.logits[node]))throw std::runtime_error("paired logits differ");
 }
 if(!root.bitwise_equivalent(graph.checkpoint())||graph.read_valid_qsa_caches()!=caches)throw std::runtime_error("paired forward changed prefix");
 std::cout<<"F023D9C_PAIRED prefix="<<prefix;
 for(size_t mode=0;mode<2;++mode)std::cout<<" mode"<<mode<<"_ms="<<ms[mode][0]<<","<<ms[mode][1]<<","<<ms[mode][2];
 std::cout<<" PASS\n";
} catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
