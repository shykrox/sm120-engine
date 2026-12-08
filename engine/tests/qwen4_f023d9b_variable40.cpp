#include "../runtime/qwen4_inference.hpp"
#include <array>
#include <cstdlib>
#include <bit>
#include <iostream>
static bool equal_bits(std::span<const float> a,std::span<const float> b){return std::ranges::equal(a,b,[](float x,float y){return std::bit_cast<uint32_t>(x)==std::bit_cast<uint32_t>(y);});}
int main(int argc,char** argv) try {
 if(argc!=2&&argc!=3)throw std::invalid_argument("expected PACK [PREFIX]");
 const size_t prefix=argc==3?std::stoull(argv[2]):1;
 if(!prefix||prefix>8192)throw std::invalid_argument("invalid prefix");
 sm120::Qwen4Weights pack(argv[1],sm120::Qwen4Weights::Tensor::embedding);std::vector<size_t> p0,p1;for(size_t i=0;i<40;++i)(i%2?p1:p0).push_back(i);
 sm120::Qwen4CudaExperts rank0(pack,0,p0,true),rank1(pack,1,p1,true);sm120::Qwen4CpuGraph graph(pack,40,&rank0,&rank1,true,true,true,false);
 graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);graph.use_cuda_device_route(false,true);graph.use_cuda_residuals();graph.use_cuda_gdn_device();graph.use_cuda_qsa_tp2(prefix+16,true);
 const std::array<uint64_t,4> history{2229,5631,1725,13};for(size_t i=0;i<prefix;++i)graph.step(history[i%history.size()]);
 auto root=graph.checkpoint();const auto position=graph.position();const std::array<uint64_t,8> ids{5631,1725,56485,13,1900,271,13682,59};const std::array<int,8> parents{-1,0,0,1,2,3,4,0};

 for(size_t n=1;n<=8;++n)for(bool linear:{false,true}) {
  auto p=parents;if(linear)for(size_t i=1;i<n;++i)p[i]=int(i-1);
  auto ps=std::span(p).first(n);auto ts=std::span(ids).first(n);
  setenv("SM120_F023D9B_HOST_QSA","1",1);auto old=graph.tree_prefix_layers(ps,ts,40);
  unsetenv("SM120_F023D9B_HOST_QSA");auto now=graph.tree_prefix_layers(ps,ts,40);
  for(size_t l=0;l<40;++l)for(size_t node=0;node<n;++node) {
   if(l%4==3){const auto& a=old.layers[l].qsa_suffix;const auto& b=now.layers[l].qsa_suffix;
    if(a.keys!=b.keys || a.values!=b.values || a.pools!=b.pools || !equal_bits(a.raw_index,b.raw_index) ||
       a.selected_blocks!=b.selected_blocks || a.selected_stride!=b.selected_stride)
      throw std::runtime_error("variable QSA suffix differs n="+std::to_string(n));}
   if(!equal_bits(old.layers[l].residuals[node],now.layers[l].residuals[node]) ||
      (l%4!=3 && !equal_bits(sm120::qwen4_snapshot_read(old.layers[l].recurrent[node]),sm120::qwen4_snapshot_read(now.layers[l].recurrent[node]))) ||
      (l%4!=3 && !equal_bits(sm120::qwen4_snapshot_read(old.layers[l].convolution[node]),sm120::qwen4_snapshot_read(now.layers[l].convolution[node]))))
       throw std::runtime_error("variable tree differs n="+std::to_string(n));
  }
  if(old.ple_states!=now.ple_states || !root.bitwise_equivalent(graph.checkpoint()))throw std::runtime_error("variable tree altered prefix");
 }
 std::cout<<"F023D9B_VARIABLE nodes=1..8 linear_and_branch exact PASS\n";

 {
  auto first=graph.tree_prefix_layers(parents,ids,40);
  const auto saved=sm120::qwen4_snapshot_read(first.layers[0].recurrent[0]);
  auto second=graph.tree_prefix_layers(parents,ids,40);
  auto third=graph.tree_prefix_layers(parents,ids,40);
  if(!equal_bits(saved,sm120::qwen4_snapshot_read(first.layers[0].recurrent[0])) ||
     !equal_bits(first.layers[0].residuals[0],third.layers[0].residuals[0]))
   throw std::runtime_error("snapshot pool replacement invalidated prior transaction");
 }
 std::cout<<"F023D9B_THREE_LIVE pool_replacement exact PASS\n";
 std::cout<<"F023D9B_VARIABLE_40 prefix="<<prefix<<" PASS\n";
} catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
