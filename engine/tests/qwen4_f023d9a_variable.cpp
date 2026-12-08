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
 sm120::Qwen4Weights pack(argv[1],sm120::Qwen4Weights::Tensor::embedding);const std::array<size_t,2> p0{0,2};const std::array<size_t,1> p1{1};
 sm120::Qwen4CudaExperts rank0(pack,0,p0,true),rank1(pack,1,p1,true);sm120::Qwen4CpuGraph graph(pack,3,&rank0,&rank1,true,true,true,false);
 graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);graph.use_cuda_device_route(false,true);graph.use_cuda_residuals();graph.use_cuda_gdn_device();
 const std::array<uint64_t,4> history{2229,5631,1725,13};for(size_t i=0;i<prefix;++i)graph.step(history[i%history.size()]);
 auto root=graph.checkpoint();const auto position=graph.position();const std::array<uint64_t,8> ids{5631,1725,56485,13,1900,271,13682,59};const std::array<int,8> parents{-1,0,0,1,2,3,4,0};

 for(size_t n=1;n<=8;++n)for(bool linear:{false,true}) {
  auto p=parents;if(linear)for(size_t i=1;i<n;++i)p[i]=int(i-1);
  auto ps=std::span(p).first(n);auto ts=std::span(ids).first(n);
  setenv("SM120_F023D9A_HOST_ROOT","1",1);auto old=graph.tree_three_gdn_layers(ps,ts);
  unsetenv("SM120_F023D9A_HOST_ROOT");auto now=graph.tree_three_gdn_layers(ps,ts);
  for(size_t l=0;l<3;++l)for(size_t node=0;node<n;++node) {
   if(!equal_bits(old.layers[l].residuals[node],now.layers[l].residuals[node]) ||
      !equal_bits(sm120::qwen4_snapshot_read(old.layers[l].recurrent[node]),sm120::qwen4_snapshot_read(now.layers[l].recurrent[node])) ||
      !equal_bits(sm120::qwen4_snapshot_read(old.layers[l].convolution[node]),sm120::qwen4_snapshot_read(now.layers[l].convolution[node])))
       throw std::runtime_error("variable tree differs n="+std::to_string(n));
  }
  if(old.ple_states!=now.ple_states || !root.bitwise_equivalent(graph.checkpoint()))throw std::runtime_error("variable tree altered prefix");
 }
 std::cout<<"F023D9A_VARIABLE nodes=1..8 linear_and_branch exact PASS\n";

 {
  auto first=graph.tree_three_gdn_layers(parents,ids);
  const auto saved=sm120::qwen4_snapshot_read(first.layers[0].recurrent[0]);
  auto second=graph.tree_three_gdn_layers(parents,ids);
  auto third=graph.tree_three_gdn_layers(parents,ids);
  if(!equal_bits(saved,sm120::qwen4_snapshot_read(first.layers[0].recurrent[0])) ||
     !equal_bits(first.layers[0].residuals[0],third.layers[0].residuals[0]))
   throw std::runtime_error("snapshot pool replacement invalidated prior transaction");
 }
 std::cout<<"F023D9A_THREE_LIVE pool_replacement exact PASS\n";
 const auto tree=graph.tree_three_gdn_layers(parents,ids);if(graph.position()!=position||!root.bitwise_equivalent(graph.checkpoint()))throw std::runtime_error("tree changed prefix");
 sm120::Qwen4ResidentResidualTrace trace{};graph.observe_resident_residuals(trace);
 for(size_t node=0;node<ids.size();++node){graph.restore_benchmark_prefix(root);std::vector<size_t> path;for(int cursor=int(node);cursor>=0;cursor=parents[size_t(cursor)])path.push_back(size_t(cursor));std::ranges::reverse(path);
  for(size_t slot:path){trace.position=graph.position();trace.layers.clear();trace.attention.clear();graph.step(ids[slot]);}
  if(trace.layers.size()!=3)throw std::runtime_error("missing real per-layer residuals");
  for(size_t layer=0;layer<3;++layer){if(sm120::qwen4_snapshot_device(tree.layers[layer].recurrent[node])!=int(layer%2)||sm120::qwen4_snapshot_device(tree.layers[layer].convolution[node])!=int(layer%2))throw std::runtime_error("snapshot on wrong GPU");if(!equal_bits(trace.layers[layer],tree.layers[layer].residuals[node]))throw std::runtime_error("residual mismatch layer="+std::to_string(layer)+" node="+std::to_string(node));auto state=graph.layer_gdn_values(layer);if(!equal_bits(state.first,sm120::qwen4_snapshot_read(tree.layers[layer].recurrent[node]))||!equal_bits(state.second,sm120::qwen4_snapshot_read(tree.layers[layer].convolution[node])))throw std::runtime_error("state mismatch layer="+std::to_string(layer)+" node="+std::to_string(node));}
  if(graph.ple_tree_state()!=tree.ple_states[node])throw std::runtime_error("PLE state mismatch node="+std::to_string(node));
 }
 graph.restore_benchmark_prefix(root);auto bad=ids;bad.back()=UINT64_MAX;bool rejected=false;try{(void)graph.tree_three_gdn_layers(parents,bad);}catch(const std::exception&){rejected=true;}if(!rejected||graph.position()!=position||!root.bitwise_equivalent(graph.checkpoint()))throw std::runtime_error("error changed prefix");
 auto invalid_parents=parents;invalid_parents[4]=4;rejected=false;
 try{(void)graph.tree_three_gdn_layers(invalid_parents,ids);}catch(const std::invalid_argument&){rejected=true;}
 if(!rejected||graph.position()!=position||!root.bitwise_equivalent(graph.checkpoint()))throw std::runtime_error("invalid parent changed prefix");
 const auto again=graph.tree_three_gdn_layers(parents,ids);
 for(size_t layer=0;layer<3;++layer)for(size_t node=0;node<ids.size();++node){
  if(!equal_bits(tree.layers[layer].residuals[node],again.layers[layer].residuals[node])||
     !equal_bits(sm120::qwen4_snapshot_read(tree.layers[layer].recurrent[node]),sm120::qwen4_snapshot_read(again.layers[layer].recurrent[node]))||
     !equal_bits(sm120::qwen4_snapshot_read(tree.layers[layer].convolution[node]),sm120::qwen4_snapshot_read(again.layers[layer].convolution[node])))
   throw std::runtime_error("repeated tree differs");
 }
 if(tree.ple_states!=again.ple_states||graph.position()!=position||!root.bitwise_equivalent(graph.checkpoint()))throw std::runtime_error("repeated tree changed prefix");

 std::cout<<"F023D6_THREE_GDN_PLE prefix="<<prefix<<" layers=3 nodes=8 bitwise=1 prefix_preserved=1 PASS\n";
} catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
