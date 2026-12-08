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
 sm120::Qwen4TokenPolicy policy(pack); const size_t rows=head.projection().rows;
 sm120::Qwen4CudaHead left(head,0,0,rows/2),right(head,1,rows/2,rows-rows/2);
 left.set_public_ids(policy.public_ids);right.set_public_ids(policy.public_ids);right.enable_resident(left);
 for(size_t n=1;n<=8;++n){
  auto ps=std::span(parents).first(n);auto ts=std::span(ids).first(n);
  auto baseline=graph.tree_forward(ps,ts,cuda_head);
  auto full=graph.tree_forward_resident(ps,ts,right,left,false);
  auto compact=graph.tree_forward_resident(ps,ts,right,left,true);
  if(full.logits.size()!=n || compact.predictions.size()!=n)throw std::runtime_error("incorrect resident head count");
  for(size_t i=0;i<n;++i){
   if(!equal_bits(baseline.logits[i],full.logits[i]))throw std::runtime_error("diagnostic logits mismatch");
   if(compact.predictions[i]!=policy.greedy(baseline.logits[i]))throw std::runtime_error("greedy mismatch");
  }
  if(!root.bitwise_equivalent(graph.checkpoint())||graph.read_valid_qsa_caches()!=caches)throw std::runtime_error("prefix changed");
 }
 struct TransactionHead { sm120::Qwen4CudaHead& owner; sm120::Qwen4CudaHead& peer; sm120::Qwen4CudaHead& fallback;
   bool resident_tree_enabled() const { return true; }
   auto resident_tree_batch(sm120::Qwen4DeviceActivation x,size_t n,bool diagnostic) {return owner.evaluate_resident_batch(x,n,peer,!diagnostic);}
   std::vector<float> forward(const std::vector<float>& x) {return fallback.forward(x);}
 } transaction_head{right,left,cuda_head};
 graph.step(ids[0]);auto expected=graph.checkpoint();auto expected_caches=graph.read_valid_qsa_caches();graph.restore_benchmark_prefix(root);
 {
  auto first=graph.begin_tree_transaction(parents,ids,transaction_head);
  auto second=graph.begin_tree_transaction(parents,ids,transaction_head);
  auto third=graph.begin_tree_transaction(parents,ids,transaction_head);
  if(first.result().predictions.size()!=ids.size() || !first.result().logits.empty())throw std::runtime_error("transaction is not compact");
  auto committed=graph.commit_tree_transaction(second,std::array<size_t,1>{0});
  if(committed.predictions.size()!=1 || !committed.logits.empty() || !expected.bitwise_equivalent(graph.checkpoint()) || expected_caches!=graph.read_valid_qsa_caches())throw std::runtime_error("compact commit mismatch");
  for(auto* stale:{&first,&third}) {bool rejected=false;try{(void)graph.commit_tree_transaction(*stale,std::array<size_t,1>{0});}catch(const std::invalid_argument&){rejected=true;}if(!rejected)throw std::runtime_error("stale compact transaction accepted");}
 }
 graph.restore_benchmark_prefix(root);
 struct HostHead { sm120::Qwen4Head& head; sm120::Qwen4CudaHead& left; sm120::Qwen4CudaHead& right;
   std::vector<float> forward(const std::vector<float>& residual) {auto x=head.collapse(residual);auto a=left.project(x),b=right.project(x);a.insert(a.end(),b.begin(),b.end());return a;}
 } host{head,left,right};
 auto run=[&](bool resident) {auto start=std::chrono::steady_clock::now();
  auto result=resident ? graph.tree_forward_resident(parents,ids,right,left,true) : graph.tree_forward(parents,ids,host);
  auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  std::vector<uint64_t> predictions;if(resident)predictions=result.predictions;else for(auto& row:result.logits)predictions.push_back(policy.greedy(row));
  return std::pair{elapsed,predictions};};
 for(int i=0;i<3;++i){(void)run(false);(void)run(true);}
 std::array<double,3> before{},after{};
 for(size_t i=0;i<3;++i){auto a=run(i%2!=0),b=run(i%2==0);auto& old=i%2?b:a;auto& next=i%2?a:b;
  if(old.second!=next.second)throw std::runtime_error("paired predictions differ");before[i]=old.first;after[i]=next.first;}
 std::cout<<"F023D9D_PAIRED prefix="<<prefix<<" base_ms="<<before[0]<<","<<before[1]<<","<<before[2]<<" resident_ms="<<after[0]<<","<<after[1]<<","<<after[2]<<" PASS\n";
 std::cout<<"F023D9D_HEAD prefix="<<prefix<<" nodes=1..8 PASS\n";
} catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
