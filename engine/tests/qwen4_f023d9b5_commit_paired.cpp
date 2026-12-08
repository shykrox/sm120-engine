#include "../runtime/qwen4_inference.hpp"
#include "../backends/qwen4_head_cuda.hpp"
#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
int main(int argc,char** argv) try {
 if(argc!=3)throw std::invalid_argument("expected PACK PREFIX");
 const size_t prefix=std::stoull(argv[2]);
 if(!prefix||prefix>8192)throw std::invalid_argument("invalid prefix");
 sm120::Qwen4Weights pack(argv[1],sm120::Qwen4Weights::Tensor::embedding);std::vector<size_t> p0,p1;for(size_t i=0;i<40;++i)(i%2?p1:p0).push_back(i);
 sm120::Qwen4CudaExperts a(pack,0,p0,true),b(pack,1,p1,true);sm120::Qwen4CpuGraph graph(pack,40,&a,&b,true,true,true,false);
 graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);graph.use_cuda_device_route(false,true);graph.use_cuda_residuals();graph.use_cuda_gdn_device();graph.use_cuda_qsa_tp2(prefix+16,true);
 const std::array<uint64_t,4> history{2229,5631,1725,13};for(size_t i=0;i<prefix;++i)graph.step(history[i%history.size()]);
 auto root=graph.checkpoint();const std::array<uint64_t,8> ids{5631,1725,56485,13,1900,271,13682,59};const std::array<int,8> parents{-1,0,0,1,2,3,4,0};const std::array<size_t,4> path{0,2,4,6};
 for(auto slot:path)graph.step(ids[slot]);
 auto expected=graph.checkpoint();auto caches=graph.read_valid_qsa_caches();graph.restore_benchmark_prefix(root);
 sm120::Qwen4Head head(pack);sm120::Qwen4CudaHead cuda_head(head,0);
 auto run=[&](int mode){
  unsetenv("SM120_F023D9B_HOST_QSA");if(mode)setenv("SM120_F023D9B4_OWNED","1",1);else unsetenv("SM120_F023D9B4_OWNED");
  if(mode==2){setenv("SM120_F023D9B5_SCRATCH","1",1);setenv("SM120_F023D9B5_POOL","1",1);}else{unsetenv("SM120_F023D9B5_SCRATCH");unsetenv("SM120_F023D9B5_POOL");}
  auto tx=graph.begin_tree_transaction(parents,ids,cuda_head);auto start=std::chrono::steady_clock::now();auto out=graph.commit_tree_transaction(tx,path);double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
  if(out.tokens.size()!=path.size()||!expected.bitwise_equivalent(graph.checkpoint())||graph.read_valid_qsa_caches()!=caches)throw std::runtime_error("paired commit state mismatch");
  graph.restore_benchmark_prefix(root);return ms;
 };
 for(int mode=0;mode<3;++mode)(void)run(mode);
 std::array<std::array<double,3>,3> ms{};
 for(size_t t=0;t<3;++t){if(t%2){ms[2][t]=run(2);ms[1][t]=run(1);ms[0][t]=run(0);}else{ms[0][t]=run(0);ms[1][t]=run(1);ms[2][t]=run(2);}}
 std::cout<<"F023D9B5_COMMIT prefix="<<prefix;for(size_t m=0;m<3;++m)std::cout<<" mode"<<m<<"_ms="<<ms[m][0]<<","<<ms[m][1]<<","<<ms[m][2];std::cout<<" PASS\n";
} catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
