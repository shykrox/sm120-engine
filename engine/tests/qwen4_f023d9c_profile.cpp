#include "../runtime/qwen4_inference.hpp"
#include "../backends/qwen4_head_cuda.hpp"
#include <array>
#include <chrono>
#include <iostream>
extern "C" int cudaProfilerStart();
extern "C" int cudaProfilerStop();
int main(int argc,char** argv) try {
 if(argc!=2)throw std::invalid_argument("expected PACK");
 sm120::Qwen4Weights pack(argv[1],sm120::Qwen4Weights::Tensor::embedding);
 std::vector<size_t> p0,p1;for(size_t i=0;i<40;++i)(i%2?p1:p0).push_back(i);
 sm120::Qwen4CudaExperts a(pack,0,p0,true),b(pack,1,p1,true);
 sm120::Qwen4CpuGraph graph(pack,40,&a,&b,true,true,true,false);
 graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);graph.use_cuda_device_route(false,true);
 graph.use_cuda_residuals();graph.use_cuda_gdn_device();graph.use_cuda_qsa_tp2(32,true);
 graph.step(78768);sm120::Qwen4Head head(pack);sm120::Qwen4CudaHead cuda_head(head,0);
 const std::array<uint64_t,8> ids{5631,1725,56485,13,1900,271,13682,59};const std::array<int,8> parents{-1,0,0,1,2,3,4,0};
 for(int i=0;i<3;++i){auto warm=graph.tree_forward(parents,ids,cuda_head);}
 sm120::qwen4_hc_peer_traffic_reset();
 if(cudaProfilerStart()!=0)throw std::runtime_error("cudaProfilerStart failed");
 auto start=std::chrono::steady_clock::now();auto result=graph.tree_forward(parents,ids,cuda_head);
 auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
 if(cudaProfilerStop()!=0)throw std::runtime_error("cudaProfilerStop failed");
 const auto peer=sm120::qwen4_hc_peer_traffic();
 std::cout<<"peer_residual_copies="<<peer.copies<<" peer_residual_bytes="<<peer.bytes<<" ";
 std::cout<<"F023D9C_PROFILE nodes="<<result.logits.size()<<" ms="<<ms<<" PASS\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
