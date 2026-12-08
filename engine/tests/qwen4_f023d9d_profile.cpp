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
 graph.step(78768);sm120::Qwen4Head head(pack);sm120::Qwen4TokenPolicy policy(pack);const size_t rows=head.projection().rows;
 sm120::Qwen4CudaHead left(head,0,0,rows/2),right(head,1,rows/2,rows-rows/2);left.set_public_ids(policy.public_ids);right.set_public_ids(policy.public_ids);right.enable_resident(left);
 struct Host {sm120::Qwen4Head& h;sm120::Qwen4CudaHead& a;sm120::Qwen4CudaHead& b;std::vector<float> forward(const std::vector<float>& r){auto x=h.collapse(r);auto y=a.project(x),z=b.project(x);y.insert(y.end(),z.begin(),z.end());return y;}} host{head,left,right};
 const std::array<uint64_t,8> ids{5631,1725,56485,13,1900,271,13682,59};const std::array<int,8> parents{-1,0,0,1,2,3,4,0};
 const bool resident=std::getenv("SM120_F023D9D_RESIDENT_HEAD");for(int i=0;i<3;++i){auto warm=resident ? graph.tree_forward_resident(parents,ids,right,left,true) : graph.tree_forward(parents,ids,host);}
 sm120::qwen4_hc_peer_traffic_reset();
 if(cudaProfilerStart()!=0)throw std::runtime_error("cudaProfilerStart failed");
 auto start=std::chrono::steady_clock::now();auto result=resident ? graph.tree_forward_resident(parents,ids,right,left,true) : graph.tree_forward(parents,ids,host);
 auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
 if(cudaProfilerStop()!=0)throw std::runtime_error("cudaProfilerStop failed");
 const auto peer=sm120::qwen4_hc_peer_traffic();
 std::cout<<"peer_residual_copies="<<peer.copies<<" peer_residual_bytes="<<peer.bytes<<" ";
 std::cout<<"F023D9D_PROFILE nodes="<<(resident ? result.predictions.size() : result.logits.size())<<" ms="<<ms<<" PASS\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
