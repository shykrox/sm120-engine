#include "../backends/qwen4_q8_tp2_runtime.hpp"
#include "../model_formats/qwen4_weights.hpp"
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace sm120;
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
int main(int argc,char** argv) try {
 if(argc!=3)throw std::invalid_argument("expected checkpoint and activation fixture");
 Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);auto whole=pack.packed_q8_rows("text/layers/0/gdn/output",2048,4096);
 auto first=Qwen4Weights::q8_column_shard(whole,0,2048),second=Qwen4Weights::q8_column_shard(whole,2048,4096);
 for(size_t row=0;row<whole.rows;++row) for(size_t rank=0;rank<2;++rank){const auto& shard=rank?second:first;
  for(size_t c=0;c<shard.columns;++c)if(shard.codes[row*shard.code_stride+c]!=whole.codes[row*whole.code_stride+rank*2048+c])throw std::runtime_error("Q8 shard code reconstruction differs");
  for(size_t c=0;c<shard.scale_stride;++c)if(shard.scales[row*shard.scale_stride+c]!=whole.scales[row*whole.scale_stride+rank*shard.scale_stride+c])throw std::runtime_error("Q8 shard scale reconstruction differs");}
 auto view=[](const auto& w){return Qwen4Q8Tp2Shard{w.rows,w.columns,w.code_stride,w.scale_stride,w.codes,w.scales};};
 Qwen4CudaQ8Tp2 projection(view(first),view(second));
 std::vector<float> input(4096);std::ifstream file(argv[2]);for(auto& x:input)if(!(file>>x))throw std::runtime_error("invalid fixture");
 check(cudaSetDevice(0));float* data=nullptr;cudaStream_t stream=nullptr;cudaEvent_t ready=nullptr;
 check(cudaMalloc(&data,input.size()*sizeof(float)));check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
 check(cudaMemcpyAsync(data,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice,stream));check(cudaEventRecord(ready,stream));
 auto result=projection.project({data,input.size(),0,ready});
 check(cudaStreamWaitEvent(stream,static_cast<cudaEvent_t>(result.sum.ready),0));
 std::vector<float> sum(2048),rounded(2048);check(cudaMemcpyAsync(sum.data(),result.sum.data,sum.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
 check(cudaMemcpyAsync(rounded.data(),result.rounded.data,rounded.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));check(cudaEventRecord(ready,stream));
 projection.wait_for_consumers({data,1,0,ready},{data,1,0,ready});check(cudaStreamSynchronize(stream));
 double squared=0,base=0,maxerr=0,maxref=0;size_t changed=0;
 for(size_t row=0;row<whole.rows;++row){double expected=0;for(size_t c=0;c<whole.columns;++c){size_t off=row*whole.scale_stride+2*(c/32);unsigned short bits=whole.scales[off]|(unsigned(whole.scales[off+1])<<8);float scale=__half2float(__ushort_as_half(bits));expected+=double(std::bit_cast<int8_t>(whole.codes[row*whole.code_stride+c]))*double(scale)*double(input[c]);}
  double delta=double(sum[row])-expected;squared+=delta*delta;base+=expected*expected;maxerr=std::max(maxerr,std::abs(delta));maxref=std::max(maxref,std::abs(expected));
  const float bf=__bfloat162float(__float2bfloat16_rn(sum[row]));changed+=std::bit_cast<uint32_t>(bf)!=std::bit_cast<uint32_t>(rounded[row]);}
 const double rel=std::sqrt(squared/base);if(changed||rel>1e-3||maxerr>1e-4+1e-3*maxref)throw std::runtime_error("F012 numerical gate failed");
 auto second_output=projection.project({data,input.size(),0,ready});check(cudaStreamWaitEvent(stream,static_cast<cudaEvent_t>(second_output.rounded.ready),0));
 std::vector<float> replay(2048);check(cudaMemcpyAsync(replay.data(),second_output.rounded.data,replay.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
 for(size_t i=0;i<replay.size();++i)if(std::bit_cast<uint32_t>(replay[i])!=std::bit_cast<uint32_t>(rounded[i]))throw std::runtime_error("replay differs");
 // Two submissions with distinct inputs and no host synchronization. The
 // first downstream copy must finish before either rank can reuse its scratch.
 float* negative=nullptr;cudaEvent_t other_ready=nullptr,consumer=nullptr;
 check(cudaMalloc(&negative,input.size()*sizeof(float)));check(cudaEventCreateWithFlags(&other_ready,cudaEventDisableTiming));check(cudaEventCreateWithFlags(&consumer,cudaEventDisableTiming));
 std::vector<float> neg=input;for(auto& x:neg)x=-x;
 check(cudaMemcpyAsync(negative,neg.data(),neg.size()*sizeof(float),cudaMemcpyHostToDevice,stream));check(cudaEventRecord(other_ready,stream));
 auto prior=projection.project({data,input.size(),0,ready});check(cudaStreamWaitEvent(stream,static_cast<cudaEvent_t>(prior.rounded.ready),0));
 std::vector<float> asynchronous(2048),negative_output(2048);
 check(cudaMemcpyAsync(asynchronous.data(),prior.rounded.data,asynchronous.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));check(cudaEventRecord(consumer,stream));
 projection.wait_for_consumers({data,1,0,consumer},{data,1,0,consumer});
 auto next=projection.project({negative,input.size(),0,other_ready});check(cudaStreamWaitEvent(stream,static_cast<cudaEvent_t>(next.rounded.ready),0));
 check(cudaMemcpyAsync(negative_output.data(),next.rounded.data,negative_output.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));
 for(size_t i=0;i<asynchronous.size();++i){if(std::bit_cast<uint32_t>(asynchronous[i])!=std::bit_cast<uint32_t>(rounded[i]))throw std::runtime_error("asynchronous consumer overwritten");
  if(negative_output[i]!=-rounded[i])throw std::runtime_error("asynchronous second input differs");}
 check(cudaEventDestroy(consumer));check(cudaEventDestroy(other_ready));check(cudaFree(negative));
 bool invalid=false;try {(void)projection.project({data,input.size(),1,ready});}catch(const std::invalid_argument&){invalid=true;}if(!invalid)throw std::runtime_error("wrong device accepted");
 projection.synchronize_checked();check(cudaEventDestroy(ready));check(cudaStreamDestroy(stream));check(cudaFree(data));
 std::cout<<"F024 Q8 resident TP2 FP64_l2="<<rel<<" max_abs="<<maxerr<<" limit="<<1e-4+1e-3*maxref<<" replay=exact PASS\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
