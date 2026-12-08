#include "qwen4_gdn_input_tp2.hpp"
#include "qwen4_dense_cuda.hpp"
#include "../model_formats/qwen4_weights.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
namespace sm120 {
namespace {
void ck(cudaError_t s,const char* where){if(s!=cudaSuccess)throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(s));}
struct Device {int old; explicit Device(int d){ck(cudaGetDevice(&old),"get device");ck(cudaSetDevice(d),"set device");}~Device(){cudaSetDevice(old);}};
}
struct Qwen4CudaGdnInputTp2::Storage {
 size_t hidden=0; std::array<std::array<std::unique_ptr<Qwen4CudaDense>,6>,2> matrix;
 float* peer=nullptr; cudaStream_t stream=nullptr; cudaEvent_t ready=nullptr; bool failed=false,submitted=false;
 void drain() noexcept {int old=0;if(cudaGetDevice(&old)!=cudaSuccess)return;for(int r=0;r<2;++r){cudaSetDevice(r);for(auto& x:matrix[r])if(x)x->synchronize();if(r==1&&stream)cudaStreamSynchronize(stream);}cudaSetDevice(old);}
 ~Storage() noexcept {drain();int old=0;if(cudaGetDevice(&old)!=cudaSuccess)return;if(cudaSetDevice(1)==cudaSuccess){if(ready)cudaEventDestroy(ready);if(stream)cudaStreamDestroy(stream);cudaFree(peer);}cudaSetDevice(old);}
};
Qwen4CudaGdnInputTp2::Qwen4CudaGdnInputTp2(Qwen4Weights& pack,size_t hidden,size_t kw,size_t vw,size_t heads):state_(std::make_unique<Storage>()){
 if(!hidden||!kw||!vw||!heads||kw%2||vw%2||heads%2)throw std::invalid_argument("invalid GDN input shard geometry");
 auto& s=*state_;s.hidden=hidden;
 const std::array<const char*,6> names{"a_projection","b_projection","query","key","value","z"};
 const std::array<size_t,6> rows{heads,heads,kw,kw,vw,vw};
 for(size_t i=0;i<names.size();++i){auto whole=pack.packed_q8_rows(std::string("text/layers/0/gdn/")+names[i],rows[i],hidden);
  for(int rank=0;rank<2;++rank){auto part=Qwen4Weights::q8_row_shard(whole,rank*rows[i]/2,(rank+1)*rows[i]/2);
   s.matrix[rank][i]=std::make_unique<Qwen4CudaDense>(rank,part.rows,part.columns,part.code_stride,part.scale_stride,part.codes,part.scales);}}
 {Device d(1);int capable=0;ck(cudaDeviceCanAccessPeer(&capable,1,0),"check GDN peer access");if(!capable)throw std::runtime_error("GDN TP2 requires P2P");
  auto status=cudaDeviceEnablePeerAccess(0,0);if(status==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();else ck(status,"enable GDN peer access");
  ck(cudaStreamCreateWithFlags(&s.stream,cudaStreamNonBlocking),"create GDN input stream");ck(cudaEventCreateWithFlags(&s.ready,cudaEventDisableTiming),"create GDN input event");ck(cudaMalloc(&s.peer,hidden*sizeof(float)),"allocate GDN peer input");}
}
Qwen4CudaGdnInputTp2::~Qwen4CudaGdnInputTp2()=default;
std::array<std::array<Qwen4DeviceActivation,6>,2> Qwen4CudaGdnInputTp2::project(Qwen4DeviceActivation input){
 auto& s=*state_;if(s.failed)throw std::logic_error("GDN input TP2 needs reconstruction");
 if(!input.data||!input.ready||input.device!=0||input.size!=s.hidden)throw std::invalid_argument("invalid GDN TP2 input");
 {Device d(0);cudaPointerAttributes a{};auto status=cudaPointerGetAttributes(&a,input.data);if(status!=cudaSuccess){cudaGetLastError();throw std::invalid_argument("invalid GDN TP2 input pointer");}if(a.type!=cudaMemoryTypeDevice||a.device!=0)throw std::invalid_argument("GDN TP2 input must belong to GPU0");}
 try{
  {Device d(1);ck(cudaStreamWaitEvent(s.stream,static_cast<cudaEvent_t>(input.ready),0),"wait GDN input producer");
   ck(cudaMemcpyPeerAsync(s.peer,1,input.data,0,s.hidden*sizeof(float),s.stream),"copy GDN input to GPU1");ck(cudaEventRecord(s.ready,s.stream),"record GDN input");}
  std::array<std::array<Qwen4DeviceActivation,6>,2> result;
  for(size_t rank=0;rank<2;++rank){std::array<const Qwen4CudaDense*,6> matrices;for(size_t i=0;i<6;++i)matrices[i]=s.matrix[rank][i].get();
   const auto view=rank?Qwen4DeviceActivation{s.peer,s.hidden,1,s.ready}:input;
   auto outputs=Qwen4CudaDense::project_device_group(matrices,view);std::copy(outputs.begin(),outputs.end(),result[rank].begin());}
  s.submitted=true;return result;
 }catch(...){s.failed=true;s.drain();throw;}
}
void Qwen4CudaGdnInputTp2::wait_for_consumers(const std::array<Qwen4DeviceActivation,2>& c){
 auto& s=*state_;if(s.failed||!s.submitted)throw std::logic_error("GDN input TP2 has no usable submission");
 for(int r=0;r<2;++r)if(c[r].device!=r||!c[r].ready)throw std::invalid_argument("invalid GDN input consumer");
 try{for(int r=0;r<2;++r)s.matrix[r][0]->wait_for_consumer(c[r]);
  Device d(1);ck(cudaStreamWaitEvent(s.stream,static_cast<cudaEvent_t>(c[1].ready),0),"wait GDN peer input consumer");
 }catch(...){s.failed=true;s.drain();throw;}
}
void Qwen4CudaGdnInputTp2::synchronize() noexcept {state_->drain();}
}
