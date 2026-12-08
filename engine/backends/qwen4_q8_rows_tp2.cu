#include "qwen4_q8_rows_tp2.hpp"
#include "qwen4_dense_cuda.hpp"
#include <cuda_runtime.h>
#include <array>
#include <stdexcept>
#include <string>
namespace sm120 {
namespace {
void ck(cudaError_t s,const char* where){if(s!=cudaSuccess)throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(s));}
struct Device {int old; explicit Device(int d){ck(cudaGetDevice(&old),"get device");ck(cudaSetDevice(d),"set device");}~Device(){cudaSetDevice(old);}};
}
struct Qwen4CudaQ8RowsTp2::Storage {
 std::array<std::unique_ptr<Qwen4CudaDense>,2> matrix; size_t rows=0,columns=0;
 float *remote_input=nullptr,*local_input=nullptr,*output=nullptr; cudaStream_t input_stream=nullptr,gather_stream=nullptr;
 cudaEvent_t input_ready=nullptr,local_input_ready=nullptr,gather_ready=nullptr; bool failed=false,submitted=false;
#ifdef SM120_F024A2_INJECT
 bool inject=false;
#endif
 void drain() noexcept {int old=0;if(cudaGetDevice(&old)!=cudaSuccess)return;for(int i=0;i<2;++i){cudaSetDevice(i);if(matrix[i])matrix[i]->synchronize();if(i==1&&input_stream)cudaStreamSynchronize(input_stream);if(i==0&&gather_stream)cudaStreamSynchronize(gather_stream);}cudaSetDevice(old);}
 ~Storage() noexcept {drain();int old=0;if(cudaGetDevice(&old)!=cudaSuccess)return;
  if(cudaSetDevice(1)==cudaSuccess){if(input_ready)cudaEventDestroy(input_ready);if(input_stream)cudaStreamDestroy(input_stream);cudaFree(remote_input);}
  if(cudaSetDevice(0)==cudaSuccess){if(local_input_ready)cudaEventDestroy(local_input_ready);if(gather_ready)cudaEventDestroy(gather_ready);if(gather_stream)cudaStreamDestroy(gather_stream);cudaFree(local_input);cudaFree(output);}
  cudaSetDevice(old);
 }
};
Qwen4CudaQ8RowsTp2::Qwen4CudaQ8RowsTp2(const Qwen4Weights::Q8Rows& w):state_(std::make_unique<Storage>()){
 if(!w.rows||w.rows%2||!w.columns)throw std::invalid_argument("invalid Q8 output shard geometry");auto& s=*state_;s.rows=w.rows;s.columns=w.columns;
 for(int i=0;i<2;++i){Device d(i);int capable=0;ck(cudaDeviceCanAccessPeer(&capable,i,1-i),"check P2P");if(!capable)throw std::runtime_error("Q8 row TP2 requires P2P");auto status=cudaDeviceEnablePeerAccess(1-i,0);if(status==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();else ck(status,"enable P2P");
  auto rows=Qwen4Weights::q8_row_shard(w,i*w.rows/2,(i+1)*w.rows/2);s.matrix[i]=std::make_unique<Qwen4CudaDense>(i,rows.rows,rows.columns,rows.code_stride,rows.scale_stride,rows.codes,rows.scales);
  if(i==1){ck(cudaStreamCreateWithFlags(&s.input_stream,cudaStreamNonBlocking),"create input stream");ck(cudaEventCreateWithFlags(&s.input_ready,cudaEventDisableTiming),"create input event");ck(cudaMalloc(&s.remote_input,w.columns*sizeof(float)),"allocate peer input");}
  else {ck(cudaStreamCreateWithFlags(&s.gather_stream,cudaStreamNonBlocking),"create gather stream");ck(cudaEventCreateWithFlags(&s.gather_ready,cudaEventDisableTiming),"create gather event");ck(cudaMalloc(&s.output,w.rows*sizeof(float)),"allocate gathered output");}
 }
}
Qwen4CudaQ8RowsTp2::~Qwen4CudaQ8RowsTp2()=default;
Qwen4DeviceActivation Qwen4CudaQ8RowsTp2::project(Qwen4DeviceActivation input){auto& s=*state_;
 if(s.failed)throw std::logic_error("Q8 row TP2 needs reconstruction after failure");if(!input.data||!input.ready||input.device!=0||input.size!=s.columns)throw std::invalid_argument("invalid Q8 row TP2 input");
 {Device d(0);cudaPointerAttributes a{};auto status=cudaPointerGetAttributes(&a,input.data);if(status!=cudaSuccess){cudaGetLastError();throw std::invalid_argument("invalid Q8 row TP2 pointer");}if(a.type!=cudaMemoryTypeDevice||a.device!=0)throw std::invalid_argument("Q8 row TP2 input is not on GPU0");}
 try {
  {Device d(1);if(s.submitted)ck(cudaStreamWaitEvent(s.input_stream,s.gather_ready,0),"wait peer input reuse");ck(cudaStreamWaitEvent(s.input_stream,static_cast<cudaEvent_t>(input.ready),0),"wait input producer");
#ifdef SM120_F024A2_INJECT
   if(s.inject){s.inject=false;ck(cudaMemcpyPeerAsync(nullptr,1,input.data,0,s.columns*sizeof(float),s.input_stream),"injected invalid peer copy");throw std::logic_error("invalid peer copy unexpectedly succeeded");}
#endif
   ck(cudaMemcpyPeerAsync(s.remote_input,1,input.data,0,s.columns*sizeof(float),s.input_stream),"copy peer input");ck(cudaEventRecord(s.input_ready,s.input_stream),"record input");}
  const std::array a{s.matrix[0].get()},b{s.matrix[1].get()};auto left=Qwen4CudaDense::project_device_group(a,input).front();auto right=Qwen4CudaDense::project_device_group(b,{s.remote_input,s.columns,1,s.input_ready}).front();
  {Device d(0);ck(cudaStreamWaitEvent(s.gather_stream,static_cast<cudaEvent_t>(left.ready),0),"wait local output");ck(cudaStreamWaitEvent(s.gather_stream,static_cast<cudaEvent_t>(right.ready),0),"wait peer output");ck(cudaMemcpyAsync(s.output,left.data,s.rows/2*sizeof(float),cudaMemcpyDeviceToDevice,s.gather_stream),"copy local rows");ck(cudaMemcpyPeerAsync(s.output+s.rows/2,0,right.data,1,s.rows/2*sizeof(float),s.gather_stream),"copy peer rows");ck(cudaEventRecord(s.gather_ready,s.gather_stream),"record gathered output");}
  s.matrix[0]->wait_for_consumer({s.output,s.rows,0,s.gather_ready});s.matrix[1]->wait_for_consumer({nullptr,0,1,s.gather_ready});s.submitted=true;
 }catch(...){s.failed=true;s.drain();throw;}return {s.output,s.rows,0,s.gather_ready};
}
Qwen4DeviceActivation Qwen4CudaQ8RowsTp2::project_sharded(Qwen4DeviceActivation left, Qwen4DeviceActivation right){
 auto& s=*state_;
 if(s.failed)throw std::logic_error("Q8 row TP2 needs reconstruction after failure");
 if(s.columns%2 || !left.data || !right.data || !left.ready || !right.ready || left.device!=0 || right.device!=1 || left.size!=s.columns/2 || right.size!=s.columns/2)
  throw std::invalid_argument("invalid sharded Q8 row TP2 input");
 for (const auto& input : {left,right}) {
  Device d(input.device); cudaPointerAttributes a{}; auto status=cudaPointerGetAttributes(&a,input.data);
  if(status!=cudaSuccess){cudaGetLastError();throw std::invalid_argument("invalid sharded Q8 input pointer");}
  if(a.type!=cudaMemoryTypeDevice||a.device!=input.device)throw std::invalid_argument("sharded Q8 input belongs to another GPU");
 }
 try {
  if (!s.local_input_ready) { Device d(0); ck(cudaEventCreateWithFlags(&s.local_input_ready,cudaEventDisableTiming),"create local input event"); ck(cudaMalloc(&s.local_input,s.columns*sizeof(float)),"allocate local input"); }
  const size_t bytes=s.columns/2*sizeof(float);
  {Device d(1);if(s.submitted)ck(cudaStreamWaitEvent(s.input_stream,s.gather_ready,0),"wait peer input reuse");
   ck(cudaStreamWaitEvent(s.input_stream,static_cast<cudaEvent_t>(left.ready),0),"wait left producer");
   ck(cudaStreamWaitEvent(s.input_stream,static_cast<cudaEvent_t>(right.ready),0),"wait right producer");
#ifdef SM120_F024A2_INJECT
   if(s.inject){s.inject=false;ck(cudaMemcpyPeerAsync(nullptr,1,left.data,0,bytes,s.input_stream),"injected invalid sharded peer copy");throw std::logic_error("invalid peer copy unexpectedly succeeded");}
#endif
   ck(cudaMemcpyPeerAsync(s.remote_input,1,left.data,0,bytes,s.input_stream),"copy left input to GPU1");
   ck(cudaMemcpyAsync(s.remote_input+s.columns/2,right.data,bytes,cudaMemcpyDeviceToDevice,s.input_stream),"copy right input locally");
   ck(cudaEventRecord(s.input_ready,s.input_stream),"record GPU1 input");}
  {Device d(0);ck(cudaStreamWaitEvent(s.gather_stream,static_cast<cudaEvent_t>(left.ready),0),"wait local producer");
   ck(cudaStreamWaitEvent(s.gather_stream,static_cast<cudaEvent_t>(right.ready),0),"wait peer producer");
   ck(cudaMemcpyAsync(s.local_input,left.data,bytes,cudaMemcpyDeviceToDevice,s.gather_stream),"copy left input locally");
   ck(cudaMemcpyPeerAsync(s.local_input+s.columns/2,0,right.data,1,bytes,s.gather_stream),"copy right input to GPU0");
   ck(cudaEventRecord(s.local_input_ready,s.gather_stream),"record GPU0 input");}
  const std::array a{s.matrix[0].get()},b{s.matrix[1].get()};
  auto lo=Qwen4CudaDense::project_device_group(a,{s.local_input,s.columns,0,s.local_input_ready}).front();
  auto hi=Qwen4CudaDense::project_device_group(b,{s.remote_input,s.columns,1,s.input_ready}).front();
  {Device d(0);ck(cudaStreamWaitEvent(s.gather_stream,static_cast<cudaEvent_t>(lo.ready),0),"wait local output");
   ck(cudaStreamWaitEvent(s.gather_stream,static_cast<cudaEvent_t>(hi.ready),0),"wait peer output");
   ck(cudaMemcpyAsync(s.output,lo.data,s.rows/2*sizeof(float),cudaMemcpyDeviceToDevice,s.gather_stream),"copy local rows");
   ck(cudaMemcpyPeerAsync(s.output+s.rows/2,0,hi.data,1,s.rows/2*sizeof(float),s.gather_stream),"copy peer rows");
   ck(cudaEventRecord(s.gather_ready,s.gather_stream),"record gathered output");}
  s.matrix[0]->wait_for_consumer({s.output,s.rows,0,s.gather_ready});
  s.matrix[1]->wait_for_consumer({nullptr,0,1,s.gather_ready});s.submitted=true;
 }catch(...){s.failed=true;s.drain();throw;}
 return {s.output,s.rows,0,s.gather_ready};
}
void Qwen4CudaQ8RowsTp2::wait_for_consumer(Qwen4DeviceActivation c){auto& s=*state_;if(s.failed)throw std::logic_error("Q8 row TP2 needs reconstruction");if(c.device!=0||!c.ready)throw std::invalid_argument("invalid Q8 row consumer");try{Device d(0);ck(cudaStreamWaitEvent(s.gather_stream,static_cast<cudaEvent_t>(c.ready),0),"wait Q8 row consumer");}catch(...){s.failed=true;s.drain();throw;}}
void Qwen4CudaQ8RowsTp2::synchronize() noexcept {state_->drain();}
#ifdef SM120_F024A2_INJECT
void Qwen4CudaQ8RowsTp2::inject_p2p_error_once(){state_->inject=true;}
#endif
}
