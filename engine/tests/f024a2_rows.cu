#include "../backends/qwen4_q8_rows_tp2.hpp"
#include "../backends/qwen4_dense_cuda.hpp"
#include <cuda_runtime.h>
#include <bit>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace sm120;
static void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
int main(int argc,char** argv) try {
 if(argc<3||argc>4)throw std::invalid_argument("expected checkpoint and activation fixture");
 Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);auto w=pack.packed_q8_rows("text/layers/0/gdn/output",2048,4096);
 auto a=Qwen4Weights::q8_row_shard(w,0,1024),b=Qwen4Weights::q8_row_shard(w,1024,2048);
 for(size_t row=0;row<w.rows;++row){const auto& x=row<1024?a:b;size_t local=row%1024;
  for(size_t c=0;c<w.code_stride;++c)if(w.codes[row*w.code_stride+c]!=x.codes[local*x.code_stride+c])throw std::runtime_error("Q8 code shard mismatch");
  for(size_t c=0;c<w.scale_stride;++c)if(w.scales[row*w.scale_stride+c]!=x.scales[local*x.scale_stride+c])throw std::runtime_error("Q8 scale shard mismatch");}
 std::vector<float> input(4096);std::ifstream f(argv[2]);for(auto& x:input)if(!(f>>x))throw std::runtime_error("missing fixture");
 Qwen4CudaDense reference(0,w.rows,w.columns,w.code_stride,w.scale_stride,w.codes,w.scales);auto expected=reference.forward(input);Qwen4CudaQ8RowsTp2 tp(w);
 check(cudaSetDevice(0));float* dev=nullptr;cudaStream_t stream=nullptr;cudaEvent_t ready=nullptr,consumed=nullptr;
 check(cudaMalloc(&dev,input.size()*sizeof(float)));check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));check(cudaEventCreateWithFlags(&consumed,cudaEventDisableTiming));
 check(cudaMemcpyAsync(dev,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice,stream));check(cudaEventRecord(ready,stream));
 bool invalid=false;try{(void)tp.project({dev,input.size(),1,ready});}catch(const std::invalid_argument&){invalid=true;}if(!invalid)throw std::runtime_error("wrong GPU accepted");
 for(int t=0;t<8;++t){auto out=tp.project({dev,input.size(),0,ready});check(cudaStreamWaitEvent(stream,static_cast<cudaEvent_t>(out.ready),0));std::vector<float> got(w.rows);check(cudaMemcpyAsync(got.data(),out.data,got.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));check(cudaEventRecord(consumed,stream));tp.wait_for_consumer({dev,1,0,consumed});check(cudaStreamSynchronize(stream));
  for(size_t i=0;i<got.size();++i)if(std::bit_cast<uint32_t>(got[i])!=std::bit_cast<uint32_t>(expected[i]))throw std::runtime_error("projection differs from GPU reference");}
 // The exact output-row kernel must accept the two resident GDN rank outputs.
 check(cudaSetDevice(1)); float* right=nullptr; cudaStream_t right_stream=nullptr; cudaEvent_t right_ready=nullptr;
 check(cudaMalloc(&right,input.size()/2*sizeof(float))); check(cudaStreamCreateWithFlags(&right_stream,cudaStreamNonBlocking));
 check(cudaEventCreateWithFlags(&right_ready,cudaEventDisableTiming));
 check(cudaMemcpyAsync(right,input.data()+input.size()/2,input.size()/2*sizeof(float),cudaMemcpyHostToDevice,right_stream));
 check(cudaEventRecord(right_ready,right_stream));
 for(int t=0;t<8;++t){
  auto out=tp.project_sharded({dev,input.size()/2,0,ready},{right,input.size()/2,1,right_ready});
  check(cudaSetDevice(0));check(cudaStreamWaitEvent(stream,static_cast<cudaEvent_t>(out.ready),0));
  std::vector<float> got(w.rows);check(cudaMemcpyAsync(got.data(),out.data,got.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));
  check(cudaEventRecord(consumed,stream));tp.wait_for_consumer({dev,1,0,consumed});check(cudaStreamSynchronize(stream));
  for(size_t i=0;i<got.size();++i)if(std::bit_cast<uint32_t>(got[i])!=std::bit_cast<uint32_t>(expected[i]))throw std::runtime_error("sharded input differs from GPU reference");
 }
 check(cudaSetDevice(1));check(cudaStreamSynchronize(right_stream));check(cudaEventDestroy(right_ready));check(cudaStreamDestroy(right_stream));check(cudaFree(right));check(cudaSetDevice(0));
#ifdef SM120_F024A2_INJECT
 if(argc==4){tp.inject_p2p_error_once();bool failed=false;try{(void)tp.project({dev,input.size(),0,ready});}catch(const std::runtime_error&){failed=true;}if(!failed)throw std::runtime_error("P2P injection did not fail");bool blocked=false;try{(void)tp.project({dev,input.size(),0,ready});}catch(const std::logic_error&){blocked=true;}if(!blocked)throw std::runtime_error("failed backend accepted input");
  Qwen4CudaQ8RowsTp2 recovered(w);auto out=recovered.project({dev,input.size(),0,ready});check(cudaStreamWaitEvent(stream,static_cast<cudaEvent_t>(out.ready),0));std::vector<float> got(w.rows);check(cudaMemcpyAsync(got.data(),out.data,got.size()*sizeof(float),cudaMemcpyDeviceToHost,stream));check(cudaStreamSynchronize(stream));for(size_t i=0;i<got.size();++i)if(std::bit_cast<uint32_t>(got[i])!=std::bit_cast<uint32_t>(expected[i]))throw std::runtime_error("reconstructed backend differs");recovered.synchronize();std::cout<<"F024A2 P2P API failure poison and reconstruction PASS\n";}
#endif
 tp.synchronize();check(cudaEventDestroy(consumed));check(cudaEventDestroy(ready));check(cudaStreamDestroy(stream));check(cudaFree(dev));
 std::cout<<"F024A2 real Q8 row shards, 8 projections and invalid input recovery: bitwise PASS\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
