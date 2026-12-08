#include "../backends/qwen4_q8_rows_tp2.hpp"
#include "../backends/qwen4_dense_cuda.hpp"
#include <cuda_runtime.h>
#include <array>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace sm120;
static void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
int main(int argc,char** argv) try {
 if(argc!=3)throw std::invalid_argument("expected checkpoint and activation fixture");Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);auto w=pack.packed_q8_rows("text/layers/0/gdn/output",2048,4096);Qwen4CudaDense baseline(0,w.rows,w.columns,w.code_stride,w.scale_stride,w.codes,w.scales);Qwen4CudaQ8RowsTp2 tp(w);std::vector<float> input(w.columns);std::ifstream f(argv[2]);for(auto& x:input)if(!(f>>x))throw std::runtime_error("invalid activation fixture");
 check(cudaSetDevice(0));float *data=nullptr;cudaStream_t stream=nullptr;cudaEvent_t ready=nullptr,done=nullptr;check(cudaMalloc(&data,w.columns*sizeof(float)));check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));check(cudaEventCreateWithFlags(&done,cudaEventDisableTiming));check(cudaMemcpyAsync(data,input.data(),w.columns*sizeof(float),cudaMemcpyHostToDevice,stream));check(cudaEventRecord(ready,stream));
 auto run=[&](bool split){const auto start=std::chrono::steady_clock::now();Qwen4DeviceActivation out;if(split)out=tp.project({data,w.columns,0,ready});else{const std::array ptr{&baseline};out=Qwen4CudaDense::project_device_group(ptr,{data,w.columns,0,ready}).front();}check(cudaStreamWaitEvent(stream,static_cast<cudaEvent_t>(out.ready),0));check(cudaEventRecord(done,stream));if(split)tp.wait_for_consumer({data,1,0,done});else baseline.wait_for_consumer({data,1,0,done});check(cudaEventSynchronize(done));return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();};
 for(int i=0;i<8;++i){run(false);run(true);}for(int pair=0;pair<3;++pair){for(int order=0;order<2;++order){bool split=(pair%2)==order;double total=0;for(int i=0;i<32;++i)total+=run(split);std::cout<<"BENCH pair="<<pair<<" mode="<<(split?"rows_tp2":"historical")<<" mean_us="<<total/32<<" count=32\n";}}
 tp.synchronize();baseline.synchronize();check(cudaEventDestroy(done));check(cudaEventDestroy(ready));check(cudaStreamDestroy(stream));check(cudaFree(data));
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
