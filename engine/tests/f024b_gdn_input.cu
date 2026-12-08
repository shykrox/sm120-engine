#include "../backends/qwen4_gdn_input_tp2.hpp"
#include "../backends/qwen4_dense_cuda.hpp"
#include "../model_formats/qwen4_weights.hpp"
#include <cuda_runtime.h>
#include <array>
#include <bit>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace sm120;
static void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
int main(int argc,char** argv) try {
 if(argc!=3)throw std::invalid_argument("expected checkpoint and activation fixture");
 Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);
 std::vector<float> input(2048);std::ifstream f(argv[2]);for(auto& x:input)if(!(f>>x))throw std::runtime_error("missing fixture");
 const std::array<const char*,6> names{"a_projection","b_projection","query","key","value","z"};
 const std::array<size_t,6> rows{32,32,2048,2048,4096,4096};std::array<std::vector<float>,6> expected;
 for(size_t i=0;i<6;++i){auto w=pack.packed_q8_rows(std::string("text/layers/0/gdn/")+names[i],rows[i],2048);
  Qwen4CudaDense ref(0,w.rows,w.columns,w.code_stride,w.scale_stride,w.codes,w.scales);expected[i]=ref.forward(input);}
 Qwen4CudaGdnInputTp2 shard(pack,2048,2048,4096,32);
 check(cudaSetDevice(0));float* dev=nullptr;cudaStream_t stream=nullptr;cudaEvent_t ready=nullptr;
 check(cudaMalloc(&dev,input.size()*sizeof(float)));check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
 check(cudaMemcpyAsync(dev,input.data(),input.size()*sizeof(float),cudaMemcpyHostToDevice,stream));check(cudaEventRecord(ready,stream));
 for(int token=0;token<4;++token){auto got=shard.project({dev,input.size(),0,ready});
  for(int rank=0;rank<2;++rank){auto values=Qwen4CudaDense::read_device_group(got[rank]);
   for(size_t i=0;i<6;++i)for(size_t j=0;j<rows[i]/2;++j)
    if(std::bit_cast<uint32_t>(values[i][j])!=std::bit_cast<uint32_t>(expected[i][rank*rows[i]/2+j]))throw std::runtime_error("GDN input shard differs");}
  shard.wait_for_consumers({Qwen4DeviceActivation{nullptr,0,0,got[0][0].ready},Qwen4DeviceActivation{nullptr,0,1,got[1][0].ready}});
 }
 shard.synchronize();check(cudaSetDevice(0));check(cudaEventDestroy(ready));check(cudaStreamDestroy(stream));check(cudaFree(dev));
 std::cout<<"F024B six real-weight input projections on two GPU: bitwise PASS\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
