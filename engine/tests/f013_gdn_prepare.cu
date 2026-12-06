#include "../backends/qwen4_gdn_tp2_layout.hpp"
#include "../backends/qwen4_gdn_tp2.hpp"
#include "../backends/qwen4_gdn_prepare_cuda.hpp"
#include "../backends/qwen4_dense_cuda.hpp"
#include "../model_formats/qwen4_weights.hpp"
#include <cuda_runtime.h>
#include <array>
#include <bit>
#include <iostream>
#include <memory>
#include <stdexcept>
using namespace sm120;
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
struct Input {
 int device; cudaStream_t stream{}; cudaEvent_t event{}; std::array<float*,6> ptr{};
 explicit Input(int d):device(d){check(cudaSetDevice(d));check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));check(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));}
 ~Input(){cudaSetDevice(device);cudaStreamSynchronize(stream);for(auto p:ptr)cudaFree(p);cudaEventDestroy(event);cudaStreamDestroy(stream);}
 std::array<Qwen4DeviceActivation,5> put(const std::array<std::vector<float>,5>& values){
  check(cudaSetDevice(device));std::array<Qwen4DeviceActivation,5> views{};
  for(size_t i=0;i<5;++i){if(!ptr[i])check(cudaMalloc(&ptr[i],values[i].size()*sizeof(float)));check(cudaMemcpyAsync(ptr[i],values[i].data(),values[i].size()*sizeof(float),cudaMemcpyHostToDevice,stream));views[i]={ptr[i],values[i].size(),device,event};}
  check(cudaEventRecord(event,stream));return views;
 }
 Qwen4DeviceActivation put_z(std::span<const float> values){
  check(cudaSetDevice(device));if(!ptr[5])check(cudaMalloc(&ptr[5],values.size_bytes()));
  check(cudaMemcpyAsync(ptr[5],values.data(),values.size_bytes(),cudaMemcpyHostToDevice,stream));
  check(cudaEventRecord(event,stream));return {ptr[5],values.size(),device,event};
 }
};
static std::array<Qwen4DeviceActivation,5> views(Qwen4CudaGdnPrepared p){return {p.q,p.k,p.v,p.alpha,p.beta};}
int main(int argc,char** argv){
 if(argc!=2)throw std::invalid_argument("expected checkpoint");
 using W=Qwen4Weights;W pack(argv[1],W::Tensor::embedding);
 constexpr size_t kw=2048,vw=4096,taps=4,width=2*kw+vw;
 auto conv=pack.dense("text/layers/0/gdn/convolution",std::array{taps,width},"bf16");
 auto alog=pack.dense("text/layers/0/gdn/a_log",std::array{size_t(32)},"fp32");
 auto bias=pack.dense("text/layers/0/gdn/dt_bias",std::array{size_t(32)},"fp32");
 auto sh= gdn_split_qkv_taps(conv,taps,kw,vw);
 Qwen4CudaGdnPrepare whole(0,16,128,vw,taps,conv,alog,bias);
 Qwen4CudaGdnPrepare left(0,8,128,vw/2,taps,sh[0],std::span(alog).first(16),std::span(bias).first(16));
 Qwen4CudaGdnPrepare right(1,8,128,vw/2,taps,sh[1],std::span(alog).last(16),std::span(bias).last(16));
 Qwen4CudaGdn mono(0,16,32,128,128);Qwen4CudaGdnTp2 pair({0,1},16,32,128,128);auto norm=pack.dense("text/layers/0/gdn/norm",std::array{size_t(128)},"bf16");pair.prepare_output(norm,1e-6f);
 Input full(0),a(0),b(1);Qwen4CudaGdnPrepare* parts[]={&left,&right};Input* inputs[]={&a,&b};
 const std::array<std::pair<const char*,size_t>,5> shapes{{{"a_projection",32},{"b_projection",32},{"query",kw},{"key",kw},{"value",vw}}};
 std::array<std::unique_ptr<Qwen4CudaDense>,5> matrices;
 for(size_t i=0;i<5;++i){auto w=pack.packed_q8_rows(std::string("text/layers/0/gdn/")+shapes[i].first,shapes[i].second,2048);matrices[i]=std::make_unique<Qwen4CudaDense>(0,w.rows,w.columns,w.code_stride,w.scale_stride,w.codes,w.scales);}
 std::array<std::vector<float>,2> saved;
 auto wz=pack.packed_q8_rows("text/layers/0/gdn/z",vw,2048);Qwen4CudaDense zmat(0,wz.rows,wz.columns,wz.code_stride,wz.scale_stride,wz.codes,wz.scales);
 for(int token=0;token<3;++token){
  std::vector<float> x(2048);for(size_t i=0;i<x.size();++i)x[i]=float(int((i*7+token*11)%101)-50)/100;
  std::array<std::vector<float>,5> projected;for(size_t i=0;i<5;++i)projected[i]=matrices[i]->forward(x);
  auto fw=full.put(projected);auto expected=Qwen4CudaDense::read_device_group(views(whole.prepare(fw)));
  auto expected_rec=mono.step(expected[0],expected[1],expected[2],expected[3],expected[4],0.125f);
  auto z=zmat.forward(x);std::array<Qwen4GdnRankInput,2> rank_input;
  for(size_t r=0;r<2;++r){std::array<std::vector<float>,5> sub;for(size_t i=0;i<5;++i){auto half=projected[i].size()/2;sub[i].assign(projected[i].begin()+r*half,projected[i].begin()+(r+1)*half);}
   auto rv=inputs[r]->put(sub);auto prepared=parts[r]->prepare(rv);auto actual=Qwen4CudaDense::read_device_group(views(prepared));
   auto zv=inputs[r]->put_z(std::span(z).subspan(r*vw/2,vw/2));rank_input[r]={prepared.q,prepared.k,prepared.v,prepared.alpha,prepared.beta,zv};
   for(size_t i=0;i<5;++i){size_t half=expected[i].size()/2;for(size_t j=0;j<half;++j)if(std::bit_cast<uint32_t>(actual[i][j])!=std::bit_cast<uint32_t>(expected[i][r*half+j]))throw std::runtime_error("prepared rank mismatch");}
  }
  auto recurrent=pair.step(rank_input,0.125f);
  for(size_t r=0;r<2;++r){auto out=Qwen4CudaDense::read_device_group(std::array{recurrent.recurrent[r]})[0];for(size_t i=0;i<out.size();++i)if(std::bit_cast<uint32_t>(out[i])!=std::bit_cast<uint32_t>(expected_rec[r*vw/2+i]))throw std::runtime_error("recurrent rank mismatch");}
  pair.synchronize();
  auto ref=whole.checkpoint();auto ranks=gdn_split_qkv_taps(ref,taps-1,kw,vw);
  auto lh=left.checkpoint(),rh=right.checkpoint();
  for(size_t r=0;r<2;++r)for(size_t i=0;i<ranks[r].size();++i)
   if(std::bit_cast<uint32_t>((r?rh:lh)[i])!=std::bit_cast<uint32_t>(ranks[r][i]))throw std::runtime_error("history mismatch");
  if(token==1)saved={lh,rh};
 }
 left.restore(saved[0]);right.restore(saved[1]);
 if(left.checkpoint()!=saved[0] || right.checkpoint()!=saved[1])throw std::runtime_error("history restore mismatch");
 std::cout<<"F013 real-weight GDN preparation, recurrence and histories on two GPU PASS\n";
}
