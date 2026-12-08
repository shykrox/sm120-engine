#include "../backends/qwen4_gdn_layer_tp2.hpp"
#include "../backends/qwen4_dense_cuda.hpp"
#include <cuda_runtime.h>
#include <array>
#include <chrono>
#include <bit>
#include <fstream>
#include <iostream>
#include <stdexcept>
using namespace sm120;
static void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
static void equal_bits(std::span<const float> a,std::span<const float> b,const char* stage){if(a.size()!=b.size())throw std::runtime_error("size mismatch");for(size_t i=0;i<a.size();++i)if(std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i]))throw std::runtime_error(std::string(stage)+" differs at "+std::to_string(i));}
int main(int argc,char** argv) try {
 if(argc<3||argc>4)throw std::invalid_argument("expected checkpoint and activation fixture");
 Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);constexpr size_t kh=16,vh=32,dk=128,dv=128,kw=2048,vw=4096,taps=4,width=2*kw+vw;
 auto conv=pack.dense("text/layers/0/gdn/convolution",std::array{taps,width},"bf16");
 auto alog=pack.dense("text/layers/0/gdn/a_log",std::array{vh},"fp32");auto bias=pack.dense("text/layers/0/gdn/dt_bias",std::array{vh},"fp32");auto norm=pack.dense("text/layers/0/gdn/norm",std::array{dv},"bf16");
 Qwen4CudaGdnLayerTp2 tp(pack,2048,kh,vh,dk,dv,taps,1e-6f,conv,alog,bias,norm);
 Qwen4CudaGdnPrepare prep(0,kh,dk,vw,taps,conv,alog,bias);Qwen4CudaGdn rec(0,kh,vh,dk,dv);rec.prepare_output(norm,1e-6f);
 const std::array<const char*,6> names{"a_projection","b_projection","query","key","value","z"};const std::array<size_t,6> rows{vh,vh,kw,kw,vw,vw};
 std::array<std::unique_ptr<Qwen4CudaDense>,6> matrices;std::array<const Qwen4CudaDense*,6> ptr;
 for(size_t i=0;i<6;++i){auto w=pack.packed_q8_rows(std::string("text/layers/0/gdn/")+names[i],rows[i],2048);matrices[i]=std::make_unique<Qwen4CudaDense>(0,w.rows,w.columns,w.code_stride,w.scale_stride,w.codes,w.scales);ptr[i]=matrices[i].get();}
 auto outw=pack.packed_q8_rows("text/layers/0/gdn/output",2048,vw);Qwen4CudaDense out(0,outw.rows,outw.columns,outw.code_stride,outw.scale_stride,outw.codes,outw.scales);
 std::vector<float> x(2048);std::ifstream f(argv[2]);for(auto& v:x)if(!(f>>v))throw std::runtime_error("missing fixture");
 check(cudaSetDevice(0));float* dev=nullptr;cudaStream_t stream=nullptr;cudaEvent_t ready=nullptr;
 check(cudaMalloc(&dev,x.size()*sizeof(float)));check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));check(cudaMemcpyAsync(dev,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice,stream));check(cudaEventRecord(ready,stream));
 for(int token=0;token<4;++token){Qwen4DeviceActivation input{dev,x.size(),0,ready};auto pr=Qwen4CudaDense::project_device_group(ptr,input);auto p=prep.prepare(std::span(pr).first(5));auto r=rec.step_device(p.q,p.k,p.v,p.alpha,p.beta,0.125f);prep.wait_for_consumer(r);auto g=rec.gate_device(r,pr[5]);matrices[0]->wait_for_consumer(g);std::array<const Qwen4CudaDense*,1> output{&out};auto ref=Qwen4CudaDense::project_device_group(output,g).front();rec.wait_for_consumer(ref);
  auto got=tp.step(input,0.125f);auto a=Qwen4CudaDense::read_device_group(std::array{ref}).front();auto b=Qwen4CudaDense::read_device_group(std::array{got}).front();equal_bits(a,b,"output");out.wait_for_consumer(ref);tp.wait_for_consumer(got);
  auto state=rec.checkpoint();auto left=tp.rank_recurrence(0).checkpoint();auto right=tp.rank_recurrence(1).checkpoint();equal_bits(std::span(state).first(left.size()),left,"left state");equal_bits(std::span(state).last(right.size()),right,"right state");
  auto history=gdn_split_qkv_taps(prep.checkpoint(),taps-1,kw,vw);equal_bits(history[0],tp.rank_prepare(0).checkpoint(),"left convolution");equal_bits(history[1],tp.rank_prepare(1).checkpoint(),"right convolution");
 }
 if(argc==4){
  auto run=[&](bool split){const auto start=std::chrono::steady_clock::now();Qwen4DeviceActivation result;
   if(split){result=tp.step({dev,x.size(),0,ready},0.125f);tp.wait_for_consumer(result);}
   else{auto pr=Qwen4CudaDense::project_device_group(ptr,{dev,x.size(),0,ready});auto p=prep.prepare(std::span(pr).first(5));auto r=rec.step_device(p.q,p.k,p.v,p.alpha,p.beta,0.125f);prep.wait_for_consumer(r);auto g=rec.gate_device(r,pr[5]);matrices[0]->wait_for_consumer(g);std::array<const Qwen4CudaDense*,1> output{&out};result=Qwen4CudaDense::project_device_group(output,g).front();rec.wait_for_consumer(result);out.wait_for_consumer(result);}
   check(cudaSetDevice(0));check(cudaEventSynchronize(static_cast<cudaEvent_t>(result.ready)));
   return std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();};
  for(int i=0;i<8;++i){run(false);run(true);}
  for(int pair=0;pair<3;++pair)for(int order=0;order<2;++order){const bool split=(pair%2)==order;double total=0;
   for(int i=0;i<32;++i)total+=run(split);
   std::cout<<"BENCH pair="<<pair<<" mode="<<(split?"full_gdn_tp2":"historical_gdn")<<" mean_us="<<total/32<<" count=32\n";}
 }
 tp.synchronize();check(cudaSetDevice(0));check(cudaEventDestroy(ready));check(cudaStreamDestroy(stream));check(cudaFree(dev));std::cout<<"F024B complete GDN resident two-rank real weights and states: bitwise PASS\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
