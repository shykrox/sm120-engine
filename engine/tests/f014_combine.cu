#define SM120_F014_FUSED_CHECK
#include "../backends/qwen4_experts_cuda.cu"
#include <array>
#include <bit>
#include <cassert>
#include <limits>
#include <iostream>
using namespace sm120;
int main(){
 constexpr size_t n=2048;std::array<float,n> src{},shared{},expected{},actual{};
 for(size_t i=0;i<n;++i){src[i]=float(int(i%113)-56)/8;shared[i]=float(int(i%31)-15)/16;}
 for(int dev=0;dev<2;++dev){assert(cudaSetDevice(dev)==cudaSuccess);float *a,*b,*s;Qwen4DeviceRouteStatus *r;int* token;
 assert(cudaMalloc(&a,n*sizeof(float))==cudaSuccess);assert(cudaMalloc(&b,n*sizeof(float))==cudaSuccess);assert(cudaMalloc(&s,n*sizeof(float))==cudaSuccess);assert(cudaMalloc(&r,sizeof(*r))==cudaSuccess);assert(cudaMalloc(&token,sizeof(int))==cudaSuccess);
 for(bool graph:{false,true})for(int kind=0;kind<4;++kind){auto in=src;if(kind==1)in[0]=std::numeric_limits<float>::quiet_NaN();if(kind==2)in[n-1]=std::numeric_limits<float>::infinity();Qwen4DeviceRouteStatus st{0.375f,kind==3};
 assert(cudaMemcpy(a,in.data(),sizeof(in),cudaMemcpyHostToDevice)==cudaSuccess);assert(cudaMemcpy(b,in.data(),sizeof(in),cudaMemcpyHostToDevice)==cudaSuccess);assert(cudaMemcpy(s,shared.data(),sizeof(shared),cudaMemcpyHostToDevice)==cudaSuccess);assert(cudaMemcpy(r,&st,sizeof(st),cudaMemcpyHostToDevice)==cudaSuccess);assert(cudaMemset(token,0,sizeof(int))==cudaSuccess);
 if(kind==0){combine_experts<<<16,128>>>(a,s,r,n);check_output_finite<<<16,128>>>(a,n,r);assert(cudaMemcpy(expected.data(),a,sizeof(expected),cudaMemcpyDeviceToHost)==cudaSuccess);}
 cudaStream_t stream;assert(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);cudaGraph_t g{};cudaGraphExec_t e{};if(graph)assert(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal)==cudaSuccess);
 f014_combine_validate<<<16,128,0,stream>>>(b,s,r,n);accumulate_status<<<1,1,0,stream>>>(r,token);assert(cudaMemsetAsync(r,0,sizeof(st),stream)==cudaSuccess);
 if(graph){assert(cudaStreamEndCapture(stream,&g)==cudaSuccess);assert(cudaGraphInstantiate(&e,g,0)==cudaSuccess);assert(cudaGraphLaunch(e,stream)==cudaSuccess);}
 int status=-1;assert(cudaMemcpyAsync(&status,token,sizeof(int),cudaMemcpyDeviceToHost,stream)==cudaSuccess);assert(cudaMemcpyAsync(actual.data(),b,sizeof(actual),cudaMemcpyDeviceToHost,stream)==cudaSuccess);assert(cudaStreamSynchronize(stream)==cudaSuccess);assert(status==(kind!=0));if(kind==0)for(size_t i=0;i<n;++i)assert(std::bit_cast<uint32_t>(actual[i])==std::bit_cast<uint32_t>(expected[i]));
 if(e)cudaGraphExecDestroy(e);if(g)cudaGraphDestroy(g);cudaStreamDestroy(stream);}
 cudaFree(a);cudaFree(b);cudaFree(s);cudaFree(r);cudaFree(token);}
 std::cout<<"F014 combine finite status, persistent errors, graphs, two GPU PASS\n";
}
