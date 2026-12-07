#pragma once
#include "qwen4_gdn_tree.cuh"
#include <algorithm>
#include <array>
#include <cmath>
namespace sm120 {
struct Qwen4GdnTreePrepareShape { size_t key_heads,key_dim,value_heads,value_width,taps; };
struct Qwen4GdnTreePrepareBuffers {
 const float *weights,*a_scale,*bias,*root_history,*a,*b,*q,*k,*v;
 float *node_history,*qkv,*alpha,*beta;
};
namespace qwen4_gdn_tree_prepare_detail {
__device__ float round_bf16(float value){unsigned bits=__float_as_uint(value);return __uint_as_float((bits+0x7fffu+((bits>>16)&1u))&0xffff0000u);}
__device__ float exp_fp32(float value){return static_cast<float>(exp(static_cast<double>(value)));}
__device__ float sigmoid(float value){return __fdiv_rn(1.0f,1.0f+exp_fp32(-value));}
static __global__ void conv(Qwen4GdnTreePrepareShape s,Qwen4GdnTreePrepareBuffers b,qwen4_gdn_tree_detail::Frontier f){
 auto [node,parent]=f.edges[blockIdx.z];const size_t keys=s.key_heads*s.key_dim,channels=2*keys+s.value_width,history=(s.taps-1)*channels;
 const size_t c=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(c>=channels)return;
 const float* prior=parent<0?b.root_history:b.node_history+size_t(parent)*history;float* next=b.node_history+size_t(node)*history;
 float current=c<keys?b.q[size_t(node)*keys+c]:c<2*keys?b.k[size_t(node)*keys+c-keys]:b.v[size_t(node)*s.value_width+c-2*keys];
 float total=0;for(size_t tap=0;tap+1<s.taps;++tap){size_t i=tap*channels+c;float previous=prior[i];total=__fadd_rn(total,__fmul_rn(b.weights[i],previous));if(tap)next[i-channels]=previous;}
 total=__fadd_rn(total,__fmul_rn(b.weights[(s.taps-1)*channels+c],current));if(s.taps>1)next[(s.taps-2)*channels+c]=current;
 b.qkv[size_t(node)*channels+c]=round_bf16(__fmul_rn(total,sigmoid(total)));
}
static __global__ void prep(Qwen4GdnTreePrepareShape s,Qwen4GdnTreePrepareBuffers b,qwen4_gdn_tree_detail::Frontier f){
 auto [node,parent]=f.edges[blockIdx.z];(void)parent;size_t keys=s.key_heads*s.key_dim,channels=2*keys+s.value_width;
 if(blockIdx.x==2*s.key_heads){size_t head=threadIdx.x;if(head<s.value_heads){float control=__fadd_rn(b.a[size_t(node)*s.value_heads+head],b.bias[head]);float inner=exp_fp32(-fabsf(control));float correction=static_cast<float>(log1p(double(inner)));float softplus=__fadd_rn((control<0.f?0.f:control),correction);float decay=__fmul_rn(b.a_scale[head],softplus);b.alpha[size_t(node)*s.value_heads+head]=exp_fp32(decay);b.beta[size_t(node)*s.value_heads+head]=sigmoid(b.b[size_t(node)*s.value_heads+head]);}return;}
 float* head=b.qkv+size_t(node)*channels+size_t(blockIdx.x)*s.key_dim;__shared__ float inverse;
 if(threadIdx.x==0){float squares=0;for(size_t col=0;col<s.key_dim;++col)squares=__fadd_rn(squares,__fmul_rn(head[col],head[col]));inverse=__fdiv_rn(1.f,sqrtf(__fadd_rn(squares,1e-6f)));}__syncthreads();for(size_t col=threadIdx.x;col<s.key_dim;col+=blockDim.x)head[col]=__fmul_rn(head[col],inverse);
}
static __global__ void gate(const float* recurrent,const float* z,const float* norm,float epsilon,
                            size_t value_heads,size_t value_width,float* output){
 const size_t start=(size_t(blockIdx.y)*value_heads+blockIdx.x)*value_width;
 __shared__ float inverse;
 if(threadIdx.x==0){float squares=0;for(size_t d=0;d<value_width;++d){float x=recurrent[start+d];squares=__fadd_rn(squares,__fmul_rn(x,x));}float mean=__fdiv_rn(squares,float(value_width));inverse=__fdiv_rn(1.f,__fsqrt_rn(__fadd_rn(mean,epsilon)));}
 __syncthreads();
 for(size_t d=threadIdx.x;d<value_width;d+=blockDim.x){size_t i=start+d;float e=float(exp(-double(z[i])));float sig=__fdiv_rn(1.f,__fadd_rn(1.f,e));float weighted=__fmul_rn(__fmul_rn(recurrent[i],inverse),norm[d]);output[i]=__bfloat162float(__float2bfloat16_rn(__fmul_rn(weighted,sig)));}
}
}
// Caller owns bounded, nonoverlapping buffers and joins producer/consumer streams.
inline void launch_qwen4_gdn_tree_prepare(cudaStream_t stream,Qwen4GdnTreePrepareShape s,std::span<const int> parents,Qwen4GdnTreePrepareBuffers b){
 using namespace qwen4_gdn_tree_detail;
 if(parents.empty()||parents.size()>8||parents[0]!=-1||!s.key_heads||s.key_heads>64||!s.key_dim||s.key_dim>256||!s.value_heads||s.value_heads>64||s.value_heads%s.key_heads||!s.value_width||s.value_width>64*256||s.value_width%s.value_heads||s.taps<2||s.taps>32||!b.weights||!b.a_scale||!b.bias||!b.root_history||!b.a||!b.b||!b.q||!b.k||!b.v||!b.node_history||!b.qkv||!b.alpha||!b.beta)throw std::invalid_argument("invalid GDN tree preparation");
 std::array<Frontier,8> frontiers{};std::array<size_t,8> depths{},counts{};size_t maxdepth=0;frontiers[0].edges[counts[0]++]={0,-1};
 for(size_t i=1;i<parents.size();++i){int parent=parents[i];if(parent<0||size_t(parent)>=i)throw std::invalid_argument("invalid GDN tree parent");size_t depth=depths[size_t(parent)]+1;depths[i]=depth;frontiers[depth].edges[counts[depth]++]={int(i),parent};maxdepth=std::max(maxdepth,depth);}
 size_t channels=2*s.key_heads*s.key_dim+s.value_width;
 for(size_t depth=0;depth<=maxdepth;++depth){dim3 conv_grid((channels+127)/128,1,counts[depth]);qwen4_gdn_tree_prepare_detail::conv<<<conv_grid,128,0,stream>>>(s,b,frontiers[depth]);auto e=cudaGetLastError();if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));dim3 prep_grid(2*s.key_heads+1,1,counts[depth]);qwen4_gdn_tree_prepare_detail::prep<<<prep_grid,64,0,stream>>>(s,b,frontiers[depth]);e=cudaGetLastError();if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
}

// Repack row-major preparation outputs for the existing tree recurrence. These
// D2D copies must finish before the producer reuses the source workspace.
inline void launch_qwen4_gdn_tree_unpack(cudaStream_t stream,Qwen4GdnTreePrepareShape s,size_t nodes,
                                         const float* qkv,float* q,float* k,float* v) {
 if (!nodes||nodes>8||!s.key_heads||s.key_heads>64||!s.key_dim||s.key_dim>256||
     !s.value_width||s.value_width>64*256||!qkv||!q||!k||!v)
  throw std::invalid_argument("invalid GDN tree unpack");
 const size_t keys=s.key_heads*s.key_dim,channels=2*keys+s.value_width;
 auto copy=[&](float* dst,const float* src,size_t width) {
  const auto status=cudaMemcpy2DAsync(dst,width*sizeof(float),src,channels*sizeof(float),
                                      width*sizeof(float),nodes,cudaMemcpyDeviceToDevice,stream);
  if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
 };
 copy(q,qkv,keys);copy(k,qkv+keys,keys);copy(v,qkv+2*keys,s.value_width);
}
inline void launch_qwen4_gdn_tree_gate(cudaStream_t stream,size_t nodes,size_t value_heads,size_t value_width,
                                       float epsilon,const float* recurrent,const float* z,const float* norm,float* output){
 if(!nodes||nodes>8||!value_heads||value_heads>64||!value_width||value_width>256||
    !std::isfinite(epsilon)||epsilon<=0||!recurrent||!z||!norm||!output)
  throw std::invalid_argument("invalid GDN tree gate");
 qwen4_gdn_tree_prepare_detail::gate<<<dim3(value_heads,nodes),128,0,stream>>>(recurrent,z,norm,epsilon,value_heads,value_width,output);
 const auto status=cudaGetLastError();if(status!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(status));
}
}
