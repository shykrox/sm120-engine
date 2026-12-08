#include "qwen4_gdn_tree_host.hpp"
#include "qwen4_gdn_tree_workspace.cuh"
#include <array>
#include <cmath>
#include <stdexcept>
namespace sm120 {
namespace {
void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
struct DeviceScope { int previous; explicit DeviceScope(int device){check(cudaGetDevice(&previous));check(cudaSetDevice(device));} ~DeviceScope(){cudaSetDevice(previous);} };
struct Buffer { float* data=nullptr; size_t size=0; explicit Buffer(size_t n):size(n){if(n)check(cudaMalloc(&data,n*sizeof(float)));} Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete; ~Buffer(){if(data)cudaFree(data);} void put(std::span<const float> x,cudaStream_t stream){if(x.size()!=size)throw std::invalid_argument("invalid GDN tree buffer");if(size)check(cudaMemcpyAsync(data,x.data(),size*sizeof(float),cudaMemcpyHostToDevice,stream));} };
struct Stream { cudaStream_t value=nullptr; Stream(){check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking));} ~Stream(){if(value){cudaStreamSynchronize(value);cudaStreamDestroy(value);}} };
}
Qwen4GdnTreeHostResult qwen4_gdn_tree_host(int device,size_t kh,size_t kd,size_t vh,size_t vw,size_t taps,
 float epsilon,std::span<const int> parents,std::span<const std::vector<float>> projections,
 std::span<const float> weights,std::span<const float> a_log,std::span<const float> bias,
 std::span<const float> norm,std::span<const float> root_history,std::span<const float> root_state){
 const size_t n=parents.size(),keys=kh*kd,channels=2*keys+vw;
 if(!n||n>8||!kh||kh>64||!kd||kd>256||!vh||vh>64||vh%kh||!vw||vw>64*256||vw%vh||taps<2||taps>32||projections.size()!=6||weights.size()!=taps*channels||a_log.size()!=vh||bias.size()!=vh||
    norm.size()!=vw/vh||root_history.size()!=(taps-1)*channels||root_state.size()!=vw*kd)
  throw std::invalid_argument("invalid GDN tree input shapes");
 const std::array widths{vh,vh,keys,keys,vw,vw};
 for(size_t i=0;i<6;++i)if(projections[i].size()!=n*widths[i])throw std::invalid_argument("invalid GDN tree projection");
 DeviceScope scope(device);Stream stream;Qwen4GdnTreePrepareShape shape{kh,kd,vh,vw,taps};Qwen4GdnTreeWorkspace ws(device,shape,n);
 Buffer dw(weights.size()),ds(vh),db(vh),dh(root_history.size()),dr(root_state.size()),dn(norm.size());
 std::array<Buffer,6> p{Buffer(projections[0].size()),Buffer(projections[1].size()),Buffer(projections[2].size()),Buffer(projections[3].size()),Buffer(projections[4].size()),Buffer(projections[5].size())};
 std::vector<float> scale(vh);for(size_t i=0;i<vh;++i)scale[i]=-std::exp(a_log[i]);
 dw.put(weights,stream.value);ds.put(scale,stream.value);db.put(bias,stream.value);dh.put(root_history,stream.value);dr.put(root_state,stream.value);dn.put(norm,stream.value);
 for(size_t i=0;i<6;++i)p[i].put(projections[i],stream.value);
 try{
  launch_qwen4_gdn_tree_prepare(stream.value,shape,parents,{dw.data,ds.data,db.data,dh.data,p[0].data,p[1].data,p[2].data,p[3].data,p[4].data,ws.history,ws.qkv,ws.alpha,ws.beta});
  launch_qwen4_gdn_tree_unpack(stream.value,shape,n,ws.qkv,ws.q,ws.k,ws.v);
  launch_qwen4_gdn_tree(stream.value,{kh,vh,kd,vw/vh},parents,{dr.data,ws.q,ws.k,ws.v,ws.alpha,ws.beta,ws.states,ws.recurrent},1.f/std::sqrt(float(kd)));
  launch_qwen4_gdn_tree_gate(stream.value,n,vh,vw/vh,epsilon,ws.recurrent,p[5].data,dn.data,ws.gated);
  ws.mark_used(stream.value);Qwen4GdnTreeHostResult result;result.recurrent.reserve(n);result.convolution.reserve(n);
  for(size_t i=0;i<n;++i){auto node=ws.snapshot_node(i,stream.value);result.recurrent.push_back(std::move(node.recurrent));result.convolution.push_back(std::move(node.convolution));}
  result.gated.resize(n*vw);check(cudaMemcpyAsync(result.gated.data(),ws.gated,result.gated.size()*sizeof(float),cudaMemcpyDeviceToHost,stream.value));check(cudaStreamSynchronize(stream.value));return result;
 }catch(...){cudaStreamSynchronize(stream.value);throw;}
}
}
