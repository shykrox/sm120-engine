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
static Qwen4GdnTreeHostResult run_tree(int device,size_t kh,size_t kd,size_t vh,size_t vw,size_t taps,
 float epsilon,std::span<const int> parents,std::span<const std::vector<float>> projections,
 std::span<const float> weights,std::span<const float> a_log,std::span<const float> bias,
 std::span<const float> norm,std::span<const float> root_history,std::span<const float> root_state,
 const Qwen4DeviceSnapshotPtr& history_image,const Qwen4DeviceSnapshotPtr& state_image,
 const Qwen4GdnTreeDeviceWeights* resident){
 const size_t n=parents.size(),keys=kh*kd,channels=2*keys+vw;
 if(!n||n>8||!kh||kh>64||!kd||kd>256||!vh||vh>64||vh%kh||!vw||vw>64*256||vw%vh||taps<2||taps>32||projections.size()!=6||
    (resident ? resident->device!=device || !resident->convolution || !resident->scale || !resident->bias || !resident->norm :
                weights.size()!=taps*channels || a_log.size()!=vh || bias.size()!=vh || norm.size()!=vw/vh)||
    (history_image ? qwen4_snapshot_bytes(history_image)!=(taps-1)*channels*sizeof(float) || qwen4_snapshot_device(history_image)!=device : root_history.size()!=(taps-1)*channels) ||
    (state_image ? qwen4_snapshot_bytes(state_image)!=vw*kd*sizeof(float) || qwen4_snapshot_device(state_image)!=device : root_state.size()!=vw*kd))
  throw std::invalid_argument("invalid GDN tree input shapes");
 const std::array widths{vh,vh,keys,keys,vw,vw};
 for(size_t i=0;i<6;++i)if(projections[i].size()!=n*widths[i])throw std::invalid_argument("invalid GDN tree projection");
 DeviceScope scope(device);Stream stream;Qwen4GdnTreePrepareShape shape{kh,kd,vh,vw,taps};Qwen4GdnTreeWorkspace ws(device,shape,n);
 Buffer dw(resident?0:weights.size()),ds(resident?0:vh),db(resident?0:vh),dh((taps-1)*channels),dr(vw*kd),dn(resident?0:norm.size());
 std::array<Buffer,6> p{Buffer(projections[0].size()),Buffer(projections[1].size()),Buffer(projections[2].size()),Buffer(projections[3].size()),Buffer(projections[4].size()),Buffer(projections[5].size())};
 std::vector<float> scale;
 if(!resident) {
  scale.resize(vh);for(size_t i=0;i<vh;++i)scale[i]=-std::exp(a_log[i]);
  dw.put(weights,stream.value);ds.put(scale,stream.value);db.put(bias,stream.value);dn.put(norm,stream.value);
 }
 const float* conv=resident?resident->convolution:dw.data;
 const float* a_scale=resident?resident->scale:ds.data;
 const float* dt_bias=resident?resident->bias:db.data;
 const float* gate_norm=resident?resident->norm:dn.data;
 if(history_image) Qwen4SnapshotPool::restore(device,dh.data,dh.size*sizeof(float),stream.value,history_image);
 else dh.put(root_history,stream.value);
 if(state_image) Qwen4SnapshotPool::restore(device,dr.data,dr.size*sizeof(float),stream.value,state_image);
 else dr.put(root_state,stream.value);
 for(size_t i=0;i<6;++i)p[i].put(projections[i],stream.value);
 try{
  launch_qwen4_gdn_tree_prepare(stream.value,shape,parents,{conv,a_scale,dt_bias,dh.data,p[0].data,p[1].data,p[2].data,p[3].data,p[4].data,ws.history,ws.qkv,ws.alpha,ws.beta});
  launch_qwen4_gdn_tree_unpack(stream.value,shape,n,ws.qkv,ws.q,ws.k,ws.v);
  launch_qwen4_gdn_tree(stream.value,{kh,vh,kd,vw/vh},parents,{dr.data,ws.q,ws.k,ws.v,ws.alpha,ws.beta,ws.states,ws.recurrent},1.f/std::sqrt(float(kd)));
  launch_qwen4_gdn_tree_gate(stream.value,n,vh,vw/vh,epsilon,ws.recurrent,p[5].data,gate_norm,ws.gated);
  ws.mark_used(stream.value);Qwen4GdnTreeHostResult result;result.recurrent.reserve(n);result.convolution.reserve(n);
  for(size_t i=0;i<n;++i){auto node=ws.snapshot_node(i,stream.value);result.recurrent.push_back(std::move(node.recurrent));result.convolution.push_back(std::move(node.convolution));}
  result.gated.resize(n*vw);check(cudaMemcpyAsync(result.gated.data(),ws.gated,result.gated.size()*sizeof(float),cudaMemcpyDeviceToHost,stream.value));check(cudaStreamSynchronize(stream.value));return result;
 }catch(...){cudaStreamSynchronize(stream.value);throw;}
}
Qwen4GdnTreeHostResult qwen4_gdn_tree_host(int device,size_t kh,size_t kd,size_t vh,size_t vw,size_t taps,
 float epsilon,std::span<const int> parents,std::span<const std::vector<float>> projections,
 std::span<const float> weights,std::span<const float> a_log,std::span<const float> bias,
 std::span<const float> norm,std::span<const float> history,std::span<const float> state) {
 return run_tree(device,kh,kd,vh,vw,taps,epsilon,parents,projections,weights,a_log,bias,norm,history,state,{},{},nullptr);
}
Qwen4GdnTreeHostResult qwen4_gdn_tree_host(int device,size_t kh,size_t kd,size_t vh,size_t vw,size_t taps,
 float epsilon,std::span<const int> parents,std::span<const std::vector<float>> projections,
 std::span<const float> weights,std::span<const float> a_log,std::span<const float> bias,
 std::span<const float> norm,const Qwen4DeviceSnapshotPtr& history,const Qwen4DeviceSnapshotPtr& state) {
 if(!history || !state) throw std::invalid_argument("missing GDN tree root snapshot");
 return run_tree(device,kh,kd,vh,vw,taps,epsilon,parents,projections,weights,a_log,bias,norm,{},{},history,state,nullptr);
}

Qwen4GdnTreeHostResult qwen4_gdn_tree_host(int device,size_t kh,size_t kd,size_t vh,size_t vw,size_t taps,
 float epsilon,std::span<const int> parents,std::span<const std::vector<float>> projections,
 Qwen4GdnTreeDeviceWeights weights,const Qwen4DeviceSnapshotPtr& history,const Qwen4DeviceSnapshotPtr& state) {
 if(!history || !state) throw std::invalid_argument("missing GDN tree root snapshot");
 return run_tree(device,kh,kd,vh,vw,taps,epsilon,parents,projections,{},{},{},{},{},{},history,state,&weights);
}

struct Qwen4GdnTreeResident::Storage {
 int device; size_t kh,kd,vh,vw,taps,keys,channels; float epsilon;
 Qwen4GdnTreeDeviceWeights weights;
 cudaEvent_t output_ready=nullptr;
 Stream stream;
 Qwen4GdnTreeWorkspace workspace;
 Storage(int dev,size_t khead,size_t kdim,size_t vhead,size_t vwidth,size_t ntaps,float eps,Qwen4GdnTreeDeviceWeights w)
  :device(dev),kh(khead),kd(kdim),vh(vhead),vw(vwidth),taps(ntaps),keys(khead*kdim),channels(2*keys+vwidth),epsilon(eps),weights(w),
   workspace(dev,{khead,kdim,vhead,vwidth,ntaps},8) {}
};
Qwen4GdnTreeResident::Qwen4GdnTreeResident(int device,size_t kh,size_t kd,size_t vh,size_t vw,size_t taps,
 float epsilon,Qwen4GdnTreeDeviceWeights weights) {
 if(device<0 || weights.device!=device || !weights.convolution || !weights.scale || !weights.bias || !weights.norm ||
    !std::isfinite(epsilon) || epsilon<=0) throw std::invalid_argument("invalid resident GDN tree weights");
 DeviceScope scope(device);
 auto storage=std::make_unique<Storage>(device,kh,kd,vh,vw,taps,epsilon,weights);
 check(cudaEventCreateWithFlags(&storage->output_ready,cudaEventDisableTiming));
 storage_=std::move(storage);
}
Qwen4GdnTreeResident::~Qwen4GdnTreeResident() {
 if(!storage_)return;
 int previous=0;
 if(cudaGetDevice(&previous)!=cudaSuccess || cudaSetDevice(storage_->device)!=cudaSuccess) {storage_.release();return;}
 if(storage_->stream.value)cudaStreamSynchronize(storage_->stream.value);
 if(storage_->output_ready)cudaEventDestroy(storage_->output_ready);
 storage_.reset();cudaSetDevice(previous);
}
Qwen4GdnTreeDeviceResult Qwen4GdnTreeResident::run_device(std::span<const int> parents,
 std::span<const Qwen4DeviceActivation> projections,const Qwen4DeviceSnapshotPtr& history,
 const Qwen4DeviceSnapshotPtr& state) {
 auto& w=*storage_;const size_t n=parents.size();
 const std::array widths{w.vh,w.vh,w.keys,w.keys,w.vw,w.vw};
 if(!n || n>8 || projections.size()!=6 || !history || !state ||
    history->device!=w.device || state->device!=w.device ||
    history->bytes!=(w.taps-1)*w.channels*sizeof(float) || state->bytes!=w.vw*w.kd*sizeof(float))
  throw std::invalid_argument("invalid device GDN tree roots");
 for(size_t i=0;i<6;++i)if(!projections[i].data||!projections[i].ready||projections[i].device!=w.device||projections[i].size!=n*widths[i])
  throw std::invalid_argument("invalid device GDN tree projections");
 DeviceScope scope(w.device);auto stream=w.stream.value;auto& ws=w.workspace;
 try {
  ws.wait_for_reuse(stream);
  check(cudaStreamWaitEvent(stream,history->ready,0));check(cudaStreamWaitEvent(stream,state->ready,0));
  for(const auto& input:projections)check(cudaStreamWaitEvent(stream,static_cast<cudaEvent_t>(input.ready),0));
  Qwen4GdnTreePrepareShape shape{w.kh,w.kd,w.vh,w.vw,w.taps};
  launch_qwen4_gdn_tree_prepare(stream,shape,parents,{w.weights.convolution,w.weights.scale,w.weights.bias,
   static_cast<const float*>(history->data),projections[0].data,projections[1].data,projections[2].data,
   projections[3].data,projections[4].data,ws.history,ws.qkv,ws.alpha,ws.beta});
  launch_qwen4_gdn_tree_unpack(stream,shape,n,ws.qkv,ws.q,ws.k,ws.v);
  launch_qwen4_gdn_tree(stream,{w.kh,w.vh,w.kd,w.vw/w.vh},parents,{static_cast<const float*>(state->data),ws.q,ws.k,ws.v,ws.alpha,ws.beta,ws.states,ws.recurrent},1.f/std::sqrt(float(w.kd)));
  launch_qwen4_gdn_tree_gate(stream,n,w.vh,w.vw/w.vh,w.epsilon,ws.recurrent,projections[5].data,w.weights.norm,ws.gated);
  check(cudaEventRecord(history->ready,stream));check(cudaEventRecord(state->ready,stream));
  ws.mark_used(stream);Qwen4GdnTreeHostResult result;result.recurrent.reserve(n);result.convolution.reserve(n);
  for(size_t i=0;i<n;++i){auto node=ws.snapshot_node(i,stream);result.recurrent.push_back(std::move(node.recurrent));result.convolution.push_back(std::move(node.convolution));}
  check(cudaEventRecord(w.output_ready,stream));
  return {std::move(result),{ws.gated,n*w.vw,w.device,w.output_ready}};
 } catch (...) {cudaStreamSynchronize(stream);throw;}
}
void Qwen4GdnTreeResident::wait_for_consumer(Qwen4DeviceActivation consumer) {
 auto& w=*storage_;if(!consumer.ready||consumer.device!=w.device)throw std::invalid_argument("invalid GDN tree consumer");
 DeviceScope scope(w.device);check(cudaStreamWaitEvent(w.stream.value,static_cast<cudaEvent_t>(consumer.ready),0));
 w.workspace.mark_used(w.stream.value);
}
void Qwen4GdnTreeResident::synchronize() noexcept {
 if(!storage_)return;
 int previous;if(cudaGetDevice(&previous)!=cudaSuccess || cudaSetDevice(storage_->device)!=cudaSuccess)return;
 cudaStreamSynchronize(storage_->stream.value);cudaSetDevice(previous);
}

}
