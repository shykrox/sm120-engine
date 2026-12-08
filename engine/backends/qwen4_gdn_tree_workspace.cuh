#pragma once
#include "qwen4_gdn_tree_prepare.cuh"
#include "qwen4_device_snapshot.cuh"
#include "qwen4_gdn_tree_host.hpp"
#include <stdexcept>

namespace sm120 {
struct Qwen4GdnTreeSnapshot {
    Qwen4DeviceSnapshotPtr recurrent, convolution;
};
// Exclusive, fixed-capacity device workspace. Every producer and consumer must
// join its streams before mark_used(); call wait_for_reuse() on the next stream.
class Qwen4GdnTreeWorkspace {
    int device_;
    float* allocation_ = nullptr;
    cudaEvent_t used_ = nullptr;
    bool recorded_ = false;
    size_t bytes_ = 0;
    size_t nodes_ = 0, history_floats_ = 0, state_floats_ = 0;
    Qwen4SnapshotPool recurrent_snapshots_, convolution_snapshots_;
    static void check(cudaError_t s) { if(s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s)); }
public:
    float *history=nullptr,*qkv=nullptr,*alpha=nullptr,*beta=nullptr;
    float *q=nullptr,*k=nullptr,*v=nullptr,*states=nullptr,*recurrent=nullptr,*gated=nullptr;
    Qwen4GdnTreeWorkspace(int device,Qwen4GdnTreePrepareShape s,size_t nodes):device_(device) {
        if(device<0||!nodes||nodes>8||!s.key_heads||s.key_heads>64||!s.key_dim||s.key_dim>256||
           !s.value_heads||s.value_heads>64||s.value_heads%s.key_heads||!s.value_width||
           s.value_width>64*256||s.value_width%s.value_heads||s.taps<2||s.taps>32)
            throw std::invalid_argument("invalid GDN tree workspace geometry");
        const size_t keys=s.key_heads*s.key_dim,channels=2*keys+s.value_width;
        nodes_=nodes;history_floats_=(s.taps-1)*channels;state_floats_=s.value_width*s.key_dim;
        const size_t floats=nodes*((s.taps-1)*channels+channels+2*s.value_heads+2*keys+
                                   s.value_width+s.value_width*s.key_dim+2*s.value_width);
        bytes_=floats*sizeof(float);
        int previous=0; check(cudaGetDevice(&previous)); check(cudaSetDevice(device_));
        try {
            check(cudaMalloc(&allocation_,bytes_));
            check(cudaEventCreateWithFlags(&used_,cudaEventDisableTiming));
            float* p=allocation_;auto take=[&](size_t n){float* r=p;p+=n;return r;};
            history=take(nodes*(s.taps-1)*channels);qkv=take(nodes*channels);
            alpha=take(nodes*s.value_heads);beta=take(nodes*s.value_heads);
            q=take(nodes*keys);k=take(nodes*keys);v=take(nodes*s.value_width);
            states=take(nodes*s.value_width*s.key_dim);recurrent=take(nodes*s.value_width);gated=take(nodes*s.value_width);
            check(cudaSetDevice(previous));
        } catch (...) {
            if(used_)cudaEventDestroy(used_);if(allocation_)cudaFree(allocation_);cudaSetDevice(previous);throw;
        }
    }
    Qwen4GdnTreeWorkspace(const Qwen4GdnTreeWorkspace&)=delete;
    Qwen4GdnTreeWorkspace& operator=(const Qwen4GdnTreeWorkspace&)=delete;
    ~Qwen4GdnTreeWorkspace() {
        int previous=0;if(cudaGetDevice(&previous)!=cudaSuccess||cudaSetDevice(device_)!=cudaSuccess)return;
        if(recorded_)cudaEventSynchronize(used_);if(used_)cudaEventDestroy(used_);if(allocation_)cudaFree(allocation_);cudaSetDevice(previous);
    }
    size_t bytes() const noexcept { return bytes_; }
    void wait_for_reuse(cudaStream_t stream) const { if(recorded_)check(cudaStreamWaitEvent(stream,used_,0)); }
    void mark_used(cudaStream_t stream) { check(cudaEventRecord(used_,stream));recorded_=true; }
    // Both images are independent of this workspace and may be passed to the
    // existing GDN restore_device() APIs. This does not atomically publish them.
    // Producers on other streams must have been joined with mark_used().
    Qwen4GdnTreeSnapshot snapshot_node(size_t node,cudaStream_t stream) {
        if(node>=nodes_)throw std::invalid_argument("invalid GDN tree snapshot node");
        int current=-1;check(cudaGetDevice(&current));
        if(current!=device_)throw std::invalid_argument("GDN snapshot on wrong device");
        try {
            wait_for_reuse(stream);
            auto recurrence=recurrent_snapshots_.save(device_,states+node*state_floats_,state_floats_*sizeof(float),stream);
            auto convolution=convolution_snapshots_.save(device_,history+node*history_floats_,history_floats_*sizeof(float),stream);
            if(!recurrence||!convolution)throw Qwen4GdnTreePoolExhausted();
            mark_used(stream);
            return {std::move(recurrence),std::move(convolution)};
        } catch (...) {
            cudaStreamSynchronize(stream);
            throw;
        }
    }
};
}
