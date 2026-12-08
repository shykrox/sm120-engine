#include "qwen4_q8_tp2_runtime.hpp"
#include "qwen4_q8_tp2.cuh"
#include <cuda_runtime.h>
#include <array>
#include <limits>
#include <stdexcept>
#include <string>

namespace sm120 {
namespace {
void check(cudaError_t status,const char* where) {if(status!=cudaSuccess)throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(status));}
struct DeviceScope {
    int previous;
    explicit DeviceScope(int device) {check(cudaGetDevice(&previous),"get CUDA device");check(cudaSetDevice(device),"select CUDA device");}
    ~DeviceScope(){cudaSetDevice(previous);}
};
bool product_equals(size_t a,size_t b,size_t value){return b && a<=std::numeric_limits<size_t>::max()/b && a*b==value;}
void validate(Qwen4Q8Tp2Shard s) {
    if (!s.rows || !s.columns || s.columns%32 || s.code_stride<s.columns || s.code_stride%32 ||
        s.scale_stride != s.code_stride/32*2 || !product_equals(s.rows,s.code_stride,s.codes.size()) ||
        !product_equals(s.rows,s.scale_stride,s.scales.size())) throw std::invalid_argument("invalid TP2 Q8 shard");
}
}
struct Qwen4CudaQ8Tp2::Storage {
    struct Rank {int device;size_t columns,code_stride,scale_stride;unsigned char *codes=nullptr,*scales=nullptr;float *partial=nullptr,*remote_input=nullptr;cudaStream_t stream=nullptr;cudaEvent_t done=nullptr;};
    std::array<Rank,2> rank{};size_t rows=0;float *remote_partial=nullptr,*sum=nullptr,*rounded=nullptr;cudaEvent_t output_ready=nullptr,remote_consumed=nullptr;bool failed=false,submitted=false;
    Storage() {rank[0].device=0;rank[1].device=1;}
    void drain() noexcept {int old=0;if(cudaGetDevice(&old)!=cudaSuccess)return;for(auto& r:rank)if(cudaSetDevice(r.device)==cudaSuccess && r.stream)cudaStreamSynchronize(r.stream);cudaSetDevice(old);}
    ~Storage() {
        for(auto& r:rank) {int old=0;if(cudaGetDevice(&old)!=cudaSuccess || cudaSetDevice(r.device)!=cudaSuccess)continue;
            if(r.stream)cudaStreamSynchronize(r.stream);if(r.done)cudaEventDestroy(r.done);
            cudaFree(r.codes);cudaFree(r.scales);cudaFree(r.partial);cudaFree(r.remote_input);
            if(r.device==0){if(output_ready)cudaEventDestroy(output_ready);if(remote_consumed)cudaEventDestroy(remote_consumed);cudaFree(remote_partial);cudaFree(sum);cudaFree(rounded);}
            if(r.stream)cudaStreamDestroy(r.stream);cudaSetDevice(old);
        }
    }
};
Qwen4CudaQ8Tp2::Qwen4CudaQ8Tp2(Qwen4Q8Tp2Shard first,Qwen4Q8Tp2Shard second):storage_(std::make_unique<Storage>()) {
    validate(first);validate(second);if(first.rows!=second.rows || first.columns>std::numeric_limits<size_t>::max()-second.columns)
        throw std::invalid_argument("incompatible TP2 Q8 shards");
    auto& w=*storage_;w.rows=first.rows;
    const std::array shards{first,second};
    for(size_t i=0;i<2;++i){auto& r=w.rank[i];const auto s=shards[i];r.columns=s.columns;r.code_stride=s.code_stride;r.scale_stride=s.scale_stride;DeviceScope scope(r.device);
        int accessible=0;check(cudaDeviceCanAccessPeer(&accessible,r.device,1-r.device),"query TP2 P2P");if(!accessible)throw std::runtime_error("TP2 Q8 requires bidirectional P2P");
        auto status=cudaDeviceEnablePeerAccess(1-r.device,0);if(status==cudaErrorPeerAccessAlreadyEnabled)cudaGetLastError();else check(status,"enable TP2 P2P");
        check(cudaStreamCreateWithFlags(&r.stream,cudaStreamNonBlocking),"create TP2 Q8 stream");check(cudaEventCreateWithFlags(&r.done,cudaEventDisableTiming),"create TP2 Q8 event");
        check(cudaMalloc(&r.codes,s.codes.size()),"allocate TP2 Q8 codes");check(cudaMalloc(&r.scales,s.scales.size()),"allocate TP2 Q8 scales");check(cudaMalloc(&r.partial,w.rows*sizeof(float)),"allocate TP2 Q8 partial");
        check(cudaMemcpyAsync(r.codes,s.codes.data(),s.codes.size(),cudaMemcpyHostToDevice,r.stream),"upload TP2 Q8 codes");check(cudaMemcpyAsync(r.scales,s.scales.data(),s.scales.size(),cudaMemcpyHostToDevice,r.stream),"upload TP2 Q8 scales");
        if(i==1)check(cudaMalloc(&r.remote_input,r.columns*sizeof(float)),"allocate TP2 Q8 remote input");
        check(cudaStreamSynchronize(r.stream),"finish TP2 Q8 upload");
    }
    {DeviceScope scope(0);check(cudaMalloc(&w.remote_partial,w.rows*sizeof(float)),"allocate remote Q8 partial");check(cudaMalloc(&w.sum,w.rows*sizeof(float)),"allocate Q8 sum");check(cudaMalloc(&w.rounded,w.rows*sizeof(float)),"allocate Q8 output");check(cudaEventCreateWithFlags(&w.output_ready,cudaEventDisableTiming),"create Q8 output event");check(cudaEventCreateWithFlags(&w.remote_consumed,cudaEventDisableTiming),"create Q8 peer consumption event");}
}
Qwen4CudaQ8Tp2::~Qwen4CudaQ8Tp2()=default;
Qwen4Q8Tp2Result Qwen4CudaQ8Tp2::project(Qwen4DeviceActivation input) {
    auto& w=*storage_;if(w.failed)throw std::logic_error("TP2 Q8 requires reconstruction after failure");
    if(!input.data || !input.ready || input.device!=0 || input.size!=w.rank[0].columns+w.rank[1].columns)
        throw std::invalid_argument("invalid TP2 Q8 input view");
    {DeviceScope scope(0);cudaPointerAttributes attributes{};const auto status=cudaPointerGetAttributes(&attributes,input.data);
        if(status!=cudaSuccess){cudaGetLastError();throw std::invalid_argument("invalid TP2 Q8 input pointer");}
        if(attributes.type!=cudaMemoryTypeDevice || attributes.device!=0)throw std::invalid_argument("TP2 Q8 input is not resident on GPU0");}
    try {
        for(size_t i=0;i<2;++i){auto& r=w.rank[i];DeviceScope scope(r.device);check(cudaStreamWaitEvent(r.stream,static_cast<cudaEvent_t>(input.ready),0),"wait TP2 Q8 input");
            if(i==1 && w.submitted)check(cudaStreamWaitEvent(r.stream,w.remote_consumed,0),"wait prior TP2 Q8 peer read");
            const float* source=input.data;
            if(i==1){check(cudaMemcpyPeerAsync(r.remote_input,1,input.data+w.rank[0].columns,0,r.columns*sizeof(float),r.stream),"copy TP2 Q8 rank input");source=r.remote_input;}
            q8_row_parallel_partial<<<(w.rows+3)/4,128,0,r.stream>>>(r.codes,r.scales,source,w.rows,r.columns,r.code_stride,r.scale_stride,r.partial);
            check(cudaGetLastError(),"launch TP2 Q8 partial");check(cudaEventRecord(r.done,r.stream),"record TP2 Q8 partial");
        }
        auto& root=w.rank[0];DeviceScope scope(0);check(cudaStreamWaitEvent(root.stream,w.rank[1].done,0),"wait remote Q8 partial");
        check(cudaMemcpyPeerAsync(w.remote_partial,0,w.rank[1].partial,1,w.rows*sizeof(float),root.stream),"copy remote Q8 partial");
        check(cudaEventRecord(w.remote_consumed,root.stream),"record TP2 Q8 peer consumption");
        q8_row_parallel_finish<<<(w.rows+255)/256,256,0,root.stream>>>(root.partial,w.remote_partial,w.rows,w.sum,w.rounded);
        check(cudaGetLastError(),"launch TP2 Q8 reduction");check(cudaEventRecord(w.output_ready,root.stream),"record TP2 Q8 output");
        w.submitted=true;
    } catch(...) {w.failed=true;w.drain();throw;}
    return {{w.sum,w.rows,0,w.output_ready},{w.rounded,w.rows,0,w.output_ready}};
}
void Qwen4CudaQ8Tp2::wait_for_consumers(Qwen4DeviceActivation sum,Qwen4DeviceActivation rounded) {
    auto& w=*storage_;if(w.failed)throw std::logic_error("TP2 Q8 requires reconstruction after failure");
    if(!sum.ready || !rounded.ready || sum.device!=0 || rounded.device!=0)throw std::invalid_argument("invalid TP2 Q8 consumer event");
    try {DeviceScope scope(0);check(cudaStreamWaitEvent(w.rank[0].stream,static_cast<cudaEvent_t>(sum.ready),0),"wait TP2 Q8 sum consumer");check(cudaStreamWaitEvent(w.rank[0].stream,static_cast<cudaEvent_t>(rounded.ready),0),"wait TP2 Q8 output consumer");}
    catch(...){w.failed=true;w.drain();throw;}
}
void Qwen4CudaQ8Tp2::synchronize() noexcept {storage_->drain();}
void Qwen4CudaQ8Tp2::synchronize_checked() {
    auto& w=*storage_;if(w.failed)throw std::logic_error("TP2 Q8 requires reconstruction after failure");
    try {for(auto& r:w.rank){DeviceScope scope(r.device);check(cudaStreamSynchronize(r.stream),"finish TP2 Q8 stream");}}
    catch(...){w.failed=true;w.drain();throw;}
}
}
