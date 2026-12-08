#include "../backends/qwen4_gdn_tp2.hpp"
#include <cuda_runtime.h>
#include <bit>
#include <cstdint>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace sm120;
static void check(cudaError_t e) { if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
static float bf16(float x) {auto b=std::bit_cast<uint32_t>(x); return std::bit_cast<float>((b+0x7fffu+((b>>16)&1u))&0xffff0000u);}
static void exact(std::span<const float> a, std::span<const float> b) {
    if (a.size()!=b.size()) throw std::runtime_error("size mismatch");
    for (size_t i=0;i<a.size();++i) if (std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i])) throw std::runtime_error("mismatch at " + std::to_string(i));
}
struct Fixture {
    int device; cudaStream_t stream{}; cudaEvent_t ready{}; float* buffer{}; size_t cursor{};
    explicit Fixture(int d):device(d) { check(cudaSetDevice(d)); check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)); check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming)); check(cudaMalloc(&buffer,200000*sizeof(float))); }
    ~Fixture() { cudaSetDevice(device); cudaStreamSynchronize(stream); cudaFree(buffer); cudaEventDestroy(ready); cudaStreamDestroy(stream); }
    Qwen4DeviceActivation put(std::span<const float> x) { auto p=buffer+cursor; cursor+=x.size(); check(cudaMemcpyAsync(p,x.data(),x.size_bytes(),cudaMemcpyHostToDevice,stream)); return {p,x.size(),device,ready}; }
    std::vector<float> get(Qwen4DeviceActivation x) { check(cudaSetDevice(device)); check(cudaStreamWaitEvent(stream,static_cast<cudaEvent_t>(x.ready),0)); std::vector<float> v(x.size); check(cudaMemcpyAsync(v.data(),x.data,v.size()*sizeof(float),cudaMemcpyDeviceToHost,stream)); check(cudaStreamSynchronize(stream)); return v; }
};
int main() {
    constexpr size_t kh=16,vh=32,dk=128,dv=128;
    constexpr float scale=0.125f, epsilon=1e-6f;
    Qwen4CudaGdn reference(0,kh,vh,dk,dv);
    Qwen4CudaGdnTp2 pair({0,1},kh,vh,dk,dv);
    std::vector<float> norm(dv, 1.0f); pair.prepare_output(norm,epsilon);
    Fixture a(0),b(1); Fixture* f[]={&a,&b};
    uint32_t seed=12345; auto sample=[&](){seed=seed*1664525u+1013904223u;return float(int(seed>>24)-128)/4096;};
    std::vector<float> q(kh*dk),k(q.size()),v(vh*dv),z(v.size()),alpha(vh),beta(vh);
    for (int token=0;token<3;++token) {
        for(auto* x:{&q,&k,&v,&z}) for(auto& n:*x)n=sample();
        for(size_t i=0;i<vh;++i){alpha[i]=0.9f+sample();beta[i]=0.5f+sample();}
        auto before=pair.checkpoint(); auto device_before=pair.checkpoint_device(); auto expected=reference.step(q,k,v,alpha,beta,scale);
        std::array<Qwen4GdnRankInput,2> in;
        for(int rank=0;rank<2;++rank) { auto& p=*f[rank]; check(cudaSetDevice(rank)); p.cursor=0;
            in[rank]={p.put(std::span(q).subspan(rank*q.size()/2,q.size()/2)),p.put(std::span(k).subspan(rank*k.size()/2,k.size()/2)),p.put(std::span(v).subspan(rank*v.size()/2,v.size()/2)),p.put(std::span(alpha).subspan(rank*vh/2,vh/2)),p.put(std::span(beta).subspan(rank*vh/2,vh/2)),p.put(std::span(z).subspan(rank*z.size()/2,z.size()/2))}; check(cudaEventRecord(p.ready,p.stream)); }
        auto invalid=in; invalid[1].q.device=0; try {pair.step(invalid,scale);throw std::runtime_error("invalid device accepted");} catch(const std::invalid_argument&){}
        for(size_t rank=0;rank<2;++rank) exact(pair.checkpoint().rank[rank],before.rank[rank]);
        for(int fail_rank=0;fail_rank<2;++fail_rank) {
            pair.test_fail_after_rank(fail_rank);
            bool failed=false; try {(void)pair.step(in,scale);} catch(const std::runtime_error&) {failed=true;}
            if(!failed) throw std::runtime_error("injection did not fire");
            failed=false; try {(void)pair.step(in,scale);} catch(const std::logic_error&) {failed=true;}
            if(!failed) throw std::runtime_error("retry before restore accepted");
            pair.restore_device(device_before);
            auto restored=pair.checkpoint();
            for(size_t rank=0;rank<2;++rank) exact(restored.rank[rank],before.rank[rank]);
        }
        auto out=pair.step(in,scale);
        for(size_t rank=0;rank<2;++rank) exact(f[rank]->get(out.recurrent[rank]),std::span(expected).subspan(rank*expected.size()/2,expected.size()/2));
        std::vector<float> expected_gate(v.size());
        for(size_t h=0;h<vh;++h) {float squared=0; for(size_t d=0;d<dv;++d) squared+=expected[h*dv+d]*expected[h*dv+d];
            float rms=1.0f/std::sqrt(squared/dv+epsilon); for(size_t d=0;d<dv;++d) {size_t i=h*dv+d; expected_gate[i]=bf16(expected[i]*rms*norm[d]*(1.0f/(1.0f+std::exp(-z[i]))));}}
        for(size_t rank=0;rank<2;++rank) exact(f[rank]->get(out.gated[rank]),std::span(expected_gate).subspan(rank*expected_gate.size()/2,expected_gate.size()/2));
        auto state=reference.checkpoint(); auto state2=pair.checkpoint();
        for(size_t rank=0;rank<2;++rank) exact(state2.rank[rank],std::span(state).subspan(rank*state.size()/2,state.size()/2));
        auto malformed=before; malformed.rank[1].pop_back();
        try { pair.restore(malformed); throw std::runtime_error("invalid checkpoint accepted"); } catch(const std::invalid_argument&) {}
        auto unchanged=pair.checkpoint(); for(size_t rank=0;rank<2;++rank) exact(unchanged.rank[rank],state2.rank[rank]);
        pair.restore_device(device_before); auto again=pair.step(in,scale);
        for(size_t rank=0;rank<2;++rank) exact(f[rank]->get(again.recurrent[rank]),std::span(expected).subspan(rank*expected.size()/2,expected.size()/2));
    }
    Qwen4CudaGdnTp2 foreign({0,1},kh,vh,dk,dv);foreign.prepare_output(norm,epsilon);
    auto foreign_image=foreign.checkpoint_device();
    auto before_foreign=pair.checkpoint();bool rejected=false;
    try {pair.restore_device(foreign_image);} catch(const std::invalid_argument&) {rejected=true;}
    if(!rejected)throw std::runtime_error("foreign checkpoint accepted");
    auto after_foreign=pair.checkpoint();for(size_t r=0;r<2;++r)exact(before_foreign.rank[r],after_foreign.rank[r]);
    std::vector<Qwen4GdnTp2DeviceCheckpoint> images;
    for(int i=0;i<16;++i)images.push_back(pair.checkpoint_device());
    rejected=false;try {(void)pair.checkpoint_device();}catch(const std::runtime_error&){rejected=true;}
    if(!rejected)throw std::runtime_error("snapshot saturation not rejected");
    pair.restore_device(images[3]); auto recovered=pair.checkpoint();
    for(size_t r=0;r<2;++r)exact(recovered.rank[r],before_foreign.rank[r]);
    std::cout << "F024 GDN TP2 device snapshots, foreign rejection, saturation and rollback PASS\n";
}
