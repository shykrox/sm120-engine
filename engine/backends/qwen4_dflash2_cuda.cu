#include "qwen4_dflash2_cuda.hpp"
#include "qwen4_head_cuda.hpp"
#include "../model_formats/qwen4_weights.hpp"
#include "../resident/dflash2.cuh"
#include <bit>
#include <cstdlib>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>

namespace sm120 {
namespace {
using resident::BF16;
void check_cuda(cudaError_t status, const char* message) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(message)+": "+cudaGetErrorString(status));
}
struct DeleteDevice {
    int device;
    void operator()(void* ptr) const noexcept { if (ptr) { cudaSetDevice(device); cudaFree(ptr); } }
};
template<class T> using Device = std::unique_ptr<T,DeleteDevice>;
__global__ void embed_two_rows(const BF16* rows, BF16* result, size_t hidden) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if (i<hidden) result[size_t(blockIdx.y)*hidden+i]=rows[(blockIdx.y ? hidden : 0)+i];
}
uint16_t to_bf16(float value) {
    if (!std::isfinite(value)) throw std::runtime_error("non-finite Qwen4 DFlash input");
    const auto bits=std::bit_cast<uint32_t>(value);
    return uint16_t((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}
struct Rank {
    const int id;
    cudaStream_t stream=nullptr;
    Qwen4Weights& pack;
    Qwen4CudaHead &left,&right;
    Qwen4Dflash2Traffic traffic;
    Device<BF16> rows{nullptr,DeleteDevice{0}};
    Rank(int dev, Qwen4Weights& p,Qwen4CudaHead& a,Qwen4CudaHead& b)
        : id(dev),pack(p),left(a),right(b),rows(nullptr,DeleteDevice{dev}) {
        select(); check_cuda(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create DFlash stream");
        try { rows=allocate<BF16>(2*pack.hidden_size()); }
        catch (...) { cudaStreamDestroy(stream); stream=nullptr; throw; }
    }
    ~Rank() { cudaSetDevice(id); if(stream) { cudaStreamSynchronize(stream); cudaStreamDestroy(stream); } }
    void select() const { check_cuda(cudaSetDevice(id),"select DFlash GPU"); }
    template<class T> Device<T> allocate(size_t n) {
        if (n>std::numeric_limits<size_t>::max()/sizeof(T)) throw std::overflow_error("DFlash allocation overflow");
        size_t free=0,total=0; check_cuda(cudaMemGetInfo(&free,&total),"query DFlash memory");
        constexpr size_t reserve=256*1024*1024;
        if (free<reserve || n*sizeof(T)>free-reserve) throw std::runtime_error("insufficient DFlash GPU memory");
        T* p=nullptr; check_cuda(cudaMalloc(&p,n*sizeof(T)),"allocate DFlash weights"); return Device<T>(p,DeleteDevice{id});
    }
    Device<BF16> load(const Model& model,const std::string& name,const std::vector<size_t>& shape,
                      std::span<unsigned char> staging) {
        size_t count=1; for(size_t n:shape) { if(n && count>std::numeric_limits<size_t>::max()/n) throw std::overflow_error("DFlash shape"); count*=n; }
        auto out=allocate<BF16>(count);
        model.read_tensor_bf16(name,shape,staging.data(),staging.size(),[&](size_t offset,const unsigned char* bytes,size_t size) {
            check_cuda(cudaMemcpy(reinterpret_cast<unsigned char*>(out.get())+offset,bytes,size,cudaMemcpyHostToDevice),"upload DFlash BF16");
            traffic.weights_h2d += size;
        });
        return out;
    }
    void embed_draft(int anchor,int mask,BF16* output,size_t width,size_t count) {
        if(anchor<0 || mask<0 || width!=pack.hidden_size()) throw std::invalid_argument("invalid DFlash embedding");
        auto a=pack.embedding_row(size_t(anchor)), m=pack.embedding_row(size_t(mask));
        std::vector<uint16_t> host(2*width);
        for(size_t i=0;i<width;++i) { host[i]=to_bf16(a[i]); host[width+i]=to_bf16(m[i]); }
        check_cuda(cudaMemcpyAsync(rows.get(),host.data(),host.size()*2,cudaMemcpyHostToDevice,stream),"upload DFlash embedding");
        traffic.embedding_h2d += host.size()*2;
        embed_two_rows<<<dim3((width+255)/256,count),256,0,stream>>>(rows.get(),output,width);
        check_cuda(cudaStreamSynchronize(stream),"complete DFlash embedding");
    }
    void project_draft_logits(const BF16* input,BF16* output,size_t count,size_t vocab,size_t width) {
        std::vector<uint16_t> hidden(count*width), logits(count*vocab);
        check_cuda(cudaMemcpyAsync(hidden.data(),input,hidden.size()*2,cudaMemcpyDeviceToHost,stream),"download DFlash head input");
        check_cuda(cudaStreamSynchronize(stream),"wait DFlash head input");
        traffic.head_hidden_d2h += hidden.size()*2;
        for(size_t row=0;row<count;++row) {
            std::vector<float> activation(width);
            for(size_t i=0;i<width;++i) activation[i]=std::bit_cast<float>(uint32_t(hidden[row*width+i])<<16);
            auto a=left.project(activation), b=right.project(activation);
            if(a.size()+b.size()!=vocab) throw std::runtime_error("DFlash Q6 head geometry");
            for(size_t i=0;i<a.size();++i) logits[row*vocab+i]=to_bf16(a[i]);
            for(size_t i=0;i<b.size();++i) logits[row*vocab+a.size()+i]=to_bf16(b[i]);
        }
        select();
        check_cuda(cudaMemcpyAsync(output,logits.data(),logits.size()*2,cudaMemcpyHostToDevice,stream),"upload DFlash Q6 logits");
        check_cuda(cudaStreamSynchronize(stream),"complete DFlash Q6 logits");
        traffic.head_logits_h2d += logits.size()*2;
    }
    // The rank's stream produces the BF16 rows and consumes the resulting
    // candidates. The head operation joins its two shard streams before it
    // returns; in diagnostic mode it also fills the original full logits.
    bool project_draft_top16(const BF16* input,size_t count,size_t vocab,size_t width,
                             int* candidates,float* unary,BF16* diagnostic_logits) {
        if (!std::getenv("SM120_F023C3_DRAFT_HEAD")) return false;
        if (id != 0) throw std::logic_error("F023C3 draft head requires the draft on GPU0");
        left.project_draft_top16(input,count,vocab,width,static_cast<void*>(stream),right,
                                 candidates,unary,diagnostic_logits);
        ++traffic.draft_head_batches;
        return true;
    }
};
}
struct Qwen4CudaDflash2::Storage {
    speculative::DFlash2Config config;
    size_t capacity, ring, last_position = 0;
    bool proposal_valid = false;
    std::vector<size_t> positions;
    std::vector<unsigned> masks;
    Rank rank;
    resident::dflash2::Runtime<Rank> draft;
    Storage(Qwen4Weights& pack,const Model& model,const speculative::DFlash2Config& c,
            Qwen4CudaHead& a,Qwen4CudaHead& b,size_t max_positions,int device)
        : config(c),capacity(max_positions),ring(std::min(max_positions,c.window)+c.block_size),
          positions(ring,std::numeric_limits<size_t>::max()),masks(ring,0),
          rank(device,pack,a,b),draft(rank,model,c,max_positions,true) {
        if (!capacity || config.boundaries.empty() || config.boundaries.size()>31)
            throw std::invalid_argument("invalid DFlash capture geometry");
    }
    void validate_prefix(size_t position) const {
        if (position>capacity || config.block_size>capacity-position)
            throw std::out_of_range("DFlash proposal exceeds capacity");
        const unsigned expected=(1U<<config.boundaries.size())-1;
        for(size_t i=config.prefix_start(position);i<position;++i)
            if(positions[i%ring]!=i || masks[i%ring]!=expected)
                throw std::logic_error("DFlash prefix has missing or overwritten target captures");
    }
};
Qwen4CudaDflash2::Qwen4CudaDflash2(Qwen4Weights& pack,const Model& model,const speculative::DFlash2Config& config,
    Qwen4CudaHead& a,Qwen4CudaHead& b,size_t capacity,int device)
    : storage_(std::make_unique<Storage>(pack,model,config,a,b,capacity,device)) {}
Qwen4CudaDflash2::~Qwen4CudaDflash2()=default;
void Qwen4CudaDflash2::capture(size_t boundary,size_t position,Qwen4DeviceActivation input) {
    auto& state=*storage_; auto& rank=state.rank;
    const auto it=std::find(state.config.boundaries.begin(),state.config.boundaries.end(),boundary);
    if(position < state.last_position) throw std::logic_error("DFlash capture requires rewind before changing history");
    if(position>=state.capacity || it==state.config.boundaries.end())
        throw std::invalid_argument("unknown DFlash capture boundary or position");
    if(input.device!=rank.id || !input.data || !input.ready || input.size!=rank.pack.hidden_size())
        throw std::invalid_argument("invalid DFlash capture view");
    rank.select();
    check_cuda(cudaStreamWaitEvent(rank.stream,static_cast<cudaEvent_t>(input.ready),0),"wait DFlash tap");
    storage_->draft.capture_boundary(boundary,position,input.data);
    check_cuda(cudaStreamSynchronize(rank.stream),"complete DFlash tap before reuse");
    const auto slot=position%state.ring;
    if(state.positions[slot]!=position) { state.positions[slot]=position; state.masks[slot]=0; }
    state.masks[slot] |= 1U << size_t(it-state.config.boundaries.begin());
    ++rank.traffic.captures;
}
void Qwen4CudaDflash2::capture_host(size_t boundary, size_t position, std::span<const float> input) {
    auto& state = *storage_; auto& rank = state.rank;
    const auto it = std::find(state.config.boundaries.begin(), state.config.boundaries.end(), boundary);
    if (position < state.last_position || position >= state.capacity || it == state.config.boundaries.end() ||
        input.size() != rank.pack.hidden_size())
        throw std::invalid_argument("invalid DFlash host capture");
    rank.select();
    float* buffer = nullptr;
    check_cuda(cudaMalloc(&buffer, input.size_bytes()), "allocate DFlash host capture");
    try {
        check_cuda(cudaMemcpyAsync(buffer, input.data(), input.size_bytes(), cudaMemcpyHostToDevice, rank.stream),
                   "upload DFlash host capture");
        state.draft.capture_boundary(boundary, position, buffer);
        check_cuda(cudaStreamSynchronize(rank.stream), "complete DFlash host capture");
    } catch (...) {
        cudaStreamSynchronize(rank.stream);
        cudaFree(buffer);
        throw;
    }
    check_cuda(cudaFree(buffer), "release DFlash host capture");
    const auto slot = position % state.ring;
    if (state.positions[slot] != position) { state.positions[slot] = position; state.masks[slot] = 0; }
    state.masks[slot] |= 1U << size_t(it - state.config.boundaries.begin());
    ++rank.traffic.captures;
}
std::vector<int> Qwen4CudaDflash2::propose(int anchor,size_t position) {
    auto& state=*storage_;
    state.validate_prefix(position);
    if(position<state.last_position) throw std::logic_error("DFlash proposal requires rewind");
    if (anchor<0 || size_t(anchor)>=state.config.vocab) throw std::invalid_argument("invalid DFlash anchor");
    // The attempted forward overwrites selector scratch even when it fails.
    // Never expose those buffers as the result of an earlier successful proposal.
    state.proposal_valid=false;
    auto result=state.draft.propose(anchor,position,false).tokens;
    state.last_position=position; state.proposal_valid=true;
    return result;
}
Qwen4Dflash2Trace Qwen4CudaDflash2::propose_trace(int anchor,size_t position) {
    auto& state=*storage_; state.validate_prefix(position);
    if(position<state.last_position) throw std::logic_error("DFlash proposal requires rewind");
    if(anchor<0 || size_t(anchor)>=state.config.vocab) throw std::invalid_argument("invalid DFlash anchor");
    state.proposal_valid=false;
    auto result=state.draft.propose(anchor,position,true); state.last_position=position; state.proposal_valid=true;
    return {std::move(result.tokens),std::move(result.candidates),std::move(result.unary),std::move(result.selector_hidden),std::move(result.conditioning_input),std::move(result.conditioned),std::move(result.full_logits),std::move(result.head_input),std::move(result.layer_norms),std::move(result.first_layer_stages),std::move(result.selector_hidden_f32),std::move(result.all_layer_stages),std::move(result.conditioning_history),std::move(result.diagnostic_kv)};
}
Qwen4Dflash2Traffic Qwen4CudaDflash2::traffic() const { return storage_->rank.traffic; }
std::vector<uint16_t> Qwen4CudaDflash2::prefix_cache(size_t position) const {
    storage_->validate_prefix(position);
    return storage_->draft.prefix_cache(position);
}
std::vector<Qwen4Dflash2Candidate> Qwen4CudaDflash2::conditional_candidates(size_t slot,int predecessor) {
    auto& state=*storage_;
    if(!state.proposal_valid) throw std::logic_error("DFlash2 conditional candidates require a current proposal");
    auto source=state.draft.conditional_candidates(slot,predecessor);
    std::vector<Qwen4Dflash2Candidate> result; result.reserve(source.size());
    for(auto x:source) result.push_back({x.token,x.log_probability});
    return result;
}
void Qwen4CudaDflash2::discard_uncommitted(size_t position) {
    auto& state=*storage_;
    if(position<state.last_position || position>state.capacity)
        throw std::invalid_argument("invalid DFlash uncommitted boundary");
    for(size_t i=0;i<state.ring;++i)
        if(state.positions[i]!=std::numeric_limits<size_t>::max() && state.positions[i]>=position) {
            state.positions[i]=std::numeric_limits<size_t>::max(); state.masks[i]=0;
        }
}
void Qwen4CudaDflash2::synchronize_prefix(size_t position) {
    auto& state=*storage_;
    if(state.last_position != 0) throw std::logic_error("DFlash prefix already synchronized");
    state.validate_prefix(position);
    discard_uncommitted(position);
    state.draft.reset_conditioning(); state.last_position=position; state.proposal_valid=false;
}
void Qwen4CudaDflash2::commit_prefix(size_t position) {
    auto& state=*storage_;
    if(position<state.last_position || position-state.last_position>state.config.block_size)
        throw std::invalid_argument("invalid DFlash commit prefix");
    state.validate_prefix(position);
    for(size_t i=0;i<state.ring;++i)
        if(state.positions[i]!=std::numeric_limits<size_t>::max() && state.positions[i]>=position) {
            state.positions[i]=std::numeric_limits<size_t>::max(); state.masks[i]=0;
        }
    state.last_position=position; state.proposal_valid=false;
}
void Qwen4CudaDflash2::rewind(size_t position) {
    auto& state=*storage_;
    if(position>state.last_position) throw std::invalid_argument("DFlash rewind cannot advance");
    state.validate_prefix(position);
    for(size_t i=0;i<state.ring;++i)
        if(state.positions[i]!=std::numeric_limits<size_t>::max() && state.positions[i]>=position) {
            state.positions[i]=std::numeric_limits<size_t>::max(); state.masks[i]=0;
        }
    state.draft.reset_conditioning(); state.last_position=position; state.proposal_valid=false;
}
}
