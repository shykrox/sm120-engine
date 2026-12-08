#include "../backends/qwen4_qsa_tree_forward.cuh"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace sm120;
static void check(cudaError_t s) { if(s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s)); }
static void require(bool b,const char* s) { if(!b) throw std::runtime_error(s); }
template<class T> struct Device {
    T* p=nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&p,n*sizeof(T))); }
    ~Device() { cudaFree(p); }
    void upload(const std::vector<T>& x) { check(cudaMemcpy(p,x.data(),x.size()*sizeof(T),cudaMemcpyHostToDevice)); }
};

static void check_forward_geometry() {
    using Shape = Qwen4CudaQsaCache::Shape;
    constexpr Shape geometry{16, 2, 1, 4, 1, 4, 4, 4, 4};
    constexpr std::array fields{&Shape::capacity, &Shape::heads, &Shape::kv_heads, &Shape::head_dim,
        &Shape::index_heads, &Shape::index_dim, &Shape::block_size, &Shape::block_budget, &Shape::split_width};
    Qwen4QsaTreePrefixView prefix;
    prefix.shape = geometry;
    prefix.rotary_pairs = 2;
    prefix.rms_epsilon = 1e-6f;
    const Qwen4QsaTreePrepareWeights weights{nullptr, nullptr, nullptr, nullptr, nullptr, 2, 1e-6f};
    constexpr std::array parents{-1};
    constexpr std::array<size_t, 1> positions{0};
    const auto rejects_geometry = [&](Shape shape, Qwen4QsaTreePrepareWeights prepared) {
        try {
            (void)launch_qwen4_qsa_tree_forward(nullptr, shape, prepared, prefix, parents, positions, {}, {});
        } catch (const std::invalid_argument& error) {
            return std::string_view(error.what()).find("differs from the cache geometry") != std::string_view::npos;
        }
        return false;
    };
    for (auto field : fields) {
        auto wrong = geometry;
        ++(wrong.*field);
        require(rejects_geometry(wrong, weights), "QSA forward accepted a different cache dimension");
    }
    auto wrong_weights = weights;
    ++wrong_weights.pairs;
    require(rejects_geometry(geometry, wrong_weights), "QSA forward accepted a different rotary width");
    wrong_weights = weights;
    wrong_weights.epsilon *= 2;
    require(rejects_geometry(geometry, wrong_weights), "QSA forward accepted a different normalization epsilon");
}

int main(int argc, char** argv) try {
    check_forward_geometry();
    if (argc == 2 && std::string_view(argv[1]) == "--host-only") {
        std::cout << "QSA tree cache geometry rejection PASS\n";
        return 0;
    }
    if (argc != 1) throw std::invalid_argument("expected no arguments or --host-only");
    constexpr size_t prefix=3, nodes=4, kv=4, index=4;
    const Qwen4CudaQsaCache::Shape shape{16,2,1,4,1,4,4,4,4};
    for (int gpu:{0,1}) {
        check(cudaSetDevice(gpu));
        Qwen4CudaQsaCache actual(gpu,shape), reference(gpu,shape);
        const std::array<float,2> freq{.1f,.01f}; const std::array<float,4> norm{};
        actual.prepare_device(1e-6f,freq,norm,norm,norm,norm);
        reference.prepare_device(1e-6f,freq,norm,norm,norm,norm);
        std::vector<__nv_bfloat16> keys(nodes*kv); std::vector<__half> values(nodes*kv),pools(nodes*index);
        std::vector<float> raw(nodes*index); std::vector<int> invalid(nodes);
        const std::array<size_t,3> path{0,2,3}; const std::array<int,4> parents{-1,0,0,2};
        auto step=[&](Qwen4CudaQsaCache& cache,size_t pos,int seed) {
            std::vector<float> query(8),key(kv),value(kv),rawkey(index),pool;
            for(size_t i=0;i<query.size();++i) query[i]=float(seed+int(i))/32;
            for(size_t i=0;i<kv;++i) {
                key[i]=float(seed+int(i))/16; value[i]=float(seed-int(i))/16;
                rawkey[i]=float(seed+2*int(i))/16;
            }
            if ((pos+1)%4==0) pool.assign(index,float(seed)/16);
            (void)cache.attend(pos,query,key,value,{},pool,nullptr,nullptr,rawkey);
            return std::array<std::vector<float>,4>{key,value,rawkey,pool};
        };
        for(size_t pos=0;pos<prefix;++pos) { step(actual,pos,int(pos)+1); step(reference,pos,int(pos)+1); }
        const auto before=actual.read_valid_cache(prefix);
        for(size_t row=0;row<path.size();++row) {
            const auto v=step(reference,prefix+row,int(row)+9); const size_t slot=path[row];
            for(size_t d=0;d<kv;++d) { keys[d*nodes+slot]=__float2bfloat16_rn(v[0][d]); values[slot*kv+d]=__float2half_rn(v[1][d]); }
            for(size_t d=0;d<index;++d) { raw[slot*index+d]=v[2][d]; if(!v[3].empty()) pools[slot*index+d]=__float2half_rn(v[3][d]); }
        }
        Device<__nv_bfloat16> dkeys(keys.size()); Device<__half> dvalues(values.size()),dpools(pools.size());
        Device<float> draw(raw.size()); Device<int> dstatus(invalid.size());
        dkeys.upload(keys); dvalues.upload(values); dpools.upload(pools); draw.upload(raw); dstatus.upload(invalid);
        cudaEvent_t ready=nullptr; check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming)); check(cudaEventRecord(ready));
        auto view=actual.tree_prefix_view(prefix);
        require(view.shape == shape && view.rotary_pairs == freq.size() && view.rms_epsilon == 1e-6f,
                "QSA prefix omitted the actual cache geometry");
        bool blocked=false;
        try { (void)step(actual,prefix,99); } catch(const std::invalid_argument&) { blocked=true; }
        require(blocked,"append allowed while QSA tree prefix is borrowed");
        auto first_version=view.version; auto first_epoch=view.epoch;
        actual.finish_tree_read(view,ready);
        view=actual.tree_prefix_view(prefix);
        require(view.version == first_version && view.epoch != first_epoch, "read changed prefix version or reused loan epoch");
        actual.finish_tree_read(view,ready);
        (void)step(actual,prefix,99);
        actual.invalidate_tree_views(); // rollback to the same logical prefix
        view=actual.tree_prefix_view(prefix);
        require(view.version != first_version, "mutation and rollback did not change prefix version");
        require(actual.read_valid_cache(prefix)==before, "mutation changed the retained prefix");
        Qwen4QsaTreeCommitView suffix{dkeys.p,dvalues.p,dpools.p,draw.p,dstatus.p,nodes,prefix,view.epoch,view.owner,gpu,ready};
        std::ranges::copy(parents, suffix.parents.begin());
        const std::array alternate_parents{-1, 0, 0, 1};
        const std::array<size_t, 1> root_path{0};
        bool rejected = false;
        try { actual.commit_tree(prefix, alternate_parents, root_path, suffix); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected && actual.read_valid_cache(prefix) == before,
                "QSA commit accepted a changed topology with an otherwise valid path");
        rejected = false;
        const std::array<size_t, 3> wrong{0,1,3};
        auto foreign=suffix; foreign.owner=reference.tree_prefix_view(prefix).owner;
        try { actual.commit_tree(prefix,parents,path,foreign); } catch(const std::invalid_argument&) { rejected=true; }
        require(rejected && actual.read_valid_cache(prefix)==before,"foreign cache accepted");
        auto alias=suffix; alias.keys=view.keys;
        rejected=false;
        try { actual.commit_tree(prefix,parents,path,alias); } catch(const std::invalid_argument&) { rejected=true; }
        require(rejected && actual.read_valid_cache(prefix)==before,"committed cache alias accepted");
        rejected=false;
        try { actual.commit_tree(prefix,parents,wrong,suffix); } catch(const std::invalid_argument&) { rejected=true; }
        require(rejected && actual.read_valid_cache(prefix)==before,"invalid path changed prefix");
        invalid[2]=1; dstatus.upload(invalid); check(cudaEventRecord(ready)); rejected=false;
        try { actual.commit_tree(prefix,parents,path,suffix); } catch(const std::runtime_error&) { rejected=true; }
        require(rejected && actual.read_valid_cache(prefix)==before,"invalid node changed prefix");
        invalid[2]=0; dstatus.upload(invalid); check(cudaEventRecord(ready)); rejected=false;
        try { actual.commit_tree(prefix,parents,path,suffix); } catch(const std::invalid_argument&) { rejected=true; }
        require(rejected,"stale tree epoch accepted");
        view=actual.tree_prefix_view(prefix); suffix.epoch=view.epoch;
        actual.commit_tree(prefix,parents,path,suffix);
        require(actual.read_valid_cache(prefix)==before,"committed prefix was changed");
        require(actual.read_valid_cache(prefix+path.size())==reference.read_valid_cache(prefix+path.size()),
                "committed QSA cache differs from sequential reference");
        std::vector<float> sum(index),expected(index);
        actual.read_pending_sum(prefix+path.size(),sum); reference.read_pending_sum(prefix+path.size(),expected);
        require(sum==expected,"committed QSA pending index differs");
        check(cudaEventDestroy(ready));
        std::cout << "gpu=" << gpu << " non-first sibling commit, status, stale epoch and prefix PASS\n";
    }
} catch(const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
