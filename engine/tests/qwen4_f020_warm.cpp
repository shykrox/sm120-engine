#include "../runtime/qwen4_inference.hpp"
#include <array>
#include <bit>
#include <chrono>
#include <iostream>
#include <optional>
#include <stdexcept>
using namespace sm120;
static bool equal_bits(const std::vector<float>& a,const std::vector<float>& b) {
    if(a.size()!=b.size()) return false;
    for(size_t i=0;i<a.size();++i)
        if(std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i])) return false;
    return true;
}
int main(int argc,char** argv) {
    if(argc!=2) return 2;
    try {
        Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);
        std::array<std::vector<size_t>,2> placement;
        for(size_t i=0;i<40;++i) placement[i%2].push_back(i);
        Qwen4CudaExperts a(pack,0,placement[0],true),b(pack,1,placement[1],true);
        Qwen4CpuGraph graph(pack,40,&a,&b,true,true,true,true);
        graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);
        graph.use_cuda_device_route(true,true);graph.use_cuda_residuals();graph.use_cuda_gdn_device();
        graph.use_cuda_qsa_tp2(8256,true);
        constexpr std::array<uint64_t,10> pattern{2229,5631,1725,56485,13,1900,5631,1725,56485,13};
        std::array<uint64_t,32> ids{};
        for(size_t i=0;i<ids.size();++i) ids[i]=pattern[i%pattern.size()];
        auto initial=graph.checkpoint();
        auto t0=std::chrono::steady_clock::now();graph.step_chunk(ids);auto t1=std::chrono::steady_clock::now();
        graph.restore(initial);
        std::cout << "warmup_chunk_ms=" << std::chrono::duration<double,std::milli>(t1-t0).count() << std::endl;
        for(size_t context:{512}) for(size_t repetition=1;repetition<=3;++repetition) {
            std::vector<float> first; std::optional<Qwen4CpuGraph::Checkpoint> first_state;
            for(size_t order=0;order<2;++order) {
                const bool candidate=(repetition%2 ? order==1 : order==0);
                graph.use_tensor_prefill(candidate);
                auto saved=graph.checkpoint();
                auto started=std::chrono::steady_clock::now();
                std::vector<float> last;
                for(size_t offset=0;offset<context;offset+=32) {
                    for(size_t i=0;i<32;++i) ids[i]=pattern[(offset+i)%pattern.size()];
                    auto rows=graph.step_chunk(ids);last=std::move(rows.back());
                }
                auto ended=std::chrono::steady_clock::now();
                auto state=graph.checkpoint();
                if(!order) { first=last;first_state.emplace(std::move(state)); }
                else std::cout << "comparison context=" << context << " repetition=" << repetition
                               << " residual_equal=" << equal_bits(first,last)
                               << " state_bitwise=" << state.bitwise_equivalent(*first_state) << std::endl;
                std::cout << "context=" << context << " repetition=" << repetition
                          << " candidate=" << candidate << " prefill_only_ms="
                          << std::chrono::duration<double,std::milli>(ended-started).count() << std::endl;
                graph.restore(saved);
            }
        }
        return 0;
    } catch(const std::exception& e){std::cerr << e.what() << '\n';return 1;}
}
