#include "../runtime/qwen4_inference.hpp"
#include <array>
#include <bit>
#include <iostream>
#include <optional>
#include <stdexcept>

using namespace sm120;
static bool equal_bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size()!=b.size()) return false;
    for (size_t i=0;i<a.size();++i)
        if (std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i])) return false;
    return true;
}
int main(int argc,char** argv) {
    if (argc<2 || argc>3) return 2;
    try {
        Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);
        std::array<std::vector<size_t>,2> placement;
        for (size_t i=0;i<40;++i) placement[i%2].push_back(i);
        Qwen4CudaExperts rank0(pack,0,placement[0],true),rank1(pack,1,placement[1],true);
        Qwen4CpuGraph graph(pack,40,&rank0,&rank1,true,true,true,true);
        graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);
        graph.use_cuda_device_route(true,true);graph.use_cuda_residuals();graph.use_cuda_gdn_device();
        graph.use_cuda_qsa_tp2(1200,true);
        if (argc==3 && std::string_view(argv[2])=="--no-grouped-moe") graph.use_grouped_chunk(false);
        else if (argc==3) return 2;
        constexpr std::array<uint64_t,10> pattern{2229,5631,1725,56485,13,1900,5631,1725,56485,13};
        for(size_t start=0;start<1152;start+=32) {
            std::vector<uint64_t> ids(32);
            for(size_t i=0;i<ids.size();++i) ids[i]=pattern[(start+i)%pattern.size()];
            auto initial=graph.checkpoint();
            std::vector<std::vector<float>> sequential;
            for(auto id:ids) sequential.push_back(graph.step(id));
            auto expected_state=graph.checkpoint();
            graph.restore(initial);
            auto replay=graph.checkpoint();
            const auto batched=graph.step_chunk(ids);
            auto actual_state=graph.checkpoint();
            size_t first=ids.size();
            for(size_t i=0;i<ids.size();++i) if(!equal_bits(sequential[i],batched[i])) {first=i;break;}
            if(first==ids.size() && expected_state.bitwise_equivalent(actual_state)) {
                std::cout << "chunk=" << start << " residuals_states_exact PASS" << std::endl; continue;
            }
            std::cout << "FIRST chunk=" << start << " first_residual=" << (first==ids.size() ? -1 : int(start+first))
                      << " state_difference=" << actual_state.first_difference(expected_state) << std::endl;
            if(first==ids.size()) return 3;
            graph.restore(replay);
            auto again=graph.checkpoint();
            Qwen4ResidentResidualTrace seq{start+first, {}, {}}, batch{start+first, {}, {}};
            graph.observe_resident_residuals(seq);
            for(auto id:ids) graph.step(id);
            graph.restore(again);
            graph.observe_resident_residuals(batch);
            graph.step_chunk(ids);
            if(seq.layers.size()!=40 || batch.layers.size()!=40) throw std::runtime_error("incomplete per-layer trace");
            for(size_t i=0;i<40;++i) {
                if (!equal_bits(seq.attention.at(i),batch.attention.at(i))) {
                    size_t j=0;while(j<seq.attention[i].size() && std::bit_cast<uint32_t>(seq.attention[i][j])==std::bit_cast<uint32_t>(batch.attention[i][j])) ++j;
                    std::cout << "FIRST_ATTENTION position=" << start+first << " layer=" << i << " element=" << j
                              << " seq=" << std::hex << std::bit_cast<uint32_t>(seq.attention[i][j])
                              << " chunk=" << std::bit_cast<uint32_t>(batch.attention[i][j]) << std::dec << std::endl;
                }
                if(!equal_bits(seq.layers[i],batch.layers[i])) {
                size_t j=0;while(j<seq.layers[i].size() && std::bit_cast<uint32_t>(seq.layers[i][j])==std::bit_cast<uint32_t>(batch.layers[i][j])) ++j;
                std::cout << "FIRST_LAYER position=" << start+first << " layer=" << i << " element=" << j
                          << " seq=" << std::hex << std::bit_cast<uint32_t>(seq.layers[i][j])
                          << " chunk=" << std::bit_cast<uint32_t>(batch.layers[i][j]) << std::dec << std::endl;return 1;
                }
            }
            throw std::runtime_error("residual mismatch not found in trace");
        }
        std::cout << "no divergence through 1152 IDs" << std::endl;return 0;
    } catch(const std::exception& e){ std::cerr << e.what() << '\n';return 1; }
}
