#include "../runtime/qwen4_inference.hpp"
#include <array>
#include <bit>
#include <iostream>

struct Tap final : sm120::Qwen4AttentionTap {
    std::vector<float> value;
    bool wants(size_t layer) const override { return layer == 0; }
    void capture(size_t, size_t, sm120::Qwen4DeviceActivation input) override {
        value = sm120::qwen4_download_activation(input);
    }
};
static bool equal_bits(std::span<const float> a, std::span<const float> b) {
    return std::ranges::equal(a,b,[](float x,float y){return std::bit_cast<uint32_t>(x)==std::bit_cast<uint32_t>(y);});
}
int main(int argc,char** argv) try {
    if(argc!=2 && argc!=3) throw std::invalid_argument("expected PACK [PREFIX]");
    const size_t prefix=argc==3?std::stoull(argv[2]):1;
    if(!prefix||prefix>8192)throw std::invalid_argument("invalid prefix");
    sm120::Qwen4Weights pack(argv[1],sm120::Qwen4Weights::Tensor::embedding);
    const std::array<size_t,1> placement{0};
    sm120::Qwen4CudaExperts rank0(pack,0,placement,true);
    sm120::Qwen4CpuGraph graph(pack,1,&rank0,nullptr,true,true,true,false);
    graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);graph.use_cuda_device_route(false,true);
    graph.use_cuda_residuals();graph.use_cuda_gdn_device();
    const std::array<uint64_t,4> history{2229,5631,1725,13};
    for(size_t i=0;i<prefix;++i)graph.step(history[i%history.size()]);
    auto root=graph.checkpoint();const size_t position=graph.position();
    const std::array<uint64_t,8> ids{5631,1725,56485,13,1900,271,13682,59};
    const std::array<int,8> parents{-1,0,0,1,2,3,4,0};
    const auto result=graph.tree_layer0_parallel(parents,ids);
    if(result.residuals.size()!=8||graph.position()!=position||!root.bitwise_equivalent(graph.checkpoint()))throw std::runtime_error("tree changed prefix");
    for(size_t node=0;node<ids.size();++node){
        graph.restore_benchmark_prefix(root);
        std::vector<size_t> path;for(int cursor=int(node);cursor>=0;cursor=parents[size_t(cursor)])path.push_back(size_t(cursor));std::ranges::reverse(path);
        std::vector<float> out;for(size_t slot:path)out=graph.step(ids[slot]);
        if(!equal_bits(out,result.residuals[node]))throw std::runtime_error("layer0 residual differs at node "+std::to_string(node));
        auto state=graph.layer0_gdn_values();
        if(!equal_bits(state.first,sm120::qwen4_snapshot_read(result.recurrent[node]))||!equal_bits(state.second,sm120::qwen4_snapshot_read(result.convolution[node])))throw std::runtime_error("layer0 state differs at node "+std::to_string(node));
    }
    graph.restore_benchmark_prefix(root);
    auto bad=ids;bad.back()=UINT64_MAX;bool rejected=false;try{(void)graph.tree_layer0_parallel(parents,bad);}catch(const std::exception&){rejected=true;}
    if(!rejected||graph.position()!=position||!root.bitwise_equivalent(graph.checkpoint()))throw std::runtime_error("failed tree changed prefix");
    auto badparents=parents;badparents[4]=4;rejected=false;
    try{(void)graph.tree_layer0_parallel(badparents,ids);}catch(const std::invalid_argument&){rejected=true;}
    if(!rejected||graph.position()!=position||!root.bitwise_equivalent(graph.checkpoint()))throw std::runtime_error("invalid parent changed prefix");
    const auto again=graph.tree_layer0_parallel(parents,ids);
    for(size_t node=0;node<ids.size();++node){
        if(!equal_bits(result.residuals[node],again.residuals[node])||
           !equal_bits(sm120::qwen4_snapshot_read(result.recurrent[node]),sm120::qwen4_snapshot_read(again.recurrent[node]))||
           !equal_bits(sm120::qwen4_snapshot_read(result.convolution[node]),sm120::qwen4_snapshot_read(again.convolution[node])))
            throw std::runtime_error("tree reuse changed results");
    }
    if(graph.position()!=position||!root.bitwise_equivalent(graph.checkpoint()))throw std::runtime_error("tree reuse changed prefix");
    std::cout<<"F023D5_REAL_LAYER0 prefix="<<prefix<<" nodes=8 residuals_states_bitwise=1 prefix_preserved=1 errors=1 PASS\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
