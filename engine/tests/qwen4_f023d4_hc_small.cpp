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
    if(argc!=2) throw std::invalid_argument("expected PACK");
    sm120::Qwen4Weights pack(argv[1],sm120::Qwen4Weights::Tensor::embedding);
    const std::array<size_t,1> placement{0};
    sm120::Qwen4CudaExperts rank0(pack,0,placement,true);
    sm120::Qwen4CpuGraph graph(pack,1,&rank0,nullptr,true,true,true,false);
    graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);graph.use_cuda_device_route(false,true);
    graph.use_cuda_residuals();graph.use_cuda_gdn_device();
    graph.step(2229);
    const auto root=graph.checkpoint();const size_t position=graph.position();
    const std::array<uint64_t,8> ids{5631,1725,56485,13,1900,271,13682,59};
    auto inputs=graph.tree_layer0_hc_inputs(ids);
    if(graph.position()!=position||!root.bitwise_equivalent(graph.checkpoint())) throw std::runtime_error("prefix modified");
    auto bad=ids;bad.back()=UINT64_MAX;bool rejected=false;
    try{(void)graph.tree_layer0_hc_inputs(bad);}catch(const std::exception&){rejected=true;}
    if(!rejected||graph.position()!=position||!root.bitwise_equivalent(graph.checkpoint()))throw std::runtime_error("error changed prefix");
    for(size_t i=0;i<ids.size();++i){auto checkpoint=graph.checkpoint();Tap tap;graph.set_attention_tap(&tap);graph.step(ids[i]);graph.set_attention_tap(nullptr);if(!equal_bits(tap.value,inputs[i]))throw std::runtime_error("HC output differs");graph.restore(checkpoint);}
    std::cout<<"F023D4_HC_ONE_LAYER nodes=8 prefix_preserved=1 errors=1 bitwise=1 PASS\n";
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
