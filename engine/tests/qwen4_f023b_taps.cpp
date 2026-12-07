#include "../runtime/qwen4_inference.hpp"
#include <array>
#include <bit>
#include <iostream>
#include <stdexcept>
using namespace sm120;
struct Taps final : Qwen4AttentionTap {
    std::vector<std::vector<float>> values;
    std::vector<size_t> positions, layers;
    bool fail = false;
    bool wants(size_t layer) const override { return layer == 20 || layer == 24 || layer == 28 || layer == 32 || layer == 36; }
    void capture(size_t position, size_t layer, Qwen4DeviceActivation view) override {
        if (fail) throw std::runtime_error("injected tap failure");
        if (!wants(layer) || view.device != 0 || view.size != 2048) throw std::runtime_error("bad tap geometry");
        positions.push_back(position); layers.push_back(layer);
        values.push_back(qwen4_download_activation(view));
    }
};
static bool equal_bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size()!=b.size()) return false;
    for (size_t i=0;i<a.size();++i) if(std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i])) return false;
    return true;
}
int main(int argc,char** argv) {
    if(argc!=2) return 2;
    try {
        Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);
        std::array<std::vector<size_t>,2> placement;
        for(size_t i=0;i<40;++i) placement[i%2].push_back(i);
        Qwen4CudaExperts rank0(pack,0,placement[0],true),rank1(pack,1,placement[1],true);
        Qwen4CpuGraph graph(pack,40,&rank0,&rank1,true,true,true,true);
        graph.use_cuda_recurrence_tp2(true); graph.use_cuda_hc_tp2(true);
        graph.use_cuda_device_route(true,true); graph.use_cuda_residuals();
        graph.use_cuda_gdn_device(); graph.use_cuda_qsa_tp2(16,true);
        Taps taps; graph.set_attention_tap(&taps);
        auto start=graph.checkpoint();
        auto first=graph.step(78768); auto state=graph.checkpoint();
        if(taps.values.size()!=5) throw std::runtime_error("missing Qwen4 attention taps");
        auto expected=taps.values;
        graph.restore_preserving_ancestor(start,start);
        graph.set_attention_tap(nullptr);
        auto no_tap=graph.step(78768);
        if(!equal_bits(first,no_tap) || !graph.checkpoint().bitwise_equivalent(state))
            throw std::runtime_error("tap observer changed target output");
        graph.restore_preserving_ancestor(start,start);
        graph.set_attention_tap(&taps); taps.values.clear();
        auto second=graph.step(78768);
        if(!equal_bits(first,second) || !graph.checkpoint().bitwise_equivalent(state) || taps.values.size()!=5)
            throw std::runtime_error("tap replay changed graph state");
        for(size_t i=0;i<5;++i) if(!equal_bits(expected[i],taps.values[i])) throw std::runtime_error("tap replay differs");
        auto next=graph.checkpoint(); taps.fail=true;
        bool failed=false; try { graph.step(78768); } catch(const std::exception&) { failed=true; }
        if(!failed) throw std::runtime_error("missing injected failure");
        graph.restore(next);
        if(graph.position()!=1 || !graph.checkpoint().bitwise_equivalent(next)) throw std::runtime_error("tap failure rollback differs");
        taps.fail=false; taps.values.clear(); taps.positions.clear(); taps.layers.clear();
        const std::array<uint64_t,2> chunk{78768,11};
        auto chunk_start=graph.checkpoint();
        auto chunk_output=graph.step_chunk(chunk);
        if(taps.values.size()!=10) throw std::runtime_error("missing layer-major chunk taps");
        const auto chunk_values=taps.values;
        for(size_t i=0;i<10;++i) {
            if(taps.positions[i] != 1+i%2 || taps.layers[i] != 20+4*(i/2))
                throw std::runtime_error("incorrect layer-major tap positions");
        }
        graph.restore_preserving_ancestor(chunk_start,chunk_start);
        taps.values.clear(); taps.positions.clear(); taps.layers.clear();
        for(auto id:chunk) graph.step(id);
        if(taps.values.size()!=10) throw std::runtime_error("missing sequential taps");
        for(size_t i=0;i<10;++i) {
            const size_t sequential=(i%2)*5+(i/2);
            if(!equal_bits(chunk_values[i],taps.values[sequential])) throw std::runtime_error("chunk taps differ from sequential");
        }
        std::cout << "five actual HC taps, layer-major chunk, bitwise replay and rollback PASS\n";
    } catch(const std::exception& e) {std::cerr << e.what() << '\n'; return 1;}
}
