#include "../runtime/qwen4_inference.hpp"
#include "../runtime/qwen4_mtp_generation.hpp"
#include <array>
#include <iostream>
#include <stdexcept>

using namespace sm120;
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);
        std::array<std::vector<size_t>,2> placement;
        for (size_t i=0;i<40;++i) placement[i%2].push_back(i);
        Qwen4CudaExperts rank0(pack,0,placement[0],true),rank1(pack,1,placement[1],true),staged(pack,0);
        Qwen4TokenPolicy policy(pack);
        const uint64_t eos = policy.stop_ids.front();
        const uint64_t anchor = 42;
        for (bool accepted : {false,true}) {
            Qwen4CpuGraph graph(pack,40,&rank0,&rank1,true,true,true,true);
            graph.use_cuda_recurrence_tp2(true); graph.use_cuda_hc_tp2(true);
            graph.use_cuda_device_route(true,true); graph.use_cuda_residuals();
            graph.use_cuda_gdn_device(); graph.use_cuda_qsa_tp2(64,true);
            Qwen4MtpDraft draft(pack,0,64,&staged);
            auto initial=graph.checkpoint();
            const auto prompt_wide = graph.step(2229);
            const auto anchor_wide = graph.step(anchor);
            graph.step(eos);
            auto expected=graph.checkpoint();
            graph.restore(initial);
            size_t calls=0;
            const auto target_head = [&](const std::vector<float>&) { return std::vector<float>{float(calls++ ? eos : anchor)}; };
            const auto draft_head = [&](const std::vector<float>&) { return std::vector<float>{float(accepted ? eos : 17)}; };
            const auto greedy = [](const std::vector<float>& logits) { return uint64_t(logits.at(0)); };
            const auto stop = [eos](uint64_t id) { return id == eos; };
            const std::array<uint64_t,1> prompt{2229};
            auto result=qwen4_generate_mtp_one(graph,draft,prompt,4,target_head,draft_head,greedy,stop);
            if (result.ids != std::vector<uint64_t>{anchor,eos} || result.accepted != size_t(accepted) ||
                draft.position()+1 != graph.position() || !graph.checkpoint().bitwise_equivalent(expected))
                throw std::runtime_error("MTP forced real EOS state or IDs differ");
#ifdef SM120_F019_CACHE_TRACE
            Qwen4MtpDraft reference(pack,0,64,&staged);
            reference.append(prompt_wide,anchor);
            reference.append(anchor_wide,eos);
            if (draft.checkpoint().attention_state != reference.checkpoint().attention_state ||
                draft.read_valid_cache() != reference.read_valid_cache())
                throw std::runtime_error("MTP EOS draft state differs from sequential reference");
#endif
            std::cout << "MTP real EOS=" << eos << " draft_accepted=" << accepted << " PASS\n";
        }
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
