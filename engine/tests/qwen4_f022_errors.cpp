#include "../runtime/qwen4_inference.hpp"
#include "../runtime/qwen4_mtp_generation.hpp"
#include <array>
#include <iostream>
#include <optional>
#include <stdexcept>

using namespace sm120;
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);
        std::array<std::vector<size_t>,2> placement;
        for (size_t i=0;i<40;++i) placement[i%2].push_back(i);
        Qwen4CudaExperts rank0(pack,0,placement[0],true), rank1(pack,1,placement[1],true);
        Qwen4CudaExperts staged(pack,0);
        Qwen4Head head(pack); Qwen4TokenPolicy policy(pack);
        const auto rows=head.projection().rows;
        Qwen4CudaHead left(head,0,0,rows/2),right(head,1,rows/2,rows-rows/2);
        const auto project_activation = [&](std::span<const float> activation) {
            auto a=left.project(activation), b=right.project(activation);
            a.insert(a.end(),b.begin(),b.end()); return a;
        };
        const auto project_wide = [&](const std::vector<float>& residual) { return project_activation(head.collapse(residual)); };
        const auto greedy = [&](const std::vector<float>& logits) { return uint64_t(policy.greedy(logits)); };
        const auto no_stop = [](uint64_t) { return false; };
        const std::array<uint64_t,4> prompt{2229,5631,1725,56485};
        for (bool capture : {false,true}) {
            Qwen4CpuGraph graph(pack,40,&rank0,&rank1,true,true,true,true);
            graph.use_cuda_recurrence_tp2(true); graph.use_cuda_hc_tp2(true);
            graph.use_cuda_device_route(capture,true); graph.use_cuda_residuals();
            graph.use_cuda_gdn_device(); graph.use_cuda_qsa_tp2(64,true);
            auto root=graph.checkpoint();
            for (int device : {0,1}) for (int kind : {1,2,3}) {
                Qwen4MtpDraft draft(pack,0,64,&staged);
                std::optional<Qwen4CpuGraph::Checkpoint> expected;
                auto& rank = device ? rank1 : rank0;
                auto prefill_expected = graph.checkpoint();
                rank.inject_test_error(device,kind);
                bool prefill_rejected = false;
                try {
                    qwen4_generate_mtp_one(graph,draft,prompt,4,project_wide,project_activation,greedy,no_stop);
                } catch (const std::exception&) { prefill_rejected = true; }
                rank.inject_test_error(-1,0);
                if (!prefill_rejected || graph.position() || draft.position() ||
                    !graph.checkpoint().bitwise_equivalent(prefill_expected))
                    throw std::runtime_error("MTP prefill fault rollback failed");
                std::cout << "MTP prefill failure capture=" << capture << " gpu=" << device
                          << " kind=" << kind << " rollback PASS\n";
                bool injected = false, rejected = false;
                const auto draft_project = [&](const std::vector<float>& activation) {
                    auto logits = project_activation(activation);
                    expected.emplace(graph.checkpoint());
                    rank.inject_test_error(device,kind);
                    injected = true;
                    return logits;
                };
                try {
                    qwen4_generate_mtp_one(graph,draft,prompt,4,project_wide,draft_project,greedy,no_stop);
                } catch (const std::exception&) { rejected = true; }
                rank.inject_test_error(-1,0);
                if (!injected || !rejected || !expected || graph.position()!=prompt.size() ||
                    draft.position()+1!=graph.position() || !graph.checkpoint().bitwise_equivalent(*expected))
                    throw std::runtime_error("MTP target/draft fault rollback failed");
                std::cout << "MTP injected failure capture=" << capture << " gpu=" << device
                          << " kind=" << kind << " rollback PASS\n";
                graph.restore_benchmark_prefix(root);
            }
        }
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
