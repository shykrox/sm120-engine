#include "../runtime/qwen4_inference.hpp"
#include <array>
#include <bit>
#include <iostream>
#include <stdexcept>

using namespace sm120;
static bool equal_bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i=0; i<a.size(); ++i)
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) return false;
    return true;
}
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    const size_t prefix = std::stoull(argv[2]);
    if (prefix != 4096 && prefix != 8192) return 2;
    try {
        Qwen4Weights pack(argv[1], Qwen4Weights::Tensor::embedding);
        std::array<std::vector<size_t>,2> placement;
        for (size_t i=0;i<40;++i) placement[i%2].push_back(i);
        Qwen4CudaExperts rank0(pack,0,placement[0],true), rank1(pack,1,placement[1],true);
        Qwen4CpuGraph graph(pack,40,&rank0,&rank1,true,true,true,true);
        graph.use_cuda_recurrence_tp2(true); graph.use_cuda_hc_tp2(true);
        graph.use_cuda_device_route(true,true); graph.use_cuda_residuals();
        graph.use_cuda_gdn_device(); graph.use_cuda_qsa_tp2(prefix + 256,true);
        Qwen4Head head(pack); Qwen4TokenPolicy policy(pack);
        const auto rows = head.projection().rows;
        Qwen4CudaHead left(head,0,0,rows/2), right(head,1,rows/2,rows-rows/2);
        const auto project = [&](const std::vector<float>& residual) {
            const auto activation = head.collapse(residual);
            auto a = left.project(activation), b = right.project(activation);
            a.insert(a.end(),b.begin(),b.end());
            return a;
        };
        const auto greedy = [&](const std::vector<float>& x) { return uint64_t(policy.greedy(x)); };
        const auto no_stop = [](uint64_t) { return false; };
        std::vector<float> logits;
        constexpr std::array<uint64_t,10> pattern{2229,5631,1725,56485,13,1900,5631,1725,56485,13};
        for (size_t start=0; start<prefix; start+=32) {
            std::vector<uint64_t> ids;
            for (size_t i=0;i<32;++i) ids.push_back(pattern[(start+i)%pattern.size()]);
            auto residuals = graph.step_chunk(ids);
            if (start+32==prefix) logits=project(residuals.back());
        }
        std::cout << "prefix=" << prefix << " ready" << std::endl;
        for (size_t n : {2,4,8}) for (size_t mode : {0,1,2}) {
            const size_t expected_accept = mode == 0 ? 0 : mode == 1 ? n/2 : n;
            const size_t start = graph.position();
            auto base = graph.checkpoint();
            std::vector<uint64_t> proposals;
            std::vector<std::vector<float>> sequential_logits{logits};
            std::optional<Qwen4CpuGraph::Checkpoint> expected;
            if (!expected_accept) expected.emplace(graph.checkpoint());
            for (size_t i=0;i<n;++i) {
                const auto token = greedy(sequential_logits.back());
                proposals.push_back(token);
                sequential_logits.push_back(project(graph.step(token)));
                if (i+1 == expected_accept) expected.emplace(graph.checkpoint());
            }
            graph.restore(base);
            auto verification_base = graph.checkpoint();
            for (size_t i=0; i<expected_accept; ++i) graph.step(proposals[i]);
#ifdef SM120_F019_CACHE_TRACE
            const auto reference_qsa = graph.read_valid_qsa_caches();
#endif
            const uint64_t continuation_token = greedy(sequential_logits[expected_accept]);
            const auto reference_residual = graph.step(continuation_token);
            const auto reference_continuation_logits = project(reference_residual);
            const auto reference_continuation_state = graph.checkpoint();
            graph.restore(verification_base);
            if (expected_accept<n) proposals[expected_accept] = (proposals[expected_accept]+1)%rows;
            const auto result = qwen4_verify_greedy(graph,logits,proposals,project,greedy,no_stop);
            if (result.accepted != expected_accept || graph.position() != start+expected_accept)
                throw std::runtime_error("unexpected verified prefix or position");
            if (expected_accept<n && (!result.correction || *result.correction != greedy(sequential_logits[expected_accept])))
                throw std::runtime_error("incorrect greedy correction");
            const bool exact_state = graph.checkpoint().bitwise_equivalent(*expected);
            if (!exact_state)
                throw std::runtime_error("rollback state differs from sequential accepted prefix");
            size_t accepted_unequal = 0, rejected_unequal = 0;
            for (size_t i=0;i<n;++i) for (size_t j=0;j<rows;++j) {
                const bool different = std::bit_cast<uint32_t>(result.logits[i][j]) != std::bit_cast<uint32_t>(sequential_logits[i][j]);
                (i <= expected_accept ? accepted_unequal : rejected_unequal) += different;
            }
            if (accepted_unequal || !equal_bits(result.next_logits, sequential_logits[expected_accept]))
                throw std::runtime_error("accepted prefix logits differ");
#ifdef SM120_F019_CACHE_TRACE
            if (graph.read_valid_qsa_caches() != reference_qsa)
                throw std::runtime_error("valid QSA caches differ from sequential replay");
#endif
            auto verified_checkpoint = graph.checkpoint();
            const auto continuation_residual = graph.step(continuation_token);
            if (!equal_bits(continuation_residual, reference_residual) ||
                !equal_bits(project(continuation_residual), reference_continuation_logits) ||
                !graph.checkpoint().bitwise_equivalent(reference_continuation_state))
                throw std::runtime_error("continuation differs from sequential replay");
            graph.restore(verified_checkpoint);
            std::cout << "prefix=" << prefix << " n=" << n << " accepted=" << expected_accept << " state_bitwise=" << exact_state
                      << " continuation_exact=1 accepted_prefix_logit_values_differ=" << accepted_unequal
                      << " rejected_suffix_logit_values_differ=" << rejected_unequal << " checkpoint_ms=" << result.checkpoint_ms
                      << " verification_ms=" << result.verification_ms << " rollback_ms=" << result.rollback_ms << '\n';
            logits = result.next_logits;
        }
        // Force the actual EOS ID in the prefix logits to exercise the stop boundary
        // without relying on a particular prompt naturally producing EOS.
        const uint64_t eos_id = policy.stop_ids.front();
        std::vector<float> forced_logits(rows, 0.0f);
        forced_logits[eos_id] = 1.0f;
        auto base = graph.checkpoint();
        const auto start = graph.position();
        graph.step(eos_id);
        auto expected_eos = graph.checkpoint();
        graph.restore(base);
        const std::array<uint64_t,2> eos_proposals{eos_id, 42};
        const auto stop = [eos_id](uint64_t id) { return id == eos_id; };
        const auto eos_result = qwen4_verify_greedy(graph, forced_logits, eos_proposals, project, greedy, stop);
        if (!eos_result.stopped || eos_result.accepted != 1 || eos_result.correction ||
            graph.position() != start+1 || !graph.checkpoint().bitwise_equivalent(expected_eos))
            throw std::runtime_error("forced real EOS did not restore the accepted state");
        std::cout << "forced_real_eos=" << eos_id << " accepted=1 state_bitwise=1 PASS\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
