#include "../runtime/qwen4_inference.hpp"
#include "../runtime/qwen4_mtp_generation.hpp"
#include <array>
#include <chrono>
#include <iostream>
#include <optional>
#include <stdexcept>

extern "C" int cudaGetDevice(int*);
extern "C" int cudaSetDevice(int);
extern "C" int cudaMemGetInfo(size_t*, size_t*);
using namespace sm120;
static std::array<size_t,2> free_vram() {
    int previous = 0;
    if (cudaGetDevice(&previous)) throw std::runtime_error("CUDA device query failed");
    std::array<size_t,2> result{};
    for (int device=0; device<2; ++device) {
        size_t total = 0;
        if (cudaSetDevice(device) || cudaMemGetInfo(&result[device], &total))
            throw std::runtime_error("CUDA VRAM query failed");
    }
    if (cudaSetDevice(previous)) throw std::runtime_error("CUDA device restore failed");
    return result;
}
static bool equal_bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i=0; i<a.size(); ++i)
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) return false;
    return true;
}
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    try {
        const size_t count = std::stoull(argv[2]);
        if (!count || count > 64) return 2;
        bool reverse = false, bench = false, resident_mtp = false;
        size_t prefix = 0;
        std::vector<uint64_t> prompt;
        for (int i=3; i<argc; ++i) {
            if (std::string_view(argv[i]) == "--resident-mtp") resident_mtp = true;
            else if (std::string_view(argv[i]) == "--profile") setenv("SM120_F022B_PROFILE", "1", 1);
            else if (std::string_view(argv[i]) == "--reverse") reverse = true;
            else if (std::string_view(argv[i]) == "--bench") bench = true;
            else if (std::string_view(argv[i]) == "--prefix" && i+1 < argc) prefix = std::stoull(argv[++i]);
            else prompt.push_back(std::stoull(argv[i]));
        }
        if (prompt.empty()) prompt = {2229,5631,1725,56485};
        if (prefix) {
            const auto pattern = prompt;
            prompt.resize(prefix);
            for (size_t i=0; i<prefix; ++i) prompt[i] = pattern[i % pattern.size()];
        }
        Qwen4Weights pack(argv[1], Qwen4Weights::Tensor::embedding);
        std::array<std::vector<size_t>,2> placement;
        for (size_t i=0; i<40; ++i) placement[i%2].push_back(i);
        Qwen4CudaExperts rank0(pack,0,placement[0],true), rank1(pack,1,placement[1],true);
        Qwen4CpuGraph graph(pack,40,&rank0,&rank1,true,true,true,true);
        graph.use_cuda_recurrence_tp2(true); graph.use_cuda_hc_tp2(true);
        graph.use_cuda_device_route(true,true); graph.use_cuda_residuals();
        graph.use_cuda_gdn_device(); graph.use_cuda_qsa_tp2(prompt.size()+count+8,true);
        Qwen4Head head(pack); Qwen4TokenPolicy policy(pack);
        const auto rows = head.projection().rows;
        Qwen4CudaHead left(head,0,0,rows/2), right(head,1,rows/2,rows-rows/2);
        const auto project_activation = [&](std::span<const float> activation) {
            auto a = left.project(activation), b = right.project(activation);
            a.insert(a.end(),b.begin(),b.end()); return a;
        };
        using Observation = std::pair<std::vector<float>,std::vector<float>>;
        std::vector<Observation> baseline_logits, mtp_logits;
        std::vector<Observation>* observations = nullptr;
        const auto project_wide = [&](const std::vector<float>& residual) {
            auto values = project_activation(head.collapse(residual));
            if (observations) observations->emplace_back(residual, values);
            return values;
        };
        const auto greedy = [&](const std::vector<float>& x) { return uint64_t(policy.greedy(x)); };
        const auto stop = [&](uint64_t id) { return std::ranges::find(policy.stop_ids,id) != policy.stop_ids.end(); };
        const auto free_before_draft = free_vram();
        std::unique_ptr<Qwen4CudaExperts> draft_experts;
        if (resident_mtp) {
            const std::array<size_t,1> mtp_layer{0};
            draft_experts = std::make_unique<Qwen4CudaExperts>(pack,0,mtp_layer,false,false,true);
        } else draft_experts = std::make_unique<Qwen4CudaExperts>(pack,0);
        Qwen4MtpDraft draft(pack,0,prompt.size()+count+8,draft_experts.get());
        const auto free_after_draft = free_vram();
        if (bench) {
            auto target_warm = graph.checkpoint();
            auto draft_warm = draft.checkpoint();
            const auto warm_wide = graph.step(prompt.front());
            draft.forward(warm_wide, prompt.size() > 1 ? prompt[1] : prompt.front());
            graph.restore(target_warm);
            draft.restore(draft_warm);
        }
        auto initial = graph.checkpoint();
        std::vector<uint64_t> expected;
        std::vector<std::vector<float>> target_history;
        Qwen4MtpGeneration result;
        double greedy_ms = 0;
        size_t draft_pos = 0, target_pos = 0;
        Qwen4CudaExpertTraffic traffic_before{}, traffic_after{};
        const auto baseline = [&] {
            observations = bench ? nullptr : &baseline_logits;
            std::vector<float> wide;
            for (const auto token : prompt) {
                wide = graph.step(token);
                target_history.push_back(wide);
            }
            auto logits = project_wide(wide);
            const auto start = std::chrono::steady_clock::now();
            for (size_t i=0; i<count; ++i) {
                const auto token = greedy(logits); expected.push_back(token);
                wide = graph.step(token);
                target_history.push_back(wide);
                if (stop(token) || i+1 == count) break;
                logits = project_wide(wide);
            }
            greedy_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        };
        const auto speculative = [&] {
            observations = bench ? nullptr : &mtp_logits;
            traffic_before = draft_experts->traffic();
            result = qwen4_generate_mtp_one(graph,draft,prompt,count,project_wide,project_activation,greedy,stop);
            traffic_after = draft_experts->traffic();
            draft_pos = draft.position(); target_pos = graph.position();
        };
        if (reverse) speculative(); else baseline();
        auto first_state = graph.checkpoint();
#ifdef SM120_F019_CACHE_TRACE
        const auto first_qsa = graph.read_valid_qsa_caches();
#endif
        // The entire retained prefix is empty and cannot have been overwritten;
        // this helper is restricted to tests and preserves the production guard.
        graph.restore_benchmark_prefix(initial);
        if (reverse) baseline(); else speculative();
        if (result.ids != expected) throw std::runtime_error("MTP greedy IDs differ from target-only output");
        for (const auto& reference : baseline_logits) {
            const auto found = std::ranges::find_if(mtp_logits, [&](const auto& item) { return equal_bits(item.first, reference.first); });
            if (found == mtp_logits.end() || !equal_bits(found->second, reference.second))
                throw std::runtime_error("accepted target residual/logits differ from greedy");
        }
        if (!graph.checkpoint().bitwise_equivalent(first_state))
            throw std::runtime_error("MTP target state differs from target-only output");
#ifdef SM120_F019_CACHE_TRACE
        if (graph.read_valid_qsa_caches() != first_qsa)
            throw std::runtime_error("MTP target QSA cache differs from target-only output");
#endif
        if (draft_pos + 1 != target_pos) throw std::runtime_error("MTP draft and target cursors differ");
#ifdef SM120_F019_CACHE_TRACE
        Qwen4MtpDraft draft_reference(pack,0,prompt.size()+count+8,draft_experts.get());
        std::vector<uint64_t> sequence = prompt;
        sequence.insert(sequence.end(),expected.begin(),expected.end());
        for (size_t i = 1; i < sequence.size(); ++i)
            draft_reference.append(target_history.at(i-1), sequence[i]);
        const auto actual_draft_state = draft.checkpoint();
        const auto reference_draft_state = draft_reference.checkpoint();
        if (actual_draft_state.attention_state != reference_draft_state.attention_state ||
            draft.read_valid_cache() != draft_reference.read_valid_cache())
            throw std::runtime_error("MTP QSA state differs from target-conditioned sequential replay");
#endif
        if (count > 1 && result.proposed == 0) throw std::runtime_error("real MTP layer made no proposal");
        if (result.direct_restores != result.proposed - result.accepted || result.replay_rollbacks)
            throw std::runtime_error("MTP partial rejection did not use F021B direct restoration");
        std::cout << "MTP benchmark=" << bench << " order=" << (reverse ? "mtp-first" : "greedy-first") << " prompt_len=" << prompt.size() << " ids=";
        for (auto id : result.ids) std::cout << id << ',';
        std::cout << " proposed=" << result.proposed << " accepted=" << result.accepted
                  << " direct_restores=" << result.direct_restores << " replay_rollbacks=" << result.replay_rollbacks
                  << " draft_ms=" << result.draft_ms << " verify_ms=" << result.verification_ms
                  << " transaction_ms=" << result.transaction_ms << " maintenance_ms=" << result.maintenance_ms
                  << " prefill_ms=" << result.prefill_ms << " decode_ms=" << result.decode_ms
                  << " greedy_ms=" << greedy_ms
                  << " weight_h2d_bytes=" << traffic_after.weight_h2d_bytes-traffic_before.weight_h2d_bytes
                  << " activation_h2d_bytes=" << traffic_after.activation_h2d_bytes-traffic_before.activation_h2d_bytes
                  << " expert_d2h_bytes=" << traffic_after.output_d2h_bytes-traffic_before.output_d2h_bytes
                  << " expert_projections=" << traffic_after.projections-traffic_before.projections
                  << " draft_vram0_bytes=" << (int64_t(free_before_draft[0])-int64_t(free_after_draft[0]))
                  << " draft_vram1_bytes=" << (int64_t(free_before_draft[1])-int64_t(free_after_draft[1])) << " matched_logits=" << baseline_logits.size() << " target_pos=" << target_pos << " draft_pos=" << draft_pos << " PASS\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
