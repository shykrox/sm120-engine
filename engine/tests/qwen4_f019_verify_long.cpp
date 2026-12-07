#include "../runtime/qwen4_inference.hpp"
#include <array>
#include <chrono>
#include <bit>
#include <iostream>
#include <stdexcept>

extern "C" int cudaGetDevice(int*);
extern "C" int cudaSetDevice(int);
extern "C" int cudaMemGetInfo(size_t*, size_t*);
using namespace sm120;
static std::array<size_t,2> free_vram() {
    int previous = 0;
    if (cudaGetDevice(&previous)) throw std::runtime_error("CUDA device query failed");
    std::array<size_t,2> result{};
    for (int device = 0; device < 2; ++device) {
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
    if (argc != 3) return 2;
    const size_t prefix = std::stoull(argv[2]);
    if (prefix != 32 && prefix != 4096 && prefix != 8192) return 2;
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
        struct VerificationProjector {
            decltype(project)& project_host;
            Qwen4CudaHead& left;
            Qwen4CudaHead& right;
            std::vector<std::vector<float>>& residuals;
            size_t& resident_batches;

            std::vector<float> operator()(const std::vector<float>& residual) const {
                residuals.push_back(residual);
                return project_host(residual);
            }
#ifdef SM120_F019C_DEVICE_CHAIN
            bool resident_enabled() const { return true; }
            std::vector<std::vector<float>> resident_batch(Qwen4DeviceActivation view, size_t count) const {
                auto projected = right.evaluate_resident_batch(view, count, left, false);
                const auto batch = qwen4_download_activation(view);
                const size_t width = batch.size() / count;
                std::vector<std::vector<float>> logits;
                logits.reserve(projected.size());
                for (auto& row : projected) logits.push_back(std::move(row.logits));
                for (size_t i = 0; i < count; ++i)
                    residuals.emplace_back(batch.data() + i * width, batch.data() + (i + 1) * width);
                ++resident_batches;
                return logits;
            }
#endif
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
        // F021: compare simultaneously live snapshots from the reference and
        // device implementations before running the existing verifier checks.
        setenv("SM120_F021_HOST_CHECKPOINT", "1", 1);
        auto host_snapshot = graph.checkpoint();
        unsetenv("SM120_F021_HOST_CHECKPOINT");
        auto device_snapshot = graph.checkpoint();
        if (!host_snapshot.bitwise_equivalent(device_snapshot))
            throw std::runtime_error("host/device checkpoint differs: " + host_snapshot.first_difference(device_snapshot));
        std::cout << "prefix=" << prefix << " host_device_checkpoint_bitwise=1 bytes="
                  << device_snapshot.device_bytes() << std::endl;
        if (prefix == 32) {
            Qwen4CpuGraph foreign(pack, 1);
            bool rejected = false;
            try { foreign.restore(device_snapshot); } catch (const std::invalid_argument&) { rejected = true; }
            if (!rejected) throw std::runtime_error("foreign checkpoint accepted");
            std::cout << "foreign checkpoint rejected PASS" << std::endl;
#ifndef SM120_F016_NO_MOE
            {
                auto baseline = graph.checkpoint();
                const auto before = free_vram();
                std::vector<Qwen4CpuGraph::Checkpoint> prefixes;
                const std::array<uint64_t,8> probe{42,17,13,2229,5631,1725,56485,13};
                graph.step_chunk_with_prefixes(probe, prefixes);
                graph.synchronize_transaction_streams();
                const auto after = free_vram();
                if (prefixes.size() != 7) throw std::runtime_error("VRAM probe did not capture seven prefixes");
                std::cout << "F021B_VRAM before0=" << before[0] << " after0=" << after[0]
                          << " before1=" << before[1] << " after1=" << after[1] << std::endl;
                graph.restore(baseline);
            }
#endif
            using clock = std::chrono::steady_clock;
            const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b-a).count(); };
            { auto warm = graph.checkpoint(); warm.wait_for_images(); }
            // Alternating order across pairs; completion barriers are included in
            // both checkpoint and restore timings, rather than only enqueue time.
            for (int pair = 0; pair < 3; ++pair) for (int turn = 0; turn < 2; ++turn) {
                const bool host = ((pair + turn) % 2 == 0);
                if (host) setenv("SM120_F021_HOST_CHECKPOINT", "1", 1);
                else unsetenv("SM120_F021_HOST_CHECKPOINT");
                const auto t0 = clock::now();
                auto image = graph.checkpoint();
                image.wait_for_images();
                const auto t1 = clock::now();
                graph.restore(image);
                graph.synchronize_transaction_streams();
                const auto t2 = clock::now();
                std::cout << "F021_TIMING pair=" << pair << " mode=" << (host ? "host" : "device")
                          << " checkpoint_ms=" << ms(t0,t1) << " restore_ms=" << ms(t1,t2) << std::endl;
            }
            unsetenv("SM120_F021_HOST_CHECKPOINT");
        }
        std::cout << "prefix=" << prefix << " ready" << std::endl;
        if (prefix == 32) {
            using clock = std::chrono::steady_clock;
            auto seed = graph.checkpoint();
            std::vector<uint64_t> greedy_ids;
            auto current = logits;
            for (size_t i = 0; i < 8; ++i) {
                greedy_ids.push_back(greedy(current));
                current = project(graph.step(greedy_ids.back()));
            }
            graph.restore(seed);
            for (size_t accepted : {size_t(0),size_t(4),size_t(8)}) {
                auto proposals = greedy_ids;
                if (accepted < 8) proposals[accepted] = (proposals[accepted]+1)%rows;
                for (int pair = -1; pair < 3; ++pair) for (int turn = 0; turn < 2; ++turn) {
                    const bool replay = ((pair + turn) & 1) == 0;
                    if (replay) setenv("SM120_F021B_REPLAY", "1", 1);
                    else unsetenv("SM120_F021B_REPLAY");
                    auto baseline = graph.checkpoint();
                    auto start = clock::now();
                    auto result = qwen4_verify_greedy(graph, logits, proposals, project, greedy, no_stop);
                    graph.synchronize_transaction_streams();
                    auto end = clock::now();
                    if (result.accepted != accepted ||
                        result.used_prefix_snapshot != (!replay && accepted > 0 && accepted < 8))
                        throw std::runtime_error("benchmark verification mode mismatch");
                    if (pair >= 0)
                        std::cout << "F021B_TIMING pair=" << pair << " mode=" << (replay ? "replay" : "snapshot")
                                  << " accepted=" << accepted << " checkpoint_ms=" << result.checkpoint_ms
                                  << " snapshots_enqueue_ms=" << result.prefix_snapshots_ms
                                  << " verify_ms=" << result.verification_ms << " rollback_ms=" << result.rollback_ms
                                  << " replay_ms=" << result.replay_ms << " total_ms="
                                  << std::chrono::duration<double,std::milli>(end-start).count() << std::endl;
                    graph.restore_benchmark_prefix(baseline);
                }
            }
            unsetenv("SM120_F021B_REPLAY");
        }
#ifdef SM120_F019C_DEVICE_CHAIN
        right.enable_resident(left);
#endif
        for (size_t n : {2,4,8}) for (size_t expected_accept = 0; expected_accept <= n; ++expected_accept) {
            const size_t start = graph.position();
            auto base = graph.checkpoint();
            std::vector<uint64_t> proposals;
            std::vector<std::vector<float>> sequential_logits{logits};
            std::vector<std::vector<float>> sequential_residuals;
            std::optional<Qwen4CpuGraph::Checkpoint> expected;
            if (!expected_accept) expected.emplace(graph.checkpoint());
            for (size_t i=0;i<n;++i) {
                const auto token = greedy(sequential_logits.back());
                proposals.push_back(token);
                sequential_residuals.push_back(graph.step(token));
                sequential_logits.push_back(project(sequential_residuals.back()));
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
            std::vector<std::vector<float>> verified_residuals;
            size_t resident_batches = 0;
            VerificationProjector verify_project{project, left, right, verified_residuals, resident_batches};
            const auto result = qwen4_verify_greedy(graph, logits, proposals, verify_project, greedy, no_stop);
#ifdef SM120_F019C_DEVICE_CHAIN
            if (resident_batches != 1)
                throw std::runtime_error("verification block did not use the resident head");
#endif
            for (size_t i = 0; i < expected_accept; ++i)
                if (!equal_bits(verified_residuals.at(i), sequential_residuals.at(i)))
                    throw std::runtime_error("accepted residual differs from sequential execution");
            if (result.used_prefix_snapshot != (expected_accept > 0 && expected_accept < n))
                throw std::runtime_error("unexpected prefix snapshot path");
            if (result.accepted != expected_accept || graph.position() != start+expected_accept)
                throw std::runtime_error("unexpected verified prefix or position");
            if (expected_accept<n && (!result.correction || *result.correction != greedy(sequential_logits[expected_accept])))
                throw std::runtime_error("incorrect greedy correction");
            const bool exact_state = graph.checkpoint().bitwise_equivalent(*expected);
            if (!exact_state)
                throw std::runtime_error("rollback state differs from sequential accepted prefix");
            size_t accepted_unequal = 0, rejected_unequal = 0;
            for (size_t i = 0; i < n; ++i) {
                if (result.logits.at(i).size() != rows)
                    throw std::runtime_error("verification did not return full vocabulary logits");
                for (size_t j = 0; j < rows; ++j) {
                    const bool different = std::bit_cast<uint32_t>(result.logits[i][j]) != std::bit_cast<uint32_t>(sequential_logits[i][j]);
                    (i <= expected_accept ? accepted_unequal : rejected_unequal) += different;
                }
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
                      << " continuation_exact=1 resident_batches=" << resident_batches
                      << " accepted_prefix_logit_values_differ=" << accepted_unequal
                      << " rejected_suffix_logit_values_differ=" << rejected_unequal << " checkpoint_ms=" << result.checkpoint_ms
                      << " verification_ms=" << result.verification_ms << " snapshots_enqueue_ms=" << result.prefix_snapshots_ms
                      << " rollback_ms=" << result.rollback_ms << " replay_ms=" << result.replay_ms << '\n';
            logits = result.next_logits;
        }
        // Force the actual EOS ID in the prefix logits to exercise the stop boundary
        // without relying on a particular prompt naturally producing EOS.
        const uint64_t eos_id = policy.stop_ids.front();
        std::vector<float> forced_logits(rows, 0.0f);
        forced_logits[eos_id] = 1.0f;
        auto base = graph.checkpoint();
        const auto start = graph.position();
        const auto eos_residual = graph.step(eos_id);
        const auto eos_logits = project(eos_residual);
        auto expected_eos = graph.checkpoint();
        graph.restore(base);
        const std::array<uint64_t,2> eos_proposals{eos_id, 42};
        const auto stop = [eos_id](uint64_t id) { return id == eos_id; };
        std::vector<std::vector<float>> eos_residuals;
        size_t eos_resident_batches = 0;
        VerificationProjector eos_project{project, left, right, eos_residuals, eos_resident_batches};
        const auto eos_result = qwen4_verify_greedy(graph, forced_logits, eos_proposals, eos_project, greedy, stop);
#ifdef SM120_F019C_DEVICE_CHAIN
        if (eos_resident_batches != 1)
            throw std::runtime_error("forced EOS block did not use the resident head");
#endif
        if (!eos_result.stopped || eos_result.accepted != 1 || !eos_result.used_prefix_snapshot || eos_result.correction ||
            !equal_bits(eos_result.next_logits, eos_logits) || !equal_bits(eos_residuals.at(0), eos_residual) ||
            graph.position() != start+1 || !graph.checkpoint().bitwise_equivalent(expected_eos))
            throw std::runtime_error("forced real EOS did not restore the accepted state");
        std::cout << "forced_real_eos=" << eos_id << " accepted=1 state_bitwise=1 resident_batches="
                  << eos_resident_batches << " PASS\n";
        if (prefix == 32) {
            // Exceed the bounded VRAM pool while retaining every image. Later
            // checkpoints must fall back to host storage without corrupting any.
            std::vector<Qwen4CpuGraph::Checkpoint> live;
            for (int i = 0; i < 18; ++i) live.emplace_back(graph.checkpoint());
            if (!live.front().bitwise_equivalent(live.back()))
                throw std::runtime_error("live checkpoint pool overflow changed state");
            graph.step(42);
            graph.restore(live.back());
            if (!graph.checkpoint().bitwise_equivalent(live.front()))
                throw std::runtime_error("overflow checkpoint restore changed state");
            // Keep the images live and force a partial rejection while every
            // per-layer device slot is occupied. Verification must use F021 replay.
            const auto overflow_base = graph.checkpoint();
            const auto first_residual = graph.step(eos_id);
            const auto after_first = project(first_residual);
            graph.restore(overflow_base);
            std::vector<float> first_logits(rows, 0.0f);
            first_logits[eos_id] = 1.0f;
            const std::array<uint64_t,2> rejected{eos_id, (greedy(after_first)+1)%rows};
            const auto fallback = qwen4_verify_greedy(graph, first_logits, rejected, project, greedy, no_stop);
            if (fallback.accepted != 1 || fallback.used_prefix_snapshot || fallback.replay_ms <= 0 ||
                !equal_bits(fallback.next_logits, after_first))
                throw std::runtime_error("saturated prefix snapshots did not replay safely");
            std::cout << "18 simultaneous checkpoints and verifier replay fallback PASS\n";
        }
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
