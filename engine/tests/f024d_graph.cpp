#include "../runtime/qwen4_inference.hpp"
#include "../backends/qwen4_head_cuda.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace sm120;

static bool same(std::span<const float> a, std::span<const float> b) {
    return std::ranges::equal(a, b, [](float x, float y) {
        return std::bit_cast<uint32_t>(x) == std::bit_cast<uint32_t>(y);
    });
}

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 5)
        throw std::invalid_argument(
            "usage: test-f024d-graph PACK.ninfer [prefix] [qsa_layers (0..10|all)] [gdn_layers (0..30|all)]");
    const size_t prefix = argc >= 3 ? std::stoull(argv[2]) : 0;
    if (prefix > 8192)
        throw std::invalid_argument("prefix too long");

    Qwen4Weights pack(argv[1], Qwen4Weights::Tensor::embedding);
    const auto run_full_graph = [&] {
        std::vector<size_t> p0, p1;
        for (size_t i = 0; i < 40; ++i)
            (i % 2 ? p1 : p0).push_back(i);
        Qwen4CudaExperts a(pack, 0, p0, true), b(pack, 1, p1, true);
        Qwen4CpuGraph graph(pack, 40, &a, &b, true, true, true, false);
        graph.use_cuda_recurrence_tp2(true);
        graph.use_cuda_hc_tp2(true);
        graph.use_cuda_device_route(false, true);
        graph.use_cuda_residuals();
        graph.use_cuda_gdn_device();
        graph.use_cuda_qsa_tp2(prefix + 32, true);

        const size_t total_qsa = graph.qsa_layer_count();
        const size_t qsa_layers = argc >= 4
            ? parse_qsa_tp2_layer_value(argv[3], total_qsa)
            : 1; // Default starts with single real QSA layer index 3.
#ifdef SM120_F024B_GDN_TP2
        const size_t total_gdn = graph.gdn_layer_count();
        const size_t gdn_layers = argc >= 5
            ? parse_gdn_tp2_layer_value(argv[4], total_gdn)
            : 0;
#else
        const size_t total_gdn = 0;
        const size_t gdn_layers = 0;
        if (argc >= 5 && std::string_view(argv[4]) != "0")
            throw std::invalid_argument("gdn_layers > 0 requires -DSM120_F024B_GDN_TP2");
#endif

        Qwen4Head head(pack);
        Qwen4CudaHead cuda_head(head, 0);
        Qwen4TokenPolicy policy(pack);
        const std::array<uint64_t, 4> ids{2229, 5631, 1725, 13};

        auto root = graph.checkpoint();
        for (size_t i = 0; i < prefix; ++i)
            graph.step(ids[i % ids.size()]);
        std::vector<std::vector<float>> reference, ref_logits;
        std::vector<Qwen4ResidentResidualTrace> traces;
        for (size_t t = 0; t < ids.size(); ++t) {
            Qwen4ResidentResidualTrace trace{prefix + t, {}, {}, {}};
            graph.observe_resident_residuals(trace);
            reference.push_back(graph.step(ids[t]));
            ref_logits.push_back(cuda_head.forward(reference.back()));
            traces.push_back(std::move(trace));
        }
        auto reference_final = graph.checkpoint();
        auto reference_caches = graph.read_valid_qsa_caches();

        graph.restore_benchmark_prefix(root);
        traces.back().position = std::numeric_limits<size_t>::max();
        graph.observe_resident_residuals(traces.back());

        // Regression 1: injected mid-conversion stage failure (at layer 7 when qsa_layers >= 2,
        // or layer 3 when qsa_layers == 1) must roll back cleanly without destroying any existing
        // single-GPU QSA cache or invalidating `root`.
        if (qsa_layers >= 1) {
            const size_t fail_layer = qsa_layers >= 2 ? 7 : 3;
            auto pre_stage_cp = graph.checkpoint();
            const auto expected_hist_step = graph.step(ids[0]);
            graph.restore(pre_stage_cp);
            auto retry_cp = graph.checkpoint();
            graph.set_qsa_tp2_convert_injector([fail_layer](const char* phase, size_t layer) {
                if (std::string_view(phase) == "stage" && layer == fail_layer)
                    throw std::runtime_error("injected mid-conversion QSA stage failure");
            });
            bool stage_failed = false;
            try { graph.use_cuda_full_qsa_tp2(qsa_layers); }
            catch (const std::runtime_error&) { stage_failed = true; }
            graph.set_qsa_tp2_convert_injector({});
            if (!stage_failed || graph.qsa_tp2_layer_count() != 0 ||
                graph.has_qsa_tp2_layer(3) || graph.has_qsa_tp2_layer(7))
                throw std::runtime_error("QSA mid-conversion stage failure did not roll back cleanly");
            graph.restore(retry_cp);
            if (!same(graph.step(ids[0]), expected_hist_step))
                throw std::runtime_error("post-rollback historical step differs after QSA stage failure");
            graph.restore_benchmark_prefix(root);
            std::cout << "F024D injected mid-conversion stage failure rollback (layer "
                      << fail_layer << "): PASS\n";
        }

        auto pre_convert_root = graph.checkpoint();
#ifdef SM120_F024B_GDN_TP2
        if (gdn_layers > 0)
            graph.use_cuda_full_gdn_tp2(gdn_layers);
#endif
        graph.use_cuda_full_qsa_tp2(qsa_layers);
        if (graph.qsa_tp2_layer_count() != qsa_layers)
            throw std::runtime_error("unexpected installed QSA TP2 layer count");
        if (qsa_layers >= 1 && !graph.has_qsa_tp2_layer(3))
            throw std::runtime_error("layer index 3 was not installed for QSA TP2");

        // Preexisting single-GPU checkpoints must be rejected by BOTH restore() and
        // restore_benchmark_prefix() after QSA TP2 conversion.
        if (qsa_layers > 0 || gdn_layers > 0) {
            bool stale_restore_rejected = false;
            try { graph.restore(pre_convert_root); }
            catch (const std::invalid_argument&) { stale_restore_rejected = true; }
            bool stale_bench_rejected = false;
            try { graph.restore_benchmark_prefix(pre_convert_root); }
            catch (const std::invalid_argument&) { stale_bench_rejected = true; }
            if (!stale_restore_rejected || !stale_bench_rejected)
                throw std::runtime_error("preexisting single-GPU checkpoint was not rejected after QSA TP2 conversion");
        }

        // Verify no GDN layer received QSA TP2, and verify incompatible graph boundaries are rejected.
        for (size_t l = 0; l < 40; ++l) {
            if (l % 4 != 3 && graph.has_qsa_tp2_layer(l))
                throw std::runtime_error("GDN layer unexpectedly marked as QSA TP2");
        }
        if (qsa_layers > 0) {
            bool chunk_rejected = false;
            try { (void)graph.step_chunk(std::span(ids).first(2)); }
            catch (const std::logic_error&) { chunk_rejected = true; }
            if (!chunk_rejected)
                throw std::runtime_error("grouped chunk unexpectedly accepted with F024D QSA TP2");
#ifdef SM120_F015_LAYER_GRAPH
            bool f015_rejected = false;
            try { graph.use_cuda_layer0_graph(); }
            catch (const std::logic_error&) { f015_rejected = true; }
            if (!f015_rejected)
                throw std::runtime_error("F015 layer0 graph unexpectedly accepted with F024D QSA TP2");
#endif
#ifdef SM120_F023D5_TREE
            bool tree_rejected = false;
            try {
                const std::array<int, 1> parents{-1};
                const std::array<uint64_t, 1> tok{ids[0]};
                (void)graph.begin_tree_transaction(parents, tok, cuda_head);
            } catch (const std::logic_error&) { tree_rejected = true; }
            if (!tree_rejected)
                throw std::runtime_error("DDTree unexpectedly accepted with F024D QSA TP2");
#endif
        }

        for (size_t i = 0; i < prefix; ++i)
            graph.step(ids[i % ids.size()]);
        auto start = graph.checkpoint();

        std::vector<std::vector<float>> output;
        double diff2 = 0, base2 = 0, max_abs = 0;
        size_t changed = 0, top1 = 0;
        for (size_t t = 0; t < ids.size(); ++t) {
            Qwen4ResidentResidualTrace trace{prefix + t, {}, {}, {}};
            graph.observe_resident_residuals(trace);
            output.push_back(graph.step(ids[t]));
            auto logits = cuda_head.forward(output.back());
            if (trace.layers.size() != 40 || trace.attention.size() != 40 || trace.routes.size() != 40)
                throw std::runtime_error("incomplete 40-layer trace");
            for (size_t l = 0; l < 40; ++l) {
                const auto& ra = trace.routes[l];
                const auto& rb = traces[t].routes[l];
                if (!same(trace.layers[l], traces[t].layers[l]) ||
                    !same(trace.attention[l], traces[t].attention[l]) ||
                    ra.expert_ids != rb.expert_ids ||
                    !same(ra.expert_weights, rb.expert_weights) ||
                    !same(ra.logits, rb.logits))
                    throw std::runtime_error("40-layer residual/attention/route differs at layer " + std::to_string(l));
            }
            top1 += policy.greedy(logits) != policy.greedy(ref_logits[t]);
            for (size_t i = 0; i < logits.size(); ++i) {
                const double delta = double(logits[i]) - ref_logits[t][i];
                diff2 += delta * delta;
                base2 += double(ref_logits[t][i]) * ref_logits[t][i];
                max_abs = std::max(max_abs, std::abs(delta));
                changed += std::bit_cast<uint32_t>(logits[i]) != std::bit_cast<uint32_t>(ref_logits[t][i]);
            }
        }
        if (changed || top1)
            throw std::runtime_error("F024D QSA TP2 logits differ");

        traces.back().position = std::numeric_limits<size_t>::max();
        graph.observe_resident_residuals(traces.back());
        auto final_cp = graph.checkpoint();
        auto caches = graph.read_valid_qsa_caches();
        if (!reference_final.bitwise_equivalent(final_cp) || reference_caches != caches)
            throw std::runtime_error("F024D baseline state or QSA cache snapshot differs");

        // Exact rollback and replay across all 40 layers.
        graph.restore(start);
        for (size_t t = 0; t < ids.size(); ++t)
            if (!same(graph.step(ids[t]), output[t]))
                throw std::runtime_error("F024D TP2 replay differs");
        if (!final_cp.bitwise_equivalent(graph.checkpoint()) || caches != graph.read_valid_qsa_caches())
            throw std::runtime_error("F024D TP2 rollback state or QSA cache differs");

#ifdef SM120_F024A2_INJECT
        if (qsa_layers > 0) {
            std::vector<size_t> inject_layers{3};
            size_t last_qsa_tp2 = 3;
            for (size_t l = 3; l < 40; l += 4)
                if (graph.has_qsa_tp2_layer(l))
                    last_qsa_tp2 = l;
            if (last_qsa_tp2 > 3)
                inject_layers.push_back(last_qsa_tp2);

            std::vector<int> stages{0, 1, 3};
            if ((graph.position() + 1) / 4 > 512)
                stages.push_back(2); // Sparse block IDs P2P copy failure

            auto pre_error = graph.checkpoint();
            auto expected_after = graph.step(ids[0]);
            auto expected_state = graph.checkpoint();
            auto expected_caches = graph.read_valid_qsa_caches();

            for (size_t target : inject_layers) {
                for (int stage : stages) {
                    graph.restore_benchmark_prefix(pre_error);
                    auto before_failure = graph.checkpoint();
                    const auto pos = graph.position();
                    graph.inject_full_qsa_tp2_p2p_failure(target, stage);
                    bool rejected = false;
                    try { (void)graph.step(ids[0]); }
                    catch (const std::exception&) { rejected = true; }
                    if (!rejected || graph.position() != pos)
                        throw std::runtime_error("QSA P2P failure advanced or published a token at layer " +
                                                 std::to_string(target));
                    graph.restore(before_failure);
                    if (!same(graph.step(ids[0]), expected_after) ||
                        !expected_state.bitwise_equivalent(graph.checkpoint()) ||
                        expected_caches != graph.read_valid_qsa_caches())
                        throw std::runtime_error("QSA P2P failure recovery differs at layer " +
                                                 std::to_string(target) + " stage " + std::to_string(stage));
                }
            }
            std::cout << "F024D injected P2P failure and shared-workspace recovery across "
                      << inject_layers.size() << " layer(s) x " << stages.size()
                      << " stage(s): PASS\n";
        }
#endif

        std::cout << "F024D resident QSA TP2 qsa_layers=" << qsa_layers << "/" << total_qsa
                  << " gdn_layers=" << gdn_layers << "/" << total_gdn
                  << " prefix=" << prefix << " positions=" << ids.size()
                  << " logits_changed=" << changed << " top1_changed=" << top1
                  << " relative_l2=" << std::sqrt(diff2 / base2) << " max_abs=" << max_abs
                  << " rollback=exact bitwise=PASS\n";
    };
    run_full_graph();

    // Regression 2: injected mid-commit failure at layer 7 (AFTER layer 3 destroyed its
    // single-GPU QSA cache/weights) must fail closed and reject every preexisting checkpoint
    // and further operation without dereferencing dangling pointers.
    {
        std::vector<size_t> p0, p1;
        for (size_t i = 0; i < 8; ++i)
            (i % 2 ? p1 : p0).push_back(i);
        Qwen4CudaExperts a2(pack, 0, p0, true), b2(pack, 1, p1, true);
        Qwen4CpuGraph graph2(pack, 8, &a2, &b2, true, true, true, false);
        graph2.use_cuda_recurrence_tp2(true);
        graph2.use_cuda_hc_tp2(true);
        graph2.use_cuda_device_route(false, true);
        graph2.use_cuda_residuals();
        graph2.use_cuda_gdn_device();
        graph2.use_cuda_qsa_tp2(32, true);

        auto pre_commit = graph2.checkpoint();
        graph2.set_qsa_tp2_convert_injector([](const char* phase, size_t layer) {
            if (std::string_view(phase) == "commit" && layer == 7)
                throw std::runtime_error("injected mid-commit QSA failure after layer 3 commit");
        });
        bool commit_failed = false;
        try { graph2.use_cuda_full_qsa_tp2(2); }
        catch (const std::runtime_error&) { commit_failed = true; }
        graph2.set_qsa_tp2_convert_injector({});
        if (!commit_failed)
            throw std::runtime_error("injected mid-commit QSA failure did not throw");

        auto expect_rejected = [](auto&& fn, const char* what) {
            bool rejected = false;
            try { fn(); }
            catch (const std::exception&) { rejected = true; }
            if (!rejected)
                throw std::runtime_error(std::string("corrupted graph failed to reject ") + what);
        };
        expect_rejected([&] { graph2.restore(pre_commit); }, "restore(pre_commit)");
        expect_rejected([&] { graph2.restore_benchmark_prefix(pre_commit); }, "restore_benchmark_prefix(pre_commit)");
        expect_rejected([&] { (void)graph2.checkpoint(); }, "checkpoint()");
        expect_rejected([&] { (void)graph2.step(2229); }, "step()");
        expect_rejected([&] { graph2.truncate(0); }, "truncate(0)");
        expect_rejected([&] { graph2.use_cuda_full_qsa_tp2(1); }, "use_cuda_full_qsa_tp2(1)");
        std::cout << "F024D injected mid-commit failure fail-closed invalidation (no UAF): PASS\n";
    }

#if defined(SM120_F024A2_INJECT) && defined(SM120_F024B_GDN_TP2)
    // Regression 3: simultaneous GDN TP2 + QSA TP2 failure and single-restore recovery
    // on an 8-layer graph (6 GDN TP2 layers + 2 QSA TP2 layers at indices 3 and 7).
    {
        std::vector<size_t> p0, p1;
        for (size_t i = 0; i < 8; ++i)
            (i % 2 ? p1 : p0).push_back(i);
        Qwen4CudaExperts a3(pack, 0, p0, true), b3(pack, 1, p1, true);
        Qwen4CpuGraph graph3(pack, 8, &a3, &b3, true, true, true, false);
        graph3.use_cuda_recurrence_tp2(true);
        graph3.use_cuda_hc_tp2(true);
        graph3.use_cuda_device_route(false, true);
        graph3.use_cuda_residuals();
        graph3.use_cuda_gdn_device();
        graph3.use_cuda_qsa_tp2(32, true);
        graph3.use_cuda_full_gdn_tp2(6);
        graph3.use_cuda_full_qsa_tp2(2);

        const std::array<uint64_t, 4> ids{2229, 5631, 1725, 13};
        (void)graph3.step(ids[0]);
        auto base_cp = graph3.checkpoint();
        const auto expected_step = graph3.step(ids[1]);
        auto expected_cp = graph3.checkpoint();
        auto expected_caches = graph3.read_valid_qsa_caches();

        // Subtest A: QSA TP2 layer 3 executes, then GDN TP2 layer 4 fails -> restore recovers
        // GDN TP2 once (QSA TP2 untouched/not spuriously recovered) and truncates QSA layer 3.
        graph3.restore_benchmark_prefix(base_cp);
        auto before_a = graph3.checkpoint();
        const auto pos_a = graph3.position();
        const uint64_t gdn_gen_a = graph3.gdn_tp2_workspace_generation();
        const uint64_t qsa_gen_a = graph3.qsa_tp2_workspace_generation();
        graph3.inject_full_gdn_tp2_p2p_failure(4);
        bool gdn_failed = false;
        try { (void)graph3.step(ids[1]); }
        catch (const std::exception&) { gdn_failed = true; }
        if (!gdn_failed || graph3.position() != pos_a)
            throw std::runtime_error("GDN layer 4 P2P failure did not abort step cleanly");
        graph3.restore(before_a);
        if (graph3.gdn_tp2_workspace_generation() != gdn_gen_a + 1 ||
            graph3.qsa_tp2_workspace_generation() != qsa_gen_a)
            throw std::runtime_error("unexpected workspace recovery count during GDN-only failure");
        if (!same(graph3.step(ids[1]), expected_step) ||
            !expected_cp.bitwise_equivalent(graph3.checkpoint()) ||
            expected_caches != graph3.read_valid_qsa_caches())
            throw std::runtime_error("post-recovery replay differs after GDN layer 4 failure with active QSA TP2");

        // Subtest B: simultaneous GDN TP2 + QSA TP2 workspace failure -> single restore()
        // recovers BOTH workspaces exactly once without duplicating QSA recovery.
        graph3.restore_benchmark_prefix(base_cp);
        auto before_b = graph3.checkpoint();
        const auto pos_b = graph3.position();
        graph3.inject_full_gdn_tp2_p2p_failure(4);
        bool gdn_failed_b = false;
        try { (void)graph3.step(ids[1]); }
        catch (const std::exception&) { gdn_failed_b = true; }
        if (!gdn_failed_b || graph3.position() != pos_b)
            throw std::runtime_error("simultaneous-failure setup did not fail GDN TP2 cleanly");
        graph3.inject_qsa_tp2_workspace_failure_for_test();
        const uint64_t gdn_gen_b = graph3.gdn_tp2_workspace_generation();
        const uint64_t qsa_gen_b = graph3.qsa_tp2_workspace_generation();
        graph3.restore(before_b);
        if (graph3.gdn_tp2_workspace_generation() != gdn_gen_b + 1 ||
            graph3.qsa_tp2_workspace_generation() != qsa_gen_b + 1)
            throw std::runtime_error("simultaneous GDN+QSA restore did not recover each workspace exactly once");
        if (!same(graph3.step(ids[1]), expected_step) ||
            !expected_cp.bitwise_equivalent(graph3.checkpoint()) ||
            expected_caches != graph3.read_valid_qsa_caches())
            throw std::runtime_error("post-recovery replay differs after simultaneous GDN+QSA failure");
        std::cout << "F024D simultaneous GDN+QSA TP2 failure and single-restore recovery: PASS\n";
    }
#endif
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
