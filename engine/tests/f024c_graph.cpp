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
    if (argc < 2 || argc > 4)
        throw std::invalid_argument("expected checkpoint, optional prefix length, and optional gdn_layers (0|1|10|20|30|all)");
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

    const size_t total_gdn = graph.gdn_layer_count();
    const size_t gdn_layers = argc >= 4
        ? parse_gdn_tp2_layer_value(argv[3], total_gdn)
        : total_gdn;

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

    // Regression 1: injected mid-conversion staging failure at layer 1 must roll back
    // cleanly without destroying layer 0's cuda_prepare_/cuda_gdn_ or invalidating `root`.
    if (gdn_layers >= 2) {
        auto pre_stage_cp = graph.checkpoint();
        const auto expected_hist_step = graph.step(ids[0]);
        graph.restore(pre_stage_cp);
        auto retry_cp = graph.checkpoint();
        graph.set_gdn_tp2_convert_injector([](const char* phase, size_t layer) {
            if (std::string_view(phase) == "stage" && layer == 1)
                throw std::runtime_error("injected mid-conversion stage failure");
        });
        bool stage_failed = false;
        try { graph.use_cuda_full_gdn_tp2(gdn_layers); }
        catch (const std::runtime_error&) { stage_failed = true; }
        graph.set_gdn_tp2_convert_injector({});
        if (!stage_failed || graph.gdn_tp2_layer_count() != 0 ||
            graph.has_gdn_tp2_layer(0) || graph.has_gdn_tp2_layer(1))
            throw std::runtime_error("mid-conversion stage failure did not roll back cleanly");
        graph.restore(retry_cp);
        if (!same(graph.step(ids[0]), expected_hist_step))
            throw std::runtime_error("post-rollback historical step differs after stage failure");
        graph.restore_benchmark_prefix(root);
        std::cout << "F024C injected mid-conversion stage failure rollback: PASS\n";
    }

    auto pre_convert_root = graph.checkpoint();
    graph.use_cuda_full_gdn_tp2(gdn_layers);
    if (graph.gdn_tp2_layer_count() != gdn_layers)
        throw std::runtime_error("unexpected installed GDN TP2 layer count");

    // Preexisting single-GPU checkpoints must be rejected by BOTH restore() and
    // restore_benchmark_prefix() after TP2 replaces cuda_prepare_/cuda_gdn_.
    if (gdn_layers > 0) {
        bool stale_restore_rejected = false;
        try { graph.restore(pre_convert_root); }
        catch (const std::invalid_argument&) { stale_restore_rejected = true; }
        bool stale_bench_rejected = false;
        try { graph.restore_benchmark_prefix(pre_convert_root); }
        catch (const std::invalid_argument&) { stale_bench_rejected = true; }
        if (!stale_restore_rejected || !stale_bench_rejected)
            throw std::runtime_error("preexisting single-GPU checkpoint was not rejected after TP2 conversion");
    }

    // Verify no QSA layer received GDN TP2, and verify graph boundaries when TP2 is enabled.
    for (size_t l = 3; l < 40; l += 4)
        if (graph.has_gdn_tp2_layer(l))
            throw std::runtime_error("QSA layer unexpectedly marked as GDN TP2");

    if (gdn_layers > 0) {
        bool chunk_rejected = false;
        try { (void)graph.step_chunk(std::span(ids).first(2)); }
        catch (const std::logic_error&) { chunk_rejected = true; }
        if (!chunk_rejected)
            throw std::runtime_error("grouped chunk unexpectedly accepted with F024C GDN TP2");
#ifdef SM120_F015_LAYER_GRAPH
        bool f015_rejected = false;
        try { graph.use_cuda_layer0_graph(); }
        catch (const std::logic_error&) { f015_rejected = true; }
        if (!f015_rejected)
            throw std::runtime_error("F015 layer0 graph unexpectedly accepted with F024C GDN TP2");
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
                throw std::runtime_error("layer trace or route differs at layer " + std::to_string(l));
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
        throw std::runtime_error("F024C GDN TP2 logits differ");

    traces.back().position = std::numeric_limits<size_t>::max();
    graph.observe_resident_residuals(traces.back());
    auto final_cp = graph.checkpoint();
    auto caches = graph.read_valid_qsa_caches();
    if (!reference_final.bitwise_equivalent(final_cp) || reference_caches != caches)
        throw std::runtime_error("F024C baseline state differs");

    graph.restore(start);
    for (size_t t = 0; t < ids.size(); ++t)
        if (!same(graph.step(ids[t]), output[t]))
            throw std::runtime_error("F024C TP2 replay differs");
    if (!final_cp.bitwise_equivalent(graph.checkpoint()) || caches != graph.read_valid_qsa_caches())
        throw std::runtime_error("F024C TP2 rollback state differs");

#ifdef SM120_F024A2_INJECT
    if (gdn_layers > 0) {
        std::vector<size_t> inject_layers{0};
        if (gdn_layers >= 2)
            inject_layers.push_back(1); // GPU1-owned GDN layer
        size_t last_tp2_layer = 0;
        for (size_t l = 0; l < 40; ++l)
            if (graph.has_gdn_tp2_layer(l))
                last_tp2_layer = l;
        if (last_tp2_layer > 1)
            inject_layers.push_back(last_tp2_layer);

        auto pre_error = graph.checkpoint();
        auto expected_after = graph.step(ids[0]);
        auto expected_state = graph.checkpoint();

        for (size_t target : inject_layers) {
            graph.restore_benchmark_prefix(pre_error);
            auto before_failure = graph.checkpoint();
            const auto pos = graph.position();
            graph.inject_full_gdn_tp2_p2p_failure(target);
            bool rejected = false;
            try { (void)graph.step(ids[0]); }
            catch (const std::exception&) { rejected = true; }
            if (!rejected || graph.position() != pos)
                throw std::runtime_error("P2P failure advanced or published a token at layer " + std::to_string(target));
            graph.restore(before_failure);
            if (!same(graph.step(ids[0]), expected_after) ||
                !expected_state.bitwise_equivalent(graph.checkpoint()))
                throw std::runtime_error("P2P failure recovery differs at layer " + std::to_string(target));
        }
        std::cout << "F024C injected P2P failure and shared-workspace recovery across "
                  << inject_layers.size() << " target layer(s): PASS\n";
    }
#endif

    std::cout << "F024C resident GDN TP2 layers=" << gdn_layers << "/" << total_gdn
              << " prefix=" << prefix << " positions=" << ids.size()
              << " logits_changed=" << changed << " top1_changed=" << top1
              << " relative_l2=" << std::sqrt(diff2 / base2) << " max_abs=" << max_abs
              << " rollback=exact bitwise=PASS\n";
    };
    run_full_graph();

    // Regression 2: injected mid-commit failure at layer 1 (AFTER layer 0 destroyed its
    // cuda_prepare_/cuda_gdn_) must fail closed and reject every preexisting checkpoint
    // and further operation without dereferencing dangling pointers.
    {
        std::vector<size_t> p0{0}, p1{1};
        Qwen4CudaExperts a2(pack, 0, p0, true), b2(pack, 1, p1, true);
        Qwen4CpuGraph graph2(pack, 2, &a2, &b2, true, true, true, false);
        graph2.use_cuda_recurrence_tp2(true);
        graph2.use_cuda_hc_tp2(true);
        graph2.use_cuda_device_route(false, true);
        graph2.use_cuda_residuals();
        graph2.use_cuda_gdn_device();

        auto pre_commit = graph2.checkpoint();
        graph2.set_gdn_tp2_convert_injector([](const char* phase, size_t layer) {
            if (std::string_view(phase) == "commit" && layer == 1)
                throw std::runtime_error("injected mid-commit failure after layer 0 commit");
        });
        bool commit_failed = false;
        try { graph2.use_cuda_full_gdn_tp2(2); }
        catch (const std::runtime_error&) { commit_failed = true; }
        graph2.set_gdn_tp2_convert_injector({});
        if (!commit_failed)
            throw std::runtime_error("injected mid-commit failure did not throw");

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
        expect_rejected([&] { graph2.use_cuda_full_gdn_tp2(1); }, "use_cuda_full_gdn_tp2(1)");
        std::cout << "F024C injected mid-commit failure fail-closed invalidation (no UAF): PASS\n";
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
