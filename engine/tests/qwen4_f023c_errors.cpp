#include "../runtime/qwen4_inference.hpp"
#include "../runtime/qwen4_dflash2_generation.hpp"
#include "../backends/qwen4_dflash2_cuda.hpp"
#include "../speculative/dflash2_config.hpp"
#include <array>
#include <cstdlib>
#include <iostream>
#include <optional>

using namespace sm120;

namespace {
constexpr size_t block_size = 8;
enum class FaultStage { verification = 1, correction };

struct Tap final : Qwen4AttentionTap {
    Qwen4CudaDflash2& draft;
    explicit Tap(Qwen4CudaDflash2& d) : draft(d) {}
    bool wants(size_t l) const override { return l == 20 || l == 24 || l == 28 || l == 32 || l == 36; }
    void capture(size_t p, size_t l, Qwen4DeviceActivation x) override { draft.capture(l, p, x); }
};

struct InjectingDraft {
    Qwen4CudaDflash2& draft;
    Qwen4CudaExperts& rank;
    Qwen4CpuGraph& graph;
    int device, kind;
    FaultStage stage;
    std::optional<Qwen4CpuGraph::Checkpoint> expected;
    std::vector<int> original;
    std::vector<uint16_t> cache;
#ifdef SM120_F019_CACHE_TRACE
    std::vector<std::vector<unsigned char>> target_qsa;
#endif
    int anchor = 0;
    size_t position = 0, committed_position = 0;
    bool armed = false;

    InjectingDraft(Qwen4CudaDflash2& draft, Qwen4CudaExperts& rank, Qwen4CpuGraph& graph,
                   int device, int kind, FaultStage stage)
        : draft(draft), rank(rank), graph(graph), device(device), kind(kind), stage(stage) {}

    void synchronize_prefix(size_t p) { draft.synchronize_prefix(p); }
    void discard_uncommitted(size_t p) { draft.discard_uncommitted(p); }
    void commit_prefix(size_t p) { draft.commit_prefix(p); committed_position = p; }
    void rewind(size_t p) { draft.rewind(p); }

    void arm() {
        rank.inject_test_error(device, kind);
        armed = true;
    }

    std::vector<int> propose(int a, size_t p) {
        anchor = a;
        position = p;
        original = draft.propose(a, p);
        cache = draft.prefix_cache(p);
        expected.emplace(graph.checkpoint());
#ifdef SM120_F019_CACHE_TRACE
        target_qsa = graph.read_valid_qsa_caches();
#endif
        auto proposals = original;
        if (stage == FaultStage::verification) arm();
        else proposals.at(0) = 0;
        return proposals;
    }
};

struct ProjectionTrace {
    size_t projected_rows = 0;
    size_t resident_batches = 0;
};

struct TargetProjector {
    const Qwen4Head& head;
    Qwen4CudaHead& left;
    Qwen4CudaHead& right;
    InjectingDraft& fault;
    ProjectionTrace& trace;
    bool resident;

    void projected(size_t count) const {
        trace.projected_rows += count;
        // One prefill row precedes the complete verification block.
        if (fault.stage == FaultStage::correction && trace.projected_rows == 1 + block_size)
            fault.arm();
    }

    std::vector<float> operator()(const std::vector<float>& residual) const {
        const auto activation = head.collapse(residual);
        auto logits = left.project(activation);
        const auto tail = right.project(activation);
        logits.insert(logits.end(), tail.begin(), tail.end());
        projected(1);
        return logits;
    }

#ifdef SM120_F019C_DEVICE_CHAIN
    bool resident_enabled() const { return resident; }
    std::vector<std::vector<float>> resident_batch(Qwen4DeviceActivation view, size_t count) const {
        auto results = right.evaluate_resident_batch(view, count, left, false);
        if (results.size() != count) throw std::runtime_error("unexpected resident verification row count");
        std::vector<std::vector<float>> logits;
        logits.reserve(count);
        for (auto& row : results) logits.push_back(std::move(row.logits));
        ++trace.resident_batches;
        projected(count);
        return logits;
    }
#endif
};

bool matches_injected_error(FaultStage stage, int kind, std::string_view error) {
    if (stage == FaultStage::verification)
        return error == "invalid grouped Qwen4 MoE route or output";
    return error == "invalid Qwen4 device routing or expert output" ||
           (kind != 1 && (error == "non-finite Qwen4 QSA input" ||
                          error == "non-finite Qwen4 QSA activation" ||
                          error == "non-finite Qwen4 PLE residual"));
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    try {
        Qwen4Weights pack(argv[1], Qwen4Weights::Tensor::embedding);
        auto cfg = detail::parse(detail::read_text(argv[3]));
        auto dc = speculative::DFlash2Config::read_qwen4(cfg, 2048, 248320, 40);
        Model model(argv[2], 45359300608ULL, 790326352ULL, cfg);
        std::array<std::vector<size_t>, 2> placement;
        for (size_t i = 0; i < 40; ++i) placement[i % 2].push_back(i);
        Qwen4CudaExperts rank0(pack, 0, placement[0], true), rank1(pack, 1, placement[1], true);
        Qwen4Head head(pack);
        Qwen4TokenPolicy policy(pack);
        const auto rows = head.projection().rows;
        Qwen4CudaHead left(head, 0, 0, rows / 2), right(head, 1, rows / 2, rows - rows / 2);
#ifdef SM120_F019C_DEVICE_CHAIN
        right.enable_resident(left);
        constexpr std::array resident_modes{false, true};
#else
        constexpr std::array resident_modes{false};
#endif
        const auto greedy = [&](const std::vector<float>& logits) { return uint64_t(policy.greedy(logits)); };
        constexpr std::array<uint64_t, 1> prompt{78768};
        for (bool capture : {false, true}) {
            Qwen4CpuGraph graph(pack, 40, &rank0, &rank1, true, true, true, true);
            graph.use_cuda_recurrence_tp2(true);
            graph.use_cuda_hc_tp2(true);
            graph.use_cuda_device_route(capture, true);
            graph.use_cuda_residuals();
            graph.use_cuda_gdn_device();
            graph.use_cuda_qsa_tp2(32, true);
            auto root = graph.checkpoint();
            Qwen4CudaDflash2 draft(pack, model, dc, left, right, 32, 0);
            Tap tap(draft);
            graph.set_attention_tap(&tap);
            for (bool resident : resident_modes) for (bool resident_draft : {false, true})
            for (int device : {0, 1}) for (int kind : {1, 2, 3}) {
                for (auto stage : {FaultStage::verification, FaultStage::correction}) {
                    if (resident_draft) setenv("SM120_F023C3_DRAFT_HEAD", "1", 1);
                    else unsetenv("SM120_F023C3_DRAFT_HEAD");
                    const auto draft_traffic_before = draft.traffic();
                    auto& rank = device ? rank1 : rank0;
                    InjectingDraft proxy(draft, rank, graph, device, kind, stage);
                    ProjectionTrace trace;
                    TargetProjector project{head, left, right, proxy, trace, resident};
                    std::string error;
                    try {
                        (void)qwen4_generate_dflash2(graph, proxy, prompt, block_size, project, greedy,
                                                     [](uint64_t) { return false; });
                    } catch (const std::exception& e) { error = e.what(); }
                    rank.inject_test_error(-1, 0);

                    const bool correction = stage == FaultStage::correction;
                    if (!proxy.armed || !matches_injected_error(stage, kind, error))
                        throw std::runtime_error("DFlash did not report the injected expert fault: " + error);
                    const auto draft_traffic_after = draft.traffic();
                    const bool hidden_downloaded = draft_traffic_after.head_hidden_d2h > draft_traffic_before.head_hidden_d2h;
                    const bool logits_uploaded = draft_traffic_after.head_logits_h2d > draft_traffic_before.head_logits_h2d;
                    if (resident_draft ? (hidden_downloaded || logits_uploaded) : (!hidden_downloaded || !logits_uploaded))
                        throw std::runtime_error("DFlash draft head did not use the requested transfer path");
                    if (trace.projected_rows != (correction ? 1 + block_size : 1) ||
                        trace.resident_batches != size_t(resident && correction) ||
                        (correction ? proxy.committed_position <= prompt.size() : proxy.committed_position != 0))
                        throw std::runtime_error("DFlash injected fault occurred at the wrong stage or projection path");
                    if (!proxy.expected || graph.position() != prompt.size() ||
                        !graph.checkpoint().bitwise_equivalent(*proxy.expected))
                        throw std::runtime_error("DFlash error did not restore target cycle");
#ifdef SM120_F019_CACHE_TRACE
                    if (graph.read_valid_qsa_caches() != proxy.target_qsa)
                        throw std::runtime_error("DFlash error changed valid target QSA caches");
#endif
                    bool stale_rejected = false;
                    try { (void)draft.conditional_candidates(0, proxy.anchor); }
                    catch (const std::logic_error&) { stale_rejected = true; }
                    if (!stale_rejected)
                        throw std::runtime_error("DFlash exposed stale candidates after the failed cycle");
                    const auto replay = draft.propose(proxy.anchor, proxy.position);
                    if (replay != proxy.original || draft.prefix_cache(proxy.position) != proxy.cache)
                        throw std::runtime_error("DFlash error changed draft proposals or rebuilt cache");
                    std::cout << "DFlash error stage=" << int(stage) << " capture=" << capture
                              << " gpu=" << device << " kind=" << kind << " resident=" << resident
                              << " resident_draft=" << resident_draft
                              << " resident_batches=" << trace.resident_batches << " detected=" << error << " PASS\n";
                    draft.rewind(0);
                    graph.restore_benchmark_prefix(root);
                }
            }
        }
        unsetenv("SM120_F023C3_DRAFT_HEAD");
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
