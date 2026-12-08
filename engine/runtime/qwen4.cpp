#include "qwen4_inference.hpp"
#ifdef SM120_QWEN4_CUDA
#include "qwen4_mtp_generation.hpp"
#include "qwen4_dflash2_generation.hpp"
#ifdef SM120_F023D5_TREE
#include "qwen4_ddtree_generation.hpp"
#endif
#include "../backends/qwen4_dflash2_cuda.hpp"
#include "../speculative/dflash2_config.hpp"
#endif

#include <bit>
#include <charconv>
#include <iomanip>
#include <iostream>
#include <optional>

static uint64_t natural(std::string_view input) {
    uint64_t value;
    const auto [end, error] = std::from_chars(input.data(), input.data() + input.size(), value);
    if (error != std::errc{} || end != input.data() + input.size())
        throw std::runtime_error("expected unsigned integer");
    return value;
}

template<class Range>
static void array(const Range& values) {
    std::cout << '[';
    for (size_t index = 0; index < values.size(); ++index)
        std::cout << (index ? "," : "") << values[index];
    std::cout << ']';
}

#if defined(SM120_QWEN4_CUDA) && defined(SM120_F011_RESIDUAL_TRACE)
static void f32_bits(std::span<const float> values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i)
        std::cout << (i ? "," : "") << std::bit_cast<uint32_t>(values[i]);
    std::cout << ']';
}
#endif

static std::optional<sm120::Qwen4GpuMode> m13_ablation(std::string_view mode) {
    const bool fast_hc = mode == "sgemv" || mode == "sgemv-ple";
    const bool ple = mode == "serial-ple" || mode == "sgemv-ple";
    if (mode != "serial" && !fast_hc && !ple)
        return std::nullopt;
    return sm120::Qwen4GpuMode{
        .head_device = -2, .recurrence = true, .experts = true, .resident = true,
        .hc = true, .dense = true, .qsa = true, .shared = true, .routed = true,
        .greedy = true, .router = true, .fast_hc = fast_hc, .ple = ple,
    };
}

class M13Trace {
    size_t first_position_;
    size_t position_ = 0;

    static void field(std::string_view name, std::span<const float> values) {
        std::cout << ",\"" << name << "\":";
        array(values);
    }

public:
    explicit M13Trace(size_t first_position) : first_position_(first_position) {}

    bool observes(size_t position) const { return position >= first_position_; }

    bool begin(size_t position) {
        position_ = position;
        return observes(position);
    }

    void before_layer(size_t layer, std::span<const float> residual) const {
        std::cout << "{\"type\":\"layer\",\"position\":" << position_ << ",\"layer\":" << layer;
        field("block_input", residual);
    }

    void after_ple(std::span<const float> residual) const { field("ple_output", residual); }

    void after_attention(std::span<const float> residual) const { field("attention_residual", residual); }

    void operator()(size_t, const sm120::Qwen4BlockTrace& block, const sm120::Qwen4MoeResult& moe,
                    std::span<const float> residual) const {
        field("attention_input", block.attention_input);
        field("attention_inject", block.attention_inject);
        if (!block.gdn_qkv.empty()) {
            field("gdn_decay", block.gdn_decay);
            field("gdn_beta", block.gdn_beta);
            field("gdn_qkv", block.gdn_qkv);
            field("gdn_z", block.gdn_z);
            field("gdn_convolution", block.gdn_convolution);
            field("gdn_recurrent", block.gdn_recurrent);
            field("gdn_gated", block.gdn_gated);
        }
        field("attention_output", block.gdn_output);
        field("ffn_input", block.ffn_input);
        field("ffn_inject", block.ffn_inject);
        field("router_logits", moe.logits);
        std::cout << ",\"expert_ids\":";
        array(moe.expert_ids);
        field("expert_weights", moe.expert_weights);
        std::cout << ",\"shared_logit\":" << moe.shared_logit << ",\"shared_weight\":" << moe.shared_weight;
        field("routed", moe.routed);
        field("shared", moe.shared);
        field("moe_output", moe.output);
        field("block_output", residual);
        std::cout << "}\n";
    }

    void head(size_t position, std::span<const float> logits, const sm120::Qwen4TokenPolicy& tokens) const {
        const auto best = tokens.greedy(logits);
        size_t runner_up = logits.size();
        for (size_t id = 0; id < logits.size(); ++id)
            if (id != best && tokens.public_ids[id] && (runner_up == logits.size() || logits[id] > logits[runner_up]))
                runner_up = id;
        std::cout << "{\"type\":\"head\",\"position\":" << position << ",\"top1\":" << best
                  << ",\"top2\":";
        if (runner_up == logits.size())
            std::cout << "null";
        else
            std::cout << runner_up;
        field("logits", logits);
        std::cout << "}\n";
    }
};

static int trace_m13(int argc, char** argv) {
    if (argc < 6)
        throw std::invalid_argument("Usage: sm120-qwen4 trace-m13 PACK MODE FIRST_POSITION ID [ID ...]");
    const std::string_view mode_name = argv[3];
    const auto ablation = m13_ablation(mode_name);
    if (mode_name != "cpu" && !ablation)
        throw std::invalid_argument("Qwen4 trace mode must be cpu, serial, sgemv, serial-ple or sgemv-ple");
#ifndef SM120_QWEN4_CUDA
    if (ablation)
        throw std::invalid_argument("use sm120-qwen4-cuda for CUDA traces");
#endif
    const auto first_position = natural(argv[4]);
    if (first_position >= static_cast<uint64_t>(argc - 5))
        throw std::invalid_argument("Qwen4 trace start is outside the forced history");
    std::vector<uint64_t> ids;
    for (int i = 5; i < argc; ++i)
        ids.push_back(natural(argv[i]));
    sm120::Qwen4Weights pack(argv[2], sm120::Qwen4Weights::Tensor::embedding);
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
              << "{\"type\":\"trace\",\"version\":1,\"mode\":\"" << mode_name
              << "\",\"layers\":" << pack.configuration().at("num_hidden_layers").integer()
              << ",\"first_position\":" << first_position << ",\"token_ids\":";
    array(ids);
    std::cout << "}\n";
    M13Trace trace(first_position);
    (void)sm120::qwen4_generate(pack, ids, 0, ablation.value_or(sm120::Qwen4GpuMode{}), &trace);
    if (!std::cout)
        throw std::runtime_error("failed to write Qwen4 trace");
    return 0;
}

static void block_trace(const sm120::Qwen4BlockTrace& trace,
                        const sm120::Qwen4MoeResult* moe = nullptr,
                        const std::vector<float>& residual = {}) {
    std::cout << "{\"gdn_state_l2\":" << trace.gdn_state_l2;
    const auto field = [](const char* name, const std::vector<float>& values) {
        std::cout << ",\"" << name << "\":";
        array(values);
    };
    field("embedding", trace.embedding);
    field("attention_input", trace.attention_input);
    field("attention_inject", trace.attention_inject);
    field("gdn_qkv", trace.gdn_qkv);
    field("gdn_convolution", trace.gdn_convolution);
    field("gdn_decay", trace.gdn_decay);
    field("gdn_beta", trace.gdn_beta);
    field("gdn_z", trace.gdn_z);
    field("gdn_recurrent", trace.gdn_recurrent);
    field("gdn_gated", trace.gdn_gated);
    field("gdn_output", trace.gdn_output);
    field("attention_residual", trace.attention_residual);
    field("ffn_input", trace.ffn_input);
    field("ffn_inject", trace.ffn_inject);
    if (moe) {
        field("block_output", residual);
        std::cout << ",\"moe\":{\"expert_ids\":";
        array(moe->expert_ids);
        std::cout << ",\"shared_logit\":" << moe->shared_logit
                  << ",\"shared_weight\":" << moe->shared_weight
                  << ",\"packed_bytes_read\":" << moe->packed_bytes_read
                  << ",\"routed_nvfp4_bytes_read\":" << moe->routed_nvfp4_bytes_read;
        field("logits", moe->logits);
        field("expert_weights", moe->expert_weights);
        field("routed", moe->routed);
        field("shared", moe->shared);
        field("output", moe->output);
        std::cout << '}';
    }
    std::cout << '}';
}

static int run_graph(std::string_view operation, int argc, char** argv) {
    const auto ablation = operation.starts_with("generate-m13-") ? m13_ablation(operation.substr(13)) : std::nullopt;
    const bool detailed = operation == "graph-trace";
    const bool probe = operation == "graph-probe" || detailed;
    const bool no_graph = operation == "generate-f001-nograph";
    const bool qsa_tp2 = operation == "generate-f011-qsa-tp2";
#if defined(SM120_QWEN4_CUDA) && defined(SM120_F011_RESIDUAL_TRACE)
    const bool resident_trace = operation == "trace-f011-residual";
#else
    constexpr bool resident_trace = false;
#endif
    const bool layer_graph = operation == "generate-f015-layer";
    const bool resident_head = layer_graph || qsa_tp2 || resident_trace || operation == "generate-f009-head";
    const bool qsa_device = resident_head || operation == "generate-f007-device";
    const bool gdn_device = qsa_device || operation == "generate-f006-device";
    const bool gdn_aligned = gdn_device || operation == "generate-f006-aligned";
    const bool resident_residual = gdn_aligned || no_graph || operation == "generate-m13-residual" || operation == "generate-m13-residual-w4a4";
    const bool native_w4a4 = operation == "generate-m13-w4a4" || operation == "generate-m13-residual-w4a4";
    const bool grouped_q8 = operation == "generate-m13-grouped" || native_w4a4 || resident_residual;
    const bool route_graph = !no_graph && (operation == "generate-m13-route-graph" || grouped_q8);
    const bool device_route = no_graph || operation == "generate-m13-device-route" || route_graph;
    const bool ple = operation == "generate-m12-ple" || device_route;
    const bool fast_hc = operation == "generate-m12-fast" || ple;
    const bool router = operation == "generate-m12-router" || fast_hc || ablation;
    const bool greedy = operation == "generate-m12-greedy" || router;
    const bool routed = operation == "generate-m12-routed" || greedy;
    const bool shared = operation == "generate-m12-shared" || routed;
    const bool qsa = operation == "generate-m12-qsa" || shared;
    const bool dense = operation == "generate-m12-dense" || qsa;
    const bool hc = operation == "generate-m12-hc" || dense;
    const bool resident = operation == "generate-m12-resident" || hc;
    const bool gpu_experts = operation == "generate-dual-ops" || resident;
    const bool recurrence = operation == "generate-dual-gdn" || gpu_experts;
    const bool dual_head = operation == "generate-dual-head" || recurrence;
    const bool hybrid = operation == "generate-gpu-head" || dual_head;
    const bool generate = operation == "generate" || hybrid;
#ifndef SM120_QWEN4_CUDA
    if (hybrid)
        throw std::invalid_argument("use sm120-qwen4-cuda for CUDA generation");
#endif
    const int first = hybrid && !dual_head ? 5 : probe || generate ? 4 : 3;
    if (argc <= first)
        throw std::invalid_argument("provide at least one Qwen4 input token ID");
    const auto parameter = probe || generate ? natural(argv[first - 1]) : 0;
    const auto gpu = hybrid && !dual_head ? natural(argv[3]) : 0;
    if (gpu > static_cast<uint64_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("invalid Qwen4 GPU ordinal");
    size_t prefill_chunk = 1;
    int first_id = first;
    if (generate && std::string_view(argv[first]) == "--prefill-chunk") {
        if (argc - first < 3)
            throw std::invalid_argument("provide a prefill chunk size and at least one Qwen4 token ID");
        const auto requested = natural(argv[first + 1]);
        if (!requested || requested > sm120::Qwen4CpuGraph::max_chunk_tokens)
            throw std::invalid_argument("Qwen4 prefill chunk must be between 1 and 64");
        prefill_chunk = requested;
        first_id += 2;
    }
#if defined(SM120_QWEN4_CUDA) && defined(SM120_F011_RESIDUAL_TRACE)
    if (resident_trace && (parameter || prefill_chunk != 1))
        throw std::invalid_argument("trace-f011-residual requires NEW_TOKENS=0 and prefill chunk 1");
#endif
    std::vector<uint64_t> ids;
    for (int i = first_id; i < argc; ++i)
        ids.push_back(natural(argv[i]));
    sm120::Qwen4Weights pack(argv[2], sm120::Qwen4Weights::Tensor::embedding);
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    if (probe) {
        sm120::Qwen4CpuGraph graph(pack, parameter);
        struct LayerEvidence {
            size_t position;
            size_t layer;
            std::vector<size_t> experts;
            double output_l2;
            double state_l2;
            float router_margin;
        };
        std::vector<LayerEvidence> evidence;
        std::vector<std::vector<float>> outputs;
        std::vector<float> final;
        for (auto id : ids) {
            final = graph.step(id, [&](size_t layer, const auto& trace, const auto& moe, const auto& residual) {
                double square_sum = 0;
                for (auto value : residual) {
                    if (!std::isfinite(value))
                        throw std::runtime_error("non-finite Qwen4 block output");
                    square_sum += static_cast<double>(value) * value;
                }
                float rejected = -std::numeric_limits<float>::infinity();
                for (size_t expert = 0; expert < moe.logits.size(); ++expert)
                    if (std::ranges::find(moe.expert_ids, expert) == moe.expert_ids.end())
                        rejected = std::max(rejected, moe.logits[expert]);
                if (detailed && graph.position() + 1 == ids.size())
                    outputs.push_back(residual);
                evidence.push_back({graph.position(), layer, moe.expert_ids, std::sqrt(square_sum),
                                    trace.gdn_state_l2,
                                    std::isfinite(rejected) ? moe.logits[moe.expert_ids.back()] - rejected : 0});
            });
        }
        std::cout << "{\"backend\":\"cpu\",\"layers_executed\":" << parameter
                  << ",\"token_ids\":";
        array(ids);
        std::cout << ",\"evidence\":[";
        for (size_t i = 0; i < evidence.size(); ++i) {
            const auto& entry = evidence[i];
            std::cout << (i ? "," : "") << "{\"position\":" << entry.position
                      << ",\"layer\":" << entry.layer << ",\"experts\":";
            array(entry.experts);
            std::cout << ",\"residual_l2\":" << entry.output_l2
                      << ",\"gdn_state_l2\":" << entry.state_l2
                      << ",\"router_margin\":" << entry.router_margin << '}';
        }
        std::cout << "],\"final_residual\":";
        array(final);
        if (detailed) {
            std::cout << ",\"last_position_layers\":[";
            for (size_t i = 0; i < outputs.size(); ++i) {
                if (i)
                    std::cout << ',';
                array(outputs[i]);
            }
            std::cout << ']';
        }
    } else {
        const int device = dual_head ? -2 : hybrid ? static_cast<int>(gpu) : -1;
        auto mode = ablation.value_or(sm120::Qwen4GpuMode
            {.head_device = device, .recurrence = recurrence, .experts = gpu_experts,
             .resident = resident, .hc = hc, .dense = dense, .qsa = qsa, .shared = shared,
             .routed = routed, .greedy = greedy, .router = router, .fast_hc = fast_hc, .ple = ple,
             .device_route = device_route, .route_graph = route_graph, .grouped_q8 = grouped_q8,
             .native_w4a4 = native_w4a4, .resident_residual = resident_residual, .gdn_aligned = gdn_aligned, .gdn_device = gdn_device, .qsa_device = qsa_device,
             .resident_head = resident_head, .qsa_tp2 = qsa_tp2, .layer_graph = layer_graph, .prefill_chunk = prefill_chunk});
        mode.prefill_chunk = prefill_chunk;
#if defined(SM120_QWEN4_CUDA) && defined(SM120_F011_RESIDUAL_TRACE)
        if (resident_trace) {
            constexpr size_t layers = 40, width = 8192;
            const auto& config = pack.configuration();
            if (config.at("num_hidden_layers").integer() != layers || pack.hidden_size() != 2048 ||
                config.at("hc_count").integer() != 4)
                throw std::invalid_argument("trace-f011-residual requires the 40-layer, four-stream Feyd89 geometry");
            sm120::Qwen4ResidentResidualTrace trace{ids.size() - 1, {}};
            trace.layers.reserve(layers);
            mode.residual_trace = &trace;
            const auto result = sm120::qwen4_generate(pack, ids, 0, mode);
            if (trace.layers.size() != layers || result.logits.size() != pack.vocab_size() ||
                std::ranges::any_of(trace.layers, [](const auto& layer) { return layer.size() != width; }))
                throw std::runtime_error("incomplete F011 resident residual trace");
            std::cout << "{\"type\":\"qwen4-resident-residuals\",\"version\":1,"
                         "\"mode\":\"generate-f009-head\",\"prefill_chunk\":1,\"position\":" << trace.position
                      << ",\"token_ids\":";
            array(ids);
            std::cout << ",\"layers\":[";
            for (size_t layer = 0; layer < layers; ++layer) {
                std::cout << (layer ? "," : "") << "{\"layer\":" << layer << ",\"device\":" << layer % 2
                          << ",\"residual_f32_bits\":";
                f32_bits(trace.layers[layer]);
                std::cout << '}';
            }
            std::cout << "],\"last_logits_f32_bits\":";
            f32_bits(result.logits);
            std::cout << "}\n" << std::flush;
            if (!std::cout)
                throw std::runtime_error("failed to write F011 resident residual trace");
            return 0;
        }
#endif
        const auto result = sm120::qwen4_generate(pack, ids, parameter, mode);
        std::cout << "{\"backend\":\"" << (resident ? operation.substr(9) : gpu_experts ? "cpu+cuda-gdn+w4a16+q6-head-tp2" :
                      recurrence ? "cpu+cuda-gdn+cuda-q6-head-tp2" :
                      dual_head ? "cpu+cuda-q6-head-tp2" : hybrid ? "cpu+cuda-q6-head" : "cpu") << "\",\"layers_executed\":"
                  << pack.configuration().at("num_hidden_layers").integer() << ",\"token_ids\":";
        array(ids);
        if (prefill_chunk > 1)
            std::cout << ",\"prefill_chunk\":" << prefill_chunk;
        std::cout << ",\"generated_ids\":";
        array(result.generated_ids);
        std::cout << ",\"load_ms\":" << result.load_ms << ",\"prefill_ms\":" << result.prefill_ms
                  << ",\"decode_ms\":";
        array(result.decode_ms);
        std::cout << ",\"expert_traffic_by_rank\":[";
        for (size_t i = 0; i < result.expert_traffic.size(); ++i) {
            const auto& t = result.expert_traffic[i];
            std::cout << (i ? "," : "") << "{\"resident_bytes\":" << t.resident_bytes
                      << ",\"load_weight_h2d_bytes\":" << t.load_weight_h2d_bytes
                      << ",\"weight_h2d_bytes\":" << t.weight_h2d_bytes
                      << ",\"activation_h2d_bytes\":" << t.activation_h2d_bytes
                      << ",\"routing_h2d_bytes\":" << t.routing_h2d_bytes
                      << ",\"output_d2h_bytes\":" << t.output_d2h_bytes
                      << ",\"projections\":" << t.projections
                      << ",\"routed_layers\":" << t.routed_layers << "}";
        }
        std::cout << ']';
        std::cout << ",\"last_logits\":";
        array(result.logits);
    }
    std::cout << "}\n";
    return 0;
}

#ifdef SM120_QWEN4_CUDA
static int run_f022_mtp(int argc, char** argv, bool resident_mtp = false) {
    if (argc < 5) throw std::invalid_argument("generate-f022-mtp requires PACK COUNT TOKEN_ID...");
    const size_t count = natural(argv[3]);
    if (!count) throw std::invalid_argument("MTP generation count must be positive");
    std::vector<uint64_t> input;
    for (int i = 4; i < argc; ++i) input.push_back(natural(argv[i]));
    sm120::Qwen4Weights pack(argv[2], sm120::Qwen4Weights::Tensor::embedding);
    const size_t depth = pack.configuration().at("num_hidden_layers").integer();
    const size_t maximum = pack.configuration().at("max_position_embeddings").integer();
    if (input.size() > maximum || count > maximum - input.size())
        throw std::out_of_range("MTP request exceeds model context");
    const size_t capacity = input.size() + count;
    std::array<std::vector<size_t>,2> placement;
    for (size_t i = 0; i < depth; ++i) placement[i % 2].push_back(i);
    sm120::Qwen4CudaExperts rank0(pack,0,placement[0],true), rank1(pack,1,placement[1],true);
    sm120::Qwen4CpuGraph graph(pack,depth,&rank0,&rank1,true,true,true,true);
    graph.use_cuda_recurrence_tp2(true); graph.use_cuda_hc_tp2(true);
    graph.use_cuda_device_route(true,true); graph.use_cuda_residuals();
    graph.use_cuda_gdn_device(); graph.use_cuda_qsa_tp2(capacity,true);
    sm120::Qwen4Head head(pack); sm120::Qwen4TokenPolicy policy(pack);
    const size_t rows = head.projection().rows;
    sm120::Qwen4CudaHead left(head,0,0,rows/2), right(head,1,rows/2,rows-rows/2);
    std::unique_ptr<sm120::Qwen4CudaExperts> mtp_experts;
    if (resident_mtp) {
        const std::array<size_t,1> mtp_layer{0};
        mtp_experts = std::make_unique<sm120::Qwen4CudaExperts>(pack,0,mtp_layer,false,false,true);
    } else mtp_experts = std::make_unique<sm120::Qwen4CudaExperts>(pack,0);
    sm120::Qwen4MtpDraft draft(pack,0,capacity,mtp_experts.get());
    const auto project_activation = [&](std::span<const float> activation) {
        auto a = left.project(activation), b = right.project(activation);
        a.insert(a.end(),b.begin(),b.end()); return a;
    };
    const auto project_wide = [&](const std::vector<float>& residual) {
        return project_activation(head.collapse(residual));
    };
    const auto greedy = [&](const std::vector<float>& x) { return uint64_t(policy.greedy(x)); };
    const auto stop = [&](uint64_t id) { return std::ranges::find(policy.stop_ids,id) != policy.stop_ids.end(); };
    const auto result = sm120::qwen4_generate_mtp_one(graph,draft,input,count,project_wide,project_activation,greedy,stop);
    std::cout << "{\"backend\":\"" << (resident_mtp ? "f022b-resident-experts-w4a16" : "f022-experimental-mtp-w4a16") << "\",\"token_ids\":";
    array(input);
    std::cout << ",\"generated_ids\":"; array(result.ids);
    std::cout << ",\"draft_proposed\":" << result.proposed << ",\"draft_accepted\":" << result.accepted
              << ",\"direct_restores\":" << result.direct_restores << ",\"replay_rollbacks\":" << result.replay_rollbacks
              << ",\"draft_ms\":" << result.draft_ms << ",\"verification_ms\":" << result.verification_ms
              << ",\"transaction_ms\":" << result.transaction_ms << ",\"maintenance_ms\":" << result.maintenance_ms
              << ",\"prefill_ms\":" << result.prefill_ms << ",\"decode_ms\":" << result.decode_ms << "}\n";
    return 0;
}
class F023cTap final : public sm120::Qwen4AttentionTap {
    sm120::Qwen4CudaDflash2& draft_;
public:
    explicit F023cTap(sm120::Qwen4CudaDflash2& draft):draft_(draft) {}
    bool wants(size_t layer) const override { return layer==20 || layer==24 || layer==28 || layer==32 || layer==36; }
    void capture(size_t position,size_t layer,sm120::Qwen4DeviceActivation input) override { draft_.capture(layer,position,input); }
};
struct F023c2Logits {
    std::vector<float> full;
    std::optional<uint64_t> best;
    bool empty() const { return full.empty() && !best; }
    // Diagnostic consumers must not silently mistake a compact result for logits.
    operator std::vector<float>() const {
        if (full.empty()) throw std::logic_error("full Qwen4 logits were not requested");
        return full;
    }
};
struct F023c2TargetProjector {
    sm120::Qwen4Head& head;
    sm120::Qwen4CudaHead& left;
    sm120::Qwen4CudaHead& right;
    sm120::Qwen4CudaHead& owner;
    sm120::Qwen4CudaHead& peer;
    size_t& resident_batches;
    bool enabled;
    F023c2Logits operator()(const std::vector<float>& residual) const {
        auto x=head.collapse(residual); auto a=left.project(x), b=right.project(x);
        a.insert(a.end(),b.begin(),b.end()); return {std::move(a),std::nullopt};
    }
#ifdef SM120_F019C_DEVICE_CHAIN
    bool resident_enabled() const { return enabled; }
    std::vector<F023c2Logits> resident_batch(sm120::Qwen4DeviceActivation view, size_t count) const {
        auto values=owner.evaluate_resident_batch(view,count,peer,true);
        std::vector<F023c2Logits> result; result.reserve(values.size());
        for (auto& value : values) {
            if (!value.best) throw std::logic_error("missing Qwen4 head candidate");
            result.push_back({{},value.best->id});
        }
        ++resident_batches;
        return result;
    }
#endif
};
static int run_f023c_dflash2(int argc,char** argv, bool tree_mode=false) {
    if(argc<7) throw std::invalid_argument("generate-f023c-dflash2 requires TARGET BASALT CONFIG COUNT TOKEN_ID...");
    const size_t count=natural(argv[5]); if(!count) throw std::invalid_argument("DFlash2 generation count must be positive");
    std::vector<uint64_t> input; for(int i=6;i<argc;++i) input.push_back(natural(argv[i]));
    sm120::Qwen4Weights pack(argv[2],sm120::Qwen4Weights::Tensor::embedding);
    const size_t depth=pack.configuration().at("num_hidden_layers").integer();
    const size_t maximum=pack.configuration().at("max_position_embeddings").integer();
    if(input.size()>maximum || count>maximum-input.size()) throw std::out_of_range("DFlash2 request exceeds model context");
    auto config=sm120::detail::parse(sm120::detail::read_text(argv[4]));
    auto dc=sm120::speculative::DFlash2Config::read_qwen4(config,pack.hidden_size(),pack.vocab_size(),depth);
    sm120::Model weights(argv[3],45359300608ULL,790326352ULL,config);
    std::array<std::vector<size_t>,2> placement; for(size_t i=0;i<depth;++i) placement[i%2].push_back(i);
    sm120::Qwen4CudaExperts rank0(pack,0,placement[0],true),rank1(pack,1,placement[1],true);
    sm120::Qwen4CpuGraph graph(pack,depth,&rank0,&rank1,true,true,true,true);
    graph.use_cuda_recurrence_tp2(true); graph.use_cuda_hc_tp2(true); graph.use_cuda_device_route(true,true);
    graph.use_cuda_residuals(); graph.use_cuda_gdn_device(); graph.use_cuda_qsa_tp2(input.size()+count+8,true);
    sm120::Qwen4Head head(pack); sm120::Qwen4TokenPolicy policy(pack); const size_t rows=head.projection().rows;
    sm120::Qwen4CudaHead left(head,0,0,rows/2),right(head,1,rows/2,rows-rows/2);
    sm120::Qwen4CudaDflash2 draft(pack,weights,dc,left,right,input.size()+count+8,0);
    F023cTap tap(draft);graph.set_attention_tap(&tap);
    const bool resident_head=std::getenv("SM120_F023C2_RESIDENT_HEAD") != nullptr;
    if (tree_mode && std::getenv("SM120_F023D9D_RESIDENT_HEAD") && !resident_head)
        throw std::logic_error("F023D9D requires SM120_F023C2_RESIDENT_HEAD");
#ifndef SM120_F019C_DEVICE_CHAIN
    if (resident_head) throw std::logic_error("F023C2 requires the resident multi-token chain");
#endif
    auto& head_owner=(depth-1)%2 ? right : left;
    auto& head_peer=(depth-1)%2 ? left : right;
    size_t resident_batches=0;
    if (resident_head) {
        left.set_public_ids(policy.public_ids); right.set_public_ids(policy.public_ids);
        head_owner.enable_resident(head_peer);
    }
    F023c2TargetProjector project{head,left,right,head_owner,head_peer,resident_batches,resident_head};
    auto greedy=[&](const F023c2Logits& logits){return logits.best ? *logits.best : uint64_t(policy.greedy(logits.full));};
    auto stop=[&](uint64_t id){return std::ranges::find(policy.stop_ids,id)!=policy.stop_ids.end();};
    size_t warmup_cycles=0;
    if (std::getenv("SM120_F023C3_WARMUP")) {
#ifdef SM120_F023C3_BENCH
        auto root=graph.checkpoint();
        const auto warm=sm120::qwen4_generate_dflash2(graph,draft,input,std::min<size_t>(count,8),project,greedy,stop);
        warmup_cycles=warm.cycles;
        graph.restore_benchmark_prefix(root);
        draft.rewind(0);
        resident_batches=0;
#else
        throw std::logic_error("F023C3 warmup requires the benchmark build");
#endif
    }
#ifdef SM120_F023D5_TREE
    if (tree_mode) {
        struct TreeHead {
            F023c2TargetProjector& projector;
            sm120::Qwen4TokenPolicy& policy;
            F023c2Logits forward(const std::vector<float>& input) { return projector(input); }
            F023c2Logits from_full(const std::vector<float>& input) { return {input,std::nullopt}; }
            F023c2Logits from_prediction(uint64_t id) { return {{},id}; }
            uint64_t greedy_full(const std::vector<float>& input) { return uint64_t(policy.greedy(input)); }
#ifdef SM120_F019C_DEVICE_CHAIN
            bool resident_tree_enabled() const { return projector.enabled && std::getenv("SM120_F023D9D_RESIDENT_HEAD"); }
            auto resident_tree_batch(sm120::Qwen4DeviceActivation input, size_t count, bool diagnostic) {
                auto result=projector.owner.evaluate_resident_batch(input,count,projector.peer,!diagnostic);
                ++projector.resident_batches;
                return result;
            }
            F023c2Logits resident_single(sm120::Qwen4DeviceActivation input) {
                auto result=projector.owner.evaluate_resident_batch(input,1,projector.peer,true);
                if (result.size()!=1 || !result.front().best) throw std::runtime_error("missing resident head prediction");
                return {{},result.front().best->id};
            }
#endif
        } tree_head{project,policy};
        auto choose=[&](const F023c2Logits& row){return row.best ? *row.best : uint64_t(policy.greedy(row.full));};
        auto result=sm120::qwen4_generate_ddtree(graph,draft,input,count,tree_head,choose,stop);
        std::cout << "{\"backend\":\"f023d8b-experimental-ddtree\",\"token_ids\":";array(input);
        std::cout << ",\"generated_ids\":";array(result.ids);
        std::cout << ",\"cycles\":" << result.cycles << ",\"proposed\":" << result.proposed
                  << ",\"accepted\":" << result.accepted << ",\"nonlinear_cycles\":" << result.nonlinear_cycles << ",\"emitted_in_cycles\":" << result.emitted_in_cycles
#ifdef SM120_F019C_DEVICE_CHAIN
                  << ",\"resident_tree_head\":" << (tree_head.resident_tree_enabled() ? "true" : "false")
                  << ",\"resident_head_batches\":" << resident_batches
#endif
                  << ",\"draft_ms\":" << result.draft_ms << ",\"tree_ms\":" << result.tree_ms << ",\"forward_ms\":" << result.forward_ms
                  << ",\"commit_ms\":" << result.commit_ms << ",\"maintenance_ms\":" << result.maintenance_ms
                  << ",\"decode_ms\":" << result.decode_ms << "}\n";
        return 0;
    }
#else
    if (tree_mode) throw std::logic_error("DDTree requires SM120_F023D5_TREE");
#endif
    const auto draft_before=draft.traffic();
    auto out=sm120::qwen4_generate_dflash2(graph,draft,input,count,project,greedy,stop);
    const auto draft_after=draft.traffic();
    if (resident_head && resident_batches != out.cycles)
        throw std::runtime_error("F023C2 resident verification head fell back to the host");
    std::cout << "{\"backend\":\"f023c-experimental-dflash2\",\"token_ids\":";array(input);
    std::cout << ",\"generated_ids\":";array(out.ids);
    std::cout << ",\"cycles\":" << out.cycles << ",\"proposed\":" << out.proposed << ",\"accepted\":" << out.accepted
              << ",\"direct_restores\":" << out.direct_restores << ",\"replay_rollbacks\":" << out.replay_rollbacks
              << ",\"prefill_ms\":" << out.prefill_ms << ",\"draft_ms\":" << out.draft_ms
              << ",\"verify_ms\":" << out.verification_ms << ",\"transaction_ms\":" << out.transaction_ms
              << ",\"maintenance_ms\":" << out.maintenance_ms << ",\"decode_ms\":" << out.decode_ms
              << ",\"resident_head_batches\":" << resident_batches << ",\"warmup_cycles\":" << warmup_cycles
              << ",\"draft_head_batches\":" << draft_after.draft_head_batches-draft_before.draft_head_batches
              << ",\"draft_head_hidden_d2h\":" << draft_after.head_hidden_d2h-draft_before.head_hidden_d2h
              << ",\"draft_head_logits_h2d\":" << draft_after.head_logits_h2d-draft_before.head_logits_h2d << "}\n";
    return 0;
}
#endif

int main(int argc, char** argv) try {
    using Weights = sm120::Qwen4Weights;
    const std::string_view operation = argc > 1 ? argv[1] : "";
#ifdef SM120_QWEN4_CUDA
    if (operation == "generate-f023d8b-ddtree") return run_f023c_dflash2(argc, argv, true);
    if (operation == "generate-f023c-dflash2") return run_f023c_dflash2(argc, argv);
    if (operation == "generate-f022-mtp") return run_f022_mtp(argc, argv);
    if (operation == "generate-f022b-mtp") return run_f022_mtp(argc, argv, true);
#endif
    if (operation == "trace-m13")
        return trace_m13(argc, argv);
#if defined(SM120_QWEN4_CUDA) && defined(SM120_F011_RESIDUAL_TRACE)
    if (operation == "trace-f011-residual")
        return run_graph(operation, argc, argv);
#endif
    if (operation == "generate" || operation == "generate-gpu-head" || operation == "generate-dual-head" ||
        operation == "generate-dual-gdn" || operation == "generate-dual-ops" ||
        operation == "generate-m12-resident" || operation == "generate-m12-hc" ||
        operation == "generate-m12-dense" || operation == "generate-m12-qsa" ||
        operation == "generate-m12-shared" || operation == "generate-m12-routed" ||
        operation == "generate-m12-greedy" || operation == "generate-m12-router" ||
        operation == "generate-m12-fast" || operation == "generate-m12-ple" ||
        operation == "generate-m13-device-route" || operation == "generate-m13-route-graph" ||
        operation == "generate-m13-grouped" || operation == "generate-m13-w4a4" ||
        operation == "generate-f011-qsa-tp2" || operation == "generate-f009-head" || operation == "generate-f015-layer" ||
        operation == "generate-f007-device" || operation == "generate-f006-device" ||
        operation == "generate-f006-aligned" || operation == "generate-f001-nograph" ||
        operation == "generate-m13-residual" || operation == "generate-m13-residual-w4a4" ||
        (operation.starts_with("generate-m13-") && m13_ablation(operation.substr(13))) ||
        operation == "forward" || operation == "graph-probe" || operation == "graph-trace")
        return run_graph(operation, argc, argv);
    if (operation == "tokenizer-json" && argc == 3) {
        Weights pack(argv[2], Weights::Tensor::embedding);
        std::cout << pack.text_resource("tokenizer.json");
        return 0;
    }
    const bool full_block = operation == "block-forward";
    if (argc < 4 || (operation != "embed" && operation != "router-probe" &&
                     operation != "block-probe" && !full_block) ||
        (operation == "router-probe" && argc != 4))
        throw std::runtime_error(
            "Usage: sm120-qwen4 generate PACK.ninfer NEW_TOKENS TOKEN_ID [TOKEN_ID ...]\n"
            "       sm120-qwen4-cuda generate-f011-qsa-tp2 PACK.ninfer NEW_TOKENS [--prefill-chunk SIZE] TOKEN_ID [TOKEN_ID ...]\n"
            "       sm120-qwen4 forward PACK.ninfer TOKEN_ID [TOKEN_ID ...]\n"
            "       sm120-qwen4 trace-m13 PACK.ninfer MODE FIRST_POSITION TOKEN_ID [TOKEN_ID ...]\n"
#if defined(SM120_QWEN4_CUDA) && defined(SM120_F011_RESIDUAL_TRACE)
            "       sm120-qwen4-cuda trace-f011-residual PACK.ninfer 0 TOKEN_ID [TOKEN_ID ...]\n"
#endif
            "       sm120-qwen4 graph-probe PACK.ninfer DEPTH TOKEN_ID [TOKEN_ID ...]\n"
            "       sm120-qwen4 tokenizer-json PACK.ninfer\n"
            "       sm120-qwen4 embed PACK.ninfer TOKEN_ID [TOKEN_ID ...]\n"
            "       sm120-qwen4 router-probe PACK.ninfer BASIS_INDEX\n"
            "       sm120-qwen4 block-probe PACK.ninfer TOKEN_ID [TOKEN_ID ...]\n"
            "       sm120-qwen4 block-forward PACK.ninfer TOKEN_ID [TOKEN_ID ...]");

    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    if (operation == "router-probe") {
        const auto index = natural(argv[3]);
        Weights weights(argv[2], Weights::Tensor::router);
        const auto logits = weights.router_basis_logits(index);
        std::cout << "{\"input\":{\"kind\":\"synthetic_basis_vector\",\"index\":" << index
                  << "},\"hidden_size\":" << weights.hidden_size() << ",\"logits\":";
        array(logits);
        std::cout << "}\n";
        return 0;
    }

    std::vector<uint64_t> ids;
    for (int index = 3; index < argc; ++index)
        ids.push_back(natural(argv[index]));
    Weights weights(argv[2], Weights::Tensor::embedding);
    for (const auto id : ids) {
        if (id >= weights.vocab_size())
            throw std::runtime_error("token ID outside Qwen4 vocabulary");
    }

    if (operation == "block-probe" || full_block) {
        sm120::Qwen4FirstBlock block(weights);
        std::optional<sm120::Qwen4Experts> experts;
        if (full_block)
            experts.emplace(weights);
        std::cout << "{\"token_ids\":";
        array(ids);
        std::cout << ",\"tokens\":[";
        for (size_t index = 0; index < ids.size(); ++index) {
            if (index)
                std::cout << ',';
            const auto trace = block.step(ids[index]);
            if (experts) {
                const auto moe = experts->forward(trace.ffn_input);
                auto residual = trace.attention_residual;
                block.combine(residual, trace.ffn_inject, moe.output);
                block_trace(trace, &moe, residual);
            } else {
                block_trace(trace);
            }
        }
        std::cout << "]}\n";
        return 0;
    }

    std::cout << "{\"hidden_size\":" << weights.hidden_size() << ",\"token_ids\":";
    array(ids);
    std::cout << ",\"embeddings\":[";
    for (size_t index = 0; index < ids.size(); ++index) {
        if (index)
            std::cout << ',';
        array(weights.embedding_row(ids[index]));
    }
    std::cout << "]}\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "sm120-qwen4: " << error.what() << '\n';
    return 1;
}
