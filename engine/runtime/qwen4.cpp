#include "qwen4_inference.hpp"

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

template<class T>
static void array(const std::vector<T>& values) {
    std::cout << '[';
    for (size_t index = 0; index < values.size(); ++index)
        std::cout << (index ? "," : "") << values[index];
    std::cout << ']';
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
    const bool detailed = operation == "graph-trace";
    const bool probe = operation == "graph-probe" || detailed;
    const bool ple = operation == "generate-m12-ple";
    const bool fast_hc = operation == "generate-m12-fast" || ple;
    const bool router = operation == "generate-m12-router" || fast_hc;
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
        throw std::invalid_argument("use sm120-qwen4-cuda for generate-gpu-head");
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
        const auto result = sm120::qwen4_generate(pack, ids, parameter,
            {.head_device = device, .recurrence = recurrence, .experts = gpu_experts,
             .resident = resident, .hc = hc, .dense = dense, .qsa = qsa, .shared = shared, .routed = routed, .greedy = greedy, .router = router, .fast_hc = fast_hc, .ple = ple,
             .prefill_chunk = prefill_chunk});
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

int main(int argc, char** argv) try {
    using Weights = sm120::Qwen4Weights;
    const std::string_view operation = argc > 1 ? argv[1] : "";
    if (operation == "generate" || operation == "generate-gpu-head" || operation == "generate-dual-head" ||
        operation == "generate-dual-gdn" || operation == "generate-dual-ops" ||
        operation == "generate-m12-resident" || operation == "generate-m12-hc" ||
        operation == "generate-m12-dense" || operation == "generate-m12-qsa" ||
        operation == "generate-m12-shared" || operation == "generate-m12-routed" ||
        operation == "generate-m12-greedy" || operation == "generate-m12-router" ||
        operation == "generate-m12-fast" || operation == "generate-m12-ple" ||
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
            "       sm120-qwen4 forward PACK.ninfer TOKEN_ID [TOKEN_ID ...]\n"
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
