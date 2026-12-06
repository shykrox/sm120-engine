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
    const bool probe = operation == "graph-probe";
    const bool generate = operation == "generate";
    const int first = probe || generate ? 4 : 3;
    if (argc <= first)
        throw std::invalid_argument("provide at least one Qwen4 input token ID");
    const auto parameter = first == 4 ? natural(argv[3]) : 0;
    std::vector<uint64_t> ids;
    for (int i = first; i < argc; ++i)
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
    } else {
        const auto result = sm120::qwen4_generate(pack, ids, parameter);
        std::cout << "{\"backend\":\"cpu\",\"layers_executed\":"
                  << pack.configuration().at("num_hidden_layers").integer() << ",\"token_ids\":";
        array(ids);
        std::cout << ",\"generated_ids\":";
        array(result.generated_ids);
        std::cout << ",\"load_ms\":" << result.load_ms << ",\"prefill_ms\":" << result.prefill_ms
                  << ",\"decode_ms\":";
        array(result.decode_ms);
        std::cout << ",\"last_logits\":";
        array(result.logits);
    }
    std::cout << "}\n";
    return 0;
}

int main(int argc, char** argv) try {
    using Weights = sm120::Qwen4Weights;
    const std::string_view operation = argc > 1 ? argv[1] : "";
    if (operation == "generate" || operation == "forward" || operation == "graph-probe")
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
