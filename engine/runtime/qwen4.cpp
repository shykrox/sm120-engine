#include "qwen4_block.hpp"
#include "../moe/qwen4_experts.hpp"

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

int main(int argc, char** argv) try {
    using Weights = sm120::Qwen4Weights;
    const std::string_view operation = argc > 1 ? argv[1] : "";
    if (operation == "generate" || operation == "forward" || operation == "prefill" ||
        operation == "decode" || operation == "logits")
        throw std::runtime_error(
            "Qwen4 generation is unavailable. The layer-0 probes cover hyper-connections, GDN and MoE. "
            "The remaining blocks, QSA, PLE and output head are required.");
    const bool full_block = operation == "block-forward";
    if (argc < 4 || (operation != "embed" && operation != "router-probe" &&
                     operation != "block-probe" && !full_block) ||
        (operation == "router-probe" && argc != 4))
        throw std::runtime_error(
            "Usage: sm120-qwen4 embed PACK.ninfer TOKEN_ID [TOKEN_ID ...]\n"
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
