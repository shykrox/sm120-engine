#pragma once

#include "../model_formats/model.hpp"

namespace sm120::speculative {

struct DFlash2Config {
    std::size_t hidden, intermediate, heads, kv_heads, dim, layers, vocab;
    std::size_t block_size, mask_token, group, taps, rank, top_k, window;
    float epsilon, theta;
    std::vector<std::size_t> boundaries;
    bool causal = false;
    bool qwen4 = false;
    size_t conditioning_batch = 64;

    static DFlash2Config read(const detail::Json& json, std::size_t target_hidden,
                              std::size_t target_vocab, std::size_t target_layers) {
        const auto flag = [](const detail::Json& value, bool expected) {
            return value.type == detail::Json::boolean && value.text == (expected ? "true" : "false");
        };
        const auto number = [](const detail::Json& value) {
            if (value.type != detail::Json::number) throw std::runtime_error("Expected a DFlash2 number");
            const float result = std::stof(value.text);
            if (!std::isfinite(result) || result <= 0) throw std::runtime_error("Invalid DFlash2 number");
            return result;
        };
        const auto& architecture = json.at("architectures");
        const auto& transformer = json.at("transformer_layer_config");
        const auto& rope = transformer.at("rope_parameters");
        if (architecture.type != detail::Json::array || architecture.list.size() != 1 ||
            architecture.list.front().str() != "DFlash2DraftModel" ||
            json.at("speculators_model_type").str() != "dflash2" || json.at("dtype").str() != "bfloat16" ||
            transformer.at("model_type").str() != "qwen3" || transformer.at("hidden_act").str() != "silu" ||
            !flag(transformer.at("attention_bias"), false) || !flag(json.at("sliding_window_non_causal"), true) ||
            !flag(json.at("sample_from_anchor"), false) || rope.at("rope_type").str() != "default")
            throw std::runtime_error("Unsupported DFlash2 draft architecture");
        DFlash2Config conf{
            transformer.at("hidden_size").integer(), transformer.at("intermediate_size").integer(),
            transformer.at("num_attention_heads").integer(), transformer.at("num_key_value_heads").integer(),
            transformer.at("head_dim").integer(), transformer.at("num_hidden_layers").integer(),
            json.at("draft_vocab_size").integer(), json.at("block_size").integer(),
            json.at("mask_token_id").integer(), json.at("conv_group_size").integer(),
            json.at("conv_kernel_size").integer(), json.at("selector_rank").integer(),
            json.at("selector_top_k").integer(), transformer.at("sliding_window").integer(),
            number(transformer.at("rms_norm_eps")), number(rope.at("rope_theta")), {}};
        const auto& layer_types = transformer.at("layer_types");
        if (layer_types.type != detail::Json::array || layer_types.list.size() != conf.layers ||
            !std::all_of(layer_types.list.begin(), layer_types.list.end(), [](const auto& layer) {
                return layer.str() == "sliding_attention";
            })) throw std::runtime_error("DFlash2 requires sliding attention in every draft layer");
        const auto& capture = json.at("aux_hidden_state_layer_ids");
        if (capture.type != detail::Json::array || capture.list.empty())
            throw std::runtime_error("DFlash2 requires explicit capture boundaries");
        for (const auto& boundary : capture.list) {
            const std::size_t index = boundary.integer();
            if (index == 0 || index > target_layers ||
                (!conf.boundaries.empty() && index <= conf.boundaries.back()))
                throw std::runtime_error("Invalid DFlash2 capture boundary");
            conf.boundaries.push_back(index);
        }
        if (conf.hidden != target_hidden || conf.vocab != target_vocab || !conf.hidden || !conf.intermediate ||
            !conf.layers || !conf.heads || !conf.kv_heads || !conf.dim || conf.dim % 2 || conf.dim > 256 ||
            conf.heads % conf.kv_heads || conf.heads > conf.hidden / conf.dim ||
            conf.heads * conf.dim != conf.hidden || conf.block_size < 2 || conf.block_size > 16 ||
            conf.mask_token >= conf.vocab || conf.vocab > std::size_t(std::numeric_limits<int>::max()) ||
            !conf.group || conf.hidden % conf.group || !conf.taps || conf.taps > conf.block_size ||
            !conf.rank || !conf.top_k || conf.top_k > 32 || conf.top_k > conf.vocab ||
            conf.window < conf.block_size || conf.window > 65536)
            throw std::runtime_error("Unsupported DFlash2 dimensions");
        return conf;
    }

    // RadixArk Qwen4's public SGLang configuration uses a distinct schema.
    static DFlash2Config read_qwen4(const detail::Json& json, std::size_t target_hidden,
                                    std::size_t target_vocab, std::size_t target_layers) {
        auto adapted = json;
        const auto& d = json.at("dflash_config");
        adapted.fields["transformer_layer_config"] = json;
        adapted.fields["speculators_model_type"] = detail::parse("\"dflash2\"");
        // Adapt the shared parser's non-causal schema, then restore the
        // Qwen4 source's explicit causal flag below.
        adapted.fields["sliding_window_non_causal"] = detail::parse("true");
        adapted.fields["sample_from_anchor"] = detail::parse("false");
        for (const char* key : {"block_size", "mask_token_id", "conv_group_size", "conv_kernel_size", "selector_rank", "selector_top_k"})
            adapted.fields[key] = d.at(key);
        auto boundaries = d.at("target_layer_ids");
        if (boundaries.type != detail::Json::array) throw std::runtime_error("invalid Qwen4 DFlash2 taps");
        for (auto& boundary : boundaries.list) {
            const auto index = boundary.integer();
            if (index >= target_layers) throw std::runtime_error("Qwen4 DFlash2 tap out of range");
            boundary.text = std::to_string(index + 1);
        }
        adapted.fields["aux_hidden_state_layer_ids"] = std::move(boundaries);
        auto result = read(adapted, target_hidden, target_vocab, target_layers);
        const auto& causal = json.at("is_causal");
        if (causal.type != detail::Json::boolean) throw std::runtime_error("invalid Qwen4 DFlash2 causal flag");
        result.causal = causal.text == "true";
        result.qwen4 = true;
        // Make the BF16 draft KV independent of speculative commit segmentation.
        result.conditioning_batch = 1;
        return result;
    }

    // Positions before the first block query that can participate in sliding attention.
    std::size_t prefix_start(std::size_t position) const { return window_start(position, 0); }

    std::size_t window_start(std::size_t position, std::size_t slot) const {
        return position + slot < window ? 0 : position + slot - window + 1;
    }
};

} // namespace sm120::speculative
