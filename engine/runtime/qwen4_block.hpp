#pragma once

#include "../model_formats/qwen4_weights.hpp"

#include <charconv>
#include <numeric>

namespace sm120 {

struct Qwen4BlockTrace {
    std::vector<float> embedding;
    std::vector<float> attention_input;
    std::vector<float> attention_inject;
    std::vector<float> gdn_qkv;
    std::vector<float> gdn_convolution;
    std::vector<float> gdn_decay;
    std::vector<float> gdn_beta;
    std::vector<float> gdn_z;
    std::vector<float> gdn_recurrent;
    double gdn_state_l2 = 0;
    std::vector<float> gdn_gated;
    std::vector<float> gdn_output;
    std::vector<float> attention_residual;
    std::vector<float> ffn_input;
    std::vector<float> ffn_inject;
};

// Sequential reference for layer zero of the Q8 Feyd89 text pack. The object represents
// one sequence. Construct a new object for a new sequence so both GDN histories start empty.
class Qwen4FirstBlock {
    struct HcWeights {
        std::vector<float> norm, down, up, inject;
    };

    Qwen4Weights& pack_;
    size_t hidden_, streams_, rank_, key_heads_, value_heads_, dk_, dv_, taps_;
    size_t key_width_, value_width_, conv_width_;
    float epsilon_;
    HcWeights attention_, ffn_;
    std::vector<float> query_, key_, value_, z_, a_, b_, a_log_, dt_bias_, convolution_, norm_, output_;
    std::vector<float> conv_history_, state_;

    static size_t dimension(const detail::Json& config, const char* name, size_t limit) {
        const size_t value = config.at(name).integer();
        if (!value || value > limit)
            throw std::runtime_error(std::string("unsupported Qwen4 geometry: ") + name);
        return value;
    }

    static float epsilon(const detail::Json& config) {
        const auto& value = config.at("rms_norm_eps");
        float out = 0;
        const auto* end = value.text.data() + value.text.size();
        const auto [parsed, error] = std::from_chars(value.text.data(), end, out);
        if (value.type != detail::Json::number || error != std::errc{} || parsed != end ||
            !std::isfinite(out) || out <= 0)
            throw std::runtime_error("invalid Qwen4 RMS epsilon");
        return out;
    }

    static float bf16(float value) {
        const uint32_t bits = std::bit_cast<uint32_t>(value);
        return std::bit_cast<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
    }

    static float sigmoid(float value) {
        return 1.0f / (1.0f + std::exp(-value));
    }

    static float silu(float value) {
        return value * sigmoid(value);
    }

    static float dot(std::span<const float> a, std::span<const float> b) {
        return std::inner_product(a.begin(), a.end(), b.begin(), 0.0f);
    }

    static std::vector<float> project(std::span<const float> weights, std::span<const float> input) {
        std::vector<float> result(weights.size() / input.size());
        for (size_t row = 0; row < result.size(); ++row)
            result[row] = bf16(dot(weights.subspan(row * input.size(), input.size()), input));
        return result;
    }

    HcWeights load_hc(const std::string& base) {
        const size_t width = hidden_ * streams_;
        return {pack_.dense(base + "norm", std::array{width}, "bf16"),
                pack_.q8_rows(base + "down", rank_, width),
                pack_.q8_rows(base + "up", width, rank_),
                pack_.q8_rows(base + "inject", streams_, width)};
    }

    void mix(const HcWeights& weights, std::span<const float> wide, std::vector<float>& mixed,
             std::vector<float>& inject) const {
        std::vector<float> normalized(wide.size());
        for (size_t stream = 0; stream < streams_; ++stream) {
            const size_t start = stream * hidden_;
            const auto part = wide.subspan(start, hidden_);
            const float rms = 1.0f / std::sqrt(dot(part, part) / hidden_ + epsilon_);
            for (size_t h = 0; h < hidden_; ++h)
                normalized[start + h] = bf16(part[h] * rms * (1.0f + weights.norm[start + h]));
        }
        auto low_rank = project(weights.down, normalized);
        for (float& activation : low_rank)
            activation = bf16(silu(activation / streams_));
        const auto up = project(weights.up, low_rank);
        inject = project(weights.inject, normalized);
        for (float& gate : inject)
            gate = 2.0f * sigmoid(gate / streams_);
        mixed.resize(hidden_);
        for (size_t h = 0; h < hidden_; ++h) {
            float collapsed = 0;
            for (size_t stream = 0; stream < streams_; ++stream) {
                const size_t i = stream * hidden_ + h;
                collapsed += sigmoid(up[i]) * normalized[i];
            }
            mixed[h] = bf16(collapsed / streams_);
        }
    }

    void convolve(std::span<const float> qkv, std::vector<float>& activated) {
        activated.resize(conv_width_);
        for (size_t channel = 0; channel < conv_width_; ++channel) {
            float total = 0;
            for (size_t tap = 0; tap + 1 < taps_; ++tap)
                total += convolution_[tap * conv_width_ + channel] *
                         conv_history_[tap * conv_width_ + channel];
            total += convolution_[(taps_ - 1) * conv_width_ + channel] * qkv[channel];
            activated[channel] = bf16(silu(total));
        }
        if (taps_ > 1) {
            std::copy(conv_history_.begin() + conv_width_, conv_history_.end(), conv_history_.begin());
            std::copy(qkv.begin(), qkv.end(), conv_history_.end() - conv_width_);
        }
    }

    void recurrent(Qwen4BlockTrace& trace) {
        const auto conv = std::span(trace.gdn_convolution);
        std::vector<float> q(conv.begin(), conv.begin() + key_width_);
        std::vector<float> k(conv.begin() + key_width_, conv.begin() + 2 * key_width_);
        for (auto* values : {&q, &k}) {
            for (size_t head = 0; head < key_heads_; ++head) {
                auto chunk = std::span(*values).subspan(head * dk_, dk_);
                const float inv = 1.0f / std::sqrt(dot(chunk, chunk) + 1e-6f);
                for (auto& x : chunk)
                    x *= inv;
            }
        }
        const auto v = conv.last(value_width_);
        const float scale = 1.0f / std::sqrt(static_cast<float>(dk_));
        trace.gdn_recurrent.resize(value_width_);
        double state_squared = 0;
        for (size_t head = 0; head < value_heads_; ++head) {
            const size_t key_head = head / (value_heads_ / key_heads_);
            const auto qh = std::span(q).subspan(key_head * dk_, dk_);
            const auto kh = std::span(k).subspan(key_head * dk_, dk_);
            const float alpha = std::exp(trace.gdn_decay[head]);
            for (size_t d = 0; d < dv_; ++d) {
                const size_t row = head * dv_ + d;
                auto matrix_row = std::span(state_).subspan(row * dk_, dk_);
                const float delta = trace.gdn_beta[head] * (v[row] - alpha * dot(matrix_row, kh));
                for (size_t col = 0; col < dk_; ++col) {
                    const float update = alpha * matrix_row[col] + delta * kh[col];
                    matrix_row[col] = update;
                    state_squared += static_cast<double>(update) * update;
                }
                trace.gdn_recurrent[row] = bf16(scale * dot(matrix_row, qh));
            }
        }
        trace.gdn_state_l2 = std::sqrt(state_squared);
    }

    void gdn(Qwen4BlockTrace& trace) {
        trace.gdn_decay = project(a_, trace.attention_input);
        trace.gdn_beta = project(b_, trace.attention_input);
        for (size_t head = 0; head < value_heads_; ++head) {
            const float control = trace.gdn_decay[head] + dt_bias_[head];
            const float softplus = std::max(control, 0.0f) + std::log1p(std::exp(-std::abs(control)));
            trace.gdn_decay[head] = -std::exp(a_log_[head]) * softplus;
            trace.gdn_beta[head] = sigmoid(trace.gdn_beta[head]);
        }
        trace.gdn_qkv.reserve(conv_width_);
        for (const auto* weights : {&query_, &key_, &value_}) {
            const auto part = project(*weights, trace.attention_input);
            trace.gdn_qkv.insert(trace.gdn_qkv.end(), part.begin(), part.end());
        }
        trace.gdn_z = project(z_, trace.attention_input);
        convolve(trace.gdn_qkv, trace.gdn_convolution);
        recurrent(trace);
        trace.gdn_gated.resize(value_width_);
        for (size_t head = 0; head < value_heads_; ++head) {
            const size_t start = head * dv_;
            const auto values = std::span(trace.gdn_recurrent).subspan(start, dv_);
            const float rms = 1.0f / std::sqrt(dot(values, values) / dv_ + epsilon_);
            for (size_t d = 0; d < dv_; ++d) {
                const size_t i = start + d;
                trace.gdn_gated[i] = bf16(values[d] * rms * norm_[d] * sigmoid(trace.gdn_z[i]));
            }
        }
        trace.gdn_output = project(output_, trace.gdn_gated);
    }

public:
    explicit Qwen4FirstBlock(Qwen4Weights& pack)
        : pack_(pack), hidden_(pack.hidden_size()) {
        const auto& config = pack.configuration();
        const auto& layers = config.at("layer_types");
        if (layers.type != detail::Json::array || layers.list.empty() ||
            layers.list.front().str() != "linear_attention" || config.at("output_gate_type").str() != "sigmoid")
            throw std::runtime_error("expected a sigmoid GDN first block");
        const auto ple = config.fields.find("ple_layer_ids");
        if (ple != config.fields.end()) {
            if (ple->second.type != detail::Json::array)
                throw std::runtime_error("invalid Qwen4 PLE layer configuration");
            for (const auto& layer : ple->second.list) {
                if (layer.integer() <= 1)
                    throw std::runtime_error("Qwen4 first block requires PLE");
            }
        }
        streams_ = dimension(config, "hc_count", 4);
        rank_ = dimension(config, "hc_lowrank", 1024);
        key_heads_ = dimension(config, "linear_num_key_heads", 64);
        value_heads_ = dimension(config, "linear_num_value_heads", 64);
        dk_ = dimension(config, "linear_key_head_dim", 256);
        dv_ = dimension(config, "linear_value_head_dim", 256);
        taps_ = dimension(config, "linear_conv_kernel_dim", 32);
        if (streams_ != 4 || value_heads_ % key_heads_)
            throw std::runtime_error("unsupported Qwen4 first block geometry");
        epsilon_ = epsilon(config);
        key_width_ = dk_ * key_heads_;
        value_width_ = dv_ * value_heads_;
        conv_width_ = 2 * key_width_ + value_width_;
        attention_ = load_hc("text/layers/0/attn_hc/");
        ffn_ = load_hc("text/layers/0/ffn_hc/");
        const std::string gdn = "text/layers/0/gdn/";
        query_ = pack.q8_rows(gdn + "query", key_width_, hidden_);
        key_ = pack.q8_rows(gdn + "key", key_width_, hidden_);
        value_ = pack.q8_rows(gdn + "value", value_width_, hidden_);
        z_ = pack.q8_rows(gdn + "z", value_width_, hidden_);
        a_ = pack.q8_rows(gdn + "a_projection", value_heads_, hidden_);
        b_ = pack.q8_rows(gdn + "b_projection", value_heads_, hidden_);
        a_log_ = pack.dense(gdn + "a_log", std::array{value_heads_}, "fp32");
        dt_bias_ = pack.dense(gdn + "dt_bias", std::array{value_heads_}, "fp32");
        convolution_ = pack.dense(gdn + "convolution", std::array{taps_, conv_width_}, "bf16");
        norm_ = pack.dense(gdn + "norm", std::array{dv_}, "bf16");
        output_ = pack.q8_rows(gdn + "output", hidden_, value_width_);
        conv_history_.resize((taps_ - 1) * conv_width_);
        state_.resize(value_width_ * dk_);
    }

    // The returned spans are valid while this first-block instance remains alive.
    std::vector<std::span<std::byte>> transaction_state() {
        return {std::as_writable_bytes(std::span(state_)),
                std::as_writable_bytes(std::span(conv_history_))};
    }

    // Commit the output of either sublayer to each stream using its own injection gate.
    void combine(std::span<float> residual, std::span<const float> injection,
                 std::span<const float> output) const {
        if (residual.size() != streams_ * hidden_ || injection.size() != streams_ || output.size() != hidden_)
            throw std::runtime_error("invalid Qwen4 residual geometry");
        for (size_t stream = 0; stream < streams_; ++stream) {
            for (size_t h = 0; h < hidden_; ++h) {
                const size_t i = stream * hidden_ + h;
                residual[i] = bf16(residual[i] + injection[stream] * output[h]);
            }
        }
    }

    Qwen4BlockTrace step(uint64_t token) {
        Qwen4BlockTrace trace;
        trace.embedding = pack_.embedding_row(token);
        for (auto& x : trace.embedding)
            x = bf16(x);
        trace.attention_residual.reserve(hidden_ * streams_);
        for (size_t stream = 0; stream < streams_; ++stream)
            trace.attention_residual.insert(trace.attention_residual.end(),
                                            trace.embedding.begin(), trace.embedding.end());
        mix(attention_, trace.attention_residual, trace.attention_input, trace.attention_inject);
        gdn(trace);
        combine(trace.attention_residual, trace.attention_inject, trace.gdn_output);
        mix(ffn_, trace.attention_residual, trace.ffn_input, trace.ffn_inject);
        return trace;
    }
};

} // namespace sm120
