#pragma once

#include "runtime/qwen4_block.hpp"

namespace qwen4_boundary {

enum class HcArithmetic { native, double_sum, small_batch };

class HcReplay {
    struct MixWeights {
        std::vector<float> norm, down, up, inject;
    };

    size_t hidden_, streams_, rank_;
    float epsilon_;
    HcArithmetic arithmetic_;
    MixWeights attention_, ffn_;

    static float bf16(float value) {
        const auto bits = std::bit_cast<uint32_t>(value);
        return std::bit_cast<float>((bits + 0x7fffU + ((bits >> 16) & 1U)) & 0xffff0000U);
    }

    static float fp16(float value) { return static_cast<float>(static_cast<_Float16>(value)); }

    static float sigmoid(float value) { return 1.0F / (1.0F + std::exp(-value)); }

    float dot(std::span<const float> a, std::span<const float> b) const {
        if (arithmetic_ == HcArithmetic::double_sum) {
            double total = 0;
            for (size_t i = 0; i < a.size(); ++i)
                total += static_cast<double>(a[i]) * b[i];
            return static_cast<float>(total);
        }
        return std::inner_product(a.begin(), a.end(), b.begin(), 0.0F);
    }

    MixWeights load(sm120::Qwen4Weights& pack, const std::string& base) const {
        const auto width = hidden_ * streams_;
        return {pack.dense(base + "norm", std::array{width}, "bf16"),
                pack.q8_rows(base + "down", rank_, width),
                pack.q8_rows(base + "up", width, rank_),
                pack.q8_rows(base + "inject", streams_, width)};
    }

    std::vector<float> project(std::span<const float> weights, std::span<const float> input) const {
        std::vector<float> projected(weights.size() / input.size());
        for (size_t row = 0; row < projected.size(); ++row) {
            const float value = dot(weights.subspan(row * input.size(), input.size()), input);
            projected[row] = arithmetic_ == HcArithmetic::small_batch ? value : bf16(value);
        }
        return projected;
    }

    void mix(const MixWeights& weights, std::span<const float> residual,
             std::vector<float>& mixed, std::vector<float>& gate) const {
        const bool small_batch = arithmetic_ == HcArithmetic::small_batch;
        std::vector<float> normalized(residual.size()), down_input(residual.size());
        for (size_t stream = 0; stream < streams_; ++stream) {
            const size_t start = stream * hidden_;
            const auto part = residual.subspan(start, hidden_);
            const float inv = 1.0F / std::sqrt(dot(part, part) / hidden_ + epsilon_);
            for (size_t h = 0; h < hidden_; ++h) {
                const float value = part[h] * inv * (1.0F + weights.norm[start + h]);
                normalized[start + h] = small_batch ? value : bf16(value);
                down_input[start + h] = small_batch ? fp16(value) : normalized[start + h];
            }
        }
        auto low = project(weights.down, down_input);
        for (float& value : low) {
            const float scaled = value / streams_;
            const float active = scaled * sigmoid(scaled);
            value = small_batch ? fp16(active) : bf16(active);
        }
        const auto up = project(weights.up, low);
        gate = project(weights.inject, down_input);
        for (float& value : gate)
            value = 2.0F * sigmoid(value / streams_);
        mixed.resize(hidden_);
        for (size_t h = 0; h < hidden_; ++h) {
            float sum = 0;
            for (size_t stream = 0; stream < streams_; ++stream) {
                const size_t offset = stream * hidden_ + h;
                const float weight = sigmoid(up[offset]);
                sum = small_batch ? std::fma(weight, normalized[offset], sum) : sum + weight * normalized[offset];
            }
            mixed[h] = bf16(sum / streams_);
        }
    }

public:
    HcReplay(sm120::Qwen4Weights& pack, size_t layer, HcArithmetic arithmetic)
        : hidden_(pack.hidden_size()), streams_(pack.configuration().at("hc_count").integer()),
          rank_(pack.configuration().at("hc_lowrank").integer()),
          epsilon_(std::stof(pack.configuration().at("rms_norm_eps").text)), arithmetic_(arithmetic) {
        const std::string base = "text/layers/" + std::to_string(layer) + "/";
        attention_ = load(pack, base + "attn_hc/");
        ffn_ = load(pack, base + "ffn_hc/");
    }

    void combine(std::span<float> residual, std::span<const float> gate, std::span<const float> output) const {
        const bool small_batch = arithmetic_ == HcArithmetic::small_batch;
        for (size_t stream = 0; stream < streams_; ++stream) {
            for (size_t h = 0; h < hidden_; ++h) {
                const size_t offset = stream * hidden_ + h;
                const float previous = residual[offset];
                residual[offset] = bf16(small_batch ? std::fma(gate[stream], output[h], previous)
                                                    : previous + gate[stream] * output[h]);
            }
        }
    }

    template<class Attention>
    sm120::Qwen4BlockTrace step(std::vector<float> residual, Attention&& attention) const {
        sm120::Qwen4BlockTrace trace;
        trace.attention_residual = std::move(residual);
        mix(attention_, trace.attention_residual, trace.attention_input, trace.attention_inject);
        trace.gdn_output = attention(trace.attention_input);
        combine(trace.attention_residual, trace.attention_inject, trace.gdn_output);
        mix(ffn_, trace.attention_residual, trace.ffn_input, trace.ffn_inject);
        return trace;
    }
};

} // namespace qwen4_boundary
