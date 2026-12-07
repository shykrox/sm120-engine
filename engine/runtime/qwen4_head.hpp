#pragma once

#include "../model_formats/qwen4_weights.hpp"

#include <charconv>
#include <numeric>

namespace sm120 {

// Single-token Feyd89 reference. Each float logit carries the head's BF16 output.
class Qwen4Head {
    static constexpr size_t streams = 4;
    static constexpr size_t group_width = 64;

    size_t hidden_, vocab_, rank_, groups_;
    float epsilon_;
    std::vector<float> norm_, down_, up_;
    std::vector<unsigned char> low_codes_, high_codes_;
    std::vector<float> scales_;

    static float bf16(float value) {
        const uint32_t bits = std::bit_cast<uint32_t>(value);
        return std::bit_cast<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
    }

    static float sigmoid(float value) {
        return 1.0f / (1.0f + std::exp(-value));
    }

    static float dot(std::span<const float> a, std::span<const float> b) {
        return std::inner_product(a.begin(), a.end(), b.begin(), 0.0f);
    }

    static size_t align_plane(size_t bytes) {
        return (bytes + 255) / 256 * 256;
    }

    void load_projection(Qwen4Weights& pack) {
        const auto& descriptor = pack.tensor(pack.binding("text/output_head").at("object").str());
        const auto& shape = descriptor.at("shape");
        const size_t group_count = vocab_ * groups_;
        const size_t low_bytes = group_count * (group_width / 2);
        const size_t high_bytes = group_count * (group_width / 4);
        const size_t high_offset = align_plane(low_bytes);
        const size_t scales_offset = high_offset + align_plane(high_bytes);
        const size_t scales_bytes = group_count * sizeof(uint16_t);
        if (descriptor.at("format").str() != "q6_g64_fp16" ||
            descriptor.at("layout").str() != "row_split_k128_v1" ||
            shape.type != detail::Json::array || shape.list.size() != 2 ||
            shape.list[0].integer() != vocab_ || shape.list[1].integer() != hidden_ ||
            descriptor.at("bytes").integer() != scales_offset + scales_bytes)
            throw std::runtime_error("invalid Qwen4 Q6 output head");
        low_codes_ = pack.tensor_bytes(descriptor, 0, low_bytes);
        high_codes_ = pack.tensor_bytes(descriptor, high_offset, high_bytes);
        const auto packed_scales = pack.tensor_bytes(descriptor, scales_offset, scales_bytes);
        scales_.resize(group_count);
        for (size_t group = 0; group < group_count; ++group) {
            const uint16_t bits = uint16_t(packed_scales[2 * group]) |
                                  (uint16_t(packed_scales[2 * group + 1]) << 8);
            scales_[group] = std::bit_cast<_Float16>(bits);
            if (!std::isfinite(scales_[group]))
                throw std::runtime_error("non-finite Qwen4 Q6 scale");
        }
    }

    float row_dot(size_t row, std::span<const float> activation) const {
        float logit = 0;
        for (size_t group = 0; group < groups_; ++group) {
            const size_t index = row * groups_ + group;
            const auto* low = low_codes_.data() + index * (group_width / 2);
            const auto* high = high_codes_.data() + index * (group_width / 4);
            const auto* x = activation.data() + group * group_width;
            float inner = 0;
            for (size_t k = 0; k < group_width; ++k) {
                const int code = ((low[k / 2] >> (4 * (k % 2))) & 15) |
                                 (((high[k / 4] >> (2 * (k % 4))) & 3) << 4);
                inner += ((code ^ 32) - 32) * x[k];
            }
            logit += inner * scales_[index];
        }
        return bf16(logit);
    }

public:
    struct ProjectionView {
        size_t rows;
        size_t columns;
        std::span<const unsigned char> low_codes;
        std::span<const unsigned char> high_codes;
        std::span<const float> scales;
    };

    struct MixerView {
        size_t rank;
        float epsilon;
        std::span<const float> norm, down, up;
    };

    explicit Qwen4Head(Qwen4Weights& pack, const std::string& mixer_prefix = "text/hc_head/", bool load_vocabulary = true)
        : hidden_(pack.hidden_size()), vocab_(pack.vocab_size()),
          rank_(pack.configuration().at("hc_lowrank").integer()), groups_(hidden_ / group_width) {
        const auto& config = pack.configuration();
        if (config.at("hc_count").integer() != streams || !rank_ || rank_ > 1024 ||
            !hidden_ || hidden_ > 2048 || hidden_ % 128 || vocab_ > std::numeric_limits<int>::max())
            throw std::runtime_error("unsupported Qwen4 head geometry");
        const auto& epsilon = config.at("rms_norm_eps");
        const auto* end = epsilon.text.data() + epsilon.text.size();
        const auto [parsed, error] = std::from_chars(epsilon.text.data(), end, epsilon_);
        if (epsilon.type != detail::Json::number || error != std::errc{} || parsed != end ||
            !std::isfinite(epsilon_) || epsilon_ <= 0)
            throw std::runtime_error("invalid Qwen4 head RMS epsilon");
        const size_t wide = streams * hidden_;
        norm_ = pack.dense(mixer_prefix + "norm", std::array{wide}, "bf16");
        down_ = pack.q8_rows(mixer_prefix + "down", rank_, wide);
        up_ = pack.q8_rows(mixer_prefix + "up", wide, rank_);
        if (load_vocabulary) load_projection(pack);
    }

    ProjectionView projection() const {
        if (low_codes_.empty()) throw std::logic_error("Qwen4 vocabulary projection was not loaded");
        return {vocab_, hidden_, low_codes_, high_codes_, scales_};
    }

    MixerView mixer() const { return {rank_, epsilon_, norm_, down_, up_}; }

    // The small-token Q8 HC mixer uses FP16 operands for Down and Up, then
    // uses the FP32 stream normalization again when collapsing into BF16.
    std::vector<float> collapse(std::span<const float> residual) const {
        const size_t wide = streams * hidden_;
        if (residual.size() != wide || !std::all_of(residual.begin(), residual.end(),
                                                   [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("invalid Qwen4 head residual");
        std::vector<float> normalized(wide), down_input(wide), lowrank(rank_);
        for (size_t stream = 0; stream < streams; ++stream) {
            const size_t start = stream * hidden_;
            const auto lane = residual.subspan(start, hidden_);
            const float rms = 1.0f / std::sqrt(dot(lane, lane) / hidden_ + epsilon_);
            for (size_t h = 0; h < hidden_; ++h) {
                const size_t i = start + h;
                normalized[i] = lane[h] * rms * (1.0f + norm_[i]);
                down_input[i] = static_cast<_Float16>(normalized[i]);
            }
        }
        for (size_t row = 0; row < rank_; ++row) {
            const float v = dot(std::span(down_).subspan(row * wide, wide), down_input) / streams;
            lowrank[row] = static_cast<_Float16>(v * sigmoid(v));
        }
        std::vector<float> mixed(hidden_);
        for (size_t h = 0; h < hidden_; ++h) {
            float value = 0;
            for (size_t stream = 0; stream < streams; ++stream) {
                const size_t i = stream * hidden_ + h;
                const float gate = dot(std::span(up_).subspan(i * rank_, rank_), lowrank);
                value += normalized[i] * sigmoid(gate);
            }
            mixed[h] = bf16(value / streams);
        }
        return mixed;
    }

    std::vector<float> forward(std::span<const float> residual) const {
        if (low_codes_.empty()) throw std::logic_error("Qwen4 vocabulary projection was not loaded");
        const auto activation = collapse(residual);
        std::vector<float> logits(vocab_);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (size_t row = 0; row < vocab_; ++row)
            logits[row] = row_dot(row, activation);
        return logits;
    }
};

} // namespace sm120
