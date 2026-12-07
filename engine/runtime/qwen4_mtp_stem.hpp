#pragma once

#include "qwen4_dense.hpp"
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <numeric>

namespace sm120 {

// The MTP stem consumes the target's four-stream residual at position t and
// the token at t+1. It is not a target-model normalization or LM head.
class Qwen4MtpStem {
    Qwen4Weights& pack_;
    size_t hidden_, streams_;
    float epsilon_;
    std::vector<float> embedding_norm_, hidden_norm_;
    Qwen4DenseMatrix embedding_projection_, hidden_projection_;

    static float bf16(float value) {
        if (!std::isfinite(value)) throw std::invalid_argument("non-finite MTP activation");
        const uint32_t bits = std::bit_cast<uint32_t>(value);
        const float rounded = std::bit_cast<float>((bits + 0x7fffU + ((bits >> 16) & 1U)) & 0xffff0000U);
        if (!std::isfinite(rounded)) throw std::invalid_argument("MTP activation overflow");
        return rounded;
    }
    std::vector<float> normalize(std::span<const float> input, std::span<const float> weights) const {
        if (input.size() != weights.size() || input.empty()) throw std::invalid_argument("invalid MTP normalization width");
        float square = 0;
        for (float value : input) {
            if (!std::isfinite(value)) throw std::invalid_argument("non-finite MTP input");
            square += value * value;
        }
        const float inverse = 1.0f / std::sqrt(square / static_cast<float>(input.size()) + epsilon_);
        std::vector<float> result(input.size());
        for (size_t i = 0; i < input.size(); ++i)
            result[i] = bf16(input[i] * inverse * (1.0f + weights[i]));
        return result;
    }
public:
    explicit Qwen4MtpStem(Qwen4Weights& pack, int device = -1)
        : pack_(pack), hidden_(pack.hidden_size()), streams_(pack.configuration().at("hc_count").integer()) {
        const auto& config = pack.configuration();
        if (!hidden_ || streams_ != 4) throw std::runtime_error("unsupported Qwen4 MTP stem geometry");
        const auto& eps = config.at("rms_norm_eps");
        const auto* end = eps.text.data() + eps.text.size();
        const auto [parsed, error] = std::from_chars(eps.text.data(), end, epsilon_);
        if (eps.type != detail::Json::number || error != std::errc{} || parsed != end ||
            !std::isfinite(epsilon_) || epsilon_ <= 0) throw std::runtime_error("invalid MTP RMS epsilon");
        embedding_norm_ = pack.dense("mtp/embedding_norm", std::array{hidden_}, "bf16");
        hidden_norm_ = pack.dense("mtp/hidden_norm", std::array{hidden_ * streams_}, "bf16");
        embedding_projection_ = Qwen4DenseMatrix(pack, "mtp/embedding_projection", hidden_, hidden_, device);
        hidden_projection_ = Qwen4DenseMatrix(pack, "mtp/hidden_projection", hidden_, hidden_, device);
    }

    std::vector<float> forward(std::span<const float> target_wide, uint64_t shifted_token) {
        if (target_wide.size() != hidden_ * streams_) throw std::invalid_argument("invalid MTP target residual width");
        auto embedding = pack_.embedding_row(shifted_token);
        for (auto& value : embedding) value = bf16(value);
        const auto en = normalize(embedding, embedding_norm_);
        // Unlike the target HC mixer, this is one RMS over all four streams.
        const auto hn = normalize(target_wide, hidden_norm_);
        const auto projected = embedding_projection_.forward(en);
        std::vector<float> wide(target_wide.size());
        for (size_t stream = 0; stream < streams_; ++stream) {
            const auto part = std::span(hn).subspan(stream * hidden_, hidden_);
            const auto hp = hidden_projection_.forward(part);
            for (size_t i = 0; i < hidden_; ++i)
                wide[stream * hidden_ + i] = bf16(hp[i] + projected[i]);
        }
        return wide;
    }
};
} // namespace sm120
