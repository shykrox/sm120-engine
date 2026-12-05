#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace sm120::fouroversix {

inline constexpr std::size_t group_width = 16;
inline constexpr float scale_denominator = 6.0f * 256.0f;
inline constexpr std::array fp4_levels{0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

inline constexpr auto scale_levels = [] {
    std::array<float, 127> values{};
    for (unsigned i = 0; i < values.size(); ++i) {
        const unsigned exponent = i >> 3;
        const unsigned mantissa = i & 7;
        values[i] = exponent ? ((8 + mantissa) << (exponent - 1)) / 512.0f
                             : mantissa / 512.0f;
    }
    return values;
}();

template<std::size_t N> unsigned nearest(const std::array<float, N>& table, float value) {
    const auto upper = std::lower_bound(table.begin(), table.end(), value);
    if (upper == table.end()) return N - 1;
    const unsigned i = upper - table.begin();
    if (!i) return i;
    const float lower_error = value - table[i - 1], upper_error = table[i] - value;
    return lower_error < upper_error || (lower_error == upper_error && i % 2) ? i - 1 : i;
}

struct TensorScale {
    float maximum;
    float encode;
    float decode;
};

inline TensorScale tensor_scale(float maximum) {
    if (maximum == 0.0f) return {0.0f, 0.0f, 1.0f};
    const float encode = scale_denominator / maximum;
    const float decode = 1.0f / encode;
    if (!(maximum > 0) || !std::isfinite(maximum) || !(decode > 0) || !std::isfinite(decode))
        throw std::invalid_argument("Four-over-Six tensor scale is outside the FP32 range");
    return {maximum, encode, decode};
}

struct Block {
    std::array<std::uint8_t, group_width / 2> data{};
    std::uint8_t scale{};
    bool chose_four{};
};

inline unsigned fp4_magnitude(float value) {
    // Alternate inclusive and exclusive comparisons for round-to-nearest-even.
    if (value < 1.75f) {
        if (value < 0.75f) return value <= 0.25f ? 0 : 1;
        return value <= 1.25f ? 2 : 3;
    }
    if (value < 3.5f) return value <= 2.5f ? 4 : 5;
    return value <= 5.0f ? 6 : 7;
}

// K16, RNE, unweighted squared error. The input values and tensor maximum must be finite.
inline Block quantize(const float* source, TensorScale global) {
    float peak = 0;
    for (std::size_t i = 0; i < group_width; ++i)
        peak = std::max(peak, std::fabs(source[i]));
    if (peak == 0) return {};

    const auto candidate = [&](float scale) {
        Block result;
        result.scale = static_cast<std::uint8_t>(nearest(scale_levels, scale));
        const float rounded = scale_levels[result.scale];
        const float inverse = rounded > 0 ? 1.0f / (global.decode * rounded) : 0.0f;
        std::array<float, fp4_levels.size()> reconstructed{};
        for (std::size_t i = 1; i < reconstructed.size(); ++i)
            reconstructed[i] = (fp4_levels[i] * rounded * global.maximum) / scale_denominator;

        float error = 0;
        for (std::size_t i = 0; i < group_width; ++i) {
            const float value = std::fabs(source[i]);
            const unsigned magnitude = fp4_magnitude(value * inverse);
            const unsigned sign = rounded > 0 && std::signbit(source[i]) ? 8 : 0;
            result.data[i / 2] |= static_cast<std::uint8_t>((magnitude | sign) << (i % 2 * 4));
            const float difference = reconstructed[magnitude] - value;
            error += difference * difference;
        }
        return std::pair{result, error};
    };

    const float scale_six = (peak / 6.0f) * global.encode;
    auto [six, error_six] = candidate(scale_six);
    auto [four, error_four] = candidate(scale_six * 1.5f);
    four.chose_four = true;
    return error_four < error_six ? four : six;
}

} // namespace sm120::fouroversix
