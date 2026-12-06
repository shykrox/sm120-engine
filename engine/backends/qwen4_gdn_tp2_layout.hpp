#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace sm120 {
// Convert a tap-major [Q,K,V] tensor into the matching contiguous head range
// on each rank. Identical transformation applies to convolution history.
inline std::array<std::vector<float>, 2> gdn_split_qkv_taps(
        std::span<const float> source, size_t taps, size_t key_width, size_t value_width) {
    if (!taps || !key_width || !value_width || key_width % 2 || value_width % 2 ||
        key_width > (SIZE_MAX - value_width) / 2 ||
        taps > SIZE_MAX / (2 * key_width + value_width) ||
        source.size() != taps * (2 * key_width + value_width))
        throw std::invalid_argument("invalid GDN QKV tap geometry");
    const size_t width = 2 * key_width + value_width;
    const size_t local = width / 2;
    std::array<std::vector<float>, 2> out{std::vector<float>(taps * local), std::vector<float>(taps * local)};
    for (size_t t = 0; t < taps; ++t) for (size_t r = 0; r < 2; ++r) {
        const auto* src = source.data() + t * width;
        auto* dst = out[r].data() + t * local;
        std::copy_n(src + r * key_width / 2, key_width / 2, dst);
        std::copy_n(src + key_width + r * key_width / 2, key_width / 2, dst + key_width / 2);
        std::copy_n(src + 2 * key_width + r * value_width / 2, value_width / 2, dst + key_width);
    }
    return out;
}
}
