#pragma once

#include <algorithm>
#include <cmath>

namespace sm120 {

struct Qwen4GdnAlphaTrace {
    float control, inner_exp, correction, softplus, scale, decay, alpha;
};

inline Qwen4GdnAlphaTrace qwen4_gdn_alpha_host_trace(float projected_a, float a_log, float dt_bias) {
    Qwen4GdnAlphaTrace result;
    result.control = projected_a + dt_bias;
    result.inner_exp = std::exp(-std::abs(result.control));
    result.correction = static_cast<float>(std::log1p(double(result.inner_exp)));
    result.softplus = std::max(result.control, 0.0f) + result.correction;
    result.scale = -std::exp(a_log);
    result.decay = result.scale * result.softplus;
    result.alpha = std::exp(result.decay);
    return result;
}

} // namespace sm120
