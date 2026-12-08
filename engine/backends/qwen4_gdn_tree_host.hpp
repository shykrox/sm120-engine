#pragma once
#include "qwen4_device_snapshot.hpp"
#include <span>
#include <vector>
namespace sm120 {
struct Qwen4GdnTreeHostResult {
    std::vector<float> gated;
    std::vector<Qwen4DeviceSnapshotPtr> recurrent, convolution;
};
Qwen4GdnTreeHostResult qwen4_gdn_tree_host(
    int device, size_t key_heads, size_t key_dim, size_t value_heads, size_t value_width, size_t taps,
    float epsilon, std::span<const int> parents, std::span<const std::vector<float>> projections,
    std::span<const float> weights, std::span<const float> a_log, std::span<const float> bias,
    std::span<const float> norm, std::span<const float> root_history, std::span<const float> root_state);
}
