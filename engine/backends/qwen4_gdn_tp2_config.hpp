#pragma once

#include "qwen4_gdn_tp2_layout.hpp"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace sm120 {

inline int gdn_tp2_owner_device(size_t layer_index) noexcept {
    return static_cast<int>(layer_index % 2);
}

inline int gdn_tp2_peer_device(int owner_device) {
    if (owner_device != 0 && owner_device != 1)
        throw std::invalid_argument("GDN TP2 owner device must be 0 or 1");
    return 1 - owner_device;
}

inline size_t parse_gdn_tp2_layer_value(std::string_view text, size_t total_gdn_layers) {
    if (text.empty())
        return 0;
    if (text == "all")
        return total_gdn_layers;
    size_t value = 0;
    const char* begin = text.data();
    const char* end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end)
        throw std::invalid_argument("invalid GDN TP2 layer count: " + std::string(text));
    if (value > total_gdn_layers)
        throw std::invalid_argument("GDN TP2 layer count exceeds available GDN layers");
    return value;
}

// Parse configurable GDN TP2 layer count from F024C (SM120_F024C_GDN_TP2_LAYERS)
// and/or legacy F024B/F024B2 (SM120_F024B_GDN_TP2) environment variables.
// Returns 0 for historical single-GPU fallback, or 1..total_gdn_layers (e.g. 1/10/20/30).
inline size_t parse_gdn_tp2_layer_count(const char* f024c_env, const char* f024b_env,
                                        size_t total_gdn_layers) {
    const std::string_view c_val = f024c_env ? std::string_view(f024c_env) : std::string_view{};
    const std::string_view b_val = f024b_env ? std::string_view(f024b_env) : std::string_view{};
    if (!c_val.empty() && !b_val.empty()) {
        const size_t c_count = parse_gdn_tp2_layer_value(c_val, total_gdn_layers);
        const size_t b_count = parse_gdn_tp2_layer_value(b_val, total_gdn_layers);
        if (c_count != b_count)
            throw std::invalid_argument(
                "conflicting SM120_F024C_GDN_TP2_LAYERS and SM120_F024B_GDN_TP2 values");
        return c_count;
    }
    if (!c_val.empty())
        return parse_gdn_tp2_layer_value(c_val, total_gdn_layers);
    if (!b_val.empty())
        return parse_gdn_tp2_layer_value(b_val, total_gdn_layers);
    return 0;
}

// Separate, strictly opt-in experimental TP2 sublayer CUDA graph toggle.
// Distinct from graph-level SM120_F015_LAYER_GRAPH / use_cuda_layer0_graph().
inline bool parse_gdn_tp2_experimental_graph(const char* f024c_graph_env,
                                             const char* f024b2_graph_env) {
    const auto parse_flag = [](std::string_view text, const char* name) -> bool {
        if (text.empty() || text == "0")
            return false;
        if (text == "1")
            return true;
        throw std::invalid_argument(std::string("invalid ") + name + " value (expected 0 or 1)");
    };
    const std::string_view c_val = f024c_graph_env ? std::string_view(f024c_graph_env) : std::string_view{};
    const std::string_view b_val = f024b2_graph_env ? std::string_view(f024b2_graph_env) : std::string_view{};
    if (!c_val.empty() && !b_val.empty()) {
        const bool c_flag = parse_flag(c_val, "SM120_F024C_GDN_TP2_GRAPH");
        const bool b_flag = parse_flag(b_val, "SM120_F024B2_GRAPH");
        if (c_flag != b_flag)
            throw std::invalid_argument(
                "conflicting SM120_F024C_GDN_TP2_GRAPH and SM120_F024B2_GRAPH values");
        return c_flag;
    }
    if (!c_val.empty())
        return parse_flag(c_val, "SM120_F024C_GDN_TP2_GRAPH");
    if (!b_val.empty())
        return parse_flag(b_val, "SM120_F024B2_GRAPH");
    return false;
}

// Validate F024C/F024B runtime env vars when -DSM120_F024B_GDN_TP2 is compiled in.
// Rejects enabling the experimental TP2 CUDA graph when GDN TP2 layer count is 0.
inline size_t validate_gdn_tp2_runtime_options(const char* f024c_layers, const char* f024b_layers,
                                               const char* f024c_graph, const char* f024b2_graph,
                                               size_t total_gdn_layers) {
    const size_t layers = parse_gdn_tp2_layer_count(f024c_layers, f024b_layers, total_gdn_layers);
    const bool graph = parse_gdn_tp2_experimental_graph(f024c_graph, f024b2_graph);
    if (graph && !layers)
        throw std::invalid_argument(
            "SM120_F024C_GDN_TP2_GRAPH / SM120_F024B2_GRAPH requires GDN TP2 layers > 0");
    return layers;
}

// Reject any non-zero or malformed F024C/F024B GDN TP2 option when the binary was
// compiled without -DSM120_F024B_GDN_TP2 so options are never silently ignored.
inline void reject_unavailable_gdn_tp2_env(const char* f024c_layers, const char* f024b_layers,
                                           const char* f024c_graph, const char* f024b2_graph) {
    const auto check = [](const char* raw, const char* name) {
        if (!raw)
            return;
        const std::string_view text(raw);
        if (text.empty() || text == "0")
            return;
        throw std::invalid_argument(
            std::string(name) + " is unavailable in this build (compile with -DSM120_F024B_GDN_TP2)");
    };
    check(f024c_layers, "SM120_F024C_GDN_TP2_LAYERS");
    check(f024b_layers, "SM120_F024B_GDN_TP2");
    check(f024c_graph, "SM120_F024C_GDN_TP2_GRAPH");
    check(f024b2_graph, "SM120_F024B2_GRAPH");
}

// Select the first `requested_gdn_layers` GDN layer indices from the model's layer types.
// QSA layers are skipped and never selected.
inline std::vector<size_t> select_gdn_tp2_layers(std::span<const uint8_t> is_gdn,
                                                 size_t requested_gdn_layers) {
    std::vector<size_t> selected;
    if (!requested_gdn_layers)
        return selected;
    selected.reserve(requested_gdn_layers);
    for (size_t layer = 0; layer < is_gdn.size(); ++layer) {
        if (is_gdn[layer]) {
            selected.push_back(layer);
            if (selected.size() == requested_gdn_layers)
                return selected;
        }
    }
    throw std::invalid_argument("requested GDN TP2 layer count exceeds available GDN layers");
}

// Reconstruct tap-major [Q,K,V] tensor from left (rank 0) and right (rank 1) shards.
inline std::vector<float> gdn_join_qkv_taps(std::span<const float> left, std::span<const float> right,
                                            size_t taps, size_t key_width, size_t value_width) {
    if (!key_width || !value_width || key_width % 2 || value_width % 2 ||
        key_width > (SIZE_MAX - value_width) / 2)
        throw std::invalid_argument("invalid GDN QKV tap geometry");
    const size_t width = 2 * key_width + value_width;
    const size_t local = width / 2;
    if (taps && taps > SIZE_MAX / width)
        throw std::invalid_argument("invalid GDN QKV tap geometry");
    if (left.size() != taps * local || right.size() != taps * local)
        throw std::invalid_argument("invalid GDN QKV shard size");
    std::vector<float> out(taps * width);
    for (size_t t = 0; t < taps; ++t) {
        for (size_t r = 0; r < 2; ++r) {
            const auto src = r ? right : left;
            auto* dst = out.data() + t * width;
            std::copy_n(src.data() + t * local, key_width / 2, dst + r * key_width / 2);
            std::copy_n(src.data() + t * local + key_width / 2, key_width / 2,
                        dst + key_width + r * key_width / 2);
            std::copy_n(src.data() + t * local + key_width, value_width / 2,
                        dst + 2 * key_width + r * value_width / 2);
        }
    }
    return out;
}

} // namespace sm120
