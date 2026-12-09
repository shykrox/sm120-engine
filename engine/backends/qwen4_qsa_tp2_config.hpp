#pragma once

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace sm120 {

inline int qsa_tp2_owner_device(size_t layer_index) noexcept {
    return static_cast<int>(layer_index % 2);
}

inline int qsa_tp2_peer_device(int owner_device) {
    if (owner_device != 0 && owner_device != 1)
        throw std::invalid_argument("QSA TP2 owner device must be 0 or 1");
    return 1 - owner_device;
}

struct QsaTp2HeadPlan {
    size_t hidden = 0;
    size_t heads = 0;
    size_t kv_heads = 0;
    size_t head_dim = 0;
    size_t group_width = 0;
    size_t rank_heads = 0;
    size_t rank_kv_heads = 0;
    size_t query_width = 0;
    size_t kv_width = 0;
    size_t rank_query_width = 0;
    size_t rank_kv_width = 0;
    size_t rank_output_rows = 0;
};

inline QsaTp2HeadPlan validate_qsa_tp2_head_plan(size_t hidden, size_t heads,
                                                 size_t kv_heads, size_t head_dim) {
    if (!hidden || hidden % 2 || hidden > 65536 ||
        heads < 2 || heads % 2 || heads > 64 ||
        kv_heads < 2 || kv_heads % 2 || kv_heads > 64 ||
        heads % kv_heads || !head_dim || head_dim > 256)
        throw std::invalid_argument("invalid QSA TP2 head geometry");
    QsaTp2HeadPlan plan{};
    plan.hidden = hidden;
    plan.heads = heads;
    plan.kv_heads = kv_heads;
    plan.head_dim = head_dim;
    plan.group_width = heads / kv_heads;
    plan.rank_heads = heads / 2;
    plan.rank_kv_heads = kv_heads / 2;
    plan.query_width = heads * head_dim;
    plan.kv_width = kv_heads * head_dim;
    plan.rank_query_width = plan.rank_heads * head_dim;
    plan.rank_kv_width = plan.rank_kv_heads * head_dim;
    plan.rank_output_rows = hidden / 2;
    return plan;
}

inline size_t parse_qsa_tp2_layer_value(std::string_view text, size_t total_qsa_layers) {
    if (text.empty())
        return 0;
    if (text == "all")
        return total_qsa_layers;
    size_t value = 0;
    const char* begin = text.data();
    const char* end = text.data() + text.size();
    const auto [ptr, ec] = std::from_chars(begin, end, value);
    if (ec != std::errc{} || ptr != end)
        throw std::invalid_argument("invalid QSA TP2 layer count: " + std::string(text));
    if (value > total_qsa_layers)
        throw std::invalid_argument("QSA TP2 layer count exceeds available QSA layers");
    return value;
}

// Parse configurable QSA TP2 layer count from F024D (SM120_F024D_QSA_TP2_LAYERS).
// Returns 0 for historical single-GPU fallback, or 1..total_qsa_layers (1 selects layer 3).
inline size_t parse_qsa_tp2_layer_count(const char* f024d_env, size_t total_qsa_layers) {
    const std::string_view val = f024d_env ? std::string_view(f024d_env) : std::string_view{};
    if (val.empty())
        return 0;
    return parse_qsa_tp2_layer_value(val, total_qsa_layers);
}

// Validate F024D runtime env vars when -DSM120_F024D_QSA_TP2 is compiled in.
// Rejects combining F024D full QSA TP2 with the F011 partial Q/gate TP2 mode.
inline size_t validate_qsa_tp2_runtime_options(const char* f024d_layers,
                                               bool f011_partial_qsa_tp2,
                                               size_t total_qsa_layers) {
    const size_t layers = parse_qsa_tp2_layer_count(f024d_layers, total_qsa_layers);
    if (layers && f011_partial_qsa_tp2)
        throw std::invalid_argument(
            "SM120_F024D_QSA_TP2_LAYERS is incompatible with generate-f011-qsa-tp2");
    return layers;
}

// Reject any non-zero or malformed F024D QSA TP2 option when the binary was
// compiled without -DSM120_F024D_QSA_TP2 so options are never silently ignored.
inline void reject_unavailable_qsa_tp2_env(const char* f024d_layers) {
    if (!f024d_layers)
        return;
    const std::string_view text(f024d_layers);
    if (text.empty() || text == "0")
        return;
    throw std::invalid_argument(
        "SM120_F024D_QSA_TP2_LAYERS is unavailable in this build (compile with -DSM120_F024D_QSA_TP2)");
}

// Select the first `requested_qsa_layers` QSA layer indices from the model's layer types.
// GDN layers are skipped and never selected. On Qwen4-35B-A3B, 1 selects {3} and 10 selects
// {3, 7, 11, 15, 19, 23, 27, 31, 35, 39}.
inline std::vector<size_t> select_qsa_tp2_layers(std::span<const uint8_t> is_qsa,
                                                 size_t requested_qsa_layers) {
    std::vector<size_t> selected;
    if (!requested_qsa_layers)
        return selected;
    selected.reserve(requested_qsa_layers);
    for (size_t layer = 0; layer < is_qsa.size(); ++layer) {
        if (is_qsa[layer]) {
            selected.push_back(layer);
            if (selected.size() == requested_qsa_layers)
                return selected;
        }
    }
    throw std::invalid_argument("requested QSA TP2 layer count exceeds available QSA layers");
}

// Split historical QSA keys [kv_width][position] (feature-major) and values
// [position][kv_width] (token-major) across rank 0 (left KV heads) and rank 1
// (right KV heads). Pure host helper for layout verification and tests.
struct QsaKvCacheShards {
    std::array<std::vector<uint16_t>, 2> keys;   // each [kv_width/2][position]
    std::array<std::vector<uint16_t>, 2> values; // each [position][kv_width/2]
};

inline QsaKvCacheShards qsa_split_kv_cache(std::span<const uint16_t> keys,
                                           std::span<const uint16_t> values,
                                           size_t position, size_t kv_width) {
    if (!kv_width || kv_width % 2)
        throw std::invalid_argument("invalid QSA KV cache width");
    if (position && position > SIZE_MAX / kv_width)
        throw std::invalid_argument("QSA KV cache geometry overflow");
    const size_t total = position * kv_width;
    if (keys.size() != total || values.size() != total)
        throw std::invalid_argument("invalid QSA KV cache buffer size");
    const size_t half_kv = kv_width / 2;
    const size_t half_total = position * half_kv;
    QsaKvCacheShards shards{};
    for (size_t r = 0; r < 2; ++r) {
        shards.keys[r].assign(keys.begin() + r * half_total,
                              keys.begin() + (r + 1) * half_total);
        shards.values[r].resize(half_total);
        for (size_t pos = 0; pos < position; ++pos) {
            std::copy_n(values.data() + pos * kv_width + r * half_kv,
                        half_kv,
                        shards.values[r].data() + pos * half_kv);
        }
    }
    return shards;
}

inline std::pair<std::vector<uint16_t>, std::vector<uint16_t>>
qsa_join_kv_cache(std::span<const uint16_t> keys0, std::span<const uint16_t> keys1,
                  std::span<const uint16_t> values0, std::span<const uint16_t> values1,
                  size_t position, size_t kv_width) {
    if (!kv_width || kv_width % 2)
        throw std::invalid_argument("invalid QSA KV cache width");
    if (position && position > SIZE_MAX / kv_width)
        throw std::invalid_argument("QSA KV cache geometry overflow");
    const size_t half_kv = kv_width / 2;
    const size_t half_total = position * half_kv;
    if (keys0.size() != half_total || keys1.size() != half_total ||
        values0.size() != half_total || values1.size() != half_total)
        throw std::invalid_argument("invalid QSA KV cache shard size");
    std::vector<uint16_t> keys(position * kv_width);
    std::vector<uint16_t> values(position * kv_width);
    std::copy(keys0.begin(), keys0.end(), keys.begin());
    std::copy(keys1.begin(), keys1.end(), keys.begin() + half_total);
    for (size_t pos = 0; pos < position; ++pos) {
        std::copy_n(values0.data() + pos * half_kv, half_kv,
                    values.data() + pos * kv_width);
        std::copy_n(values1.data() + pos * half_kv, half_kv,
                    values.data() + pos * kv_width + half_kv);
    }
    return {std::move(keys), std::move(values)};
}

} // namespace sm120
