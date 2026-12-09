#include "../backends/qwen4_qsa_tp2_config.hpp"

#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

using namespace sm120;

void expect(bool cond, const char* msg) {
    if (!cond)
        throw std::runtime_error(msg);
}

template<class Fn>
void expect_invalid(Fn&& fn, const char* msg) {
    bool caught = false;
    try {
        fn();
    } catch (const std::invalid_argument&) {
        caught = true;
    }
    if (!caught)
        throw std::runtime_error(msg);
}

void test_layer_count_parsing() {
    constexpr size_t total = 10;
    expect(parse_qsa_tp2_layer_count(nullptr, total) == 0, "unset must fall back to 0");
    expect(parse_qsa_tp2_layer_count("", total) == 0, "empty must fall back to 0");
    expect(parse_qsa_tp2_layer_count("0", total) == 0, "0 must fall back to 0");
    expect(parse_qsa_tp2_layer_count("1", total) == 1, "1 layer failed");
    expect(parse_qsa_tp2_layer_count("4", total) == 4, "4 layers failed");
    expect(parse_qsa_tp2_layer_count("10", total) == 10, "10 layers failed");
    expect(parse_qsa_tp2_layer_count("all", total) == 10, "all layers failed");

    expect_invalid([&] { (void)parse_qsa_tp2_layer_count("11", total); },
                   "out-of-range layer count accepted");
    expect_invalid([&] { (void)parse_qsa_tp2_layer_count("-1", total); },
                   "negative layer count accepted");
    expect_invalid([&] { (void)parse_qsa_tp2_layer_count("1x", total); },
                   "trailing garbage accepted");
    expect_invalid([&] { (void)parse_qsa_tp2_layer_count("abc", total); },
                   "non-numeric value accepted");
    expect_invalid([&] { (void)parse_qsa_tp2_layer_count(" 1", total); },
                   "leading whitespace accepted");
    expect_invalid([&] { (void)parse_qsa_tp2_layer_count("1 ", total); },
                   "trailing whitespace accepted");
}

void test_runtime_and_missing_flag_validation() {
    constexpr size_t total = 10;
    expect(validate_qsa_tp2_runtime_options(nullptr, false, total) == 0,
           "unset runtime options must fall back to 0");
    expect(validate_qsa_tp2_runtime_options("0", true, total) == 0,
           "explicit zero with F011 mode must fall back to 0");
    expect(validate_qsa_tp2_runtime_options("1", false, total) == 1,
           "1 QSA layer without F011 must succeed");
    expect(validate_qsa_tp2_runtime_options("all", false, total) == 10,
           "all QSA layers without F011 must succeed");
    expect_invalid([&] { (void)validate_qsa_tp2_runtime_options("1", true, total); },
                   "combining F024D with F011 partial QSA TP2 accepted");
    expect_invalid([&] { (void)validate_qsa_tp2_runtime_options("all", true, total); },
                   "combining F024D=all with F011 partial QSA TP2 accepted");

    // When compiled without -DSM120_F024D_QSA_TP2, unset/empty/0 are allowed,
    // while any non-zero or malformed F024D option must be rejected.
    reject_unavailable_qsa_tp2_env(nullptr);
    reject_unavailable_qsa_tp2_env("");
    reject_unavailable_qsa_tp2_env("0");

    expect_invalid([] { reject_unavailable_qsa_tp2_env("1"); },
                   "SM120_F024D_QSA_TP2_LAYERS=1 silently ignored without build flag");
    expect_invalid([] { reject_unavailable_qsa_tp2_env("10"); },
                   "SM120_F024D_QSA_TP2_LAYERS=10 silently ignored without build flag");
    expect_invalid([] { reject_unavailable_qsa_tp2_env("all"); },
                   "SM120_F024D_QSA_TP2_LAYERS=all silently ignored without build flag");
    expect_invalid([] { reject_unavailable_qsa_tp2_env("bogus"); },
                   "malformed SM120_F024D_QSA_TP2_LAYERS silently ignored without build flag");
}

void test_layer_selection_and_owner_directions() {
    // Qwen4 35B-A3B layout: 40 layers = 10 blocks of (3 GDN + 1 QSA at l % 4 == 3).
    std::array<uint8_t, 40> is_qsa{};
    for (size_t i = 0; i < 40; ++i)
        is_qsa[i] = (i % 4 == 3) ? 1u : 0u;

    expect(select_qsa_tp2_layers(is_qsa, 0).empty(), "0 layers must select empty");

    const auto s1 = select_qsa_tp2_layers(is_qsa, 1);
    expect(s1.size() == 1 && s1[0] == 3, "first 1 QSA layer must be {3}");
    expect(qsa_tp2_owner_device(3) == 1 && qsa_tp2_peer_device(1) == 0,
           "layer 3 must be GPU1-owned with GPU0 peer");

    const auto s4 = select_qsa_tp2_layers(is_qsa, 4);
    const std::vector<size_t> expected4{3, 7, 11, 15};
    expect(s4 == expected4, "first 4 QSA layers mismatch");

    const auto s10 = select_qsa_tp2_layers(is_qsa, 10);
    const std::vector<size_t> expected10{3, 7, 11, 15, 19, 23, 27, 31, 35, 39};
    expect(s10 == expected10, "all 10 QSA layers mismatch");
    for (size_t idx : s10)
        expect(is_qsa[idx] != 0, "GDN layer was selected for QSA TP2");

    // Verify dual-owner support on both even (GPU0) and odd (GPU1) layer indices.
    expect(qsa_tp2_owner_device(0) == 0 && qsa_tp2_peer_device(0) == 1,
           "even QSA owner direction mismatch");
    expect(qsa_tp2_owner_device(2) == 0 && qsa_tp2_peer_device(0) == 1,
           "layer 2 owner direction mismatch");
    expect(qsa_tp2_owner_device(3) == 1 && qsa_tp2_peer_device(1) == 0,
           "odd QSA owner direction mismatch");

    expect_invalid([&] { (void)select_qsa_tp2_layers(is_qsa, 11); },
                   "selecting 11 QSA layers on 10-QSA model must throw");
    expect_invalid([] { (void)qsa_tp2_peer_device(-1); }, "negative owner accepted");
    expect_invalid([] { (void)qsa_tp2_peer_device(2); }, "owner >= 2 accepted");
}

void test_head_plan_validation() {
    const auto feyd = validate_qsa_tp2_head_plan(2048, 16, 2, 256);
    expect(feyd.group_width == 8 && feyd.rank_heads == 8 && feyd.rank_kv_heads == 1 &&
               feyd.query_width == 4096 && feyd.kv_width == 512 &&
               feyd.rank_query_width == 2048 && feyd.rank_kv_width == 256 &&
               feyd.rank_output_rows == 1024,
           "Feyd89 QSA TP2 head plan mismatch");

    const auto wider = validate_qsa_tp2_head_plan(4096, 32, 4, 128);
    expect(wider.group_width == 8 && wider.rank_heads == 16 && wider.rank_kv_heads == 2 &&
               wider.rank_query_width == 2048 && wider.rank_kv_width == 256 &&
               wider.rank_output_rows == 2048,
           "wider QSA TP2 head plan mismatch");

    expect_invalid([] { (void)validate_qsa_tp2_head_plan(2048, 16, 1, 256); },
                   "single KV head (unshardable) accepted");
    expect_invalid([] { (void)validate_qsa_tp2_head_plan(2048, 15, 2, 256); },
                   "odd query heads accepted");
    expect_invalid([] { (void)validate_qsa_tp2_head_plan(2047, 16, 2, 256); },
                   "odd hidden width accepted");
    expect_invalid([] { (void)validate_qsa_tp2_head_plan(2048, 16, 6, 256); },
                   "non-divisible GQA heads accepted");
    expect_invalid([] { (void)validate_qsa_tp2_head_plan(2048, 16, 2, 0); },
                   "zero head_dim accepted");
    expect_invalid([] { (void)validate_qsa_tp2_head_plan(2048, 16, 2, 512); },
                   "head_dim > 256 accepted");
}

void test_kv_cache_split_join_roundtrip() {
    for (size_t pos : {size_t{0}, size_t{1}, size_t{7}}) {
        constexpr size_t kv_width = 16;
        std::vector<uint16_t> keys(pos * kv_width), values(pos * kv_width);
        for (size_t i = 0; i < keys.size(); ++i) {
            keys[i] = static_cast<uint16_t>((i * 257u + 19u) & 0xffffu);
            values[i] = static_cast<uint16_t>((i * 131u + 0x8000u) & 0xffffu);
        }
        const auto shards = qsa_split_kv_cache(keys, values, pos, kv_width);
        const auto [joined_keys, joined_values] =
            qsa_join_kv_cache(shards.keys[0], shards.keys[1],
                              shards.values[0], shards.values[1], pos, kv_width);
        expect(joined_keys == keys, "QSA keys split/join mismatch");
        expect(joined_values == values, "QSA values split/join mismatch");
    }

    expect_invalid([] {
        std::vector<uint16_t> k(6), v(6);
        (void)qsa_split_kv_cache(k, v, 2, 3);
    }, "odd kv_width accepted");
    expect_invalid([] {
        std::vector<uint16_t> k(8), v(6);
        (void)qsa_split_kv_cache(k, v, 2, 4);
    }, "mismatched keys/values size accepted");
}

} // namespace

int main() try {
    test_layer_count_parsing();
    test_runtime_and_missing_flag_validation();
    test_layer_selection_and_owner_directions();
    test_head_plan_validation();
    test_kv_cache_split_join_roundtrip();
    std::cout << "F024D config, missing-flag rejection, layer selection, owner directions, head plan, and KV layout round-trip: PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
