#include "../backends/qwen4_gdn_tp2_config.hpp"

#include <array>
#include <bit>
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
    constexpr size_t total = 30;
    expect(parse_gdn_tp2_layer_count(nullptr, nullptr, total) == 0, "unset must fall back to 0");
    expect(parse_gdn_tp2_layer_count("", "", total) == 0, "empty must fall back to 0");
    expect(parse_gdn_tp2_layer_count("0", nullptr, total) == 0, "0 must fall back to 0");
    expect(parse_gdn_tp2_layer_count(nullptr, "0", total) == 0, "legacy 0 must fall back to 0");
    expect(parse_gdn_tp2_layer_count("1", nullptr, total) == 1, "1 layer failed");
    expect(parse_gdn_tp2_layer_count("10", nullptr, total) == 10, "10 layers failed");
    expect(parse_gdn_tp2_layer_count("20", nullptr, total) == 20, "20 layers failed");
    expect(parse_gdn_tp2_layer_count("30", nullptr, total) == 30, "30 layers failed");
    expect(parse_gdn_tp2_layer_count("all", nullptr, total) == 30, "all layers failed");
    expect(parse_gdn_tp2_layer_count(nullptr, "1", total) == 1, "legacy F024B=1 failed");
    expect(parse_gdn_tp2_layer_count(nullptr, "20", total) == 20, "legacy F024B=20 failed");
    expect(parse_gdn_tp2_layer_count("10", "10", total) == 10, "matching env vars failed");
    expect(parse_gdn_tp2_layer_count("all", "30", total) == 30, "all vs 30 matching failed");

    expect_invalid([&] { (void)parse_gdn_tp2_layer_count("10", "1", total); },
                   "conflicting env vars accepted");
    expect_invalid([&] { (void)parse_gdn_tp2_layer_count("31", nullptr, total); },
                   "out-of-range layer count accepted");
    expect_invalid([&] { (void)parse_gdn_tp2_layer_count("-1", nullptr, total); },
                   "negative layer count accepted");
    expect_invalid([&] { (void)parse_gdn_tp2_layer_count("10x", nullptr, total); },
                   "trailing garbage accepted");
    expect_invalid([&] { (void)parse_gdn_tp2_layer_count("abc", nullptr, total); },
                   "non-numeric value accepted");
    expect_invalid([&] { (void)parse_gdn_tp2_layer_count(" 10", nullptr, total); },
                   "leading whitespace accepted");
}

void test_experimental_graph_parsing() {
    expect(!parse_gdn_tp2_experimental_graph(nullptr, nullptr), "unset graph must be false");
    expect(!parse_gdn_tp2_experimental_graph("", ""), "empty graph must be false");
    expect(!parse_gdn_tp2_experimental_graph("0", nullptr), "0 graph must be false");
    expect(!parse_gdn_tp2_experimental_graph(nullptr, "0"), "legacy 0 graph must be false");
    expect(parse_gdn_tp2_experimental_graph("1", nullptr), "F024C graph=1 must be true");
    expect(parse_gdn_tp2_experimental_graph(nullptr, "1"), "legacy F024B2 graph=1 must be true");
    expect(parse_gdn_tp2_experimental_graph("1", "1"), "matching graph=1 must be true");

    expect_invalid([] { (void)parse_gdn_tp2_experimental_graph("1", "0"); },
                   "conflicting graph flags accepted");
    expect_invalid([] { (void)parse_gdn_tp2_experimental_graph("2", nullptr); },
                   "invalid graph value 2 accepted");
    expect_invalid([] { (void)parse_gdn_tp2_experimental_graph(nullptr, "true"); },
                   "invalid legacy graph value accepted");
}

void test_runtime_and_missing_flag_validation() {
    constexpr size_t total = 30;
    expect(validate_gdn_tp2_runtime_options(nullptr, nullptr, nullptr, nullptr, total) == 0,
           "unset runtime options must fall back to 0");
    expect(validate_gdn_tp2_runtime_options("0", nullptr, "0", nullptr, total) == 0,
           "explicit zero runtime options must fall back to 0");
    expect(validate_gdn_tp2_runtime_options("10", nullptr, "1", nullptr, total) == 10,
           "10 layers + experimental graph must succeed");
    expect_invalid([&] { (void)validate_gdn_tp2_runtime_options("0", nullptr, "1", nullptr, total); },
                   "experimental graph with 0 TP2 layers accepted");
    expect_invalid([&] { (void)validate_gdn_tp2_runtime_options(nullptr, nullptr, nullptr, "1", total); },
                   "legacy experimental graph with unset TP2 layers accepted");

    // When compiled without -DSM120_F024B_GDN_TP2, unset/empty/0 are allowed,
    // while any non-zero or malformed F024C/F024B option must be rejected.
    reject_unavailable_gdn_tp2_env(nullptr, nullptr, nullptr, nullptr);
    reject_unavailable_gdn_tp2_env("", "", "", "");
    reject_unavailable_gdn_tp2_env("0", "0", "0", "0");

    expect_invalid([] { reject_unavailable_gdn_tp2_env("1", nullptr, nullptr, nullptr); },
                   "SM120_F024C_GDN_TP2_LAYERS=1 silently ignored without build flag");
    expect_invalid([] { reject_unavailable_gdn_tp2_env("30", nullptr, nullptr, nullptr); },
                   "SM120_F024C_GDN_TP2_LAYERS=30 silently ignored without build flag");
    expect_invalid([] { reject_unavailable_gdn_tp2_env("all", nullptr, nullptr, nullptr); },
                   "SM120_F024C_GDN_TP2_LAYERS=all silently ignored without build flag");
    expect_invalid([] { reject_unavailable_gdn_tp2_env("bogus", nullptr, nullptr, nullptr); },
                   "malformed SM120_F024C_GDN_TP2_LAYERS silently ignored without build flag");
    expect_invalid([] { reject_unavailable_gdn_tp2_env(nullptr, "1", nullptr, nullptr); },
                   "SM120_F024B_GDN_TP2=1 silently ignored without build flag");
    expect_invalid([] { reject_unavailable_gdn_tp2_env(nullptr, nullptr, "1", nullptr); },
                   "SM120_F024C_GDN_TP2_GRAPH=1 silently ignored without build flag");
    expect_invalid([] { reject_unavailable_gdn_tp2_env(nullptr, nullptr, nullptr, "1"); },
                   "SM120_F024B2_GRAPH=1 silently ignored without build flag");
}

void test_layer_selection_and_owner_directions() {
    // Qwen4 35B-A3B layout: 40 layers = 10 blocks of (3 GDN + 1 QSA).
    std::array<uint8_t, 40> is_gdn{};
    for (size_t i = 0; i < 40; ++i)
        is_gdn[i] = (i % 4 != 3) ? 1u : 0u;

    expect(select_gdn_tp2_layers(is_gdn, 0).empty(), "0 layers must select empty");

    const auto s1 = select_gdn_tp2_layers(is_gdn, 1);
    expect(s1.size() == 1 && s1[0] == 0, "first 1 GDN layer must be {0}");

    const auto s10 = select_gdn_tp2_layers(is_gdn, 10);
    const std::vector<size_t> expected10{0, 1, 2, 4, 5, 6, 8, 9, 10, 12};
    expect(s10 == expected10, "first 10 GDN layers mismatch");

    auto check_counts = [&](size_t n, size_t exp_gpu0, size_t exp_gpu1) {
        const auto sel = select_gdn_tp2_layers(is_gdn, n);
        expect(sel.size() == n, "selected size mismatch");
        size_t gpu0 = 0, gpu1 = 0;
        for (size_t idx : sel) {
            expect(is_gdn[idx] != 0, "QSA layer was selected for GDN TP2");
            const int owner = gdn_tp2_owner_device(idx);
            const int peer = gdn_tp2_peer_device(owner);
            expect(owner + peer == 1, "invalid owner/peer pair");
            if (owner == 0) ++gpu0;
            else ++gpu1;
        }
        expect(gpu0 == exp_gpu0 && gpu1 == exp_gpu1, "owner GPU distribution mismatch");
    };

    check_counts(1, 1, 0);
    check_counts(10, 7, 3);
    check_counts(20, 13, 7);
    check_counts(30, 20, 10);

    expect_invalid([&] { (void)select_gdn_tp2_layers(is_gdn, 31); },
                   "selecting 31 GDN layers on 30-GDN model must throw");
    expect_invalid([] { (void)gdn_tp2_peer_device(-1); }, "negative owner accepted");
    expect_invalid([] { (void)gdn_tp2_peer_device(2); }, "owner >= 2 accepted");
}

void test_qkv_tap_split_join_roundtrip() {
    constexpr size_t taps = 3, kw = 8, vw = 16, width = 2 * kw + vw;
    std::vector<float> orig(taps * width);
    for (size_t i = 0; i < orig.size(); ++i)
        orig[i] = (i % 7 == 0) ? -0.0f : static_cast<float>(i) * 0.25f - 13.5f;
    const auto shards = gdn_split_qkv_taps(orig, taps, kw, vw);
    const auto joined = gdn_join_qkv_taps(shards[0], shards[1], taps, kw, vw);
    expect(joined.size() == orig.size(), "joined size mismatch");
    for (size_t i = 0; i < orig.size(); ++i)
        expect(std::bit_cast<uint32_t>(joined[i]) == std::bit_cast<uint32_t>(orig[i]),
               "QKV split/join round-trip bit mismatch");
}

} // namespace

int main() try {
    test_layer_count_parsing();
    test_experimental_graph_parsing();
    test_runtime_and_missing_flag_validation();
    test_layer_selection_and_owner_directions();
    test_qkv_tap_split_join_roundtrip();
    std::cout << "F024C config, missing-flag rejection, layer selection, owner directions, and layout round-trip: PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
