#include "../backends/qwen4_qsa_tree.cuh"

#include <array>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using sm120::Qwen4QsaTreeQuery;
using sm120::Qwen4QsaTreeSource;
using Kind = sm120::Qwen4QsaTreeSourceKind;

constexpr int parents[]{-1, 0, 1, 2, 0, 4, 5, 6, 3};
constexpr size_t positions[]{101, 102, 103, 104, 102, 103, 104, 105, 105};
constexpr Qwen4QsaTreeQuery queries[]{
    {0, 96}, {0, 100}, {3, 100}, {6, 100}, {7, 104}, {8, 104},
};
constexpr Qwen4QsaTreeSource prefix(size_t index) { return {Kind::prefix, index}; }
constexpr Qwen4QsaTreeSource node(size_t index) { return {Kind::node, index}; }
constexpr Qwen4QsaTreeSource invisible{Kind::invisible, 0};
constexpr Qwen4QsaTreeSource expected[]{
    prefix(96), prefix(97), prefix(98), prefix(99),
    prefix(100), node(0), invisible, invisible,
    prefix(100), node(0), node(1), node(2),
    prefix(100), node(0), node(4), node(5),
    node(6), node(7), invisible, invisible,
    node(3), node(8), invisible, invisible,
};

void compare(std::span<const Qwen4QsaTreeSource> actual) {
    if (actual.size() != std::size(expected)) throw std::runtime_error("unexpected QSA tree result size");
    for (size_t i = 0; i < actual.size(); ++i)
        if (actual[i].kind != expected[i].kind || actual[i].index != expected[i].index)
            throw std::runtime_error("QSA tree source differs at row " + std::to_string(i / 4) +
                                     ", offset " + std::to_string(i % 4));
}

void test_host() {
    using namespace sm120::qwen4_qsa_tree_detail;
    const auto input = prepare(101, parents, positions, queries);
    std::array<Qwen4QsaTreeSource, std::size(expected)> actual{};
    for (size_t i = 0; i < actual.size(); ++i)
        actual[i] = resolve(input, input.queries[i / 4], i % 4);
    compare(actual);

    constexpr int root[]{-1};
    constexpr size_t origin[]{0};
    constexpr Qwen4QsaTreeQuery first[]{{0, 0}};
    const auto empty_prefix = prepare(0, root, origin, first);
    const auto first_key = resolve(empty_prefix, first[0], 0);
    if (first_key.kind != Kind::node || first_key.index != 0 ||
        resolve(empty_prefix, first[0], 1).kind != Kind::invisible)
        throw std::runtime_error("QSA tree root with no prefix resolved incorrectly");
}

template<class Fn>
void expect_rejection(Fn call) {
    try { call(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid QSA tree input accepted");
}

void test_invalid() {
    using sm120::qwen4_qsa_tree_detail::prepare;
    constexpr int wrong_parent[]{-1, 0, 2};
    constexpr int chain[]{-1, 0, 1};
    constexpr size_t logical[]{101, 102, 103};
    constexpr size_t skipped_position[]{101, 102, 104};
    constexpr Qwen4QsaTreeQuery valid[]{{2, 100}};
    constexpr Qwen4QsaTreeQuery unaligned[]{{1, 101}};
    constexpr Qwen4QsaTreeQuery future[]{{1, 104}};
    constexpr Qwen4QsaTreeQuery absent_node[]{{3, 100}};
    expect_rejection([&] { (void)prepare(101, wrong_parent, logical, valid); });
    expect_rejection([&] { (void)prepare(101, chain, skipped_position, valid); });
    expect_rejection([&] { (void)prepare(101, chain, logical, unaligned); });
    expect_rejection([&] { (void)prepare(101, chain, logical, future); });
    expect_rejection([&] { (void)prepare(101, chain, logical, absent_node); });
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void test_device() {
    struct Output {
        Qwen4QsaTreeSource* data = nullptr;
        ~Output() { if (data) cudaFree(data); }
    } output;
    std::array<Qwen4QsaTreeSource, std::size(expected)> actual{};
    check(cudaMalloc(&output.data, sizeof(expected)));
    sm120::launch_qwen4_qsa_tree_sources(nullptr, 101, parents, positions, queries, output.data);
    check(cudaStreamSynchronize(nullptr));
    check(cudaMemcpy(actual.data(), output.data, sizeof(expected), cudaMemcpyDeviceToHost));
    compare(actual);
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 1 && (argc != 2 || std::string_view(argv[1]) != "--host-only"))
        throw std::invalid_argument("expected no arguments or --host-only");
    test_host();
    test_invalid();
    if (argc == 1) test_device();
    std::cout << "QSA tree source boundaries and sibling isolation " << (argc == 1 ? "CPU/CUDA" : "CPU")
              << " PASS\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
