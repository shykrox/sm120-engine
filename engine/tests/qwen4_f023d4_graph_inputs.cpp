#include "../backends/qwen4_dflash2_cuda.hpp"
#include "../runtime/qwen4_ddtree.hpp"
#include "../runtime/qwen4_inference.hpp"
#include "../speculative/dflash2_config.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace sm120;
using Cache = std::vector<std::vector<unsigned char>>;

struct DraftTap final : Qwen4AttentionTap {
    Qwen4CudaDflash2& draft;
    std::span<const size_t> boundaries;

    DraftTap(Qwen4CudaDflash2& draft, std::span<const size_t> boundaries) : draft(draft), boundaries(boundaries) {}
    bool wants(size_t layer) const override { return std::ranges::binary_search(boundaries, layer); }
    void capture(size_t position, size_t layer, Qwen4DeviceActivation input) override {
        draft.capture(layer, position, input);
    }
};

struct LayerZeroTap final : Qwen4AttentionTap {
    std::vector<std::vector<float>> values;
    bool wants(size_t layer) const override { return layer == 0; }
    void capture(size_t, size_t, Qwen4DeviceActivation input) override {
        values.push_back(qwen4_download_activation(input));
    }
};

struct Observation {
    std::vector<float> residual, logits;
    Qwen4CpuGraph::Checkpoint state;
    Cache qsa;
};

bool equal_bits(std::span<const float> a, std::span<const float> b) {
    return std::ranges::equal(a, b, [](float x, float y) {
        return std::bit_cast<uint32_t>(x) == std::bit_cast<uint32_t>(y);
    });
}

void compare(const Observation& actual, const Observation& expected, const std::string& context) {
    if (!equal_bits(actual.residual, expected.residual))
        throw std::runtime_error(context + " residual differs");
    if (!equal_bits(actual.logits, expected.logits))
        throw std::runtime_error(context + " logits differ");
    if (!actual.state.bitwise_equivalent(expected.state))
        throw std::runtime_error(context + " checkpoint differs: " + actual.state.first_difference(expected.state));
    if (actual.qsa.size() != expected.qsa.size())
        throw std::runtime_error(context + " QSA cache count differs");
    for (size_t layer = 0; layer < actual.qsa.size(); ++layer)
        if (actual.qsa[layer] != expected.qsa[layer])
            throw std::runtime_error(context + " QSA cache differs at layer " + std::to_string(4 * layer + 3));
}

// Reconstruct from the parent links independently of the QSA layout masks.
std::vector<uint64_t> node_path(std::span<const speculative::ConditionalTreeNode> nodes, size_t node) {
    std::vector<uint64_t> path;
    for (size_t cursor = node;; cursor = nodes[cursor].parent) {
        path.push_back(nodes[cursor].token);
        if (!cursor)
            break;
    }
    std::ranges::reverse(path);
    return path;
}

// Tokenized code prompt from F023C1. Longer prefix cases repeat this fixture.
constexpr std::array<uint64_t, 14> prompt{7734, 264, 12654, 709, 421, 78161, 1330, 10300,
                                         11140, 321, 10033, 1141, 22373, 13};

size_t parse_prefix(int argc, char** argv) {
    if (argc == 4)
        return prompt.size();
    if (argc != 5 && (argc != 6 || std::string_view(argv[4]) != "--prefix"))
        throw std::invalid_argument("usage: test-qwen4-f023d-oracle PACK BASALT CONFIG [--prefix N]");
    size_t result = 0;
    const std::string_view input(argv[argc-1]);
    const auto parsed = std::from_chars(input.data(), input.data() + input.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != input.data() + input.size() || !result || result > 8192)
        throw std::invalid_argument("oracle prefix must be between 1 and 8192 tokens");
    return result;
}

} // namespace

int main(int argc, char** argv) try {
    constexpr size_t layers = 40, budget = 8, qsa_layers = 10;
    const size_t prefix = parse_prefix(argc, argv), capacity = prefix + 2 * budget;
    Qwen4Weights pack(argv[1], Qwen4Weights::Tensor::embedding);
    const auto config = detail::parse(detail::read_text(argv[3]));
    const auto draft_config = speculative::DFlash2Config::read_qwen4(config, pack.hidden_size(), pack.vocab_size(), layers);
    const Model model(argv[2], 45359300608ULL, 790326352ULL, config);

    std::array<std::vector<size_t>, 2> placement;
    for (size_t layer = 0; layer < layers; ++layer)
        placement[layer % 2].push_back(layer);
    Qwen4CudaExperts rank0(pack, 0, placement[0], true), rank1(pack, 1, placement[1], true);
    Qwen4CpuGraph graph(pack, layers, &rank0, &rank1, true, true, true, true);
    if (!graph.complete())
        throw std::runtime_error("oracle requires the complete 40-layer target");
    graph.use_cuda_recurrence_tp2(true);
    graph.use_cuda_hc_tp2(true);
    graph.use_cuda_device_route(true, true);
    graph.use_cuda_residuals();
    graph.use_cuda_gdn_device();
    graph.use_cuda_qsa_tp2(capacity, true);

    const Qwen4Head head(pack);
    const Qwen4TokenPolicy policy(pack);
    const size_t rows = head.projection().rows;
    Qwen4CudaHead left(head, 0, 0, rows / 2), right(head, 1, rows / 2, rows - rows / 2);
    const auto project = [&](const std::vector<float>& residual) {
        const auto activation = head.collapse(residual);
        auto logits = left.project(activation);
        const auto tail = right.project(activation);
        logits.insert(logits.end(), tail.begin(), tail.end());
        return logits;
    };
    const auto greedy = [&](const std::vector<float>& logits) { return uint64_t(policy.greedy(logits)); };
    const auto stop = [&](uint64_t token) { return std::ranges::find(policy.stop_ids, token) != policy.stop_ids.end(); };

    Qwen4CudaDflash2 draft(pack, model, draft_config, left, right, capacity, 0);
    DraftTap tap(draft, draft_config.boundaries);
    graph.set_attention_tap(&tap);
    std::vector<float> prefix_residual;
    for (size_t i = 0; i < prefix; ++i)
        prefix_residual = graph.step(prompt[i % prompt.size()]);
    draft.synchronize_prefix(graph.position());
    const auto prefix_logits = project(prefix_residual);
    const uint64_t anchor = greedy(prefix_logits);
    const auto tree = qwen4_build_dflash2_tree(draft, anchor, graph.position(), stop);
    graph.set_attention_tap(nullptr);
    if (tree.nodes.size() != budget)
        throw std::runtime_error("draft did not produce the eight-node oracle fixture");
    auto root = graph.checkpoint();
    const auto root_qsa = graph.read_valid_qsa_caches();
    std::vector<uint64_t> tree_tokens;
    for (const auto& node : tree.nodes) tree_tokens.push_back(node.token);
    const auto first_inputs = graph.tree_layer0_hc_inputs(tree_tokens);
    if (first_inputs.size() != tree_tokens.size() || graph.position() != prefix ||
        !root.bitwise_equivalent(graph.checkpoint()) || graph.read_valid_qsa_caches() != root_qsa)
        throw std::runtime_error("read-only tree inputs changed committed prefix");
    auto invalid_tokens = tree_tokens;
    invalid_tokens.back() = UINT64_MAX;
    bool rejected = false;
    try { (void)graph.tree_layer0_hc_inputs(invalid_tokens); }
    catch (const std::exception&) { rejected = true; }
    if (!rejected || graph.position() != prefix || !root.bitwise_equivalent(graph.checkpoint()) || graph.read_valid_qsa_caches() != root_qsa)
        throw std::runtime_error("failed tree input preparation changed committed prefix");
    if (root_qsa.size() != qsa_layers)
        throw std::runtime_error("oracle requires all ten QSA layers");

    const auto observe = [&](std::vector<float> residual) {
        auto logits = project(residual);
        return Observation{std::move(residual), std::move(logits), graph.checkpoint(), graph.read_valid_qsa_caches()};
    };
    const auto replay = [&](std::span<const uint64_t> path) {
        // All tested forwards append after the same immutable prefix.
        graph.restore_benchmark_prefix(root);
        std::vector<float> residual;
        for (auto token : path)
            residual = graph.step(token);
        return observe(std::move(residual));
    };

    for (size_t node = 0; node < budget; ++node) {
        LayerZeroTap capture;
        graph.restore_benchmark_prefix(root);
        graph.set_attention_tap(&capture);
        for (auto token : node_path(tree.nodes, node)) graph.step(token);
        graph.set_attention_tap(nullptr);
        if (capture.values.empty() || !equal_bits(capture.values.back(), first_inputs[node]))
            throw std::runtime_error("tree layer-zero input differs from real forward at node " + std::to_string(node));
    }
    graph.restore_benchmark_prefix(root);
    if (graph.read_valid_qsa_caches() != root_qsa)
        throw std::runtime_error("tree input probe changed QSA prefix");
    std::vector<Observation> expected;
    std::vector<uint64_t> predictions;
    expected.reserve(budget);
    predictions.reserve(budget);
    for (size_t node = 0; node < budget; ++node) {
        expected.push_back(replay(node_path(tree.nodes, node)));
        predictions.push_back(greedy(expected.back().logits));
    }
    for (size_t node = budget; node-- > 0;) {
        const auto actual = replay(node_path(tree.nodes, node));
        compare(actual, expected[node], "node " + std::to_string(node));
    }
    expected.clear();

    const auto selected = speculative::select_tree_greedy(tree.nodes, anchor, predictions, stop);
    std::vector<uint64_t> selected_ids;
    for (size_t node : selected.path)
        selected_ids.push_back(tree.nodes[node].token);
    if (selected.correction)
        selected_ids.push_back(*selected.correction);
    if (selected_ids.empty())
        throw std::runtime_error("tree oracle did not emit the target anchor");
    const auto replayed = replay(selected_ids);

    graph.restore_benchmark_prefix(root);
    if (graph.read_valid_qsa_caches() != root_qsa)
        throw std::runtime_error("tree oracle overwrote the committed QSA prefix");
    std::vector<uint64_t> greedy_ids;
    auto logits = prefix_logits;
    auto residual = prefix_residual;
    for (size_t i = 0; i < selected_ids.size(); ++i) {
        const auto token = greedy(logits);
        greedy_ids.push_back(token);
        residual = graph.step(token);
        logits = project(residual);
        if (stop(token))
            break;
    }
    if (selected_ids != greedy_ids)
        throw std::runtime_error("tree selection and correction differ from target greedy IDs");
    const Observation actual{std::move(residual), std::move(logits), graph.checkpoint(), graph.read_valid_qsa_caches()};
    compare(actual, replayed, "final greedy replay");
    std::cout << "F023D4_LAYER0_INPUTS prefix=" << prefix << " nodes=" << budget
              << " orders=forward,reverse layers=" << layers << " qsa_layers=" << qsa_layers
              << " accepted=" << selected.path.size() << " emitted=" << selected_ids.size()
              << " correction=" << selected.correction.has_value() << " bitwise=1 PASS\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
