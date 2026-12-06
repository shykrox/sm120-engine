#include "../runtime/qwen4_inference.hpp"

#include <array>
#include <iomanip>
#include <iostream>

namespace {

size_t parse_size(std::string_view text) {
    size_t result = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), result);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("invalid QSA trace numeric argument");
    return result;
}

class CompareQsa {
    sm120::Qwen4Qsa reference_;
    const size_t layer_, count_, block_size_, budget_;
    size_t sampled_ = 0;
    size_t sparse_sampled_ = 0;
    bool selection_matches_ = true;

    template<class T>
    void compare(size_t position, const char* tensor,
                 const std::vector<T>& actual, const std::vector<T>& expected) {
        if (actual.size() != expected.size() || actual.empty())
            throw std::runtime_error(std::string("QSA trace shape mismatch for ") + tensor);
        size_t different = 0;
        size_t first = actual.size();
        double maximum = 0.0;
        for (size_t i = 0; i < actual.size(); ++i) {
            bool equal;
            if constexpr (std::is_same_v<T, float>) {
                if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]))
                    throw std::runtime_error(std::string("non-finite QSA trace values for ") + tensor);
                equal = std::bit_cast<uint32_t>(actual[i]) == std::bit_cast<uint32_t>(expected[i]);
                maximum = std::max(maximum, std::abs(double(actual[i]) - expected[i]));
            } else {
                equal = actual[i] == expected[i];
            }
            if (!equal) {
                ++different;
                first = std::min(first, i);
            }
        }
        std::cout << "{\"position\":" << position << ",\"layer\":" << layer_
                  << ",\"tensor\":\"" << tensor << "\",\"elements\":" << actual.size()
                  << ",\"different\":" << different << ",\"max_abs\":" << maximum;
        if (different)
            std::cout << ",\"first_index\":" << first << ",\"resident\":" << actual[first]
                      << ",\"reference\":" << expected[first];
        std::cout << "}\n";
        if constexpr (std::is_same_v<T, size_t>)
            selection_matches_ &= different == 0;
    }

public:
    CompareQsa(sm120::Qwen4Weights& pack, size_t layer, size_t count)
        : reference_(pack, layer, static_cast<int>(layer % 2)), layer_(layer), count_(count),
          block_size_(pack.configuration().at("indexer_compress_ratio").integer()),
          budget_(pack.configuration().at("indexer_budget").integer()) {
        reference_.use_grouped_q8();
        reference_.use_cuda_cache(static_cast<int>(layer % 2), count);
    }

    size_t layer() const noexcept { return layer_; }

    bool capture(size_t position) const noexcept {
        const auto visible = position + 1;
        const auto first_sparse = budget_ + block_size_;
        return position == 0 || position == 616 || visible == block_size_ || visible == count_ ||
               (visible >= budget_ && visible < first_sparse + block_size_ + 1);
    }

    void record(size_t position, sm120::Qwen4DeviceActivation input, sm120::Qwen4DeviceActivation output,
                sm120::Qwen4Qsa& qsa) {
        const auto mixed = sm120::Qwen4CudaDense::read_device_group(std::array{input}).front();
        if (!capture(position)) {
            reference_.forward(mixed);
            return;
        }
        const auto expected = reference_.trace_forward(mixed);
        auto actual = qsa.trace_device_tensors();
        actual.output = sm120::Qwen4CudaDense::read_device_group(std::array{output}).front();
        if (actual.position != position || expected.position != position)
            throw std::runtime_error("real QSA trace position mismatch");
        ++sampled_;
        compare(position, "query", actual.query, expected.query);
        compare(position, "key", actual.key, expected.key);
        compare(position, "value", actual.value, expected.value);
        compare(position, "index_key", actual.index_key, expected.index_key);
        compare(position, "gate", actual.gate, expected.gate);
        if ((position + 1) % block_size_ == 0) {
            compare(position, "pooled_key", actual.pooled_key, expected.pooled_key);
        } else if (!actual.pooled_key.empty() || !expected.pooled_key.empty()) {
            throw std::runtime_error("QSA trace published a partial index pool");
        }
        if ((position + 1) / block_size_ > budget_ / block_size_) {
            ++sparse_sampled_;
            compare(position, "index_query", actual.index_query, expected.index_query);
            compare(position, "block_scores", actual.block_scores, expected.block_scores);
        } else if (!actual.index_query.empty() || !actual.block_scores.empty() || !expected.block_scores.empty()) {
            throw std::runtime_error("resident QSA emitted sparse tensors in dense mode");
        }
        compare(position, "selected", actual.selected, expected.selected);
        compare(position, "attended", actual.attended, expected.attended);
        compare(position, "gated", actual.gated, expected.gated);
        compare(position, "output", actual.output, expected.output);
        if (!std::ranges::equal(qsa.transaction_state(), reference_.transaction_state()))
            throw std::runtime_error("real QSA trace pending index state mismatch");
    }

    bool finish() const {
        if (reference_.size() != count_ || !sampled_ || (count_ >= budget_ + block_size_ && !sparse_sampled_))
            throw std::runtime_error("real QSA trace did not cover the requested prefix");
        std::cout << "{\"positions\":" << count_ << ",\"layer\":" << layer_
                  << ",\"sampled\":" << sampled_ << ",\"sparse_sampled\":" << sparse_sampled_
                  << ",\"selection_matches\":" << std::boolalpha << selection_matches_ << "}\n";
        return selection_matches_;
    }
};

} // namespace

int main(int argc, char** argv) try {
    if (argc != 4) {
        std::cerr << "usage: test-qwen4-qsa-real-trace PACK LAYER POSITIONS\n";
        return 2;
    }
    constexpr size_t depth = 40;
    constexpr std::array<uint64_t, 17> ids{
        2229, 5631, 1725, 56485, 13, 1900, 5631, 1725, 56485, 13, 271, 13682, 59, 1272, 313, 220, 16};
    const auto layer = parse_size(argv[2]);
    const auto positions = parse_size(argv[3]);
    if (layer >= depth || !positions || positions > 4096)
        throw std::invalid_argument("QSA trace requires a valid layer and 1 to 4096 positions");
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    if (pack.configuration().at("num_hidden_layers").integer() != depth)
        throw std::invalid_argument("QSA trace requires the Qwen4 40-layer pack");
    CompareQsa compare(pack, layer, positions);
    std::array<std::vector<size_t>, 2> placement;
    for (size_t index = 0; index < depth; ++index)
        placement[index % 2].push_back(index);
    sm120::Qwen4CudaExperts rank0(pack, 0, placement[0], true);
    sm120::Qwen4CudaExperts rank1(pack, 1, placement[1], true);
    sm120::Qwen4CpuGraph graph(pack, depth, &rank0, &rank1, true, true, true, true);
    graph.use_cuda_recurrence_tp2(true);
    graph.use_cuda_hc_tp2(true);
    graph.use_cuda_device_route(true, true);
    graph.use_cuda_residuals();
    graph.use_cuda_gdn_device();
    graph.use_cuda_qsa_tp2(positions, true);
    for (size_t position = 0; position < positions; ++position)
        graph.step_resident(ids[position % ids.size()], &compare);
    return compare.finish() ? 0 : 1;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
