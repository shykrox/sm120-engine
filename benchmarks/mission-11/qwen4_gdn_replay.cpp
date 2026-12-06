#include "runtime/qwen4_block.hpp"
#include "moe/qwen4_experts.hpp"

#include <iomanip>
#include <iostream>

namespace {

template <class T>
void array(const std::vector<T>& values) {
    std::cout << '[';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << values[i];
    }
    std::cout << ']';
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3) throw std::invalid_argument("usage: gdn-replay PACK LAYER < residuals.f32");
        static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
        sm120::Qwen4Weights weights(argv[1], sm120::Qwen4Weights::Tensor::embedding);
        const auto layer = std::stoul(argv[2]);
        sm120::Qwen4Block block(weights, layer);
        if (!block.is_gdn()) throw std::invalid_argument("replay requires a GDN layer");
        sm120::Qwen4Experts experts(weights, layer);
        const auto width = weights.hidden_size() * weights.configuration().at("hc_count").integer();
        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
        for (size_t position = 0; std::cin.peek() != std::char_traits<char>::eof(); ++position) {
            std::vector<float> input(width);
            if (!std::cin.read(reinterpret_cast<char*>(input.data()), width * sizeof(float)))
                throw std::runtime_error("incomplete GDN replay residual");
            if (!std::ranges::all_of(input, [](float x) { return std::isfinite(x); }))
                throw std::runtime_error("non-finite GDN replay residual");
            auto trace = block.step_residual(std::move(input), [](auto) -> std::vector<float> {
                throw std::logic_error("unexpected attention callback in GDN replay");
            });
            const auto moe = experts.forward(trace.ffn_input);
            block.combine(trace.attention_residual, trace.ffn_inject, moe.output);
            std::cout << "{\"position\":" << position << ",\"gdn_state_l2\":" << trace.gdn_state_l2
                      << ",\"experts\":";
            array(moe.expert_ids);
            std::cout << ",\"router_logits\":";
            array(moe.logits);
            std::cout << ",\"residual\":";
            array(trace.attention_residual);
            std::cout << "}\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
