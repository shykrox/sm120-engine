#include "../runtime/qwen4_head.hpp"

#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: test-qwen4-head FEYD89_PACK < residuals.f32 > head.f32\n";
        return 2;
    }
    try {
        sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
        const sm120::Qwen4Head head(pack);
        std::vector<float> residual(4 * pack.hidden_size());
        try {
            head.forward(std::span(residual).first(residual.size() - 1));
            throw std::logic_error("short HC residual was accepted");
        } catch (const std::runtime_error&) {
        }
        const auto bytes = static_cast<std::streamsize>(residual.size() * sizeof(float));
        while (std::cin.read(reinterpret_cast<char*>(residual.data()), bytes)) {
            const auto collapsed = head.collapse(residual);
            const auto logits = head.forward(residual);
            if (collapsed.size() != pack.hidden_size() || logits.size() != pack.vocab_size())
                throw std::runtime_error("unexpected Qwen4 head output size");
            for (const auto* result : {&collapsed, &logits})
                std::cout.write(reinterpret_cast<const char*>(result->data()),
                                result->size() * sizeof(float));
        }
        if (!std::cin.eof() || std::cin.gcount() != 0 || !std::cout)
            throw std::runtime_error("invalid Qwen4 head probe stream");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
