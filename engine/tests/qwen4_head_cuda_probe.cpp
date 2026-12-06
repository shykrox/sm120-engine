#include "../backends/qwen4_head_cuda.hpp"
#include "../runtime/qwen4_head.hpp"

#include <chrono>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: test-qwen4-head-cuda FEYD89_PACK < residuals.f32 > head.f32\n";
        return 2;
    }
    try {
        sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
        const sm120::Qwen4Head head(pack);
        sm120::Qwen4CudaHead cuda(head, 0);
        try {
            cuda.project({});
            throw std::logic_error("short CUDA Q6 input was accepted");
        } catch (const std::runtime_error&) {
        }
        std::vector<float> residual(4 * pack.hidden_size());
        const auto bytes = static_cast<std::streamsize>(residual.size() * sizeof(float));
        while (std::cin.read(reinterpret_cast<char*>(residual.data()), bytes)) {
            const auto collapsed = head.collapse(residual);
            const auto begin = std::chrono::steady_clock::now();
            const auto logits = cuda.project(collapsed);
            const auto elapsed = std::chrono::steady_clock::now() - begin;
            std::cerr << "CUDA Q6 projection ms " << std::chrono::duration<double, std::milli>(elapsed).count() << '\n';
            if (logits.size() != pack.vocab_size())
                throw std::runtime_error("unexpected Qwen4 CUDA logits size");
            for (const auto* result : {&collapsed, &logits})
                std::cout.write(reinterpret_cast<const char*>(result->data()),
                                result->size() * sizeof(float));
        }
        if (!std::cin.eof() || std::cin.gcount() != 0 || !std::cout)
            throw std::runtime_error("invalid Qwen4 CUDA head probe stream");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
