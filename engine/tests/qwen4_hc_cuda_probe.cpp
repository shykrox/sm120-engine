#include "../runtime/qwen4_block.hpp"

#include <iostream>

namespace {

void compare(const char* boundary, std::span<const float> expected, std::span<const float> actual) {
    if (expected.size() != actual.size())
        throw std::runtime_error(std::string(boundary) + " shape mismatch");
    double squared_error = 0, squared_reference = 0, largest = 0;
    size_t different = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        const double difference = double(actual[i]) - expected[i];
        if (!std::isfinite(difference))
            throw std::runtime_error(std::string(boundary) + " contains a nonfinite value");
        different += difference != 0;
        largest = std::max(largest, std::abs(difference));
        squared_error += difference * difference;
        squared_reference += double(expected[i]) * expected[i];
    }
    const double relative_l2 = squared_reference ? std::sqrt(squared_error / squared_reference) :
                                                   std::sqrt(squared_error);
    std::cout << boundary << " max_abs=" << largest << " relative_l2=" << relative_l2
              << " different=" << different << " elements=" << expected.size() << '\n';
    if (relative_l2 > 0.0015)
        throw std::runtime_error(std::string(boundary) + " exceeded the relative L2 limit");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: test-qwen4-hc-cuda FEYD89_PACK DEVICE LAYER\n";
        return 2;
    }
    try {
        sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
        const auto layer = std::stoul(argv[3]);
        sm120::Qwen4Block cpu(pack, layer), gpu(pack, layer);
        gpu.use_cuda_hc(std::stoi(argv[2]));
        const auto attention = [](const auto& hidden) { return hidden; };
        for (const uint64_t id : {2229, 5631, 1725, 56485, 0}) {
            auto residual = cpu.embed(id);
            if (id == 0)
                std::ranges::fill(residual, 0.0f);
            std::cout << "layer=" << layer << " device=" << argv[2] << " id=" << id << '\n';
            auto expected = cpu.step_residual(residual, attention);
            auto actual = gpu.step_residual(residual, attention);
            compare("attention_input", expected.attention_input, actual.attention_input);
            compare("attention_inject", expected.attention_inject, actual.attention_inject);
            compare("attention_residual", expected.attention_residual, actual.attention_residual);
            compare("ffn_input", expected.ffn_input, actual.ffn_input);
            compare("ffn_inject", expected.ffn_inject, actual.ffn_inject);

            // Exercise the standalone FFN combine with identical inputs and nonzero output.
            auto gpu_residual = expected.attention_residual;
            const std::vector<float> output(pack.hidden_size(), 0.03125f);
            gpu.combine(gpu_residual, expected.ffn_inject, output);
            cpu.combine(expected.attention_residual, expected.ffn_inject, output);
            compare("ffn_combine", expected.attention_residual, gpu_residual);
            if (gpu_residual != expected.attention_residual)
                throw std::runtime_error("identical operands must yield bitwise equal FFN combine");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
