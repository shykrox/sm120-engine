#include "../backends/qwen4_experts_cuda.hpp"
#include "../runtime/qwen4_inference.hpp"

#include <iostream>

namespace {

class CountedProjection final : public sm120::Qwen4Nvfp4Projection {
    sm120::Qwen4CudaExperts device_;

public:
    size_t calls = 0;

    explicit CountedProjection(const sm120::Qwen4Weights& pack) : device_(pack, 0) {}

    std::vector<float> project(const sm120::Qwen4Nvfp4Matrix& matrix,
                               std::span<const float> input) override {
        ++calls;
        return device_.project(matrix, input);
    }
};

float max_error(std::span<const float> expected, std::span<const float> actual) {
    if (expected.size() != actual.size())
        throw std::runtime_error("Qwen4 CUDA result has a different shape");
    float error = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i]))
            throw std::runtime_error("Qwen4 CUDA result is not finite");
        error = std::max(error, std::abs(expected[i] - actual[i]));
    }
    return error;
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2)
        throw std::runtime_error("usage: test-qwen4-experts-cuda FEYD89_PACK");
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    CountedProjection projection(pack);
    sm120::Qwen4CpuGraph cpu(pack, 1), cuda(pack, 1, &projection);
    const std::array tokens{2229, 5631, 1725, 56485, 13};
    std::cout << "[\n";
    for (size_t i = 0; i < tokens.size(); ++i) {
        sm120::Qwen4MoeResult expected, actual;
        std::vector<float> cpu_input, cuda_input;
        const auto expected_residual = cpu.step(tokens[i], [&](size_t, const auto& trace, const auto& moe, const auto&) {
            cpu_input = trace.ffn_input;
            expected = moe;
        });
        const auto before = projection.calls;
        const auto cuda_residual = cuda.step(tokens[i], [&](size_t, const auto& trace, const auto& moe, const auto&) {
            cuda_input = trace.ffn_input;
            actual = moe;
        });
        if (cpu_input != cuda_input || projection.calls - before != actual.expert_ids.size() * 3 ||
            actual.expert_ids != expected.expert_ids || actual.logits != expected.logits ||
            actual.expert_weights != expected.expert_weights || actual.shared != expected.shared ||
            actual.shared_weight != expected.shared_weight ||
            actual.packed_bytes_read != expected.packed_bytes_read ||
            actual.routed_nvfp4_bytes_read != expected.routed_nvfp4_bytes_read)
            throw std::runtime_error("Qwen4 CUDA MoE changed routing, shared expert, or reads");
        const auto routed_error = max_error(expected.routed, actual.routed);
        const auto output_error = max_error(expected.output, actual.output);
        const auto residual_error = max_error(expected_residual, cuda_residual);
        if (routed_error > 0.001f || output_error > 0.001f || residual_error > 0.001f)
            throw std::runtime_error("Qwen4 CUDA MoE exceeds CPU error limits");
        std::cout << (i ? ",\n" : "") << "  {\"token\":" << tokens[i]
                  << ",\"device_projections\":" << projection.calls - before
                  << ",\"routed_nvfp4_bytes\":" << actual.routed_nvfp4_bytes_read
                  << ",\"routed_max_abs\":" << routed_error
                  << ",\"output_max_abs\":" << output_error
                  << ",\"residual_max_abs\":" << residual_error << '}';
    }
    std::cout << "\n]\n";
} catch (const std::exception& exception) {
    std::cerr << exception.what() << '\n';
    return 1;
}
