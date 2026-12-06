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

bool same_bits(std::span<const float> expected, std::span<const float> actual) {
    return std::ranges::equal(expected, actual, [](float left, float right) {
        return std::bit_cast<uint32_t>(left) == std::bit_cast<uint32_t>(right);
    });
}

int resident_ranks(sm120::Qwen4Weights& pack, size_t depth, bool aggregate, bool load_only) {
    std::array<std::vector<size_t>, 2> layers;
    for (size_t layer = 0; layer < depth; ++layer)
        layers[layer % 2].push_back(layer);
    sm120::Qwen4CudaExperts resident0(pack, 0, layers[0], aggregate);
    sm120::Qwen4CudaExperts resident1(pack, 1, layers[1], aggregate);
    const std::array residents{&resident0, &resident1};
    constexpr size_t feyd89_bank_bytes_per_layer = 452987904;
    for (size_t rank = 0; rank < residents.size(); ++rank) {
        const auto& traffic = residents[rank]->traffic();
        const auto expected = layers[rank].size() * feyd89_bank_bytes_per_layer;
        if (traffic.resident_bytes != expected || traffic.load_packed_bytes_read != expected ||
            traffic.load_weight_h2d_bytes != expected)
            throw std::runtime_error("Qwen4 resident bank load disagrees with the Feyd89 inventory");
    }

    size_t positions = 0;
    if (!load_only) {
        sm120::Qwen4CudaExperts stage0(pack, 0), stage1(pack, 1);
        sm120::Qwen4CpuGraph staged(pack, depth, &stage0, &stage1);
        sm120::Qwen4CpuGraph resident(pack, depth, &resident0, &resident1);
        struct Layer {
            std::vector<float> ffn_input;
            sm120::Qwen4MoeResult moe;
            std::vector<float> residual;
        };
        std::vector<Layer> expected(depth);
        for (const auto token : {2229, 5631, 1725, 56485, 13}) {
            staged.step(token, [&](size_t layer, const auto& trace, const auto& moe, const auto& residual) {
                expected[layer] = {trace.ffn_input, moe, residual};
            });
            resident.step(token, [&](size_t layer, const auto& trace, const auto& moe, const auto& residual) {
                const auto& reference = expected[layer];
                if (!same_bits(trace.ffn_input, reference.ffn_input) || moe.expert_ids != reference.moe.expert_ids ||
                    !same_bits(moe.logits, reference.moe.logits) ||
                    !same_bits(moe.expert_weights, reference.moe.expert_weights) ||
                    !same_bits(moe.routed, reference.moe.routed) || !same_bits(moe.shared, reference.moe.shared) ||
                    !same_bits(moe.output, reference.moe.output) || !same_bits(residual, reference.residual) ||
                    moe.routed_nvfp4_bytes_read != 0 ||
                    moe.packed_bytes_read != reference.moe.packed_bytes_read - reference.moe.routed_nvfp4_bytes_read)
                    throw std::runtime_error("Qwen4 resident parity failed at position " +
                                             std::to_string(positions) + " layer " + std::to_string(layer));
            });
            ++positions;
        }
    }
    const auto& config = pack.configuration();
    const auto top_k = config.at("num_experts_per_tok").integer();
    const auto hidden = config.at("hidden_size").integer();
    const auto intermediate = config.at("moe_intermediate_size").integer();
    std::cout << "{\"layers\":" << depth << ",\"positions\":" << positions << ",\"ranks\":[";
    for (size_t rank = 0; rank < residents.size(); ++rank) {
        const auto& traffic = residents[rank]->traffic();
        const auto layer_calls = layers[rank].size() * positions;
        const auto activation = aggregate ? layer_calls * hidden * 2
                                          : layer_calls * top_k * (2 * hidden + intermediate) * 2;
        const auto output = aggregate ? layer_calls * hidden * 4
                                      : layer_calls * top_k * (2 * intermediate + hidden) * 4;
        if (traffic.weight_h2d_bytes != 0 || traffic.projections != layer_calls * top_k * 3 ||
            traffic.activation_h2d_bytes != activation || traffic.output_d2h_bytes != output ||
            traffic.routed_layers != (aggregate ? layer_calls : 0) ||
            traffic.routing_h2d_bytes != (aggregate ? layer_calls * top_k * 8 : 0))
            throw std::runtime_error("Qwen4 resident transfer count disagrees with the selected path");
        std::cout << (rank ? "," : "") << "{\"rank\":" << rank
                  << ",\"resident_bytes\":" << traffic.resident_bytes
                  << ",\"weight_h2d_bytes\":" << traffic.weight_h2d_bytes
                  << ",\"activation_h2d_bytes\":" << traffic.activation_h2d_bytes
                  << ",\"routing_h2d_bytes\":" << traffic.routing_h2d_bytes
                  << ",\"output_d2h_bytes\":" << traffic.output_d2h_bytes
                  << ",\"projections\":" << traffic.projections << '}';
    }
    std::cout << "]}\n";
    return 0;
}

} // namespace

int main(int argc, char** argv) try {
    const std::string_view mode = argc == 3 ? argv[2] : "";
    const bool check_resident = mode == "--resident";
    const bool check_ranks = mode == "--resident-4" || mode == "--resident-routed" || mode == "--resident-load";
    if (argc != 2 && !check_resident && !check_ranks)
        throw std::runtime_error(
            "usage: test-qwen4-experts-cuda FEYD89_PACK [--resident|--resident-4|--resident-routed|--resident-load]");
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    if (check_ranks)
        return resident_ranks(pack, mode == "--resident-load" ? 40 : 4,
                              mode == "--resident-routed", mode == "--resident-load");
    CountedProjection projection(pack);
    sm120::Qwen4CpuGraph cpu(pack, 1), cuda(pack, 1, &projection);
    std::unique_ptr<sm120::Qwen4CudaExperts> resident;
    std::unique_ptr<sm120::Qwen4CpuGraph> resident_graph;
    if (check_resident) {
        const std::array<size_t, 1> layers{0};
        resident = std::make_unique<sm120::Qwen4CudaExperts>(pack, 0, layers);
        resident_graph = std::make_unique<sm120::Qwen4CpuGraph>(pack, 1, resident.get());
        const auto& traffic = resident->traffic();
        if (traffic.resident_bytes == 0 || traffic.resident_bytes != traffic.load_packed_bytes_read ||
            traffic.resident_bytes != traffic.load_weight_h2d_bytes)
            throw std::runtime_error("Qwen4 CUDA resident load bytes do not match");
    }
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
        if (resident_graph) {
            sm120::Qwen4MoeResult resident_moe;
            const auto prior_projections = resident->traffic().projections;
            const auto resident_residual = resident_graph->step(tokens[i],
                [&](size_t, const auto&, const auto& moe, const auto&) { resident_moe = moe; });
            const auto& traffic = resident->traffic();
            if (resident_moe.expert_ids != actual.expert_ids ||
                !same_bits(resident_moe.expert_weights, actual.expert_weights) ||
                !same_bits(resident_moe.routed, actual.routed) || !same_bits(resident_moe.output, actual.output) ||
                !same_bits(resident_residual, cuda_residual) || resident_moe.routed_nvfp4_bytes_read != 0 ||
                resident_moe.packed_bytes_read != actual.packed_bytes_read - actual.routed_nvfp4_bytes_read ||
                traffic.weight_h2d_bytes != 0 || traffic.projections - prior_projections != actual.expert_ids.size() * 3)
                throw std::runtime_error("Qwen4 CUDA resident path changed the staging contract");
        }
        std::cout << (i ? ",\n" : "") << "  {\"token\":" << tokens[i]
                  << ",\"device_projections\":" << projection.calls - before
                  << ",\"routed_nvfp4_bytes\":" << actual.routed_nvfp4_bytes_read
                  << ",\"routed_max_abs\":" << routed_error
                  << ",\"output_max_abs\":" << output_error
                  << ",\"residual_max_abs\":" << residual_error;
        if (resident)
            std::cout << ",\"resident_bitwise_equal\":true,\"resident_weight_h2d_bytes\":"
                      << resident->traffic().weight_h2d_bytes;
        std::cout << '}';
    }
    std::cout << "\n]\n";
} catch (const std::exception& exception) {
    std::cerr << exception.what() << '\n';
    return 1;
}
