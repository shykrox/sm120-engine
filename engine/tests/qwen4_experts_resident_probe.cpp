#include "../moe/qwen4_experts.hpp"

#include <iostream>

namespace {

class ResidentSpy final : public sm120::Qwen4Nvfp4Projection {
public:
    using Term = sm120::Qwen4ExpertTerm;
    std::vector<std::pair<size_t, Term>> calls;

    bool uses_resident_weights() const noexcept override { return true; }

    std::vector<float> project(const sm120::Qwen4Nvfp4Matrix&, std::span<const float>) override {
        throw std::runtime_error("resident forward entered host projection path");
    }

    std::vector<float> project_resident(size_t layer, size_t expert, Term term,
                                        std::span<const float> input) override {
        if (layer != 0 || input.size() != (term == Term::down ? 128 : 256))
            throw std::runtime_error("unexpected resident projection geometry");
        calls.emplace_back(expert, term);
        return std::vector<float>(term == Term::down ? 256 : 128);
    }
};

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2)
        throw std::runtime_error("usage: qwen4-experts-resident-probe SYNTHETIC_PACK");
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    sm120::Qwen4Experts experts(pack);
    ResidentSpy resident;
    std::vector<float> basis(256);
    basis[37] = 1;
    const auto staged = experts.forward(basis);
    const auto result = experts.forward(basis, &resident);
    using Term = ResidentSpy::Term;
    const std::vector<std::pair<size_t, Term>> expected{
        {2, Term::gate}, {2, Term::up}, {2, Term::down},
        {0, Term::gate}, {0, Term::up}, {0, Term::down}};
    if (resident.calls != expected || result.expert_ids != staged.expert_ids ||
        result.expert_weights != staged.expert_weights || result.shared != staged.shared ||
        result.routed_nvfp4_bytes_read != 0 ||
        result.packed_bytes_read != staged.packed_bytes_read - staged.routed_nvfp4_bytes_read)
        throw std::runtime_error("resident routing or host read accounting changed");
    std::cout << "resident MoE dispatch and host read accounting passed\n";
} catch (const std::exception& exception) {
    std::cerr << exception.what() << '\n';
    return 1;
}
