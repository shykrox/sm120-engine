#include "../backends/qwen4_head_cuda.hpp"
#include "../runtime/qwen4_inference.hpp"

#include <iostream>

namespace {

void expect_best(const std::optional<sm120::Qwen4CudaHeadBest>& actual,
                 std::span<const float> logits, const std::vector<bool>& mask, size_t offset) {
    size_t best = logits.size();
    for (size_t i = 0; i < logits.size(); ++i)
        if (mask[offset + i] && (best == logits.size() || logits[i] > logits[best]))
            best = i;
    if (best == logits.size()) {
        if (actual)
            throw std::runtime_error("CUDA head returned a masked token");
        return;
    }
    if (!actual || actual->id != offset + best || actual->logit != logits[best])
        throw std::runtime_error("CUDA head greedy differs from full shard logits");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("usage: test-qwen4-head-greedy FEYD89_PACK");
        sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
        const sm120::Qwen4Head head(pack);
        const sm120::Qwen4TokenPolicy policy(pack);
        sm120::Qwen4CpuGraph graph(pack, 1);
        const size_t vocab = pack.vocab_size(), half = vocab / 2;
        sm120::Qwen4CudaHead lower(head, 0, 0, half), upper(head, 1, half, vocab - half);
        lower.set_public_ids(policy.public_ids);
        upper.set_public_ids(policy.public_ids);

        for (const uint64_t id : {2229, 5631, 1725, 56485}) {
            const auto activation = head.collapse(graph.step(id));
            auto logits = lower.project(activation);
            const auto right = upper.project(activation);
            const auto a = lower.greedy(activation), b = upper.greedy(activation);
            expect_best(a, logits, policy.public_ids, 0);
            expect_best(b, right, policy.public_ids, half);
            logits.insert(logits.end(), right.begin(), right.end());
            if (!a || !b || policy.greedy(logits) != (a->logit >= b->logit ? a->id : b->id))
                throw std::runtime_error("CUDA shard merge differs from public greedy");
            std::cout << "token=" << id << " lower=" << a->id << " upper=" << b->id
                      << " global=" << policy.greedy(logits) << '\n';
        }

        std::vector<bool> mask(vocab);
        mask[half + 1] = mask[half + 4] = true;
        lower.set_public_ids(mask);
        upper.set_public_ids(mask);
        std::vector<float> zero(pack.hidden_size());
        expect_best(lower.greedy(zero), lower.project(zero), mask, 0);
        expect_best(upper.greedy(zero), upper.project(zero), mask, half);
        zero.front() = std::numeric_limits<float>::quiet_NaN();
        bool rejected_nonfinite = false;
        try {
            lower.greedy(zero);
        } catch (const std::runtime_error&) {
            rejected_nonfinite = true;
        }
        if (!rejected_nonfinite)
            throw std::runtime_error("CUDA head accepted a masked nonfinite logit");
        std::cout << "empty mask, tied nonzero-offset IDs and masked nonfinite logit PASS\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
