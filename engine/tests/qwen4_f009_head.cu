#include "../backends/qwen4_head_cuda.hpp"
#include "../backends/qwen4_hc_cuda.hpp"
#include "../runtime/qwen4_inference.hpp"

#include <cuda_runtime.h>

#include <cstring>
#include <iostream>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

bool same_bits(std::span<const float> a, std::span<const float> b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}

class DeviceResidual {
    float* buffer_ = nullptr;
    cudaEvent_t ready_ = nullptr;

public:
    explicit DeviceResidual(size_t size) {
        check(cudaSetDevice(1));
        check(cudaMalloc(&buffer_, size * sizeof(float)));
        const auto status = cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming);
        if (status != cudaSuccess)
            cudaFree(buffer_);
        check(status);
    }

    ~DeviceResidual() {
        cudaEventDestroy(ready_);
        cudaFree(buffer_);
    }

    sm120::Qwen4DeviceActivation upload(std::span<const float> values) const {
        check(cudaMemcpy(buffer_, values.data(), values.size_bytes(), cudaMemcpyHostToDevice));
        check(cudaEventRecord(ready_));
        return {buffer_, values.size(), 1, ready_};
    }
};

} // namespace

int main(int argc, char** argv) try {
    require(argc == 2, "usage: test-qwen4-f009-head FEYD89_PACK");
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    const sm120::Qwen4Head head(pack);
    const sm120::Qwen4TokenPolicy policy(pack);
    const size_t vocab = pack.vocab_size(), half = vocab / 2;
    sm120::Qwen4CpuGraph graph(pack, 1);
    sm120::Qwen4CudaHead lower(head, 0, 0, half), upper(head, 1, half, vocab - half);
    lower.set_public_ids(policy.public_ids);
    upper.set_public_ids(policy.public_ids);
    upper.enable_resident(lower);
    const size_t hidden = pack.hidden_size();
    const DeviceResidual device_residual(4 * hidden);

    for (const uint64_t id : {2229, 5631, 1725, 56485}) {
        const auto residual = graph.step(id);
        const auto uploaded = device_residual.upload(residual);
        const auto expected = head.collapse(residual);
        const auto view = upper.collapse_device(uploaded);
        std::vector<float> activation(hidden);
        check(cudaEventSynchronize(static_cast<cudaEvent_t>(view.ready)));
        check(cudaMemcpy(activation.data(), view.data, activation.size() * sizeof(float), cudaMemcpyDeviceToHost));
        require(same_bits(activation, expected), "resident HC activation differs from F008");

        auto logits = lower.project(expected);
        const auto tail = upper.project(expected);
        logits.insert(logits.end(), tail.begin(), tail.end());
        const auto full = upper.evaluate_resident(uploaded, lower, false);
        require(same_bits(full.logits, logits), "resident Q6 logits differ from F008");

        const uint64_t token = policy.greedy(logits);
        const auto greedy = upper.evaluate_resident(uploaded, lower, true);
        require(greedy.best && greedy.best->id == token && greedy.best->logit == logits[token] &&
                greedy.logits.empty(), "resident greedy differs from F008");
        const auto eos = upper.evaluate_resident(uploaded, lower, true, std::span{&token, 1});
        require(eos.best && eos.best->id == token && same_bits(eos.logits, logits),
                "resident greedy EOS lost the final logits");
    }

    std::vector<float> zero(4 * hidden);
    const auto uploaded = device_residual.upload(zero);
    std::vector<bool> mask(vocab);
    mask[1] = mask[half + 1] = mask[half + 4] = true;
    lower.set_public_ids(mask);
    upper.set_public_ids(mask);
    auto tied = upper.evaluate_resident(uploaded, lower, true);
    require(tied.best && tied.best->id == 1 && tied.best->logit == 0.0f,
            "resident global tie did not choose the first public ID");
    mask[1] = false;
    lower.set_public_ids(mask);
    tied = upper.evaluate_resident(uploaded, lower, true);
    require(tied.best && tied.best->id == half + 1, "resident shard tie used the wrong offset or mask");

    mask[half + 1] = mask[half + 4] = false;
    upper.set_public_ids(mask);
    bool empty_rejected = false;
    try {
        upper.evaluate_resident(uploaded, lower, true);
    } catch (const std::logic_error&) {
        empty_rejected = true;
    }
    require(empty_rejected, "resident greedy accepted empty public vocabulary");

    zero.front() = std::numeric_limits<float>::quiet_NaN();
    for (const bool greedy : {false, true}) {
        bool invalid_rejected = false;
        try {
            upper.evaluate_resident(device_residual.upload(zero), lower, greedy);
        } catch (const std::runtime_error& error) {
            invalid_rejected = std::string_view(error.what()) == "invalid Qwen4 head residual";
        }
        require(invalid_rejected, "resident head failed to reject nonfinite residual");
    }
    std::cout << "resident HC bits, Q6 logits, masks, ties, EOS and invalid residual PASS\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
