#include "../backends/qwen4_dflash2_cuda.hpp"
#include "../backends/qwen4_head_cuda.hpp"
#include "../runtime/qwen4_head.hpp"
#include "../speculative/dflash2_config.hpp"

#include <cuda_runtime.h>
#include <array>
#include <bit>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <type_traits>

using namespace sm120;

namespace {
struct PeerFault {
    int from, to;
    size_t bytes;
    std::string_view operation;
};

const PeerFault* pending_fault = nullptr;

void require(bool condition, std::string_view message) {
    if (!condition) throw std::runtime_error(std::string(message));
}

void check(cudaError_t status) { require(status == cudaSuccess, cudaGetErrorString(status)); }

void add_captures(Qwen4CudaDflash2& draft, const speculative::DFlash2Config& config, size_t count) {
    check(cudaSetDevice(0));
    float* raw_input = nullptr;
    check(cudaMalloc(&raw_input, config.hidden * sizeof(float)));
    const std::unique_ptr<float, decltype(&cudaFree)> input(raw_input, cudaFree);
    cudaEvent_t raw_ready = nullptr;
    check(cudaEventCreateWithFlags(&raw_ready, cudaEventDisableTiming));
    const std::unique_ptr<std::remove_pointer_t<cudaEvent_t>, decltype(&cudaEventDestroy)>
        ready(raw_ready, cudaEventDestroy);
    std::vector<float> values(config.hidden);
    for (size_t position = 0; position < count; ++position) {
        for (size_t boundary : config.boundaries) {
            for (size_t i = 0; i < values.size(); ++i)
                values[i] = float(int((i + boundary + 11 * position) % 37) - 18) / 32.0f;
            check(cudaMemcpy(input.get(), values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaEventRecord(ready.get()));
            draft.capture(boundary, position, {input.get(), values.size(), 0, ready.get()});
        }
    }
}

std::vector<std::vector<Qwen4Dflash2Candidate>> read_candidates(Qwen4CudaDflash2& draft,
        const std::vector<int>& proposals, int anchor, size_t top_k) {
    std::vector<std::vector<Qwen4Dflash2Candidate>> result;
    int predecessor = anchor;
    for (size_t slot = 0; slot < proposals.size(); ++slot) {
        auto candidates = draft.conditional_candidates(slot, predecessor);
        require(candidates.size() == top_k, "unexpected conditional candidate count");
        result.push_back(std::move(candidates));
        predecessor = proposals[slot];
    }
    return result;
}
} // namespace

extern "C" cudaError_t CUDARTAPI __real_cudaMemcpyPeerAsync(void*, int, const void*, int, size_t, cudaStream_t);
extern "C" cudaError_t CUDARTAPI __wrap_cudaMemcpyPeerAsync(void* dst, int to, const void* src, int from,
                                                            size_t bytes, cudaStream_t stream) {
    if (pending_fault && pending_fault->from == from && pending_fault->to == to && pending_fault->bytes == bytes) {
        pending_fault = nullptr;
        return cudaErrorInvalidValue;
    }
    return __real_cudaMemcpyPeerAsync(dst, to, src, from, bytes, stream);
}

int main(int argc, char** argv) try {
    require(argc == 4, "usage: test-qwen4-f023d-draft-p2p PACK BASALT CONFIG");
    require(setenv("SM120_F023C3_DRAFT_HEAD", "1", 1) == 0, "enable resident draft head");
    Qwen4Weights pack(argv[1], Qwen4Weights::Tensor::embedding);
    const auto json = detail::parse(detail::read_text(argv[3]));
    const auto config = speculative::DFlash2Config::read_qwen4(json, pack.hidden_size(), pack.vocab_size(), 40);
    const Model model(argv[2], 45359300608ULL, 790326352ULL, json);
    const Qwen4Head head(pack);
    const size_t rows = head.projection().rows;
    Qwen4CudaHead left(head, 0, 0, rows / 2), right(head, 1, rows / 2, rows - rows / 2);
    constexpr size_t position = 2;
    constexpr int anchor = 78768;
    Qwen4CudaDflash2 draft(pack, model, config, left, right, position + config.block_size, 0);
    add_captures(draft, config, position);
    draft.synchronize_prefix(position);

    const size_t slots = config.block_size - 1;
    const auto expected = draft.propose(anchor, position);
    require(expected.size() == slots && draft.traffic().draft_head_batches == 1, "missing resident baseline proposal");
    const auto expected_candidates = read_candidates(draft, expected, anchor, config.top_k);
    const auto expected_prefix = draft.prefix_cache(position);
    require(!expected_prefix.empty(), "missing materialized draft prefix");

    // The returned top-16 consists of an int ID and a float score for each candidate.
    const std::array faults{
        PeerFault{0, 1, slots * config.hidden * sizeof(float), "copy draft activation P2P"},
        PeerFault{1, 0, slots * config.top_k * (sizeof(int) + sizeof(float)), "copy peer draft top"},
        PeerFault{1, 0, sizeof(int), "copy peer draft status"},
    };
    for (const auto& fault : faults) {
        const auto traffic_before = draft.traffic();
        pending_fault = &fault;
        std::string error;
        try { (void)draft.propose(anchor, position); }
        catch (const std::runtime_error& failure) { error = failure.what(); }
        require(!pending_fault && error.starts_with(std::string(fault.operation) + ": "),
                "draft did not report the injected failure at " + std::string(fault.operation) + ": " + error);
        require(draft.traffic().draft_head_batches == traffic_before.draft_head_batches,
                "failed proposal counted as a completed resident batch");

        std::string candidate_error;
        try { (void)draft.conditional_candidates(0, anchor); }
        catch (const std::logic_error& failure) { candidate_error = failure.what(); }
        require(candidate_error == "DFlash2 conditional candidates require a current proposal",
                "failed proposal left stale conditional candidates visible");
        require(draft.prefix_cache(position) == expected_prefix, "failed proposal changed the valid draft prefix");

        const auto retry = draft.propose(anchor, position);
        require(retry == expected && draft.traffic().draft_head_batches == traffic_before.draft_head_batches + 1,
                "retry changed the resident proposal");
        require(draft.prefix_cache(position) == expected_prefix, "retry changed the valid draft prefix");
        const auto candidates = read_candidates(draft, retry, anchor, config.top_k);
        for (size_t slot = 0; slot < slots; ++slot) {
            for (size_t k = 0; k < config.top_k; ++k) {
                const auto& expected = expected_candidates[slot][k];
                const auto& actual = candidates[slot][k];
                require(expected.token == actual.token && std::bit_cast<uint64_t>(expected.log_probability) ==
                        std::bit_cast<uint64_t>(actual.log_probability), "retry changed a conditional candidate or score");
            }
        }
        std::cout << "draft.propose GPU" << fault.from << "->GPU" << fault.to << " " << fault.operation
                  << ": stale candidates rejected, retry and prefix KV bitwise equal PASS\n";
    }
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
