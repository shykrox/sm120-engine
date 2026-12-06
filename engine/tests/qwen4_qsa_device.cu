#include "../runtime/qwen4_qsa.hpp"

#include <cuda_runtime.h>

#include <array>
#include <iostream>
#include <string_view>

namespace {

int peer_copies_before_failure = -1;

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

struct Activation {
    float* data = nullptr;
    cudaEvent_t ready = nullptr;

    ~Activation() {
        cudaEventDestroy(ready);
        cudaFree(data);
    }
};

} // namespace

extern "C" cudaError_t __real_cudaMemcpyPeerAsync(void*, int, const void*, int, size_t, cudaStream_t);

extern "C" cudaError_t __wrap_cudaMemcpyPeerAsync(void* destination, int destination_device, const void* source,
                                                  int source_device, size_t bytes, cudaStream_t stream) {
    if (peer_copies_before_failure >= 0 && peer_copies_before_failure-- == 0)
        return cudaErrorInvalidValue;
    return __real_cudaMemcpyPeerAsync(destination, destination_device, source, source_device, bytes, stream);
}

int main(int argc, char** argv) try {
    if (argc < 2)
        return 2;
    bool quick = false, tp2 = false;
    for (int i = 2; i < argc; ++i) {
        const std::string_view option(argv[i]);
        if (option == "--quick" && !quick)
            quick = true;
        else if (option == "--tp2" && !tp2)
            tp2 = true;
        else
            return 2;
    }
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    constexpr size_t layer = 3;
    const size_t end = quick ? 8 : 2060;
    for (const int device : {0, 1}) {
        check(cudaSetDevice(device));
        sm120::Qwen4Qsa reference(pack, layer, device), resident(pack, layer, device, tp2);
        reference.use_grouped_q8();
        reference.use_cuda_cache(device, end);
        resident.use_grouped_q8();
        resident.use_cuda_cache(device, end, true);
        Activation activation;
        check(cudaMalloc(&activation.data, pack.hidden_size() * sizeof(float)));
        check(cudaEventCreateWithFlags(&activation.ready, cudaEventDisableTiming));
        constexpr std::array ids{2229, 5631, 1725, 56485, 13, 1900, 5631, 1725, 56485, 13};
        const auto embedding = [&](size_t position) {
            auto row = pack.embedding_row(ids[position % ids.size()]);
            for (float& value : row) {
                const auto bits = std::bit_cast<uint32_t>(value);
                value = std::bit_cast<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
            }
            return row;
        };
        const auto run_resident = [&](const std::vector<float>& input) {
            check(cudaMemcpy(activation.data, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
            check(cudaEventRecord(activation.ready));
            const auto view = resident.forward_device({activation.data, input.size(), device, activation.ready});
            return sm120::Qwen4CudaDense::read_device_group(std::array{view}).front();
        };
        const auto compare = [&](size_t position, const auto& actual, const auto& expected) {
            if (actual != expected)
                throw std::runtime_error("resident QSA differs on device " + std::to_string(device) +
                                         " at position " + std::to_string(position));
        };
        if (tp2) {
            // Fail the second gather after both ranks were submitted and the first copy was queued.
            peer_copies_before_failure = 2;
            bool rejected = false;
            try {
                run_resident(embedding(0));
            } catch (const std::runtime_error& error) {
                rejected = std::string_view(error.what()).starts_with("gather QSA TP2 peer rows");
            }
            if (!rejected || resident.size() != 0 || peer_copies_before_failure != -1)
                throw std::runtime_error("QSA TP2 did not reject a failed gather without changing position");
        }
        std::vector<std::byte> pending_before_publication;
        std::vector<float> published_output, last_output;
        for (size_t position = 0; position < end;) {
            if (position == 2049 || (tp2 && position == 2)) {
                const std::array batch{embedding(position), embedding(position + 1)};
                const auto outputs = resident.forward_chunk(batch);
                for (size_t j = 0; j < batch.size(); ++j)
                    compare(position + j, outputs[j], reference.forward(batch[j]));
                position += batch.size();
                const auto pending = reference.transaction_state();
                pending_before_publication.assign(pending.begin(), pending.end());
            } else {
                const auto input = embedding(position);
                const auto actual = run_resident(input);
                if (position == 2052) {
                    const auto expected = reference.trace_forward(input);
                    compare(position, actual, expected.output);
                    const auto compare_selection = [&] {
                        sm120::Qwen4QsaTrace selection;
                        resident.trace_device_selection(selection);
                        if (selection.position != position || selection.block_scores.empty() ||
                            selection.selected.size() != 2049 || selection.selected != expected.selected ||
                            selection.block_scores != expected.block_scores)
                            throw std::runtime_error("device QSA selection or scores differed from the hybrid reference");
                    };
                    const auto require_no_selection = [&] {
                        sm120::Qwen4QsaTrace selection;
                        try {
                            resident.trace_device_selection(selection);
                        } catch (const std::logic_error&) {
                            return;
                        }
                        throw std::runtime_error("device QSA exposed a stale selection");
                    };
                    compare_selection();
                    if (!std::ranges::equal(resident.transaction_state(), reference.transaction_state()))
                        throw std::runtime_error("resident QSA checkpoint does not expose the pending index sum");
                    resident.truncate(position - 1);
                    require_no_selection();
                    if (run_resident(embedding(4)) == published_output)
                        throw std::runtime_error("alternate QSA suffix did not change the publication output");
                    resident.truncate(position - 1);
                    if (!std::ranges::equal(resident.transaction_state(), pending_before_publication))
                        throw std::runtime_error("resident QSA lost the pending sum before pool publication");
                    compare(position - 1, run_resident(embedding(position - 1)), published_output);
                    bool rejected = false;
                    try {
                        resident.forward_device({activation.data, input.size(), device, nullptr});
                    } catch (const std::invalid_argument&) {
                        rejected = true;
                    }
                    if (!rejected || resident.size() != position)
                        throw std::runtime_error("device QSA accepted an activation without a ready event");
                    require_no_selection();
                    compare(position, run_resident(input), expected.output);
                    compare_selection();
                    resident.truncate(position);
                    const auto historical = resident.trace_forward(input);
                    compare(position, historical.output, expected.output);
                    if (historical.block_scores.empty() || historical.selected.size() != 2049 ||
                        historical.block_scores != expected.block_scores || historical.selected != expected.selected)
                        throw std::runtime_error("resident QSA failed to retain the sparse prefix and tail");
                } else {
                    compare(position, actual, reference.forward(input));
                }
                if (position == 2051)
                    published_output = actual;
                if (position + 1 == end)
                    last_output = actual;
                ++position;
            }
        }
        resident.truncate(end - 1);
        auto invalid = embedding(end - 1);
        invalid.front() = std::numeric_limits<float>::quiet_NaN();
        const auto rejected = run_resident(invalid);
        if (std::ranges::any_of(rejected, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("resident QSA swallowed a non-finite activation");
        resident.truncate(end - 1);
        compare(end - 1, run_resident(embedding(end - 1)), last_output);
        std::cout << "device " << device << (tp2 ? " QSA TP2 projections: " : ": ") << end
                  << (quick ? " position outputs exact and nonfinite replay PASS\n"
                            : " position outputs exact, with hybrid transitions and sparse rollback PASS\n");
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
