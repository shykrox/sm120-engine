#include "../runtime/qwen4_qsa.hpp"

#include <iomanip>
#include <iostream>
#include <optional>

namespace {

template <class T>
void write_array(std::string_view name, const std::vector<T>& values) {
    std::cout << ",\"" << name << "\":[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << values[i];
    }
    std::cout << ']';
}

} // namespace

int main(int argc, char** argv) {
    try {
        int pack_arg = 1;
        size_t tail = argc;
        if (argc > 2 && std::string_view(argv[1]) == "--tail") {
            tail = std::stoull(argv[2]);
            pack_arg = 3;
        }
#ifdef SM120_QWEN4_CUDA
        int device = -1;
        if (argc > pack_arg + 1 && std::string_view(argv[pack_arg]) == "--cuda") {
            device = std::stoi(argv[pack_arg + 1]);
            if (device < 0)
                throw std::invalid_argument("invalid QSA CUDA device");
            pack_arg += 2;
        }
        std::optional<size_t> replay;
        if (argc > pack_arg + 1 && std::string_view(argv[pack_arg]) == "--replay") {
            replay = std::stoull(argv[pack_arg + 1]);
            pack_arg += 2;
        }
#endif
        if (argc < pack_arg + 3 || !tail)
            throw std::runtime_error("usage: qsa-probe [--tail N] [--cuda DEVICE] [--replay PREFIX] PACK LAYER TOKEN...");
        sm120::Qwen4Weights weights(argv[pack_arg], sm120::Qwen4Weights::Tensor::embedding);
        sm120::Qwen4Qsa mixer(weights, std::stoull(argv[pack_arg + 1]));
#ifdef SM120_QWEN4_CUDA
        if (device >= 0)
            mixer.use_cuda_cache(device, argc - pack_arg - 2);
        if (replay && *replay >= static_cast<size_t>(argc - pack_arg - 2))
            throw std::invalid_argument("expected QSA replay to leave a speculative suffix");
#endif
        const auto embedding = [&](uint64_t id) {
            auto input = weights.embedding_row(id);
            // Deliberately pass the same BF16-rounded inputs to both CPU implementations.
            for (float& x : input) {
                const uint32_t bits = std::bit_cast<uint32_t>(x);
                x = std::bit_cast<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
            }
            return input;
        };
        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
        for (int i = pack_arg + 2; i < argc; ++i) {
#ifdef SM120_QWEN4_CUDA
            if (replay && mixer.size() == *replay) {
                const auto state = mixer.transaction_state();
                const std::vector<std::byte> checkpoint(state.begin(), state.end());
                for (int j = i; j < argc; ++j)
                    mixer.forward(embedding((std::stoull(argv[j]) + 1) % weights.vocab_size()));
                std::ranges::copy(checkpoint, state.begin());
                mixer.truncate(*replay);
                replay.reset();
            }
#endif
            const auto input = embedding(std::stoull(argv[i]));
            if (static_cast<size_t>(argc - i) > tail) {
                mixer.forward(input);
                continue;
            }
            const auto trace = mixer.trace_forward(input);
            std::cout << "{\"position\":" << trace.position;
            write_array("query", trace.query);
            write_array("key", trace.key);
            write_array("value", trace.value);
            write_array("index_query", trace.index_query);
            write_array("index_key", trace.index_key);
            write_array("pooled_key", trace.pooled_key);
            write_array("block_scores", trace.block_scores);
            write_array("selected", trace.selected);
            write_array("attended", trace.attended);
            write_array("gated", trace.gated);
            write_array("output", trace.output);
            std::cout << "}\n";
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
