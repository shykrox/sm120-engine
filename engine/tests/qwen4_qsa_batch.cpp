#include "../runtime/qwen4_qsa.hpp"

#include <array>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    constexpr size_t layer = 3, positions = 2059;
    constexpr int device = 1;
    sm120::Qwen4Qsa batch(pack, layer, device), single(pack, layer, device);
    for (auto* mixer : {&batch, &single}) {
        mixer->use_cuda_cache(device, positions + 1);
        mixer->use_grouped_q8();
    }

    constexpr std::array ids{2229, 5631, 1725, 56485, 13, 1900, 5631, 1725, 56485, 13};
    const auto embedding = [&](size_t position) {
        auto row = pack.embedding_row(ids[position % ids.size()]);
        for (auto& value : row) {
            const auto bits = std::bit_cast<uint32_t>(value);
            value = std::bit_cast<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
        }
        return row;
    };
    for (size_t start = 0; start < positions;) {
        const auto count = std::min<size_t>(31, positions - start);
        std::vector<std::vector<float>> input;
        for (size_t i = 0; i < count; ++i)
            input.push_back(embedding(start + i));
        const auto actual = batch.forward_chunk(input);
        for (size_t i = 0; i < count; ++i)
            if (actual[i] != single.forward(input[i]))
                throw std::runtime_error("Qwen4 batched QSA differs at position " + std::to_string(start + i));
        start += count;
    }

    const auto input = embedding(positions);
    const auto actual = batch.trace_forward(input);
    const auto expected = single.trace_forward(input);
    if (actual.output != expected.output || actual.selected != expected.selected ||
        actual.block_scores != expected.block_scores || actual.block_scores.empty() ||
        actual.selected.empty() || actual.selected.size() >= positions + 1)
        throw std::runtime_error("Qwen4 batched QSA did not preserve sparse selection");
    std::cout << positions << " batched QSA outputs exact, next sparse selection and scores exact PASS\n";
}
