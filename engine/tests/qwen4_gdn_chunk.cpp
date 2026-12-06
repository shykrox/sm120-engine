#include "../backends/qwen4_gdn_cuda.hpp"

#include <bit>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

float bf16(float value) {
    auto bits = std::bit_cast<uint32_t>(value);
    bits += 0x7fff + ((bits >> 16) & 1);
    return std::bit_cast<float>(bits & 0xffff0000);
}

void exact(std::span<const float> actual, std::span<const float> expected, const char* stage) {
    if (actual.size() != expected.size())
        throw std::runtime_error(std::string(stage) + " shape mismatch");
    for (size_t i = 0; i < actual.size(); ++i)
        if (std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(expected[i]))
            throw std::runtime_error(std::string(stage) + " differs at element " + std::to_string(i));
}

void test(int device, size_t key_heads, size_t value_heads, size_t dk, size_t dv) {
    constexpr size_t tokens = 70;
    constexpr float scale = 0.125f;
    const size_t keys = key_heads * dk;
    const size_t rows = value_heads * dv;
    std::vector<float> q(tokens * keys), k(q.size()), v(tokens * rows);
    std::vector<float> alpha(tokens * value_heads), beta(alpha.size());
    std::vector<float> initial(rows * dk);
    uint32_t random_state = 437;
    const auto sample = [&] {
        random_state = random_state * 1664525u + 1013904223u;
        return static_cast<float>(static_cast<int>(random_state >> 24) - 128) / 4096.0f;
    };
    for (auto* values : {&q, &k, &v, &initial})
        for (auto& value : *values)
            value = sample();
    for (size_t i = 0; i < alpha.size(); ++i) {
        alpha[i] = i % 23 == 0 ? 0.0f : 0.95f + sample();
        beta[i] = 0.45f + sample();
    }

    sm120::Qwen4CudaGdn batch(device, key_heads, value_heads, dk, dv);
    sm120::Qwen4CudaGdn sequential(device, key_heads, value_heads, dk, dv);
    batch.restore(initial);
    sequential.restore(initial);
    std::vector<float> state = initial;
    std::vector<float> output(rows);

    const auto slice = [](const std::vector<float>& values, size_t offset, size_t count, size_t width) {
        return std::span(values).subspan(offset * width, count * width);
    };

    // A malformed batch must leave the previously imported state intact.
    try {
        batch.step_chunk(2, slice(q, 0, 1, keys), slice(k, 0, 2, keys), slice(v, 0, 2, rows),
                         slice(alpha, 0, 2, value_heads), slice(beta, 0, 2, value_heads), scale);
        throw std::runtime_error("malformed GDN chunk accepted");
    } catch (const std::invalid_argument&) {
        exact(batch.checkpoint(), initial, "malformed batch state");
    }

    size_t start = 0;
    for (const size_t count : {3, 1, 64, 2}) {
        const auto actual = batch.step_chunk(count, slice(q, start, count, keys), slice(k, start, count, keys),
                                             slice(v, start, count, rows), slice(alpha, start, count, value_heads),
                                             slice(beta, start, count, value_heads), scale);
        for (size_t token = start; token < start + count; ++token) {
            const auto qt = slice(q, token, 1, keys);
            const auto kt = slice(k, token, 1, keys);
            const auto vt = slice(v, token, 1, rows);
            const auto at = slice(alpha, token, 1, value_heads);
            const auto bt = slice(beta, token, 1, value_heads);
            for (size_t row = 0; row < rows; ++row) {
                const size_t head = row / dv;
                const size_t key_offset = head / (value_heads / key_heads) * dk;
                auto matrix = std::span(state).subspan(row * dk, dk);
                float predicted = 0.0f;
                for (size_t col = 0; col < dk; ++col)
                    predicted += matrix[col] * kt[key_offset + col];
                const float error = (vt[row] - at[head] * predicted) * bt[head];
                for (size_t col = 0; col < dk; ++col)
                    matrix[col] = at[head] * matrix[col] + error * kt[key_offset + col];
                float result = 0.0f;
                for (size_t col = 0; col < dk; ++col)
                    result += matrix[col] * qt[key_offset + col];
                output[row] = bf16(result * scale);
            }
            const auto observed = slice(actual, token - start, 1, rows);
            exact(observed, output, "CPU oracle output");
            exact(observed, sequential.step(qt, kt, vt, at, bt, scale), "single-token CUDA output");
        }
        exact(batch.checkpoint(), state, "CPU oracle state");
        exact(batch.checkpoint(), sequential.checkpoint(), "single-token CUDA state");
        start += count;
    }
    std::cout << "device=" << device << " key_heads=" << key_heads << " value_heads=" << value_heads
              << " dk=" << dk << " dv=" << dv << " nonzero state and chunks 3,1,64,2 exact PASS\n";
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    const int device = std::stoi(argv[1]);
    test(device, 2, 6, 11, 19);
    test(device, 16, 32, 128, 128);
    test(device, 1, 1, 256, 1);
}
