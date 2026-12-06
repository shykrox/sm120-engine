#include "../backends/qwen4_gdn_prepare_cuda.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
constexpr size_t key_heads = 2, key_dim = 128, key_width = key_heads * key_dim;
constexpr size_t value_heads = 4, value_width = value_heads * key_dim;
constexpr size_t channels = 2 * key_width + value_width;
constexpr std::array<size_t, 5> widths{value_heads, value_heads, key_width, key_width, value_width};
using Projections = std::array<std::vector<float>, widths.size()>;

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void expect_equal(std::span<const float> observed, std::span<const float> expected, const char* name) {
    if (observed.size() != expected.size())
        throw std::runtime_error(std::string(name) + " shape mismatch");
    for (size_t i = 0; i < observed.size(); ++i)
        if (std::bit_cast<unsigned>(observed[i]) != std::bit_cast<unsigned>(expected[i]))
            throw std::runtime_error(std::string(name) + " bit mismatch at " + std::to_string(i) +
                                     ": " + std::to_string(std::bit_cast<unsigned>(observed[i])) +
                                     " != " + std::to_string(std::bit_cast<unsigned>(expected[i])));
}

float bf16(float value) {
    const unsigned bits = std::bit_cast<unsigned>(value);
    return std::bit_cast<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

Projections reference(const Projections& input, std::span<const float> weights, size_t taps,
                      std::span<const float> a_log, std::span<const float> dt_bias,
                      std::vector<float>& history) {
    std::vector<float> qkv;
    for (size_t i = 2; i < widths.size(); ++i)
        qkv.insert(qkv.end(), input[i].begin(), input[i].end());
    std::vector<float> activation(channels);
    for (size_t channel = 0; channel < channels; ++channel) {
        float result = 0.0f;
        for (size_t tap = 0; tap + 1 < taps; ++tap)
            result += weights[tap * channels + channel] * history[tap * channels + channel];
        result += weights[(taps - 1) * channels + channel] * qkv[channel];
        activation[channel] = bf16(result * sigmoid(result));
    }
    if (taps > 1) {
        std::copy(history.begin() + channels, history.end(), history.begin());
        std::copy(qkv.begin(), qkv.end(), history.end() - channels);
    }

    Projections output{
        std::vector<float>(activation.begin(), activation.begin() + key_width),
        std::vector<float>(activation.begin() + key_width, activation.begin() + 2 * key_width),
        std::vector<float>(activation.end() - value_width, activation.end()),
        std::vector<float>(value_heads), std::vector<float>(value_heads)};
    for (size_t i = 0; i < 2; ++i)
        for (size_t head = 0; head < key_heads; ++head) {
            auto chunk = std::span(output[i]).subspan(head * key_dim, key_dim);
            const float squares = std::inner_product(chunk.begin(), chunk.end(), chunk.begin(), 0.0f);
            const float inv = 1.0f / std::sqrt(squares + 1e-6f);
            for (float& x : chunk)
                x *= inv;
        }
    for (size_t head = 0; head < value_heads; ++head) {
        const float control = input[0][head] + dt_bias[head];
        const float correction = static_cast<float>(std::log1p(double(std::exp(-std::abs(control)))));
        const float decay = -std::exp(a_log[head]) * (std::max(control, 0.0f) + correction);
        output[3][head] = std::exp(decay);
        output[4][head] = sigmoid(input[1][head]);
    }
    return output;
}

void test_device(int device, size_t taps) {
    check(cudaSetDevice(device));
    std::vector<float> weights(taps * channels);
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = bf16(float(int((i * 3 + i / channels * 5) % 31) - 15) / 32.0f);
    const std::array a_log{-0.41f, 0.327f, -0.07f, 1.82f};
    const std::array dt_bias{-0.66f, 0.43f, 1.07f, -1.71f};
    sm120::Qwen4CudaGdnPrepare prepare(device, key_heads, key_dim, value_width, taps, weights, a_log, dt_bias);

    cudaStream_t transfers;
    check(cudaStreamCreateWithFlags(&transfers, cudaStreamNonBlocking));
    cudaEvent_t ready, consumed;
    check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    check(cudaEventCreateWithFlags(&consumed, cudaEventDisableTiming));
    std::array<float*, widths.size()> buffers{};
    std::array<sm120::Qwen4DeviceActivation, widths.size()> inputs{};
    for (size_t i = 0; i < widths.size(); ++i) {
        check(cudaMalloc(&buffers[i], widths[i] * sizeof(float)));
        inputs[i] = {buffers[i], widths[i], device, ready};
    }

    std::vector<float> history((taps - 1) * channels);
    expect_equal(prepare.checkpoint(), history, "initial history");
    auto step = [&](int token) {
        Projections input;
        for (size_t i = 0; i < widths.size(); ++i) {
            input[i].resize(widths[i]);
            for (size_t j = 0; j < widths[i]; ++j)
                input[i][j] = bf16(float(int((17 * i + 13 * j + 19 * token) % 177) - 88) / 64.0f);
            check(cudaMemcpyAsync(buffers[i], input[i].data(), widths[i] * sizeof(float),
                                  cudaMemcpyHostToDevice, transfers));
        }
        check(cudaEventRecord(ready, transfers));
        const auto output = prepare.prepare(inputs);
        const std::array views{output.q, output.k, output.v, output.alpha, output.beta};
        const auto expected = reference(input, weights, taps, a_log, dt_bias, history);
        Projections actual;
        for (size_t i = 0; i < views.size(); ++i) {
            if (views[i].device != device || views[i].size != expected[i].size() || !views[i].ready)
                throw std::runtime_error("invalid prepared GDN device view");
            check(cudaStreamWaitEvent(transfers, static_cast<cudaEvent_t>(views[i].ready), 0));
            actual[i].resize(views[i].size);
            check(cudaMemcpyAsync(actual[i].data(), views[i].data, actual[i].size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, transfers));
        }
        check(cudaEventRecord(consumed, transfers));
        prepare.wait_for_consumer({views[0].data, views[0].size, device, consumed});
        prepare.synchronize();
        for (size_t i = 0; i < views.size(); ++i)
            expect_equal(actual[i], expected[i], std::array{"Q", "K", "V", "alpha", "beta"}[i]);
    };

    for (int token = 0; token < 4; ++token)
        step(token);
    const auto accepted = prepare.checkpoint();
    expect_equal(accepted, history, "checkpoint after four tokens");
    step(100);
    step(101);
    prepare.restore(accepted);
    history = accepted;
    expect_equal(prepare.checkpoint(), accepted, "restored history");
    step(4);
    expect_equal(prepare.checkpoint(), history, "replayed history");

    inputs[1].device = 1 - device;
    bool rejected = false;
    try { prepare.prepare(inputs); } catch (const std::invalid_argument&) { rejected = true; }
    if (!rejected)
        throw std::runtime_error("accepted a mismatched projection device");
    expect_equal(prepare.checkpoint(), history, "history after rejected input");

    for (auto* buffer : buffers)
        check(cudaFree(buffer));
    check(cudaEventDestroy(consumed));
    check(cudaEventDestroy(ready));
    check(cudaStreamDestroy(transfers));
}
} // namespace

int main() {
    for (int device : {0, 1}) {
        for (size_t taps : {1, 4})
            test_device(device, taps);
        std::cout << "GPU " << device << " GDN preparation and rollback PASS\n";
    }
}
