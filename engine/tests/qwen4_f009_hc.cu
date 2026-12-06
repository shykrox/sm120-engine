#include "../backends/qwen4_hc_cuda.hpp"

#include <cuda_runtime.h>

#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

std::vector<float> fixture(size_t size, uint32_t seed, float scale) {
    std::vector<float> values(size);
    for (auto& value : values) {
        seed = seed * 1664525u + 1013904223u;
        value = (int(seed >> 22) - 512) * scale;
    }
    return values;
}

void equal(const char* stage, std::span<const float> expected, std::span<const float> actual) {
    if (expected.size() != actual.size())
        throw std::runtime_error(std::string(stage) + " size mismatch");
    for (size_t i = 0; i < expected.size(); ++i)
        if (!std::isfinite(expected[i]) ||
            std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(expected[i]))
            throw std::runtime_error(std::string(stage) + " bit mismatch at " + std::to_string(i));
}

void print_bits(std::span<const float> values) {
    for (float value : values)
        std::printf("%08x", std::bit_cast<uint32_t>(value));
    std::putchar('\n');
}

void probe(int device, size_t hidden, size_t rank, bool fast) {
    constexpr size_t streams = 4;
    const auto width = hidden * streams;
    const auto norm = fixture(width, 1, 0x1p-12f);
    const auto down = fixture(rank * width, 2, 0x1p-16f);
    const auto up = fixture(width * rank, 3, 0x1p-14f);
    const auto inject = fixture(streams * width, 4, 0x1p-16f);
    const auto ffn_down = fixture(rank * width, 5, 0x1p-16f);
    const auto ffn_up = fixture(width * rank, 6, 0x1p-14f);
    const auto ffn_inject = fixture(streams * width, 7, 0x1p-16f);
    sm120::Qwen4CudaHc hc(device, hidden, streams, rank, 1e-6f,
                        {norm, down, up, inject}, {norm, ffn_down, ffn_up, ffn_inject}, fast);
    hc.prepare_resident(nullptr);
    const auto input = fixture(width, 8, 0x1p-9f);
    const auto output = fixture(hidden, 9, 0x1p-10f);
    const std::vector<float> zero(width);

    for (const auto* residual : {&input, &zero}) {
        for (const bool ffn : {false, true}) {
            std::vector<float> mixed, gates, resident_mixed(hidden);
            hc.mix(ffn, *residual, mixed, gates);
            hc.upload_residual(*residual);
            const auto activation = hc.mix_device(ffn);
            check(cudaEventSynchronize(static_cast<cudaEvent_t>(activation.ready)));
            check(cudaMemcpy(resident_mixed.data(), activation.data, hidden * sizeof(float),
                             cudaMemcpyDeviceToHost));
            equal("resident HC mix", mixed, resident_mixed);

            auto expected = *residual;
            for (size_t i = 0; i < width; ++i) {
                const float updated = expected[i] + gates[i / hidden] * output[i % hidden];
                const uint32_t bits = std::bit_cast<uint32_t>(updated);
                expected[i] = std::bit_cast<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
            }
            hc.combine_resident(output);
            const auto resident = hc.download_residual();
            equal("resident HC combine", expected, resident);
            auto standalone = *residual;
            hc.combine(standalone, gates, output);
            equal("standalone HC combine", expected, standalone);
            print_bits(mixed);
            print_bits(gates);
            print_bits(resident);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: test-qwen4-f009-hc UNUSED_PACK DEVICE\n");
        return 2;
    }
    try {
        const int device = std::stoi(argv[2]);
        check(cudaSetDevice(device));
        probe(device, 2048, 256, true);
        probe(device, 2048, 256, false);
        probe(device, 17, 5, true);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
