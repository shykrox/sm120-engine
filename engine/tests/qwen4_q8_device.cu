#include "../backends/qwen4_dense_cuda.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>

namespace {

std::vector<float> warp_reference(size_t rows, size_t columns, size_t stride,
                                  std::span<const unsigned char> codes,
                                  std::span<const unsigned char> scales, std::span<const float> input) {
    std::vector<float> result(rows);
    for (size_t row = 0; row < rows; ++row) {
        std::array<float, 32> sums{};
        for (size_t c = 0; c < columns; ++c) {
            const auto code = std::bit_cast<int8_t>(codes[row * stride + c]);
            const size_t offset = row * (stride / 16) + 2 * (c / 32);
            const auto scale = __half2float(__ushort_as_half(scales[offset] | (scales[offset + 1] << 8)));
            sums[c % 32] = std::fma(float(code) * scale, input[c], sums[c % 32]);
        }
        for (size_t offset = 16; offset; offset /= 2)
            for (size_t lane = 0; lane < offset; ++lane)
                sums[lane] += sums[lane + offset];
        result[row] = __bfloat162float(__float2bfloat16_rn(sums[0]));
    }
    return result;
}

void exact(std::span<const float> reference, std::span<const float> result) {
    if (!std::ranges::equal(reference, result, [](float a, float b) {
            return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
        }))
        throw std::runtime_error("Q8 projection differs from the warp-order oracle");
}

void projection(int device, size_t rows, size_t columns) {
    const size_t stride = ((columns + 127) / 128) * 128;
    std::vector<unsigned char> codes(rows * stride), scales(rows * stride / 16);
    for (size_t i = 0; i < codes.size(); ++i)
        codes[i] = static_cast<unsigned char>(int((i * 13 + i / columns) % 255) - 127);
    for (size_t i = 0; i < scales.size(); i += 2) {
        const auto scale = __half_as_ushort(__float2half(float(int(i % 31) - 15) / 113));
        scales[i] = scale & 255;
        scales[i + 1] = scale >> 8;
    }
    constexpr size_t tokens = 3;
    sm120::Qwen4CudaDense matrix(device, rows, columns, stride, stride / 16, codes, scales);
    std::vector<float> batch(tokens * columns);
    for (size_t i = 0; i < batch.size(); ++i)
        batch[i] = float(int(i % 117) - 58) / 91;
    const auto input = std::span<const float>(batch).first(columns);
    const auto expected = warp_reference(rows, columns, stride, codes, scales, input);
    exact(expected, matrix.forward(input));

    {
        float* activation = nullptr;
        cudaEvent_t ready;
        assert(cudaMalloc(&activation, columns * sizeof(float)) == cudaSuccess);
        assert(cudaMemcpy(activation, input.data(), columns * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        assert(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) == cudaSuccess);
        assert(cudaEventRecord(ready) == cudaSuccess);
        const sm120::Qwen4DeviceActivation view{activation, columns, device, ready};
        const std::array matrices{&matrix};
        const auto actual = sm120::Qwen4CudaDense::read_device_group(
            sm120::Qwen4CudaDense::project_device_group(matrices, view));
        exact(expected, actual.at(0));
        bool rejected = false;
        try {
            sm120::Qwen4CudaDense::project_device_group(matrices, {activation, columns, 1 - device, ready});
        } catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("Q8 accepted the wrong device");
        cudaEventDestroy(ready);
        cudaFree(activation);
    }

    const std::array matrices{&matrix};
    const auto outputs = sm120::Qwen4CudaDense::forward_group(matrices, batch, tokens);
    for (size_t token = 0; token < tokens; ++token) {
        const auto x = std::span<const float>(batch).subspan(token * columns, columns);
        exact(warp_reference(rows, columns, stride, codes, scales, x),
              std::span<const float>(outputs.at(0)).subspan(token * rows, rows));
    }
    std::cout << "GPU " << device << " Q8 " << rows << 'x' << columns << " PASS\n";
}

void mixed_group(int device, size_t columns) {
    const std::array<size_t, 3> sizes{32, 512, 2048};
    std::vector<std::unique_ptr<sm120::Qwen4CudaDense>> owned;
    std::vector<const sm120::Qwen4CudaDense*> matrices;
    std::vector<std::vector<float>> expected;
    std::vector<float> input(columns);
    for (size_t i = 0; i < columns; ++i) input[i] = float(int(i % 117) - 58) / 91;
    for (auto rows : sizes) {
        std::vector<unsigned char> codes(rows * columns), scales(rows * columns / 16);
        for (size_t i = 0; i < codes.size(); ++i)
            codes[i] = static_cast<unsigned char>(int((i * 13 + i / columns + rows) % 255) - 127);
        for (size_t i = 0; i < scales.size(); i += 2) {
            const auto v = __half_as_ushort(__float2half(float(int((i + rows) % 31) - 15) / 113));
            scales[i] = v & 255; scales[i + 1] = v >> 8;
        }
        expected.push_back(warp_reference(rows, columns, columns, codes, scales, input));
        owned.push_back(std::make_unique<sm120::Qwen4CudaDense>(device, rows, columns, columns,
                                                               columns / 16, codes, scales));
        matrices.push_back(owned.back().get());
    }
    float* activation = nullptr; cudaEvent_t ready;
    assert(cudaMalloc(&activation, columns * sizeof(float)) == cudaSuccess);
    assert(cudaMemcpy(activation, input.data(), columns * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    assert(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) == cudaSuccess);
    assert(cudaEventRecord(ready) == cudaSuccess);
    const auto actual = sm120::Qwen4CudaDense::read_device_group(
        sm120::Qwen4CudaDense::project_device_group(matrices, {activation, columns, device, ready}));
    for (size_t i = 0; i < sizes.size(); ++i) exact(expected[i], actual.at(i));
    const std::array aliases{matrices.front(), matrices.front()};
    const auto alias_outputs = sm120::Qwen4CudaDense::read_device_group(
        sm120::Qwen4CudaDense::project_device_group(aliases, {activation, columns, device, ready}));
    exact(expected.front(), alias_outputs.at(0));
    exact(expected.front(), alias_outputs.at(1));
#if defined(SM120_F008_Q8_KERNEL) && defined(SM120_F011_Q8_GROUP)
    if (columns == 2048) {
        const std::array single{matrices.back()};
        const auto output_view = sm120::Qwen4CudaDense::project_device_group(
            single, {activation, columns, device, ready}).at(0);
        bool rejected = false;
        try { (void) sm120::Qwen4CudaDense::project_device_group(matrices, output_view); }
        catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("Q8 group accepted an aliased input");
    }
#endif
    cudaEventDestroy(ready); cudaFree(activation);
    std::cout << "GPU " << device << " mixed Q8 projection group width=" << columns << " PASS\n";
}

} // namespace

int main() {
    constexpr std::array shapes{
        std::pair{17u, 129u}, std::pair{32u, 2048u}, std::pair{128u, 2048u},
        std::pair{512u, 2048u}, std::pair{2048u, 512u}, std::pair{2048u, 2048u},
        std::pair{2048u, 4096u}, std::pair{4096u, 2048u},
    };
    for (int device : {0, 1}) {
        assert(cudaSetDevice(device) == cudaSuccess);
        for (const auto& [rows, columns] : shapes)
            projection(device, rows, columns);
        for (size_t columns : {512, 2048, 4096}) mixed_group(device, columns);
    }
}
