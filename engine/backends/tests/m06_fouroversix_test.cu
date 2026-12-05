#include "../fouroversix.cuh"
#include "../../model_formats/packed_v1.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

namespace fos = sm120::fouroversix;

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct DeviceBuffer {
    T* pointer{};
    explicit DeviceBuffer(std::size_t count) { check(cudaMalloc(&pointer, count * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(pointer); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

std::size_t compare(const std::vector<float>& source) {
    const auto width = source.size();
    const auto scale_bytes = sm120::packed_v1::scale_bytes(1, width);
    std::vector<std::uint8_t> expected_data(width / 2), expected_scales(scale_bytes);
    float peak = 0;
    for (float value : source) peak = std::max(peak, std::fabs(value));
    const auto global = fos::tensor_scale(peak);
    std::size_t four = 0;
    for (std::size_t group = 0; group < width / fos::group_width; ++group) {
        const auto block = fos::quantize(source.data() + group * fos::group_width, global);
        std::copy(block.data.begin(), block.data.end(), expected_data.data() + group * block.data.size());
        expected_scales[group / 4 * 512 + group % 4] = block.scale;
        four += block.chose_four;
    }

    DeviceBuffer<float> input(width);
    DeviceBuffer<std::uint8_t> data(width / 2), scales(scale_bytes);
    check(cudaMemcpy(input.pointer, source.data(), width * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemset(scales.pointer, 0, scale_bytes));
    check(fos::pack_activation(data.pointer, scales.pointer, input.pointer, width, global));
    std::vector<std::uint8_t> actual_data(width / 2), actual_scales(scale_bytes);
    check(cudaMemcpy(actual_data.data(), data.pointer, actual_data.size(), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(actual_scales.data(), scales.pointer, actual_scales.size(), cudaMemcpyDeviceToHost));
    if (auto pair = std::mismatch(expected_data.begin(), expected_data.end(), actual_data.begin());
        pair.first != expected_data.end())
        throw std::runtime_error("FP4 payload differs at byte " + std::to_string(pair.first - expected_data.begin()));
    if (auto pair = std::mismatch(expected_scales.begin(), expected_scales.end(), actual_scales.begin());
        pair.first != expected_scales.end())
        throw std::runtime_error("UE4M3 factors differ at byte " + std::to_string(pair.first - expected_scales.begin()));
    return four;
}

} // namespace

int main() try {
    std::vector<float> fixture{
        6, -6, 5, -5, .75, -.75, .3125, -.3125, 1.5, -1.5, 2.25, -2.25, 3, -3, 4.5, -4.5,
        6, -6, 4, -4, 3, -3, 2, -2, 1.5, -1.5, 1, -1, .5, -.5, 1.75, -1.75,
        0, -0.0f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        6, -6, 0, -0.0f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    };
    if (compare(fixture) != 1 || compare(std::vector<float>(64)) != 0)
        throw std::runtime_error("Unexpected selection on hand-checked fixtures");

    std::mt19937 samples(606);
    std::vector<float> source(4096);
    std::size_t four = 0;
    for (std::size_t row = 0; row < 64; ++row) {
        for (std::size_t i = 0; i < source.size(); ++i) {
            const auto code = static_cast<int>(samples() % 8193) - 4096;
            source[i] = std::ldexp(float(code), -int(i / 16 % 24));
        }
        four += compare(source);
    }
    const auto blocks = (64 * source.size() + 2 * fixture.size()) / fos::group_width;
    std::cout << "Four-over-Six CUDA agrees byte for byte with CPU: " << blocks << " blocks, " << four + 1
              << " selected four\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
