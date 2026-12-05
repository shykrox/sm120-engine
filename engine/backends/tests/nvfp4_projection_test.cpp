#include "backends/nvfp4_projection.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {

float bf16_round(float value) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fff + ((bits >> 16) & 1);
    return std::bit_cast<float>(bits & 0xffff0000);
}

float fp4_value(std::size_t column, std::size_t phase) {
    constexpr float magnitudes[] = {6.0f, 4.0f, 3.0f, 2.0f, 1.5f, 1.0f, 0.5f, 0.0f};
    const float sign = (column + phase) % 7 < 3 ? -1.0f : 1.0f;
    return sign * magnitudes[(column + phase) % 8];
}

}

int main() {
    constexpr std::size_t rows = 4096, width = 4096;
    sm120::Vector activation(width), weights(rows * width);
    for (std::size_t column = 0; column < width; ++column)
        activation[column] = std::ldexp(fp4_value(column, 3), -4 - int(column / 16 % 5));
    for (std::size_t row = 0; row < rows; ++row)
        for (std::size_t column = 0; column < width; ++column)
            weights[row * width + column] = std::ldexp(fp4_value(column, row),
                                                       -8 - int((column / 16 + row) % 5));

    const auto verify = [&] {
        const auto output = sm120::nvfp4_linear(activation, weights, rows);
        if (output.size() != rows) throw std::runtime_error("Unexpected projection size");
        for (std::size_t row = 0; row < rows; ++row) {
            double dot = 0.0;
            for (std::size_t column = 0; column < width; ++column)
                dot += double(activation[column]) * weights[row * width + column];
            const float expected = bf16_round(static_cast<float>(dot));
            if (output[row] != expected)
                throw std::runtime_error("Unexpected NVFP4 projection at row " + std::to_string(row) +
                                         ": expected " + std::to_string(expected) +
                                         ", got " + std::to_string(output[row]));
        }
    };

    sm120::nvfp4_select(true);
    verify();
    for (float& value : activation) value *= -0.5f;
    verify();
    sm120::nvfp4_select(false);
    std::cout << "OK E2M1/UE4M3 NVFP4 pack, scaled BF16 result and weight reuse\n";
}
