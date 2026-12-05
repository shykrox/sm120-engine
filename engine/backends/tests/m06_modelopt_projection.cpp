#include "backends/nvfp4_projection.hpp"
#include "model_formats/packed_v1.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
constexpr std::size_t rows = 128, width = 128;
constexpr float weight_scale = 0.25f, activation_scale = 0.0009765625f;
constexpr auto name = "model.layers.0.self_attn.q_proj.weight";

void fixture(const std::filesystem::path& directory) {
    if (!std::filesystem::create_directory(directory))
        throw std::runtime_error("ModelOpt test requires a fresh fixture directory");
    const std::uint64_t dimensions[]{rows, width};
    std::ofstream out(sm120::packed_v1::file(directory, name), std::ios::binary);
    out.write("SM120P42", 8);
    out.write(reinterpret_cast<const char*>(dimensions), sizeof(dimensions));
    out.write(reinterpret_cast<const char*>(&weight_scale), sizeof(weight_scale));
    out.write(reinterpret_cast<const char*>(&activation_scale), sizeof(activation_scale));
    // Each byte represents the adjacent E2M1 values +1 and -1.
    const std::string weights(rows * width / 2, static_cast<char>(0xa2));
    out.write(weights.data(), weights.size());
    // The UE4M3 factors are 1 for the first 32 rows of each tile and 2 elsewhere.
    std::string tile;
    for (std::size_t lane = 0; lane < 32; ++lane) {
        tile.append(4, '\x38');
        tile.append(12, '\x40');
    }
    out.write(tile.data(), tile.size());
    out.write(tile.data(), tile.size());
    out.close();
    if (!out) throw std::runtime_error("Could not write ModelOpt test fixture");
}

void verify(float input, float expected, float reverse = 1.0f) {
    sm120::Vector activation(width);
    for (std::size_t column = 0; column < width; ++column)
        activation[column] = (column % 2 ? -input : input) * reverse;
    const auto output = sm120::nvfp4_packed_linear(activation, name, rows);
    for (std::size_t row = 0; row < rows; ++row) {
        const float target = expected * (row < 32 ? 1.0f : 2.0f) * reverse;
        if (output.at(row) != target)
            throw std::runtime_error("Unexpected ModelOpt projection at row " + std::to_string(row) +
                    ": expected " + std::to_string(target) + ", got " + std::to_string(output.at(row)));
    }
}
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("Usage: m06-modelopt-projection NEW_FIXTURE_DIR");
    fixture(argv[1]);
    sm120::nvfp4_select(true);
    sm120::nvfp4_use_packed(argv[1], true);
    // 6/activation_scale/6 is 1024, which saturates at UE4M3's 448.
    // E2M1 saturates at 6, so activation dequantizes to 6*448/1024 = 2.625.
    verify(6.0f, 84.0f);
    verify(6.0f, 84.0f, -1.0f);
    // 0.75/activation_scale/6 is exactly 128 and fits both formats.
    verify(0.75f, 24.0f);
    verify(0.0f, 0.0f);
    sm120::nvfp4_select(false);
    std::cout << "ModelOpt p42 fixed global scale, E4M3/E2M1 saturation, sign and scale layout PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
