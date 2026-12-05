#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace sm120::packed_v1 {
static_assert(std::endian::native == std::endian::little);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

inline constexpr char magic[8] = {'S','M','1','2','0','P','4','1'};

inline void validate_shape(std::size_t rows, std::size_t width) {
    if (!rows || !width || rows % 64 || width % 64 ||
        rows > std::numeric_limits<int>::max() || width > std::numeric_limits<int>::max())
        throw std::invalid_argument("Invalid NVFP4 v1 shape");
}

inline std::size_t scale_bytes(std::size_t rows, std::size_t width) {
    return ((rows + 127) / 128) * (width / 64) * 512;
}

inline std::filesystem::path file(const std::filesystem::path& directory, std::string_view name) {
    if (name.empty() || name.front() == '.' ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyz_0123456789.") != name.npos)
        throw std::invalid_argument("Invalid packed tensor name");
    return directory / (std::string(name) + ".p4");
}

inline void write_header(std::ostream& out, std::size_t rows, std::size_t width, float scale) {
    const std::uint64_t dimensions[]{rows, width};
    out.write(magic, sizeof(magic));
    out.write(reinterpret_cast<const char*>(dimensions), sizeof(dimensions));
    out.write(reinterpret_cast<const char*>(&scale), sizeof(scale));
}

inline constexpr std::string_view modelopt_magic = "SM120P42";
inline constexpr std::size_t header_bytes = 28;
inline constexpr std::size_t modelopt_header_bytes = 32;

inline bool valid_scale(float scale) {
    return scale > 0 && std::isfinite(scale);
}

inline float read_weight_scale(std::istream& in, std::size_t rows, std::size_t width,
                               std::string_view expected_magic) {
    char signature[sizeof(magic)]{};
    std::uint64_t dimensions[2]{};
    float scale{};
    if (!in.read(signature, sizeof(signature)) ||
        std::string_view(signature, sizeof(signature)) != expected_magic ||
        !in.read(reinterpret_cast<char*>(dimensions), sizeof(dimensions)) ||
        dimensions[0] != rows || dimensions[1] != width ||
        !in.read(reinterpret_cast<char*>(&scale), sizeof(scale)) ||
        !valid_scale(scale))
        throw std::runtime_error("Invalid packed NVFP4 header");
    return scale;
}

inline float read_header(std::istream& in, std::size_t rows, std::size_t width) {
    return read_weight_scale(in, rows, width, std::string_view(magic, sizeof(magic)));
}

struct ModelOptScales {
    float weight, activation;
};

inline ModelOptScales read_modelopt_header(std::istream& in, std::size_t rows, std::size_t width) {
    ModelOptScales scales{read_weight_scale(in, rows, width, modelopt_magic), 0};
    if (!in.read(reinterpret_cast<char*>(&scales.activation), sizeof(scales.activation)) ||
        !valid_scale(scales.activation))
        throw std::runtime_error("Invalid ModelOpt activation scale");
    return scales;
}
}
