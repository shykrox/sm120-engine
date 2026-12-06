#pragma once

#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

namespace sm120 {

using Vector = std::vector<float>;

// Selects the first visible SM120 device for the experimental W4A4 path.
void nvfp4_select(bool enabled, bool adaptive_activations = false);
void nvfp4_use_packed(const std::filesystem::path& directory, bool modelopt = false);
void nvfp4_trace_position(std::size_t position, std::size_t token, const std::string& accumulator_probe);
Vector nvfp4_packed_linear(const Vector& x, const std::string& name, std::size_t rows);

// Projects one activation vector. Both matrix dimensions must be multiples of 64.
// Keep each weight vector alive and unchanged until the session ends.
Vector nvfp4_linear(const Vector& x, const Vector& w, std::size_t rows);

}
