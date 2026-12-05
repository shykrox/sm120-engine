#pragma once

#include <cstddef>
#include <vector>

namespace sm120 {

using Vector = std::vector<float>;

// Selects the first visible SM120 device for the experimental W4A4 path.
void nvfp4_select(bool enabled);

// Projects one activation vector. Both matrix dimensions must be multiples of 64.
// Keep each weight vector alive and unchanged until the session ends.
Vector nvfp4_linear(const Vector& x, const Vector& w, std::size_t rows);

}
