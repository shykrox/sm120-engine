#pragma once

#include <cstddef>
#include <vector>

namespace sm120 {

using Vector = std::vector<float>;

// Selects the first two visible SM120 devices. A session owns all cached weights.
void cuda_select(bool enabled);

// Keep each weight vector alive and unchanged until the session ends.
Vector cuda_linear(const Vector& x, const Vector& w, std::size_t rows);

}
