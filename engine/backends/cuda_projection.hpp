#pragma once

#include <cstddef>
#include <vector>

namespace sm120 {

using Vector = std::vector<float>;

// A session owns weights on the first one or two visible SM120 devices.
void cuda_select(bool enabled, int devices = 2);

// Keep each weight vector alive and unchanged until the session ends.
Vector cuda_linear(const Vector& x, const Vector& w, std::size_t rows);

}
