#include <cmath>

// Diagnostic only. Apply this to one CPU-mode process using LD_PRELOAD.
extern "C" float log1pf(float input) noexcept {
    return static_cast<float>(std::log1p(static_cast<double>(input)));
}
