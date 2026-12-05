#include "backends/cuda_projection.hpp"
#include <cassert>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main() {
    constexpr std::size_t rows = 2201, width = 129;
    if (::setenv("SM120_CUDA_WEIGHT_MIB", "1", 1)) return 1;
    sm120::Vector x(width), w0(rows * width), w1(rows * width), w2(rows * width);
    for (std::size_t i = 0; i < width; ++i)
        x[i] = (static_cast<int>(i % 19) - 9) * 0.125f;
    for (std::size_t i = 0; i < w0.size(); ++i) {
        w0[i] = (static_cast<int>(i % 23) - 11) * 0.125f;
        w1[i] = (static_cast<int>(i % 13) - 6) * 0.25f;
    }
    auto verify = [&](const sm120::Vector& weights) {
        const auto output = sm120::cuda_linear(x, weights, rows);
        assert(output.size() == rows);
        for (std::size_t row = 0; row < rows; ++row) {
            double expected = 0;
            for (std::size_t i = 0; i < width; ++i) expected += double(x[i]) * weights[row * width + i];
            assert(output[row] == float(expected));
        }
    };
    sm120::cuda_select(true);
    verify(w0);
    verify(w1);
    for (float& activation : x) activation += 1.0f;
    verify(w0);
    verify(w1);
    bool budget_error = false;
    try {
        sm120::cuda_linear(x, w2, rows);
    } catch (const std::runtime_error& error) {
        budget_error = std::string_view(error.what()).find("cache exhausted") != std::string_view::npos;
    }
    assert(budget_error);
    verify(w0);
    sm120::cuda_select(false);
    sm120::cuda_select(true);
    verify(w2);
    sm120::cuda_select(false);
    std::cout << "OK two-device cache, 129-wide tails, 2201 rows and session reset\n";
}
