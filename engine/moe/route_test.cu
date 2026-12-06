#include "route.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T, size_t N>
T* upload(std::array<T, N>& host) {
    T* dev = nullptr;
    check(cudaMalloc(&dev, sizeof(host)));
    check(cudaMemcpy(dev, host.data(), sizeof(host), cudaMemcpyHostToDevice));
    return dev;
}

int main(int argc, char** argv) try {
    constexpr unsigned experts = 256, selected = 8, rows = 4;
    std::array<float, experts * rows> scores{};
    std::array<int, selected * rows> ids{};
    std::array<float, selected * rows> weights{};
    std::array<int, rows> status{};
    constexpr unsigned width = 32;
    std::array<unsigned, selected * rows> slots{};
    std::array<float, experts * rows * width> expert_out{};
    std::array<float, rows * width> shared_out{}, combined{};
    std::array<float, rows> shared_logit{-3, 5, 0, 1};
    for (unsigned i = 0; i < expert_out.size(); ++i)
        expert_out[i] = float(int((i * 13) % 31) - 15) / 16;
    shared_out.fill(0.75f);
    std::array<unsigned, experts> counts{};
    std::array<unsigned, experts * rows> positions{};
    std::array<float, experts * rows> routed_weights{};
    for (unsigned i = 0; i < experts; ++i) {
        scores[i] = float(int((73 * i) % 97) - 48) / 8;
        scores[experts + i] = 6;  // tie across every expert
        scores[2 * experts + i] = 10000.0f - float(i);
    }
    scores[3 * experts + 17] = std::numeric_limits<float>::quiet_NaN();
    if (argc > 2) throw std::runtime_error("expected at most one FP32 router fixture");
    if (argc == 2) {
        std::ifstream input(argv[1], std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(scores.data()), experts * sizeof(float)) ||
            input.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("expected exactly 256 FP32 scores");
    }

    auto* a = upload(scores);
    auto* b = upload(ids);
    auto* c = upload(weights);
    auto* d = upload(status);
    sm120::moe::select_experts<experts, selected><<<rows, experts>>>(a, b, c, d);
    check(cudaGetLastError());
    auto* e = upload(counts);
    auto* f = upload(positions);
    auto* g = upload(routed_weights);
    auto* h = upload(slots);
    auto* x = upload(expert_out);
    auto* y = upload(shared_out);
    auto* z = upload(shared_logit);
    auto* result = upload(combined);
    sm120::moe::group_routes<experts, selected><<<1, experts>>>(b, c, rows, e, f, g, h);
    sm120::moe::combine_routes<selected><<<dim3(1, rows), width>>>(h, c, d, x, y, z, width, result);
    check(cudaMemcpy(slots.data(), h, sizeof(slots), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(combined.data(), result, sizeof(combined), cudaMemcpyDeviceToHost));
    check(cudaGetLastError());
    check(cudaMemcpy(counts.data(), e, sizeof(counts), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(positions.data(), f, sizeof(positions), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(routed_weights.data(), g, sizeof(routed_weights), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(ids.data(), b, sizeof(ids), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(weights.data(), c, sizeof(weights), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(status.data(), d, sizeof(status), cudaMemcpyDeviceToHost));
    for (auto* ptr : {static_cast<void*>(a), static_cast<void*>(b), static_cast<void*>(c), static_cast<void*>(d),
                      static_cast<void*>(e), static_cast<void*>(f), static_cast<void*>(g), static_cast<void*>(h),
                      static_cast<void*>(x), static_cast<void*>(y), static_cast<void*>(z), static_cast<void*>(result)})
        check(cudaFree(ptr));

    double max_error = 0;
    for (unsigned row = 0; row < rows - 1; ++row) {
        if (status[row]) throw std::runtime_error("valid row rejected");
        const auto* score = scores.data() + row * experts;
        std::array<unsigned, experts> order{};
        std::iota(order.begin(), order.end(), 0);
        std::stable_sort(order.begin(), order.end(), [&](auto i, auto j) { return score[i] > score[j]; });
        double sum = 0;
        for (unsigned i = 0; i < selected; ++i) sum += std::exp(double(score[order[i]]) - score[order[0]]);
        for (unsigned i = 0; i < selected; ++i) {
            if (ids[row * selected + i] != int(order[i])) throw std::runtime_error("wrong expert order");
            const double expected = std::exp(double(score[order[i]]) - score[order[0]]) / sum;
            max_error = std::max(max_error, std::abs(weights[row * selected + i] - expected));
        }
    }
    for (unsigned expert = 0; expert < experts; ++expert) {
        unsigned count = 0;
        for (unsigned row = 0; row < rows; ++row) {
            for (unsigned rank = 0; rank < selected; ++rank) {
                const auto route = row * selected + rank;
                if (ids[route] != int(expert)) continue;
                const auto slot = expert * rows + count++;
                if (positions[slot] != row || routed_weights[slot] != weights[route] || slots[route] != slot)
                    throw std::runtime_error("incorrect grouped route");
            }
        }
        if (counts[expert] != count) throw std::runtime_error("wrong expert count");
    }
    for (unsigned row = 0; row < rows; ++row) {
        for (unsigned channel = 0; channel < width; ++channel) {
            double expected = 0;
            if (!status[row]) {
                expected = double(shared_out[row * width + channel]) / (1 + std::exp(-double(shared_logit[row])));
                for (unsigned rank = 0; rank < selected; ++rank) {
                    const auto route = row * selected + rank;
                    expected += double(weights[route]) * expert_out[slots[route] * width + channel];
                }
            }
            max_error = std::max(max_error, std::abs(expected - combined[row * width + channel]));
        }
    }
    if (status.back() != 1 || ids.back() != -1 || weights.back() != 0 || max_error > 2e-7)
        throw std::runtime_error("router numeric or invalid-row test failed");
    std::cout << "{\"rows\":4,\"experts\":256,\"selected\":8,\"max_abs\":" << max_error << ",\"fixture_first_row\":" << (argc == 2 ? "true" : "false")
              << ",\"first_expert_ids\":[";
    for (unsigned i = 0; i < selected; ++i) {
        if (i) std::cout << ',';
        std::cout << ids[i];
    }
    std::cout << "]}\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
