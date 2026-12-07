#include "../backends/qwen4_gdn_cuda.hpp"
#include "../backends/qwen4_gdn_tree.cuh"

#include <bit>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

struct Stream {
    cudaStream_t value = nullptr;

    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};

struct DeviceFloats {
    float* data = nullptr;

    explicit DeviceFloats(size_t count) { check(cudaMalloc(&data, count * sizeof(float))); }
    ~DeviceFloats() { cudaFree(data); }

    void upload(std::span<const float> input) {
        check(cudaMemcpy(data, input.data(), input.size_bytes(), cudaMemcpyHostToDevice));
    }

    void download(std::span<float> output) const {
        check(cudaMemcpy(output.data(), data, output.size_bytes(), cudaMemcpyDeviceToHost));
    }
};

void exact(std::span<const float> actual, std::span<const float> expected, const char* stage, size_t node) {
    if (actual.size() != expected.size())
        throw std::runtime_error(std::string(stage) + " shape mismatch");
    for (size_t i = 0; i < actual.size(); ++i)
        if (std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(expected[i]))
            throw std::runtime_error(std::string(stage) + " differs at node " + std::to_string(node) +
                                     ", element " + std::to_string(i));
}

void test(int device, sm120::Qwen4GdnTreeShape shape, std::span<const int> parents) {
    constexpr float scale = 0.125f;
    const size_t nodes = parents.size(), heads = shape.value_heads;
    const size_t keys = shape.key_heads * shape.key_width, rows = heads * shape.value_width;
    const size_t state_width = rows * shape.key_width;
    check(cudaSetDevice(device));
    Stream stream;

    uint32_t seed = 437;
    const auto sample = [&] {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<float>(static_cast<int>(seed >> 24) - 128) / 1024.0f;
    };
    std::vector<float> root(state_width), q(nodes * keys), k(q.size()), v(nodes * rows);
    std::vector<float> alpha(nodes * heads), beta(alpha.size());
    for (auto* values : {&root, &q, &k, &v})
        for (auto& value : *values)
            value = sample();
    for (size_t i = 0; i < alpha.size(); ++i) {
        alpha[i] = i % 7 ? 0.85f + sample() : 0.0f;
        beta[i] = i % 11 ? 0.45f + sample() : 0.0f;
    }

    DeviceFloats root_device(root.size()), q_device(q.size()), k_device(k.size()), v_device(v.size());
    DeviceFloats alpha_device(alpha.size()), beta_device(beta.size());
    DeviceFloats states_device(nodes * state_width), output_device(v.size());
    root_device.upload(root);
    q_device.upload(q);
    k_device.upload(k);
    v_device.upload(v);
    alpha_device.upload(alpha);
    beta_device.upload(beta);
    const sm120::Qwen4GdnTreeBuffers buffers{root_device.data, q_device.data, k_device.data, v_device.data,
        alpha_device.data, beta_device.data, states_device.data, output_device.data};
    sm120::launch_qwen4_gdn_tree(stream.value, shape, parents, buffers, scale);
    check(cudaStreamSynchronize(stream.value));

    std::vector<float> actual_states(nodes * state_width), actual_outputs(v.size()), root_after(root.size());
    states_device.download(actual_states);
    output_device.download(actual_outputs);
    root_device.download(root_after);
    exact(root_after, root, "canonical root", 0);

    sm120::Qwen4CudaGdn reference(device, shape.key_heads, heads, shape.key_width, shape.value_width);
    std::vector<std::vector<float>> expected_states;
    expected_states.reserve(nodes);
    for (size_t node = 0; node < nodes; ++node) {
        reference.restore(parents[node] < 0 ? root : expected_states[parents[node]]);
        const auto expected_output = reference.step(
            std::span(q).subspan(node * keys, keys), std::span(k).subspan(node * keys, keys),
            std::span(v).subspan(node * rows, rows), std::span(alpha).subspan(node * heads, heads),
            std::span(beta).subspan(node * heads, heads), scale);
        expected_states.push_back(reference.checkpoint());
        exact(std::span(actual_outputs).subspan(node * rows, rows), expected_output, "BF16 recurrence", node);
        exact(std::span(actual_states).subspan(node * state_width, state_width), expected_states.back(), "FP32 state", node);
    }
    std::cout << "device=" << device << " dk=" << shape.key_width << " dv=" << shape.value_width
              << " nodes=" << nodes << " GDN tree recurrence and state exact PASS\n";
}

void test_invalid_tree() {
    // Validation takes place before any CUDA work is submitted.
    float root, q, k, v, alpha, beta, states, output;
    const sm120::Qwen4GdnTreeBuffers buffers{&root, &q, &k, &v, &alpha, &beta, &states, &output};
    constexpr sm120::Qwen4GdnTreeShape shape{1, 1, 1, 1};
    const std::vector<std::vector<int>> invalid{{}, {0}, {-1, -1}, {-1, 1}, {-1, 0, 3}, std::vector<int>(33, -1)};
    for (const auto& parents : invalid) {
        try {
            sm120::launch_qwen4_gdn_tree(nullptr, shape, parents, buffers, 1.0f);
        } catch (const std::invalid_argument&) {
            continue;
        }
        throw std::runtime_error("invalid GDN tree topology accepted");
    }
}

} // namespace

int main(int argc, char** argv) try {
    test_invalid_tree();
    if (argc == 2 && std::string_view(argv[1]) == "--validate-only") {
        std::cout << "invalid GDN tree topology rejected before CUDA submission PASS\n";
        return 0;
    }
    if (argc != 1)
        throw std::invalid_argument("expected no arguments or --validate-only");
    int devices = 0;
    check(cudaGetDeviceCount(&devices));
    if (!devices)
        throw std::runtime_error("no CUDA device for the GDN tree test");
    const int root_only[]{-1};
    const int mixed[]{-1, 0, 1, 0, 2, 1, 3, 5};
    std::vector<int> chain(8), wide(8, 0);
    std::iota(chain.begin(), chain.end(), -1);
    wide.front() = -1;
    for (int device = 0; device < devices && device < 2; ++device) {
        test(device, {2, 6, 11, 19}, root_only);
        test(device, {2, 6, 11, 19}, mixed);
        test(device, {2, 6, 11, 19}, chain);
        test(device, {16, 32, 128, 128}, wide);
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
