#include "../backends/qwen4_gdn_cuda.hpp"
#include "../backends/qwen4_hc_cuda.hpp"

#include <cuda_runtime.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(result));
}

float bf16(float value) {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    return std::bit_cast<float>((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000);
}

void exact(std::span<const float> actual, std::span<const float> expected, const char* stage) {
    if (actual.size() != expected.size())
        throw std::runtime_error(std::string(stage) + " shape mismatch");
    for (size_t i = 0; i < actual.size(); ++i)
        if (std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(expected[i]))
            throw std::runtime_error(std::string(stage) + " differs at element " + std::to_string(i));
}

// The producer and consumer use an independent nonblocking stream. The event
// in each borrowed view is the only dependency on the recurrence stream.
struct Fixture {
    int device;
    cudaStream_t stream = nullptr;
    cudaEvent_t ready = nullptr;
    float* buffer = nullptr;
    size_t written = 0;

    explicit Fixture(int device) : device(device) {}
    ~Fixture() {
        if (stream) cudaStreamSynchronize(stream);
        if (ready) cudaEventDestroy(ready);
        if (buffer) cudaFree(buffer);
        if (stream) cudaStreamDestroy(stream);
    }

    void initialize(size_t floats) {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        check(cudaMalloc(&buffer, floats * sizeof(float)));
    }

    sm120::Qwen4DeviceActivation upload(std::span<const float> values) {
        float* destination = buffer + written;
        check(cudaMemcpyAsync(destination, values.data(), values.size_bytes(), cudaMemcpyHostToDevice, stream));
        written += values.size();
        return {destination, values.size(), device, ready};
    }

    std::vector<float> read(sm120::Qwen4DeviceActivation output, sm120::Qwen4CudaGdn* producer = nullptr) {
        if (output.device != device || !output.data || !output.ready)
            throw std::runtime_error("invalid returned CUDA GDN view");
        std::vector<float> values(output.size);
        check(cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(output.ready), 0));
        check(cudaMemcpyAsync(values.data(), output.data, values.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        if (producer) {
            check(cudaEventRecord(ready, stream));
            producer->wait_for_consumer({nullptr, 0, device, ready});
        }
        check(cudaStreamSynchronize(stream));
        return values;
    }
};

void test(int device, size_t key_heads, size_t value_heads, size_t dk, size_t dv) {
    constexpr float scale = 0.125f, epsilon = 1e-6f;
    const size_t keys = key_heads * dk, rows = value_heads * dv;
    check(cudaSetDevice(device));
    Fixture fixture(device);
    fixture.initialize(2 * (keys + rows + value_heads));
    sm120::Qwen4CudaGdn reference(device, key_heads, value_heads, dk, dv);
    sm120::Qwen4CudaGdn resident(device, key_heads, value_heads, dk, dv);

    uint32_t seed = 437;
    const auto sample = [&] {
        seed = seed * 1664525u + 1013904223u;
        return float(int(seed >> 24) - 128) / 1024.0f;
    };
    std::vector<float> initial(rows * dk), norm(dv), z(rows), q(keys), k(keys), v(rows);
    std::vector<float> alpha(value_heads), beta(value_heads);
    for (auto& value : initial)
        value = sample();
    for (auto& value : norm)
        value = bf16(1.0f + sample());
    resident.prepare_output(norm, epsilon);
    resident.restore(initial);
    reference.restore(initial);

    for (size_t token = 0; token < 3; ++token) {
        for (auto* values : {&q, &k, &v})
            for (auto& value : *values)
                value = sample();
        for (size_t i = 0; i < rows; ++i)
            z[i] = bf16(64.0f * sample());
        for (size_t i = 0; i < value_heads; ++i) {
            alpha[i] = i % 7 ? 0.85f + sample() : 0.0f;
            beta[i] = 0.45f + sample();
        }

        fixture.written = 0;
        const auto qd = fixture.upload(q), kd = fixture.upload(k), vd = fixture.upload(v);
        const auto ad = fixture.upload(alpha), bd = fixture.upload(beta), zd = fixture.upload(z);
        check(cudaEventRecord(fixture.ready, fixture.stream));
        const auto checkpoint = reference.checkpoint();
        if (!token) {
            for (auto bad : {sm120::Qwen4DeviceActivation{qd.data, qd.size, 1 - device, qd.ready},
                             sm120::Qwen4DeviceActivation{qd.data, qd.size - 1, device, qd.ready},
                             sm120::Qwen4DeviceActivation{qd.data, qd.size, device, nullptr}}) {
                try {
                    resident.step_device(bad, kd, vd, ad, bd, scale);
                    throw std::runtime_error("invalid GDN device input accepted");
                } catch (const std::invalid_argument&) {
                    exact(resident.checkpoint(), checkpoint, "invalid device input state");
                }
            }
        }

        const auto expected = reference.step(q, k, v, alpha, beta, scale);
        std::vector<float> gated(rows);
        for (size_t head = 0; head < value_heads; ++head) {
            const size_t start = head * dv;
            float squared = 0.0f;
            for (size_t d = 0; d < dv; ++d)
                squared += expected[start + d] * expected[start + d];
            const float rms = 1.0f / std::sqrt(squared / dv + epsilon);
            for (size_t d = 0; d < dv; ++d) {
                const size_t i = start + d;
                const float sigmoid = 1.0f / (1.0f + std::exp(-z[i]));
                gated[i] = bf16(expected[i] * rms * norm[d] * sigmoid);
            }
        }

        for (size_t replay = 0; replay < 2; ++replay) {
            const auto recurrent = resident.step_device(qd, kd, vd, ad, bd, scale);
            const auto output = resident.gate_device(recurrent, zd);
            if (!replay)
                exact(fixture.read(recurrent), expected, "device GDN recurrence");
            exact(fixture.read(output, &resident), gated, "device GDN output gate");
            exact(resident.checkpoint(), reference.checkpoint(), "device GDN checkpoint");
            if (!replay)
                resident.restore(checkpoint);
        }
    }
    std::cout << "device=" << device << " dk=" << dk << " dv=" << dv
              << " device GDN recurrence, RMS gate and checkpoint replay exact PASS\n";
}
} // namespace

int main() {
    for (int device : {0, 1}) {
        test(device, 2, 6, 11, 19);
        test(device, 16, 32, 128, 128);
    }
}
