#include "../backends/qwen4_dense_cuda.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cassert>
#include <cmath>
#include <iostream>

int main() {
    constexpr size_t rows = 16, columns = 128;
    std::vector<unsigned char> codes(rows * columns), scales(rows * (columns / 16));
    for (size_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<unsigned char>(int(i % 23) - 11);
    const auto scale = __half_as_ushort(__float2half(0.125f));
    for (size_t i = 0; i < scales.size(); i += 2) {
        scales[i] = scale & 255;
        scales[i + 1] = scale >> 8;
    }
    for (int device : {0, 1}) {
        assert(cudaSetDevice(device) == cudaSuccess);
        sm120::Qwen4CudaDense matrix(device, rows, columns, columns, columns / 16, codes, scales);
        std::vector<float> input(columns);
        for (size_t i = 0; i < columns; ++i) input[i] = float(int(i % 17) - 8) / 8;
        const auto expected = matrix.forward(input);
        float* activation = nullptr;
        cudaEvent_t ready;
        assert(cudaMalloc(&activation, columns * sizeof(float)) == cudaSuccess);
        assert(cudaMemcpy(activation, input.data(), columns * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
        assert(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming) == cudaSuccess);
        assert(cudaEventRecord(ready) == cudaSuccess);
        const sm120::Qwen4DeviceActivation view{activation, columns, device, ready};
        const std::array matrices{&matrix};
        const auto actual = sm120::Qwen4CudaDense::read_device_group(
            sm120::Qwen4CudaDense::project_device_group(matrices, view));
        if (actual.size() != 1 || actual[0] != expected)
            throw std::runtime_error("Q8 device output differs");
        bool rejected = false;
        try {
            sm120::Qwen4CudaDense::project_device_group(matrices, {activation, columns, 1 - device, ready});
        } catch (const std::invalid_argument&) { rejected = true; }
        if (!rejected) throw std::runtime_error("Q8 accepted the wrong device");
        cudaEventDestroy(ready);
        cudaFree(activation);
        std::cout << "GPU " << device << " Q8 device projection exact, wrong device rejected PASS\n";
    }
}
