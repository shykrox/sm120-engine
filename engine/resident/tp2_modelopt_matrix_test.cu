#include "tp2_modelopt.cuh"

#include <cmath>
#include <iostream>
#include <random>

using namespace sm120;
using namespace sm120::resident;

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct DeviceBuffer {
    T* pointer{};
    explicit DeviceBuffer(size_t count) { check(cudaMalloc(&pointer, count * sizeof(T))); }
    ~DeviceBuffer() { cudaFree(pointer); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

constexpr size_t n = 64, k = 128, max_m = 129;
constexpr size_t workspace_bytes = 16 * 1024 * 1024;

void pack(const float* input, uint8_t* payload, uint8_t* scales, size_t count) {
    constexpr size_t threads = 128;
    const auto groups = count * k / nvfp4_cuda::group_width;
    check(cudaMemset(scales, 0, packed_v1::scale_bytes(count, k)));
    nvfp4_cuda::pack<<<(groups + threads - 1) / threads, threads>>>(payload, scales, input, count, k, 1, true);
    check(cudaGetLastError());
}

template<class T> void compare(const ModelOptBlas& blas, const float* input, const uint8_t* weight,
                               const uint8_t* weight_scales, void* workspace) {
    constexpr bool partial = std::is_same_v<T, float>;
    const float alpha = partial ? 1.0f : 0.125f;
    DeviceBuffer<uint8_t> activation(max_m * k / 2), activation_scales(packed_v1::scale_bytes(max_m, k));
    DeviceBuffer<T> output(max_m * n);
    ModelOptPlan scalar;
    scalar.initialize(blas.handle, blas.preferences, workspace_bytes, n, k, 1, partial,
                      activation_scales.pointer, weight_scales);
    std::vector<T> reference(max_m * n), matrix(max_m * n);
    for (size_t row = 0; row < max_m; ++row) {
        pack(input + row * k, activation.pointer, activation_scales.pointer, 1);
        scalar.multiply(blas.handle, activation.pointer, weight, output.pointer, alpha, workspace, nullptr);
        check(cudaMemcpy(reference.data() + row * n, output.pointer, n * sizeof(T), cudaMemcpyDeviceToHost));
    }
    for (size_t count : {2, 7, 33, 129}) {
        pack(input, activation.pointer, activation_scales.pointer, count);
        ModelOptPlan block;
        block.initialize(blas.handle, blas.preferences, workspace_bytes, n, k, count, partial,
                         activation_scales.pointer, weight_scales);
        block.multiply(blas.handle, activation.pointer, weight, output.pointer, alpha, workspace, nullptr);
        check(cudaMemcpy(matrix.data(), output.pointer, count * n * sizeof(T), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < count * n; ++i) {
            if (!std::isfinite(float(matrix[i])) || float(matrix[i]) != float(reference[i]))
                throw std::runtime_error("ModelOpt matrix mismatch at M=" + std::to_string(count) +
                    ", i=" + std::to_string(i) + (partial ? " (FP32)" : " (BF16)"));
        }
    }
}

void test() {
    // Dyadic, nonuniform samples give varying E2M1 data and UE4M3 scales in
    // both tile axes while keeping the synthetic accumulation exact in FP32.
    std::mt19937 random(120);
    std::vector<float> host((max_m + n) * k);
    for (size_t i = 0; i < host.size(); ++i)
        host[i] = std::ldexp(float(int(random() % 17) - 8), -int(i / 16 % 5));
    DeviceBuffer<float> data(host.size());
    DeviceBuffer<uint8_t> weight(n * k / 2), weight_scales(packed_v1::scale_bytes(n, k)), workspace(workspace_bytes);
    check(cudaMemcpy(data.pointer, host.data(), host.size() * sizeof(float), cudaMemcpyHostToDevice));
    pack(data.pointer + max_m * k, weight.pointer, weight_scales.pointer, n);
    ModelOptBlas blas(workspace_bytes);
    compare<__nv_bfloat16>(blas, data.pointer, weight.pointer, weight_scales.pointer, workspace.pointer);
    compare<float>(blas, data.pointer, weight.pointer, weight_scales.pointer, workspace.pointer);
}

} // namespace

int main() try {
    int devices = 0;
    check(cudaGetDeviceCount(&devices));
    if (!devices) throw std::runtime_error("A CUDA device is required");
    for (int device = 0; device < devices; ++device) {
        check(cudaSetDevice(device));
        test();
        std::cout << "GPU " << device << ": ModelOpt BF16 and FP32 GEMM match M=1 at M=2,7,33,129\n";
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
