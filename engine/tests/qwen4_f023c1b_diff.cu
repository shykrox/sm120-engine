#include "../resident/dflash2_qwen4_precision.cuh"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/window_gemm.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace sm120_precision = sm120::resident::dflash2::qwen4_precision;
namespace basalt_kernels = basalt::kernels;
namespace basalt_gemm = basalt_kernels::wgemm;

constexpr int rows = 8;
constexpr int hidden = 2048;
constexpr int intermediate = 6144;
constexpr int group = 16;
constexpr int groups = hidden / group;
constexpr int delta_stride = 4 * groups;
constexpr int threads = 256;
constexpr float epsilon = 1e-6f;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
}

template <typename T>
class DeviceBuffer {
    T* pointer_ = nullptr;
    size_t size_;

public:
    explicit DeviceBuffer(size_t size) : size_(size) {
        if (size) check(cudaMalloc(&pointer_, size * sizeof(T)), "allocate device buffer");
    }

    explicit DeviceBuffer(const std::vector<T>& values) : DeviceBuffer(values.size()) {
        if (size_) check(cudaMemcpy(pointer_, values.data(), size_ * sizeof(T), cudaMemcpyHostToDevice), "upload fixture");
    }

    ~DeviceBuffer() { cudaFree(pointer_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    T* get() const { return pointer_; }

    std::vector<T> download() const {
        std::vector<T> values(size_);
        check(cudaMemcpy(values.data(), pointer_, size_ * sizeof(T), cudaMemcpyDeviceToHost), "download result");
        return values;
    }
};

// Draw from a fixed integer sequence and scale by a power of two. This avoids
// dependence on library random distributions or transcendental functions.
std::vector<float> fixture(size_t size, uint32_t seed, float scale) {
    std::vector<float> values(size);
    for (float& value : values) {
        seed = 1664525u * seed + 1013904223u;
        value = float(int(seed >> 16) - 32768) * scale;
    }
    return values;
}

std::vector<__nv_bfloat16> narrow_bf16(const std::vector<float>& values) {
    std::vector<__nv_bfloat16> narrowed;
    narrowed.reserve(values.size());
    for (float value : values) narrowed.push_back(__float2bfloat16_rn(value));
    return narrowed;
}

std::vector<float> widen_bf16(const std::vector<__nv_bfloat16>& values) {
    std::vector<float> widened;
    widened.reserve(values.size());
    for (auto value : values) widened.push_back(__bfloat162float(value));
    return widened;
}

template <typename T>
void compare(const char* fixture_name, const char* stage, int width,
             const std::vector<T>& reference, const std::vector<T>& observed) {
    if (reference.size() != size_t(rows * width) || observed.size() != reference.size())
        throw std::runtime_error(std::string(stage) + ": result size mismatch");
    double error_squared = 0;
    double reference_squared = 0;
    double max_abs = 0;
    size_t different = 0;
    size_t different_per_row[rows]{};
    for (size_t i = 0; i < reference.size(); ++i) {
        const float expected = float(reference[i]);
        const float actual = float(observed[i]);
        if (!std::isfinite(expected) || !std::isfinite(actual))
            throw std::runtime_error(std::string(stage) + ": non-finite result at element " + std::to_string(i));
        if (std::bit_cast<uint32_t>(actual) != std::bit_cast<uint32_t>(expected)) {
            ++different;
            ++different_per_row[i / width];
        }
        const double error = double(actual) - expected;
        error_squared += error * error;
        reference_squared += double(expected) * expected;
        max_abs = std::max(max_abs, std::abs(error));
    }
    if (!reference_squared) throw std::runtime_error(std::string(stage) + ": all-zero reference output");

    std::cout << "{\"fixture\":\"" << fixture_name << "\",\"stage\":\"" << stage
              << "\",\"rows\":" << rows << ",\"width\":" << width
              << ",\"relative_l2\":" << std::sqrt(error_squared / reference_squared)
              << ",\"max_abs\":" << max_abs << ",\"different_bits\":" << different
              << ",\"different_bits_per_row\":[";
    for (int row = 0; row < rows; ++row) std::cout << (row ? "," : "") << different_per_row[row];
    std::cout << "]}\n";
}

void run_synthetic() {
    auto activations = fixture(rows * hidden, 1, 0x1p-13f);
    std::fill_n(activations.begin() + 2 * hidden, hidden, 0.0f);
    auto weights = fixture(hidden, 2, 0x1p-16f);
    for (float& weight : weights) weight += 1.0f;

    const auto norm_weight_bf16 = narrow_bf16(weights);
    const DeviceBuffer<float> input(activations), norm_weight_f32(widen_bf16(norm_weight_bf16));
    const DeviceBuffer<__nv_bfloat16> norm_weight(norm_weight_bf16);
    DeviceBuffer<float> basalt_norm(rows * hidden), sm120_norm(rows * hidden);
    DeviceBuffer<__nv_bfloat16> basalt_pack(rows * hidden), sm120_pack(rows * hidden);

    basalt_kernels::wgemm::norm_pack(input.get(), norm_weight_f32.get(), epsilon, hidden, rows,
                                    basalt_pack.get(), basalt_norm.get(), nullptr);
    sm120_precision::normalize<<<rows, sm120_precision::normalization_threads>>>(
        input.get(), norm_weight.get(), sm120_norm.get(), sm120_pack.get(), hidden, epsilon);
    check(cudaGetLastError(), "launch SM120 normalization");
    compare("synthetic", "normalize_f32", hidden, basalt_norm.download(), sm120_norm.download());
    compare("synthetic", "normalize_bf16", hidden, basalt_pack.download(), sm120_pack.download());

    const auto conv_base_bf16 = narrow_bf16(fixture(4 * hidden, 3, 0x1p-17f));
    const DeviceBuffer<__nv_bfloat16> conv_base(conv_base_bf16);
    const DeviceBuffer<float> conv_base_f32(widen_bf16(conv_base_bf16));
    const DeviceBuffer<float> delta(fixture(rows * delta_stride, 4, 0x1p-18f));
    const dim3 conv_grid((hidden + threads - 1) / threads, rows);

    basalt_kernels::WindowSegs segment;
    segment.n = 1;
    segment.row0[1] = rows;
    basalt_kernels::dyn_conv2_bf16(input.get(), delta.get(), delta_stride, conv_base_f32.get(), basalt_pack.get(),
                                  rows, hidden, group, nullptr, &segment);
    sm120_precision::convolve_pack<<<conv_grid, threads>>>(input.get(), delta.get(), conv_base.get(), sm120_pack.get(),
                                                          hidden, group, 0);
    check(cudaGetLastError(), "launch SM120 input convolution");
    compare("synthetic", "convolve_pack_bf16", hidden, basalt_pack.download(), sm120_pack.download());

    const auto residual = fixture(rows * hidden, 5, 0x1p-13f);
    DeviceBuffer<float> basalt_residual(residual), sm120_residual(residual);
    basalt_kernels::dyn_conv2_add(input.get(), delta.get() + 2 * groups, delta_stride, conv_base_f32.get() + 2 * hidden,
                                 basalt_residual.get(), rows, hidden, group, nullptr, &segment);
    sm120_precision::convolve_add<<<conv_grid, threads>>>(input.get(), delta.get(), conv_base.get(), sm120_residual.get(),
                                                         hidden, group, 1);
    check(cudaGetLastError(), "launch SM120 output convolution");
    compare("synthetic", "convolve_add_f32", hidden, basalt_residual.download(), sm120_residual.download());

    constexpr int elements = rows * intermediate;
    const DeviceBuffer<float> gate(fixture(elements, 6, 0x1p-10f)), up(fixture(elements, 7, 0x1p-13f));
    DeviceBuffer<__nv_bfloat16> basalt_mlp(elements), sm120_mlp(elements);
    basalt_kernels::swiglu_bf16(gate.get(), up.get(), basalt_mlp.get(), rows, intermediate, intermediate, nullptr);
    sm120_precision::swiglu<<<(elements + threads - 1) / threads, threads>>>(gate.get(), up.get(), sm120_mlp.get(), elements);
    check(cudaGetLastError(), "launch SM120 SwiGLU");
    compare("synthetic", "swiglu_bf16", intermediate, basalt_mlp.download(), sm120_mlp.download());
}

std::vector<__nv_bfloat16> read_bf16(const std::filesystem::path& path, size_t count) {
    static_assert(std::endian::native == std::endian::little);
    static_assert(sizeof(__nv_bfloat16) == 2);
    std::vector<__nv_bfloat16> data(count);
    std::ifstream input(path, std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(data.data()), data.size() * sizeof(data.front())) ||
        input.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("invalid BF16 fixture file " + path.string());
    for (auto value : data) {
        if (!std::isfinite(__bfloat162float(value)))
            throw std::runtime_error("non-finite BF16 fixture element in " + path.string());
    }
    return data;
}

void compare_archived_projection(const std::vector<__nv_bfloat16>& input,
                                 const std::vector<__nv_bfloat16>& weight,
                                 const DeviceBuffer<float>& activation_f32,
                                 const std::vector<float>& cpu_delta) {
    const DeviceBuffer<__nv_bfloat16> activation_bf16(input), weights(weight);
    DeviceBuffer<__nv_bfloat16> basalt_activation(basalt_gemm::act_bytes(hidden) / sizeof(__nv_bfloat16));
    basalt_gemm::pack(activation_f32.get(), hidden, hidden, rows, basalt_activation.get(), nullptr);
    std::vector<__nv_bfloat16> packed_input(input.size());
    check(cudaMemcpy(packed_input.data(), basalt_activation.get(), input.size() * sizeof(input.front()),
                     cudaMemcpyDeviceToHost), "download Basalt packed inputs");
    for (size_t i = 0; i < input.size(); ++i) {
        if (__bfloat16_as_ushort(packed_input[i]) != __bfloat16_as_ushort(input[i]))
            throw std::runtime_error("Basalt activation pack changed an archived BF16 input at element " + std::to_string(i));
    }

    DeviceBuffer<float> basalt_delta(rows * delta_stride), cublas_delta(rows * delta_stride);
    basalt_gemm::Call call;
    call.fmt = basalt_gemm::Format::Bf16;
    call.K = hidden;
    call.m[0].w = reinterpret_cast<const uint8_t*>(weights.get());
    call.m[0].rows = delta_stride;
    call.m[0].y = basalt_delta.get();
    call.m[0].ld_y = delta_stride;

    static_assert(rows <= basalt_gemm::kRows);
    size_t partial_count = 0, ticket_count = 0;
    basalt_gemm::workspace_need(call, partial_count, ticket_count);
    DeviceBuffer<float> partial(partial_count);
    DeviceBuffer<int32_t> tickets{std::vector<int32_t>(ticket_count)};
    const basalt_gemm::Workspace workspace{partial.get(), tickets.get(), partial_count, ticket_count};
    basalt_gemm::gemm(call, basalt_activation.get(), rows, workspace, nullptr);

    cublasHandle_t handle = nullptr;
    check(cublasCreate(&handle), "create archived projection cuBLAS handle");
    const float alpha = 1.0f, beta = 0.0f;
    const auto status = cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, delta_stride, rows, hidden,
                                     &alpha, weights.get(), CUDA_R_16BF, hidden,
                                     activation_bf16.get(), CUDA_R_16BF, hidden,
                                     &beta, cublas_delta.get(), CUDA_R_32F, delta_stride,
                                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    const auto destroy_status = cublasDestroy(handle);
    check(status, "project archived input with cuBLAS BF16 to FP32");
    check(destroy_status, "destroy archived projection cuBLAS handle");

    std::cout << "{\"fixture\":\"f023c_archived_input\",\"stage\":\"conv_delta_basalt_workspace\""
              << ",\"matching_packed_bf16_words\":" << input.size()
              << ",\"partial_floats\":" << partial_count << ",\"tickets\":" << ticket_count << "}\n";
    const auto basalt = basalt_delta.download();
    const auto cublas = cublas_delta.download();
    compare("f023c_archived_input", "conv_delta_cublas_vs_basalt_fp32", delta_stride, basalt, cublas);
    compare("f023c_archived_input", "conv_delta_basalt_vs_cpu_fp32", delta_stride, cpu_delta, basalt);
    compare("f023c_archived_input", "conv_delta_cublas_vs_cpu_fp32", delta_stride, cpu_delta, cublas);
}

void run_archived_convolution(const std::filesystem::path& directory) {
    const auto input_bf16 = read_bf16(directory / "input.bf16", rows * hidden);
    const auto weight_bf16 = read_bf16(directory / "weight.bf16", delta_stride * hidden);
    const auto base = read_bf16(directory / "base.bf16", 4 * hidden);
    const auto archived = read_bf16(directory / "observed.bf16", rows * hidden);
    const auto input = widen_bf16(input_bf16);
    const auto weight = widen_bf16(weight_bf16);

    // Both convolution kernels consume this shared delta. The FP64 dot and
    // FP32 conversion keep the historical GPU projection out of this comparison.
    std::vector<float> delta(rows * delta_stride);
    for (int row = 0; row < rows; ++row) {
        for (int out = 0; out < delta_stride; ++out) {
            double dot = 0;
            for (int in = 0; in < hidden; ++in)
                dot += double(input[row * hidden + in]) * weight[out * hidden + in];
            delta[row * delta_stride + out] = float(dot);
        }
    }

    const DeviceBuffer<float> activation(input), coefficient_delta(delta), base_f32(widen_bf16(base));
    compare_archived_projection(input_bf16, weight_bf16, activation, delta);
    const DeviceBuffer<__nv_bfloat16> base_bf16(base);
    DeviceBuffer<__nv_bfloat16> basalt_pack(rows * hidden), sm120_pack(rows * hidden);
    basalt_kernels::WindowSegs segment;
    segment.n = 1;
    segment.row0[1] = rows;
    basalt_kernels::dyn_conv2_bf16(activation.get(), coefficient_delta.get(), delta_stride, base_f32.get(),
                                  basalt_pack.get(), rows, hidden, group, nullptr, &segment);
    sm120_precision::convolve_pack<<<dim3((hidden + threads - 1) / threads, rows), threads>>>(
        activation.get(), coefficient_delta.get(), base_bf16.get(), sm120_pack.get(), hidden, group, 0);
    check(cudaGetLastError(), "launch SM120 archived-input convolution");
    const auto basalt = basalt_pack.download();
    compare("f023c_archived_input", "convolve_pack_bf16", hidden, basalt, sm120_pack.download());
    compare("f023c_archived_input", "basalt_convolve_vs_archived_bf16", hidden, archived, basalt);
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 2) {
        std::cerr << "usage: " << argv[0] << " [archived-fixture-directory]\n";
        return 2;
    }
    try {
        std::cout << std::setprecision(10);
        if (argc == 2) run_archived_convolution(argv[1]);
        run_synthetic();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
