// Reproduce a complete M=1 p42 projection on captured quantized activations.
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Byte = std::uint8_t;
using Word = std::uint32_t;
using Bits = std::uint16_t;
constexpr std::size_t workspace_bytes = 16 * 1024 * 1024;

void cuda_check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

void blas_check(cublasStatus_t result) {
    if (result != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasLtGetStatusName(result));
}

template<typename T>
struct Device {
    T* pointer{};
    explicit Device(std::size_t count) { cuda_check(cudaMalloc(&pointer, count * sizeof(T))); }
    ~Device() { cudaFree(pointer); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    void upload(const std::vector<T>& data) {
        cuda_check(cudaMemcpy(pointer, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    }

    std::vector<T> download(std::size_t count) const {
        std::vector<T> result(count);
        cuda_check(cudaMemcpy(result.data(), pointer, count * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }
};

struct Blas {
    cublasLtHandle_t handle{};
    cublasLtMatmulPreference_t preferences{};
    cublasLtMatmulDesc_t operation{};
    cublasLtMatrixLayout_t a{}, b{}, bf16{}, fp32{};

    ~Blas() {
        if (fp32) cublasLtMatrixLayoutDestroy(fp32);
        if (bf16) cublasLtMatrixLayoutDestroy(bf16);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (operation) cublasLtMatmulDescDestroy(operation);
        if (preferences) cublasLtMatmulPreferenceDestroy(preferences);
        if (handle) cublasLtDestroy(handle);
    }

    void initialize(int n, int k, const Byte* a_scale, const Byte* b_scale) {
        blas_check(cublasLtCreate(&handle));
        blas_check(cublasLtMatmulPreferenceCreate(&preferences));
        const std::uint32_t reduction = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        blas_check(cublasLtMatmulPreferenceSetAttribute(preferences, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                         &reduction, sizeof(reduction)));
        blas_check(cublasLtMatmulPreferenceSetAttribute(preferences, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                         &workspace_bytes, sizeof(workspace_bytes)));
        blas_check(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        const cublasOperation_t tran = CUBLAS_OP_T;
        const auto scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        blas_check(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &tran, sizeof(tran)));
        blas_check(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                                   &scale_mode, sizeof(scale_mode)));
        blas_check(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                                   &scale_mode, sizeof(scale_mode)));
        blas_check(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                   &a_scale, sizeof(a_scale)));
        blas_check(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                   &b_scale, sizeof(b_scale)));
        blas_check(cublasLtMatrixLayoutCreate(&a, CUDA_R_4F_E2M1, k, 1, k));
        blas_check(cublasLtMatrixLayoutCreate(&b, CUDA_R_4F_E2M1, k, n, k));
        blas_check(cublasLtMatrixLayoutCreate(&bf16, CUDA_R_16BF, 1, n, 1));
        blas_check(cublasLtMatrixLayoutCreate(&fp32, CUDA_R_32F, 1, n, 1));
    }

    cublasLtMatmulHeuristicResult_t heuristic(cublasLtMatrixLayout_t output) const {
        cublasLtMatmulHeuristicResult_t result{};
        int found = 0;
        blas_check(cublasLtMatmulAlgoGetHeuristic(handle, operation, a, b, output, output,
                                                  preferences, 1, &result, &found));
        if (found != 1 || result.workspaceSize > workspace_bytes)
            throw std::runtime_error("cuBLASLt heuristic unavailable");
        blas_check(result.state);
        return result;
    }

    void run(cublasLtMatrixLayout_t layout, const cublasLtMatmulHeuristicResult_t& choice,
             float alpha, const Byte* activation, const Byte* weight, void* output, Byte* workspace) const {
        const float beta = 0;
        blas_check(cublasLtMatmul(handle, operation, &alpha, activation, a, weight, b, &beta, output, layout,
                                  output, layout, &choice.algo, workspace, choice.workspaceSize, nullptr));
    }
};

std::int32_t setting(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t key) {
    std::int32_t result{};
    blas_check(cublasLtMatmulAlgoConfigGetAttribute(&algo, key, &result, sizeof(result), nullptr));
    return result;
}

void describe(const cublasLtMatmulAlgo_t& algo) {
    std::cout << "{\"id\":" << setting(algo, CUBLASLT_ALGO_CONFIG_ID)
              << ",\"tile\":" << setting(algo, CUBLASLT_ALGO_CONFIG_TILE_ID)
              << ",\"split_k\":" << setting(algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM)
              << ",\"reduction\":" << setting(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME) << '}';
}

// Fragment and scale selectors follow the validated paged_qk probe. Each warp
// computes 16 copies of the activation against eight weight rows and emits row zero.
template<bool reverse>
__global__ void mma_projection(const Word* a, const Byte* as, const Word* b, const Byte* bs, int k, float* out) {
    const int column = blockIdx.x * 8 + threadIdx.x / 4;
    const int lane = threadIdx.x % 4;
    const auto* weight = b + column * (k / 8);
    const auto* scales = bs + (column / 128) * (k / 64) * 512 + (column % 32) * 16 + (column % 128 / 32) * 4;
    const Bits selector = 0;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (int i = 0; i < k / 64; ++i) {
        const int group = reverse ? k / 64 - 1 - i : i;
        const int part = group * 8 + lane;
        const Word scale_a = *reinterpret_cast<const Word*>(as + group * 512);
        const Word scale_b = *reinterpret_cast<const Word*>(scales + group * 512);
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
            "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %4, %5, %5}, {%6, %7},"
            " {%0, %1, %2, %3}, {%8}, {%10, %10}, {%9}, {%10, %10};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a[part]), "r"(a[part + 4]), "r"(weight[part]), "r"(weight[part + 4]),
              "r"(scale_a), "r"(scale_b), "h"(selector));
    }
    if (threadIdx.x < 4) {
        out[blockIdx.x * 8 + 2 * lane] = d0;
        out[blockIdx.x * 8 + 2 * lane + 1] = d1;
    }
}

template<typename T>
std::vector<T> read(std::istream& stream, std::size_t n) {
    std::vector<T> result(n);
    if (!stream.read(reinterpret_cast<char*>(result.data()), n * sizeof(T)))
        throw std::runtime_error("truncated replay input");
    return result;
}

void require_eof(std::istream& stream) {
    if (stream.peek() != std::char_traits<char>::eof()) throw std::runtime_error("excess replay input");
}

float bf16_value(Bits bits) { return __bfloat162float(__ushort_as_bfloat16(bits)); }

void compare(const char* label, const std::vector<float>& accumulators, float alpha, int row,
             const std::vector<Bits>& historical) {
    std::size_t different = 0;
    double squared = 0;
    float maximum = 0;
    for (std::size_t col = 0; col < historical.size(); ++col) {
        const auto rounded = __float2bfloat16_rn(accumulators[col] * alpha);
        if (!std::isfinite(accumulators[col]) || !std::isfinite(__bfloat162float(rounded)))
            throw std::runtime_error("nonfinite accumulator or projection");
        different += __bfloat16_as_ushort(rounded) != historical[col];
        const float error = std::abs(__bfloat162float(rounded) - bf16_value(historical[col]));
        squared += double(error) * error;
        maximum = std::max(maximum, error);
    }
    std::cout << ",\"" << label << "\":{\"different_bf16_rows\":" << different
              << ",\"max_abs\":" << maximum << ",\"rms\":" << std::sqrt(squared / historical.size())
              << ",\"row_accumulator\":" << accumulators[row] << ",\"row_bf16\":"
              << __bfloat162float(__float2bfloat16_rn(accumulators[row] * alpha)) << '}';
}

void run(const char* pack_path, const char* activation_path, const char* historical_path, int row) {
    std::ifstream pack(pack_path, std::ios::binary);
    const auto magic = read<char>(pack, 8);
    const auto shape = read<std::uint64_t>(pack, 2);
    const auto global = read<float>(pack, 2);
    const float alpha = global[0] * global[1];
    if (std::memcmp(magic.data(), "SM120P42", 8) || shape[0] == 0 || shape[1] == 0 ||
            shape[0] > 65536 || shape[1] > 65536 || shape[0] % 64 || shape[1] % 64 ||
            row < 0 || static_cast<std::uint64_t>(row) >= shape[0] || !std::isfinite(alpha) || alpha <= 0)
        throw std::runtime_error("invalid p42 header or witness row");
    const int n = int(shape[0]), k = int(shape[1]);
    const std::size_t as_size = (k / 64) * 512, bs_size = ((n + 127) / 128) * as_size;
    std::ifstream activation(activation_path, std::ios::binary), baseline(historical_path, std::ios::binary);
    Device<Byte> a(k / 2), as(as_size), b(std::size_t(n) * k / 2), bs(bs_size), workspace(workspace_bytes);
    Device<Bits> bf16(n);
    Device<float> fp32(n), forward(n), reverse(n);
    a.upload(read<Byte>(activation, k / 2));
    as.upload(read<Byte>(activation, as_size));
    b.upload(read<Byte>(pack, std::size_t(n) * k / 2));
    bs.upload(read<Byte>(pack, bs_size));
    const auto historical = read<Bits>(baseline, n);
    require_eof(pack);
    require_eof(activation);
    require_eof(baseline);
    Blas blas;
    blas.initialize(n, k, as.pointer, bs.pointer);
    const auto bf16_algo = blas.heuristic(blas.bf16);
    cublasLtMatmulHeuristicResult_t fp32_algo{};
    const auto check = cublasLtMatmulAlgoCheck(blas.handle, blas.operation, blas.a, blas.b, blas.fp32, blas.fp32,
                                              &bf16_algo.algo, &fp32_algo);
    const auto status = check == CUBLAS_STATUS_SUCCESS ? fp32_algo.state : check;
    if (status != CUBLAS_STATUS_SUCCESS || fp32_algo.workspaceSize > workspace_bytes)
        fp32_algo = blas.heuristic(blas.fp32);
    blas.run(blas.bf16, bf16_algo, alpha, a.pointer, b.pointer, bf16.pointer, workspace.pointer);
    blas.run(blas.fp32, fp32_algo, 1.0f, a.pointer, b.pointer, fp32.pointer, workspace.pointer);
    mma_projection<false><<<n / 8, 32>>>(reinterpret_cast<Word*>(a.pointer), as.pointer,
                                         reinterpret_cast<Word*>(b.pointer), bs.pointer, k, forward.pointer);
    cuda_check(cudaGetLastError());
    mma_projection<true><<<n / 8, 32>>>(reinterpret_cast<Word*>(a.pointer), as.pointer,
                                        reinterpret_cast<Word*>(b.pointer), bs.pointer, k, reverse.pointer);
    cuda_check(cudaGetLastError());
    const auto actual = bf16.download(n);
    std::size_t different = 0;
    for (int col = 0; col < n; ++col) {
        if (!std::isfinite(bf16_value(actual[col]))) throw std::runtime_error("nonfinite cuBLASLt BF16 output");
        different += actual[col] != historical[col];
    }
    std::cout << std::setprecision(10) << "{\"n\":" << n << ",\"k\":" << k << ",\"row\":" << row
              << ",\"alpha\":" << alpha << ",\"cublaslt_version\":" << cublasLtGetVersion()
              << ",\"cublas_bf16\":{\"different_bf16_rows\":" << different << ",\"row_bf16\":"
              << bf16_value(actual[row]) << ",\"algorithm\":";
    describe(bf16_algo.algo);
    std::cout << "},\"cublas_bf16_algo_fp32_check\":\"" << cublasLtGetStatusName(status)
              << "\",\"cublas_fp32_algorithm\":";
    describe(fp32_algo.algo);
    compare("cublas_fp32", fp32.download(n), alpha, row, historical);
    compare("ptx_forward", forward.download(n), alpha, row, historical);
    compare("ptx_reverse", reverse.download(n), alpha, row, historical);
    std::cout << "}\n";
    if (different) throw std::runtime_error("cuBLASLt BF16 did not reproduce the archived projection");
}

int main(int argc, char** argv) {
    try {
        if (argc != 5) throw std::runtime_error("usage: p42-repro PACK ACTIVATION M07-BF16 ROW");
        run(argv[1], argv[2], argv[3], std::stoi(argv[4]));
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
