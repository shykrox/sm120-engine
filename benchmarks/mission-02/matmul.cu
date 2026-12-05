#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
constexpr size_t mib = 1024 * 1024;
constexpr size_t workspace_bytes = 16 * mib;
constexpr int threads = 128;
constexpr unsigned seed = 0x5080135;

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}
void blas_check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(operation) + ": " + cublasLtGetStatusName(status));
}
#define CUDA(call) cuda_check((call), #call)
#define BLAS(call) blas_check((call), #call)

class Buffer {
public:
    explicit Buffer(size_t bytes) { if (bytes) CUDA(cudaMalloc(&ptr, bytes)); }
    ~Buffer() { if (ptr) cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void* ptr{};
};

struct Blas {
    cublasLtHandle_t handle{};
    cublasLtMatmulDesc_t operation{};
    cublasLtMatmulPreference_t preferences{};
    cublasLtMatrixLayout_t a{}, b{}, c{};
    ~Blas() {
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (preferences) cublasLtMatmulPreferenceDestroy(preferences);
        if (operation) cublasLtMatmulDescDestroy(operation);
        if (handle) cublasLtDestroy(handle);
    }
};

struct Timer {
    cudaEvent_t start{}, stop{};
    Timer() { CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&stop)); }
    ~Timer() { cudaEventDestroy(start); cudaEventDestroy(stop); }
    void begin() { CUDA(cudaEventRecord(start)); }
    float finish() {
        CUDA(cudaEventRecord(stop));
        CUDA(cudaEventSynchronize(stop));
        float value;
        CUDA(cudaEventElapsedTime(&value, start, stop));
        return value;
    }
};

enum class Activations { unit, matched_bf16, matched_quantized };

struct Mode {
    const char* name;
    cudaDataType_t dtype;
    int bits;
    cublasLtMatmulMatrixScale_t scale_mode;
    unsigned char scale_byte;
    int scale_block;
    bool expand_weights;
    Activations input = Activations::unit;
};
const std::array modes{
    Mode{"bf16", CUDA_R_16BF, 16, CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F, 0, 0, false},
    Mode{"fp16", CUDA_R_16F, 16, CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F, 0, 0, false},
    Mode{"fp8", CUDA_R_8F_E4M3, 8, CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F, 0, 0, false},
    Mode{"mxfp8", CUDA_R_8F_E4M3, 8, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0, 0x7f, 32, false},
    Mode{"nvfp4", CUDA_R_4F_E2M1, 4, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3, 0x38, 16, false},
    Mode{"mxfp4-probe", CUDA_R_4F_E2M1, 4, CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0, 0x7f, 32, false},
    Mode{"w4a16-materialized", CUDA_R_16BF, 16, CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F, 0, 0, true},
};

const std::array dynamic_modes{
    Mode{"bf16-matched", CUDA_R_16BF, 16, CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F,
         0, 0, false, Activations::matched_bf16},
    Mode{"nvfp4-dynamic", CUDA_R_4F_E2M1, 4, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3,
         0x38, 16, false, Activations::matched_quantized},
};

__host__ __device__ int sign_value(unsigned outer, unsigned k, bool weight) {
    // Asymmetric periodic inputs, exactly representable in every tested format.
    unsigned rotation = (outer + seed + (weight ? 3U : 0U)) & 7U;
    return ((k + rotation) & 7U) < (weight ? 3U : 5U) ? 1 : -1;
}

__host__ __device__ float activation_value(unsigned row, unsigned k) {
    constexpr float block_scales[] = {0.25f, 0.375f, 0.5f, 0.625f, 0.75f, 0.875f, 1.0f, 1.5f};
    constexpr float magnitudes[] = {6.0f, 1.5f, 4.0f, 0.5f};
    return sign_value(row, k, false) * magnitudes[k % 4] * block_scales[(row * 3 + k / 16) % 8];
}

__global__ void init_matched(__nv_bfloat16* result, size_t count, int k) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        result[i] = __float2bfloat16(activation_value(i / k, i % k));
}

__global__ void pack_activations(uint8_t* result, uint8_t* scales, const __nv_bfloat16* source, int m, int k) {
    const int groups_per_row = k / 16;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < size_t(m) * groups_per_row;
         i += gridDim.x * blockDim.x) {
        const int row = i / groups_per_row;
        const int group = i % groups_per_row;
        const size_t base = i * 16;
        float values[16];
        float maximum = 0;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            values[j] = __bfloat162float(source[base + j]);
            maximum = fmaxf(maximum, fabsf(values[j]));
        }
        const __nv_fp8_e4m3 scale(maximum / 6.0f);
        const float rounded_scale = float(scale);
        const float inverse_scale = rounded_scale > 0 ? 1.0f / rounded_scale : 0.0f;
        // cuBLASLt groups four K scaling factors across each group of 128 rows.
        const size_t tile_offset = (size_t(row / 128) * (groups_per_row / 4) + group / 4) * 512;
        const int within_tile = (row % 32) * 16 + (row % 128 / 32) * 4 + group % 4;
        scales[tile_offset + within_tile] = scale.__x;
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            result[(base + j) / 2] = __nv_fp4x2_e2m1(make_float2(values[j] * inverse_scale,
                                                               values[j + 1] * inverse_scale)).__x;
        }
    }
}

template <class T> __device__ T convert(int value);
template <> __device__ __nv_bfloat16 convert(int value) { return __float2bfloat16((float)value); }
template <> __device__ __half convert(int value) { return __float2half((float)value); }
template <> __device__ __nv_fp8_e4m3 convert(int value) { return __nv_fp8_e4m3((float)value); }

template <class T> __global__ void init_dense(T* output, size_t count, int k, bool weight) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        output[i] = convert<T>(sign_value(i / k, i % k, weight));
}

__global__ void init_fp4(uint8_t* output, size_t count, int k, bool weight) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const size_t j = 2 * i;
        const int low = sign_value(j / k, j % k, weight) > 0 ? 2 : 10;
        const int high = sign_value((j + 1) / k, (j + 1) % k, weight) > 0 ? 2 : 10;
        output[i] = low | (high << 4);
    }
}

__global__ void expand_fp4(__nv_bfloat16* output, const uint8_t* packed, size_t count) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        int nibble = (packed[i / 2] >> ((i % 2) * 4)) & 15;
        output[i] = __float2bfloat16(nibble == 2 ? 1.f : -1.f);
    }
}

template <class T> __global__ void verify(const T* output, int m, int n, int k, unsigned* errors) {
    const size_t count = size_t(m) * n;
    unsigned mismatch = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const int row = i % m;
        const int col = i / m;
        int dot = 0;
        for (int j = 0; j < 8; ++j) dot += sign_value(row, j, false) * sign_value(col, j, true);
        const auto expected = convert<T>(dot * (k / 8));
        mismatch += (float)output[i] != (float)expected;
    }
    if (mismatch) atomicAdd(errors, mismatch);
}

__global__ void verify_matched(const __nv_bfloat16* output, int m, int n, int k, unsigned* errors) {
    const size_t count = size_t(m) * n;
    unsigned mismatch = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        const unsigned row = i % m;
        const unsigned col = i / m;
        float dot = 0;
        // Both tensors repeat every 128 columns along K; the oracle never reads packed data.
        for (int j = 0; j < 128; ++j) dot += activation_value(row, j) * sign_value(col, j, true);
        const auto expected = __float2bfloat16(dot * (k / 128));
        mismatch += (float)output[i] != (float)expected;
    }
    if (mismatch) atomicAdd(errors, mismatch);
}

static double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void initialize(void* buffer, size_t elements, const Mode& mode, int k, bool weight, int blocks) {
    if (mode.bits == 4) init_fp4<<<blocks, threads>>>((uint8_t*)buffer, elements / 2, k, weight);
    else if (mode.dtype == CUDA_R_8F_E4M3) init_dense<<<blocks, threads>>>((__nv_fp8_e4m3*)buffer, elements, k, weight);
    else if (mode.dtype == CUDA_R_16F) init_dense<<<blocks, threads>>>((__half*)buffer, elements, k, weight);
    else init_dense<<<blocks, threads>>>((__nv_bfloat16*)buffer, elements, k, weight);
    CUDA(cudaGetLastError());
}

size_t scale_bytes(const Mode& mode, int outer, int k) {
    if (mode.bits == 16) return 0;
    if (!mode.scale_block) return sizeof(float);
    const int inner_tile = 4 * mode.scale_block;
    return ((size_t(outer) + 127) / 128) * ((size_t(k) + inner_tile - 1) / inner_tile) * 512;
}

void initialize_scale(const Buffer& buffer, size_t bytes, const Mode& mode) {
    if (!bytes) return;
    if (mode.scale_block) CUDA(cudaMemset(buffer.ptr, mode.scale_byte, bytes));
    else {
        const float one = 1.f;
        CUDA(cudaMemcpy(buffer.ptr, &one, sizeof(one), cudaMemcpyHostToDevice));
    }
}

std::vector<__nv_bfloat16> matched_host_reference(const Buffer& a, const Buffer& b, int m, int k) {
    // The test weights repeat every eight output columns. Accumulate their stored BF16 inputs across all K.
    constexpr int weight_period = 8;
    std::vector<__nv_bfloat16> activations(size_t(m) * k), weights(size_t(weight_period) * k);
    CUDA(cudaMemcpy(activations.data(), a.ptr, activations.size() * sizeof(activations[0]), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(weights.data(), b.ptr, weights.size() * sizeof(weights[0]), cudaMemcpyDeviceToHost));
    std::vector<__nv_bfloat16> reference(size_t(m) * weight_period);
    for (int col = 0; col < weight_period; ++col) {
        for (int row = 0; row < m; ++row) {
            double dot = 0;
            for (int j = 0; j < k; ++j)
                dot += double(float(activations[row * k + j])) * float(weights[col * k + j]);
            reference[col * m + row] = __float2bfloat16(static_cast<float>(dot));
        }
    }
    return reference;
}

int bf16_rank(__nv_bfloat16 value) {
    const __nv_bfloat16_raw bits = value;
    const int magnitude = bits.x & 0x7fff;
    return bits.x & 0x8000 ? -magnitude : magnitude;
}

void report_reduction(const Mode& mode, int sample, const Buffer& result, int m, int n,
                      const std::vector<__nv_bfloat16>& reference, unsigned mismatch) {
    std::vector<__nv_bfloat16> values(size_t(m) * n);
    CUDA(cudaMemcpy(values.data(), result.ptr, values.size() * sizeof(values[0]), cudaMemcpyDeviceToHost));
    unsigned host_mismatch = 0, nonfinite = 0;
    int max_ulp = 0;
    float max_abs = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        const auto expected = reference[i % reference.size()];
        const float got = float(values[i]), want = float(expected);
        host_mismatch += got != want;
        if (!std::isfinite(got)) {
            ++nonfinite;
            continue;
        }
        max_abs = std::max(max_abs, std::abs(got - want));
        max_ulp = std::max(max_ulp, std::abs(bf16_rank(values[i]) - bf16_rank(expected)));
        if (sample == 0 && i < reference.size() && got != want)
            std::fprintf(stderr, "%s row=%zu col=%zu expected=%g got=%g\n", mode.name, i % m, i / m, want, got);
    }
    std::fprintf(stderr, "%s sample=%d gpu_mismatch=%u host_mismatch=%u nonfinite=%u max_abs=%g max_ulp=%d\n",
                 mode.name, sample, mismatch, host_mismatch, nonfinite, max_abs, max_ulp);
    if (host_mismatch != mismatch) throw std::runtime_error("host and device oracles disagree");
}

int matmul(const Mode& mode, int m, int n, int k, int blocks, int gpu, int repeats,
           std::optional<uint32_t> reduction_mask = std::nullopt, bool force_compute_split = false) {
    const auto setup = Clock::now();
    const bool pack_input = mode.input == Activations::matched_quantized;
    Buffer a(size_t(m) * k * mode.bits / 8), b(size_t(n) * k * mode.bits / 8), c(size_t(m) * n * 2);
    Buffer packed(mode.expand_weights ? size_t(n) * k / 2 : 0);
    Buffer original_input(pack_input ? size_t(m) * k * sizeof(__nv_bfloat16) : 0);
    const size_t a_bytes = scale_bytes(mode, m, k), b_bytes = scale_bytes(mode, n, k);
    Buffer a_scale(a_bytes), b_scale(b_bytes), workspace(workspace_bytes), errors(sizeof(unsigned));
    if (mode.input == Activations::unit) initialize(a.ptr, size_t(m) * k, mode, k, false, blocks);
    else {
        auto input = static_cast<__nv_bfloat16*>(pack_input ? original_input.ptr : a.ptr);
        init_matched<<<blocks, threads>>>(input, size_t(m) * k, k);
        CUDA(cudaGetLastError());
    }
    if (mode.expand_weights) init_fp4<<<blocks, threads>>>((uint8_t*)packed.ptr, size_t(n) * k / 2, k, true);
    else initialize(b.ptr, size_t(n) * k, mode, k, true, blocks);
    if (pack_input) CUDA(cudaMemset(a_scale.ptr, 0, a_bytes));
    else initialize_scale(a_scale, a_bytes, mode);
    initialize_scale(b_scale, b_bytes, mode);
    CUDA(cudaMemset(c.ptr, 0, size_t(m) * n * 2));
    CUDA(cudaDeviceSynchronize());
    const double setup_ms = ms_since(setup);

    Blas blas;
    BLAS(cublasLtCreate(&blas.handle));
    BLAS(cublasLtMatmulDescCreate(&blas.operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    const cublasOperation_t tran = CUBLAS_OP_T;
    BLAS(cublasLtMatmulDescSetAttribute(blas.operation, CUBLASLT_MATMUL_DESC_TRANSA, &tran, sizeof(tran)));
    if (a_bytes) {
        BLAS(cublasLtMatmulDescSetAttribute(blas.operation, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode.scale_mode, sizeof(mode.scale_mode)));
        BLAS(cublasLtMatmulDescSetAttribute(blas.operation, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode.scale_mode, sizeof(mode.scale_mode)));
        BLAS(cublasLtMatmulDescSetAttribute(blas.operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale.ptr, sizeof(a_scale.ptr)));
        BLAS(cublasLtMatmulDescSetAttribute(blas.operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale.ptr, sizeof(b_scale.ptr)));
    }
    BLAS(cublasLtMatrixLayoutCreate(&blas.a, mode.dtype, k, m, k));
    BLAS(cublasLtMatrixLayoutCreate(&blas.b, mode.dtype, k, n, k));
    const bool output_fp16 = mode.dtype == CUDA_R_16F;
    BLAS(cublasLtMatrixLayoutCreate(&blas.c, output_fp16 ? CUDA_R_16F : CUDA_R_16BF, m, n, m));
    BLAS(cublasLtMatmulPreferenceCreate(&blas.preferences));
    BLAS(cublasLtMatmulPreferenceSetAttribute(blas.preferences, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                            &workspace_bytes, sizeof(workspace_bytes)));
    if (reduction_mask)
        BLAS(cublasLtMatmulPreferenceSetAttribute(blas.preferences, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                  &*reduction_mask, sizeof(*reduction_mask)));
    cublasLtMatmulHeuristicResult_t choice{};
    int found = 0;
    const auto search = Clock::now();
    auto heuristic_status = cublasLtMatmulAlgoGetHeuristic(blas.handle, blas.operation, blas.a, blas.b,
                                                          blas.c, blas.c, blas.preferences, 1, &choice, &found);
    if (force_compute_split && heuristic_status == CUBLAS_STATUS_SUCCESS && found != 0) {
        const uint32_t compute_scheme = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        uint32_t split_k = 0;
        BLAS(cublasLtMatmulAlgoConfigGetAttribute(&choice.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                 &split_k, sizeof(split_k), nullptr));
        if (split_k <= 1) {
            heuristic_status = CUBLAS_STATUS_NOT_SUPPORTED;
        } else {
            heuristic_status = cublasLtMatmulAlgoConfigSetAttribute(
                &choice.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &compute_scheme, sizeof(compute_scheme));
            if (heuristic_status == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulHeuristicResult_t checked{};
                heuristic_status = cublasLtMatmulAlgoCheck(
                    blas.handle, blas.operation, blas.a, blas.b, blas.c, blas.c, &choice.algo, &checked);
                if (heuristic_status == CUBLAS_STATUS_SUCCESS) heuristic_status = checked.state;
                choice.workspaceSize = checked.workspaceSize;
                if (choice.workspaceSize > workspace_bytes) heuristic_status = CUBLAS_STATUS_NOT_SUPPORTED;
            }
        }
        std::fprintf(stderr, "%s split_k=%u config_check=%s\n", mode.name, split_k,
                     cublasLtGetStatusName(heuristic_status));
    }
    const double search_ms = ms_since(search);
    if (heuristic_status != CUBLAS_STATUS_SUCCESS || found == 0) {
        std::printf("%s,%d,%d,%d,%d,-1,,,,,%.6f,%.6f,-1,0,unsupported,%s,%u\n",
                    mode.name, gpu, m, n, k, setup_ms, search_ms, cublasLtGetStatusName(heuristic_status), seed);
        return reduction_mask.has_value();
    }
    int algorithm = -1;
    cublasLtMatmulAlgoConfigGetAttribute(&choice.algo, CUBLASLT_ALGO_CONFIG_ID, &algorithm, sizeof(algorithm), nullptr);
    std::vector<__nv_bfloat16> reference;
    if (reduction_mask) {
        uint32_t split_k = 0, scheme = 0;
        BLAS(cublasLtMatmulAlgoConfigGetAttribute(&choice.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                                 &split_k, sizeof(split_k), nullptr));
        BLAS(cublasLtMatmulAlgoConfigGetAttribute(&choice.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                                 &scheme, sizeof(scheme), nullptr));
        std::fprintf(stderr, "%s gpu=%d mask=%u algorithm=%d split_k=%u scheme=%u workspace=%zu\n",
                     mode.name, gpu, *reduction_mask, algorithm, split_k, scheme, choice.workspaceSize);
        reference = matched_host_reference(a, b, m, k);
    }
    const float alpha = 1, beta = 0;
    Timer timer, quantization;
    auto launch = [&] {
        return cublasLtMatmul(blas.handle, blas.operation, &alpha, a.ptr, blas.a, b.ptr, blas.b,
                              &beta, c.ptr, blas.c, c.ptr, blas.c, &choice.algo,
                              workspace.ptr, workspace_bytes, nullptr);
    };
    int failed = 0;
    for (int sample = -2; sample < repeats; ++sample) {
        const auto host = Clock::now();
        float conversion_ms = 0;
        if (pack_input) {
            const int pack_blocks = std::min(blocks, (m * (k / 16) + threads - 1) / threads);
            quantization.begin();
            pack_activations<<<pack_blocks, threads>>>(static_cast<uint8_t*>(a.ptr), static_cast<uint8_t*>(a_scale.ptr),
                                                       static_cast<const __nv_bfloat16*>(original_input.ptr), m, k);
            CUDA(cudaGetLastError());
            CUDA(cudaEventRecord(quantization.stop));
        } else if (mode.expand_weights) {
            timer.begin();
            expand_fp4<<<blocks, threads>>>((__nv_bfloat16*)b.ptr, (const uint8_t*)packed.ptr, size_t(n) * k);
            CUDA(cudaGetLastError());
            conversion_ms = timer.finish();
        }
        timer.begin();
        auto status = launch();
        if (status != CUBLAS_STATUS_SUCCESS) {
            std::printf("%s,%d,%d,%d,%d,%d,,,,,%.6f,%.6f,%d,%zu,launch_error,%s,%u\n",
                        mode.name,gpu,m,n,k,sample,setup_ms,search_ms,algorithm,choice.workspaceSize,cublasLtGetStatusName(status),seed);
            return 1;
        }
        const float kernel_ms = timer.finish();
        const double host_ms = ms_since(host);
        if (pack_input) CUDA(cudaEventElapsedTime(&conversion_ms, quantization.start, quantization.stop));
        CUDA(cudaMemset(errors.ptr, 0, sizeof(unsigned)));
        if (output_fp16) verify<<<blocks, threads>>>((const __half*)c.ptr, m, n, k, (unsigned*)errors.ptr);
        else if (mode.input == Activations::unit)
            verify<<<blocks, threads>>>((const __nv_bfloat16*)c.ptr, m, n, k, (unsigned*)errors.ptr);
        else verify_matched<<<blocks, threads>>>((const __nv_bfloat16*)c.ptr, m, n, k, (unsigned*)errors.ptr);
        unsigned mismatch;
        CUDA(cudaMemcpy(&mismatch, errors.ptr, sizeof(mismatch), cudaMemcpyDeviceToHost));
        if (reduction_mask) report_reduction(mode, sample, c, m, n, reference, mismatch);
        failed |= mismatch != 0;
        std::printf("%s,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%u,%.6f,%.6f,%d,%zu,%s,,%u\n",
                    mode.name, gpu, m, n, k, sample, kernel_ms, conversion_ms, host_ms,
                    mismatch, setup_ms, search_ms, algorithm, choice.workspaceSize, mismatch ? "wrong" : "ok", seed);
    }
    return failed;
}
}

int main(int argc, char **argv) {
    if (argc != 3 || (std::string_view(argv[1]) != "smoke" && std::string_view(argv[1]) != "matrix" &&
                      std::string_view(argv[1]) != "dynamic" && std::string_view(argv[1]) != "reduction") ||
            (std::string_view(argv[2]) != "0" && std::string_view(argv[2]) != "1")) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        const int gpu = argv[2][0] - '0';
        CUDA(cudaSetDevice(gpu));
        cudaDeviceProp property{};
        CUDA(cudaGetDeviceProperties(&property, gpu));
        const int blocks = property.multiProcessorCount * 8;
        std::fprintf(stderr, "cublasLt=%zu, cuda_build=%d, warmup=2, seed=%u\n", cublasLtGetVersion(), CUDART_VERSION, seed);
        std::puts("mode,gpu,m,n,k,sample,kernel_ms,conversion_ms,host_ms,mismatch,setup_ms,heuristic_ms,algorithm,workspace,status,detail,seed");
        if (std::string_view(argv[1]) == "reduction") {
            const std::array cases{
                std::pair{"bf16-matched-default", CUBLASLT_REDUCTION_SCHEME_MASK},
                std::pair{"bf16-matched-compute", CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE},
                std::pair{"bf16-matched-nosplit", CUBLASLT_REDUCTION_SCHEME_NONE},
            };
            int failed = 0;
            for (const auto& [name, mask] : cases) {
                auto mode = dynamic_modes.front();
                mode.name = name;
                failed |= matmul(mode, 4, 4096, 4096, blocks, gpu, 7, mask);
            }
            auto mode = dynamic_modes.front();
            mode.name = "bf16-matched-compute-split";
            failed |= matmul(mode, 4, 4096, 4096, blocks, gpu, 7, CUBLASLT_REDUCTION_SCHEME_MASK, true);
            CUDA(cudaDeviceReset());
            return failed ? 3 : 0;
        }
        const bool smoke = std::string_view(argv[1]) == "smoke";
        const bool dynamic = std::string_view(argv[1]) == "dynamic";
        const std::vector<std::array<int,3>> shapes = smoke ?
            std::vector<std::array<int,3>>{{1,4096,4096},{128,4096,4096}} :
            std::vector<std::array<int,3>>{{1,4096,4096},{4,4096,4096},{16,4096,4096},{128,6144,4096},
                                           {512,24576,4096},{2048,4096,12288},{1,151936,4096},
                                           {8,4096,12288},{128,4096,4096}};
        int failed = 0;
        for (const auto& shape : shapes) {
            const auto m = shape[0], n = shape[1], k = shape[2];
            if (dynamic) {
                for (const auto& mode : dynamic_modes) failed |= matmul(mode, m, n, k, blocks, gpu, 7);
            } else {
                for (const auto& mode : modes) failed |= matmul(mode, m, n, k, blocks, gpu, smoke ? 3 : 7);
            }
        }
        CUDA(cudaDeviceReset());
        return failed ? 3 : 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
