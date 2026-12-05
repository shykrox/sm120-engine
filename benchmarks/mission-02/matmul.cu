#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

struct Mode {
    const char* name;
    cudaDataType_t dtype;
    int bits;
    cublasLtMatmulMatrixScale_t scale_mode;
    unsigned char scale_byte;
    int scale_block;
    bool expand_weights;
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

__host__ __device__ int sign_value(unsigned outer, unsigned k, bool weight) {
    // Asymmetric periodic inputs, exactly representable in every tested format.
    unsigned rotation = (outer + seed + (weight ? 3U : 0U)) & 7U;
    return ((k + rotation) & 7U) < (weight ? 3U : 5U) ? 1 : -1;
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

int matmul(const Mode& mode, int m, int n, int k, int blocks, int gpu, int repeats) {
    const auto setup = Clock::now();
    Buffer a(size_t(m) * k * mode.bits / 8), b(size_t(n) * k * mode.bits / 8), c(size_t(m) * n * 2);
    Buffer packed(mode.expand_weights ? size_t(n) * k / 2 : 0);
    const size_t a_bytes = scale_bytes(mode, m, k), b_bytes = scale_bytes(mode, n, k);
    Buffer a_scale(a_bytes), b_scale(b_bytes), workspace(workspace_bytes), errors(sizeof(unsigned));
    initialize(a.ptr, size_t(m) * k, mode, k, false, blocks);
    if (mode.expand_weights) init_fp4<<<blocks, threads>>>((uint8_t*)packed.ptr, size_t(n) * k / 2, k, true);
    else initialize(b.ptr, size_t(n) * k, mode, k, true, blocks);
    initialize_scale(a_scale, a_bytes, mode);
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
    cublasLtMatmulHeuristicResult_t choice{};
    int found = 0;
    const auto search = Clock::now();
    auto heuristic_status = cublasLtMatmulAlgoGetHeuristic(blas.handle, blas.operation, blas.a, blas.b,
                                                          blas.c, blas.c, blas.preferences, 1, &choice, &found);
    const double search_ms = ms_since(search);
    if (heuristic_status != CUBLAS_STATUS_SUCCESS || found == 0) {
        std::printf("%s,%d,%d,%d,%d,-1,,,,,%.6f,%.6f,-1,0,unsupported,%s,%u\n",
                    mode.name, gpu, m, n, k, setup_ms, search_ms, cublasLtGetStatusName(heuristic_status), seed);
        return 0;
    }
    int algorithm = -1;
    cublasLtMatmulAlgoConfigGetAttribute(&choice.algo, CUBLASLT_ALGO_CONFIG_ID, &algorithm, sizeof(algorithm), nullptr);
    const float alpha = 1, beta = 0;
    Timer timer;
    auto launch = [&] {
        return cublasLtMatmul(blas.handle, blas.operation, &alpha, a.ptr, blas.a, b.ptr, blas.b,
                              &beta, c.ptr, blas.c, c.ptr, blas.c, &choice.algo,
                              workspace.ptr, workspace_bytes, nullptr);
    };
    int failed = 0;
    for (int sample = -2; sample < repeats; ++sample) {
        const auto host = Clock::now();
        float conversion_ms = 0;
        if (mode.expand_weights) {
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
        CUDA(cudaMemset(errors.ptr, 0, sizeof(unsigned)));
        if (output_fp16) verify<<<blocks, threads>>>((const __half*)c.ptr, m, n, k, (unsigned*)errors.ptr);
        else verify<<<blocks, threads>>>((const __nv_bfloat16*)c.ptr, m, n, k, (unsigned*)errors.ptr);
        unsigned mismatch;
        CUDA(cudaMemcpy(&mismatch, errors.ptr, sizeof(mismatch), cudaMemcpyDeviceToHost));
        failed |= mismatch != 0;
        std::printf("%s,%d,%d,%d,%d,%d,%.9g,%.9g,%.9g,%u,%.6f,%.6f,%d,%zu,%s,,%u\n",
                    mode.name, gpu, m, n, k, sample, kernel_ms, conversion_ms, host_ms,
                    mismatch, setup_ms, search_ms, algorithm, choice.workspaceSize, mismatch ? "wrong" : "ok", seed);
    }
    return failed;
}
}

int main(int argc, char **argv) {
    if (argc != 3 || (std::string_view(argv[1]) != "smoke" && std::string_view(argv[1]) != "matrix") ||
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
        const bool smoke = std::string_view(argv[1]) == "smoke";
        const std::vector<std::array<int,3>> shapes = smoke ?
            std::vector<std::array<int,3>>{{1,4096,4096},{128,4096,4096}} :
            std::vector<std::array<int,3>>{{1,4096,4096},{4,4096,4096},{16,4096,4096},{128,6144,4096},
                                           {512,24576,4096},{2048,4096,12288},{1,151936,4096},
                                           {8,4096,12288},{128,4096,4096}};
        int failed = 0;
        for (const auto& shape : shapes) for (const auto& mode : modes) {
            failed |= matmul(mode, shape[0], shape[1], shape[2], blocks, gpu, smoke ? 3 : 7);
        }
        CUDA(cudaDeviceReset());
        return failed ? 3 : 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
