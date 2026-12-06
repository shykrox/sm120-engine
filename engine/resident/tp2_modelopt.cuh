#pragma once

#include "tp2_modelopt.hpp"
#include "../backends/nvfp4_pack.cuh"

#include <cublasLt.h>

namespace sm120::resident {

inline void modelopt_blas_check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + cublasLtGetStatusName(status));
}

class ModelOptPlan {
    cublasLtMatmulDesc_t operation{};
    cublasLtMatrixLayout_t a{}, b{}, c{};
    cublasLtMatmulHeuristicResult_t choice{};
    bool weights_first = false;

public:
    ModelOptPlan() = default;
    ModelOptPlan(const ModelOptPlan&) = delete;
    ModelOptPlan& operator=(const ModelOptPlan&) = delete;

    ~ModelOptPlan() {
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (operation) cublasLtMatmulDescDestroy(operation);
    }

    void set_weight_scales(const void* scales) {
        const auto attribute = weights_first ? CUBLASLT_MATMUL_DESC_A_SCALE_POINTER : CUBLASLT_MATMUL_DESC_B_SCALE_POINTER;
        modelopt_blas_check(cublasLtMatmulDescSetAttribute(operation, attribute,
                                                         &scales, sizeof(scales)), "set TP2 NVFP4 weight scales");
    }

    void initialize(cublasLtHandle_t handle, cublasLtMatmulPreference_t preferences, size_t workspace_bytes,
                    size_t rows, size_t width, size_t tokens, bool partial,
                    const void* activation_scales, const void* weight_scales) {
        // Keep the historical M=1 algorithm. For blocks, column-major W X^T
        // is the row-major token-by-output tensor expected by the rest of TP2.
        weights_first = tokens > 1;
        const size_t m = weights_first ? rows : tokens;
        const size_t n = weights_first ? tokens : rows;
        modelopt_blas_check(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F),
                            "create TP2 NVFP4 operation");
        const cublasOperation_t tran = CUBLAS_OP_T;
        const auto scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        modelopt_blas_check(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &tran, sizeof(tran)),
                            "transpose first TP2 NVFP4 operand");
        modelopt_blas_check(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                                         &scale_mode, sizeof(scale_mode)), "set TP2 NVFP4 activation scale mode");
        modelopt_blas_check(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                                         &scale_mode, sizeof(scale_mode)), "set TP2 NVFP4 weight scale mode");
        const auto activation_attribute = weights_first ? CUBLASLT_MATMUL_DESC_B_SCALE_POINTER :
                                                           CUBLASLT_MATMUL_DESC_A_SCALE_POINTER;
        modelopt_blas_check(cublasLtMatmulDescSetAttribute(operation, activation_attribute,
                                                         &activation_scales, sizeof(activation_scales)),
                            "set TP2 NVFP4 activation scales");
        set_weight_scales(weight_scales);
        modelopt_blas_check(cublasLtMatrixLayoutCreate(&a, CUDA_R_4F_E2M1, width, m, width), "describe first TP2 NVFP4 operand");
        modelopt_blas_check(cublasLtMatrixLayoutCreate(&b, CUDA_R_4F_E2M1, width, n, width), "describe second TP2 NVFP4 operand");
        modelopt_blas_check(cublasLtMatrixLayoutCreate(&c, partial ? CUDA_R_32F : CUDA_R_16BF, m, n, m),
                            "describe TP2 NVFP4 output");
        int found = 0;
        modelopt_blas_check(cublasLtMatmulAlgoGetHeuristic(handle, operation, a, b, c, c, preferences, 1, &choice, &found),
                            "find TP2 NVFP4 algorithm");
        if (!found || choice.state != CUBLAS_STATUS_SUCCESS || choice.workspaceSize > workspace_bytes)
            throw std::runtime_error("No cuBLASLt TP2 NVFP4 algorithm for M=" + std::to_string(tokens) +
                                     ", N=" + std::to_string(rows) +
                                     ", K=" + std::to_string(width) + (partial ? " (FP32)" : " (BF16)"));
    }

    void multiply(cublasLtHandle_t handle, const void* packed, const void* weights, void* output,
                  float alpha, void* workspace, cudaStream_t stream) const {
        const float beta = 0.0f;
        const void* const first = weights_first ? weights : packed;
        const void* const second = weights_first ? packed : weights;
        modelopt_blas_check(cublasLtMatmul(handle, operation, &alpha, first, a, second, b, &beta, output, c, output, c,
                                          &choice.algo, workspace, choice.workspaceSize, stream), "launch TP2 NVFP4 W4A4");
    }

    int setting(cublasLtMatmulAlgoConfigAttributes_t key) const {
        int value{};
        modelopt_blas_check(cublasLtMatmulAlgoConfigGetAttribute(&choice.algo, key, &value,
                                                                sizeof(value), nullptr), "read TP2 NVFP4 algorithm");
        return value;
    }
};

struct ModelOptBlas {
    cublasLtHandle_t handle{};
    cublasLtMatmulPreference_t preferences{};

    explicit ModelOptBlas(const size_t workspace_bytes) {
        modelopt_blas_check(cublasLtCreate(&handle), "create TP2 NVFP4 handle");
        try {
            modelopt_blas_check(cublasLtMatmulPreferenceCreate(&preferences), "create TP2 NVFP4 preferences");
            modelopt_blas_check(cublasLtMatmulPreferenceSetAttribute(preferences, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                                    &workspace_bytes, sizeof(workspace_bytes)),
                                "set TP2 NVFP4 workspace budget");
            const uint32_t reduction_mask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
            modelopt_blas_check(cublasLtMatmulPreferenceSetAttribute(preferences, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                                    &reduction_mask, sizeof(reduction_mask)),
                                "require TP2 NVFP4 Split-K in compute precision");
        } catch (...) {
            if (preferences) cublasLtMatmulPreferenceDestroy(preferences);
            cublasLtDestroy(handle);
            throw;
        }
    }

    ~ModelOptBlas() {
        if (preferences) cublasLtMatmulPreferenceDestroy(preferences);
        if (handle) cublasLtDestroy(handle);
    }
};

static __global__ void modelopt_widen(const __nv_bfloat16* source, float* target, size_t rows) {
    const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < rows) target[row] = __bfloat162float(source[row]);
}

// The two ranks contribute unscaled FP32 accumulators. Match the p42 output
// boundary by applying the common alpha and rounding once after their sum.
template<bool peer>
__global__ void modelopt_add_residual(float* residual, const float* local, const float* remote,
                                     size_t width, float alpha) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < width) {
        float sum = local[i];
        if constexpr (peer) sum += __ldcg(remote + i);
        residual[i] += __bfloat162float(__float2bfloat16_rn(sum * alpha));
    }
}

}
