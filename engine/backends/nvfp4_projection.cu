#include "nvfp4_projection.hpp"
#include "fouroversix.cuh"
#include "../model_formats/packed_v1.hpp"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace sm120 {
namespace {

constexpr std::size_t mib = 1024 * 1024;
constexpr std::size_t workspace_bytes = 16 * mib;
constexpr std::size_t free_reserve = 256 * mib;
constexpr std::size_t row_tile = 128;
constexpr std::size_t column_tile = 64;
constexpr std::size_t group_width = 16;
constexpr std::size_t scale_tile_bytes = row_tile * column_tile / group_width;
constexpr int device = 0;

void cuda_check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void blas_check(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + cublasLtGetStatusName(status));
}

#define CUDA(call) cuda_check((call), #call)
#define BLAS(call) blas_check((call), #call)

class DeviceScope {
    int previous = 0;

public:
    DeviceScope() {
        CUDA(cudaGetDevice(&previous));
        if (previous != device) CUDA(cudaSetDevice(device));
    }
    ~DeviceScope() { if (previous != device) cudaSetDevice(previous); }
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;
};

struct DeviceFree {
    void operator()(void* data) const noexcept { cudaFree(data); }
};

using Buffer = std::unique_ptr<void, DeviceFree>;

Buffer allocate(std::size_t bytes) {
    void* data = nullptr;
    CUDA(cudaMalloc(&data, bytes));
    return Buffer(data);
}

void require_space(std::size_t bytes) {
    if (!bytes) return;
    std::size_t free = 0, total = 0;
    CUDA(cudaMemGetInfo(&free, &total));
    if (free < free_reserve || bytes > free - free_reserve)
        throw std::runtime_error("NVFP4 projection has insufficient free VRAM");
}

std::size_t weight_budget() {
    const char* env = std::getenv("SM120_NVFP4_WEIGHT_MIB");
    if (!env) return 6144 * mib;

    const std::string_view value(env);
    std::size_t limit = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), limit);
    if (error != std::errc{} || end != value.data() + value.size() || limit == 0 ||
        limit > std::numeric_limits<std::size_t>::max() / mib)
        throw std::invalid_argument("SM120_NVFP4_WEIGHT_MIB must be a positive integer in MiB");
    return limit * mib;
}

std::size_t scale_bytes(std::size_t rows, std::size_t width) {
    return ((rows + row_tile - 1) / row_tile) * (width / column_tile) * scale_tile_bytes;
}

float finite_amax(const Vector& values) {
    float maximum = 0.0f;
    for (float value : values) {
        if (!std::isfinite(value)) throw std::invalid_argument("NVFP4 projection requires finite operands");
        maximum = std::max(maximum, std::fabs(value));
    }
    return maximum;
}

float tensor_scale(const Vector& values) {
    const float maximum = finite_amax(values);
    if (maximum == 0.0f) return 1.0f;

    // Scale the largest group's amax/6 into [128, 256) before E4M3 rounding.
    const float scale = std::ldexp(1.0f, std::ilogb(double(maximum) / 6.0) - 7);
    if (!(scale > 0.0f) || !std::isfinite(scale))
        throw std::invalid_argument("NVFP4 tensor scale is outside the FP32 range");
    return scale;
}

__global__ void pack(std::uint8_t* payload, std::uint8_t* scales, const float* source,
                     std::size_t rows, std::size_t width, float tensor_scale, bool round_bf16) {
    const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t groups_per_row = width / group_width;
    if (index >= rows * groups_per_row) return;

    const std::size_t row = index / groups_per_row;
    const std::size_t group = index % groups_per_row;
    const std::size_t base = index * group_width;
    float values[group_width];
    float maximum = 0.0f;
#pragma unroll
    for (std::size_t i = 0; i < group_width; ++i) {
        float value = source[base + i];
        if (round_bf16) value = __bfloat162float(__float2bfloat16_rn(value));
        values[i] = value / tensor_scale;
        maximum = fmaxf(maximum, fabsf(values[i]));
    }
    const __nv_fp8_e4m3 scale(maximum / 6.0f);
    const float rounded_scale = float(scale);
    const float inverse_scale = rounded_scale > 0.0f ? 1.0f / rounded_scale : 0.0f;
    const std::size_t tile = (row / row_tile) * (width / column_tile) + group / 4;
    const std::size_t within_tile = (row % 32) * 16 + (row % row_tile / 32) * 4 + group % 4;
    scales[tile * scale_tile_bytes + within_tile] = scale.__x;
#pragma unroll
    for (std::size_t i = 0; i < group_width; i += 2)
        payload[(base + i) / 2] = __nv_fp4x2_e2m1(make_float2(values[i] * inverse_scale,
                                                           values[i + 1] * inverse_scale)).__x;
}

void pack_rows(void* payload, void* scales, const void* source,
               std::size_t rows, std::size_t width, float scale, bool round_bf16 = false) {
    constexpr unsigned threads = 128;
    const auto blocks = static_cast<unsigned>((rows * (width / group_width) + threads - 1) / threads);
    pack<<<blocks, threads>>>(static_cast<std::uint8_t*>(payload), static_cast<std::uint8_t*>(scales),
                             static_cast<const float*>(source), rows, width, scale, round_bf16);
    CUDA(cudaGetLastError());
}

struct Plan {
    cublasLtMatmulDesc_t operation{};
    cublasLtMatrixLayout_t a{}, b{}, c{};
    cublasLtMatmulHeuristicResult_t choice{};

    ~Plan() {
        if (c) cublasLtMatrixLayoutDestroy(c);
        if (b) cublasLtMatrixLayoutDestroy(b);
        if (a) cublasLtMatrixLayoutDestroy(a);
        if (operation) cublasLtMatmulDescDestroy(operation);
    }

    void set_activation_scales(const void* pointer) {
        BLAS(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                           &pointer, sizeof(pointer)));
    }

    void initialize(cublasLtHandle_t handle, cublasLtMatmulPreference_t preferences,
                    std::size_t rows, std::size_t width, const void* a_scale, const void* b_scale) {
        BLAS(cublasLtMatmulDescCreate(&operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        const cublasOperation_t tran = CUBLAS_OP_T;
        const auto scale_mode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        BLAS(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_TRANSA, &tran, sizeof(tran)));
        BLAS(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
                                           &scale_mode, sizeof(scale_mode)));
        BLAS(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
                                           &scale_mode, sizeof(scale_mode)));
        set_activation_scales(a_scale);
        BLAS(cublasLtMatmulDescSetAttribute(operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                           &b_scale, sizeof(b_scale)));
        BLAS(cublasLtMatrixLayoutCreate(&a, CUDA_R_4F_E2M1, width, 1, width));
        BLAS(cublasLtMatrixLayoutCreate(&b, CUDA_R_4F_E2M1, width, rows, width));
        BLAS(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, 1, rows, 1));
        int found = 0;
        BLAS(cublasLtMatmulAlgoGetHeuristic(handle, operation, a, b, c, c, preferences, 1, &choice, &found));
        if (!found || choice.state != CUBLAS_STATUS_SUCCESS || choice.workspaceSize > workspace_bytes)
            throw std::runtime_error("No cuBLASLt NVFP4 algorithm for M=1, N=" + std::to_string(rows) +
                                     ", K=" + std::to_string(width));
    }
};

struct Blas {
    cublasLtHandle_t handle{};
    cublasLtMatmulPreference_t preferences{};

    ~Blas() {
        if (preferences) cublasLtMatmulPreferenceDestroy(preferences);
        if (handle) cublasLtDestroy(handle);
    }

    void initialize() {
        BLAS(cublasLtCreate(&handle));
        BLAS(cublasLtMatmulPreferenceCreate(&preferences));
        BLAS(cublasLtMatmulPreferenceSetAttribute(preferences, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &workspace_bytes, sizeof(workspace_bytes)));
        const std::uint32_t reduction_mask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        BLAS(cublasLtMatmulPreferenceSetAttribute(preferences, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                                 &reduction_mask, sizeof(reduction_mask)));
    }
};

struct Scratch {
    Buffer data;
    std::size_t bytes = 0;

    void reserve(std::size_t needed) {
        if (needed <= bytes) return;
        require_space(needed);
        data = allocate(needed);
        bytes = needed;
    }
};

struct Weight {
    Weight(const Vector& w, std::size_t rows) : original(w.data()), rows(rows), elements(w.size()) {}

    Weight(std::size_t rows, std::size_t elements) : original(nullptr), rows(rows), elements(elements) {}

    const float* original;
    std::size_t rows, elements;
    float scale = 1.0f, activation_scale = 0.0f;
    Buffer payload, scales;
    Plan plan;
};

class Nvfp4Session {
    const std::size_t budget = weight_budget();
    Blas blas;
    Buffer workspace;
    Scratch activation, a_payload, a_scales, output;
    std::unordered_map<const Vector*, std::unique_ptr<Weight>> weights;
    std::unordered_map<std::string, std::unique_ptr<Weight>> packed_weights;
    std::filesystem::path packed_directory;
    bool modelopt = false;
    const bool adaptive_activations;
    std::size_t weight_bytes = 0;

    static void upload(std::istream& source, void* target, std::size_t bytes) {
        std::vector<char> staging(std::min(bytes, mib));
        char* destination = static_cast<char*>(target);
        while (bytes) {
            const auto part = std::min(staging.size(), bytes);
            if (!source.read(staging.data(), part)) throw std::runtime_error("Truncated packed weight");
            CUDA(cudaMemcpy(destination, staging.data(), part, cudaMemcpyHostToDevice));
            destination += part;
            bytes -= part;
        }
    }

    Weight& get_packed(const std::string& name, std::size_t rows, std::size_t width) {
        if (auto found = packed_weights.find(name); found != packed_weights.end()) {
            auto& w = *found->second;
            if (w.rows != rows || w.elements != rows * width)
                throw std::runtime_error("Packed tensor shape changed within session");
            return w;
        }
        const auto path = packed_v1::file(packed_directory, name);
        const auto payload_bytes = rows * width / 2;
        const auto scales_bytes = scale_bytes(rows, width);
        const auto bytes = payload_bytes + scales_bytes;
        if (bytes > budget - weight_bytes)
            throw std::runtime_error("Packed projection exceeds weight budget");
        const auto header_bytes = modelopt ? packed_v1::modelopt_header_bytes : packed_v1::header_bytes;
        if (std::filesystem::file_size(path) != header_bytes + bytes)
            throw std::runtime_error("Invalid packed tensor length: " + name);
        std::ifstream source(path, std::ios::binary);
        auto weight = std::make_unique<Weight>(rows, rows * width);
        if (modelopt) {
            const auto scales = packed_v1::read_modelopt_header(source, rows, width);
            weight->scale = scales.weight;
            weight->activation_scale = scales.activation;
        } else {
            weight->scale = packed_v1::read_header(source, rows, width);
        }
        require_space(bytes);
        weight->payload = allocate(payload_bytes);
        weight->scales = allocate(scales_bytes);
        upload(source, weight->payload.get(), payload_bytes);
        upload(source, weight->scales.get(), scales_bytes);
        weight->plan.initialize(blas.handle, blas.preferences, rows, width,
                                a_scales.data.get(), weight->scales.get());
        auto entry = packed_weights.emplace(name, std::move(weight));
        weight_bytes += bytes;
        return *entry.first->second;
    }

    Weight& get_weight(const Vector& w, std::size_t rows, std::size_t width) {
        if (auto found = weights.find(&w); found != weights.end()) {
            auto& weight = *found->second;
            if (weight.original != w.data() || weight.rows != rows || weight.elements != w.size())
                throw std::invalid_argument("NVFP4 projection weight changed within the session");
            return weight;
        }

        const auto payload_bytes = w.size() / 2;
        const auto scales_bytes = scale_bytes(rows, width);
        const auto staging_bytes = std::min(rows, row_tile) * width * sizeof(float);
        const auto bytes = payload_bytes + scales_bytes;
        if (bytes > budget - weight_bytes)
            throw std::runtime_error("NVFP4 projection cache exhausted SM120_NVFP4_WEIGHT_MIB");
        require_space(bytes + staging_bytes);

        auto weight = std::make_unique<Weight>(w, rows);
        weight->scale = tensor_scale(w);
        weight->payload = allocate(payload_bytes);
        weight->scales = allocate(scales_bytes);
        weight->plan.initialize(blas.handle, blas.preferences, rows, width,
                                a_scales.data.get(), weight->scales.get());
        auto staging = allocate(staging_bytes);
        CUDA(cudaMemset(weight->scales.get(), 0, scales_bytes));
        auto* payload = static_cast<std::uint8_t*>(weight->payload.get());
        auto* scales = static_cast<std::uint8_t*>(weight->scales.get());
        for (std::size_t row = 0; row < rows; row += row_tile) {
            const auto count = std::min(row_tile, rows - row);
            CUDA(cudaMemcpy(staging.get(), w.data() + row * width, count * width * sizeof(float),
                            cudaMemcpyHostToDevice));
            pack_rows(payload + row * width / 2, scales + (row / row_tile) * scale_bytes(row_tile, width),
                      staging.get(), count, width, weight->scale);
        }
        CUDA(cudaStreamSynchronize(nullptr));
        auto entry = weights.emplace(&w, std::move(weight));
        weight_bytes += bytes;
        return *entry.first->second;
    }

public:
    explicit Nvfp4Session(bool adaptive) : adaptive_activations(adaptive) {
        cudaDeviceProp properties{};
        CUDA(cudaGetDeviceProperties(&properties, device));
        if (properties.major != 12 || properties.minor != 0)
            throw std::runtime_error("NVFP4 projection requires compute capability 12.0");
        require_space(workspace_bytes);
        workspace = allocate(workspace_bytes);
        blas.initialize();
    }

    void use_packed(const std::filesystem::path& directory, bool calibrated) {
        if (calibrated && adaptive_activations)
            throw std::invalid_argument("Four-over-Six requires a dynamic activation scale");
        if (weight_bytes || !packed_directory.empty() || !std::filesystem::is_directory(directory))
            throw std::runtime_error("Invalid packed directory selection");
        packed_directory = std::filesystem::canonical(directory);
        modelopt = calibrated;
    }

    Vector run(const Vector& x, const Vector* w, const std::string* name, std::size_t rows) {
        const auto width = x.size();
        const auto input_bytes = width * sizeof(float);
        const auto output_bytes = rows * sizeof(__nv_bfloat16);
        const auto scales_bytes = scale_bytes(1, width);
        activation.reserve(input_bytes);
        a_payload.reserve(width / 2);
        a_scales.reserve(scales_bytes);
        output.reserve(output_bytes);
        if (name && packed_directory.empty()) throw std::runtime_error("No packed directory selected");
        auto& weight = name ? get_packed(*name, rows, width) : get_weight(*w, rows, width);
        const bool calibrated = weight.activation_scale > 0.0f;
        if (calibrated && !std::all_of(x.begin(), x.end(), [](float value) { return std::isfinite(value); }))
            throw std::invalid_argument("NVFP4 projection requires finite operands");
        float activation_scale = weight.activation_scale;
        fouroversix::TensorScale adaptive{};
        if (adaptive_activations) {
            adaptive = fouroversix::tensor_scale(finite_amax(x));
            activation_scale = adaptive.decode;
        } else if (!calibrated) {
            activation_scale = tensor_scale(x);
        }
        const float alpha = activation_scale * weight.scale;
        if (!(alpha > 0.0f) || !std::isfinite(alpha))
            throw std::invalid_argument("NVFP4 combined tensor scale is outside the FP32 range");

        CUDA(cudaMemcpy(activation.data.get(), x.data(), input_bytes, cudaMemcpyHostToDevice));
        CUDA(cudaMemset(a_scales.data.get(), 0, scales_bytes));
        if (adaptive_activations) {
            CUDA(fouroversix::pack_activation(a_payload.data.get(), a_scales.data.get(),
                                              activation.data.get(), width, adaptive));
        } else {
            pack_rows(a_payload.data.get(), a_scales.data.get(), activation.data.get(),
                      1, width, activation_scale, calibrated);
        }
        weight.plan.set_activation_scales(a_scales.data.get());
        const float beta = 0.0f;
        const auto& p = weight.plan;
        BLAS(cublasLtMatmul(blas.handle, p.operation, &alpha, a_payload.data.get(), p.a,
                           weight.payload.get(), p.b, &beta, output.data.get(), p.c,
                           output.data.get(), p.c, &p.choice.algo, workspace.get(), p.choice.workspaceSize, nullptr));
        std::vector<__nv_bfloat16> packed(rows);
        CUDA(cudaMemcpy(packed.data(), output.data.get(), output_bytes, cudaMemcpyDeviceToHost));
        Vector y(rows);
        for (std::size_t row = 0; row < rows; ++row) y[row] = __bfloat162float(packed[row]);
        return y;
    }
};

std::mutex session_lock;
std::unique_ptr<Nvfp4Session> session;

}

void nvfp4_select(bool enabled, bool adaptive_activations) {
    const std::lock_guard lock(session_lock);
    if (enabled) {
        if (session) throw std::logic_error("NVFP4 projection session is already active");
        const DeviceScope context;
        session = std::make_unique<Nvfp4Session>(adaptive_activations);
    } else if (session) {
        const DeviceScope context;
        session.reset();
    }
}

Vector nvfp4_linear(const Vector& x, const Vector& w, std::size_t rows) {
    const auto width = x.size();
    if ((rows == 0 && !w.empty()) || (rows && (w.size() % rows || w.size() / rows != width)))
        throw std::invalid_argument("Invalid NVFP4 projection shape");
    if (rows == 0 || width == 0) return Vector(rows);
    if (rows % column_tile || width % column_tile ||
        rows > std::numeric_limits<int>::max() || width > std::numeric_limits<int>::max())
        throw std::invalid_argument("NVFP4 projection requires N and K aligned to 64 and within int32");

    const std::lock_guard lock(session_lock);
    if (!session) throw std::logic_error("NVFP4 projection session is inactive");
    const DeviceScope context;
    return session->run(x, &w, nullptr, rows);
}


void nvfp4_use_packed(const std::filesystem::path& directory, bool modelopt) {
    const std::lock_guard lock(session_lock);
    if (!session) throw std::logic_error("NVFP4 projection session is inactive");
    session->use_packed(directory, modelopt);
}

Vector nvfp4_packed_linear(const Vector& x, const std::string& name, std::size_t rows) {
    packed_v1::validate_shape(rows, x.size());
    const std::lock_guard lock(session_lock);
    if (!session) throw std::logic_error("NVFP4 projection session is inactive");
    const DeviceScope context;
    return session->run(x, nullptr, &name, rows);
}

}
