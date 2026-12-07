#include "qwen4_experts_cuda.hpp"
#include "nvfp4_pack.cuh"
#include "qwen4_experts_w4a4.cuh"
#ifdef SM120_F016_GROUPED
#include "../moe/qwen4_grouped_w4a16.cuh"
#endif

#if defined(SM120_F016_GROUPED) && (!defined(SM120_F014_FUSED_CHECK) || !defined(SM120_F008_W4A16))
#error "F016 grouped MoE requires the F014 validation and F008 W4A16 paths"
#endif

#include <cstring>

namespace sm120 {
namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

class DeviceScope {
    int previous_ = 0;
    const int device_;

public:
    explicit DeviceScope(int device) : device_(device) {
        check(cudaGetDevice(&previous_), "get CUDA device");
        if (previous_ != device_)
            check(cudaSetDevice(device_), "set CUDA device");
    }

    ~DeviceScope() {
        if (previous_ != device_)
            cudaSetDevice(previous_);
    }
};

constexpr int warp_size = 32;
constexpr int warps = 8;
using nvfp4_cuda::column_tile;
using nvfp4_cuda::group_width;
using nvfp4_cuda::row_tile;
using nvfp4_cuda::scale_tile_bytes;

#ifdef SM120_F008_W4A16
constexpr unsigned feyd89_hidden = 2048;
constexpr unsigned feyd89_intermediate = 512;
#endif

__device__ __forceinline__ float w4a16_dot(const unsigned char* codes, const unsigned char* scales,
                                           const __nv_bfloat16* input, size_t row, size_t columns,
                                           unsigned lane) {
    const size_t groups = columns / group_width;
    const size_t scale_row = (row / row_tile) * (columns / column_tile) * scale_tile_bytes +
                             (row % 32) * 16 + (row % row_tile / 32) * 4;
    float sum = 0;
    for (size_t group = lane; group < groups; group += warp_size) {
        __nv_fp8_e4m3 scale;
        scale.__x = scales[scale_row + group / 4 * scale_tile_bytes + group % 4];
        float dot = 0;
#pragma unroll
        for (size_t pair = 0; pair < group_width / 2; ++pair) {
            __nv_fp4x2_e2m1 packed;
            packed.__x = codes[row * (columns / 2) + group * (group_width / 2) + pair];
            const auto weights = static_cast<float2>(packed);
            const size_t col = group * group_width + pair * 2;
            dot = fmaf(weights.x, __bfloat162float(input[col]), dot);
            dot = fmaf(weights.y, __bfloat162float(input[col + 1]), dot);
        }
        sum = fmaf(dot, float(scale), sum);
    }
    for (int offset = warp_size / 2; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    return sum;
}

__global__ void w4a16_projection(const unsigned char* codes, const unsigned char* scales,
                                 const __nv_bfloat16* input, float* output,
                                 size_t rows, size_t columns, float divisor,
                                 const float* resident_divisor) {
    const unsigned lane = threadIdx.x % warp_size;
    const size_t row = size_t(blockIdx.x) * warps + threadIdx.x / warp_size;
    if (row >= rows)
        return;
    const float sum = w4a16_dot(codes, scales, input, row, columns, lane);
    if (lane == 0) {
        const float matrix_divisor = resident_divisor ? *resident_divisor : divisor;
        output[row] = __bfloat162float(__float2bfloat16_rn(sum / matrix_divisor));
    }
}

__global__ void round_routed_input(const float* input, __nv_bfloat16* output, size_t width) {
    const size_t column = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (column < width)
        output[column] = __float2bfloat16_rn(input[column]);
}

__global__ void combine_experts(float* routed, const float* shared,
                                const Qwen4DeviceRouteStatus* route, size_t width) {
    const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row < width && !route->bad)
        routed[row] = __bfloat162float(__float2bfloat16_rn(fmaf(route->shared_weight, shared[row], routed[row])));
}

#ifdef SM120_F014_FUSED_CHECK
// Invalid outputs are rejected by the persistent token status. Atomic access
// avoids a race when another lane has already observed a non-finite result.
__global__ void f014_combine_validate(float* routed, const float* shared,
                                      Qwen4DeviceRouteStatus* route, size_t width) {
    __shared__ int was_bad;
    if (!threadIdx.x) was_bad = atomicAdd(&route->bad, 0);
    __syncthreads();
    const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= width) return;
    float value = routed[row];
    if (!was_bad) {
        value = __bfloat162float(__float2bfloat16_rn(fmaf(route->shared_weight, shared[row], value)));
        routed[row] = value;
    }
    if (!isfinite(value)) atomicExch(&route->bad, 1);
}
#endif

template<bool GateUp>
__global__ void routed_projection(const unsigned char* banks, const Qwen4RoutedMatrix* matrices,
                                  const uint32_t* experts, const __nv_bfloat16* input,
                                  float* output, size_t rows, size_t columns) {
    const unsigned lane = threadIdx.x % warp_size;
    const size_t row = size_t(blockIdx.x) * warps + threadIdx.x / warp_size;
    if (row >= rows)
        return;
    const size_t selection = GateUp ? blockIdx.y / 2 : blockIdx.y;
    const size_t term = GateUp ? blockIdx.y % 2 : 2;
    const auto& matrix = matrices[experts[selection] * 3 + term];
    const auto* activation = GateUp ? input : input + selection * columns;
    const float sum = w4a16_dot(banks + matrix.code_offset, banks + matrix.scale_offset,
                                activation, row, columns, lane);
    if (lane == 0) {
        const auto divisor = *reinterpret_cast<const float*>(banks + matrix.divisor_offset);
        output[blockIdx.y * rows + row] = __bfloat162float(__float2bfloat16_rn(sum / divisor));
    }
}

#ifdef SM120_F008_W4A16
template<unsigned Columns>
__device__ __forceinline__ float w4a16_dot_vectorized(const unsigned char* codes, const unsigned char* scales,
                                                      const __nv_bfloat16* input, unsigned row, unsigned lane) {
    constexpr unsigned groups = Columns / group_width;
    constexpr unsigned code_stride = Columns / 2;
    const unsigned scale_row = (row / row_tile) * (Columns / column_tile) * scale_tile_bytes +
                               (row % 32) * 16 + (row % row_tile / 32) * 4;
    float sum = 0;
#pragma unroll
    for (unsigned group = lane; group < groups; group += warp_size) {
        __nv_fp8_e4m3 scale;
        scale.__x = scales[scale_row + group / 4 * scale_tile_bytes + group % 4];
        const auto* group_codes = codes + row * code_stride + group * sizeof(uint2);
        uint2 packed;
        asm("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(packed.x), "=r"(packed.y) : "l"(group_codes));
        const auto* pairs = reinterpret_cast<const __nv_bfloat162*>(input + group * group_width);
        float dot = 0;
#pragma unroll
        for (unsigned pair = 0; pair < group_width / 2; ++pair) {
            __nv_fp4x2_e2m1 code;
            code.__x = (pair < 4 ? packed.x : packed.y) >> (8 * (pair % 4));
            const auto weights = static_cast<float2>(code);
            const auto values = __bfloat1622float2(pairs[pair]);
            dot = fmaf(weights.x, values.x, dot);
            dot = fmaf(weights.y, values.y, dot);
        }
        sum = fmaf(dot, float(scale), sum);
    }
    for (int offset = warp_size / 2; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    return sum;
}

template<bool GateUp>
__global__ void routed_projection_vectorized(const unsigned char* banks, const Qwen4RoutedMatrix* matrices,
                                              const uint32_t* experts, const __nv_bfloat16* input, float* output) {
    constexpr unsigned rows = GateUp ? feyd89_intermediate : feyd89_hidden;
    constexpr unsigned columns = GateUp ? feyd89_hidden : feyd89_intermediate;
    const unsigned lane = threadIdx.x % warp_size;
    const unsigned row = blockIdx.x * warps + threadIdx.x / warp_size;
    const unsigned selection = GateUp ? blockIdx.y / 2 : blockIdx.y;
    const unsigned term = GateUp ? blockIdx.y % 2 : 2;
    const auto& matrix = matrices[experts[selection] * 3 + term];
    const auto* activation = GateUp ? input : input + selection * columns;
    const float sum = w4a16_dot_vectorized<columns>(banks + matrix.code_offset, banks + matrix.scale_offset,
                                                    activation, row, lane);
    if (lane == 0) {
        const auto divisor = *reinterpret_cast<const float*>(banks + matrix.divisor_offset);
        output[blockIdx.y * rows + row] = __bfloat162float(__float2bfloat16_rn(sum / divisor));
    }
}
#ifdef SM120_F014_FUSED_GATE
// A warp computes the same two independent reductions as the vectorized
// Gate/Up kernels. Preserve each BF16 rounding before SwiGLU.
__global__ void f014_gate_up_swiglu(const unsigned char* banks, const Qwen4RoutedMatrix* matrices,
                                    const uint32_t* experts, const __nv_bfloat16* input,
                                    const float* sigmoid, __nv_bfloat16* output) {
    const unsigned lane = threadIdx.x % warp_size;
    const unsigned row = blockIdx.x * warps + threadIdx.x / warp_size;
    const unsigned selection = blockIdx.y;
    const auto& gate = matrices[experts[selection] * 3];
    const auto& up = matrices[experts[selection] * 3 + 1];
    const float gate_sum = w4a16_dot_vectorized<feyd89_hidden>(banks + gate.code_offset,
                                      banks + gate.scale_offset, input, row, lane);
    const float up_sum = w4a16_dot_vectorized<feyd89_hidden>(banks + up.code_offset,
                                      banks + up.scale_offset, input, row, lane);
    if (lane == 0) {
        const float gv = __bfloat162float(__float2bfloat16_rn(gate_sum / *reinterpret_cast<const float*>(banks + gate.divisor_offset)));
        const float uv = __bfloat162float(__float2bfloat16_rn(up_sum / *reinterpret_cast<const float*>(banks + up.divisor_offset)));
        output[selection * feyd89_intermediate + row] = __float2bfloat16_rn(gv * sigmoid[__float_as_uint(gv) >> 16] * uv);
    }
}
#endif
#endif

__global__ void routed_swiglu(const float* gate_up, const float* sigmoid, __nv_bfloat16* output,
                               size_t intermediate, size_t elements) {
    const size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= elements)
        return;
    const size_t gate_offset = index + index / intermediate * intermediate;
    const float gate = gate_up[gate_offset];
    const float up = gate_up[gate_offset + intermediate];
    output[index] = __float2bfloat16_rn(gate * sigmoid[__float_as_uint(gate) >> 16] * up);
}

__global__ void routed_aggregate(const float* projected, const float* weights, float* output,
                                  size_t rows, size_t top_k) {
    const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows)
        return;
    float sum = 0;
    for (size_t expert = 0; expert < top_k; ++expert)
        sum = fmaf(weights[expert], projected[expert * rows + row], sum);
    output[row] = sum;
}

__global__ void check_output_finite(const float* values, size_t count, Qwen4DeviceRouteStatus* status) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count && !isfinite(values[i]))
        atomicExch(&status->bad, 1);
}
#ifdef SM120_F004_INJECT
__device__ int f004_layer = -1;
__device__ int f004_kind = 0;
__global__ void f004_inject_route(unsigned* ids, size_t layer, unsigned experts) {
    if (!threadIdx.x && f004_layer == int(layer) && f004_kind == 1) ids[0] = experts;
}
__global__ void f004_inject_output(float* output, size_t layer) {
    if (!threadIdx.x && f004_layer == int(layer)) {
        if (f004_kind == 2) output[0] = __int_as_float(0x7fc00000);
        if (f004_kind == 3) output[0] = __int_as_float(0x7f800000);
    }
}
#endif

__global__ void validate_route(unsigned* ids, size_t count, size_t experts, Qwen4DeviceRouteStatus* local) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count && ids[i] >= experts) {
        ids[i] = 0;
        atomicExch(&local->bad, 1);
    }
}

__global__ void accumulate_status(const Qwen4DeviceRouteStatus* local, int* token_status) {
    if (local->bad)
        atomicExch(token_status, 1);
}
} // namespace

struct Qwen4CudaExperts::Storage {
    struct Matrix {
        size_t rows, columns, code_offset, scale_offset, divisor_offset;
    };

    const int device;
    size_t width = 0, elements = 0;
    unsigned char* codes = nullptr;
    unsigned char* scales = nullptr;
    unsigned char* resident = nullptr;
    __nv_bfloat16* input = nullptr;
    float* output = nullptr;
    cudaStream_t stream = nullptr;
    std::vector<__nv_bfloat16> input_staging;
    std::vector<std::vector<Matrix>> layers;
    Qwen4CudaExpertTraffic traffic;
#ifdef SM120_F019B_TRACE
    Qwen4GroupedTrace grouped_trace;
#endif
    size_t hidden = 0, intermediate = 0, top_k = 0;
    std::vector<size_t> layer_offsets;
    std::vector<uint32_t> packet_staging;
    unsigned char* packet = nullptr;
    Qwen4RoutedMatrix* device_matrices = nullptr;
    float* sigmoid = nullptr;
    float* projected = nullptr;
    __nv_bfloat16* gated = nullptr;
    float* route_input = nullptr;
    cudaEvent_t output_ready = nullptr;
#ifdef SM120_F015_LAYER_GRAPH
    cudaEvent_t token_reset_ready = nullptr;
#endif
#ifdef SM120_F009_MOE_OVERLAP
    cudaStream_t shared_stream = nullptr;
    cudaEvent_t shared_input_ready = nullptr;
    cudaEvent_t shared_done = nullptr;
#endif
    int* token_status = nullptr;
    Qwen4W4A4Activation packed{};
#ifdef SM120_F016_GROUPED
    struct Batch {
        float *input = nullptr, *shared = nullptr, *values = nullptr, *result = nullptr, *weights = nullptr;
        __nv_bfloat16 *activation = nullptr, *gated = nullptr;
        unsigned *ids = nullptr, *count = nullptr;
        int* bad = nullptr;
        Qwen4DeviceRouteStatus* statuses = nullptr;
        grouped_w4a16::Tile* tiles = nullptr;
        ~Batch() {
            cudaFree(input); cudaFree(shared); cudaFree(values); cudaFree(result); cudaFree(weights);
            cudaFree(activation); cudaFree(gated); cudaFree(ids); cudaFree(count); cudaFree(bad);
            cudaFree(statuses); cudaFree(tiles);
        }
        void initialize() {
            if (input) return;
            constexpr size_t n = 64, h = grouped_w4a16::hidden, k = grouped_w4a16::top_k;
            constexpr size_t m = grouped_w4a16::intermediate;
            check(cudaMalloc(&input, n*h*sizeof(float)), "allocate grouped input");
            check(cudaMalloc(&shared, n*h*sizeof(float)), "allocate grouped shared output");
            check(cudaMalloc(&values, n*k*h*sizeof(float)), "allocate grouped projections");
            check(cudaMalloc(&result, n*h*sizeof(float)), "allocate grouped output");
            check(cudaMalloc(&weights, n*k*sizeof(float)), "allocate grouped coefficients");
            check(cudaMalloc(&activation, n*h*sizeof(__nv_bfloat16)), "allocate grouped activations");
            check(cudaMalloc(&gated, n*k*m*sizeof(__nv_bfloat16)), "allocate grouped gated");
            check(cudaMalloc(&ids, n*k*sizeof(unsigned)), "allocate grouped routes");
            check(cudaMalloc(&count, sizeof(unsigned)), "allocate grouped tile count");
            check(cudaMalloc(&bad, sizeof(int)), "allocate grouped status");
            check(cudaMalloc(&statuses, n*sizeof(Qwen4DeviceRouteStatus)), "allocate grouped route statuses");
            check(cudaMalloc(&tiles, n*k*sizeof(grouped_w4a16::Tile)), "allocate grouped tiles");
        }
    };
    std::unique_ptr<Batch> batch;
#endif
    bool native_w4a4 = false;
#ifdef SM120_F008_W4A16
    bool vectorized_w4a16 = false;
#endif
    struct CapturedRoute {
        cudaGraphExec_t executable = nullptr;
        const Qwen4CudaRouter* router = nullptr;
        const Qwen4CudaShared* shared = nullptr;
        const Qwen4DeviceRouteStatus* status = nullptr;
    };
    std::vector<CapturedRoute> captured_routes;

    explicit Storage(int gpu) : device(gpu) {}

    std::vector<float> project(size_t rows, size_t columns, std::span<const float> activation,
                               const Qwen4Nvfp4Matrix* staged, const Matrix* matrix);
    void enqueue_routed(size_t layer, const uint32_t* ids, const float* probabilities,
                        const __nv_bfloat16* activation);
    void initialize_routed(std::span<const size_t> resident_layers, size_t selection_size);

    void drain() const noexcept {
        if (stream)
            cudaStreamSynchronize(stream);
#ifdef SM120_F009_MOE_OVERLAP
        // Submission can fail after the fork but before the primary stream joins.
        if (shared_stream)
            cudaStreamSynchronize(shared_stream);
#endif
    }

    ~Storage() {
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess ||
            (previous != device && cudaSetDevice(device) != cudaSuccess))
            return;
#ifdef SM120_F016_GROUPED
        if (batch) drain();
#endif
#ifdef SM120_F009_MOE_OVERLAP
        if (shared_stream) {
            drain();
            cudaStreamDestroy(shared_stream);
        }
        if (shared_done) cudaEventDestroy(shared_done);
        if (shared_input_ready) cudaEventDestroy(shared_input_ready);
#endif
        if (stream)
            cudaStreamDestroy(stream);
        for (const auto& route : captured_routes)
            if (route.executable)
                cudaGraphExecDestroy(route.executable);
#ifdef SM120_F016_GROUPED
        batch.reset();
#endif
        cudaFree(packed.factors);
        cudaFree(packed.scales);
        cudaFree(packed.codes);
#ifdef SM120_F015_LAYER_GRAPH
        if (token_reset_ready) cudaEventDestroy(token_reset_ready);
#endif
        if (output_ready) cudaEventDestroy(output_ready);
        cudaFree(token_status);
        cudaFree(route_input);
        cudaFree(gated);
        cudaFree(projected);
        cudaFree(sigmoid);
        cudaFree(device_matrices);
        cudaFree(packet);
        cudaFree(output);
        cudaFree(input);
        cudaFree(resident);
        cudaFree(scales);
        cudaFree(codes);
        if (previous != device)
            cudaSetDevice(previous);
    }
};

Qwen4CudaExperts::Qwen4CudaExperts(const Qwen4Weights& pack, int device)
    : Qwen4CudaExperts(pack, device, true) {}

Qwen4CudaExperts::Qwen4CudaExperts(const Qwen4Weights& pack, int device, bool staging)
    : storage_(std::make_unique<Storage>(device)) {
    const size_t hidden = pack.hidden_size();
    const size_t intermediate = pack.configuration().at("moe_intermediate_size").integer();
    if (!hidden || !intermediate || hidden % row_tile || intermediate % row_tile || intermediate > 4096)
        throw std::runtime_error("unsupported Qwen4 CUDA MoE geometry");
    const DeviceScope current(device);
    auto& w = *storage_;
    w.width = std::max(hidden, intermediate);
    w.elements = hidden * intermediate;
    w.hidden = hidden;
    w.intermediate = intermediate;
    w.input_staging.resize(w.width);
    if (staging) {
        check(cudaMalloc(&w.codes, w.elements / 2), "allocate Qwen4 CUDA expert codes");
        check(cudaMalloc(&w.scales, w.elements / group_width), "allocate Qwen4 CUDA expert scales");
    }
    check(cudaMalloc(&w.input, w.width * sizeof(__nv_bfloat16)), "allocate Qwen4 CUDA expert input");
    check(cudaMalloc(&w.output, w.width * sizeof(float)), "allocate Qwen4 CUDA expert output");
    check(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking), "create Qwen4 CUDA expert stream");
}

Qwen4CudaExperts::Qwen4CudaExperts(Qwen4Weights& pack, int device,
                                   std::span<const size_t> resident_layers, bool device_routed, bool native_w4a4)
    : Qwen4CudaExperts(pack, device, resident_layers, device_routed, native_w4a4, false) {}

Qwen4CudaExperts::Qwen4CudaExperts(Qwen4Weights& pack, int device,
                                   std::span<const size_t> resident_layers, bool device_routed, bool native_w4a4, bool mtp)
    : Qwen4CudaExperts(pack, device, false) {
    if (resident_layers.empty())
        throw std::invalid_argument("Qwen4 expert residency requires at least one layer");
    if (mtp && (device_routed || native_w4a4))
        throw std::invalid_argument("MTP resident experts currently require the W4A16 per-expert path");
    struct Bank {
        const detail::Json* descriptor;
        size_t offset, bytes, scale_offset, divisor_offset;
    };
    auto& w = *storage_;
    const auto& config = pack.configuration();
#ifdef SM120_F008_W4A16
    w.vectorized_w4a16 = w.hidden == feyd89_hidden && w.intermediate == feyd89_intermediate;
#endif
    const auto experts = config.at("num_experts").integer();
    w.layers.resize(config.at("num_hidden_layers").integer());
    std::map<const detail::Json*, size_t> bank_indices;
    std::vector<Bank> banks;
    size_t resident_bytes = 0;
    for (const auto layer : resident_layers) {
        const Qwen4Experts source(pack, layer, mtp);
        auto& table = w.layers.at(layer);
        if (!table.empty())
            throw std::invalid_argument("duplicate Qwen4 resident expert layer");
        table.reserve(experts * 3);
        for (size_t expert = 0; expert < experts; ++expert) {
            for (const auto term : {Qwen4ExpertTerm::gate, Qwen4ExpertTerm::up, Qwen4ExpertTerm::down}) {
                const auto slice = source.routed_slice(expert, term);
                const auto [bank, inserted] = bank_indices.try_emplace(&slice.descriptor, banks.size());
                if (inserted) {
                    if (slice.bank_bytes > std::numeric_limits<size_t>::max() - resident_bytes)
                        throw std::runtime_error("Qwen4 resident expert size overflow");
                    banks.push_back({&slice.descriptor, resident_bytes, slice.bank_bytes,
                                     slice.bank_scale_offset, slice.bank_divisor_offset});
                    resident_bytes += slice.bank_bytes;
                }
                const auto base = banks[bank->second].offset;
#ifdef SM120_F008_W4A16
                w.vectorized_w4a16 &= (base + slice.code_offset) % sizeof(uint2) == 0;
#endif
                table.push_back({slice.rows, slice.columns, base + slice.code_offset,
                                 base + slice.scale_offset, base + slice.divisor_offset});
            }
        }
    }
    const DeviceScope current(device);
    check(cudaMalloc(&w.resident, resident_bytes), "allocate Qwen4 CUDA resident expert banks");
    constexpr size_t chunk_bytes = 8 * 1024 * 1024;
    for (const auto& bank : banks) {
        for (size_t offset = 0; offset < bank.bytes;) {
            const auto buffer = pack.tensor_bytes(*bank.descriptor, offset, std::min(bank.bytes - offset, chunk_bytes));
            const std::span<const unsigned char> bytes(buffer);
            const auto in_chunk = [&](size_t position) {
                return position > offset ? std::min(position - offset, bytes.size()) : size_t{0};
            };
            const auto scale_begin = in_chunk(bank.scale_offset);
            const auto divisor_begin = in_chunk(bank.divisor_offset);
            const auto scales = bytes.subspan(scale_begin, divisor_begin - scale_begin);
            if (std::ranges::any_of(scales, [](auto code) { return code > 126; }))
                throw std::runtime_error("invalid Qwen4 CUDA resident NVFP4 scale");
            for (auto index = divisor_begin; index < bytes.size(); index += 4)
                Qwen4Nvfp4Slice::decode_divisor(std::span<const unsigned char, 4>(bytes.data() + index, 4));
            check(cudaMemcpyAsync(w.resident + bank.offset + offset, bytes.data(), bytes.size(),
                                  cudaMemcpyHostToDevice, w.stream), "upload Qwen4 resident expert bank");
            check(cudaStreamSynchronize(w.stream), "finish Qwen4 resident expert bank upload");
            w.traffic.load_packed_bytes_read += bytes.size();
            w.traffic.load_weight_h2d_bytes += bytes.size();
            offset += bytes.size();
        }
    }
    w.traffic.resident_bytes = resident_bytes;
    if (native_w4a4 && !device_routed)
        throw std::invalid_argument("Qwen4 native W4A4 requires device-routed experts");
    w.native_w4a4 = native_w4a4;
    if (device_routed)
        w.initialize_routed(resident_layers, config.at("num_experts_per_tok").integer());
}

void Qwen4CudaExperts::Storage::initialize_routed(std::span<const size_t> resident_layers,
                                                  size_t selection_size) {
    top_k = selection_size;
    layer_offsets.resize(layers.size());
    std::vector<Qwen4RoutedMatrix> matrices;
    for (const auto layer : resident_layers) {
        layer_offsets[layer] = matrices.size();
        for (const auto& matrix : layers[layer])
            matrices.push_back({matrix.code_offset, matrix.scale_offset, matrix.divisor_offset});
    }
    // Every Gate value is BF16. Evaluate the CPU sigmoid once for its entire finite domain.
    std::vector<float> probabilities(65536);
    for (uint32_t index = 0; index < probabilities.size(); ++index) {
        const float input = std::bit_cast<float>(index << 16);
        probabilities[index] = std::isfinite(input) ? qwen4_moe_sigmoid(input)
                                                     : std::numeric_limits<float>::quiet_NaN();
    }
    const size_t packet_bytes = top_k * (sizeof(uint32_t) + sizeof(float)) + hidden * sizeof(__nv_bfloat16);
    const size_t matrix_bytes = matrices.size() * sizeof(Qwen4RoutedMatrix);
    const size_t sigmoid_bytes = probabilities.size() * sizeof(float);
    packet_staging.resize((packet_bytes + sizeof(uint32_t) - 1) / sizeof(uint32_t));
    if (native_w4a4) {
        if (hidden % 64 || intermediate % 64)
            throw std::invalid_argument("Qwen4 native W4A4 requires K divisible by 64");
        const size_t elements = std::max(hidden, top_k * intermediate);
        check(cudaMalloc(&packed.codes, elements / 2), "allocate Qwen4 W4A4 activation codes");
        check(cudaMalloc(&packed.scales, elements / 16), "allocate Qwen4 W4A4 activation scales");
        check(cudaMalloc(&packed.factors, top_k * sizeof(float)), "allocate Qwen4 W4A4 activation factors");
    }
    check(cudaEventCreateWithFlags(&output_ready, cudaEventDisableTiming), "allocate Qwen4 MoE output event");
#ifdef SM120_F015_LAYER_GRAPH
    check(cudaEventCreateWithFlags(&token_reset_ready, cudaEventDisableTiming), "allocate F015 token reset event");
#endif
#ifdef SM120_F009_MOE_OVERLAP
    check(cudaStreamCreateWithFlags(&shared_stream, cudaStreamNonBlocking), "create Qwen4 shared expert stream");
    check(cudaEventCreateWithFlags(&shared_input_ready, cudaEventDisableTiming), "allocate Qwen4 shared input event");
    check(cudaEventCreateWithFlags(&shared_done, cudaEventDisableTiming), "allocate Qwen4 shared output event");
#endif
    check(cudaMalloc(&token_status, sizeof(int)), "allocate Qwen4 token status");
    check(cudaMemsetAsync(token_status, 0, sizeof(int), stream), "initialize Qwen4 token status");
    captured_routes.resize(layers.size());
    check(cudaMalloc(&route_input, hidden * sizeof(float)), "allocate Qwen4 shared route activation");
    check(cudaMalloc(&packet, packet_bytes), "allocate Qwen4 routed request");
    check(cudaMalloc(&device_matrices, matrix_bytes), "allocate Qwen4 routed matrix offsets");
    check(cudaMalloc(&sigmoid, sigmoid_bytes), "allocate Qwen4 routed sigmoid table");
    check(cudaMalloc(&projected, top_k * std::max(2 * intermediate, hidden) * sizeof(float)),
          "allocate Qwen4 routed projection scratch");
    check(cudaMalloc(&gated, top_k * intermediate * sizeof(__nv_bfloat16)), "allocate Qwen4 routed SwiGLU");
    try {
        check(cudaMemcpyAsync(device_matrices, matrices.data(), matrix_bytes, cudaMemcpyHostToDevice, stream),
              "upload Qwen4 routed matrix offsets");
        check(cudaMemcpyAsync(sigmoid, probabilities.data(), sigmoid_bytes, cudaMemcpyHostToDevice, stream),
              "upload Qwen4 routed sigmoid table");
        check(cudaStreamSynchronize(stream), "finish Qwen4 routed initialization");
    } catch (...) {
        cudaStreamSynchronize(stream);
        throw;
    }
}

Qwen4CudaExperts::~Qwen4CudaExperts() = default;

#ifdef SM120_F015_LAYER_GRAPH
void Qwen4CudaExperts::record_layer_graph_replay() noexcept {
    auto& w = *storage_; w.traffic.projections += 3 * w.top_k; ++w.traffic.routed_layers;
}
void Qwen4CudaExperts::wait_token_reset(void* root) {
    auto& w = *storage_; const DeviceScope device(w.device);
    if (!w.token_reset_ready) throw std::logic_error("F015 token status unavailable");
    check(cudaStreamWaitEvent(static_cast<cudaStream_t>(root), w.token_reset_ready, 0), "wait for F015 token reset");
}
void Qwen4CudaExperts::capture_join(void* root)  {
    auto& w = *storage_;
    DeviceScope device_scope(w.device);
    check(cudaEventRecord(w.output_ready, w.stream), "record F015 capture join");
    check(cudaStreamWaitEvent(static_cast<cudaStream_t>(root), w.output_ready, 0), "join F015 stream");
}
#endif

const Qwen4CudaExpertTraffic& Qwen4CudaExperts::traffic() const noexcept {
    return storage_->traffic;
}

bool Qwen4CudaExperts::uses_resident_weights() const noexcept {
    return storage_->resident != nullptr;
}

bool Qwen4CudaExperts::runs_routed_on_device() const noexcept {
    return storage_->packet != nullptr;
}

void Qwen4CudaExperts::Storage::enqueue_routed(size_t layer, const uint32_t* ids,
                                                const float* probabilities, const __nv_bfloat16* activation) {
    const auto* matrices = device_matrices + layer_offsets[layer];
    const auto gate_count = top_k * intermediate;
    constexpr unsigned threads = warp_size * warps;
    const dim3 gate_grid((intermediate + warps - 1) / warps, 2 * top_k);
    const dim3 down_grid((hidden + warps - 1) / warps, top_k);
    bool fused_gate = false;
    if (native_w4a4) {
        check(qwen4_w4a4_quantize(activation, packed, hidden, 1, stream), "quantize Qwen4 W4A4 Gate/Up input");
        check(qwen4_w4a4_project(resident, matrices, ids, packed, projected,
                                 intermediate, hidden, top_k, true, stream), "launch Qwen4 W4A4 Gate/Up");
#ifdef SM120_F008_W4A16
    } else if (vectorized_w4a16) {
#ifdef SM120_F014_FUSED_GATE
        const dim3 fused_grid((intermediate + warps - 1) / warps, top_k);
        f014_gate_up_swiglu<<<fused_grid, threads, 0, stream>>>(resident, matrices, ids, activation, sigmoid, gated);
        check(cudaGetLastError(), "launch Qwen4 fused Gate/Up/SwiGLU");
        fused_gate = true;
#else
        routed_projection_vectorized<true><<<gate_grid, threads, 0, stream>>>(
            resident, matrices, ids, activation, projected);
        check(cudaGetLastError(), "launch Qwen4 vectorized routed Gate/Up");
#endif
#endif
    } else {
        routed_projection<true><<<gate_grid, threads, 0, stream>>>(
            resident, matrices, ids, activation, projected, intermediate, hidden);
        check(cudaGetLastError(), "launch Qwen4 routed Gate/Up");
    }
    if (!fused_gate) {
        routed_swiglu<<<(gate_count + threads - 1) / threads, threads, 0, stream>>>(
            projected, sigmoid, gated, intermediate, gate_count);
        check(cudaGetLastError(), "launch Qwen4 routed SwiGLU");
    }
    if (native_w4a4) {
        check(qwen4_w4a4_quantize(gated, packed, intermediate, top_k, stream), "quantize Qwen4 W4A4 Down input");
        check(qwen4_w4a4_project(resident, matrices, ids, packed, projected,
                                 hidden, intermediate, top_k, false, stream), "launch Qwen4 W4A4 Down");
#ifdef SM120_F008_W4A16
    } else if (vectorized_w4a16) {
        routed_projection_vectorized<false><<<down_grid, threads, 0, stream>>>(
            resident, matrices, ids, gated, projected);
        check(cudaGetLastError(), "launch Qwen4 vectorized routed Down");
#endif
    } else {
        routed_projection<false><<<down_grid, threads, 0, stream>>>(
            resident, matrices, ids, gated, projected, hidden, intermediate);
        check(cudaGetLastError(), "launch Qwen4 routed Down");
    }
    routed_aggregate<<<(hidden + threads - 1) / threads, threads, 0, stream>>>(
        projected, probabilities, output, hidden, top_k);
    check(cudaGetLastError(), "launch Qwen4 routed aggregation");
}

void Qwen4CudaExperts::release_device_route(size_t layer, const Qwen4CudaRouter& router) noexcept {
    auto& w = *storage_;
    if (layer >= w.captured_routes.size())
        return;
    auto& cached = w.captured_routes[layer];
    if (!cached.executable || cached.router != &router)
        return;
    int previous;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(w.device) != cudaSuccess)
        return;
    cudaStreamSynchronize(w.stream);
    cudaGraphExecDestroy(cached.executable);
    cached = {};
    cudaSetDevice(previous);
}

std::vector<float> Qwen4CudaExperts::project_device_route(
    size_t layer, const Qwen4CudaRouter& router, const Qwen4CudaShared& shared,
    std::span<const float> input, bool capture) {
    return project_device_activation(layer, router, shared, {input.data(), input.size(), -1, nullptr}, capture);
}

std::vector<float> Qwen4CudaExperts::project_device_activation(
    size_t layer, const Qwen4CudaRouter& router, const Qwen4CudaShared& shared,
    Qwen4DeviceActivation input, bool capture) {
    begin_device_token();
    auto view = project_device_output(layer, router, shared, input, capture);
    verify_device_token();
    auto& w = *storage_;
    const DeviceScope current(w.device);
    std::vector<float> output(w.hidden);
    check(cudaMemcpy(output.data(), view.data, output.size() * sizeof(float), cudaMemcpyDeviceToHost),
          "read Qwen4 routed output");
    w.traffic.output_d2h_bytes += output.size() * sizeof(float);
    return output;
}

#ifdef SM120_F004_INJECT
void Qwen4CudaExperts::inject_test_error(int layer, int kind) {
    const DeviceScope current(storage_->device);
    check(cudaMemcpyToSymbol(f004_layer, &layer, sizeof(layer)), "configure fault layer");
    check(cudaMemcpyToSymbol(f004_kind, &kind, sizeof(kind)), "configure fault kind");
}
#endif

void Qwen4CudaExperts::begin_device_token() {
    auto& w = *storage_;
    if (!w.token_status)
        return;
    const DeviceScope current(w.device);
    check(cudaMemsetAsync(w.token_status, 0, sizeof(int), w.stream), "reset Qwen4 token status");
#ifdef SM120_F015_LAYER_GRAPH
    check(cudaEventRecord(w.token_reset_ready, w.stream), "publish F015 token reset");
#endif
}

void Qwen4CudaExperts::verify_device_token() {
    auto& w = *storage_;
    if (!w.token_status)
        return;
    const DeviceScope current(w.device);
    int status = 0;
    check(cudaMemcpyAsync(&status, w.token_status, sizeof(status), cudaMemcpyDeviceToHost, w.stream),
          "read Qwen4 token status");
    check(cudaStreamSynchronize(w.stream), "verify Qwen4 token status");
    if (status)
        throw std::runtime_error("invalid Qwen4 device routing or expert output");
}

void Qwen4CudaExperts::drain_device_token() noexcept {
    auto& w = *storage_;
    int previous;
    if (cudaGetDevice(&previous) != cudaSuccess ||
        (previous != w.device && cudaSetDevice(w.device) != cudaSuccess))
        return;
    w.drain();
    if (previous != w.device)
        cudaSetDevice(previous);
}

void Qwen4CudaExperts::wait_device_output(Qwen4DeviceActivation input) {
    auto& w = *storage_;
    if (input.device != w.device || !input.ready)
        throw std::invalid_argument("invalid Qwen4 output completion event");
    const DeviceScope current(w.device);
    check(cudaStreamWaitEvent(w.stream, static_cast<cudaEvent_t>(input.ready), 0), "wait for Qwen4 output consumer");
}

Qwen4DeviceActivation Qwen4CudaExperts::project_device_output(
    size_t layer, const Qwen4CudaRouter& router, const Qwen4CudaShared& shared,
    Qwen4DeviceActivation input, bool capture) {
    auto& w = *storage_;
    if (!runs_routed_on_device() || layer >= w.layers.size() || w.layers[layer].empty() ||
        input.size != w.hidden || !router.matches(w.device, w.layers[layer].size() / 3, w.hidden, w.top_k) ||
        !shared.matches(w.device, w.hidden))
        throw std::invalid_argument("invalid Qwen4 device routing request");

    if (input.device != -1 && (input.device != w.device || !input.ready))
        throw std::invalid_argument("Qwen4 FFN activation belongs to another device");
    const DeviceScope current(w.device);
    const auto enqueue = [&] {
        constexpr unsigned threads = 128;
#ifdef SM120_F009_MOE_OVERLAP
        // The FP32 activation copy precedes enqueue() or graph launch. Both branches
        // only read it, and rounding writes separate BF16 scratch. Capture records
        // the fork and join as dependencies in the same graph as the two branches.
        check(cudaEventRecord(w.shared_input_ready, w.stream), "publish Qwen4 shared expert input");
#endif
        round_routed_input<<<(w.hidden + threads - 1) / threads, threads, 0, w.stream>>>(
            w.route_input, w.input, w.hidden);
        check(cudaGetLastError(), "round Qwen4 expert input");
        const auto route = router.enqueue(w.route_input, w.stream);
#ifdef SM120_F004_INJECT
        f004_inject_route<<<1, 1, 0, w.stream>>>(const_cast<unsigned*>(route.ids), layer, w.layers[layer].size() / 3);
        check(cudaGetLastError(), "inject Qwen4 route failure");
#endif
        validate_route<<<(w.top_k + threads - 1) / threads, threads, 0, w.stream>>>(
            const_cast<unsigned*>(route.ids), w.top_k, w.layers[layer].size() / 3,
            const_cast<Qwen4DeviceRouteStatus*>(route.status));
        check(cudaGetLastError(), "validate Qwen4 expert indices");
#ifdef SM120_F009_MOE_OVERLAP
        check(cudaStreamWaitEvent(w.shared_stream, w.shared_input_ready, 0), "wait for Qwen4 shared expert input");
        const auto* shared_output = shared.enqueue(w.route_input, w.shared_stream);
        check(cudaEventRecord(w.shared_done, w.shared_stream), "publish Qwen4 shared expert output");
        w.enqueue_routed(layer, route.ids, route.weights, w.input);
        check(cudaStreamWaitEvent(w.stream, w.shared_done, 0), "join Qwen4 shared expert");
#else
        w.enqueue_routed(layer, route.ids, route.weights, w.input);
        const auto* shared_output = shared.enqueue(w.route_input, w.stream);
#endif
#ifdef SM120_F014_FUSED_CHECK
        f014_combine_validate<<<(w.hidden + threads - 1) / threads, threads, 0, w.stream>>>(
            w.output, shared_output, const_cast<Qwen4DeviceRouteStatus*>(route.status), w.hidden);
        check(cudaGetLastError(), "combine and validate Qwen4 experts");
#else
        combine_experts<<<(w.hidden + threads - 1) / threads, threads, 0, w.stream>>>(
            w.output, shared_output, route.status, w.hidden);
        check(cudaGetLastError(), "combine Qwen4 experts");
#endif
#ifdef SM120_F004_INJECT
        f004_inject_output<<<1, 1, 0, w.stream>>>(w.output, layer);
        check(cudaGetLastError(), "inject Qwen4 output failure");
#endif
#if !defined(SM120_F014_FUSED_CHECK) || defined(SM120_F004_INJECT)
        check_output_finite<<<(w.hidden + threads - 1) / threads, threads, 0, w.stream>>>(
            w.output, w.hidden, const_cast<Qwen4DeviceRouteStatus*>(route.status));
        check(cudaGetLastError(), "validate Qwen4 expert output");
#endif
        accumulate_status<<<1, 1, 0, w.stream>>>(route.status, w.token_status);
        check(cudaGetLastError(), "accumulate Qwen4 token status");
        return route.status;
    };

    auto& cached = w.captured_routes[layer];
    if (capture && !cached.executable) {
        cudaGraph_t graph = nullptr;
        check(cudaStreamBeginCapture(w.stream, cudaStreamCaptureModeThreadLocal), "capture Qwen4 route");
        try {
            cached.status = enqueue();
        } catch (...) {
            // EndCapture detaches both streams even if a failed submission left the
            // shared branch unjoined. Clear its cleanup error before a later retry.
            if (cudaStreamEndCapture(w.stream, &graph) != cudaSuccess)
                cudaGetLastError();
            if (graph)
                cudaGraphDestroy(graph);
            throw;
        }
        check(cudaStreamEndCapture(w.stream, &graph), "finish Qwen4 route capture");
        const auto status = cudaGraphInstantiate(&cached.executable, graph, 0);
        cudaGraphDestroy(graph);
        check(status, "instantiate Qwen4 route graph");
        cached.router = &router;
        cached.shared = &shared;
    }
    if (capture && (cached.router != &router || cached.shared != &shared))
        throw std::invalid_argument("Qwen4 route graph refers to a different router");

    try {
        if (input.device >= 0)
            check(cudaStreamWaitEvent(w.stream, static_cast<cudaEvent_t>(input.ready), 0),
                  "wait for Qwen4 FFN activation");
        check(cudaMemcpyAsync(w.route_input, input.data, input.size * sizeof(float),
                             input.device >= 0 ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice, w.stream),
              "copy Qwen4 shared route activation");
        if (capture) {
            check(cudaGraphLaunch(cached.executable, w.stream), "replay Qwen4 route graph");
        } else {
            enqueue();
        }
        check(cudaEventRecord(w.output_ready, w.stream), "publish Qwen4 MoE output");
    } catch (...) {
        w.drain();
        throw;
    }
    if (input.device < 0)
        w.traffic.activation_h2d_bytes += input.size * sizeof(float);
    w.traffic.projections += 3 * w.top_k;
    w.traffic.routed_layers++;
    return {w.output, w.hidden, w.device, w.output_ready};
}

#ifdef SM120_F016_GROUPED
#ifdef SM120_F019B_TRACE
const Qwen4GroupedTrace& Qwen4CudaExperts::grouped_trace() const noexcept { return storage_->grouped_trace; }
#endif

bool Qwen4CudaExperts::supports_device_batch() const noexcept {
    const auto& w = *storage_;
    return runs_routed_on_device() && !w.native_w4a4 && w.vectorized_w4a16 &&
           w.hidden == grouped_w4a16::hidden && w.intermediate == grouped_w4a16::intermediate &&
           w.top_k == grouped_w4a16::top_k;
}

std::vector<std::vector<float>> Qwen4CudaExperts::project_device_batch(
    size_t layer, const Qwen4CudaRouter& router, const Qwen4CudaShared& shared,
    std::span<const std::vector<float>> inputs) {
    namespace g = grouped_w4a16;
    auto& w = *storage_;
    const size_t n = inputs.size();
    if (!n || n > 64 || !runs_routed_on_device() || w.native_w4a4 || !w.vectorized_w4a16 ||
        w.hidden != g::hidden || w.intermediate != g::intermediate || w.top_k != g::top_k ||
        layer >= w.layers.size() || w.layers[layer].empty() ||
        !router.matches(w.device, g::expert_count, g::hidden, g::top_k) || !shared.matches(w.device, g::hidden))
        throw std::invalid_argument("invalid grouped Qwen4 MoE request");
    for (const auto& row : inputs) if (row.size() != w.hidden)
        throw std::invalid_argument("invalid grouped Qwen4 activation");
    const DeviceScope current(w.device);
    if (!w.batch) {
        auto batch = std::make_unique<Storage::Batch>();
        batch->initialize();
        w.batch = std::move(batch);
    }
    auto& b = *w.batch;
    std::vector<float> flat_input;
    flat_input.reserve(n*w.hidden);
    for (const auto& row : inputs) flat_input.insert(flat_input.end(), row.begin(), row.end());
    std::vector<float> flat_output(n*w.hidden);
    std::vector<Qwen4DeviceRouteStatus> statuses(n);
    int bad = 0;
    constexpr unsigned threads = g::warp_size * g::warps;
    const unsigned routes = n * g::top_k;
    try {
        check(cudaMemcpyAsync(b.input, flat_input.data(), n*w.hidden*sizeof(float), cudaMemcpyHostToDevice, w.stream), "upload grouped activations");
        round_routed_input<<<(n*w.hidden+127)/128, 128, 0, w.stream>>>(b.input, b.activation, n*w.hidden);
        check(cudaGetLastError(), "round grouped activations");
        router.enqueue_batch(b.input, n, b.ids, b.weights, b.statuses, w.stream);
        for (size_t i = 0; i < n; ++i) {
#ifdef SM120_F004_INJECT
            f004_inject_route<<<1, 1, 0, w.stream>>>(b.ids+i*w.top_k, layer, g::expert_count);
            check(cudaGetLastError(), "inject grouped route failure");
#endif
            validate_route<<<1, 128, 0, w.stream>>>(b.ids+i*w.top_k, w.top_k, g::expert_count, b.statuses+i);
            check(cudaGetLastError(), "validate grouped route");
            const auto* result = shared.enqueue(b.input+i*w.hidden, w.stream);
            check(cudaMemcpyAsync(b.shared+i*w.hidden, result, w.hidden*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "retain shared output");
        }
        g::build_tiles<<<1, 1, 0, w.stream>>>(b.ids, routes, b.tiles, b.count, b.bad);
        check(cudaGetLastError(), "build grouped expert tiles");
        const auto* matrices = w.device_matrices + w.layer_offsets[layer];
        g::project<true,true><<<dim3(g::intermediate/g::warps, routes*2), threads, 0, w.stream>>>(w.resident, matrices, b.tiles, b.activation, b.values);
        check(cudaGetLastError(), "grouped Gate/Up");
        const unsigned gate_count = routes*g::intermediate;
        routed_swiglu<<<(gate_count+threads-1)/threads, threads, 0, w.stream>>>(b.values, w.sigmoid, b.gated, g::intermediate, gate_count);
        check(cudaGetLastError(), "grouped SwiGLU");
        g::project<false,true><<<dim3(g::hidden/g::warps, routes), threads, 0, w.stream>>>(w.resident, matrices, b.tiles, b.gated, b.values);
        check(cudaGetLastError(), "grouped Down");
        g::aggregate<<<dim3(g::hidden/threads,n), threads, 0, w.stream>>>(b.values,b.weights,b.result);
        check(cudaGetLastError(), "grouped aggregation");
        for (size_t i = 0; i < n; ++i) {
            f014_combine_validate<<<(w.hidden+threads-1)/threads,threads,0,w.stream>>>(b.result+i*w.hidden,b.shared+i*w.hidden,b.statuses+i,w.hidden);
            check(cudaGetLastError(), "combine grouped experts");
#ifdef SM120_F004_INJECT
            f004_inject_output<<<1, 1, 0, w.stream>>>(b.result+i*w.hidden, layer);
            check(cudaGetLastError(), "inject grouped output failure");
            check_output_finite<<<(w.hidden+threads-1)/threads,threads,0,w.stream>>>(b.result+i*w.hidden,w.hidden,b.statuses+i);
            check(cudaGetLastError(), "validate grouped output");
#endif
        }
        check(cudaMemcpyAsync(flat_output.data(), b.result, n*w.hidden*sizeof(float), cudaMemcpyDeviceToHost, w.stream), "read grouped outputs");
        check(cudaMemcpyAsync(statuses.data(),b.statuses,n*sizeof(Qwen4DeviceRouteStatus),cudaMemcpyDeviceToHost,w.stream), "read grouped statuses");
        check(cudaMemcpyAsync(&bad,b.bad,sizeof(int),cudaMemcpyDeviceToHost,w.stream), "read grouped dispatch status");
        check(cudaStreamSynchronize(w.stream), "finish grouped MoE");
    } catch (...) { w.drain(); throw; }
    if (bad || std::ranges::any_of(statuses, [](auto v) { return v.bad != 0; }))
        throw std::runtime_error("invalid grouped Qwen4 MoE route or output");
#ifdef SM120_F019B_TRACE
    if (layer < 2) {
        w.grouped_trace.ids.resize(n*w.top_k);
        w.grouped_trace.weights.resize(n*w.top_k);
        w.grouped_trace.output.resize(n*w.hidden);
        check(cudaMemcpy(w.grouped_trace.ids.data(), b.ids, n*w.top_k*sizeof(unsigned), cudaMemcpyDeviceToHost), "trace grouped expert ids");
        check(cudaMemcpy(w.grouped_trace.weights.data(), b.weights, n*w.top_k*sizeof(float), cudaMemcpyDeviceToHost), "trace grouped expert weights");
        check(cudaMemcpy(w.grouped_trace.output.data(), b.result, n*w.hidden*sizeof(float), cudaMemcpyDeviceToHost), "trace grouped expert output");
    }
#endif
    w.traffic.activation_h2d_bytes += n*w.hidden*sizeof(float);
    w.traffic.output_d2h_bytes += n*w.hidden*sizeof(float);
    w.traffic.projections += n*3*w.top_k;
    w.traffic.routed_layers += n;
    std::vector<std::vector<float>> output(n, std::vector<float>(w.hidden));
    for (size_t i = 0; i < n; ++i)
        std::copy_n(flat_output.data()+i*w.hidden, w.hidden, output[i].data());
    return output;
}
#ifdef SM120_F019B_RESIDENT_MOE
Qwen4DeviceActivation Qwen4CudaExperts::project_device_batch_output(
    size_t layer, const Qwen4CudaRouter& router, const Qwen4CudaShared& shared,
    Qwen4DeviceActivation inputs, size_t n) {
    namespace g = grouped_w4a16;
    auto& w = *storage_;
    if (!n || n > 64 || !runs_routed_on_device() || w.native_w4a4 || !w.vectorized_w4a16 ||
        w.hidden != g::hidden || w.intermediate != g::intermediate || w.top_k != g::top_k ||
        layer >= w.layers.size() || w.layers[layer].empty() ||
        !router.matches(w.device, g::expert_count, g::hidden, g::top_k) || !shared.matches(w.device, g::hidden))
        throw std::invalid_argument("invalid grouped Qwen4 MoE request");
    if (!inputs.data || !inputs.ready || inputs.device != w.device || inputs.size != n*w.hidden)
        throw std::invalid_argument("invalid resident grouped Qwen4 activation");
    const DeviceScope current(w.device);
    if (!w.batch) {
        auto batch = std::make_unique<Storage::Batch>();
        batch->initialize();
        w.batch = std::move(batch);
    }
    auto& b = *w.batch;
    std::vector<Qwen4DeviceRouteStatus> statuses(n);
    int bad = 0;
    constexpr unsigned threads = g::warp_size * g::warps;
    const unsigned routes = n * g::top_k;
    try {
        check(cudaStreamWaitEvent(w.stream, static_cast<cudaEvent_t>(inputs.ready), 0), "wait for grouped HC inputs");
        check(cudaMemcpyAsync(b.input, inputs.data, n*w.hidden*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "copy grouped device activations");
        round_routed_input<<<(n*w.hidden+127)/128, 128, 0, w.stream>>>(b.input, b.activation, n*w.hidden);
        check(cudaGetLastError(), "round grouped activations");
        router.enqueue_batch(b.input, n, b.ids, b.weights, b.statuses, w.stream);
        for (size_t i = 0; i < n; ++i) {
#ifdef SM120_F004_INJECT
            f004_inject_route<<<1, 1, 0, w.stream>>>(b.ids+i*w.top_k, layer, g::expert_count);
            check(cudaGetLastError(), "inject grouped route failure");
#endif
            validate_route<<<1, 128, 0, w.stream>>>(b.ids+i*w.top_k, w.top_k, g::expert_count, b.statuses+i);
            check(cudaGetLastError(), "validate grouped route");
            const auto* result = shared.enqueue(b.input+i*w.hidden, w.stream);
            check(cudaMemcpyAsync(b.shared+i*w.hidden, result, w.hidden*sizeof(float), cudaMemcpyDeviceToDevice, w.stream), "retain shared output");
        }
        g::build_tiles<<<1, 1, 0, w.stream>>>(b.ids, routes, b.tiles, b.count, b.bad);
        check(cudaGetLastError(), "build grouped expert tiles");
        const auto* matrices = w.device_matrices + w.layer_offsets[layer];
        g::project<true,true><<<dim3(g::intermediate/g::warps, routes*2), threads, 0, w.stream>>>(w.resident, matrices, b.tiles, b.activation, b.values);
        check(cudaGetLastError(), "grouped Gate/Up");
        const unsigned gate_count = routes*g::intermediate;
        routed_swiglu<<<(gate_count+threads-1)/threads, threads, 0, w.stream>>>(b.values, w.sigmoid, b.gated, g::intermediate, gate_count);
        check(cudaGetLastError(), "grouped SwiGLU");
        g::project<false,true><<<dim3(g::hidden/g::warps, routes), threads, 0, w.stream>>>(w.resident, matrices, b.tiles, b.gated, b.values);
        check(cudaGetLastError(), "grouped Down");
        g::aggregate<<<dim3(g::hidden/threads,n), threads, 0, w.stream>>>(b.values,b.weights,b.result);
        check(cudaGetLastError(), "grouped aggregation");
        for (size_t i = 0; i < n; ++i) {
            f014_combine_validate<<<(w.hidden+threads-1)/threads,threads,0,w.stream>>>(b.result+i*w.hidden,b.shared+i*w.hidden,b.statuses+i,w.hidden);
            check(cudaGetLastError(), "combine grouped experts");
#ifdef SM120_F004_INJECT
            f004_inject_output<<<1, 1, 0, w.stream>>>(b.result+i*w.hidden, layer);
            check(cudaGetLastError(), "inject grouped output failure");
            check_output_finite<<<(w.hidden+threads-1)/threads,threads,0,w.stream>>>(b.result+i*w.hidden,w.hidden,b.statuses+i);
            check(cudaGetLastError(), "validate grouped output");
#endif
        }
        check(cudaEventRecord(w.output_ready, w.stream), "publish grouped device output");
        check(cudaMemcpyAsync(statuses.data(),b.statuses,n*sizeof(Qwen4DeviceRouteStatus),cudaMemcpyDeviceToHost,w.stream), "read grouped statuses");
        check(cudaMemcpyAsync(&bad,b.bad,sizeof(int),cudaMemcpyDeviceToHost,w.stream), "read grouped dispatch status");
        check(cudaStreamSynchronize(w.stream), "finish grouped MoE");
    } catch (...) { w.drain(); throw; }
    if (bad || std::ranges::any_of(statuses, [](auto v) { return v.bad != 0; }))
        throw std::runtime_error("invalid grouped Qwen4 MoE route or output");
#ifdef SM120_F019B_TRACE
    if (layer < 2) {
        w.grouped_trace.ids.resize(n*w.top_k);
        w.grouped_trace.weights.resize(n*w.top_k);
        w.grouped_trace.output.resize(n*w.hidden);
        check(cudaMemcpy(w.grouped_trace.ids.data(), b.ids, n*w.top_k*sizeof(unsigned), cudaMemcpyDeviceToHost), "trace grouped expert ids");
        check(cudaMemcpy(w.grouped_trace.weights.data(), b.weights, n*w.top_k*sizeof(float), cudaMemcpyDeviceToHost), "trace grouped expert weights");
        check(cudaMemcpy(w.grouped_trace.output.data(), b.result, n*w.hidden*sizeof(float), cudaMemcpyDeviceToHost), "trace grouped expert output");
    }
#endif
    w.traffic.projections += n*3*w.top_k;
    w.traffic.routed_layers += n;
    ++w.traffic.resident_batches;
    return {b.result, n*w.hidden, w.device, w.output_ready};
}
#endif

#endif

std::vector<float> Qwen4CudaExperts::project_routed(size_t layer, std::span<const size_t> experts,
                                                   std::span<const float> weights,
                                                   std::span<const float> input) {
    auto& w = *storage_;
    if (!runs_routed_on_device() || layer >= w.layers.size() || w.layers[layer].empty() ||
        experts.size() != w.top_k || weights.size() != w.top_k || input.size() != w.hidden ||
        std::ranges::any_of(experts, [&](size_t id) { return id >= w.layers[layer].size() / 3; }))
        throw std::runtime_error("invalid Qwen4 resident routed request");
    const DeviceScope current(w.device);
    std::copy(experts.begin(), experts.end(), w.packet_staging.begin());
    std::transform(input.begin(), input.end(), w.input_staging.begin(),
                   [](float value) { return __float2bfloat16_rn(value); });
    const size_t weights_offset = w.top_k * sizeof(uint32_t);
    const size_t input_offset = weights_offset + weights.size_bytes();
    const size_t input_bytes = w.hidden * sizeof(__nv_bfloat16);
    auto* staging = reinterpret_cast<unsigned char*>(w.packet_staging.data());
    std::memcpy(staging + weights_offset, weights.data(), weights.size_bytes());
    std::memcpy(staging + input_offset, w.input_staging.data(), input_bytes);
    const auto* ids = reinterpret_cast<const uint32_t*>(w.packet);
    const auto* probabilities = reinterpret_cast<const float*>(w.packet + weights_offset);
    const auto* activation = reinterpret_cast<const __nv_bfloat16*>(w.packet + input_offset);
    std::vector<float> output(w.hidden);
    try {
        check(cudaMemcpyAsync(w.packet, staging, input_offset + input_bytes, cudaMemcpyHostToDevice, w.stream),
              "upload Qwen4 routed request");
        w.enqueue_routed(layer, ids, probabilities, activation);
        check(cudaMemcpyAsync(output.data(), w.output, output.size() * sizeof(float), cudaMemcpyDeviceToHost, w.stream),
              "read Qwen4 routed output");
        check(cudaStreamSynchronize(w.stream), "finish Qwen4 routed FFN");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    if (std::ranges::any_of(output, [](float value) { return !std::isfinite(value); }))
        throw std::runtime_error("non-finite Qwen4 CUDA routed output");
    w.traffic.activation_h2d_bytes += input_bytes;
    w.traffic.routing_h2d_bytes += input_offset;
    w.traffic.output_d2h_bytes += output.size() * sizeof(float);
    w.traffic.projections += 3 * w.top_k;
    w.traffic.routed_layers++;
    return output;
}

std::vector<float> Qwen4CudaExperts::project(const Qwen4Nvfp4Matrix& matrix,
                                             std::span<const float> input) {
    auto& w = *storage_;
    if (uses_resident_weights() ||
        !matrix.rows || matrix.rows > w.width || matrix.rows % row_tile ||
        !matrix.columns || matrix.columns > w.width || matrix.columns % column_tile ||
        matrix.rows * matrix.columns > w.elements || input.size() != matrix.columns ||
        matrix.codes.size() != matrix.rows * matrix.columns / 2 ||
        matrix.scales.size() != matrix.rows * matrix.columns / group_width ||
        !(matrix.divisor > 0) || !std::isfinite(matrix.divisor) ||
        std::ranges::any_of(matrix.scales, [](auto code) { return code > 126; }))
        throw std::runtime_error("invalid Qwen4 CUDA NVFP4 matrix");
    return w.project(matrix.rows, matrix.columns, input, &matrix, nullptr);
}

std::vector<float> Qwen4CudaExperts::project_resident(size_t layer, size_t expert, Qwen4ExpertTerm term,
                                                      std::span<const float> input) {
    auto& w = *storage_;
    const auto projection = static_cast<size_t>(term);
    if (!uses_resident_weights() || layer >= w.layers.size() ||
        expert >= w.layers[layer].size() / 3 || projection >= 3)
        throw std::runtime_error("Qwen4 CUDA expert matrix is not resident on this device");
    const auto& matrix = w.layers[layer][expert * 3 + projection];
    if (input.size() != matrix.columns)
        throw std::runtime_error("invalid Qwen4 CUDA resident NVFP4 input");
    return w.project(matrix.rows, matrix.columns, input, nullptr, &matrix);
}

std::vector<float> Qwen4CudaExperts::Storage::project(
        size_t rows, size_t columns, std::span<const float> activation,
        const Qwen4Nvfp4Matrix* staged, const Matrix* matrix) {
    const DeviceScope current(device);
    std::transform(activation.begin(), activation.end(), input_staging.begin(),
                   [](float value) { return __float2bfloat16_rn(value); });
    const auto matrix_codes = matrix ? resident + matrix->code_offset : codes;
    const auto matrix_scales = matrix ? resident + matrix->scale_offset : scales;
    const auto divisor = matrix ? reinterpret_cast<const float*>(resident + matrix->divisor_offset) : nullptr;
    const size_t activation_bytes = columns * sizeof(__nv_bfloat16);
    std::vector<float> result(rows);
    try {
        if (staged) {
            check(cudaMemcpyAsync(codes, staged->codes.data(), staged->codes.size_bytes(),
                                  cudaMemcpyHostToDevice, stream), "upload Qwen4 expert codes");
            check(cudaMemcpyAsync(scales, staged->scales.data(), staged->scales.size_bytes(),
                                  cudaMemcpyHostToDevice, stream), "upload Qwen4 expert scales");
        }
        check(cudaMemcpyAsync(input, input_staging.data(), activation_bytes,
                              cudaMemcpyHostToDevice, stream), "upload Qwen4 expert input");
        w4a16_projection<<<(rows + warps - 1) / warps, warp_size * warps, 0, stream>>>(
            matrix_codes, matrix_scales, input, output, rows, columns, staged ? staged->divisor : 0.F, divisor);
        check(cudaGetLastError(), "launch Qwen4 CUDA W4A16 projection");
        check(cudaMemcpyAsync(result.data(), output, result.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, stream), "read Qwen4 CUDA expert output");
        check(cudaStreamSynchronize(stream), "finish Qwen4 CUDA W4A16 projection");
    } catch (...) {
        cudaStreamSynchronize(stream);
        throw;
    }
    if (std::ranges::any_of(result, [](float value) { return !std::isfinite(value); }))
        throw std::runtime_error("non-finite Qwen4 CUDA expert output");
    traffic.projections++;
    traffic.activation_h2d_bytes += activation_bytes;
    traffic.output_d2h_bytes += result.size() * sizeof(float);
    if (staged)
        traffic.weight_h2d_bytes += staged->codes.size_bytes() + staged->scales.size_bytes();
    return result;
}

} // namespace sm120
