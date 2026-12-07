#include "qwen4_dense_cuda.hpp"
#include "../profiling/qwen4_cuda_events.cuh"
#include "../model_formats/qwen4_weights.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef SM120_F020_Q8_TENSOR
#include <mma.h>
#endif

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace sm120 {
namespace {
void check(cudaError_t code, const char* message) {
    if (code != cudaSuccess)
        throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(code));
}

class DeviceScope {
    int previous_;
    int current_;

public:
    explicit DeviceScope(int device) : current_(device) {
        check(cudaGetDevice(&previous_), "query CUDA device");
        if (previous_ != current_)
            check(cudaSetDevice(current_), "select CUDA Q8 device");
    }
    ~DeviceScope() {
        if (previous_ != current_)
            cudaSetDevice(previous_);
    }
};

constexpr int warp_size = 32;
constexpr int warps = 8;

__global__ void q8_rows(const signed char* codes, const __half* scales, const float* input, float* output,
                        size_t rows, size_t columns, size_t code_stride, size_t scale_stride) {
    auto row = size_t(blockIdx.x) * warps + threadIdx.x / warp_size;
    const unsigned lane = threadIdx.x % warp_size;
    if (row >= rows)
        return;

    input += size_t(blockIdx.y) * columns;
    output += size_t(blockIdx.y) * rows;
    codes += row * code_stride;
    scales += row * scale_stride;
    float sum = 0;
    for (size_t column = lane; column < columns; column += warp_size) {
        const float weight = static_cast<float>(codes[column]) * __half2float(scales[column / warp_size]);
        sum = fmaf(weight, input[column], sum);
    }
    for (int offset = warp_size / 2; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!lane)
        output[row] = __bfloat162float(__float2bfloat16_rn(sum));
}

#ifdef SM120_F008_Q8_KERNEL
template<unsigned Columns, unsigned Warps>
__global__ void q8_rows_aligned(const signed char* codes, const __half* scales, const float* input,
                                float* output, size_t rows) {
    constexpr unsigned groups = Columns / warp_size;
    const unsigned row = blockIdx.x * Warps + threadIdx.x / warp_size;
    const unsigned lane = threadIdx.x % warp_size;
    if (row >= rows)
        return;

    input += blockIdx.y * Columns + lane;
    output += blockIdx.y * rows;
    codes += row * Columns + lane;
    scales += row * groups;
    float sum = 0;
    // Unroll independent loads while keeping each lane's FMA chain identical to q8_rows.
    #pragma unroll 4
    for (unsigned group = 0; group < groups; ++group) {
        const unsigned offset = group * warp_size;
        const float weight = static_cast<float>(codes[offset]) * __half2float(scales[group]);
        sum = fmaf(weight, input[offset], sum);
    }
    for (int offset = warp_size / 2; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!lane)
        output[row] = __bfloat162float(__float2bfloat16_rn(sum));
}

template<unsigned Columns, unsigned Warps>
void launch_aligned_q8(const signed char* codes, const __half* scales, const float* input, float* output,
                       size_t rows, size_t tokens, cudaStream_t stream) {
    const dim3 grid((rows + Warps - 1) / Warps, tokens);
    q8_rows_aligned<Columns, Warps><<<grid, warp_size * Warps, 0, stream>>>(codes, scales, input, output, rows);
}
#endif

#if defined(SM120_F008_Q8_KERNEL) && defined(SM120_F011_Q8_GROUP)
constexpr unsigned max_q8_group = 8;
struct Q8GroupEntry {
    const signed char* codes;
    const __half* scales;
    float* output;
    unsigned rows, warps, first_block, block_count;
};
struct Q8Group {
    Q8GroupEntry entries[max_q8_group];
    unsigned count;
};

template<unsigned Columns>
__global__ void q8_rows_grouped(Q8Group group, const float* input) {
    unsigned entry = 0;
    while (entry < group.count && blockIdx.x >= group.entries[entry].first_block + group.entries[entry].block_count)
        ++entry;
    if (entry == group.count) return;
    const auto item = group.entries[entry];
    const unsigned warp = threadIdx.x / warp_size, lane = threadIdx.x % warp_size;
    if (warp >= item.warps) return;
    const unsigned row = (blockIdx.x - item.first_block) * item.warps + warp;
    if (row >= item.rows) return;
    constexpr unsigned groups = Columns / warp_size;
    const auto* codes = item.codes + size_t(row) * Columns + lane;
    const auto* scales = item.scales + size_t(row) * groups;
    float sum = 0;
    #pragma unroll 4
    for (unsigned g = 0; g < groups; ++g) {
        const unsigned offset = g * warp_size;
        const float weight = static_cast<float>(codes[offset]) * __half2float(scales[g]);
        sum = fmaf(weight, input[offset + lane], sum);
    }
    for (int offset = warp_size / 2; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!lane) item.output[row] = __bfloat162float(__float2bfloat16_rn(sum));
}
#endif

void launch_q8(const signed char* codes, const __half* scales, const float* input, float* output,
               size_t rows, size_t columns, size_t code_stride, size_t scale_stride,
               size_t tokens, cudaStream_t stream) {
#ifdef SM120_F008_Q8_KERNEL
    // These input widths have no padding under the constructor's enforced stride contract.
    if (columns == 512)
        return launch_aligned_q8<512, warps>(codes, scales, input, output, rows, tokens, stream);
    if (columns == 2048) {
        // Spread the narrow GDN control and QSA index projections across more SMs.
        if (rows <= 128)
            return launch_aligned_q8<2048, 1>(codes, scales, input, output, rows, tokens, stream);
        if (rows <= 512)
            return launch_aligned_q8<2048, 4>(codes, scales, input, output, rows, tokens, stream);
        return launch_aligned_q8<2048, warps>(codes, scales, input, output, rows, tokens, stream);
    }
    if (columns == 4096)
        return launch_aligned_q8<4096, warps>(codes, scales, input, output, rows, tokens, stream);
#endif
    const dim3 grid((rows + warps - 1) / warps, tokens);
    q8_rows<<<grid, warp_size * warps, 0, stream>>>(codes, scales, input, output, rows, columns,
                                                   code_stride, scale_stride / sizeof(__half));
}

#ifdef SM120_F020_Q8_TENSOR
// One warp computes a 16-token by 16-output tile. Q8 weights are decoded
// into BF16 in shared memory; this additional rounding is experimental.
__global__ void f020_q8_wmma(const signed char* codes, const __half* scales,
                              const float* input, float* output, unsigned rows,
                              unsigned columns, unsigned code_stride, unsigned scale_stride,
                              unsigned tokens) {
    using namespace nvcuda;
    __shared__ __align__(32) __nv_bfloat16 a[256], b[256];
#ifdef SM120_F020_Q8_DUAL
    __shared__ __align__(32) __nv_bfloat16 b_low[256];
#endif
    __shared__ __align__(32) float c[256];
    const unsigned lane=threadIdx.x, row0=blockIdx.x*16, token0=blockIdx.y*16;
    wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::row_major> fb;
    wmma::fragment<wmma::accumulator,16,16,16,float> acc;
    wmma::fill_fragment(acc,0.0f);
    for (unsigned k0=0;k0<columns;k0+=16) {
        for(unsigned j=lane;j<256;j+=32) {
            const unsigned token=token0+j/16, k=k0+j%16;
            a[j]=__float2bfloat16_rn(token<tokens && k<columns ? input[token*columns+k] : 0.0f);
            const unsigned column=k0+j/16, row=row0+j%16;
            const float weight=(row<rows && column<columns) ?
                float(codes[size_t(row)*code_stride+column]) * __half2float(scales[size_t(row)*scale_stride+column/32]) : 0.0f;
            b[j]=__float2bfloat16_rn(weight);
#ifdef SM120_F020_Q8_DUAL
            b_low[j]=__float2bfloat16_rn(weight-__bfloat162float(b[j]));
#endif
        }
        __syncwarp();
        wmma::load_matrix_sync(fa,a,16); wmma::load_matrix_sync(fb,b,16);
        wmma::mma_sync(acc,fa,fb,acc);
#ifdef SM120_F020_Q8_DUAL
        wmma::load_matrix_sync(fb,b_low,16);
        wmma::mma_sync(acc,fa,fb,acc);
#endif
        __syncwarp();
    }
    wmma::store_matrix_sync(c,acc,16,wmma::mem_row_major);
    __syncwarp();
    for(unsigned j=lane;j<256;j+=32) {
        const unsigned token=token0+j/16,row=row0+j%16;
        if(token<tokens && row<rows) output[size_t(token)*rows+row]=__bfloat162float(__float2bfloat16_rn(c[j]));
    }
}
#endif

__global__ void shared_swiglu(float* gate, const float* up, size_t width) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < width) {
        const float sigmoid = 1.0f / (1.0f + expf(-gate[i]));
        gate[i] = __bfloat162float(__float2bfloat16_rn(gate[i] * sigmoid * up[i]));
    }
}
} // namespace

struct Qwen4CudaDense::Storage {
    int device;
    size_t rows, columns, code_stride, scale_stride;
    signed char* codes = nullptr;
    __half* scales = nullptr;
    float *input = nullptr, *output = nullptr;
    float *batch_input = nullptr, *batch_output = nullptr;
    size_t input_capacity = 0, output_capacity = 0;
    cudaStream_t stream = nullptr;
    cudaEvent_t output_ready = nullptr;
    qwen4_profile::CudaEvents events;

    Storage(int device, size_t rows, size_t columns, size_t codes, size_t scales)
        : device(device), rows(rows), columns(columns), code_stride(codes), scale_stride(scales) {}

    ~Storage() {
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess)
            return;
        events.release();
        if (stream)
            cudaStreamSynchronize(stream);
        if (output_ready) cudaEventDestroy(output_ready);
        if (stream)
            cudaStreamDestroy(stream);
        cudaFree(batch_output);
        cudaFree(batch_input);
        cudaFree(output);
        cudaFree(input);
        cudaFree(scales);
        cudaFree(codes);
        cudaSetDevice(previous);
    }
};

Qwen4CudaDense::Qwen4CudaDense(int device, size_t rows, size_t columns, size_t code_stride, size_t scale_stride,
                               std::span<const unsigned char> codes, std::span<const unsigned char> scales)
    : weights_(std::make_unique<Storage>(device, rows, columns, code_stride, scale_stride)) {
    if (!rows || rows > 262144 || !columns || columns > 65536 ||
        code_stride != (columns + 127) / 128 * 128 || scale_stride != code_stride / 16 ||
        codes.size() != rows * code_stride || scales.size() != rows * scale_stride)
        throw std::invalid_argument("invalid Q8 CUDA tensor");
    for (size_t i = 0; i < scales.size(); i += 2)
        if ((scales[i + 1] & 0x7c) == 0x7c)
            throw std::invalid_argument("non-finite Q8 CUDA scale");
    auto& w = *weights_;
    DeviceScope current(device);
    check(cudaMalloc(&w.codes, codes.size_bytes()), "allocate CUDA Q8 codes");
    check(cudaMalloc(&w.scales, scales.size_bytes()), "allocate CUDA Q8 scales");
    check(cudaMalloc(&w.input, columns * sizeof(float)), "allocate CUDA Q8 input");
    check(cudaMalloc(&w.output, rows * sizeof(float)), "allocate CUDA Q8 output");
    check(cudaMemcpy(w.codes, codes.data(), codes.size_bytes(), cudaMemcpyHostToDevice), "upload Q8 codes");
    check(cudaMemcpy(w.scales, scales.data(), scales.size_bytes(), cudaMemcpyHostToDevice), "upload Q8 scales");
    check(cudaStreamSynchronize(nullptr), "complete CUDA Q8 weight upload");
    check(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking), "create CUDA Q8 stream");
    check(cudaEventCreateWithFlags(&w.output_ready, cudaEventDisableTiming), "create Q8 projection event");
    w.events.initialize();
}

Qwen4CudaDense::~Qwen4CudaDense() = default;

#ifdef SM120_F015_LAYER_GRAPH
void Qwen4CudaDense::capture_join(void* root) const {
    auto& w = *weights_;
    DeviceScope device_scope(w.device);
    check(cudaEventRecord(w.output_ready, w.stream), "record F015 capture join");
    check(cudaStreamWaitEvent(static_cast<cudaStream_t>(root), w.output_ready, 0), "join F015 stream");
}
#endif

void Qwen4CudaDense::synchronize() const noexcept {
    const auto& w = *weights_;
    int previous;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(w.device) != cudaSuccess)
        return;
    cudaStreamSynchronize(w.stream);
    cudaSetDevice(previous);
}

void Qwen4CudaDense::wait_for_consumer(Qwen4DeviceActivation consumer) const {
    const auto& w = *weights_;
    if (consumer.device != w.device || !consumer.ready)
        throw std::invalid_argument("Q8 consumer belongs to another device");
    DeviceScope current(w.device);
    check(cudaStreamWaitEvent(w.stream, static_cast<cudaEvent_t>(consumer.ready), 0),
          "wait for Q8 output consumer");
}

std::vector<float> Qwen4CudaDense::forward(std::span<const float> activation) const {
    const auto& w = *weights_;
    if (activation.size() != w.columns)
        throw std::invalid_argument("invalid CUDA Q8 activation width");
    DeviceScope current(w.device);
    std::vector<float> output(w.rows);
    try {
        w.events.start(w.stream);
        check(cudaMemcpyAsync(w.input, activation.data(), activation.size_bytes(), cudaMemcpyHostToDevice,
                              w.stream), "upload CUDA Q8 input");
        launch_q8(w.codes, w.scales, w.input, w.output, w.rows, w.columns, w.code_stride, w.scale_stride,
                  1, w.stream);
        check(cudaGetLastError(), "launch CUDA Q8 projection");
        check(cudaMemcpyAsync(output.data(), w.output, output.size() * sizeof(float), cudaMemcpyDeviceToHost,
                              w.stream), "read CUDA Q8 output");
        w.events.finish(w.stream);
        check(cudaStreamSynchronize(w.stream), "complete CUDA Q8 projection");
        w.events.report("q8", w.device);
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    return output;
}
std::vector<Qwen4DeviceActivation> Qwen4CudaDense::project_device_group(
    std::span<const Qwen4CudaDense* const> matrices, Qwen4DeviceActivation input) {
    if (matrices.empty() || !matrices.front() || !input.data || !input.ready)
        throw std::invalid_argument("invalid Q8 device projection group");
    const auto& first = *matrices.front()->weights_;
    for (const auto* matrix : matrices)
        if (!matrix || matrix->weights_->device != input.device || matrix->weights_->columns != input.size)
            throw std::invalid_argument("Q8 device activation belongs to another device or has wrong width");
    DeviceScope current(input.device);
    check(cudaStreamWaitEvent(first.stream, static_cast<cudaEvent_t>(input.ready), 0), "wait for Q8 device input");
    std::vector<Qwen4DeviceActivation> result;
    result.reserve(matrices.size());
    try {
#if defined(SM120_F008_Q8_KERNEL) && defined(SM120_F011_Q8_GROUP)
        bool distinct = true;
        for (size_t i = 0; i < matrices.size(); ++i)
            for (size_t j = 0; j < i; ++j)
                distinct &= matrices[i] != matrices[j];
        bool bounded = true;
        bool disjoint_input = true;
        for (const auto* matrix : matrices)
            bounded &= matrix->weights_->rows <= (1u << 24);
        if (bounded) {
            const auto begin = reinterpret_cast<uintptr_t>(input.data);
            for (const auto* matrix : matrices) {
                const auto out = reinterpret_cast<uintptr_t>(matrix->weights_->output);
                const auto bytes = matrix->weights_->rows * sizeof(float);
                const auto input_bytes = input.size * sizeof(float);
                // Difference comparisons avoid overflowing pointer end addresses.
                disjoint_input &= out <= begin ? begin - out >= bytes : out - begin >= input_bytes;
            }
        }
        if (!disjoint_input)
            throw std::invalid_argument("Q8 group input aliases a projection output");
        if (distinct && bounded && disjoint_input && matrices.size() > 1 && matrices.size() <= max_q8_group &&
            (input.size == 512 || input.size == 2048 || input.size == 4096)) {
            Q8Group group{};
            unsigned blocks = 0;
            for (const auto* matrix : matrices) {
                const auto& w = *matrix->weights_;
                const unsigned group_warps = w.columns == 2048 && w.rows <= 128 ? 1 :
                                             w.columns == 2048 && w.rows <= 512 ? 4 : warps;
                const unsigned count = (w.rows + group_warps - 1) / group_warps;
                group.entries[group.count++] = {w.codes, w.scales, w.output, unsigned(w.rows),
                                                group_warps, blocks, count};
                blocks += count;
            }
            if (input.size == 512) q8_rows_grouped<512><<<blocks, warp_size * warps, 0, first.stream>>>(group, input.data);
            else if (input.size == 2048) q8_rows_grouped<2048><<<blocks, warp_size * warps, 0, first.stream>>>(group, input.data);
            else q8_rows_grouped<4096><<<blocks, warp_size * warps, 0, first.stream>>>(group, input.data);
            check(cudaGetLastError(), "launch fused Q8 projection group");
            for (const auto* matrix : matrices) {
                const auto& w = *matrix->weights_;
                check(cudaEventRecord(w.output_ready, first.stream), "publish Q8 device output");
                result.push_back({w.output, w.rows, w.device, w.output_ready});
            }
            return result;
        }
#endif
        for (const auto* matrix : matrices) {
            const auto& w = *matrix->weights_;
            launch_q8(w.codes, w.scales, input.data, w.output, w.rows, w.columns, w.code_stride, w.scale_stride,
                      1, first.stream);
            check(cudaGetLastError(), "launch Q8 device projection");
            check(cudaEventRecord(w.output_ready, first.stream), "publish Q8 device output");
            result.push_back({w.output, w.rows, w.device, w.output_ready});
        }
    } catch (...) {
        cudaStreamSynchronize(first.stream);
        throw;
    }
    return result;
}

#ifdef SM120_F020_Q8_TENSOR
std::vector<Qwen4DeviceActivation> Qwen4CudaDense::project_tensor_group(
    std::span<const Qwen4CudaDense* const> matrices, Qwen4DeviceActivation input, size_t tokens) {
    if (matrices.empty() || !tokens || tokens>64 || !input.data || !input.ready)
        throw std::invalid_argument("invalid F020 projection batch");
    auto& first=*matrices.front()->weights_;
    if(input.device!=first.device || input.size!=tokens*first.columns)
        throw std::invalid_argument("invalid F020 input geometry");
    const DeviceScope current(first.device);
    for(const auto* matrix:matrices) {
        auto& w=*matrix->weights_;
        if(w.device!=first.device || w.columns!=first.columns) throw std::invalid_argument("invalid F020 weights");
        const size_t count=tokens*w.rows;
        if(w.output_capacity<count) {
            float* replacement=nullptr;
            check(cudaMalloc(&replacement,count*sizeof(float)),"allocate F020 projection output");
            if(w.batch_output) check(cudaFree(w.batch_output),"release F020 projection output");
            w.batch_output=replacement;w.output_capacity=count;
        }
    }
    std::vector<Qwen4DeviceActivation> result;
    result.reserve(matrices.size());
    try {
        check(cudaStreamWaitEvent(first.stream,static_cast<cudaEvent_t>(input.ready),0),"wait for F020 activation batch");
        for(const auto* matrix:matrices) {
            auto& w=*matrix->weights_;
            f020_q8_wmma<<<dim3((w.rows+15)/16,(tokens+15)/16),32,0,first.stream>>>(
                w.codes,w.scales,input.data,w.batch_output,w.rows,w.columns,w.code_stride,w.scale_stride/sizeof(__half),tokens);
            check(cudaGetLastError(),"launch F020 Q8 Tensor Core GEMM");
            check(cudaEventRecord(w.output_ready,first.stream),"publish F020 Q8 output");
            result.push_back({w.batch_output,w.rows*tokens,w.device,w.output_ready});
        }
    } catch(...) {cudaStreamSynchronize(first.stream);throw;}
    return result;
}
#endif

std::vector<std::vector<float>> Qwen4CudaDense::read_device_group(
    std::span<const Qwen4DeviceActivation> outputs) {
    if (outputs.empty())
        return {};
    const int device = outputs.front().device;
    for (const auto& output : outputs)
        if (!output.data || !output.ready || output.device != device || device < 0)
            throw std::invalid_argument("invalid Q8 device output group");
    DeviceScope current(device);
    std::vector<std::vector<float>> result;
    result.reserve(outputs.size());
    try {
        for (const auto& output : outputs)
            check(cudaStreamWaitEvent(nullptr, static_cast<cudaEvent_t>(output.ready), 0),
                  "wait for Q8 device output");
        for (const auto& output : outputs) {
            result.emplace_back(output.size);
            check(cudaMemcpyAsync(result.back().data(), output.data, output.size * sizeof(float),
                                  cudaMemcpyDeviceToHost, nullptr), "read Q8 device output");
        }
        check(cudaStreamSynchronize(nullptr), "complete Q8 device group read");
    } catch (...) {
        cudaStreamSynchronize(nullptr);
        throw;
    }
    return result;
}

std::vector<std::vector<float>> Qwen4CudaDense::forward_group(
    std::span<const Qwen4CudaDense* const> matrices, std::span<const float> activation, size_t tokens) {
    if (matrices.empty())
        return {};
    auto& first = *matrices.front()->weights_;
    if (!tokens || tokens > 64 || activation.size() != first.columns * tokens)
        throw std::invalid_argument("invalid Qwen4 Q8 activation batch");
    std::vector<std::vector<float>> result;
    result.reserve(matrices.size());
    for (const auto* matrix : matrices) {
        const auto& w = *matrix->weights_;
        if (w.device != first.device || w.columns != first.columns)
            throw std::invalid_argument("incompatible Qwen4 Q8 projection group");
        result.emplace_back(w.rows * tokens);
    }
    const DeviceScope current(first.device);
    const auto reserve = [](float*& buffer, size_t& capacity, size_t count) {
        if (capacity >= count)
            return;
        float* replacement = nullptr;
        check(cudaMalloc(&replacement, count * sizeof(float)), "allocate CUDA Q8 batch");
        if (buffer)
            cudaFree(buffer);
        buffer = replacement;
        capacity = count;
    };
    float* input = first.input;
    if (tokens > 1) {
        reserve(first.batch_input, first.input_capacity, activation.size());
        input = first.batch_input;
        for (const auto* matrix : matrices) {
            auto& w = *matrix->weights_;
            reserve(w.batch_output, w.output_capacity, w.rows * tokens);
        }
    }
    try {
        check(cudaMemcpyAsync(input, activation.data(), activation.size_bytes(), cudaMemcpyHostToDevice,
                              first.stream), "upload grouped CUDA Q8 input");
        for (const auto* matrix : matrices) {
            const auto& w = *matrix->weights_;
            launch_q8(w.codes, w.scales, input, tokens == 1 ? w.output : w.batch_output, w.rows, w.columns,
                      w.code_stride, w.scale_stride, tokens, first.stream);
            check(cudaGetLastError(), "launch grouped CUDA Q8 projection");
        }
        for (size_t i = 0; i < matrices.size(); ++i) {
            const auto& w = *matrices[i]->weights_;
            check(cudaMemcpyAsync(result[i].data(), tokens == 1 ? w.output : w.batch_output,
                                  result[i].size() * sizeof(float), cudaMemcpyDeviceToHost, first.stream),
                  "read grouped CUDA Q8 output");
        }
        check(cudaStreamSynchronize(first.stream), "complete grouped CUDA Q8 projection");
    } catch (...) {
        cudaStreamSynchronize(first.stream);
        throw;
    }
    return result;
}

struct Qwen4CudaQsaProjections::Storage {
    // Keep the projection order expected by Qwen4CudaQsaCache.
    enum Projection : size_t { query, key, value, gate, index_key, index_query, count };
    static constexpr std::array sharded{query, gate};

    int owner, peer;
    size_t hidden, query_rows, owner_rows;
    std::array<std::unique_ptr<Qwen4CudaDense>, count> local;
    std::array<std::unique_ptr<Qwen4CudaDense>, sharded.size()> remote;
    float* gathered = nullptr;

    Storage(int owner, size_t hidden, size_t heads, size_t head_dim)
        : owner(owner), peer(owner ^ 1), hidden(hidden), query_rows(heads * head_dim),
          owner_rows(heads / 2 * head_dim) {
        if ((owner != 0 && owner != 1) || heads < 2)
            throw std::invalid_argument("QSA TP2 requires owner 0 or 1 and at least two query heads");
    }

    void synchronize() const noexcept {
        if (local[query])
            local[query]->synchronize();
        if (remote[0])
            remote[0]->synchronize();
    }

    ~Storage() {
        synchronize();
        if (!gathered)
            return;
        int previous;
        if (cudaGetDevice(&previous) == cudaSuccess && cudaSetDevice(owner) == cudaSuccess) {
            cudaFree(gathered);
            cudaSetDevice(previous);
        }
    }
};

Qwen4CudaQsaProjections::Qwen4CudaQsaProjections(
    Qwen4Weights& pack, size_t layer, int owner, size_t hidden, size_t heads, size_t head_dim,
    size_t kv_width, size_t index_heads, size_t index_dim)
    : weights_(std::make_unique<Storage>(owner, hidden, heads, head_dim)) {
    auto& w = *weights_;
    for (const int device : {w.owner, w.peer}) {
        const DeviceScope current(device);
        int access = 0;
        const int other = device ^ 1;
        check(cudaDeviceCanAccessPeer(&access, device, other), "query QSA TP2 peer access");
        if (!access)
            throw std::runtime_error("QSA TP2 requires bidirectional GPU P2P");
        const auto status = cudaDeviceEnablePeerAccess(other, 0);
        if (status == cudaErrorPeerAccessAlreadyEnabled)
            cudaGetLastError();
        else
            check(status, "enable QSA TP2 peer access");
    }

    const std::string base = "text/layers/" + std::to_string(layer) + "/attention/";
    constexpr std::array names{"query", "key", "value", "gate", "indexer_key", "indexer_query"};
    const std::array rows{w.query_rows, kv_width, kv_width, w.query_rows, index_dim, index_heads * index_dim};
    for (size_t i = 0; i < names.size(); ++i) {
        const auto weights = pack.packed_q8_rows(base + names[i], rows[i], hidden);
        const auto create = [&](int device, size_t first, size_t count) {
            return std::make_unique<Qwen4CudaDense>(
                device, count, hidden, weights.code_stride, weights.scale_stride,
                std::span(weights.codes).subspan(first * weights.code_stride, count * weights.code_stride),
                std::span(weights.scales).subspan(first * weights.scale_stride, count * weights.scale_stride));
        };
        if (i == Storage::query || i == Storage::gate) {
            const size_t shard_index = i == Storage::query ? 0 : 1;
            w.local[i] = create(w.owner, 0, w.owner_rows);
            w.remote[shard_index] = create(w.peer, w.owner_rows, w.query_rows - w.owner_rows);
        } else {
            w.local[i] = create(w.owner, 0, rows[i]);
        }
    }
    const DeviceScope current(w.owner);
    check(cudaMalloc(&w.gathered, Storage::sharded.size() * w.query_rows * sizeof(float)),
          "allocate QSA TP2 gathered projections");
    const auto& local = *w.local[Storage::query]->weights_;
    check(cudaEventRecord(local.output_ready, local.stream), "initialize QSA TP2 owner event");
}

Qwen4CudaQsaProjections::~Qwen4CudaQsaProjections() = default;

int Qwen4CudaQsaProjections::device() const noexcept {
    return weights_->owner;
}

void Qwen4CudaQsaProjections::synchronize() const noexcept {
    weights_->synchronize();
}

void Qwen4CudaQsaProjections::wait_for_consumer(Qwen4DeviceActivation consumer) const {
    weights_->local[Storage::query]->wait_for_consumer(consumer);
}

std::vector<Qwen4DeviceActivation> Qwen4CudaQsaProjections::project_device(
    Qwen4DeviceActivation input, bool index_query) const {
    const auto& w = *weights_;
    if (input.device != w.owner || input.size != w.hidden || !input.data || !input.ready)
        throw std::invalid_argument("invalid QSA TP2 device activation");
    const auto& local = *w.local[Storage::query]->weights_;
    const auto& remote = *w.remote[0]->weights_;
    const size_t count = index_query ? Storage::count : Storage::index_query;
    std::vector<Qwen4DeviceActivation> output(count);
    const auto launch = [](const Qwen4CudaDense::Storage& shard, const float* activation, float* result,
                           cudaStream_t stream) {
        launch_q8(shard.codes, shard.scales, activation, result, shard.rows, shard.columns,
                  shard.code_stride, shard.scale_stride, 1, stream);
        check(cudaGetLastError(), "launch QSA TP2 Q8 projection");
    };
    try {
        {
            qwen4_profile::Scope phase("qsa-tp2-peer-submit");
            const DeviceScope current(w.peer);
            // The latest owner event covers its reads from the preceding peer output.
            check(cudaStreamWaitEvent(remote.stream, local.output_ready, 0), "protect QSA TP2 peer output");
            check(cudaStreamWaitEvent(remote.stream, static_cast<cudaEvent_t>(input.ready), 0),
                  "wait for QSA TP2 peer input");
            {
                qwen4_profile::Scope copy("qsa-tp2-input-copy-submit");
                check(cudaMemcpyPeerAsync(remote.input, w.peer, input.data, w.owner,
                                          input.size * sizeof(float), remote.stream),
                      "copy QSA TP2 peer input");
            }
            for (const auto& shard : w.remote)
                launch(*shard->weights_, remote.input, shard->weights_->output, remote.stream);
            check(cudaEventRecord(remote.output_ready, remote.stream), "publish QSA TP2 peer halves");
        }
        {
            qwen4_profile::Scope phase("qsa-tp2-owner-submit");
            const DeviceScope current(w.owner);
            check(cudaStreamWaitEvent(local.stream, static_cast<cudaEvent_t>(input.ready), 0),
                  "wait for QSA TP2 owner input");
            for (size_t i = 0; i < count; ++i) {
                const auto& shard = *w.local[i]->weights_;
                float* result = shard.output;
                size_t rows = shard.rows;
                if (i == Storage::query || i == Storage::gate) {
                    result = w.gathered + (i == Storage::gate ? w.query_rows : 0);
                    rows = w.query_rows;
                }
                launch(shard, input.data, result, local.stream);
                output[i] = {result, rows, w.owner, local.output_ready};
            }
            {
                qwen4_profile::Scope copy("qsa-tp2-gather-submit");
                check(cudaStreamWaitEvent(local.stream, remote.output_ready, 0), "wait for QSA TP2 peer halves");
                for (size_t i = 0; i < w.remote.size(); ++i) {
                    const auto& source = *w.remote[i]->weights_;
                    float* destination = w.gathered + i * w.query_rows + w.owner_rows;
                    check(cudaMemcpyPeerAsync(destination, w.owner, source.output, w.peer,
                                              source.rows * sizeof(float), local.stream),
                          "gather QSA TP2 peer rows");
                }
            }
            check(cudaEventRecord(local.output_ready, local.stream), "publish QSA TP2 projections");
        }
    } catch (...) {
        w.synchronize();
        throw;
    }
    return output;
}

std::vector<std::vector<float>> Qwen4CudaQsaProjections::forward(
    std::span<const float> input, size_t tokens, bool index_query) const {
    const auto& w = *weights_;
    std::array<const Qwen4CudaDense*, Storage::count> local;
    std::ranges::transform(w.local, local.begin(), [](const auto& matrix) { return matrix.get(); });
    const std::array<const Qwen4CudaDense*, Storage::sharded.size()> remote{w.remote[0].get(), w.remote[1].get()};
    auto output = Qwen4CudaDense::forward_group(
        std::span(local).first(index_query ? Storage::count : Storage::index_query), input, tokens);
    const auto peer = Qwen4CudaDense::forward_group(remote, input, tokens);
    const size_t peer_rows = w.query_rows - w.owner_rows;
    for (size_t i = 0; i < peer.size(); ++i) {
        auto& heads = output[Storage::sharded[i]];
        std::vector<float> gathered;
        gathered.reserve(tokens * w.query_rows);
        // The grouped kernel emits token-major rows on each rank.
        for (size_t token = 0; token < tokens; ++token) {
            const auto first = std::span(heads).subspan(token * w.owner_rows, w.owner_rows);
            const auto last = std::span(peer[i]).subspan(token * peer_rows, peer_rows);
            gathered.insert(gathered.end(), first.begin(), first.end());
            gathered.insert(gathered.end(), last.begin(), last.end());
        }
        heads = std::move(gathered);
    }
    return output;
}

struct Qwen4CudaShared::Storage {
    std::unique_ptr<Qwen4CudaDense> gate, up, down;

    Storage(Qwen4Weights& pack, size_t layer, int device) {
        const auto hidden = pack.hidden_size();
        const auto width = pack.configuration().at("shared_expert_intermediate_size").integer();
        const auto prefix = "text/layers/" + std::to_string(layer) + "/moe/shared/";
        const auto load = [&](const char* name, size_t rows, size_t columns) {
            const auto view = pack.packed_q8_rows(prefix + name, rows, columns);
            return std::make_unique<Qwen4CudaDense>(device, rows, columns, view.code_stride,
                                                   view.scale_stride, view.codes, view.scales);
        };
        gate = load("gate", width, hidden);
        up = load("up", width, hidden);
        down = load("down", hidden, width);
    }
};

Qwen4CudaShared::Qwen4CudaShared(Qwen4Weights& pack, size_t layer, int device)
    : weights_(std::make_unique<Storage>(pack, layer, device)) {}

Qwen4CudaShared::~Qwen4CudaShared() = default;

bool Qwen4CudaShared::matches(int device, size_t hidden) const noexcept {
    const auto& g = *weights_->gate->weights_;
    return g.device == device && g.columns == hidden;
}

const float* Qwen4CudaShared::enqueue(const float* device_input, void* stream_handle) const {
    const auto& g = *weights_->gate->weights_;
    const auto& u = *weights_->up->weights_;
    const auto& d = *weights_->down->weights_;
    const auto stream = static_cast<cudaStream_t>(stream_handle);
    const auto launch = [&](const auto& weight, const float* input) {
        launch_q8(weight.codes, weight.scales, input, weight.output, weight.rows, weight.columns,
                  weight.code_stride, weight.scale_stride, 1, stream);
        check(cudaGetLastError(), "launch CUDA Q8 shared projection");
    };
    launch(g, device_input);
    launch(u, device_input);
    shared_swiglu<<<(g.rows + 255) / 256, 256, 0, stream>>>(g.output, u.output, g.rows);
    check(cudaGetLastError(), "launch CUDA shared expert activation");
    launch(d, g.output);
    return d.output;
}

std::vector<float> Qwen4CudaShared::forward(std::span<const float> activation) const {
    const auto& g = *weights_->gate->weights_;
    const auto& d = *weights_->down->weights_;
    if (activation.size() != g.columns)
        throw std::invalid_argument("invalid Qwen4 CUDA shared expert input");
    DeviceScope current(g.device);
    std::vector<float> result(d.rows);
    const auto stream = g.stream;
    try {
        check(cudaMemcpyAsync(g.input, activation.data(), activation.size_bytes(), cudaMemcpyHostToDevice, stream),
              "upload CUDA shared expert input");
        enqueue(g.input, stream);
        check(cudaMemcpyAsync(result.data(), d.output, result.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
              "read CUDA shared expert output");
        check(cudaStreamSynchronize(stream), "complete CUDA shared expert");
    } catch (...) {
        cudaStreamSynchronize(stream);
        throw;
    }
    return result;
}
} // namespace sm120
