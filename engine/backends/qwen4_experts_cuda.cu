#include "qwen4_experts_cuda.hpp"
#include "nvfp4_pack.cuh"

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

__global__ void w4a16_projection(const unsigned char* codes, const unsigned char* scales,
                                 const __nv_bfloat16* input, float* output,
                                 size_t rows, size_t columns, float divisor,
                                 const float* resident_divisor) {
    const unsigned lane = threadIdx.x % warp_size;
    const size_t row = size_t(blockIdx.x) * warps + threadIdx.x / warp_size;
    if (row >= rows)
        return;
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
    if (lane == 0) {
        const float matrix_divisor = resident_divisor ? *resident_divisor : divisor;
        output[row] = __bfloat162float(__float2bfloat16_rn(sum / matrix_divisor));
    }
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

    explicit Storage(int gpu) : device(gpu) {}

    std::vector<float> project(size_t rows, size_t columns, std::span<const float> activation,
                               const Qwen4Nvfp4Matrix* staged, const Matrix* matrix);

    ~Storage() {
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess ||
            (previous != device && cudaSetDevice(device) != cudaSuccess))
            return;
        if (stream)
            cudaStreamDestroy(stream);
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
                                   std::span<const size_t> resident_layers)
    : Qwen4CudaExperts(pack, device, false) {
    if (resident_layers.empty())
        throw std::invalid_argument("Qwen4 expert residency requires at least one layer");
    struct Bank {
        const detail::Json* descriptor;
        size_t offset, bytes, scale_offset, divisor_offset;
    };
    auto& w = *storage_;
    const auto& config = pack.configuration();
    const auto experts = config.at("num_experts").integer();
    w.layers.resize(config.at("num_hidden_layers").integer());
    std::map<const detail::Json*, size_t> bank_indices;
    std::vector<Bank> banks;
    size_t resident_bytes = 0;
    for (const auto layer : resident_layers) {
        const Qwen4Experts source(pack, layer);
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
}

Qwen4CudaExperts::~Qwen4CudaExperts() = default;

const Qwen4CudaExpertTraffic& Qwen4CudaExperts::traffic() const noexcept {
    return storage_->traffic;
}

bool Qwen4CudaExperts::uses_resident_weights() const noexcept {
    return storage_->resident != nullptr;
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
