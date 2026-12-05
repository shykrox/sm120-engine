#include "cuda_projection.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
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
constexpr std::size_t free_reserve = 256 * mib;
constexpr std::size_t upload_chunk = mib;
constexpr unsigned warp_size = 32;
constexpr unsigned warps_per_block = 4;
constexpr int threads_per_block = warp_size * warps_per_block;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

std::size_t weight_budget() {
    const char* env = std::getenv("SM120_CUDA_WEIGHT_MIB");
    if (!env) return 8192 * mib;

    std::string_view value(env);
    std::size_t limit = 0;
    auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), limit);
    if (error != std::errc{} || end != value.data() + value.size() || limit == 0 ||
        limit > std::numeric_limits<std::size_t>::max() / mib)
        throw std::invalid_argument("SM120_CUDA_WEIGHT_MIB must be a positive integer in MiB");
    return limit * mib;
}

class DeviceScope {
    int previous = 0;
    bool changed = false;

public:
    explicit DeviceScope(int device) {
        check(cudaGetDevice(&previous), "cudaGetDevice");
        if (previous != device) {
            check(cudaSetDevice(device), "cudaSetDevice");
            changed = true;
        }
    }

    ~DeviceScope() {
        if (changed) cudaSetDevice(previous);
    }

    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;
};

struct DeviceFree {
    int device = 0;

    void operator()(void* data) const noexcept {
        int previous = 0;
        if (cudaGetDevice(&previous) != cudaSuccess) return;
        if (previous != device && cudaSetDevice(device) != cudaSuccess) return;
        cudaFree(data);
        if (previous != device) cudaSetDevice(previous);
    }
};

using Buffer = std::unique_ptr<void, DeviceFree>;

Buffer allocate(std::size_t bytes, int device) {
    void* data = nullptr;
    check(cudaMalloc(&data, bytes), "cudaMalloc for projection");
    return Buffer(data, DeviceFree{device});
}

bool has_space(std::size_t bytes) {
    if (!bytes) return true;
    std::size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total), "cudaMemGetInfo for projection");
    return free >= free_reserve && bytes <= free - free_reserve;
}

struct Device {
    Buffer input, output;
    std::size_t input_bytes = 0, output_bytes = 0, weight_bytes = 0;
    std::size_t max_blocks = 0;

    std::size_t extra_scratch(std::size_t input_needed, std::size_t output_needed) const {
        return (input_needed > input_bytes ? input_needed : 0) +
               (output_needed > output_bytes ? output_needed : 0);
    }

    void reserve(std::size_t input_needed, std::size_t output_needed, int device) {
        if (input_needed > input_bytes) {
            input = allocate(input_needed, device);
            input_bytes = input_needed;
        }
        if (output_needed > output_bytes) {
            output = allocate(output_needed, device);
            output_bytes = output_needed;
        }
    }
};

struct Weight {
    Buffer data;
    int device;
    const float* original;
    std::size_t rows, elements;
};

__global__ void projection(const float* x, const __nv_bfloat16* w, float* y,
                           std::size_t rows, std::size_t width) {
    const unsigned lane = threadIdx.x % warp_size;
    const std::size_t row = std::size_t(blockIdx.x) * warps_per_block + threadIdx.x / warp_size;
    if (row >= rows) return;

    const auto* weights = w + row * width;
    float sum = 0.0f;
    for (std::size_t i = lane; i < width; i += warp_size)
        sum = fmaf(__bfloat162float(weights[i]), x[i], sum);
    for (unsigned offset = warp_size / 2; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!lane) y[row] = sum;
}

class ProjectionCache {
    const std::size_t budget = weight_budget();
    std::array<Device, 2> devices;
    const int device_limit;
    std::unordered_map<const Vector*, Weight> weights;
    int next_device = 0;

    static void upload(const Vector& w, void* buffer) {
        std::vector<__nv_bfloat16> chunk(std::min(w.size(), upload_chunk));
        auto* destination = static_cast<__nv_bfloat16*>(buffer);
        for (std::size_t offset = 0; offset < w.size(); offset += chunk.size()) {
            const auto count = std::min(w.size() - offset, chunk.size());
            for (std::size_t i = 0; i < count; ++i)
                chunk[i] = __float2bfloat16_rn(w[offset + i]);
            check(cudaMemcpy(destination + offset, chunk.data(), count * sizeof(chunk[0]),
                             cudaMemcpyHostToDevice), "upload BF16 projection weights");
        }
    }

    const Weight& get_weight(const Vector& w, std::size_t rows, std::size_t input_bytes,
                             std::size_t output_bytes) {
        if (auto found = weights.find(&w); found != weights.end()) {
            const Weight& weight = found->second;
            if (weight.original != w.data() || weight.rows != rows || weight.elements != w.size())
                throw std::invalid_argument("CUDA projection weight changed within the session");
            return weight;
        }

        const std::size_t bytes = w.size() * sizeof(__nv_bfloat16);
        if (bytes > budget)
            throw std::runtime_error("A CUDA projection matrix exceeds SM120_CUDA_WEIGHT_MIB");
        for (int id = next_device; id < device_limit; ++id) {
            Device& device = devices[id];
            if (bytes > budget - device.weight_bytes) continue;

            DeviceScope context(id);
            const auto scratch = device.extra_scratch(input_bytes, output_bytes);
            if (scratch > std::numeric_limits<std::size_t>::max() - bytes ||
                !has_space(bytes + scratch)) continue;

            auto data = allocate(bytes, id);
            upload(w, data.get());
            device.reserve(input_bytes, output_bytes, id);
            const auto entry = weights.emplace(&w, Weight{std::move(data), id, w.data(), rows, w.size()});
            device.weight_bytes += bytes;
            next_device = id;
            return entry.first->second;
        }
        throw std::runtime_error("CUDA projection cache exhausted its per-device weight budget or free VRAM");
    }

public:
    explicit ProjectionCache(int limit) : device_limit(limit) {
        if (device_limit < 1 || device_limit > static_cast<int>(devices.size()))
            throw std::invalid_argument("CUDA projection supports at most two devices");
        int count = 0;
        check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
        if (count < device_limit)
            throw std::runtime_error("CUDA projection requires " + std::to_string(device_limit) +
                                     " visible SM120 device(s)");
        for (int id = 0; id < device_limit; ++id) {
            cudaDeviceProp properties{};
            check(cudaGetDeviceProperties(&properties, id), "cudaGetDeviceProperties");
            if (properties.major != 12 || properties.minor != 0 ||
                properties.warpSize != warp_size || properties.maxThreadsPerBlock < threads_per_block)
                throw std::runtime_error("CUDA projection requires compute capability 12.0 and 128-thread blocks");
            devices[id].max_blocks = properties.maxGridSize[0];
            DeviceScope context(id);
            if (!has_space(1))
                throw std::runtime_error("CUDA projection requires at least 256 MiB free on each visible SM120 device");
        }
    }

    Vector run(const Vector& x, const Vector& w, std::size_t rows) {
        Vector y(rows);
        const std::size_t input_bytes = x.size() * sizeof(float);
        const std::size_t output_bytes = y.size() * sizeof(float);
        const auto& weight = get_weight(w, rows, input_bytes, output_bytes);
        auto& device = devices[weight.device];
        const std::size_t blocks = 1 + (rows - 1) / warps_per_block;
        if (blocks > device.max_blocks)
            throw std::runtime_error("CUDA projection exceeds the device grid limit");

        DeviceScope context(weight.device);
        if (!has_space(device.extra_scratch(input_bytes, output_bytes)))
            throw std::runtime_error("CUDA projection has insufficient free VRAM for activations");
        device.reserve(input_bytes, output_bytes, weight.device);
        auto* input = static_cast<float*>(device.input.get());
        auto* output = static_cast<float*>(device.output.get());
        check(cudaMemcpy(input, x.data(), input_bytes, cudaMemcpyHostToDevice), "upload projection activation");
        projection<<<static_cast<unsigned>(blocks), threads_per_block>>>(
            input, static_cast<const __nv_bfloat16*>(weight.data.get()), output, rows, x.size());
        check(cudaGetLastError(), "launch projection kernel");
        check(cudaMemcpy(y.data(), output, output_bytes, cudaMemcpyDeviceToHost), "download projection activation");
        return y;
    }
};

std::mutex session_lock;
std::unique_ptr<ProjectionCache> session;

}

void cuda_select(bool enabled, int devices) {
    const std::lock_guard lock(session_lock);
    if (enabled) {
        if (session) throw std::logic_error("CUDA projection session is already active");
        session = std::make_unique<ProjectionCache>(devices);
    } else {
        session.reset();
    }
}

Vector cuda_linear(const Vector& x, const Vector& w, std::size_t rows) {
    if ((rows == 0 && !w.empty()) || (rows && (w.size() % rows || w.size() / rows != x.size())))
        throw std::invalid_argument("Invalid CUDA projection shape");
    if (rows == 0 || x.empty()) return Vector(rows);

    const std::lock_guard lock(session_lock);
    if (!session) throw std::logic_error("CUDA projection session is inactive");
    return session->run(x, w, rows);
}

}
