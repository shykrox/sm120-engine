#include "../resident/dflash2_qwen4_precision.cuh"
#include "basalt/kernels/gqa_attn.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace precision = sm120::resident::dflash2::qwen4_precision;
namespace basalt_kernels = basalt::kernels;

constexpr int rows = 8, heads = 16, kv_heads = 2, head_dim = 128;
constexpr int window = 2048, ring = window + 64, scratch_cells = ring + 64;
constexpr int width = heads * head_dim, ratio = heads / kv_heads;
constexpr int query_elements = rows * width, cache_elements = ring * kv_heads * head_dim;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

template<class T>
std::vector<T> load(const std::filesystem::path& path, size_t count) {
    std::vector<T> values(count);
    std::ifstream input(path, std::ios::binary);
    if (!input.read(reinterpret_cast<char*>(values.data()), count * sizeof(T)) || input.peek() != EOF)
        throw std::runtime_error("unexpected fixture size or unreadable file: " + path.string());
    return values;
}

template<class T>
class DeviceBuffer {
    T* pointer_ = nullptr;
    size_t size_;

public:
    explicit DeviceBuffer(size_t size) : size_(size) {
        check(cudaMalloc(&pointer_, size * sizeof(T)), "allocate device buffer");
    }
    explicit DeviceBuffer(const std::vector<T>& values) : DeviceBuffer(values.size()) {
        check(cudaMemcpy(pointer_, values.data(), size_ * sizeof(T), cudaMemcpyHostToDevice), "upload fixture");
    }
    ~DeviceBuffer() { cudaFree(pointer_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() const { return pointer_; }
    std::vector<T> download() const {
        std::vector<T> values(size_);
        check(cudaMemcpy(values.data(), pointer_, size_ * sizeof(T), cudaMemcpyDeviceToHost), "download attention result");
        return values;
    }
};

float widen_bf16(uint16_t bits) { return std::bit_cast<float>(uint32_t(bits) << 16); }

size_t compare(const char* label, const std::vector<uint16_t>& reference,
               const std::vector<uint16_t>& observed) {
    std::array<size_t, rows> differences{};
    size_t total = 0;
    double squared_error = 0, squared_reference = 0, max_abs = 0;
    for (size_t i = 0; i < reference.size(); ++i) {
        const double expected = widen_bf16(reference[i]), actual = widen_bf16(observed[i]);
        if (!std::isfinite(expected) || !std::isfinite(actual))
            throw std::runtime_error(std::string(label) + " has non-finite output");
        if (reference[i] != observed[i]) {
            ++differences[i / width];
            ++total;
        }
        const double error = actual - expected;
        squared_error += error * error;
        squared_reference += expected * expected;
        max_abs = std::max(max_abs, std::abs(error));
    }
    if (!squared_reference) throw std::runtime_error("unexpected all-zero attention reference");
    std::cout << "{\"comparison\":\"" << label << "\",\"different_bits\":" << total
              << ",\"elements\":" << reference.size() << ",\"relative_l2\":"
              << std::sqrt(squared_error / squared_reference) << ",\"max_abs\":" << max_abs
              << ",\"different_bits_per_row\":[";
    for (int i = 0; i < rows; ++i) std::cout << (i ? "," : "") << differences[i];
    std::cout << "]}\n";
    return total;
}

} // namespace

int main(int argc, char** argv) try {
    const bool check_fixture = argc == 3 && std::string_view(argv[1]) == "--check-fixture";
    if (argc != 2 && !check_fixture) {
        std::cerr << "Usage: " << argv[0] << " [--check-fixture] BASALT_TRACE_DIRECTORY\n";
        return 2;
    }
    const std::filesystem::path path(argv[check_fixture ? 2 : 1]);
    const auto positions = load<int32_t>(path / "draft_pos3.i32", rows * 3);
    const int64_t position = positions.front();
    if (position < 0) throw std::runtime_error("negative draft position");
    for (int i = 0; i < rows * 3; ++i)
        if (positions[i] != position + i / 3)
            throw std::runtime_error("expected consecutive positions on all three RoPE axes");
    const auto query = load<float>(path / "layer0_q_rope.f32", query_elements);
    const auto keys = load<uint16_t>(path / "layer0_ring_k_after.fp16", cache_elements);
    const auto values = load<uint16_t>(path / "layer0_ring_v_after.fp16", cache_elements);
    const auto archived = load<uint16_t>(path / "layer0_attention.bf16", query_elements);
    const int64_t hi = position + rows;
    const int64_t base = std::max<int64_t>(0, position - window + 1);
    const int64_t length = hi - base;
    std::cout << std::setprecision(9) << "{\"position\":" << position << ",\"base\":" << base
              << ",\"hi\":" << hi << ",\"ring\":" << ring << ",\"window\":" << window << ",\"causal\":true}\n";
    if (check_fixture) return 0;

    const DeviceBuffer<float> device_query(query);
    const DeviceBuffer<uint16_t> device_keys(keys), device_values(values);
    const DeviceBuffer<float> scratch(basalt_kernels::gqa_decode_scratch_floats(scratch_cells + rows, rows, heads, head_dim));
    const DeviceBuffer<uint16_t> basalt_output(query_elements), sm120_output(query_elements);
    const DeviceBuffer<float> scores(rows * heads * length);

    basalt_kernels::GqaWindowSeg segment;
    segment.k_cache = device_keys.get();
    segment.v_cache = device_values.get();
    segment.pos0 = position;
    segment.T = rows;
    segment.hi = hi;
    segment.window = window;
    segment.cap = ring;
    segment.causal = true;
    basalt_kernels::gqa_window_attn_segs(device_query.get(), heads, kv_heads, head_dim, &segment, 1,
                                         scratch.get(), scratch_cells, nullptr, nullptr, false, basalt_output.get());
    precision::scores<<<dim3((length + 3) / 4, heads, rows), 128>>>(
        device_query.get(), reinterpret_cast<const __half*>(device_keys.get()), scores.get(),
        head_dim, ratio, base, length, ring, position, window - 1, true);
    check(cudaGetLastError(), "launch SM120 scores");
    precision::attention<<<rows * heads, 256>>>(
        scores.get(), reinterpret_cast<const __half*>(device_values.get()),
        reinterpret_cast<__nv_bfloat16*>(sm120_output.get()), head_dim, kv_heads, ratio, base, length, ring);
    check(cudaGetLastError(), "launch SM120 attention");

    const auto basalt = basalt_output.download();
    if (compare("basalt_replay_vs_archive", archived, basalt))
        throw std::runtime_error("Basalt replay differs from archived BF16 attention");
    compare("sm120_vs_basalt", basalt, sm120_output.download());
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
