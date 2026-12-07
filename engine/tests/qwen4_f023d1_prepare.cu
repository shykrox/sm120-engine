#include "../backends/qwen4_qsa_tree_prepare.cuh"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace sm120;

constexpr std::array parents{-1, 0, 1, 0, 3, 2, 4, 5};
constexpr std::array<size_t, 8> depths{0, 1, 2, 1, 2, 3, 3, 4};
constexpr Qwen4QsaTreePrepareShape shape{4, 2, 16, 3, 12, 512};
constexpr size_t nodes = parents.size(), pairs = 4;
constexpr size_t query_width = shape.heads * shape.head_dim;
constexpr size_t kv_width = shape.kv_heads * shape.head_dim;
constexpr size_t index_width = shape.index_heads * shape.index_dim;
constexpr float epsilon = 1.0e-5f, unwritten = -317.0f;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
class DeviceBuffer {
    T* data_ = nullptr;
    size_t size_;

public:
    explicit DeviceBuffer(size_t size) : size_(size) {
        if (size) check(cudaMalloc(&data_, size * sizeof(T)));
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { if (data_) cudaFree(data_); }

    T* data() const { return data_; }

    void upload(std::span<const T> rows) {
        if (rows.size() != size_) throw std::logic_error("unexpected fixture size");
        if (size_) check(cudaMemcpy(data_, rows.data(), rows.size_bytes(), cudaMemcpyHostToDevice));
    }

    std::vector<T> download() const {
        std::vector<T> result(size_);
        if (size_) check(cudaMemcpy(result.data(), data_, size_ * sizeof(T), cudaMemcpyDeviceToHost));
        return result;
    }
};

std::vector<float> fixture(size_t size, size_t salt) {
    std::vector<float> result(size);
    for (size_t i = 0; i < size; ++i)
        result[i] = float(int((i * 43 + i / 11 * 7 + salt * 31) % 161) - 80) / 37.0f;
    return result;
}

float bf16(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
float fp16(float x) { return __half2float(__float2half_rn(x)); }

// Match the reference rounding even when the host compiler supports FMA.
float product(float a, float b) {
    volatile float result = a * b;
    return result;
}

enum class ReferenceRow { attention, pool, index };

std::vector<float> reference(std::span<const float> input, std::span<const float> norm,
                             std::span<const float> frequencies, size_t position, ReferenceRow kind) {
    auto result = std::vector<float>(input.begin(), input.end());
    const float energy = std::inner_product(input.begin(), input.end(), input.begin(), 0.0f,
                                            std::plus<float>{}, product);
    const float inverse = 1.0f / std::sqrt(energy / input.size() + epsilon);
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] *= inverse * (1.0f + norm[i]);
        if (kind == ReferenceRow::attention) result[i] = bf16(result[i]);
    }
    for (size_t i = 0; i < frequencies.size(); ++i) {
        const auto angle = double(product(float(position), frequencies[i]));
        const float cosine = float(std::cos(angle)), sine = float(std::sin(angle));
        const auto first = result[i], second = result[i + frequencies.size()];
        result[i] = product(first, cosine) - product(second, sine);
        result[i + frequencies.size()] = product(second, cosine) + product(first, sine);
    }
    for (auto& value : result) {
        if (kind != ReferenceRow::index) value = bf16(value);
        if (kind != ReferenceRow::attention) value = fp16(value);
    }
    return result;
}

void equal(float actual, float expected, std::string_view tensor, size_t slot, size_t dim) {
    if (std::bit_cast<std::uint32_t>(actual) != std::bit_cast<std::uint32_t>(expected))
        throw std::runtime_error(std::string(tensor) + " differs at slot " + std::to_string(slot) +
                                 ", dimension " + std::to_string(dim));
}

void fixture_test(size_t prefix, bool invalid_sibling = false) {
    std::array<size_t, nodes> positions{};
    for (size_t node = 0; node < nodes; ++node) positions[node] = prefix + depths[node];
    const bool sparse = (positions.back() + 1) / 4 > shape.block_budget;
    const std::array<float, pairs> frequencies{1.0f, 0.207f, 0.011f, 0.0007f};
    const auto q = fixture(nodes * query_width, 1), k = fixture(nodes * kv_width, 2);
    auto v = fixture(nodes * kv_width, 3);
    if (invalid_sibling) v[3 * kv_width] = std::numeric_limits<float>::max();
    const auto g = fixture(nodes * query_width, 4), raw = fixture(nodes * shape.index_dim, 5);
    const auto iq = fixture(sparse ? nodes * index_width : 0, 6);
    const auto prefix_raw = fixture(prefix * shape.index_dim, 7);
    const auto q_norm = fixture(shape.head_dim, 8), k_norm = fixture(shape.head_dim, 9);
    const auto iq_norm = fixture(shape.index_dim, 10), pool_norm = fixture(shape.index_dim, 11);

    DeviceBuffer<float> dq(q.size()), dk(k.size()), dv(v.size()), dg(g.size());
    DeviceBuffer<float> draw(raw.size()), diq(iq.size()), dprefix(prefix_raw.size());
    DeviceBuffer<float> df(pairs), dqn(q_norm.size()), dkn(k_norm.size());
    DeviceBuffer<float> diqn(iq_norm.size()), dpn(pool_norm.size());
    dq.upload(q); dk.upload(k); dv.upload(v); dg.upload(g);
    draw.upload(raw); diq.upload(iq); dprefix.upload(prefix_raw);
    df.upload(frequencies); dqn.upload(q_norm); dkn.upload(k_norm);
    diqn.upload(iq_norm); dpn.upload(pool_norm);

    DeviceBuffer<float> queries(q.size()), index_queries(iq.size()), raw_keys(raw.size());
    DeviceBuffer<__nv_bfloat16> keys(k.size());
    DeviceBuffer<__half> values(v.size()), pools(raw.size());
    DeviceBuffer<int> invalid(nodes);
    index_queries.upload(std::vector(iq.size(), unwritten));
    pools.upload(std::vector(raw.size(), __float2half_rn(unwritten)));
    launch_qwen4_qsa_tree_prepare(nullptr, shape, {df.data(), dqn.data(), dkn.data(), diqn.data(), dpn.data(), pairs, epsilon},
        prefix, parents, positions, {dq.data(), dk.data(), dv.data(), dg.data(), draw.data(), diq.data(), dprefix.data()},
        {queries.data(), keys.data(), values.data(), index_queries.data(), raw_keys.data(), pools.data(), invalid.data()});
    check(cudaStreamSynchronize(nullptr));

    const auto result_q = queries.download(), result_iq = index_queries.download(), result_raw = raw_keys.download();
    const auto result_k = keys.download();
    const auto result_v = values.download(), result_pool = pools.download();
    const auto flags = invalid.download();
    if (dprefix.download() != prefix_raw || dg.download() != g)
        throw std::runtime_error("QSA tree preparation overwrote its prefix or gate input");

    for (size_t node = 0; node < nodes; ++node) {
        const size_t position = positions[node];
        if (flags[node] != int(invalid_sibling && node == 3))
            throw std::runtime_error("QSA tree preparation did not isolate invalid values by sibling");
        for (size_t head = 0; head < shape.heads; ++head) {
            const size_t begin = node * query_width + head * shape.head_dim;
            const auto expected = reference(std::span(q).subspan(begin, shape.head_dim), q_norm,
                                            frequencies, position, ReferenceRow::attention);
            for (size_t dim = 0; dim < expected.size(); ++dim)
                equal(result_q[begin + dim], expected[dim], "query", node, head * shape.head_dim + dim);
        }
        for (size_t head = 0; head < shape.kv_heads; ++head) {
            const size_t begin = node * kv_width + head * shape.head_dim;
            const auto expected = reference(std::span(k).subspan(begin, shape.head_dim), k_norm,
                                            frequencies, position, ReferenceRow::attention);
            for (size_t dim = 0; dim < expected.size(); ++dim) {
                const size_t component = head * shape.head_dim + dim;
                equal(__bfloat162float(result_k[component * nodes + node]), expected[dim], "key", node, component);
                equal(__half2float(result_v[begin + dim]), fp16(v[begin + dim]), "value", node, component);
            }
        }
        if (sparse) {
            for (size_t head = 0; head < shape.index_heads; ++head) {
                const size_t begin = node * index_width + head * shape.index_dim;
                auto expected = std::vector(shape.index_dim, unwritten);
                if ((position + 1) / 4 > shape.block_budget)
                    expected = reference(std::span(iq).subspan(begin, shape.index_dim), iq_norm,
                                         frequencies, position, ReferenceRow::index);
                for (size_t dim = 0; dim < expected.size(); ++dim)
                    equal(result_iq[begin + dim], expected[dim], "index query", node, head * shape.index_dim + dim);
            }
        }
        auto expected_pool = std::vector(shape.index_dim, unwritten);
        if (position % 4 == 3) {
            const size_t block_begin = position - 3;
            std::vector<size_t> ancestry;
            for (int ancestor = int(node); ancestor >= 0; ancestor = parents[ancestor])
                ancestry.push_back(size_t(ancestor));
            std::ranges::reverse(ancestry);
            for (size_t dim = 0; dim < shape.index_dim; ++dim) {
                float sum = 0;
                for (size_t p = block_begin; p <= position; ++p)
                    sum += p < prefix ? prefix_raw[p * shape.index_dim + dim]
                                      : raw[ancestry.at(p - prefix) * shape.index_dim + dim];
                expected_pool[dim] = bf16(sum / 4.0f);
            }
            expected_pool = reference(expected_pool, pool_norm, frequencies, block_begin, ReferenceRow::pool);
        }
        for (size_t dim = 0; dim < shape.index_dim; ++dim) {
            const size_t offset = node * shape.index_dim + dim;
            equal(result_raw[offset], raw[offset], "raw index key", node, dim);
            equal(__half2float(result_pool[offset]), expected_pool[dim], "pool", node, dim);
        }
    }
}

void test_invalid_tree() {
    const std::array bad_parents{-1, 1};
    const std::array<size_t, 2> positions{5, 6};
    try {
        launch_qwen4_qsa_tree_prepare(nullptr, shape, {}, 5, bad_parents, positions, {}, {});
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("QSA preparation accepted an invalid tree");
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 1 && (argc != 2 || std::string_view(argv[1]) != "--host-only"))
        throw std::invalid_argument("expected no arguments or --host-only");
    test_invalid_tree();
    if (argc == 1) {
        for (size_t prefix : {0, 1, 2, 3, 2048, 2049, 2050, 2051, 4096, 8192})
            fixture_test(prefix);
        fixture_test(2049, true);
    }
    std::cout << "QSA tree preparation " << (argc == 1 ? "CPU/CUDA" : "host validation") << " PASS\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
