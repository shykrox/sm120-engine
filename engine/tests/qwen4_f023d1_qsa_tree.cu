#include "../backends/qwen4_qsa_tree_attention.cuh"
#include "../backends/qwen4_qsa_cuda.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using sm120::Qwen4QsaTreeBuffers;
using sm120::Qwen4QsaTreeShape;

constexpr int root[]{-1};
constexpr int branches[]{-1, 0, 0, 1, 2, 3, 4, 0};
constexpr int chain[]{-1, 0, 1, 2, 3, 4, 5, 6};

void require(bool condition, std::string_view message) {
    if (!condition)
        throw std::runtime_error(std::string(message));
}

template<class Fn>
void expect_invalid(Fn call) {
    try { call(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid QSA tree attention input was accepted");
}

void test_host() {
    using namespace sm120::qwen4_qsa_tree_attention_detail;
    constexpr Qwen4QsaTreeShape shape{6, 9, 4, 2, 8, 4, 1, 3};
    const auto plan = prepare(shape, branches);
    require(plan.node_count == 8 && plan.max_selected == 7 && plan.max_splits == 3, "invalid batch extents");
    require(plan.rows[0].visible == 7 && plan.rows[0].selected == 7 && !plan.rows[0].sparse,
            "root should use dense attention");
    require(plan.rows[1].visible == 8 && plan.rows[1].selected == 4 && plan.rows[1].sparse,
            "block boundary should switch the child to sparse attention");
    require(plan.rows[5].visible == 10 && plan.rows[5].selected == 6, "invalid sparse tail length");
    require(plan.rows[5].ancestors[0] == 0 && plan.rows[5].ancestors[1] == 1 &&
            plan.rows[5].ancestors[2] == 3 && plan.rows[5].ancestors[3] == 5,
            "tree slots are out of logical order");
    require(plan.rows[6].ancestors[1] == 2 && plan.rows[6].ancestors[2] == 4 &&
            plan.rows[6].ancestors[3] == 6, "sibling path resolved to the wrong slots");
    const unsigned selected[]{1};
    const auto& row = plan.rows[5];
    require(logical_token(shape, row, selected, 0) == 4 &&
            logical_token(shape, row, selected, 2) == 6 &&
            logical_token(shape, row, selected, 4) == 8 &&
            logical_token(shape, row, selected, 5) == 9, "sparse block and dense tail were reordered");
    const unsigned future[]{2};
    require(logical_token(shape, row, future, 0) == row.visible, "incomplete block should be invalid");

    auto unordered_shape = shape;
    unordered_shape.block_budget = 2;
    const auto unordered_plan = prepare(unordered_shape, chain);
    const auto& unordered_row = unordered_plan.rows[7];
    const unsigned unordered[]{2, 0};
    const unsigned duplicate[]{1, 1};
    require(logical_token(unordered_shape, unordered_row, unordered, 4) == unordered_row.visible &&
            logical_token(unordered_shape, unordered_row, duplicate, 4) == unordered_row.visible,
            "unordered or duplicate sparse blocks should be invalid");

    const auto zero = prepare({0, 0, 1, 1, 1, 4, 1, 32}, root);
    require(zero.rows[0].visible == 1 && zero.rows[0].ancestors[0] == 0, "empty-prefix root is missing itself");
    const auto deep = prepare({8189, 8189, 16, 8, 128, 4, 1024, 128}, chain);
    require(deep.rows[7].visible == 8197 && deep.rows[7].selected == 4097 && deep.rows[7].ancestors[7] == 7,
            "long sparse path lost its tail or deepest node");
    require(sm120::qwen4_qsa_tree_scratch_floats(shape, branches) == 8 * 4 * (7 + 3 * (8 + 2)),
            "unexpected scratch extent");

    constexpr int wrong_root[]{0};
    constexpr int wrong_parent[]{-1, 0, 2};
    constexpr int many[]{-1, 0, 0, 0, 0, 0, 0, 0, 0};
    expect_invalid([&] { (void)prepare(shape, {}); });
    expect_invalid([&] { (void)prepare(shape, wrong_root); });
    expect_invalid([&] { (void)prepare(shape, wrong_parent); });
    expect_invalid([&] { (void)prepare(shape, many); });
    auto bad = shape;
    bad.prefix_capacity = shape.prefix_size - 1;
    expect_invalid([&] { (void)prepare(bad, branches); });
    bad = shape;
    bad.kv_heads = 3;
    expect_invalid([&] { (void)prepare(bad, branches); });
    bad = shape;
    bad.block_size = 8;
    expect_invalid([&] { (void)prepare(bad, branches); });
    bad = shape;
    bad.split_width = 0;
    expect_invalid([&] { (void)prepare(bad, branches); });
    bad = shape;
    bad.prefix_size = bad.prefix_capacity = 512;
    bad.block_budget = 256;
    bad.split_width = 1;
    expect_invalid([&] { (void)prepare(bad, branches); });
    expect_invalid([&] { sm120::launch_qwen4_qsa_tree_attention(nullptr, shape, branches, {}); });
}

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

template<class T>
class Device {
    T* pointer_ = nullptr;
    size_t count_;

public:
    explicit Device(size_t count) : count_(count) {
        if (count)
            check(cudaMalloc(&pointer_, count * sizeof(T)));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { if (pointer_) cudaFree(pointer_); }
    T* data() const { return pointer_; }
    void upload(std::span<const T> input) {
        require(input.size() == count_, "device upload size mismatch");
        if (count_)
            check(cudaMemcpy(pointer_, input.data(), input.size_bytes(), cudaMemcpyHostToDevice));
    }
    std::vector<T> download() const {
        std::vector<T> output(count_);
        if (count_)
            check(cudaMemcpy(output.data(), pointer_, count_ * sizeof(T), cudaMemcpyDeviceToHost));
        return output;
    }
};

struct Stream {
    cudaStream_t handle = nullptr;
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { if (handle) cudaStreamDestroy(handle); }
};

float fixture(size_t token, size_t dim, size_t salt) {
    const size_t hash = (token + 1) * (37 + salt * 2) + (dim + 1) * 47 + token * dim * 13 + salt * 37;
    return (static_cast<int>(hash % 149) - 74) / 53.0f;
}

float prepared(size_t token, size_t dim, size_t salt) {
    return __bfloat162float(__float2bfloat16_rn(fixture(token, dim, salt)));
}

void compare_bits(float actual, float expected, size_t node, size_t dim) {
    if (!std::isfinite(expected) || std::bit_cast<uint32_t>(actual) != std::bit_cast<uint32_t>(expected))
        throw std::runtime_error("QSA attention mismatch for node " + std::to_string(node) + ", dimension " +
                                 std::to_string(dim) + ", got " + std::to_string(actual) + ", expected " +
                                 std::to_string(expected));
}

void test_device(Qwen4QsaTreeShape shape, std::span<const int> parents) {
    const size_t nodes = parents.size();
    const size_t query_width = shape.heads * shape.head_dim;
    const size_t kv_width = shape.kv_heads * shape.head_dim;
    const size_t block_stride = shape.block_budget + 2;

    std::vector<float> query(nodes * query_width), key(nodes * kv_width), value(nodes * kv_width);
    for (size_t node = 0; node < nodes; ++node) {
        for (size_t dim = 0; dim < query_width; ++dim)
            query[node * query_width + dim] = prepared(shape.prefix_size + node, dim, 1);
        for (size_t dim = 0; dim < kv_width; ++dim) {
            key[node * kv_width + dim] = prepared(shape.prefix_size + node, dim, 2);
            value[node * kv_width + dim] = fixture(shape.prefix_size + node, dim, 3);
        }
    }

    // Seed all uncommitted slots with a value that would immediately corrupt a prefix read.
    std::vector<__nv_bfloat16> prefix_keys(shape.prefix_capacity * kv_width,
                                         __float2bfloat16_rn(std::numeric_limits<float>::quiet_NaN()));
    std::vector<__half> prefix_values(shape.prefix_capacity * kv_width,
                                     __float2half_rn(std::numeric_limits<float>::quiet_NaN()));
    sm120::Qwen4CudaQsaCache sequential(0, {shape.prefix_size + nodes, shape.heads, shape.kv_heads, shape.head_dim,
                                          1, 1, shape.block_size, shape.block_budget, shape.split_width});
    std::vector<float> prefix_query(query_width), prefix_key(kv_width), prefix_value(kv_width);
    std::vector<float> expected(nodes * query_width);
    std::vector<unsigned> selected_blocks(nodes * block_stride, std::numeric_limits<unsigned>::max());
    std::vector<size_t> selection;
    bool any_sparse = false;

    const auto index_pool = [&](size_t position, size_t token) {
        if ((position + 1) % shape.block_size != 0)
            return std::vector<float>{};
        const size_t bonus = token >= shape.prefix_size && (token - shape.prefix_size) % 2 ? 128 : 0;
        return std::vector{float(1 + ((token + 7) * 19) % 97 + bonus)};
    };
    constexpr float index_query[]{1.0f};
    for (size_t position = 0; position < shape.prefix_size; ++position) {
        for (size_t dim = 0; dim < query_width; ++dim)
            prefix_query[dim] = prepared(position, dim, 1);
        for (size_t dim = 0; dim < kv_width; ++dim) {
            prefix_key[dim] = prepared(position, dim, 2);
            prefix_value[dim] = fixture(position, dim, 3);
            prefix_keys[dim * shape.prefix_capacity + position] = __float2bfloat16_rn(prefix_key[dim]);
            prefix_values[position * kv_width + dim] = __float2half_rn(prefix_value[dim]);
        }
        (void)sequential.attend(position, prefix_query, prefix_key, prefix_value, index_query,
                                index_pool(position, position), nullptr, nullptr);
    }

    // Start from the same committed prefix for every leaf and overwrite only its path.
    // The production sequential CUDA path also gives this test the chosen sparse IDs.
    for (size_t node = 0; node < nodes; ++node) {
        std::vector<size_t> path;
        for (int cursor = static_cast<int>(node); cursor >= 0; cursor = parents[cursor])
            path.push_back(size_t(cursor));
        std::ranges::reverse(path);
        size_t position = shape.prefix_size;
        std::vector<float> result;
        for (const size_t ancestor : path) {
            result = sequential.attend(position, std::span(query).subspan(ancestor * query_width, query_width),
                                       std::span(key).subspan(ancestor * kv_width, kv_width),
                                       std::span(value).subspan(ancestor * kv_width, kv_width), index_query,
                                       index_pool(position, shape.prefix_size + ancestor), &selection, nullptr);
            ++position;
        }
        if (position / shape.block_size > shape.block_budget) {
            any_sparse = true;
            const size_t full = shape.block_budget * shape.block_size;
            require(selection.size() == full + position % shape.block_size, "unexpected sequential sparse size");
            for (size_t block = 0; block < shape.block_budget; ++block) {
                const size_t start = selection[block * shape.block_size];
                require(start % shape.block_size == 0, "sequential sparse block is unaligned");
                selected_blocks[node * block_stride + block] = static_cast<unsigned>(start / shape.block_size);
            }
        }
        std::ranges::copy(result, expected.begin() + node * query_width);
    }

    const size_t scratch_floats = sm120::qwen4_qsa_tree_scratch_floats(shape, parents);
    Device<float> d_query(query.size()), d_key(key.size()), d_value(value.size()), d_output(expected.size());
    Device<float> d_scratch(scratch_floats);
    Device<unsigned> d_selection(any_sparse ? selected_blocks.size() : 0);
    Device<__nv_bfloat16> d_prefix_keys(prefix_keys.size()), d_suffix_keys(nodes * kv_width);
    Device<__half> d_prefix_values(prefix_values.size()), d_suffix_values(nodes * kv_width);
    d_query.upload(query);
    d_key.upload(key);
    d_value.upload(value);
    if (any_sparse)
        d_selection.upload(selected_blocks);
    d_prefix_keys.upload(prefix_keys);
    d_prefix_values.upload(prefix_values);

    Stream stream;
    Qwen4QsaTreeBuffers buffers{
        .prefix_keys = d_prefix_keys.data(), .prefix_values = d_prefix_values.data(),
        .query = d_query.data(), .key = d_key.data(), .value = d_value.data(),
        .selected_blocks = d_selection.data(),
        .suffix_keys = d_suffix_keys.data(), .suffix_values = d_suffix_values.data(),
        .output = d_output.data(), .scratch = d_scratch.data(), .scratch_floats = scratch_floats,
        .selected_block_stride = block_stride,
    };
    auto insufficient = buffers;
    --insufficient.scratch_floats;
    expect_invalid([&] { sm120::launch_qwen4_qsa_tree_attention(stream.handle, shape, parents, insufficient); });
    auto missing_value = buffers;
    missing_value.value = nullptr;
    expect_invalid([&] { sm120::launch_qwen4_qsa_tree_attention(stream.handle, shape, parents, missing_value); });
    if (any_sparse) {
        auto missing_selection = buffers;
        missing_selection.selected_blocks = nullptr;
        expect_invalid([&] { sm120::launch_qwen4_qsa_tree_attention(stream.handle, shape, parents, missing_selection); });
        if (shape.block_budget > 1) {
            auto short_stride = buffers;
            short_stride.selected_block_stride = shape.block_budget - 1;
            expect_invalid([&] { sm120::launch_qwen4_qsa_tree_attention(stream.handle, shape, parents, short_stride); });
        }
    }
    sm120::launch_qwen4_qsa_tree_attention(stream.handle, shape, parents, buffers);
    check(cudaStreamSynchronize(stream.handle));

    const auto output = d_output.download();
    for (size_t i = 0; i < output.size(); ++i)
        compare_bits(output[i], expected[i], i / query_width, i % query_width);
    const auto suffix_keys = d_suffix_keys.download();
    const auto suffix_values = d_suffix_values.download();
    for (size_t node = 0; node < nodes; ++node) {
        for (size_t dim = 0; dim < kv_width; ++dim) {
            require(__bfloat16_as_ushort(suffix_keys[dim * nodes + node]) ==
                    __bfloat16_as_ushort(__float2bfloat16_rn(key[node * kv_width + dim])),
                    "wrong BF16 suffix key or physical slot");
            require(__half_as_ushort(suffix_values[node * kv_width + dim]) ==
                    __half_as_ushort(__float2half_rn(value[node * kv_width + dim])),
                    "wrong FP16 suffix value or physical slot");
        }
    }

    const auto actual_prefix_keys = d_prefix_keys.download();
    const auto actual_prefix_values = d_prefix_values.download();
    for (size_t i = 0; i < prefix_keys.size(); ++i) {
        require(__bfloat16_as_ushort(prefix_keys[i]) == __bfloat16_as_ushort(actual_prefix_keys[i]),
                "committed prefix key was modified");
        require(__half_as_ushort(prefix_values[i]) == __half_as_ushort(actual_prefix_values[i]),
                "committed prefix value was modified");
    }

    auto prepacked = buffers;
    prepacked.key = nullptr;
    prepacked.value = nullptr;
    sm120::launch_qwen4_qsa_tree_attention(stream.handle, shape, parents, prepacked);
    check(cudaStreamSynchronize(stream.handle));
    const auto prepacked_output = d_output.download();
    for (size_t i = 0; i < prepacked_output.size(); ++i)
        compare_bits(prepacked_output[i], expected[i], i / query_width, i % query_width);

    if (shape.prefix_size == 6) {
        require(selected_blocks[block_stride] == 1 && selected_blocks[2 * block_stride] == 0,
                "fixture should select the mixed prefix/suffix block on only one sibling");
        selected_blocks[block_stride] = std::numeric_limits<unsigned>::max();
        d_selection.upload(selected_blocks);
        sm120::launch_qwen4_qsa_tree_attention(stream.handle, shape, parents, prepacked);
        check(cudaStreamSynchronize(stream.handle));
        const auto invalid_output = d_output.download();
        for (size_t i = 0; i < invalid_output.size(); ++i) {
            if (i / query_width == 1)
                require(std::isnan(invalid_output[i]), "malformed sparse selection should produce a NaN row");
            else
                compare_bits(invalid_output[i], expected[i], i / query_width, i % query_width);
        }
    }
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 1 && (argc != 2 || std::string_view(argv[1]) != "--host-only"))
        throw std::invalid_argument("expected no arguments or --host-only");
    test_host();
    if (argc == 1) {
        test_device({0, 0, 1, 1, 1, 4, 1, 32}, root);
        test_device({6, 16, 4, 2, 16, 4, 1, 3}, branches);
        test_device({129, 137, 8, 2, 128, 4, 64, 65}, branches);
        test_device({125, 125, 4, 2, 32, 4, 32, 33}, chain);
    }
    std::cout << "F023D1 QSA tree suffix and attention " << (argc == 1 ? "host/CUDA" : "host") << " PASS\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
