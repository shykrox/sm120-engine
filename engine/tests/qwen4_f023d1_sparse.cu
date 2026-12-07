#include "../backends/qwen4_qsa_tree_sparse.cuh"

#include <algorithm>
#include <array>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using namespace sm120;

constexpr std::array parents{-1, 0, 0, 1, 2, 3, 4, 0};
constexpr size_t heads = 2, width = 4;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct DeviceRows {
    T* data = nullptr;
    size_t size;

    explicit DeviceRows(size_t count) : size(count) { check(cudaMalloc(&data, size * sizeof(T))); }
    DeviceRows(const DeviceRows&) = delete;
    DeviceRows& operator=(const DeviceRows&) = delete;
    ~DeviceRows() { cudaFree(data); }

    void upload(std::span<const T> rows) {
        require(rows.size() == size, "invalid test upload size");
        check(cudaMemcpy(data, rows.data(), size * sizeof(T), cudaMemcpyHostToDevice));
    }

    std::vector<T> read() const {
        std::vector<T> rows(size);
        check(cudaMemcpy(rows.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost));
        return rows;
    }
};

template<class Action> void require_invalid(Action action) {
    try {
        action();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid sparse QSA metadata accepted");
}

void test_host() {
    const std::array<size_t, 1> root{3};
    const std::array<int, 1> root_parent{-1};
    const Qwen4QsaTreeSparseInput dense{3, heads, width, 1, root_parent, root, nullptr, nullptr, nullptr};
    require(qwen4_qsa_tree_sparse_stride(dense) == 1, "wrong dense block stride");
    require(qwen4_qsa_tree_sparse_sort_bytes(dense, nullptr) == 0, "dense tree queried scratch");
    launch_qwen4_qsa_tree_sparse(nullptr, dense, {});

    const std::array<size_t, 8> positions{10, 11, 11, 12, 12, 13, 13, 11};
    Qwen4QsaTreeSparseInput sparse{10, heads, width, 2, parents, positions, nullptr, nullptr, nullptr};
    require(qwen4_qsa_tree_sparse_stride(sparse) == 3, "wrong sparse block stride");
    require_invalid([&] { launch_qwen4_qsa_tree_sparse(nullptr, sparse, {}); });
    sparse.prefix = 9;
    require_invalid([&] { qwen4_qsa_tree_sparse_stride(sparse); });
    auto invalid_positions = positions;
    invalid_positions[4] = 13;
    sparse.prefix = 10;
    sparse.positions = invalid_positions;
    require_invalid([&] { qwen4_qsa_tree_sparse_stride(sparse); });
}

// Pool 0 and the other ordinary prefix pools score 1. The last prefix pool
// scores 2. The two branches' block at the same logical position scores 1 or 3.
void test_sparse_siblings(size_t prefix) {
    const size_t budget = prefix / 4;
    const std::array positions{prefix, prefix + 1, prefix + 1, prefix + 2,
                               prefix + 2, prefix + 3, prefix + 3, prefix + 1};
    const size_t stride = budget + 1;
    std::vector<float> query(parents.size() * heads * width);
    for (size_t node = 0; node < parents.size(); ++node) {
        query[node * heads * width] = 1.0f;
        query[node * heads * width + 1] = -1.0f;
        query[node * heads * width + width] = -1.0f;
    }
    std::vector<__half> prefix_pool(budget * width, __float2half(0.0f));
    for (size_t i = 0; i < budget; ++i) {
        prefix_pool[i * width] = __float2half(i + 1 == budget ? 5.0f : 3.0f);
        prefix_pool[i * width + 1] = __float2half(1.0f);
    }
    std::vector<__half> node_pool(parents.size() * width, __float2half(64.0f));
    node_pool[1 * width] = __float2half(3.0f);
    node_pool[2 * width] = __float2half(7.0f);
    node_pool[7 * width] = __float2half(-2.0f);
    for (size_t node : {1, 2, 7})
        node_pool[node * width + 1] = __float2half(1.0f);

    DeviceRows<float> queries(query.size());
    DeviceRows<__half> prefix_pools(prefix_pool.size()), node_pools(node_pool.size());
    queries.upload(query);
    prefix_pools.upload(prefix_pool);
    node_pools.upload(node_pool);
    const Qwen4QsaTreeSparseInput input{prefix, heads, width, budget, parents, positions,
                                        queries.data, prefix_pools.data, node_pools.data};
    require(qwen4_qsa_tree_sparse_stride(input) == stride, "wrong sparse score stride");
    DeviceRows<float> scores(parents.size() * stride), sorted_scores(scores.size);
    DeviceRows<unsigned> block_ids(scores.size), ranked_ids(scores.size);
    scores.upload(std::vector<float>(scores.size, -1.0f));
    block_ids.upload(std::vector<unsigned>(scores.size, ~0u));
    DeviceRows<unsigned char> scratch(qwen4_qsa_tree_sparse_sort_bytes(input, nullptr));
    launch_qwen4_qsa_tree_sparse(nullptr, input,
        {scores.data, sorted_scores.data, block_ids.data, ranked_ids.data, scratch.data, scratch.size});
    check(cudaStreamSynchronize(nullptr));
    const auto host_scores = scores.read();
    const auto host_blocks = block_ids.read();
    require(std::ranges::all_of(std::span(host_scores).first(stride), [](float value) { return value == -1.0f; }) &&
            std::ranges::all_of(std::span(host_blocks).first(stride), [](unsigned value) { return value == ~0u; }),
            "dense root wrote sparse outputs");

    const std::array<float, 8> branch_score{-1, 1, 3, 1, 3, 1, 3, 1};
    std::vector<unsigned> low(budget), high(budget);
    std::iota(low.begin(), low.end(), 0);
    high = low;
    high[budget - 2] = static_cast<unsigned>(budget - 1);
    high.back() = static_cast<unsigned>(budget);
    for (size_t node = 1; node < parents.size(); ++node) {
        const auto row = std::span(host_scores).subspan(node * stride, stride);
        require(std::ranges::all_of(row.first(budget - 1), [](float value) { return value == 1.0f; }) &&
                row[budget - 1] == 2.0f && row.back() == branch_score[node],
                "sparse scores used a foreign sibling or changed the score arithmetic");
        const auto retained = std::span(host_blocks).subspan(node * stride, budget);
        require(std::ranges::equal(retained, branch_score[node] == 3.0f ? high : low),
                "sparse selection broke a cutoff tie or logical block order");
    }
    const auto prefix_after = prefix_pools.read();
    require(std::ranges::equal(prefix_pool, prefix_after, [](auto a, auto b) {
        return __half_as_ushort(a) == __half_as_ushort(b);
    }), "selector overwrote committed prefix pools");
}

void test_local_pools_without_prefix() {
    constexpr std::array chain{-1, 0, 1, 2, 3, 4, 5, 6};
    constexpr std::array<size_t, 8> positions{0, 1, 2, 3, 4, 5, 6, 7};
    constexpr size_t budget = 1, stride = 2;
    std::vector<float> query(chain.size() * heads * width);
    const auto offset = (chain.size() - 1) * heads * width;
    query[offset] = 4096.0f;
    query[offset + 1] = 1.0f;
    query[offset + 2] = 4096.0f;
    std::vector<__half> pools(chain.size() * width, __float2half(0.0f));
    pools[3 * width] = __float2half(4096.0f);
    pools[3 * width + 1] = __float2half(1.0f);
    pools[3 * width + 2] = __float2half(-4096.0f);
    pools[7 * width + 1] = __float2half(1.0f);
    DeviceRows<float> queries(query.size());
    DeviceRows<__half> local_pools(pools.size());
    queries.upload(query);
    local_pools.upload(pools);
    const Qwen4QsaTreeSparseInput input{0, heads, width, budget, chain, positions,
                                        queries.data, nullptr, local_pools.data};
    DeviceRows<float> scores(chain.size() * stride), sorted_scores(scores.size);
    DeviceRows<unsigned> block_ids(scores.size), ranked_ids(scores.size);
    DeviceRows<unsigned char> scratch(qwen4_qsa_tree_sparse_sort_bytes(input, nullptr));
    launch_qwen4_qsa_tree_sparse(nullptr, input,
        {scores.data, sorted_scores.data, block_ids.data, ranked_ids.data, scratch.data, scratch.size});
    check(cudaStreamSynchronize(nullptr));
    const auto host_scores = scores.read();
    // At 2^24, ordered FP32 accumulation drops the +1 before cancellation.
    require(host_scores[7 * stride] == 0.0f && host_scores[7 * stride + 1] == 0.5f &&
            block_ids.read()[7 * stride] == 1,
            "local pools or ordered FP32 sparse accumulation differ");
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 1 && (argc != 2 || std::string_view(argv[1]) != "--host-only"))
        throw std::invalid_argument("expected no arguments or --host-only");
    test_host();
    if (argc == 1) {
        test_sparse_siblings(10);
        test_sparse_siblings(2050);
        test_local_pools_without_prefix();
    }
    std::cout << "QSA tree sparse threshold, cutoff ties and branch isolation "
              << (argc == 1 ? "CPU/CUDA" : "CPU") << " PASS\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
