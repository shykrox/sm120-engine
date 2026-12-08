#include "../backends/qwen4_qsa_tree_forward.cuh"
#include "../runtime/qwen4_dense.hpp"
#include "../runtime/qwen4_qsa_trace.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <thread>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using namespace sm120;
constexpr std::array parents{-1, 0, 0, 1, 2, 3, 4, 0};
constexpr std::array<size_t, 4> selected_path{0, 2, 4, 6};
constexpr size_t nodes = parents.size(), block_size = 4;
constexpr std::array ids{2229, 5631, 1725, 56485, 13, 1900, 271, 13682, 59, 1272, 313, 220, 16};
constexpr size_t continuation = ids.size() - nodes;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Stream {
    cudaStream_t handle = nullptr;
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(handle); }
};

struct Event {
    cudaEvent_t handle = nullptr;
    Event() { check(cudaEventCreateWithFlags(&handle, cudaEventDisableTiming)); }
    ~Event() { cudaEventDestroy(handle); }
};

template<class T> struct DeviceRows {
    T* data = nullptr;
    size_t size;

    explicit DeviceRows(size_t count) : size(count) {
        if (size) check(cudaMalloc(&data, size * sizeof(T)));
    }
    DeviceRows(const DeviceRows&) = delete;
    DeviceRows& operator=(const DeviceRows&) = delete;
    ~DeviceRows() { cudaFree(data); }

    void upload(std::span<const T> rows) {
        require(rows.size() == size, "invalid QSA fixture upload size");
        check(cudaMemcpy(data, rows.data(), size * sizeof(T), cudaMemcpyHostToDevice));
    }

    std::vector<T> read() const {
        std::vector<T> rows(size);
        if (size) check(cudaMemcpy(rows.data(), data, size * sizeof(T), cudaMemcpyDeviceToHost));
        return rows;
    }
};

size_t parse_size(std::string_view text) {
    size_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("expected an unsigned integer");
    return value;
}

std::vector<size_t> path_to(size_t node) {
    std::vector<size_t> path;
    for (int cursor = static_cast<int>(node); cursor >= 0; cursor = parents[cursor])
        path.push_back(static_cast<size_t>(cursor));
    std::ranges::reverse(path);
    return path;
}

std::array<size_t, nodes> logical_positions(size_t prefix) {
    std::array<size_t, nodes> positions{prefix};
    for (size_t node = 1; node < nodes; ++node)
        positions[node] = positions[parents[node]] + 1;
    return positions;
}

void test_fixture() {
    constexpr std::array<size_t, nodes> boundary{2050, 2051, 2051, 2052, 2052, 2053, 2053, 2051};
    require(logical_positions(2050) == boundary, "fixture lost the sparse-boundary branch positions");
    require(std::ranges::equal(path_to(selected_path.back()), selected_path), "invalid committed fixture path");
}

void compare(std::string_view tensor, size_t observation, std::span<const float> actual,
             std::span<const float> expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error(std::string(tensor) + " shape differs at observation " + std::to_string(observation));
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(expected[i]) || std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(expected[i]))
            throw std::runtime_error(std::string(tensor) + " differs at observation " + std::to_string(observation) +
                                     ", index " + std::to_string(i) + ": got " + std::to_string(actual[i]) +
                                     ", expected " + std::to_string(expected[i]));
    }
}

bool sparse_at(size_t position, size_t budget) {
    return (position + 1) / block_size > budget;
}

void test_real(const char* pack_path, size_t prefix, size_t layer, int device) {
    check(cudaSetDevice(device));
    Qwen4Weights pack(pack_path, Qwen4Weights::Tensor::embedding);
    const auto& config = pack.configuration();
    const auto& layers = config.at("layer_types").list;
    require(layer < layers.size() && layers[layer].str() == "full_attention", "pack layer is not QSA");
    const size_t hidden = pack.hidden_size();
    const size_t heads = config.at("num_attention_heads").integer(), kv_heads = config.at("num_key_value_heads").integer();
    const size_t head_dim = config.at("head_dim").integer(), index_heads = config.at("indexer_n_heads").integer();
    const size_t index_dim = config.at("indexer_head_dim").integer(), budget = config.at("indexer_budget").integer();
    require(hidden == 2048 && heads == 16 && kv_heads == 2 && head_dim == 256 && index_heads == 4 &&
            index_dim == 128 && budget == 2048 && config.at("indexer_compress_ratio").integer() == block_size,
            "expected Qwen4 Feyd89 QSA geometry");
    constexpr size_t split_width = 32; // Production split width at the asserted Feyd89 geometry.
    const size_t block_budget = budget / block_size, query_width = heads * head_dim, kv_width = kv_heads * head_dim;
    const size_t index_width = index_heads * index_dim, capacity = prefix + nodes + continuation;
    const std::string base = "text/layers/" + std::to_string(layer) + "/attention/";
    const auto positions = logical_positions(prefix);
    const std::array widths{query_width, kv_width, kv_width, query_width, index_dim, index_width};
    const std::array names{"query", "key", "value", "gate", "indexer_key", "indexer_query"};
    std::array<Qwen4DenseMatrix, names.size()> projections;
    std::array<const Qwen4DenseMatrix*, names.size()> weights{};
    for (size_t i = 0; i < names.size(); ++i) {
        projections[i] = Qwen4DenseMatrix(pack, base + names[i], widths[i], hidden, device);
        weights[i] = &projections[i];
    }
    // Both paths consume the very same bits from the real Q8 projections of pack embeddings.
    std::vector<float> embeddings;
    embeddings.reserve(ids.size() * hidden);
    for (int token : ids) {
        const auto row = pack.embedding_row(token);
        for (float value : row)
            embeddings.push_back(__bfloat162float(__float2bfloat16_rn(value)));
    }
    const auto operands = Qwen4DenseMatrix::forward_group(weights, embeddings, ids.size());
    DeviceRows<float> raw_query(ids.size() * query_width), raw_key(ids.size() * kv_width), raw_value(raw_key.size);
    DeviceRows<float> gate(raw_query.size), raw_index(ids.size() * index_dim), raw_index_query(ids.size() * index_width);
    const std::array raw_operands{&raw_query, &raw_key, &raw_value, &gate, &raw_index, &raw_index_query};
    for (size_t i = 0; i < raw_operands.size(); ++i)
        raw_operands[i]->upload(operands[i]);

    const auto& rope = config.at("rope_parameters");
    const float theta = std::stof(rope.at("rope_theta").text), factor = std::stof(rope.at("partial_rotary_factor").text);
    const float epsilon = std::stof(config.at("rms_norm_eps").text);
    const size_t pairs = static_cast<size_t>(head_dim * factor) / 2;
    std::vector<float> frequencies(pairs);
    for (size_t i = 0; i < pairs; ++i)
        frequencies[i] = 1.0f / std::pow(theta, static_cast<float>(i) / pairs);
    const auto query_norm = pack.dense(base + "query_norm", std::array{head_dim}, "bf16");
    const auto key_norm = pack.dense(base + "key_norm", std::array{head_dim}, "bf16");
    const auto index_query_norm = pack.dense(base + "indexer_query_norm", std::array{index_dim}, "bf16");
    const auto index_key_norm = pack.dense(base + "indexer_key_norm", std::array{index_dim}, "bf16");
    DeviceRows<float> d_freq(pairs), d_qnorm(head_dim), d_knorm(head_dim), d_iqnorm(index_dim), d_iknorm(index_dim);
    d_freq.upload(frequencies);
    d_qnorm.upload(query_norm);
    d_knorm.upload(key_norm);
    d_iqnorm.upload(index_query_norm);
    d_iknorm.upload(index_key_norm);
    const Qwen4CudaQsaCache::Shape geometry{capacity, heads, kv_heads, head_dim, index_heads, index_dim,
                                            block_size, block_budget, split_width};
    Qwen4CudaQsaCache sequential(device, geometry), committed(device, geometry);
    for (auto* cache : {&sequential, &committed})
        cache->prepare_device(epsilon, frequencies, query_norm, key_norm, index_query_norm, index_key_norm);
    Stream stream;
    Event operands_ready, tree_ready;
    check(cudaEventRecord(operands_ready.handle, stream.handle));
    const auto step = [&](Qwen4CudaQsaCache& cache, size_t position, size_t token_slot, bool trace) {
        std::array<Qwen4DeviceActivation, names.size()> rows;
        for (size_t i = 0; i < rows.size(); ++i)
            rows[i] = {raw_operands[i]->data + token_slot * widths[i], widths[i], device, operands_ready.handle};
        (void)cache.attend_device(position, std::span(rows).first(sparse_at(position, block_budget) ? 6 : 5), trace);
    };
    for (size_t position = 0; position < prefix; ++position) {
        step(sequential, position, position % ids.size(), false);
        step(committed, position, position % ids.size(), false);
    }
    const auto before = committed.read_valid_cache(prefix);
    require(before == sequential.read_valid_cache(prefix), "two independent sequential prefixes differ");
    // F023D7: exercise the owned, read-only workspace using the same real projections.
    std::vector<std::vector<float>> tree_inputs;
    for (size_t i = 0; i < operands.size(); ++i)
        tree_inputs.emplace_back(operands[i].begin(), operands[i].begin() + nodes * widths[i]);
    const auto integrated = committed.tree_forward_host(prefix, parents, positions, tree_inputs);
    require(committed.read_valid_cache(prefix) == before, "owned tree workspace changed prefix");
    // Three independently-owned suffixes from an actual CUDA QSA forward.
    Qwen4CudaQsaCache owned_cache(device, geometry), mutated_cache(device, geometry);
    for (auto* cache : {&owned_cache, &mutated_cache}) {
        cache->prepare_device(epsilon, frequencies, query_norm, key_norm, index_query_norm, index_key_norm);
        for (size_t p = 0; p < prefix; ++p) step(*cache, p, p % ids.size(), false);
    }
    std::array<Qwen4DeviceActivation, names.size()> real_rows;
    for (size_t i = 0; i < real_rows.size(); ++i)
        real_rows[i] = {raw_operands[i]->data, nodes * widths[i], device, operands_ready.handle};
    const auto needed = std::span(real_rows).first(sparse_at(*std::max_element(positions.begin(), positions.end()), block_budget) ? 6 : 5);
    { auto abandoned = owned_cache.tree_forward_owned(prefix, parents, positions, needed); }
    auto suffix_a = owned_cache.tree_forward_owned(prefix, parents, positions, needed);
    auto suffix_b = owned_cache.tree_forward_owned(prefix, parents, positions, needed);
    auto suffix_c = owned_cache.tree_forward_owned(prefix, parents, positions, needed);
    {
        auto fourth = owned_cache.tree_forward_owned(prefix, parents, positions, needed);
        auto gated = fourth.gated();
        DeviceRows<float> consumed(1); Stream consumer_stream; Event consumer_ready;
        check(cudaStreamWaitEvent(consumer_stream.handle, static_cast<cudaEvent_t>(gated.ready), 0));
        check(cudaLaunchHostFunc(consumer_stream.handle, [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(1000)); }, nullptr));
        check(cudaMemcpyAsync(consumed.data, gated.data, sizeof(float), cudaMemcpyDeviceToDevice, consumer_stream.handle));
        check(cudaEventRecord(consumer_ready.handle, consumer_stream.handle));
        DeviceRows<float> consumed_second(1); Stream consumer_stream_second; Event consumer_ready_second;
        check(cudaStreamWaitEvent(consumer_stream_second.handle, static_cast<cudaEvent_t>(gated.ready), 0));
        check(cudaMemcpyAsync(consumed_second.data, gated.data, sizeof(float), cudaMemcpyDeviceToDevice, consumer_stream_second.handle));
        check(cudaEventRecord(consumer_ready_second.handle, consumer_stream_second.handle));
        Stream join_stream; Event joined;
        check(cudaStreamWaitEvent(join_stream.handle, consumer_ready.handle, 0));
        check(cudaStreamWaitEvent(join_stream.handle, consumer_ready_second.handle, 0));
        check(cudaEventRecord(joined.handle, join_stream.handle));
        fourth.finish_gated({consumed.data, 1, device, joined.handle});
        bool exhausted=false;
        try { auto fifth = owned_cache.tree_forward_owned(prefix, parents, positions, needed); }
        catch (const std::runtime_error& e) { exhausted = std::string_view(e.what()) == "QSA tree suffix pool exhausted"; }
        require(exhausted, "bounded suffix pool did not reject saturation");
        fourth = {};
        exhausted=false;
        try { auto fifth = owned_cache.tree_forward_owned(prefix, parents, positions, needed); }
        catch (const std::runtime_error& e) { exhausted = std::string_view(e.what()) == "QSA tree suffix pool exhausted"; }
        require(exhausted, "pool reused a suffix before its CUDA consumer completed");
        check(cudaStreamSynchronize(consumer_stream.handle));
        check(cudaStreamSynchronize(consumer_stream_second.handle));
    }
    { auto reused = owned_cache.tree_forward_owned(prefix, parents, positions, needed); }
    auto foreign = mutated_cache.tree_forward_owned(prefix, parents, positions, needed);
    Qwen4CudaQsaCache bad_cache(device, geometry);
    bad_cache.prepare_device(epsilon, frequencies, query_norm, key_norm, index_query_norm, index_key_norm);
    for (size_t p = 0; p < prefix; ++p) step(bad_cache, p, p % ids.size(), false);
    const auto bad_before = bad_cache.read_valid_cache(prefix);
    std::vector<float> bad_query(operands[0].begin(), operands[0].begin() + nodes * widths[0]);
    bad_query[0] = nanf("");
    DeviceRows<float> bad_query_device(bad_query.size()); bad_query_device.upload(bad_query);
    auto bad_rows = real_rows; bad_rows[0].data = bad_query_device.data;
    auto invalid_suffix = bad_cache.tree_forward_owned(prefix, parents, positions, std::span(bad_rows).first(needed.size()));
    bool rejected = false;
    try { bad_cache.commit_tree_owned(invalid_suffix, selected_path); } catch (const std::runtime_error&) { rejected = true; }
    require(rejected && bad_cache.read_valid_cache(prefix) == bad_before, "invalid status changed QSA prefix");
    auto recovered = bad_cache.tree_forward_owned(prefix, parents, positions, needed);
    bad_cache.commit_tree_owned(recovered, selected_path);
    rejected = false;
    try { owned_cache.commit_tree_owned(foreign, selected_path); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "foreign owned suffix accepted");
    const std::array<size_t, 2> invalid_path{0, nodes};
    rejected = false;
    try { owned_cache.commit_tree_owned(suffix_a, invalid_path); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "invalid owned suffix path accepted");
    for (size_t d=0; d<selected_path.size(); ++d) step(sequential, prefix+d, selected_path[d], false);
    owned_cache.commit_tree_owned(suffix_b, selected_path);
    require(owned_cache.read_valid_cache(prefix + selected_path.size()) == sequential.read_valid_cache(prefix + selected_path.size()), "owned suffix differs from sequential");
    for (const auto* stale : {&suffix_a, &suffix_b, &suffix_c}) {
        rejected=false; try { owned_cache.commit_tree_owned(*stale, selected_path); } catch (const std::invalid_argument&) { rejected=true; }
        require(rejected, "stale or duplicate owned suffix accepted");
    }
    step(mutated_cache, prefix, 0, false);
    mutated_cache.invalidate_tree_views();
    rejected=false; try { mutated_cache.commit_tree_owned(foreign, selected_path); } catch (const std::invalid_argument&) { rejected=true; }
    require(rejected, "owned suffix accepted after mutation and rollback");
    auto replacement = mutated_cache.tree_forward_owned(prefix, parents, positions, needed);
    mutated_cache.commit_tree_owned(replacement, selected_path);
    require(mutated_cache.read_valid_cache(prefix + selected_path.size()) == sequential.read_valid_cache(prefix + selected_path.size()), "owned suffix recovery differs");
    std::cout << "F023D9B3_OWNED gpu=" << device << " three_suffixes stale foreign rollback PASS\n";
    const auto prefix_view = committed.tree_prefix_view(prefix);

    const auto sizes = qwen4_qsa_tree_forward_sizes(geometry, prefix, parents, positions, stream.handle);
    const size_t stride = sizes.sparse_stride, score_count = nodes * stride;
    DeviceRows<float> query(nodes * query_width), index_query(nodes * index_width), index_key(nodes * index_dim);
    DeviceRows<__nv_bfloat16> key(nodes * kv_width);
    DeviceRows<__half> value(key.size), pools(index_key.size);
    DeviceRows<int> invalid(nodes);
    DeviceRows<float> scores(score_count), sorted_scores(score_count);
    DeviceRows<unsigned> block_ids(score_count), ranked_ids(score_count);
    DeviceRows<unsigned char> sorting(sizes.sparse_sort_bytes);
    DeviceRows<float> gated(query.size), ungated(query.size), scratch(sizes.attention_floats);
    check(cudaMemsetAsync(index_query.data, 0xff, index_query.size * sizeof(float), stream.handle));
    check(cudaMemsetAsync(pools.data, 0xff, pools.size * sizeof(__half), stream.handle));

    std::array<Qwen4DeviceActivation, names.size()> tree_operands;
    for (size_t i = 0; i < tree_operands.size(); ++i)
        tree_operands[i] = {raw_operands[i]->data, nodes * widths[i], device, operands_ready.handle};
    const Qwen4QsaTreeForwardWorkspace workspace{
        {query.data, key.data, value.data, index_query.data, index_key.data, pools.data, invalid.data},
        {scores.data, sorted_scores.data, block_ids.data, ranked_ids.data, sorting.data, sorting.size},
        gated.data, scratch.data, scratch.size, score_count, tree_ready.handle};
    const auto tree = launch_qwen4_qsa_tree_forward(stream.handle, geometry,
        {d_freq.data, d_qnorm.data, d_knorm.data, d_iqnorm.data, d_iknorm.data, pairs, epsilon}, prefix_view,
        parents, positions, std::span(tree_operands).first(stride ? 6 : 5), workspace);

    // The integrated forward gates its output in place. Capture the earlier
    // attention boundary separately without writing the returned suffix.
    const Qwen4QsaTreeShape attention{prefix, capacity, heads, kv_heads, head_dim, block_size, block_budget, split_width};
    launch_qwen4_qsa_tree_attention(stream.handle, attention, parents,
        {static_cast<const __nv_bfloat16*>(prefix_view.keys), static_cast<const __half*>(prefix_view.values),
         query.data, nullptr, nullptr, block_ids.data, key.data, value.data, ungated.data, scratch.data, scratch.size, stride});
    check(cudaStreamSynchronize(stream.handle));
    require(committed.read_valid_cache(prefix) == before, "tree preparation or verification modified the prefix");

    const auto query_rows = query.read(), index_queries = index_query.read(), index_keys = index_key.read();
    const auto key_rows = key.read();
    const auto value_rows = value.read(), pool_rows = pools.read();
    const auto attention_rows = ungated.read(), score_rows = scores.read();
    const auto gated_rows = Qwen4CudaDense::read_device_group(std::array{tree.gated}).front();
    compare("owned tree gated", 0, integrated.gated, gated_rows);
    require(gated_rows.size() == nodes * query_width, "wrong gated QSA tree activation size");
    const auto blocks = block_ids.read();
    const auto status = invalid.read();
    require(std::ranges::all_of(status, [](int code) { return code == 0; }), "invalid QSA node from real Q8 inputs");
    const auto trace = [&](Qwen4CudaQsaCache& cache, size_t position) {
        Qwen4QsaTrace result;
        result.position = position;
        cache.read_trace(result);
        cache.read_selection(position, result.selected, result.block_scores);
        return result;
    };
    const auto replay = [&](std::span<const size_t> path) {
        for (size_t depth = 0; depth < path.size(); ++depth)
            step(sequential, prefix + depth, path[depth], depth + 1 == path.size());
        return trace(sequential, prefix + path.size() - 1);
    };
    size_t sparse_nodes = 0, closing_nodes = 0;
    for (size_t node = nodes; node-- > 0;) {
        const auto expected = replay(path_to(node));
        const auto row = [](const auto& data, size_t slot, size_t width) {
            return std::span(data).subspan(slot * width, width);
        };
        const size_t visible = positions[node] + 1, complete = visible / block_size;
        std::vector<float> key_row(kv_width), value_row(kv_width);
        for (size_t dim = 0; dim < kv_width; ++dim) {
            key_row[dim] = __bfloat162float(key_rows[dim * nodes + node]);
            value_row[dim] = __half2float(value_rows[node * kv_width + dim]);
        }
        compare("Q", node, row(query_rows, node, query_width), expected.query);
        compare("K", node, key_row, expected.key);
        compare("V", node, value_row, expected.value);
        compare("raw index K", node, row(index_keys, node, index_dim), expected.index_key);
        compare("ungated attention", node, row(attention_rows, node, query_width), expected.attended);
        compare("gated tree forward", node, row(gated_rows, node, query_width), expected.gated);
        if (visible % block_size == 0) {
            ++closing_nodes;
            std::vector<float> pooled(index_dim);
            std::ranges::transform(row(pool_rows, node, index_dim), pooled.begin(), [](__half v) { return __half2float(v); });
            compare("pooled index K", node, pooled, expected.pooled_key);
        } else {
            require(expected.pooled_key.empty() && std::ranges::all_of(row(pool_rows, node, index_dim),
                        [](__half value) { return __half_as_ushort(value) == 0xffff; }),
                    "QSA tree published a partial block pool");
        }
        std::vector<size_t> selected;
        if (sparse_at(positions[node], block_budget)) {
            ++sparse_nodes;
            compare("index Q", node, row(index_queries, node, index_width), expected.index_query);
            compare("block scores", node, row(score_rows, node, stride).first(complete), expected.block_scores);
            for (unsigned block : row(blocks, node, stride).first(block_budget))
                for (size_t offset = 0; offset < block_size; ++offset)
                    selected.push_back(size_t(block) * block_size + offset);
            for (size_t position = complete * block_size; position < visible; ++position)
                selected.push_back(position);
        } else {
            require(expected.index_query.empty() && expected.block_scores.empty() &&
                    std::ranges::all_of(row(index_queries, node, index_width), [](float value) { return std::isnan(value); }),
                    "dense QSA node wrote a sparse index query");
            selected.resize(visible);
            std::iota(selected.begin(), selected.end(), 0);
        }
        require(selected == expected.selected, "causal token selection differs from sequential reference");
    }

    (void)replay(selected_path);
    committed.commit_tree(prefix, parents, selected_path, tree.suffix);
    const size_t end = prefix + selected_path.size();
    require(committed.read_valid_cache(prefix) == before, "direct commit modified the old prefix");
    require(committed.read_valid_cache(end) == sequential.read_valid_cache(end), "directly committed QSA cache differs");
    const auto check_pending = [&](size_t position) {
        std::vector<float> actual(index_dim), expected(index_dim);
        committed.read_pending_sum(position, actual);
        sequential.read_pending_sum(position, expected);
        compare("pending index sum", position, actual, expected);
    };
    check_pending(end);
    for (size_t i = 0; i < continuation; ++i) {
        const size_t position = end + i;
        step(sequential, position, nodes + i, true);
        step(committed, position, nodes + i, true);
        const auto expected = trace(sequential, position), actual = trace(committed, position);
        compare("continued pooled index K", position, actual.pooled_key, expected.pooled_key);
        compare("continued block scores", position, actual.block_scores, expected.block_scores);
        compare("continued gated attention", position, actual.gated, expected.gated);
        require(actual.selected == expected.selected, "continued sparse token selection differs");
        check_pending(position + 1);
    }
    require(committed.read_valid_cache(end + continuation) == sequential.read_valid_cache(end + continuation),
            "continued QSA cache differs");
    require(closing_nodes > 0 && (prefix < budget || sparse_nodes > 0), "fixture did not exercise the requested boundary");
    std::cout << "F023D1_REAL_QSA layer=" << layer << " prefix=" << prefix << " nodes=" << nodes
              << " sparse_nodes=" << sparse_nodes << " closing_nodes=" << closing_nodes
              << " committed=" << selected_path.size() << " continued=" << continuation << " bitwise=1 PASS\n";
}

} // namespace

int main(int argc, char** argv) try {
    test_fixture();
    if (argc == 2 && std::string_view(argv[1]) == "--host-only") {
        std::cout << "F023D1_REAL_QSA host fixture PASS\n";
        return 0;
    }
    if (argc < 2 || argc > 4)
        throw std::invalid_argument("usage: test-qwen4-f023d1-real PACK [PREFIX] [LAYER], or --host-only");
    const size_t prefix = argc >= 3 ? parse_size(argv[2]) : 2050;
    const size_t layer = argc == 4 ? parse_size(argv[3]) : 3;
    if (prefix > 8192)
        throw std::invalid_argument("QSA fixture prefix must be between 0 and 8192");
    test_real(argv[1], prefix, layer, 0);
    test_real(argv[1], prefix, layer, 1);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
