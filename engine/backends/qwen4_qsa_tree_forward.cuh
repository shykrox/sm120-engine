#pragma once

#include "qwen4_qsa_cuda.hpp"
#include "qwen4_qsa_tree_attention.cuh"
#include "qwen4_qsa_tree_prepare.cuh"
#include "qwen4_qsa_tree_sparse.cuh"

#include <algorithm>
#include <array>

namespace sm120 {

struct Qwen4QsaTreeForwardSizes {
    size_t attention_floats, sparse_stride, sparse_sort_bytes;
};

struct Qwen4QsaTreeForwardWorkspace {
    Qwen4QsaTreePrepareOutput prepared;
    Qwen4QsaTreeSparseWorkspace sparse;
    float* output; // [nodes, heads * head_dim]
    float* attention_scratch;
    size_t attention_scratch_floats;
    size_t sparse_entries; // number of elements in each of the four sparse arrays
    cudaEvent_t ready;
};

struct Qwen4QsaTreeForwardResult {
    Qwen4DeviceActivation gated;
    Qwen4QsaTreeCommitView suffix;
};

namespace qwen4_qsa_tree_forward_detail {

struct Plan {
    Qwen4QsaTreeShape attention;
    Qwen4QsaTreeSparseInput sparse;
    size_t attention_floats, sparse_stride;
};

inline Plan prepare(Qwen4CudaQsaCache::Shape shape, size_t prefix, std::span<const int> parents,
                    std::span<const size_t> positions) {
    const Qwen4QsaTreeShape attention{prefix, shape.capacity, shape.heads, shape.kv_heads, shape.head_dim,
                                      shape.block_size, shape.block_budget, shape.split_width};
    const Qwen4QsaTreeSparseInput sparse{prefix, shape.index_heads, shape.index_dim, shape.block_budget,
                                        parents, positions, nullptr, nullptr, nullptr};
    const auto stride = qwen4_qsa_tree_sparse_stride(sparse);
    if (*std::max_element(positions.begin(), positions.end()) >= shape.capacity)
        throw std::invalid_argument("CUDA QSA tree forward exceeds the cache capacity");
    return {attention, sparse, qwen4_qsa_tree_scratch_floats(attention, parents),
            stride > shape.block_budget ? stride : 0};
}

inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

// Match the resident single-token gate. Each block owns one row's status.
static __global__ void gate_rows(float* output, const float* gates, size_t width, int* invalid) {
    const size_t slot = blockIdx.x;
    output += slot * width;
    gates += slot * width;
    const bool invalid_input = invalid[slot] != 0;
    bool invalid_output = invalid_input;
    if (!invalid_input) {
        for (size_t i = threadIdx.x; i < width; i += blockDim.x) {
            const float exponential = float(exp(-double(gates[i])));
            const float value = __fdiv_rn(output[i], __fadd_rn(1.0f, exponential));
            output[i] = __bfloat162float(__float2bfloat16_rn(value));
            invalid_output |= !isfinite(output[i]);
        }
    }
    if (__syncthreads_or(invalid_output)) {
        if (threadIdx.x == 0) invalid[slot] = 1;
        for (size_t i = threadIdx.x; i < width; i += blockDim.x)
            output[i] = CUDART_NAN_F;
    }
}

} // namespace qwen4_qsa_tree_forward_detail

// Query on the device and stream that will run the forward. A zero sparse
// stride means no sparse allocations are required for this tree.
inline Qwen4QsaTreeForwardSizes qwen4_qsa_tree_forward_sizes(
    Qwen4CudaQsaCache::Shape shape, size_t prefix, std::span<const int> parents,
    std::span<const size_t> positions, cudaStream_t stream) {
    const auto plan = qwen4_qsa_tree_forward_detail::prepare(shape, prefix, parents, positions);
    return {plan.attention_floats, plan.sparse_stride,
            plan.sparse_stride ? qwen4_qsa_tree_sparse_sort_bytes(plan.sparse, stream) : 0};
}

// The current device owns the stream, weights, prefix, workspace and input
// projections. Q, K, V, gate, index K and optional index Q are flattened as
// [slot, component]. Index Q is required if any row crosses the sparse budget.
// Waits on the recorded producer events before reading. The workspace event is
// recorded after gating and guards both returned views. Keep device buffers
// disjoint and keep allocations and events alive through their last consumer.
// The caller commits the suffix or returns the prefix loan with
// finish_tree_read(prefix, gated.ready) before reusing the cache. Projection
// storage reuse requires a producer-side wait on the completion event.
// The returned activation is the gated attention, before its output projection.
inline Qwen4QsaTreeForwardResult launch_qwen4_qsa_tree_forward(
    cudaStream_t stream, Qwen4CudaQsaCache::Shape shape, Qwen4QsaTreePrepareWeights weights,
    Qwen4QsaTreePrefixView prefix, std::span<const int> parents, std::span<const size_t> positions,
    std::span<const Qwen4DeviceActivation> projections, Qwen4QsaTreeForwardWorkspace workspace) {
    using namespace qwen4_qsa_tree_forward_detail;
    if (prefix.shape != shape || prefix.rotary_pairs != weights.pairs ||
        prefix.rms_epsilon != weights.epsilon)
        throw std::invalid_argument("CUDA QSA tree forward differs from the cache geometry or rotary setup");
    auto plan = prepare(shape, prefix.prefix, parents, positions);
    const size_t nodes = parents.size();
    const bool sparse = plan.sparse_stride != 0;
    if (prefix.device < 0 || !prefix.ready || !prefix.owner ||
        (prefix.prefix && (!prefix.keys || !prefix.values || !prefix.raw_index)) ||
        !workspace.ready || workspace.ready == prefix.ready || !workspace.output || !workspace.attention_scratch ||
        workspace.attention_scratch_floats < plan.attention_floats ||
        projections.size() < (sparse ? 6 : 5) || projections.size() > 6)
        throw std::invalid_argument("invalid CUDA QSA tree forward inputs, events or attention workspace");
    if (sparse && (!workspace.sparse.scores || !workspace.sparse.sorted_scores || !workspace.sparse.block_ids ||
                   !workspace.sparse.ranked_ids || !workspace.sparse.sort_scratch || !workspace.sparse.sort_bytes ||
                   workspace.sparse_entries < nodes * plan.sparse_stride))
        throw std::invalid_argument("invalid CUDA QSA tree forward sparse workspace");

    const size_t query_width = shape.heads * shape.head_dim, kv_width = shape.kv_heads * shape.head_dim;
    const std::array widths{query_width, kv_width, kv_width, query_width, shape.index_dim,
                            shape.index_heads * shape.index_dim};
    for (size_t i = 0; i < projections.size(); ++i)
        if (!projections[i].data || !projections[i].ready || projections[i].device != prefix.device ||
            projections[i].size != nodes * widths[i])
            throw std::invalid_argument("invalid CUDA QSA tree forward projection");
    if (workspace.output == projections[3].data)
        throw std::invalid_argument("CUDA QSA tree gate must survive attention output writes");
    int current_device = -1;
    check(cudaGetDevice(&current_device), "query CUDA QSA tree forward device");
    if (current_device != prefix.device)
        throw std::invalid_argument("CUDA QSA tree forward belongs to another device");

    const Qwen4QsaTreePrepareShape prepare_shape{shape.heads, shape.kv_heads, shape.head_dim,
                                                 shape.index_heads, shape.index_dim, shape.block_budget};
    const Qwen4QsaTreePrepareInput prepare_input{projections[0].data, projections[1].data, projections[2].data,
        projections[3].data, projections[4].data, projections.size() == 6 ? projections[5].data : nullptr,
        prefix.raw_index};
    const auto& prepared = workspace.prepared;
    plan.sparse.index_queries = prepared.index_query;
    plan.sparse.prefix_pools = static_cast<const __half*>(prefix.pools);
    plan.sparse.node_pools = prepared.pools;
    const Qwen4QsaTreeBuffers attention{static_cast<const __nv_bfloat16*>(prefix.keys),
        static_cast<const __half*>(prefix.values), prepared.query, nullptr, nullptr,
        sparse ? workspace.sparse.block_ids : nullptr, prepared.key, prepared.value,
        workspace.output, workspace.attention_scratch, workspace.attention_scratch_floats, plan.sparse_stride};

    try {
        check(cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(prefix.ready), 0), "wait for CUDA QSA tree prefix");
        std::array<void*, 7> waited{prefix.ready};
        size_t waited_count = 1;
        for (const auto& projection : projections) {
            const auto end = waited.begin() + waited_count;
            if (std::find(waited.begin(), end, projection.ready) != end)
                continue;
            check(cudaStreamWaitEvent(stream, static_cast<cudaEvent_t>(projection.ready), 0),
                  "wait for CUDA QSA tree projections");
            waited[waited_count++] = projection.ready;
        }
        launch_qwen4_qsa_tree_prepare(stream, prepare_shape, weights, prefix.prefix,
                                     parents, positions, prepare_input, prepared);
        if (sparse)
            launch_qwen4_qsa_tree_sparse(stream, plan.sparse, workspace.sparse);
        launch_qwen4_qsa_tree_attention(stream, plan.attention, parents, attention);
        gate_rows<<<nodes, 128, 0, stream>>>(workspace.output, prepare_input.gate, query_width, prepared.invalid);
        check(cudaGetLastError(), "gate CUDA QSA tree rows");
        check(cudaEventRecord(workspace.ready, stream), "publish CUDA QSA tree output and suffix");
    } catch (...) {
        cudaStreamSynchronize(stream);
        throw;
    }
    Qwen4QsaTreeCommitView suffix{prepared.key, prepared.value, prepared.pools, prepared.raw_index,
        prepared.invalid, nodes, prefix.prefix, prefix.epoch, prefix.owner, prefix.device, workspace.ready};
    std::ranges::copy(parents, suffix.parents.begin());
    return {{workspace.output, nodes * query_width, prefix.device, workspace.ready}, suffix};
}

} // namespace sm120
