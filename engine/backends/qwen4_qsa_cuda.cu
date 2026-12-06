#include "qwen4_qsa_cuda.hpp"

#include <cub/device/device_radix_sort.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>

namespace sm120 {
namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

class DeviceScope {
    int previous_;
    int device_;

public:
    explicit DeviceScope(int device) : device_(device) {
        check(cudaGetDevice(&previous_), "query CUDA device");
        if (previous_ != device_)
            check(cudaSetDevice(device_), "select CUDA QSA device");
    }

    ~DeviceScope() {
        if (previous_ != device_)
            cudaSetDevice(previous_);
    }
};

constexpr unsigned threads = 128;
constexpr unsigned tile_keys = 32;

size_t ceil_div(size_t size, size_t unit) {
    return (size + unit - 1) / unit;
}

__global__ void store_token(__nv_bfloat16* keys, __half* values, __half* pools,
                            const float* key, const float* value, const float* pool,
                            size_t position, size_t capacity, size_t kv_width,
                            size_t pool_position, size_t pool_width) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < kv_width) {
        keys[i * capacity + position] = __float2bfloat16_rn(key[i]);
        values[position * kv_width + i] = __float2half_rn(value[i]);
    }
    if (i < pool_width)
        pools[pool_position * pool_width + i] = __float2half_rn(pool[i]);
}

__global__ void score_blocks(const float* query, const __half* pool, float* scores, unsigned* ids,
                             size_t blocks, size_t index_heads, size_t index_dim, float divisor) {
    const size_t block = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (block >= blocks)
        return;
    const auto* key = pool + block * index_dim;
    float score = 0;
    for (size_t head = 0; head < index_heads; ++head) {
        float dot = 0;
        for (size_t dim = 0; dim < index_dim; ++dim)
            dot = __fadd_rn(dot, __fmul_rn(query[head * index_dim + dim], __half2float(key[dim])));
        score = __fadd_rn(score, fmaxf(0.0f, dot));
    }
    ids[block] = static_cast<unsigned>(block);
    scores[block] = __fdiv_rn(score, divisor);
}

struct Selection {
    const unsigned* blocks;
    size_t block_size, full_tokens, tail_start;

    __device__ size_t token(size_t i) const {
        if (!blocks)
            return i;
        if (i >= full_tokens)
            return tail_start + (i - full_tokens);
        return size_t(blocks[i / block_size]) * block_size + i % block_size;
    }
};

__global__ void attention_logits(const float* query, const __nv_bfloat16* keys, float* logits,
                                  Selection selection, size_t selected, size_t capacity,
                                  size_t head_dim, size_t group_width, float scale) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= selected)
        return;
    const size_t head = blockIdx.y;
    const size_t kv_offset = head / group_width * head_dim;
    const auto* q = query + head * head_dim;
    const auto* key = keys + kv_offset * capacity + selection.token(i);
    float dot = 0;
    for (size_t dim = 0; dim < head_dim; ++dim)
        dot = __fadd_rn(dot, __fmul_rn(q[dim], __bfloat162float(key[dim * capacity])));
    logits[head * selected + i] = __fmul_rn(dot, scale);
}

__global__ void attend_splits(const float* logits, const __half* values, float* partial,
                              float* maxima, float* sums, Selection selection, size_t selected,
                              size_t split_width, size_t head_dim, size_t kv_width, size_t group) {
    const size_t head = blockIdx.y, split = blockIdx.x, dim = threadIdx.x;
    const size_t split_begin = split * split_width;
    const size_t split_end = min(selected, split_begin + split_width);
    const size_t out = head * gridDim.x + split;
    const size_t kv_offset = head / group * head_dim;
    const float* scores = logits + head * selected;
    __shared__ float probabilities[tile_keys], rescale;
    __shared__ size_t positions[tile_keys];
    float maximum = -CUDART_INF_F, denominator = 0, numerator = 0;
    for (size_t tile = split_begin; tile < split_end; tile += tile_keys) {
        const size_t length = min(size_t(tile_keys), split_end - tile);
        if (dim == 0) {
            float next_max = maximum;
            for (size_t i = 0; i < length; ++i)
                next_max = fmaxf(next_max, scores[tile + i]);
            rescale = expf(__fsub_rn(maximum, next_max));
            denominator = __fmul_rn(denominator, rescale);
            for (size_t i = 0; i < length; ++i) {
                const float p = expf(__fsub_rn(scores[tile + i], next_max));
                denominator = __fadd_rn(denominator, p);
                probabilities[i] = __half2float(__float2half_rn(p));
                positions[i] = selection.token(tile + i);
            }
            maximum = next_max;
        }
        __syncthreads();
        numerator = __fmul_rn(numerator, rescale);
        for (size_t i = 0; i < length; ++i) {
            const float v = __half2float(values[positions[i] * kv_width + kv_offset + dim]);
            numerator = __fadd_rn(numerator, __fmul_rn(probabilities[i], v));
        }
        __syncthreads();
    }
    partial[out * head_dim + dim] = numerator;
    if (dim == 0) {
        maxima[out] = maximum;
        sums[out] = denominator;
    }
}

__global__ void merge_splits(const float* partial, const float* maxima, const float* sums,
                             float* output, size_t splits, size_t head_dim) {
    const size_t head = blockIdx.x, dim = threadIdx.x;
    maxima += head * splits;
    sums += head * splits;
    partial += head * splits * head_dim;
    extern __shared__ float scales[];
    __shared__ float denominator;
    if (dim == 0) {
        float maximum = -CUDART_INF_F;
        for (size_t i = 0; i < splits; ++i)
            maximum = fmaxf(maximum, maxima[i]);
        float sum = 0;
        for (size_t i = 0; i < splits; ++i) {
            scales[i] = expf(__fsub_rn(maxima[i], maximum));
            sum = __fadd_rn(sum, __fmul_rn(scales[i], sums[i]));
        }
        denominator = sum;
    }
    __syncthreads();
    float out = 0;
    for (size_t i = 0; i < splits; ++i)
        out = __fadd_rn(out, __fmul_rn(scales[i], partial[i * head_dim + dim]));
    output[head * head_dim + dim] = __bfloat162float(__float2bfloat16_rn(__fdiv_rn(out, denominator)));
}

} // namespace

struct Qwen4CudaQsaCache::Storage {
    const int device;
    const Shape shape;
    cudaStream_t stream = nullptr;
    __nv_bfloat16* keys = nullptr;
    __half* values = nullptr;
    __half* pools = nullptr;
    float* arena = nullptr;
    unsigned* ids = nullptr;
    void* sort_scratch = nullptr;
    size_t sort_bytes = 0;
    float *query = nullptr, *key = nullptr, *value = nullptr, *index_query = nullptr, *pool = nullptr;
    float *scores = nullptr, *sorted_scores = nullptr, *logits = nullptr;
    float *partial = nullptr, *maxima = nullptr, *sums = nullptr, *output = nullptr;

    Storage(int device, Shape shape) : device(device), shape(shape) {}

    size_t query_width() const { return shape.heads * shape.head_dim; }
    size_t kv_width() const { return shape.kv_heads * shape.head_dim; }
    size_t index_width() const { return shape.index_heads * shape.index_dim; }
    size_t max_blocks() const { return shape.capacity / shape.block_size; }
    size_t scored_blocks() const { return max_blocks() > shape.block_budget ? max_blocks() : 0; }
    size_t max_selected() const {
        return std::min(shape.capacity, (shape.block_budget + 1) * shape.block_size - 1);
    }

    ~Storage() {
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess ||
            (previous != device && cudaSetDevice(device) != cudaSuccess))
            return;
        if (stream)
            cudaStreamDestroy(stream);
        cudaFree(sort_scratch);
        cudaFree(ids);
        cudaFree(arena);
        cudaFree(pools);
        cudaFree(values);
        cudaFree(keys);
        if (previous != device)
            cudaSetDevice(previous);
    }
};

Qwen4CudaQsaCache::Qwen4CudaQsaCache(int device, Shape s) : storage_(std::make_unique<Storage>(device, s)) {
    if (!s.capacity || s.capacity > (1u << 24) || !s.heads || s.heads > 64 || !s.kv_heads ||
        s.heads % s.kv_heads || !s.head_dim || s.head_dim > 256 || !s.index_heads ||
        s.index_heads > 16 || !s.index_dim || s.index_dim > 256 || s.block_size != 4 ||
        !s.block_budget || s.block_budget > (1u << 22) || !s.split_width)
        throw std::invalid_argument("invalid CUDA QSA geometry");
    auto& w = *storage_;
    const size_t splits = ceil_div(w.max_selected(), s.split_width);
    if (splits > 256)
        throw std::invalid_argument("invalid CUDA QSA split count");
    const DeviceScope current(device);
    check(cudaStreamCreateWithFlags(&w.stream, cudaStreamNonBlocking), "create CUDA QSA stream");
    check(cudaMalloc(&w.keys, s.capacity * w.kv_width() * sizeof(*w.keys)), "allocate CUDA QSA keys");
    check(cudaMalloc(&w.values, s.capacity * w.kv_width() * sizeof(*w.values)), "allocate CUDA QSA values");
    if (w.max_blocks())
        check(cudaMalloc(&w.pools, w.max_blocks() * s.index_dim * sizeof(*w.pools)), "allocate CUDA QSA pools");
    const size_t elements = 2 * w.query_width() + 2 * w.kv_width() + w.index_width() + s.index_dim +
                            2 * w.scored_blocks() + s.heads * (w.max_selected() + splits * (s.head_dim + 2));
    check(cudaMalloc(&w.arena, elements * sizeof(float)), "allocate CUDA QSA attention scratch");
    w.query = w.arena;
    w.key = w.query + w.query_width();
    w.value = w.key + w.kv_width();
    w.index_query = w.value + w.kv_width();
    w.pool = w.index_query + w.index_width();
    w.scores = w.pool + s.index_dim;
    w.sorted_scores = w.scores + w.scored_blocks();
    w.logits = w.sorted_scores + w.scored_blocks();
    w.partial = w.logits + s.heads * w.max_selected();
    w.maxima = w.partial + s.heads * splits * s.head_dim;
    w.sums = w.maxima + s.heads * splits;
    w.output = w.sums + s.heads * splits;
    if (w.scored_blocks()) {
        check(cudaMalloc(&w.ids, 2 * w.scored_blocks() * sizeof(unsigned)), "allocate CUDA QSA block IDs");
        unsigned* sorted_ids = w.ids + w.scored_blocks();
        size_t descending = 0, ascending = 0;
        check(cub::DeviceRadixSort::SortPairsDescending(nullptr, descending, w.scores, w.sorted_scores,
                                                       w.ids, sorted_ids, w.scored_blocks(), 0, 32, w.stream),
              "size CUDA QSA score sort");
        check(cub::DeviceRadixSort::SortKeys(nullptr, ascending, sorted_ids, w.ids, s.block_budget,
                                            0, 32, w.stream), "size CUDA QSA causal order sort");
        w.sort_bytes = std::max(descending, ascending);
        check(cudaMalloc(&w.sort_scratch, w.sort_bytes), "allocate CUDA QSA sort scratch");
    }
}

Qwen4CudaQsaCache::~Qwen4CudaQsaCache() = default;

std::vector<float> Qwen4CudaQsaCache::attend(size_t position, std::span<const float> query,
                                            std::span<const float> key, std::span<const float> value,
                                            std::span<const float> index_query, std::span<const float> new_pool,
                                            std::vector<size_t>* selected_ids, std::vector<float>* block_scores) {
    const auto& w = *storage_;
    const auto& s = w.shape;
    const size_t visible = position + 1, complete = visible / s.block_size;
    const bool sparse = complete > s.block_budget;
    const bool publish_pool = visible % s.block_size == 0;
    if (position >= s.capacity || query.size() != w.query_width() || key.size() != w.kv_width() ||
        value.size() != w.kv_width() || new_pool.size() != (publish_pool ? s.index_dim : 0) ||
        (sparse && index_query.size() != w.index_width()))
        throw std::invalid_argument("invalid CUDA QSA input shape or context");
    const size_t selected = sparse ? s.block_budget * s.block_size + visible % s.block_size : visible;
    const Selection selection{sparse ? w.ids : nullptr, s.block_size,
                              s.block_budget * s.block_size, complete * s.block_size};
    const size_t splits = ceil_div(selected, s.split_width);
    std::vector<float> output(w.query_width());
    std::vector<unsigned> selected_blocks(selected_ids && sparse ? s.block_budget : 0);
    if (block_scores)
        block_scores->resize(sparse ? complete : 0);
    const DeviceScope current(w.device);
    const auto upload = [&](float* target, std::span<const float> source) {
        check(cudaMemcpyAsync(target, source.data(), source.size_bytes(), cudaMemcpyHostToDevice, w.stream),
              "upload CUDA QSA input");
    };
    try {
        upload(w.query, query);
        upload(w.key, key);
        upload(w.value, value);
        if (publish_pool)
            upload(w.pool, new_pool);
        store_token<<<ceil_div(std::max(w.kv_width(), new_pool.size()), threads), threads, 0, w.stream>>>(
            w.keys, w.values, w.pools, w.key, w.value, w.pool, position, s.capacity, w.kv_width(),
            publish_pool ? complete - 1 : 0, new_pool.size());
        check(cudaGetLastError(), "store CUDA QSA token and index pool");
        if (sparse) {
            upload(w.index_query, index_query);
            score_blocks<<<ceil_div(complete, threads), threads, 0, w.stream>>>(
                w.index_query, w.pools, w.scores, w.ids, complete, s.index_heads, s.index_dim,
                std::sqrt(static_cast<float>(s.index_dim)));
            check(cudaGetLastError(), "score CUDA QSA blocks");
            unsigned* sorted_ids = w.ids + w.scored_blocks();
            size_t bytes = w.sort_bytes;
            // Stable score sorting preserves the lower block ID on equal scores.
            check(cub::DeviceRadixSort::SortPairsDescending(w.sort_scratch, bytes, w.scores, w.sorted_scores,
                                                           w.ids, sorted_ids, complete, 0, 32, w.stream),
                  "sort CUDA QSA block candidates");
            bytes = w.sort_bytes;
            check(cub::DeviceRadixSort::SortKeys(w.sort_scratch, bytes, sorted_ids, w.ids, s.block_budget,
                                                0, 32, w.stream), "sort retained CUDA QSA blocks by position");
        }
        const size_t group = s.heads / s.kv_heads;
        const float scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
        const dim3 logit_grid(ceil_div(selected, threads), s.heads);
        attention_logits<<<logit_grid, threads, 0, w.stream>>>(
            w.query, w.keys, w.logits, selection, selected, s.capacity, s.head_dim, group, scale);
        check(cudaGetLastError(), "compute CUDA QSA logits");
        const dim3 split_grid(splits, s.heads);
        attend_splits<<<split_grid, s.head_dim, 0, w.stream>>>(
            w.logits, w.values, w.partial, w.maxima, w.sums, selection, selected,
            s.split_width, s.head_dim, w.kv_width(), group);
        check(cudaGetLastError(), "compute CUDA QSA attention splits");
        merge_splits<<<s.heads, s.head_dim, splits * sizeof(float), w.stream>>>(
            w.partial, w.maxima, w.sums, w.output, splits, s.head_dim);
        check(cudaGetLastError(), "merge CUDA QSA attention splits");
        check(cudaMemcpyAsync(output.data(), w.output, output.size() * sizeof(float), cudaMemcpyDeviceToHost,
                              w.stream), "read CUDA QSA attention output");
        if (!selected_blocks.empty())
            check(cudaMemcpyAsync(selected_blocks.data(), w.ids, selected_blocks.size() * sizeof(unsigned),
                                  cudaMemcpyDeviceToHost, w.stream), "read CUDA QSA selected blocks");
        if (block_scores && sparse)
            check(cudaMemcpyAsync(block_scores->data(), w.scores, block_scores->size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, w.stream), "read CUDA QSA scores");
        check(cudaStreamSynchronize(w.stream), "finish CUDA QSA attention");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    if (selected_ids) {
        selected_ids->resize(selected);
        if (sparse) {
            auto next = selected_ids->begin();
            for (auto block : selected_blocks) {
                std::iota(next, next + s.block_size, size_t(block) * s.block_size);
                next += s.block_size;
            }
            std::iota(next, selected_ids->end(), complete * s.block_size);
        } else {
            std::iota(selected_ids->begin(), selected_ids->end(), size_t{0});
        }
    }
    return output;
}

} // namespace sm120
