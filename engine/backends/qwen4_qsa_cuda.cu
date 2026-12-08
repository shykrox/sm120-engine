#include "qwen4_qsa_cuda.hpp"
#include "qwen4_qsa_tree_forward.cuh"

#ifdef SM120_F007_QSA_TRACE
#include "../runtime/qwen4_qsa_trace.hpp"
#endif

#include <cub/device/device_radix_sort.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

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

void decode_selection(std::vector<size_t>& selected, std::span<const unsigned> blocks,
                      size_t visible, size_t block_size) {
    if (blocks.empty()) {
        selected.resize(visible);
        std::iota(selected.begin(), selected.end(), size_t{0});
        return;
    }
    const size_t tail = visible % block_size;
    selected.resize(blocks.size() * block_size + tail);
    auto next = selected.begin();
    for (const auto block : blocks) {
        std::iota(next, next + block_size, size_t(block) * block_size);
        next += block_size;
    }
    std::iota(next, selected.end(), visible - tail);
}

__device__ float round_bf16(float value) {
    return __bfloat162float(__float2bfloat16_rn(value));
}

__device__ float round_fp16(float value) {
    return __half2float(__float2half_rn(value));
}

enum class RowType { attention, pool, index_query };

// Each lane owns one dimension. Keep the CPU reference's ordered RMS sum
// and its two rounding points around the text-only rotary transform.
__global__ void prepare_rows(const float* input, const float* norm, const float* frequencies,
                             float* output, size_t width, size_t pairs, size_t position,
                             float epsilon, RowType type, int* invalid) {
    const size_t row = blockIdx.x, dim = threadIdx.x;
    input += row * width;
    output += row * width;
    __shared__ float inverse;
    __shared__ float normalized[256];
    if (dim == 0) {
        float squares = 0;
        for (size_t i = 0; i < width; ++i)
            squares = __fadd_rn(squares, __fmul_rn(input[i], input[i]));
        inverse = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(squares, float(width)), epsilon)));
    }
    __syncthreads();
    float value = __fmul_rn(input[dim], __fmul_rn(inverse, __fadd_rn(1.0f, norm[dim])));
    normalized[dim] = type == RowType::attention ? round_bf16(value) : value;
    __syncthreads();
    value = normalized[dim];
    if (dim < 2 * pairs) {
        const size_t pair = dim < pairs ? dim : dim - pairs;
        // The angle is formed in FP32 before evaluation, as in the CPU path.
        const double angle = __fmul_rn(float(position), frequencies[pair]);
        double sine64, cosine64;
        sincos(angle, &sine64, &cosine64);
        const float cosine = float(cosine64), sine = float(sine64);
        const float other = normalized[dim < pairs ? dim + pairs : pair];
        const float scaled = __fmul_rn(value, cosine), cross = __fmul_rn(other, sine);
        value = dim < pairs ? __fsub_rn(scaled, cross) : __fadd_rn(scaled, cross);
    }
    if (type != RowType::index_query)
        value = round_bf16(value);
    if (type != RowType::attention)
        value = round_fp16(value);
    if (!isfinite(value))
        atomicExch(invalid, 1);
    output[dim] = value;
}

// Write only the tentative token. A completed pool can be rebuilt from
// the four visible raw keys, even after rolling back across a block boundary.
__global__ void append_index_key(const float* input, float* raw, float* pool, size_t position,
                                 size_t width, size_t block_size, bool publish, int* invalid) {
    const size_t dim = threadIdx.x;
    const float key = input[dim];
    raw[position * width + dim] = key;
    if (publish) {
        float sum = 0.0f;
        for (size_t i = position + 1 - block_size; i < position; ++i)
            sum = __fadd_rn(sum, raw[i * width + dim]);
        sum = __fadd_rn(sum, key);
        pool[dim] = round_bf16(__fdiv_rn(sum, float(block_size)));
    }
    if (!isfinite(key))
        atomicExch(invalid, 1);
}

__global__ void gate_output(float* output, const float* gate, size_t size, const int* invalid) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size) {
        if (*invalid) {
            output[i] = CUDART_NAN_F;
        } else {
            const float exponential = float(exp(-double(gate[i])));
            output[i] = round_bf16(__fdiv_rn(output[i], __fadd_rn(1.0f, exponential)));
        }
    }
}

__global__ void store_token(__nv_bfloat16* keys, __half* values, __half* pools,
                            const float* key, const float* value, const float* pool,
                            size_t position, size_t capacity, size_t kv_width,
                            size_t pool_position, size_t pool_width, int* invalid) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < kv_width) {
        keys[i * capacity + position] = __float2bfloat16_rn(key[i]);
        values[position * kv_width + i] = __float2half_rn(value[i]);
        if (invalid && !isfinite(__half2float(values[position * kv_width + i])))
            atomicExch(invalid, 1);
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

struct TreeCommitPath { unsigned slots[8]; size_t count; };

__global__ void check_owned_tree_path(const int* status, int* invalid, TreeCommitPath path) {
    if (threadIdx.x == 0) {
        int result = 0;
        for (size_t i = 0; i < path.count; ++i) result |= status[path.slots[i]];
        *invalid = result;
    }
}

__global__ void commit_tree_rows(__nv_bfloat16* keys, __half* values, __half* pools, float* raw,
                                 const __nv_bfloat16* node_keys, const __half* node_values,
                                 const __half* node_pools, const float* node_raw,
                                 size_t prefix, size_t capacity, size_t nodes, size_t kv_width,
                                 size_t index_dim, TreeCommitPath path) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    const size_t total=path.count*(kv_width+index_dim);
    if (i>=total) return;
    const size_t row=i/(kv_width+index_dim), dim=i%(kv_width+index_dim);
    const size_t slot=path.slots[row], position=prefix+row;
    if (dim<kv_width) {
        keys[dim*capacity+position]=node_keys[dim*nodes+slot];
        values[position*kv_width+dim]=node_values[slot*kv_width+dim];
    } else {
        const size_t d=dim-kv_width;
        raw[position*index_dim+d]=node_raw[slot*index_dim+d];
        if ((position+1)%4==0)
            pools[(position/4)*index_dim+d]=node_pools[slot*index_dim+d];
    }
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
    float *raw_index = nullptr, *frequency = nullptr;
    float *q_norm = nullptr, *k_norm = nullptr, *iq_norm = nullptr, *ik_norm = nullptr;
    size_t pairs = 0;
    float epsilon = 0.0f;
    int* invalid = nullptr;
    std::shared_ptr<int> tree_identity = std::make_shared<int>(0);
    uint64_t tree_epoch = 1;
    uint64_t tree_version = 1;
    bool tree_borrowed = false;
    uint64_t tree_borrow_epoch = 0;
    size_t tree_borrow_prefix = 0;
    cudaEvent_t ready = nullptr;
    cudaStream_t tree_scratch_stream = nullptr;
    cudaEvent_t tree_scratch_input = nullptr;
    std::vector<void*> tree_scratch_buffers;
    std::vector<size_t> tree_scratch_sizes;
    std::vector<std::shared_ptr<OwnedStorage>> tree_suffix_pool;
#ifdef SM120_F007_QSA_TRACE
    float* trace_rows = nullptr;
    size_t captured_position = size_t(-1);
#endif

    Storage(int device, Shape shape) : device(device), shape(shape) {}

    size_t query_width() const { return shape.heads * shape.head_dim; }
    size_t kv_width() const { return shape.kv_heads * shape.head_dim; }
    size_t index_width() const { return shape.index_heads * shape.index_dim; }
    size_t max_blocks() const { return shape.capacity / shape.block_size; }
    size_t scored_blocks() const { return max_blocks() > shape.block_budget ? max_blocks() : 0; }
    size_t max_selected() const {
        return std::min(shape.capacity, (shape.block_budget + 1) * shape.block_size - 1);
    }

    void enqueue_attention(size_t position, const float* current_value, bool device_input) const;

    ~Storage() {
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess ||
            (previous != device && cudaSetDevice(device) != cudaSuccess))
            return;
        if (tree_scratch_stream) cudaStreamSynchronize(tree_scratch_stream);
        for (auto ptr : tree_scratch_buffers) if (ptr) cudaFree(ptr);
        if (tree_scratch_input) cudaEventDestroy(tree_scratch_input);
        if (tree_scratch_stream) cudaStreamDestroy(tree_scratch_stream);
        if (stream)
            cudaStreamDestroy(stream);
        if (ready)
            cudaEventDestroy(ready);
        cudaFree(invalid);
        cudaFree(frequency);
        cudaFree(raw_index);
#ifdef SM120_F007_QSA_TRACE
        cudaFree(trace_rows);
#endif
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

struct Qwen4CudaQsaCache::OwnedStorage {
    int device = -1;
    const void* owner = nullptr;
    std::weak_ptr<int> identity;
    uint64_t version = 0;
    size_t prefix = 0, nodes = 0;
    std::array<int, 8> parents{};
    void *keys = nullptr, *values = nullptr, *pools = nullptr, *raw = nullptr, *invalid = nullptr, *gated = nullptr;
    size_t gated_size = 0;
    std::array<size_t, 6> capacities{};
    bool pooled = false, gated_borrowed = false, consumer_pending = false;
    cudaStream_t consumer_stream = nullptr;
    cudaEvent_t consumer_ready = nullptr;
    cudaEvent_t ready = nullptr;
    ~OwnedStorage() {
        int prior = 0;
        if (cudaGetDevice(&prior) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return;
        if (gated_borrowed) cudaDeviceSynchronize();
        if (consumer_pending && consumer_ready) cudaEventSynchronize(consumer_ready);
        if (ready) cudaEventSynchronize(ready);
        if (consumer_ready) cudaEventDestroy(consumer_ready);
        if (consumer_stream) cudaStreamDestroy(consumer_stream);
        cudaFree(keys); cudaFree(values); cudaFree(pools); cudaFree(raw); cudaFree(invalid); cudaFree(gated);
        if (ready) cudaEventDestroy(ready);
        cudaSetDevice(prior);
    }
};

bool Qwen4CudaQsaCache::OwnedTreeSuffix::matches(size_t prefix, std::span<const int> parents) const noexcept {
    return storage_ && storage_->prefix == prefix && parents.size() == storage_->nodes &&
           std::equal(parents.begin(), parents.end(), storage_->parents.begin());
}

Qwen4DeviceActivation Qwen4CudaQsaCache::OwnedTreeSuffix::gated() const {
    if (!storage_ || !storage_->gated || !storage_->ready) throw std::logic_error("missing QSA gated activation");
    if (storage_->pooled) {
        if (storage_->gated_borrowed) throw std::logic_error("QSA gated activation already borrowed");
        storage_->gated_borrowed = true;
    }
    return {static_cast<const float*>(storage_->gated), storage_->gated_size, storage_->device, storage_->ready};
}

void Qwen4CudaQsaCache::OwnedTreeSuffix::finish_gated(Qwen4DeviceActivation consumer) const {
    if (!storage_ || !storage_->pooled) return;
    auto& w = *storage_;
    if (!w.gated_borrowed || !consumer.ready || consumer.device != w.device)
        throw std::invalid_argument("invalid QSA gated consumer");
    const DeviceScope current(w.device);
    if (!w.consumer_stream) check(cudaStreamCreateWithFlags(&w.consumer_stream, cudaStreamNonBlocking), "create QSA consumer stream");
    if (!w.consumer_ready) check(cudaEventCreateWithFlags(&w.consumer_ready, cudaEventDisableTiming), "create QSA consumer event");
    check(cudaStreamWaitEvent(w.consumer_stream, static_cast<cudaEvent_t>(consumer.ready), 0), "wait QSA gated consumer");
    check(cudaEventRecord(w.consumer_ready, w.consumer_stream), "record QSA gated consumer");
    w.consumer_pending = true;
    w.gated_borrowed = false;
}

void Qwen4CudaQsaCache::OwnedTreeSuffix::cancel_gated_after_sync() const noexcept {
    if (storage_ && storage_->pooled) storage_->gated_borrowed = false;
}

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
#ifdef SM120_F023D5_TREE
extern "C" size_t qwen4_test_device_free_bytes(int device) {
    DeviceScope current(device);
    size_t free = 0, total = 0;
    check(cudaMemGetInfo(&free, &total), "query QSA transaction free memory");
    return free;
}
#endif


Qwen4CudaQsaCache::TreeHostResult Qwen4CudaQsaCache::tree_forward_host(
    size_t prefix, std::span<const int> parents, std::span<const size_t> positions,
    std::span<const std::vector<float>> projections) {
    return tree_forward_impl(prefix, parents, positions, projections, {});
}

Qwen4CudaQsaCache::TreeHostResult Qwen4CudaQsaCache::tree_forward_device(
    size_t prefix, std::span<const int> parents, std::span<const size_t> positions,
    std::span<const Qwen4DeviceActivation> projections) {
    return tree_forward_impl(prefix, parents, positions, {}, projections);
}

Qwen4CudaQsaCache::OwnedTreeSuffix Qwen4CudaQsaCache::tree_forward_owned(
    size_t prefix, std::span<const int> parents, std::span<const size_t> positions,
    std::span<const Qwen4DeviceActivation> projections) {
    OwnedTreeSuffix owned;
    (void)tree_forward_impl(prefix, parents, positions, {}, projections, &owned);
    return owned;
}

Qwen4CudaQsaCache::TreeHostResult Qwen4CudaQsaCache::tree_forward_impl(
    size_t prefix, std::span<const int> parents, std::span<const size_t> positions,
    std::span<const std::vector<float>> projections, std::span<const Qwen4DeviceActivation> device_projections,
    OwnedTreeSuffix* owned) {
    auto& w = *storage_;
    const DeviceScope current(w.device);
    const size_t count = device_projections.empty() ? projections.size() : device_projections.size();
    if ((!projections.empty() && !device_projections.empty()) || parents.empty() || parents.size() > 8 || parents.size() != positions.size() ||
        count < 5 || count > 6 || !w.frequency || !w.ready)
        throw std::invalid_argument("invalid QSA host tree inputs");
    const size_t n = parents.size(), qw = w.query_width(), kv = w.kv_width(), iw = w.index_width();
    const std::array widths{qw, kv, kv, qw, w.shape.index_dim, iw};
    for (size_t i = 0; i < count; ++i)
        if (device_projections.empty() ? projections[i].size() != n * widths[i] :
            (!device_projections[i].data || !device_projections[i].ready || device_projections[i].device != w.device ||
             device_projections[i].size != n * widths[i]))
            throw std::invalid_argument("invalid QSA tree projection shape or device");
    struct Scratch {
        std::vector<void*> allocations;
        cudaStream_t stream = nullptr;
        cudaEvent_t ready = nullptr, input_ready = nullptr;
        bool persistent = false, pooled_ready = false;
        ~Scratch() {
            if (stream) cudaStreamSynchronize(stream);
            if (!persistent) for (auto ptr : allocations) cudaFree(ptr);
            if (ready && !pooled_ready) cudaEventDestroy(ready);
            if (!persistent && input_ready) cudaEventDestroy(input_ready);
            if (!persistent && stream) cudaStreamDestroy(stream);
        }
    } scratch;
    scratch.persistent = owned && std::getenv("SM120_F023D9B5_SCRATCH");
    const bool use_pool = scratch.persistent && std::getenv("SM120_F023D9B5_POOL");
    std::shared_ptr<OwnedStorage> pooled;
    if (use_pool) {
        for (auto& candidate : w.tree_suffix_pool) {
            if (candidate.use_count() != 1 || candidate->gated_borrowed) continue;
            if (candidate->consumer_pending) {
                const auto status = cudaEventQuery(candidate->consumer_ready);
                if (status == cudaErrorNotReady) continue;
                check(status, "query QSA gated consumer");
                candidate->consumer_pending = false;
            }
            pooled = candidate; break;
        }
        if (!pooled) {
            if (w.tree_suffix_pool.size() >= 4) throw std::runtime_error("QSA tree suffix pool exhausted");
            pooled = std::make_shared<OwnedStorage>(); pooled->device = w.device; pooled->pooled = true;
            w.tree_suffix_pool.push_back(pooled);
        }
        if (!pooled->ready) check(cudaEventCreateWithFlags(&pooled->ready, cudaEventDisableTiming), "create pooled QSA suffix event");
        scratch.ready = pooled->ready; scratch.pooled_ready = true;
    }
    size_t scratch_slot = 0;
    auto allocate = [&](size_t bytes) -> void* {
        if (!scratch.persistent) {
            if (!bytes) return nullptr;
            void* ptr = nullptr;
            check(cudaMalloc(&ptr, bytes), "allocate QSA tree workspace");
            scratch.allocations.push_back(ptr);
            return ptr;
        }
        const size_t slot = scratch_slot++;
        if (slot >= w.tree_scratch_buffers.size()) {
            w.tree_scratch_sizes.resize(slot + 1, 0);
            w.tree_scratch_buffers.resize(slot + 1, nullptr);
        }
        if (!bytes) return nullptr;
        if (w.tree_scratch_sizes[slot] < bytes) {
            if (w.tree_scratch_buffers[slot]) check(cudaFree(w.tree_scratch_buffers[slot]), "resize QSA tree scratch");
            w.tree_scratch_buffers[slot] = nullptr; w.tree_scratch_sizes[slot] = 0;
            check(cudaMalloc(&w.tree_scratch_buffers[slot], bytes), "allocate persistent QSA tree scratch");
            w.tree_scratch_sizes[slot] = bytes;
        }
        auto ptr = w.tree_scratch_buffers[slot];
        scratch.allocations.push_back(ptr);
        return ptr;
    };
    if (scratch.persistent) {
        if (!w.tree_scratch_stream) check(cudaStreamCreateWithFlags(&w.tree_scratch_stream, cudaStreamNonBlocking), "create persistent QSA tree stream");
        if (!w.tree_scratch_input) check(cudaEventCreateWithFlags(&w.tree_scratch_input, cudaEventDisableTiming), "create persistent QSA tree input event");
        scratch.stream = w.tree_scratch_stream; scratch.input_ready = w.tree_scratch_input;
    } else {
        check(cudaStreamCreateWithFlags(&scratch.stream, cudaStreamNonBlocking), "create QSA tree stream");
        check(cudaEventCreateWithFlags(&scratch.input_ready, cudaEventDisableTiming), "create QSA tree input event");
    }
    if (!scratch.ready) check(cudaEventCreateWithFlags(&scratch.ready, cudaEventDisableTiming), "create QSA tree event");
    const auto sizes = qwen4_qsa_tree_forward_sizes(w.shape, prefix, parents, positions, scratch.stream);
    if (sizes.sparse_stride && count != 6)
        throw std::invalid_argument("QSA tree sparse query missing");
    auto f = [&](size_t count) { return static_cast<float*>(allocate(count * sizeof(float))); };
    auto h = [&](size_t count) { return static_cast<__half*>(allocate(count * sizeof(__half))); };
    auto b = [&](size_t count) { return static_cast<__nv_bfloat16*>(allocate(count * sizeof(__nv_bfloat16))); };
    auto u = [&](size_t count) { return static_cast<unsigned*>(allocate(count * sizeof(unsigned))); };
    std::vector<Qwen4DeviceActivation> operands;
    for (const auto& row : projections) {
        auto ptr = f(row.size());
        check(cudaMemcpyAsync(ptr, row.data(), row.size() * sizeof(float), cudaMemcpyHostToDevice, scratch.stream),
              "upload QSA tree projection");
        operands.push_back({ptr, row.size(), w.device, scratch.input_ready});
    }
    if (!device_projections.empty()) operands.assign(device_projections.begin(), device_projections.end());
    check(cudaEventRecord(scratch.input_ready, scratch.stream), "publish QSA tree projections");
    const size_t entries = n * sizes.sparse_stride;
    auto reserve_suffix = [&](void*& ptr, size_t index, size_t bytes) -> void* {
        if (!pooled) return allocate(bytes);
        if (pooled->capacities[index] < bytes) {
            if (ptr) check(cudaFree(ptr), "resize pooled QSA suffix");
            ptr = nullptr; pooled->capacities[index] = 0;
            check(cudaMalloc(&ptr, bytes), "allocate pooled QSA suffix");
            pooled->capacities[index] = bytes;
        }
        return ptr;
    };
    auto suffix_key = [&] { return static_cast<__nv_bfloat16*>(pooled ? reserve_suffix(pooled->keys, 0, n*kv*sizeof(__nv_bfloat16)) : b(n*kv)); };
    auto suffix_value = [&] { return static_cast<__half*>(pooled ? reserve_suffix(pooled->values, 1, n*kv*sizeof(__half)) : h(n*kv)); };
    auto suffix_raw = [&] { return static_cast<float*>(pooled ? reserve_suffix(pooled->raw, 2, n*w.shape.index_dim*sizeof(float)) : f(n*w.shape.index_dim)); };
    auto suffix_pools = [&] { return static_cast<__half*>(pooled ? reserve_suffix(pooled->pools, 3, n*w.shape.index_dim*sizeof(__half)) : h(n*w.shape.index_dim)); };
    auto suffix_invalid = [&] { return static_cast<int*>(pooled ? reserve_suffix(pooled->invalid, 4, n*sizeof(int)) : allocate(n*sizeof(int))); };
    auto suffix_gated = [&] { return static_cast<float*>(pooled ? reserve_suffix(pooled->gated, 5, n*qw*sizeof(float)) : f(n*qw)); };
    Qwen4QsaTreeForwardWorkspace workspace{
        {f(n * qw), suffix_key(), suffix_value(), f(n * iw), suffix_raw(), suffix_pools(), suffix_invalid()},
        {f(entries), f(entries), u(entries), u(entries), allocate(sizes.sparse_sort_bytes), sizes.sparse_sort_bytes},
        suffix_gated(), f(sizes.attention_floats), sizes.attention_floats, entries, scratch.ready};
    check(cudaMemsetAsync(workspace.prepared.pools, 0, n * w.shape.index_dim * sizeof(__half), scratch.stream),
          "initialize QSA tree pools");
    if (entries) check(cudaMemsetAsync(workspace.sparse.block_ids, 0, entries * sizeof(unsigned), scratch.stream),
                       "initialize QSA tree selection");
    auto prefix_view = tree_prefix_view(prefix);
    bool borrowed = true;
    try {
        auto result = launch_qwen4_qsa_tree_forward(scratch.stream, w.shape,
            {w.frequency, w.q_norm, w.k_norm, w.iq_norm, w.ik_norm, w.pairs, w.epsilon},
            prefix_view, parents, positions, operands, workspace);
        TreeHostResult host;
        if (owned) {
            auto saved = pooled ? pooled : std::make_shared<OwnedStorage>();
            saved->device = w.device; saved->owner = prefix_view.owner; saved->identity = w.tree_identity;
            saved->version = prefix_view.version; saved->prefix = prefix; saved->nodes = n;
            std::ranges::copy(parents, saved->parents.begin());
            check(cudaStreamSynchronize(scratch.stream), "finish owned QSA tree forward");
            finish_tree_read(prefix_view, scratch.ready); borrowed = false;
            auto transfer = [&](void* ptr) {
                auto it = std::find(scratch.allocations.begin(), scratch.allocations.end(), ptr);
                if (it == scratch.allocations.end()) throw std::logic_error("QSA allocation ownership lost");
                scratch.allocations.erase(it);
                if (scratch.persistent) {
                    const auto found = std::find(w.tree_scratch_buffers.begin(), w.tree_scratch_buffers.end(), ptr);
                    if (found == w.tree_scratch_buffers.end()) throw std::logic_error("persistent QSA allocation ownership lost");
                    const auto slot = size_t(found - w.tree_scratch_buffers.begin());
                    w.tree_scratch_buffers[slot] = nullptr; w.tree_scratch_sizes[slot] = 0;
                }
                return ptr;
            };
            if (!pooled) {
                saved->keys = transfer(workspace.prepared.key);
                saved->values = transfer(workspace.prepared.value);
                saved->pools = transfer(workspace.prepared.pools);
                saved->raw = transfer(workspace.prepared.raw_index);
                saved->invalid = transfer(workspace.prepared.invalid);
                saved->gated = transfer(workspace.output);
                saved->ready = std::exchange(scratch.ready, nullptr);
            }
            saved->gated_size = n * qw;
            owned->storage_ = std::move(saved);
            return host;
        }
        host.gated.resize(n * qw);
        check(cudaMemcpyAsync(host.gated.data(), result.gated.data, host.gated.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, scratch.stream), "read QSA tree output");
        host.keys.resize(n * kv);
        host.values.resize(n * kv);
        host.pools.resize(n * w.shape.index_dim);
        host.raw_index.resize(n * w.shape.index_dim);
        check(cudaMemcpyAsync(host.keys.data(), workspace.prepared.key, host.keys.size() * sizeof(uint16_t),
                              cudaMemcpyDeviceToHost, scratch.stream), "read QSA tree keys");
        check(cudaMemcpyAsync(host.values.data(), workspace.prepared.value, host.values.size() * sizeof(uint16_t),
                              cudaMemcpyDeviceToHost, scratch.stream), "read QSA tree values");
        check(cudaMemcpyAsync(host.pools.data(), workspace.prepared.pools, host.pools.size() * sizeof(uint16_t),
                              cudaMemcpyDeviceToHost, scratch.stream), "read QSA tree pools");
        check(cudaMemcpyAsync(host.raw_index.data(), workspace.prepared.raw_index, host.raw_index.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, scratch.stream), "read QSA tree raw indices");
        host.selected_stride = sizes.sparse_stride;
        host.selected_blocks.resize(entries);
        if (entries) check(cudaMemcpyAsync(host.selected_blocks.data(), workspace.sparse.block_ids,
            entries * sizeof(unsigned), cudaMemcpyDeviceToHost, scratch.stream), "read QSA tree selection");
        std::vector<int> invalid(n);
        check(cudaMemcpyAsync(invalid.data(), workspace.prepared.invalid, n * sizeof(int),
                              cudaMemcpyDeviceToHost, scratch.stream), "read QSA tree status");
        check(cudaStreamSynchronize(scratch.stream), "finish QSA tree workspace");
        finish_tree_read(prefix_view, scratch.ready);
        borrowed = false;
        if (std::ranges::any_of(invalid, [](int value) { return value != 0; }))
            throw std::runtime_error("invalid QSA tree result");
        return host;
    } catch (...) {
        cudaStreamSynchronize(scratch.stream);
        if (borrowed) {
            // Publish a completed event even if validation failed before the launch.
            if (cudaEventRecord(scratch.ready, scratch.stream) == cudaSuccess)
                finish_tree_read(prefix_view, scratch.ready);
        }
        throw;
    }
}



void Qwen4CudaQsaCache::commit_tree_host(size_t prefix, std::span<const int> parents,
                                        std::span<const size_t> path, const TreeHostResult& suffix) {
    auto& w = *storage_;
    const DeviceScope current(w.device);
    const size_t n = parents.size(), kv = w.kv_width(), dim = w.shape.index_dim;
    if (!n || n > 8 || suffix.keys.size() != n * kv || suffix.values.size() != n * kv ||
        suffix.pools.size() != n * dim || suffix.raw_index.size() != n * dim)
        throw std::invalid_argument("invalid QSA host tree suffix");
    struct Scratch {
        std::vector<void*> allocations;
        cudaStream_t stream = nullptr;
        cudaEvent_t ready = nullptr;
        ~Scratch() {
            if (stream) cudaStreamSynchronize(stream);
            for (auto ptr : allocations) cudaFree(ptr);
            if (ready) cudaEventDestroy(ready);
            if (stream) cudaStreamDestroy(stream);
        }
    } scratch;
    scratch.allocations.reserve(5);
    auto upload = [&](const void* input, size_t bytes) -> void* {
        void* ptr = nullptr;
        check(cudaMalloc(&ptr, bytes), "allocate QSA tree commit suffix");
        scratch.allocations.push_back(ptr);
        check(cudaMemcpyAsync(ptr, input, bytes, cudaMemcpyHostToDevice, scratch.stream),
              "upload QSA tree commit suffix");
        return ptr;
    };
    check(cudaStreamCreateWithFlags(&scratch.stream, cudaStreamNonBlocking), "create QSA tree commit stream");
    check(cudaEventCreateWithFlags(&scratch.ready, cudaEventDisableTiming), "create QSA tree commit event");
    auto* keys = upload(suffix.keys.data(), suffix.keys.size() * sizeof(uint16_t));
    auto* values = upload(suffix.values.data(), suffix.values.size() * sizeof(uint16_t));
    auto* pools = upload(suffix.pools.data(), suffix.pools.size() * sizeof(uint16_t));
    auto* raw = static_cast<float*>(upload(suffix.raw_index.data(), suffix.raw_index.size() * sizeof(float)));
    const std::array<int, 8> zero{};
    auto* status = static_cast<int*>(upload(zero.data(), n * sizeof(int)));
    check(cudaEventRecord(scratch.ready, scratch.stream), "publish QSA tree commit suffix");
    const auto view = tree_prefix_view(prefix);
    Qwen4QsaTreeCommitView committed{keys, values, pools, raw, status, n, prefix,
                                    view.epoch, view.owner, view.device, scratch.ready};
    std::ranges::copy(parents, committed.parents.begin());
    try {
        commit_tree(prefix, parents, path, committed);
    } catch (...) {
        cudaStreamSynchronize(scratch.stream);
        if (w.tree_borrowed) finish_tree_read(view, scratch.ready);
        throw;
    }
}

Qwen4QsaTreePrefixView Qwen4CudaQsaCache::tree_prefix_view(size_t prefix) {
    auto& w=*storage_;
    if (!w.ready || !w.raw_index || prefix>w.shape.capacity || w.tree_borrowed)
        throw std::invalid_argument("invalid CUDA QSA tree prefix");
    const DeviceScope current(w.device);
    check(cudaEventRecord(w.ready,w.stream),"publish CUDA QSA tree prefix");
    w.tree_borrowed=true;
    w.tree_borrow_epoch=w.tree_epoch;
    w.tree_borrow_prefix=prefix;
    return {w.keys, w.values, w.pools, w.raw_index, prefix, w.tree_epoch, &w, w.device, w.ready,
            w.shape, w.pairs, w.epsilon, w.tree_version};
}

void Qwen4CudaQsaCache::invalidate_tree_views() noexcept { ++storage_->tree_epoch; ++storage_->tree_version; }

void Qwen4CudaQsaCache::finish_tree_read(Qwen4QsaTreePrefixView view, void* consumer_ready) {
    auto& w=*storage_;
    if (!w.tree_borrowed || view.owner!=&w || view.device!=w.device ||
        view.epoch!=w.tree_borrow_epoch || view.prefix!=w.tree_borrow_prefix || !consumer_ready)
        throw std::invalid_argument("invalid CUDA QSA tree read completion");
    const DeviceScope current(w.device);
    check(cudaStreamWaitEvent(w.stream,static_cast<cudaEvent_t>(consumer_ready),0),
          "join CUDA QSA tree reader");
    w.tree_borrowed=false;
    ++w.tree_epoch;
}

void Qwen4CudaQsaCache::validate_tree_owned(const OwnedTreeSuffix& suffix, size_t prefix,
                                                std::span<const int> parents, std::span<const size_t> path) const {
    const auto& w = *storage_; const auto saved = suffix.storage_;
    if (!saved || saved->identity.lock() != w.tree_identity || saved->owner != &w ||
        saved->device != w.device || saved->version != w.tree_version || w.tree_borrowed ||
        !saved->ready || !suffix.matches(prefix, parents) || path.empty() ||
        path.size() > saved->nodes || path[0] != 0 || prefix > w.shape.capacity ||
        path.size() > w.shape.capacity - prefix)
        throw std::invalid_argument("stale or foreign owned QSA suffix");
    for (size_t i = 0; i < path.size(); ++i)
        if (path[i] >= saved->nodes || (i && saved->parents[path[i]] != int(path[i-1])))
            throw std::invalid_argument("invalid owned QSA commit ancestry");
}

void Qwen4CudaQsaCache::commit_tree_owned(const OwnedTreeSuffix& suffix, std::span<const size_t> path) {
    auto& w = *storage_;
    const auto saved = suffix.storage_;
    if (!saved || saved->identity.lock() != w.tree_identity || saved->owner != &w ||
        saved->device != w.device || saved->version != w.tree_version || w.tree_borrowed ||
        !saved->ready || path.empty() || path.size() > saved->nodes || path[0] != 0 ||
        saved->prefix > w.shape.capacity || path.size() > w.shape.capacity - saved->prefix)
        throw std::invalid_argument("stale or foreign owned QSA suffix");
    TreeCommitPath ordered{}; ordered.count = path.size();
    for (size_t i = 0; i < path.size(); ++i) {
        if (path[i] >= saved->nodes || (i && saved->parents[path[i]] != int(path[i-1])))
            throw std::invalid_argument("invalid owned QSA commit ancestry");
        ordered.slots[i] = unsigned(path[i]);
    }
    const DeviceScope current(w.device);
    ++w.tree_epoch; ++w.tree_version;
    int invalid = 0;
    try {
        check(cudaStreamWaitEvent(w.stream, saved->ready, 0), "wait owned QSA suffix");
        check_owned_tree_path<<<1,1,0,w.stream>>>(static_cast<const int*>(saved->invalid), w.invalid, ordered);
        check(cudaGetLastError(), "check owned QSA path status");
        check(cudaMemcpyAsync(&invalid, w.invalid, sizeof(int), cudaMemcpyDeviceToHost, w.stream),
              "read owned QSA path status");
        check(cudaStreamSynchronize(w.stream), "validate owned QSA status");
        if (invalid) throw std::runtime_error("invalid owned QSA node");
        const size_t total = path.size() * (w.kv_width() + w.shape.index_dim);
        commit_tree_rows<<<ceil_div(total,threads),threads,0,w.stream>>>(w.keys,w.values,w.pools,w.raw_index,
            static_cast<const __nv_bfloat16*>(saved->keys),static_cast<const __half*>(saved->values),
            static_cast<const __half*>(saved->pools),static_cast<const float*>(saved->raw),
            saved->prefix,w.shape.capacity,saved->nodes,w.kv_width(),w.shape.index_dim,ordered);
        check(cudaGetLastError(), "launch owned QSA commit");
        check(cudaStreamSynchronize(w.stream), "finish owned QSA commit");
    } catch (...) { cudaStreamSynchronize(w.stream); throw; }
}

void Qwen4CudaQsaCache::commit_tree(size_t prefix, std::span<const int> parents,
                                   std::span<const size_t> path, Qwen4QsaTreeCommitView suffix) {
    auto& w=*storage_;
    if (!w.ready || !w.raw_index || !w.tree_borrowed || suffix.device!=w.device || !suffix.ready ||
        !suffix.keys || !suffix.values || !suffix.raw_index || !suffix.invalid ||
        parents.empty() || parents.size()>8 || suffix.nodes!=parents.size() || suffix.prefix!=prefix ||
        suffix.epoch!=w.tree_epoch || suffix.epoch!=w.tree_borrow_epoch ||
        suffix.owner!=&w || prefix!=w.tree_borrow_prefix ||
        parents[0]!=-1 || path.empty() || path.size()>parents.size() || path[0]!=0 ||
        prefix>w.shape.capacity || path.size()>w.shape.capacity-prefix)
        throw std::invalid_argument("invalid CUDA QSA tree commit");
    if (!std::equal(parents.begin(), parents.end(), suffix.parents.begin()))
        throw std::invalid_argument("CUDA QSA commit topology differs from the prepared suffix");
    for (size_t i=1;i<parents.size();++i)
        if (parents[i]<0 || size_t(parents[i])>=i)
            throw std::invalid_argument("invalid CUDA QSA tree topology");
    TreeCommitPath ordered{}; ordered.count=path.size();
    bool needs_pool=false;
    for (size_t i=0;i<path.size();++i) {
        if (path[i]>=parents.size() || (i && parents[path[i]]!=int(path[i-1])))
            throw std::invalid_argument("invalid CUDA QSA commit path");
        ordered.slots[i]=unsigned(path[i]);
        needs_pool |= (prefix+i+1)%4==0;
    }
    if (needs_pool && !suffix.pools) throw std::invalid_argument("missing CUDA QSA tree pools");
    const DeviceScope current(w.device);
    const auto validate=[&](const void* ptr) {
        if (!ptr) return;
        cudaPointerAttributes a{};
        check(cudaPointerGetAttributes(&a,ptr),"query CUDA QSA tree buffer");
        if (a.type!=cudaMemoryTypeDevice || a.device!=w.device)
            throw std::invalid_argument("CUDA QSA tree buffer belongs to another device");
        const auto address=reinterpret_cast<uintptr_t>(ptr);
        const auto inside=[&](const void* base,size_t bytes) {
            const auto start=reinterpret_cast<uintptr_t>(base);
            return base && address>=start && address-start<bytes;
        };
        if (inside(w.keys,w.kv_width()*w.shape.capacity*sizeof(__nv_bfloat16)) ||
            inside(w.values,w.kv_width()*w.shape.capacity*sizeof(__half)) ||
            inside(w.pools,w.max_blocks()*w.shape.index_dim*sizeof(__half)) ||
            inside(w.raw_index,w.shape.capacity*w.shape.index_dim*sizeof(float)))
            throw std::invalid_argument("CUDA QSA tree suffix aliases committed cache");
    };
    validate(suffix.keys); validate(suffix.values); validate(suffix.pools);
    validate(suffix.raw_index); validate(suffix.invalid);
    ++w.tree_epoch; // a retry must be derived from a fresh prefix view
    ++w.tree_version; // includes failed commits and potentially partial writes
    std::array<int,8> invalid{};
    bool joined=false;
    try {
        check(cudaStreamWaitEvent(w.stream,static_cast<cudaEvent_t>(suffix.ready),0),"wait CUDA QSA tree suffix");
        joined=true;
        check(cudaMemcpyAsync(invalid.data(),suffix.invalid,suffix.nodes*sizeof(int),cudaMemcpyDeviceToHost,w.stream),
              "read CUDA QSA tree status");
        check(cudaStreamSynchronize(w.stream),"validate CUDA QSA tree status");
        if (joined) w.tree_borrowed=false;
        for (size_t slot:path) if (invalid[slot]) throw std::runtime_error("invalid CUDA QSA tree node");
        const size_t total=path.size()*(w.kv_width()+w.shape.index_dim);
        commit_tree_rows<<<ceil_div(total,threads),threads,0,w.stream>>>(
            w.keys,w.values,w.pools,w.raw_index,static_cast<const __nv_bfloat16*>(suffix.keys),
            static_cast<const __half*>(suffix.values),static_cast<const __half*>(suffix.pools),
            suffix.raw_index,prefix,w.shape.capacity,suffix.nodes,w.kv_width(),w.shape.index_dim,ordered);
        check(cudaGetLastError(),"launch CUDA QSA tree commit");
        check(cudaStreamSynchronize(w.stream),"complete CUDA QSA tree commit");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        if (joined) w.tree_borrowed=false;
        throw;
    }
}

void Qwen4CudaQsaCache::Storage::enqueue_attention(
    size_t position, const float* current_value, bool device_input) const {
    const auto& s = shape;
    const size_t visible = position + 1, complete = visible / s.block_size;
    const bool sparse = complete > s.block_budget;
    const bool publish_pool = visible % s.block_size == 0;
    const size_t pool_width = publish_pool ? s.index_dim : 0;
    store_token<<<ceil_div(std::max(kv_width(), pool_width), threads), threads, 0, stream>>>(
        keys, values, pools, key, current_value, pool, position, s.capacity, kv_width(),
        publish_pool ? complete - 1 : 0, pool_width, device_input ? invalid : nullptr);
    check(cudaGetLastError(), "store CUDA QSA token and index pool");
    if (sparse) {
        score_blocks<<<ceil_div(complete, threads), threads, 0, stream>>>(
            index_query, pools, scores, ids, complete, s.index_heads, s.index_dim,
            std::sqrt(static_cast<float>(s.index_dim)));
        check(cudaGetLastError(), "score CUDA QSA blocks");
        unsigned* sorted_ids = ids + scored_blocks();
        size_t bytes = sort_bytes;
        // Stable score sorting preserves the lower block ID on equal scores.
        check(cub::DeviceRadixSort::SortPairsDescending(sort_scratch, bytes, scores, sorted_scores,
                                                       ids, sorted_ids, complete, 0, 32, stream),
              "sort CUDA QSA block candidates");
        bytes = sort_bytes;
        check(cub::DeviceRadixSort::SortKeys(sort_scratch, bytes, sorted_ids, ids, s.block_budget,
                                            0, 32, stream), "sort retained CUDA QSA blocks by position");
    }

    const size_t selected = sparse ? s.block_budget * s.block_size + visible % s.block_size : visible;
    const Selection selection{sparse ? ids : nullptr, s.block_size,
                              s.block_budget * s.block_size, complete * s.block_size};
    const size_t splits = ceil_div(selected, s.split_width);
    const size_t group = s.heads / s.kv_heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(s.head_dim));
    const dim3 logit_grid(ceil_div(selected, threads), s.heads);
    attention_logits<<<logit_grid, threads, 0, stream>>>(
        query, keys, logits, selection, selected, s.capacity, s.head_dim, group, scale);
    check(cudaGetLastError(), "compute CUDA QSA logits");
    const dim3 split_grid(splits, s.heads);
    attend_splits<<<split_grid, s.head_dim, 0, stream>>>(
        logits, values, partial, maxima, sums, selection, selected,
        s.split_width, s.head_dim, kv_width(), group);
    check(cudaGetLastError(), "compute CUDA QSA attention splits");
    merge_splits<<<s.heads, s.head_dim, splits * sizeof(float), stream>>>(
        partial, maxima, sums, output, splits, s.head_dim);
    check(cudaGetLastError(), "merge CUDA QSA attention splits");
}

void Qwen4CudaQsaCache::prepare_device(
    float epsilon, std::span<const float> frequencies, std::span<const float> query_norm,
    std::span<const float> key_norm, std::span<const float> index_query_norm,
    std::span<const float> index_key_norm) {
    auto& w = *storage_;
    const auto& s = w.shape;
    if (w.raw_index || !std::isfinite(epsilon) || epsilon <= 0 ||
        frequencies.empty() || 2 * frequencies.size() > std::min(s.head_dim, s.index_dim) ||
        query_norm.size() != s.head_dim || key_norm.size() != s.head_dim ||
        index_query_norm.size() != s.index_dim || index_key_norm.size() != s.index_dim)
        throw std::invalid_argument("invalid resident CUDA QSA preparation");
    const DeviceScope current(w.device);
    w.pairs = frequencies.size();
    w.epsilon = epsilon;
    check(cudaMalloc(&w.raw_index, s.capacity * s.index_dim * sizeof(float)), "allocate CUDA QSA raw index");
    check(cudaMalloc(&w.frequency, (w.pairs + 2 * (s.head_dim + s.index_dim)) * sizeof(float)),
          "allocate CUDA QSA norms and rotary frequencies");
    w.q_norm = w.frequency + w.pairs;
    w.k_norm = w.q_norm + s.head_dim;
    w.iq_norm = w.k_norm + s.head_dim;
    w.ik_norm = w.iq_norm + s.index_dim;
    const auto upload = [](float* target, std::span<const float> source) {
        check(cudaMemcpy(target, source.data(), source.size_bytes(), cudaMemcpyHostToDevice),
              "upload CUDA QSA preparation weights");
    };
    upload(w.frequency, frequencies);
    upload(w.q_norm, query_norm);
    upload(w.k_norm, key_norm);
    upload(w.iq_norm, index_query_norm);
    upload(w.ik_norm, index_key_norm);
    check(cudaMalloc(&w.invalid, sizeof(int)), "allocate CUDA QSA status");
    check(cudaEventCreateWithFlags(&w.ready, cudaEventDisableTiming), "create CUDA QSA output event");
}

Qwen4DeviceActivation Qwen4CudaQsaCache::attend_device(
    size_t position, std::span<const Qwen4DeviceActivation> projections
#ifdef SM120_F007_QSA_TRACE
    , bool capture
#endif
) {
    auto& w = *storage_;
    const auto& s = w.shape;
    const bool sparse = (position + 1) / s.block_size > s.block_budget;
    const bool publish_pool = (position + 1) % s.block_size == 0;
    if (!w.ready || w.tree_borrowed || position >= s.capacity || projections.size() != (sparse ? 6 : 5))
        throw std::invalid_argument("invalid resident CUDA QSA input or position");
    const size_t widths[]{w.query_width(), w.kv_width(), w.kv_width(), w.query_width(),
                          s.index_dim, w.index_width()};
    for (size_t i = 0; i < projections.size(); ++i)
        if (!projections[i].data || !projections[i].ready || projections[i].device != w.device ||
            projections[i].size != widths[i])
            throw std::invalid_argument("invalid resident CUDA QSA projection");
    ++w.tree_epoch;
    ++w.tree_version;
    const DeviceScope current(w.device);
#ifdef SM120_F007_QSA_TRACE
    w.captured_position = size_t(-1);
    if (capture && !w.trace_rows)
        check(cudaMalloc(&w.trace_rows, 2 * w.query_width() * sizeof(float)), "allocate CUDA QSA trace rows");
#endif
    try {
        for (const auto& projection : projections)
            check(cudaStreamWaitEvent(w.stream, static_cast<cudaEvent_t>(projection.ready), 0),
                  "wait for CUDA QSA projection");
        check(cudaMemsetAsync(w.invalid, 0, sizeof(int), w.stream), "reset CUDA QSA status");
        prepare_rows<<<s.heads, s.head_dim, 0, w.stream>>>(
            projections[0].data, w.q_norm, w.frequency, w.query, s.head_dim, w.pairs, position,
            w.epsilon, RowType::attention, w.invalid);
        check(cudaGetLastError(), "prepare CUDA QSA query");
        prepare_rows<<<s.kv_heads, s.head_dim, 0, w.stream>>>(
            projections[1].data, w.k_norm, w.frequency, w.key, s.head_dim, w.pairs, position,
            w.epsilon, RowType::attention, w.invalid);
        check(cudaGetLastError(), "prepare CUDA QSA key");
        append_index_key<<<1, s.index_dim, 0, w.stream>>>(
            projections[4].data, w.raw_index, w.pool, position, s.index_dim, s.block_size,
            publish_pool, w.invalid);
        check(cudaGetLastError(), "append CUDA QSA raw index key");
        if (publish_pool) {
            prepare_rows<<<1, s.index_dim, 0, w.stream>>>(
                w.pool, w.ik_norm, w.frequency, w.pool, s.index_dim, w.pairs, position + 1 - s.block_size,
                w.epsilon, RowType::pool, w.invalid);
            check(cudaGetLastError(), "prepare CUDA QSA index pool");
        }
        if (sparse) {
            prepare_rows<<<s.index_heads, s.index_dim, 0, w.stream>>>(
                projections[5].data, w.iq_norm, w.frequency, w.index_query, s.index_dim, w.pairs,
                position, w.epsilon, RowType::index_query, w.invalid);
            check(cudaGetLastError(), "prepare CUDA QSA index query");
        }
        w.enqueue_attention(position, projections[2].data, true);
#ifdef SM120_F007_QSA_TRACE
        if (capture) {
            const auto bytes = w.query_width() * sizeof(float);
            check(cudaMemcpyAsync(w.trace_rows, w.output, bytes, cudaMemcpyDeviceToDevice, w.stream),
                  "capture CUDA QSA ungated output");
            check(cudaMemcpyAsync(w.trace_rows + w.query_width(), projections[3].data, bytes,
                                  cudaMemcpyDeviceToDevice, w.stream), "capture CUDA QSA gate input");
        }
#endif
        gate_output<<<ceil_div(w.query_width(), threads), threads, 0, w.stream>>>(
            w.output, projections[3].data, w.query_width(), w.invalid);
        check(cudaGetLastError(), "gate CUDA QSA attention output");
        check(cudaEventRecord(w.ready, w.stream), "publish CUDA QSA output");
#ifdef SM120_F007_QSA_TRACE
        if (capture)
            w.captured_position = position;
#endif
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    return {w.output, w.query_width(), w.device, w.ready};
}

#ifdef SM120_F007_QSA_TRACE
void Qwen4CudaQsaCache::read_trace(Qwen4QsaTrace& trace) const {
    const auto& w = *storage_;
    const auto& s = w.shape;
    const auto position = trace.position;
    if (position != w.captured_position)
        throw std::logic_error("requested QSA position was not captured");
    const size_t visible = position + 1;
    const bool sparse = visible / s.block_size > s.block_budget;
    const bool publish_pool = visible % s.block_size == 0;
    std::vector<__nv_bfloat16> key(w.kv_width());
    std::vector<__half> value(w.kv_width()), pool(publish_pool ? s.index_dim : 0);
    trace.query.resize(w.query_width());
    trace.index_key.resize(s.index_dim);
    trace.index_query.resize(sparse ? w.index_width() : 0);
    trace.gate.resize(w.query_width());
    trace.attended.resize(w.query_width());
    trace.gated.resize(w.query_width());
    const DeviceScope current(w.device);
    const auto copy = [&](auto& target, const auto* source) {
        check(cudaMemcpyAsync(target.data(), source, target.size() * sizeof(*source),
                              cudaMemcpyDeviceToHost, w.stream), "read CUDA QSA staged tensor");
    };
    try {
        copy(trace.query, w.query);
        check(cudaMemcpy2DAsync(key.data(), sizeof(key[0]), w.keys + position, s.capacity * sizeof(key[0]),
                               sizeof(key[0]), key.size(), cudaMemcpyDeviceToHost, w.stream),
              "read CUDA QSA cached key");
        copy(value, w.values + position * w.kv_width());
        copy(trace.index_key, w.raw_index + position * s.index_dim);
        if (sparse)
            copy(trace.index_query, w.index_query);
        if (publish_pool)
            copy(pool, w.pools + (visible / s.block_size - 1) * s.index_dim);
        copy(trace.attended, w.trace_rows);
        copy(trace.gate, w.trace_rows + w.query_width());
        copy(trace.gated, w.output);
        check(cudaStreamSynchronize(w.stream), "finish reading CUDA QSA trace");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    trace.key.resize(key.size());
    trace.value.resize(value.size());
    trace.pooled_key.resize(pool.size());
    std::ranges::transform(key, trace.key.begin(), [](__nv_bfloat16 x) { return __bfloat162float(x); });
    const auto widen = [](__half x) { return __half2float(x); };
    std::ranges::transform(value, trace.value.begin(), widen);
    std::ranges::transform(pool, trace.pooled_key.begin(), widen);
}
#endif

void Qwen4CudaQsaCache::wait_for_consumer(Qwen4DeviceActivation consumer) {
    const auto& w = *storage_;
    if (!consumer.ready || consumer.device != w.device)
        throw std::invalid_argument("CUDA QSA consumer belongs to another device");
    const DeviceScope current(w.device);
    check(cudaStreamWaitEvent(w.stream, static_cast<cudaEvent_t>(consumer.ready), 0),
          "wait for CUDA QSA output consumer");
}

void Qwen4CudaQsaCache::synchronize_checked() {
    auto& w = *storage_;
    const DeviceScope current(w.device);
    check(cudaStreamSynchronize(w.stream), "synchronize QSA transaction");
    if (w.tree_borrowed) throw std::runtime_error("QSA tree prefix loan remains active");
}

void Qwen4CudaQsaCache::synchronize() noexcept {
    const auto& w = *storage_;
    int previous;
    if (cudaGetDevice(&previous) != cudaSuccess ||
        (previous != w.device && cudaSetDevice(w.device) != cudaSuccess))
        return;
    cudaStreamSynchronize(w.stream);
    if (previous != w.device)
        cudaSetDevice(previous);
}

#ifdef SM120_F019_CACHE_TRACE
std::vector<unsigned char> Qwen4CudaQsaCache::read_valid_cache(size_t position) const {
    const auto& w = *storage_;
    const auto& shape = w.shape;
    if (position > shape.capacity)
        throw std::invalid_argument("invalid QSA cache snapshot prefix");
    const size_t kv_bytes = position * w.kv_width() * sizeof(*w.keys);
    const size_t pool_bytes = (position / shape.block_size) * shape.index_dim * sizeof(*w.pools);
    const size_t raw_bytes = w.raw_index ? position * shape.index_dim * sizeof(*w.raw_index) : 0;
    std::vector<unsigned char> result(2 * kv_bytes + pool_bytes + raw_bytes);
    const DeviceScope current(w.device);
    check(cudaStreamSynchronize(w.stream), "synchronize QSA cache snapshot");
    size_t offset = 0;
    const auto copy = [&](const void* source, size_t count) {
        if (count) check(cudaMemcpy(result.data() + offset, source, count, cudaMemcpyDeviceToHost), "read QSA cache snapshot");
        offset += count;
    };
    if (position)
        check(cudaMemcpy2D(result.data(), position * sizeof(*w.keys), w.keys,
                           shape.capacity * sizeof(*w.keys), position * sizeof(*w.keys),
                           w.kv_width(), cudaMemcpyDeviceToHost), "read strided QSA cached keys");
    offset += kv_bytes;
    copy(w.values, kv_bytes); copy(w.pools, pool_bytes); copy(w.raw_index, raw_bytes);
    return result;
}
#endif

void Qwen4CudaQsaCache::read_pending_sum(size_t position, std::span<float> sum) {
    const auto& w = *storage_;
    const auto& s = w.shape;
    if (!w.raw_index || position > s.capacity || sum.size() != s.index_dim)
        throw std::invalid_argument("invalid CUDA QSA pending index prefix");
    const size_t count = position % s.block_size;
    std::ranges::fill(sum, 0.0f);
    if (!count)
        return;
    std::vector<float> rows(count * s.index_dim);
    const DeviceScope current(w.device);
    // Keep host memory alive across asynchronous transfer and error handling.
    try {
        check(cudaMemcpyAsync(rows.data(), w.raw_index + (position - count) * s.index_dim,
                              rows.size() * sizeof(float), cudaMemcpyDeviceToHost, w.stream),
              "read CUDA QSA pending index keys");
        check(cudaStreamSynchronize(w.stream), "finish reading CUDA QSA pending index keys");
    } catch (...) {
        cudaStreamSynchronize(w.stream);
        throw;
    }
    for (size_t i = 0; i < count; ++i)
        for (size_t dim = 0; dim < s.index_dim; ++dim)
            sum[dim] += rows[i * s.index_dim + dim];
}

void Qwen4CudaQsaCache::read_selection(
    size_t position, std::vector<size_t>& selected, std::vector<float>& scores) {
    const auto& w = *storage_;
    const auto& s = w.shape;
    if (position >= s.capacity)
        throw std::invalid_argument("invalid CUDA QSA selection position");
    const size_t visible = position + 1, complete = visible / s.block_size;
    std::vector<unsigned> selected_blocks;
    scores.clear();
    if (complete > s.block_budget) {
        selected_blocks.resize(s.block_budget);
        scores.resize(complete);
        const DeviceScope current(w.device);
        try {
            check(cudaMemcpyAsync(selected_blocks.data(), w.ids, selected_blocks.size() * sizeof(unsigned),
                                  cudaMemcpyDeviceToHost, w.stream), "read CUDA QSA selected blocks");
            check(cudaMemcpyAsync(scores.data(), w.scores, scores.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, w.stream), "read CUDA QSA scores");
            check(cudaStreamSynchronize(w.stream), "finish reading CUDA QSA selection");
        } catch (...) {
            cudaStreamSynchronize(w.stream);
            throw;
        }
    }
    decode_selection(selected, selected_blocks, visible, s.block_size);
}

std::vector<float> Qwen4CudaQsaCache::attend(size_t position, std::span<const float> query,
                                            std::span<const float> key, std::span<const float> value,
                                            std::span<const float> index_query, std::span<const float> new_pool,
                                            std::vector<size_t>* selected_ids, std::vector<float>* block_scores,
                                            std::span<const float> raw_index_key) {
    auto& w = *storage_;
    const auto& s = w.shape;
    const size_t visible = position + 1, complete = visible / s.block_size;
    const bool sparse = complete > s.block_budget;
    const bool publish_pool = visible % s.block_size == 0;
    if (w.tree_borrowed || position >= s.capacity || query.size() != w.query_width() || key.size() != w.kv_width() ||
        value.size() != w.kv_width() || new_pool.size() != (publish_pool ? s.index_dim : 0) ||
        (sparse && index_query.size() != w.index_width()) ||
        raw_index_key.size() != (w.raw_index ? s.index_dim : 0))
        throw std::invalid_argument("invalid CUDA QSA input shape or context");
    ++w.tree_epoch;
    ++w.tree_version;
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
        if (w.raw_index)
            upload(w.raw_index + position * s.index_dim, raw_index_key);
        if (sparse)
            upload(w.index_query, index_query);
        w.enqueue_attention(position, w.value, false);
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
    if (selected_ids)
        decode_selection(*selected_ids, selected_blocks, visible, s.block_size);
    return output;
}

} // namespace sm120
