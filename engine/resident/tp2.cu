#include "kernels.cuh"
#include "tp2_slice.hpp"
#include "../model_formats/model.hpp"
#include "../runtime/qwen.hpp"

#ifdef SM120_TP2_NCCL
#include <nccl.h>
#endif

#include <array>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <optional>
#include <string_view>

namespace sm120::resident {
namespace {

constexpr size_t mib = 1024 * 1024;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

size_t product(size_t a, size_t b) {
    if (!a || !b || a > std::numeric_limits<size_t>::max() / b)
        throw std::runtime_error("Invalid TP2 allocation shape");
    return a * b;
}

size_t blocks_for(size_t width, size_t lanes) { return 1 + (width - 1) / lanes; }
unsigned grid(size_t width, size_t lanes = block) { return static_cast<unsigned>(blocks_for(width, lanes)); }

__global__ void sum_peer_residual(float* residual, const float* local, const float* peer, size_t width) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < width) residual[i] += local[i] + __ldcg(peer + i);
}

struct DeviceFree {
    int rank = 0;
    void operator()(void* data) const noexcept {
        if (cudaSetDevice(rank) == cudaSuccess) cudaFree(data);
    }
};

template<class T> using Device = std::unique_ptr<T, DeviceFree>;

struct Layer {
    Device<BF16> pre, post, q, k, v, o, qnorm, knorm, gate, up, down;
    Device<float> keys, values;
};

#ifdef SM120_TP2_NCCL
void check_nccl(ncclResult_t status, const char* operation) {
    if (status != ncclSuccess)
        throw std::runtime_error(std::string(operation) + ": " + ncclGetErrorString(status));
}

class NcclPair {
    std::array<ncclComm_t, 2> comm{};

public:
    int version = 0;

    void initialize() {
        const int devices[] = {0, 1};
        check_nccl(ncclGetVersion(&version), "query NCCL version");
        check_nccl(ncclCommInitAll(comm.data(), int(comm.size()), devices), "initialize two NCCL ranks");
    }

    void sum(float* first, float* second, size_t count, cudaStream_t stream0, cudaStream_t stream1) {
        check_nccl(ncclGroupStart(), "start NCCL all-reduce group");
        const auto rank0 = ncclAllReduce(first, first, count, ncclFloat32, ncclSum, comm[0], stream0);
        const auto rank1 = ncclAllReduce(second, second, count, ncclFloat32, ncclSum, comm[1], stream1);
        const auto end = ncclGroupEnd();
        check_nccl(rank0, "enqueue NCCL all-reduce rank 0");
        check_nccl(rank1, "enqueue NCCL all-reduce rank 1");
        check_nccl(end, "complete NCCL all-reduce group");
    }

    void finish() {
        check_nccl(ncclGroupStart(), "start NCCL finalization group");
        const auto rank0 = ncclCommFinalize(comm[0]);
        const auto rank1 = ncclCommFinalize(comm[1]);
        const auto end = ncclGroupEnd();
        check_nccl(rank0, "finalize NCCL rank 0");
        check_nccl(rank1, "finalize NCCL rank 1");
        check_nccl(end, "complete NCCL finalization group");
        for (auto& rank : comm) {
            check_nccl(ncclCommDestroy(rank), "destroy NCCL rank");
            rank = nullptr;
        }
    }

    void abort() noexcept {
        if ((!comm[0] && !comm[1]) || ncclGroupStart() != ncclSuccess) return;
        for (auto& rank : comm) {
            if (rank) (void)ncclCommAbort(rank);
            rank = nullptr;
        }
        (void)ncclGroupEnd();
    }

    ~NcclPair() { abort(); }
};
#endif

struct Rank {
    const int id;
    cudaStream_t stream = nullptr;
    cudaEvent_t attention_ready = nullptr, mlp_ready = nullptr;
    Device<BF16> embedding, final_norm, head;
    Device<float> residual, norm, query, key, attention, scores, gate, up, logits, frequencies;
    Device<float> attention_partial, mlp_partial;
    Device<float2> coefficients;
    Device<int> token;
    size_t resident_bytes = 0, uploaded_bytes = 0;
    std::vector<Layer> layers;

    explicit Rank(int device) : id(device) {}
    Rank(const Rank&) = delete;
    Rank& operator=(const Rank&) = delete;

    ~Rank() {
        if (cudaSetDevice(id) != cudaSuccess) return;
        if (attention_ready) cudaEventDestroy(attention_ready);
        if (mlp_ready) cudaEventDestroy(mlp_ready);
        if (stream) cudaStreamDestroy(stream);
    }

    void select() const { check(cudaSetDevice(id), "select TP2 CUDA rank"); }

    template<class T> Device<T> allocate(size_t count) {
        const size_t bytes = product(count, sizeof(T));
        constexpr size_t reserve = 256 * mib;
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), "query free CUDA memory");
        if (free < reserve || bytes > free - reserve)
            throw std::runtime_error("TP2 allocation would exceed free VRAM minus 256 MiB on CUDA rank " +
                                     std::to_string(id));
        T* allocation = nullptr;
        check(cudaMalloc(&allocation, bytes), "allocate TP2 tensor");
        resident_bytes += bytes;
        return Device<T>(allocation, DeviceFree{id});
    }

    Device<BF16> load(const Model& model, const std::string& name, const std::vector<size_t>& shape,
                      std::span<unsigned char> staging, std::optional<MatrixAxis> axis = {}) {
        std::optional<MatrixHalf> half;
        size_t bytes = 2;
        if (axis) {
            half.emplace(shape.at(0), shape.at(1), id, *axis);
            bytes = half->bytes();
        } else {
            for (const size_t extent : shape) bytes = product(bytes, extent);
        }
        auto weight = allocate<BF16>(bytes / sizeof(BF16));
        auto* destination = reinterpret_cast<unsigned char*>(weight.get());
        size_t written = 0;
        model.read_tensor_bf16(name, shape, staging.data(), staging.size(),
            [&](size_t offset, const unsigned char*, size_t count) {
                const size_t packed = half ? half->compact(offset, staging.first(count)) : count;
                if (!packed) return;
                if (packed > bytes - written) throw std::runtime_error("TP2 weight shard is too large: " + name);
                check(cudaMemcpy(destination + written, staging.data(), packed, cudaMemcpyHostToDevice),
                      "upload TP2 BF16 weight");
                written += packed;
            });
        if (written != bytes) throw std::runtime_error("Incomplete TP2 weight shard: " + name);
        uploaded_bytes += bytes;
        return weight;
    }

    void initialize(const Model& model, const Config& c, size_t capacity, bool use_p2p,
                    std::span<unsigned char> staging) {
        select();
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create TP2 rank stream");
        if (use_p2p) {
            check(cudaDeviceEnablePeerAccess(1 - id, 0), "enable TP2 peer access");
            check(cudaEventCreateWithFlags(&attention_ready, cudaEventDisableTiming), "create TP2 attention event");
            check(cudaEventCreateWithFlags(&mlp_ready, cudaEventDisableTiming), "create TP2 MLP event");
        }
        const size_t qw = c.heads * c.dim, kw = c.kv_heads * c.dim;
        const size_t cache_size = product(capacity, kw / 2);
        residual = allocate<float>(c.hidden);
        norm = allocate<float>(c.hidden);
        query = allocate<float>(qw / 2);
        key = allocate<float>(kw / 2);
        attention = allocate<float>(qw / 2);
        scores = allocate<float>(product(c.heads / 2, capacity));
        attention_partial = allocate<float>(c.hidden);
        mlp_partial = allocate<float>(c.hidden);
        gate = allocate<float>(c.intermediate / 2);
        up = allocate<float>(c.intermediate / 2);
        frequencies = allocate<float>(c.dim / 2);
        coefficients = allocate<float2>(c.dim / 2);
        embedding = load(model, "model.embed_tokens.weight", {c.vocab, c.hidden}, staging);
        if (id == 1) {
            logits = allocate<float>(c.vocab);
            token = allocate<int>(1);
            final_norm = load(model, "model.norm.weight", {c.hidden}, staging);
            if (!model.number("tie_word_embeddings", 0))
                head = load(model, "lm_head.weight", {c.vocab, c.hidden}, staging);
        }
        layers.resize(c.layers);
        for (size_t i = 0; i < c.layers; ++i) {
            auto& layer = layers[i];
            layer.keys = allocate<float>(cache_size);
            layer.values = allocate<float>(cache_size);
            const auto prefix = "model.layers." + std::to_string(i) + ".";
            const auto weight = [&](const char* name, const std::vector<size_t>& shape,
                                    std::optional<MatrixAxis> axis = {}) {
                return load(model, prefix + name + ".weight", shape, staging, axis);
            };
            layer.pre = weight("input_layernorm", {c.hidden});
            layer.post = weight("post_attention_layernorm", {c.hidden});
            layer.q = weight("self_attn.q_proj", {qw, c.hidden}, MatrixAxis::rows);
            layer.k = weight("self_attn.k_proj", {kw, c.hidden}, MatrixAxis::rows);
            layer.v = weight("self_attn.v_proj", {kw, c.hidden}, MatrixAxis::rows);
            layer.o = weight("self_attn.o_proj", {c.hidden, qw}, MatrixAxis::columns);
            layer.qnorm = weight("self_attn.q_norm", {c.dim});
            layer.knorm = weight("self_attn.k_norm", {c.dim});
            layer.gate = weight("mlp.gate_proj", {c.intermediate, c.hidden}, MatrixAxis::rows);
            layer.up = weight("mlp.up_proj", {c.intermediate, c.hidden}, MatrixAxis::rows);
            layer.down = weight("mlp.down_proj", {c.hidden, c.intermediate}, MatrixAxis::columns);
        }
        rope_frequencies<<<grid(c.dim / 2), block, 0, stream>>>(frequencies.get(), c.dim / 2, float(c.theta));
        check(cudaGetLastError(), "initialize TP2 RoPE frequencies");
        check(cudaStreamSynchronize(stream), "complete TP2 rank initialization");
    }

    void project(const float* x, const BF16* w, float* target, size_t rows, size_t width) const {
        linear<<<grid(rows, warps), warp * warps, 0, stream>>>(x, w, target, rows, width);
    }

    void project_group(size_t width, bool fused, ProjectionRows a, ProjectionRows b,
                       ProjectionRows c = {}) const {
        if (fused) {
            linear_fused<<<grid(a.rows + b.rows + c.rows, warps), warp * warps, 0, stream>>>(norm.get(), width, a, b, c);
        } else {
            project(norm.get(), a.weight, a.output, a.rows, width);
            project(norm.get(), b.weight, b.output, b.rows, width);
            if (c.rows) project(norm.get(), c.weight, c.output, c.rows, width);
        }
    }

    void begin(const Config& c, size_t position, int input) {
        select();
        embed<<<grid(c.hidden), block, 0, stream>>>(embedding.get(), residual.get(), c.hidden, input);
        rope_coefficients<<<grid(c.dim / 2), block, 0, stream>>>(
            frequencies.get(), coefficients.get(), c.dim / 2, position);
        check(cudaGetLastError(), "launch TP2 embedding and RoPE coefficients");
    }

    void attention_rank(const Config& c, size_t layer_index, size_t position, bool fused) {
        const Layer& layer = layers[layer_index];
        const size_t heads = c.heads / 2, kv_heads = c.kv_heads / 2;
        const size_t qw = heads * c.dim, kw = kv_heads * c.dim, length = position + 1;
        float* key_slot = layer.keys.get() + position * kw;
        float* value_slot = layer.values.get() + position * kw;
        rms<<<1, block, 0, stream>>>(residual.get(), layer.pre.get(), norm.get(), c.hidden, float(c.epsilon));
        project_group(c.hidden, fused, {layer.q.get(), query.get(), qw}, {layer.k.get(), key.get(), kw},
                      {layer.v.get(), value_slot, kw});
        prepare_heads<<<heads + kv_heads, block, 0, stream>>>(
            query.get(), key.get(), layer.qnorm.get(), layer.knorm.get(), key_slot, coefficients.get(),
            c.dim, heads, float(c.epsilon));
        attention_scores<<<dim3(grid(length, warps), heads), warp * warps, 0, stream>>>(
            query.get(), layer.keys.get(), scores.get(), c.dim, kv_heads, heads / kv_heads, length);
        softmax<<<heads, block, 0, stream>>>(scores.get(), length);
        attention_values<<<heads, block, 0, stream>>>(
            scores.get(), layer.values.get(), attention.get(), c.dim, kv_heads, heads / kv_heads, length);
        project(attention.get(), layer.o.get(), attention_partial.get(), c.hidden, qw);
        check(cudaGetLastError(), "launch TP2 attention partial");
    }

    void mlp_rank(const Config& c, size_t layer_index, bool fused) {
        const Layer& layer = layers[layer_index];
        const size_t width = c.intermediate / 2;
        rms<<<1, block, 0, stream>>>(residual.get(), layer.post.get(), norm.get(), c.hidden, float(c.epsilon));
        project_group(c.hidden, fused, {layer.gate.get(), gate.get(), width}, {layer.up.get(), up.get(), width});
        swiglu<<<grid(width), block, 0, stream>>>(gate.get(), up.get(), width);
        project(gate.get(), layer.down.get(), mlp_partial.get(), c.hidden, width);
        check(cudaGetLastError(), "launch TP2 MLP partial");
    }

    void publish(cudaEvent_t event) const { check(cudaEventRecord(event, stream), "publish TP2 partial"); }

    void reduce(cudaEvent_t event, const float* local, const float* peer, size_t width) {
        check(cudaStreamWaitEvent(stream, event), "wait for remote TP2 partial");
        sum_peer_residual<<<grid(width), block, 0, stream>>>(residual.get(), local, peer, width);
        check(cudaGetLastError(), "launch peer FP32 reduction");
    }

    int predict(const Config& c, std::span<float> output) {
        rms<<<1, block, 0, stream>>>(residual.get(), final_norm.get(), norm.get(), c.hidden, float(c.epsilon));
        project(norm.get(), head ? head.get() : embedding.get(), logits.get(), c.vocab, c.hidden);
        greedy<<<1, block, 0, stream>>>(logits.get(), int(c.vocab), token.get());
        check(cudaGetLastError(), "launch TP2 logits and argmax");
        check(cudaStreamSynchronize(stream), "complete TP2 prediction");
        int result = -1;
        check(cudaMemcpy(&result, token.get(), sizeof(result), cudaMemcpyDeviceToHost), "return TP2 token ID");
        if (result < 0) throw std::runtime_error("Non-finite logit");
        if (!output.empty())
            check(cudaMemcpy(output.data(), logits.get(), output.size_bytes(), cudaMemcpyDeviceToHost),
                  "export TP2 logits");
        return result;
    }
};

class TP2 {
    const Config c;
    const size_t capacity;
    const bool fused;
    const bool use_nccl;
    size_t position = 0, returned_ids = 0, logit_copies = 0;
    Rank first{0}, second{1};
#ifdef SM120_TP2_NCCL
    NcclPair nccl;

    void all_reduce(float* a, float* b) {
        nccl.sum(a, b, c.hidden, first.stream, second.stream);
        first.select();
        add_residual<<<grid(c.hidden), block, 0, first.stream>>>(first.residual.get(), a, c.hidden);
        check(cudaGetLastError(), "add rank 0 NCCL result to the residual");
        second.select();
        add_residual<<<grid(c.hidden), block, 0, second.stream>>>(second.residual.get(), b, c.hidden);
        check(cudaGetLastError(), "add rank 1 NCCL result to the residual");
    }

    void layer_nccl(size_t i) {
        first.select();
        first.attention_rank(c, i, position, fused);
        second.select();
        second.attention_rank(c, i, position, fused);
        all_reduce(first.attention_partial.get(), second.attention_partial.get());
        first.select();
        first.mlp_rank(c, i, fused);
        second.select();
        second.mlp_rank(c, i, fused);
        all_reduce(first.mlp_partial.get(), second.mlp_partial.get());
    }
#endif

    void check_rank(int rank) const {
        cudaDeviceProp property{};
        check(cudaGetDeviceProperties(&property, rank), "query TP2 CUDA device properties");
        const size_t heads = c.heads / 2, kv_heads = c.kv_heads / 2;
        const size_t projection_rows = (heads + (fused ? 2 * kv_heads : 0)) * c.dim;
        if (property.major != 12 || property.minor != 0 || property.warpSize != warp ||
            property.maxThreadsPerBlock < block || heads > size_t(property.maxGridSize[1]) ||
            heads + kv_heads > size_t(property.maxGridSize[0]) ||
            blocks_for(std::max({projection_rows, c.intermediate, c.hidden, c.vocab, capacity}), warps) >
                size_t(property.maxGridSize[0]))
            throw std::runtime_error("TP2 requires compatible SM120 devices and launch shapes");
        if (!use_nccl) {
            int peer = 0;
            check(cudaDeviceCanAccessPeer(&peer, rank, 1 - rank), "query bilateral CUDA P2P access");
            if (!peer) throw std::runtime_error("Custom TP2 requires bilateral CUDA P2P access");
        }
    }

public:
    TP2(const Model& model, Config config, size_t length, bool fused_projections, bool nccl_collective)
        : c(config), capacity(length), fused(fused_projections), use_nccl(nccl_collective) {
        if (c.heads % 2 || c.kv_heads % 2 || c.heads % c.kv_heads || c.dim % 2 || c.intermediate % 2 ||
            !(float(c.epsilon) > 0) || !(float(c.theta) > 0) ||
            !std::isfinite(float(c.epsilon)) || !std::isfinite(float(c.theta)))
            throw std::runtime_error("Qwen configuration cannot be split into two TP2 ranks");
        int visible = 0;
        check(cudaGetDeviceCount(&visible), "query CUDA device count");
        if (visible < 2) throw std::runtime_error("TP2 requires two visible CUDA devices");
        check_rank(first.id);
        check_rank(second.id);
#ifdef SM120_TP2_NCCL
        if (use_nccl) nccl.initialize();
#endif
        std::vector<unsigned char> staging(2 * mib);
        first.initialize(model, c, capacity, !use_nccl, staging);
        second.initialize(model, c, capacity, !use_nccl, staging);
    }

    ~TP2() {
#ifdef SM120_TP2_NCCL
        nccl.abort();
#endif
        if (cudaSetDevice(first.id) == cudaSuccess) cudaStreamSynchronize(first.stream);
        if (cudaSetDevice(second.id) == cudaSuccess) cudaStreamSynchronize(second.stream);
    }

    int step(int input, bool predict, std::span<float> output = {}) {
        if (input < 0 || size_t(input) >= c.vocab || position >= capacity ||
            (!output.empty() && (!predict || output.size() != c.vocab)))
            throw std::runtime_error("Invalid TP2 token, context or logit span");
        first.begin(c, position, input);
        second.begin(c, position, input);
        for (size_t i = 0; i < c.layers; ++i) {
#ifdef SM120_TP2_NCCL
            if (use_nccl) {
                layer_nccl(i);
                continue;
            }
#endif
            first.select();
            first.attention_rank(c, i, position, fused);
            first.publish(first.attention_ready);
            second.select();
            second.attention_rank(c, i, position, fused);
            second.publish(second.attention_ready);

            // Alternating O and Down buffers makes their lifetime extend across both peer reads.
            // Each rank must see the peer publish the other buffer before it can reuse this buffer.
            first.select();
            first.reduce(second.attention_ready, first.attention_partial.get(), second.attention_partial.get(), c.hidden);
            first.mlp_rank(c, i, fused);
            first.publish(first.mlp_ready);
            second.select();
            second.reduce(first.attention_ready, second.attention_partial.get(), first.attention_partial.get(), c.hidden);
            second.mlp_rank(c, i, fused);
            second.publish(second.mlp_ready);

            first.select();
            first.reduce(second.mlp_ready, first.mlp_partial.get(), second.mlp_partial.get(), c.hidden);
            second.select();
            second.reduce(first.mlp_ready, second.mlp_partial.get(), first.mlp_partial.get(), c.hidden);
        }
        int result = -1;
        if (predict) {
            result = second.predict(c, output);
            ++returned_ids;
            logit_copies += !output.empty();
        }
        ++position;
        return result;
    }

    void report() const {
        const size_t collectives = position * c.layers * 2;
        const size_t peer_reads = use_nccl ? 0 : collectives * 2;
        std::cout << ",\"placement\":\"tp2\",\"collective_transport\":\""
                  << (use_nccl ? "nccl" : "p2p-peer-load") << '"';
#ifdef SM120_TP2_NCCL
        if (use_nccl) std::cout << ",\"nccl_version\":" << nccl.version;
#endif
        std::cout
                  << ",\"fused_projections\":" << (fused ? "true" : "false")
                  << ",\"resident_bytes\":[" << first.resident_bytes << ',' << second.resident_bytes << ']'
                  << ",\"kv_format\":\"fp32\",\"kv_bytes_per_token\":"
                  << 2 * c.layers * c.dim * c.kv_heads * sizeof(float)
                  << ",\"transfers\":{\"forward_steps\":" << position
                  << ",\"fp32_collectives\":" << collectives
                  << ",\"collective_vector_bytes\":" << collectives * c.hidden * sizeof(float)
                  << ",\"peer_partial_reads\":" << peer_reads
                  << ",\"peer_partial_read_bytes\":" << peer_reads * c.hidden * sizeof(float)
                  << ",\"weight_upload_bytes\":" << first.uploaded_bytes + second.uploaded_bytes
                  << ",\"host_to_device_token_args\":" << position * 2
                  << ",\"host_to_device_token_arg_bytes\":" << position * 2 * sizeof(int)
                  << ",\"device_to_host_token_ids\":" << returned_ids
                  << ",\"device_to_host_token_id_bytes\":" << returned_ids * sizeof(int)
                  << ",\"device_to_host_logit_copies\":" << logit_copies
                  << ",\"device_to_host_logit_bytes\":" << logit_copies * c.vocab * sizeof(float)
                  << ",\"host_activation_bytes\":0}";
    }

    void finish() {
#ifdef SM120_TP2_NCCL
        if (use_nccl) {
            first.select();
            check(cudaStreamSynchronize(first.stream), "drain NCCL rank 0");
            second.select();
            check(cudaStreamSynchronize(second.stream), "drain NCCL rank 1");
            nccl.finish();
        }
#endif
    }
};

constexpr std::string_view usage =
    "Usage: sm120-tp2 MODEL --ids ID[,ID...] [--generate N] [--fused-projections] "
    "[--collective p2p|nccl] [--logits] [--timings]";

size_t natural(std::string_view value) {
    size_t n = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), n);
    if (error != std::errc{} || end != value.data() + value.size())
        throw std::runtime_error("Invalid integer: " + std::string(value));
    return n;
}

std::vector<size_t> parse_ids(std::string_view value) {
    std::vector<size_t> ids;
    for (;;) {
        const auto comma = value.find(',');
        ids.push_back(natural(value.substr(0, comma)));
        if (comma == value.npos) return ids;
        value.remove_prefix(comma + 1);
    }
}

template<class Range> void array(const Range& values) {
    std::cout << '[';
    const char* delimiter = "";
    for (const auto value : values) {
        std::cout << delimiter << value;
        delimiter = ",";
    }
    std::cout << ']';
}

using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

int run(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage << '\n';
        return 0;
    }
    if (argc < 2) throw std::runtime_error(std::string(usage));
    std::vector<size_t> ids;
    size_t count = 1;
    bool show_logits = false, timings = false, fused = false, use_nccl = false;
    for (int i = 2; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--json") continue;
        if (flag == "--logits") { show_logits = true; continue; }
        if (flag == "--fused-projections") { fused = true; continue; }
        if (flag == "--timings") { timings = true; continue; }
        if (flag != "--ids" && flag != "--generate" && flag != "--collective")
            throw std::runtime_error("Unknown option: " + std::string(flag));
        if (++i == argc) throw std::runtime_error("Missing option value: " + std::string(flag));
        if (flag == "--ids") ids = parse_ids(argv[i]);
        else if (flag == "--generate") count = natural(argv[i]);
        else {
            const std::string_view name(argv[i]);
            if (name != "p2p" && name != "nccl") throw std::runtime_error("Unknown TP2 collective: " + std::string(name));
            use_nccl = name == "nccl";
        }
    }
    if (ids.empty()) throw std::runtime_error("A nonempty prompt is required");
#ifndef SM120_TP2_NCCL
    if (use_nccl) throw std::runtime_error("NCCL is available in the optional sm120-tp2-nccl binary");
#endif
    const auto start = Clock::now();
    const Model model{std::filesystem::path(argv[1])};
    const auto c = Config::read(model);
    if (ids.size() > c.context || count > c.context - ids.size()) throw std::runtime_error("Context exhausted");
    if (std::any_of(ids.begin(), ids.end(), [&](size_t id) { return id >= c.vocab; }))
        throw std::runtime_error("Prompt token ID is outside the vocabulary");
    const double eos = model.number("eos_token_id", -1);
    TP2 runtime(model, c, ids.size() + count, fused, use_nccl);
    const auto loaded = Clock::now();
    std::vector<float> logits(show_logits ? c.vocab : 0);
    for (size_t i = 0; i + 1 < ids.size(); ++i) runtime.step(int(ids[i]), false);
    int token = runtime.step(int(ids.back()), true, logits);
    const auto prefilled = Clock::now();
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10) << '{';
    if (show_logits) {
        std::cout << "\"prefill_logits\":";
        array(logits);
        std::cout << ",\"decode_logits\":[";
    }
    std::vector<int> generated;
    std::vector<double> intervals;
    for (size_t i = 0; i < count; ++i) {
        generated.push_back(token);
        if (token == eos || (c.vocab == 151936 && token == 151643) || i + 1 == count) break;
        const auto before = Clock::now();
        token = runtime.step(token, true, logits);
        intervals.push_back(ms(before, Clock::now()));
        if (show_logits) {
            if (i) std::cout << ',';
            array(logits);
        }
    }
    runtime.finish();
    if (show_logits) std::cout << "],";
    std::cout << "\"generated_ids\":";
    array(generated);
    if (timings) {
        std::cout << ",\"load_ms\":" << ms(start, loaded)
                  << ",\"prefill_ms\":" << ms(loaded, prefilled)
                  << ",\"first_token_ms\":" << ms(start, prefilled)
                  << ",\"decode_step_ms\":";
        array(intervals);
    }
    runtime.report();
    std::cout << "}\n";
    return 0;
}

}
}

int main(int argc, char** argv) try {
    return sm120::resident::run(argc, argv);
} catch (const std::exception& e) {
    std::cerr << "sm120-tp2: " << e.what() << '\n';
    return 1;
}
