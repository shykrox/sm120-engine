#include "kernels.cuh"
#include "dflash2.cuh"
#include "tp2_block.cuh"
#include "m07_attention.cuh"
#include "tp2_slice.hpp"
#include "tp2_modelopt.cuh"
#include "../model_formats/model.hpp"
#include "../runtime/qwen.hpp"
#include "../speculative/m06_greedy_block.hpp"

#include <cublas_v2.h>
#ifdef SM120_TP2_NCCL
#include <nccl.h>
#endif

#include <array>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <string_view>
#include <tuple>

namespace sm120::resident {
namespace {

constexpr size_t mib = 1024 * 1024;
constexpr size_t max_prefill_chunk = 256;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check_blas(cublasStatus_t status, const char* operation) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": " + cublasGetStatusString(status));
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

struct ModelOptTrace {
    size_t position;
    std::filesystem::path replay;
};

std::string projection_name(size_t layer, std::string_view projection) {
    return "model.layers." + std::to_string(layer) + "." + std::string(projection) + ".weight";
}

void trace_bytes(std::string_view name, const void* data, size_t count) {
    static constexpr char digits[] = "0123456789abcdef";
    const auto* bytes = static_cast<const uint8_t*>(data);
    std::string hex(2 * count, '0');
    for (size_t i = 0; i < count; ++i) {
        hex[2 * i] = digits[bytes[i] >> 4];
        hex[2 * i + 1] = digits[bytes[i] & 15];
    }
    std::clog << ",\"" << name << "\":\"" << hex << '"';
}

struct ModelOptWeight {
    Device<uint8_t> payload, scales;
    ModelOptPlan* plan = nullptr;
    size_t rows = 0, width = 0;
    float activation_scale = 0, weight_scale = 0, alpha = 0;
    bool partial = false;
};

struct ModelOptLayer {
    ModelOptWeight q, k, v, o, gate, up, down;
};

struct Layer {
    Device<BF16> pre, post, q, k, v, o, qnorm, knorm, gate, up, down;
    Device<float> keys, values;
    std::unique_ptr<ModelOptLayer> modelopt;
};

enum class BlockProjection { simt, bf16, bf16x2, modelopt };

using ModelOptPlanKey = std::tuple<size_t, size_t, bool>;

struct ModelOptScratch {
    Device<uint8_t> payload, scales;
    Device<BF16> output;
};

struct ModelOptBlock {
    ModelOptScratch scratch;
    std::map<std::pair<size_t, ModelOptPlanKey>, ModelOptPlan> plans;
};

struct BlockBuffers {
    Device<float> residual, norm, query, key, attention, scores;
    Device<float> gate, up, attention_partial, mlp_partial, logits;
    Device<float2> coefficients;
    bool partitioned_attention = false;
    Device<int> tokens, predictions;
    Device<BF16> gemm_input, gemm_input_low;
    std::unique_ptr<ModelOptBlock> modelopt;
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
    cublasHandle_t blas = nullptr;
    Device<BF16> embedding, final_norm, head;
    Device<float> residual, norm, query, key, attention, scores, gate, up, logits, frequencies;
    Device<float> attention_partial, mlp_partial, decode_attention_scratch;
    Device<float2> coefficients;
    Device<int> token;
    std::unique_ptr<ModelOptBlas> modelopt;
    std::map<ModelOptPlanKey, ModelOptPlan> modelopt_plans;
    ModelOptScratch modelopt_scratch;
    Device<uint8_t> modelopt_workspace;
    const ModelOptTrace* trace = nullptr;
    int trace_token = 0;
    size_t trace_row = 0;
    size_t resident_bytes = 0, uploaded_bytes = 0;
    std::vector<Layer> layers;

    explicit Rank(int device) : id(device) {}
    Rank(const Rank&) = delete;
    Rank& operator=(const Rank&) = delete;

    ~Rank() {
        if (cudaSetDevice(id) != cudaSuccess) return;
        if (blas) cublasDestroy(blas);
        modelopt_plans.clear();
        modelopt.reset();
        if (attention_ready) cudaEventDestroy(attention_ready);
        if (mlp_ready) cudaEventDestroy(mlp_ready);
        if (stream) cudaStreamDestroy(stream);
    }

    void select() const { check(cudaSetDevice(id), "select TP2 CUDA rank"); }

    template<class T> Device<T> allocate(size_t count, bool temporary = false) {
        const size_t bytes = product(count, sizeof(T));
        constexpr size_t reserve = 256 * mib;
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), "query free CUDA memory");
        if (free < reserve || bytes > free - reserve)
            throw std::runtime_error("TP2 allocation would exceed free VRAM minus 256 MiB on CUDA rank " +
                                     std::to_string(id));
        T* allocation = nullptr;
        check(cudaMalloc(&allocation, bytes), "allocate TP2 tensor");
        if (!temporary) resident_bytes += bytes;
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

    template<class T> Device<T> allocate_temporary(size_t count) {
        return allocate<T>(count, true);
    }

    void transfer_cache_range(float* storage, size_t position, size_t count, size_t width, bool restore) {
        select();
        const size_t entries = product(count, width);
        for (auto& layer : layers) {
            for (float* cache : {layer.keys.get(), layer.values.get()}) {
                auto* active = cache + product(position, width);
                check(cudaMemcpyAsync(restore ? active : storage, restore ? storage : active,
                                      product(entries, sizeof(float)), cudaMemcpyDeviceToDevice, stream),
                      "copy TP2 sequential oracle cache range");
                storage += entries;
            }
        }
    }

    static constexpr size_t modelopt_workspace_bytes = 16 * mib;

    ModelOptScratch allocate_modelopt_scratch(const Config& c, size_t count, bool temporary) {
        const size_t local_query = c.heads / 2 * c.dim;
        const size_t local_intermediate = c.intermediate / 2;
        const size_t width = std::max({c.hidden, local_query, local_intermediate});
        const size_t rows = std::max(local_query, local_intermediate);
        return {allocate<uint8_t>(product(count, width / 2), temporary),
                allocate<uint8_t>(packed_v1::scale_bytes(count, width), temporary),
                allocate<BF16>(product(count, rows), temporary)};
    }

    void initialize_modelopt(const Config& c) {
        modelopt = std::make_unique<ModelOptBlas>(modelopt_workspace_bytes);
        modelopt_scratch = allocate_modelopt_scratch(c, 1, false);
        modelopt_workspace = allocate<uint8_t>(modelopt_workspace_bytes);
    }

    ModelOptWeight load_modelopt(const std::filesystem::path& directory, const std::string& name,
                                 size_t rows, size_t width, MatrixAxis axis) {
        std::ifstream source(packed_v1::file(directory, name), std::ios::binary);
        const auto shard = read_modelopt_shard(source, rows, width, id, axis);
        const float alpha = shard.globals.activation * shard.globals.weight;
        if (!packed_v1::valid_scale(alpha)) throw std::runtime_error("Invalid ModelOpt combined scale: " + name);
        ModelOptWeight weight;
        weight.rows = shard.rows;
        weight.width = shard.width;
        weight.activation_scale = shard.globals.activation;
        weight.weight_scale = shard.globals.weight;
        weight.alpha = alpha;
        weight.partial = axis == MatrixAxis::columns;
        weight.payload = allocate<uint8_t>(shard.payload.size());
        weight.scales = allocate<uint8_t>(shard.scales.size());
        check(cudaMemcpy(weight.payload.get(), shard.payload.data(), shard.payload.size(), cudaMemcpyHostToDevice),
              "upload TP2 ModelOpt payload");
        check(cudaMemcpy(weight.scales.get(), shard.scales.data(), shard.scales.size(), cudaMemcpyHostToDevice),
              "upload TP2 ModelOpt scales");
        uploaded_bytes += shard.payload.size() + shard.scales.size();
        const auto [plan, created] = modelopt_plans.try_emplace({weight.rows, weight.width, weight.partial});
        if (created)
            plan->second.initialize(modelopt->handle, modelopt->preferences, modelopt_workspace_bytes,
                                    weight.rows, weight.width, 1, weight.partial,
                                    modelopt_scratch.scales.get(), weight.scales.get());
        weight.plan = &plan->second;
        return weight;
    }

    void initialize(const Model& model, const Config& c, size_t capacity, bool use_p2p,
                    std::span<unsigned char> staging, const std::filesystem::path* packed) {
        select();
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create TP2 rank stream");
        if (use_p2p) {
            check(cudaDeviceEnablePeerAccess(1 - id, 0), "enable TP2 peer access");
            check(cudaEventCreateWithFlags(&attention_ready, cudaEventDisableTiming), "create TP2 attention event");
            check(cudaEventCreateWithFlags(&mlp_ready, cudaEventDisableTiming), "create TP2 MLP event");
        }
        const size_t qw = c.heads * c.dim, kw = c.kv_heads * c.dim;
        if (packed) initialize_modelopt(c);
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
            layer.qnorm = weight("self_attn.q_norm", {c.dim});
            layer.knorm = weight("self_attn.k_norm", {c.dim});
            if (packed) {
                const auto packed_weight = [&](const char* name, size_t rows, size_t width, MatrixAxis axis) {
                    return load_modelopt(*packed, prefix + name + ".weight", rows, width, axis);
                };
                auto fp4 = std::make_unique<ModelOptLayer>();
                fp4->q = packed_weight("self_attn.q_proj", qw, c.hidden, MatrixAxis::rows);
                fp4->k = packed_weight("self_attn.k_proj", kw, c.hidden, MatrixAxis::rows);
                fp4->v = packed_weight("self_attn.v_proj", kw, c.hidden, MatrixAxis::rows);
                fp4->o = packed_weight("self_attn.o_proj", c.hidden, qw, MatrixAxis::columns);
                fp4->gate = packed_weight("mlp.gate_proj", c.intermediate, c.hidden, MatrixAxis::rows);
                fp4->up = packed_weight("mlp.up_proj", c.intermediate, c.hidden, MatrixAxis::rows);
                fp4->down = packed_weight("mlp.down_proj", c.hidden, c.intermediate, MatrixAxis::columns);
                layer.modelopt = std::move(fp4);
            } else {
                layer.q = weight("self_attn.q_proj", {qw, c.hidden}, MatrixAxis::rows);
                layer.k = weight("self_attn.k_proj", {kw, c.hidden}, MatrixAxis::rows);
                layer.v = weight("self_attn.v_proj", {kw, c.hidden}, MatrixAxis::rows);
                layer.o = weight("self_attn.o_proj", {c.hidden, qw}, MatrixAxis::columns);
                layer.gate = weight("mlp.gate_proj", {c.intermediate, c.hidden}, MatrixAxis::rows);
                layer.up = weight("mlp.up_proj", {c.intermediate, c.hidden}, MatrixAxis::rows);
                layer.down = weight("mlp.down_proj", {c.hidden, c.intermediate}, MatrixAxis::columns);
            }
        }
        rope_frequencies<<<grid(c.dim / 2), block, 0, stream>>>(frequencies.get(), c.dim / 2, float(c.theta));
        check(cudaGetLastError(), "initialize TP2 RoPE frequencies");
        check(cudaStreamSynchronize(stream), "complete TP2 rank initialization");
    }

    void project(const float* x, const BF16* w, float* target, size_t rows, size_t width) const {
        linear<<<grid(rows, warps), warp * warps, 0, stream>>>(x, w, target, rows, width);
    }

    template<class T> std::vector<T> trace_copy(const T* ptr, size_t count) const {
        std::vector<T> host(count);
        check(cudaMemcpyAsync(host.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost, stream),
              "download TP2 trace buffer");
        check(cudaStreamSynchronize(stream), "synchronize TP2 trace");
        return host;
    }

    void trace_start(std::string_view kind, size_t layer, std::string_view projection) const {
        std::clog << "{\"kind\":\"" << kind << "\",\"position\":" << trace->position
                  << ",\"token\":" << trace_token << ",\"rank\":" << id
                  << ",\"name\":\"" << projection_name(layer, projection) << '"';
    }

    void trace_residual(size_t layer, std::string_view projection, size_t width, const float* buffer) const {
        if (!trace) return;
        const auto host = trace_copy(buffer + trace_row * width, width);
        trace_start("residual", layer, projection);
        trace_bytes("residual_after_f32", host.data(), host.size() * sizeof(float));
        std::clog << "}\n";
        if (!std::clog) throw std::runtime_error("Failed to write TP2 ModelOpt residual trace");
    }

    void trace_projection(const float* input, const ModelOptWeight& weight, const void* output,
                          const ModelOptScratch& scratch, const ModelOptPlan& plan, const float* residual_buffer,
                          size_t count, size_t layer, std::string_view projection) const {
        const auto values = trace_copy(input + trace_row * weight.width, weight.width);
        const auto payload = trace_copy(scratch.payload.get() + trace_row * (weight.width / 2), weight.width / 2);
        const auto tiled = trace_copy(scratch.scales.get(), packed_v1::scale_bytes(count, weight.width));
        std::vector<uint8_t> scales(weight.width / nvfp4_cuda::group_width);
        for (size_t group = 0; group < scales.size(); ++group) {
            const size_t tile = (trace_row / nvfp4_cuda::row_tile) * (weight.width / nvfp4_cuda::column_tile) + group / 4;
            const size_t within = (trace_row % 32) * 16 + (trace_row % nvfp4_cuda::row_tile / 32) * 4 + group % 4;
            scales[group] = tiled[tile * nvfp4_cuda::scale_tile_bytes + within];
        }
        const auto output_bytes = weight.rows * (weight.partial ? sizeof(float) : sizeof(BF16));
        const auto native = trace_copy(static_cast<const uint8_t*>(output) + trace_row * output_bytes, output_bytes);
        trace_start("projection", layer, projection);
        std::clog << ",\"n\":" << weight.rows << ",\"k\":" << weight.width
                  << ",\"algorithm_id\":" << plan.setting(CUBLASLT_ALGO_CONFIG_ID)
                  << ",\"tile\":" << plan.setting(CUBLASLT_ALGO_CONFIG_TILE_ID)
                  << ",\"split_k\":" << plan.setting(CUBLASLT_ALGO_CONFIG_SPLITK_NUM)
                  << ",\"reduction_scheme\":" << plan.setting(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME);
        if (count > 1) std::clog << ",\"m\":" << count << ",\"row\":" << trace_row;
        trace_bytes("input_f32", values.data(), values.size() * sizeof(float));
        trace_bytes("input_scale_f32", &weight.activation_scale, sizeof(float));
        trace_bytes("weight_scale_f32", &weight.weight_scale, sizeof(float));
        trace_bytes("alpha_f32", &weight.alpha, sizeof(float));
        trace_bytes("activation_e2m1", payload.data(), payload.size());
        trace_bytes("activation_ue4m3", scales.data(), scales.size());
        trace_bytes(weight.partial ? "partial_f32" : "output_bf16", native.data(), native.size());
        if (weight.partial) {
            const auto prior = trace_copy(residual_buffer + trace_row * weight.rows, weight.rows);
            trace_bytes("residual_before_f32", prior.data(), prior.size() * sizeof(float));
        }
        if (!trace->replay.empty()) {
            // Reuse the production descriptors, weight and activation buffers. The experiment
            // writes a separate output buffer and never supplies results to the model.
            const auto path = trace->replay / (projection_name(layer, projection) + "." + std::to_string(id));
            std::ifstream fixture(path, std::ios::binary);
            std::vector<uint8_t> alternate(payload.size()), alternate_tiled(tiled.size());
            if (!fixture.read(reinterpret_cast<char*>(alternate.data()), alternate.size()) ||
                !fixture.read(reinterpret_cast<char*>(alternate_tiled.data()), alternate_tiled.size()) ||
                fixture.peek() != std::char_traits<char>::eof())
                throw std::runtime_error("Invalid TP1 replay operands: " + path.string());
            void* buffer = nullptr;
            check(cudaMalloc(&buffer, output_bytes), "allocate TP2 replay output");
            Device<uint8_t> replay_output(static_cast<uint8_t*>(buffer), DeviceFree{id});
            check(cudaMemcpyAsync(modelopt_scratch.payload.get(), alternate.data(), alternate.size(),
                                  cudaMemcpyHostToDevice, stream), "upload TP1 E2M1 operands");
            check(cudaMemcpyAsync(modelopt_scratch.scales.get(), alternate_tiled.data(), alternate_tiled.size(),
                                  cudaMemcpyHostToDevice, stream), "upload TP1 UE4M3 operands");
            weight.plan->multiply(modelopt->handle, modelopt_scratch.payload.get(), weight.payload.get(), buffer,
                                  weight.partial ? 1.0f : weight.alpha, modelopt_workspace.get(), stream);
            const auto replay = trace_copy(replay_output.get(), output_bytes);
            trace_bytes(weight.partial ? "replay_partial_f32" : "replay_output_bf16", replay.data(), replay.size());
        }
        std::clog << "}\n";
        if (!std::clog) throw std::runtime_error("Failed to write TP2 ModelOpt projection trace");
    }

    void project_modelopt(const float* input, const ModelOptWeight& weight, float* output,
                          const ModelOptScratch& scratch, ModelOptPlan& plan, size_t count,
                          const float* residual_buffer, size_t layer, std::string_view projection) const {
        check(cudaMemsetAsync(scratch.scales.get(), 0, packed_v1::scale_bytes(count, weight.width), stream),
              "clear TP2 NVFP4 scale tile padding");
        constexpr unsigned threads = 128;
        const size_t groups = count * (weight.width / nvfp4_cuda::group_width);
        nvfp4_cuda::pack<<<grid(groups, threads), threads, 0, stream>>>(
            scratch.payload.get(), scratch.scales.get(), input, count, weight.width, weight.activation_scale, true);
        check(cudaGetLastError(), "pack TP2 ModelOpt activations");
        plan.set_weight_scales(weight.scales.get());
        void* const target = weight.partial ? static_cast<void*>(output) : static_cast<void*>(scratch.output.get());
        plan.multiply(modelopt->handle, scratch.payload.get(), weight.payload.get(), target,
                      weight.partial ? 1.0f : weight.alpha, modelopt_workspace.get(), stream);
        if (!weight.partial) {
            const size_t entries = count * weight.rows;
            modelopt_widen<<<grid(entries), block, 0, stream>>>(scratch.output.get(), output, entries);
        }
        if (trace) trace_projection(input, weight, target, scratch, plan, residual_buffer, count, layer, projection);
    }

    void project_modelopt(const float* input, const ModelOptWeight& weight, float* output,
                          size_t layer, std::string_view projection) const {
        project_modelopt(input, weight, output, modelopt_scratch, *weight.plan, 1, residual.get(), layer, projection);
    }

    void project_modelopt_block(const BlockBuffers& b, const float* input, const ModelOptWeight& weight,
                                float* output, size_t count, size_t layer, std::string_view projection) const {
        if (count == 1) {
            project_modelopt(input, weight, output, modelopt_scratch, *weight.plan, count, b.residual.get(), layer, projection);
            return;
        }
        auto& [scratch, plans] = *b.modelopt;
        const auto [plan, created] = plans.try_emplace({count, {weight.rows, weight.width, weight.partial}});
        if (created)
            plan->second.initialize(modelopt->handle, modelopt->preferences, modelopt_workspace_bytes,
                                    weight.rows, weight.width, count, weight.partial,
                                    scratch.scales.get(), weight.scales.get());
        project_modelopt(input, weight, output, scratch, plan->second, count, b.residual.get(), layer, projection);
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

    BlockBuffers allocate_block(const Config& c, size_t capacity, size_t count,
                                BlockProjection projection, bool predict_all, bool partitioned_attention = false) {
        select();
        BlockBuffers b;
        const size_t heads = c.heads / 2, kv_heads = c.kv_heads / 2;
        const size_t qw = heads * c.dim, kw = kv_heads * c.dim;
        b.residual = allocate_temporary<float>(product(count, c.hidden));
        b.norm = allocate_temporary<float>(product(count, c.hidden));
        b.query = allocate_temporary<float>(product(count, qw));
        b.key = allocate_temporary<float>(product(count, kw));
        b.attention = allocate_temporary<float>(product(count, qw));
        b.partitioned_attention = partitioned_attention;
        const size_t scratch_width = partitioned_attention
            ? product(attention_parts(capacity), c.dim + 2) : capacity;
        b.scores = allocate_temporary<float>(product(product(count, heads), scratch_width));
        b.gate = allocate_temporary<float>(product(count, c.intermediate / 2));
        b.up = allocate_temporary<float>(product(count, c.intermediate / 2));
        b.attention_partial = allocate_temporary<float>(product(count, c.hidden));
        b.mlp_partial = allocate_temporary<float>(product(count, c.hidden));
        b.coefficients = allocate_temporary<float2>(product(count, c.dim / 2));
        b.tokens = allocate_temporary<int>(count);
        if (projection == BlockProjection::modelopt && count > 1) {
            b.modelopt = std::make_unique<ModelOptBlock>();
            b.modelopt->scratch = allocate_modelopt_scratch(c, count, true);
        } else if (projection == BlockProjection::bf16 || projection == BlockProjection::bf16x2) {
            const size_t elements = product(count, std::max({c.hidden, qw, c.intermediate / 2}));
            b.gemm_input = allocate_temporary<BF16>(elements);
            if (projection == BlockProjection::bf16x2) b.gemm_input_low = allocate_temporary<BF16>(elements);
        }
        if (predict_all && id == 1) {
            b.logits = allocate_temporary<float>(product(count, c.vocab));
            b.predictions = allocate_temporary<int>(count);
        }
        return b;
    }

    void begin_block(const Config& c, size_t base_position, const BlockBuffers& b, size_t count) {
        select();
        embed_block<<<dim3(grid(c.hidden), count), block, 0, stream>>>(
            embedding.get(), b.residual.get(), c.hidden, b.tokens.get(), count);
        rope_coefficients_block<<<dim3(grid(c.dim / 2), count), block, 0, stream>>>(
            frequencies.get(), b.coefficients.get(), c.dim / 2, base_position);
        check(cudaGetLastError(), "launch TP2 block embedding and RoPE coefficients");
    }

    void project_group_block(const BlockBuffers& b, size_t width, size_t count, bool fused,
                             ProjectionRows a, ProjectionRows second, ProjectionRows third = {}) const {
        if (b.gemm_input) {
            pack_gemm_input(b, b.norm.get(), width, count);
            project_gemm(b, a, width, count);
            project_gemm(b, second, width, count);
            if (third.rows) project_gemm(b, third, width, count);
        } else if (fused) {
            const size_t rows = a.rows + second.rows + third.rows;
            linear_fused_block<<<dim3(grid(rows, warps), count), warp * warps, 0, stream>>>(
                b.norm.get(), width, a, second, third);
        } else {
            linear_block<<<dim3(grid(a.rows, warps), count), warp * warps, 0, stream>>>(
                b.norm.get(), a.weight, a.output, a.rows, width);
            linear_block<<<dim3(grid(second.rows, warps), count), warp * warps, 0, stream>>>(
                b.norm.get(), second.weight, second.output, second.rows, width);
            if (third.rows)
                linear_block<<<dim3(grid(third.rows, warps), count), warp * warps, 0, stream>>>(
                    b.norm.get(), third.weight, third.output, third.rows, width);
        }
    }

    void initialize_gemm() {
        select();
        if (blas) return;
        check_blas(cublasCreate(&blas), "create TP2 cuBLAS handle");
        check_blas(cublasSetStream(blas, stream), "bind TP2 cuBLAS handle to rank stream");
    }

    void pack_gemm_input(const BlockBuffers& buffers, const float* source, size_t width, size_t count) const {
        pack_bf16_block<<<grid(width * count), block, 0, stream>>>(
            source, buffers.gemm_input.get(), buffers.gemm_input_low.get(), width * count);
        check(cudaGetLastError(), "pack TP2 GEMM input as BF16");
    }

    void project_gemm(const BlockBuffers& buffers, ProjectionRows projection, size_t width, size_t count) const {
        const float alpha = 1.0f;
        // Row-major Y = X W^T is column-major Y^T = W X^T.
        const auto run = [&](const BF16* input, float beta) {
            check_blas(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, int(projection.rows), int(count), int(width),
                                   &alpha, projection.weight, CUDA_R_16BF, int(width),
                                   input, CUDA_R_16BF, int(width), &beta,
                                   projection.output, CUDA_R_32F, int(projection.rows),
                                   CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "execute TP2 BF16 projection GEMM");
        };
        run(buffers.gemm_input.get(), 0.0f);
        if (buffers.gemm_input_low) run(buffers.gemm_input_low.get(), 1.0f);
    }

    void project_block(const BlockBuffers& b, const float* input, ProjectionRows projection,
                       size_t width, size_t count) const {
        if (b.gemm_input) {
            pack_gemm_input(b, input, width, count);
            project_gemm(b, projection, width, count);
        } else {
            linear_block<<<dim3(grid(projection.rows, warps), count), warp * warps, 0, stream>>>(
                input, projection.weight, projection.output, projection.rows, width);
        }
    }

    void attention_rank_block(const Config& c, size_t layer_index, size_t base_position,
                              size_t count, bool fused, const BlockBuffers& b) {
        const Layer& layer = layers[layer_index];
        const size_t heads = c.heads / 2, kv_heads = c.kv_heads / 2;
        const size_t qw = heads * c.dim, kw = kv_heads * c.dim;
        const size_t length = base_position + count;
        rms_block<<<dim3(1, count), block, 0, stream>>>(
            b.residual.get(), layer.pre.get(), b.norm.get(), c.hidden, float(c.epsilon));
        float* const value_slot = layer.values.get() + base_position * kw;
        if (layer.modelopt) {
            project_modelopt_block(b, b.norm.get(), layer.modelopt->q, b.query.get(), count, layer_index, "self_attn.q_proj");
            project_modelopt_block(b, b.norm.get(), layer.modelopt->k, b.key.get(), count, layer_index, "self_attn.k_proj");
            project_modelopt_block(b, b.norm.get(), layer.modelopt->v, value_slot, count, layer_index, "self_attn.v_proj");
        } else {
            project_group_block(b, c.hidden, count, fused,
                {layer.q.get(), b.query.get(), qw}, {layer.k.get(), b.key.get(), kw}, {layer.v.get(), value_slot, kw});
        }
        prepare_heads_block<<<dim3(heads + kv_heads, count), block, 0, stream>>>(
            b.query.get(), b.key.get(), layer.qnorm.get(), layer.knorm.get(), layer.keys.get(),
            b.coefficients.get(), c.dim, heads, kv_heads, base_position, float(c.epsilon));
        if (b.partitioned_attention) {
            const size_t parts = attention_parts(length);
            const size_t tile = grid(length, parts);
            partition_causal_attention<<<dim3(parts, heads, count), block, tile * sizeof(float), stream>>>(
                b.query.get(), layer.keys.get(), layer.values.get(), b.scores.get(),
                c.dim, kv_heads, heads / kv_heads, base_position, tile);
            merge_causal_attention<<<dim3(heads, count), block, 0, stream>>>(
                b.scores.get(), b.attention.get(), c.dim, parts);
        } else {
            attention_scores_block<<<dim3(grid(length, warps), heads, count), warp * warps, 0, stream>>>(
                b.query.get(), layer.keys.get(), b.scores.get(), c.dim, kv_heads, heads / kv_heads,
                length, base_position);
            softmax_block<<<dim3(heads, count), block, 0, stream>>>(b.scores.get(), length, base_position);
            attention_values_block<<<dim3(heads, count), block, 0, stream>>>(
                b.scores.get(), layer.values.get(), b.attention.get(), c.dim, kv_heads,
                heads / kv_heads, length, base_position);
        }
        if (layer.modelopt)
            project_modelopt_block(b, b.attention.get(), layer.modelopt->o, b.attention_partial.get(), count,
                                   layer_index, "self_attn.o_proj");
        else
            project_block(b, b.attention.get(), {layer.o.get(), b.attention_partial.get(), c.hidden}, qw, count);
        check(cudaGetLastError(), "launch TP2 block attention partial");
    }

    void mlp_rank_block(const Config& c, size_t layer_index, size_t count,
                        bool fused, const BlockBuffers& b) {
        const Layer& layer = layers[layer_index];
        const size_t width = c.intermediate / 2;
        rms_block<<<dim3(1, count), block, 0, stream>>>(
            b.residual.get(), layer.post.get(), b.norm.get(), c.hidden, float(c.epsilon));
        if (layer.modelopt) {
            project_modelopt_block(b, b.norm.get(), layer.modelopt->gate, b.gate.get(), count, layer_index, "mlp.gate_proj");
            project_modelopt_block(b, b.norm.get(), layer.modelopt->up, b.up.get(), count, layer_index, "mlp.up_proj");
        } else {
            project_group_block(b, c.hidden, count, fused,
                {layer.gate.get(), b.gate.get(), width}, {layer.up.get(), b.up.get(), width});
        }
        swiglu_block<<<grid(width * count), block, 0, stream>>>(b.gate.get(), b.up.get(), width, count);
        if (layer.modelopt)
            project_modelopt_block(b, b.gate.get(), layer.modelopt->down, b.mlp_partial.get(), count, layer_index, "mlp.down_proj");
        else
            project_block(b, b.gate.get(), {layer.down.get(), b.mlp_partial.get(), c.hidden}, width, count);
        check(cudaGetLastError(), "launch TP2 block MLP partial");
    }

    void predict_block(const Config& c, size_t count, const BlockBuffers& b) {
        select();
        rms_block<<<dim3(1, count), block, 0, stream>>>(
            b.residual.get(), final_norm.get(), b.norm.get(), c.hidden, float(c.epsilon));
        project_block(b, b.norm.get(), {head ? head.get() : embedding.get(), b.logits.get(), c.vocab},
                      c.hidden, count);
        greedy_block<<<count, block, 0, stream>>>(b.logits.get(), int(c.vocab), b.predictions.get(), count);
        check(cudaGetLastError(), "launch TP2 block logits and argmax");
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
        if (layer.modelopt) {
            project_modelopt(norm.get(), layer.modelopt->q, query.get(), layer_index, "self_attn.q_proj");
            project_modelopt(norm.get(), layer.modelopt->k, key.get(), layer_index, "self_attn.k_proj");
            project_modelopt(norm.get(), layer.modelopt->v, value_slot, layer_index, "self_attn.v_proj");
        } else {
            project_group(c.hidden, fused, {layer.q.get(), query.get(), qw}, {layer.k.get(), key.get(), kw},
                          {layer.v.get(), value_slot, kw});
        }
        prepare_heads<<<heads + kv_heads, block, 0, stream>>>(
            query.get(), key.get(), layer.qnorm.get(), layer.knorm.get(), key_slot, coefficients.get(),
            c.dim, heads, float(c.epsilon));
        if (decode_attention_scratch) {
            const size_t parts = attention_parts(length);
            const size_t tile = grid(length, parts);
            partition_causal_attention<<<dim3(parts, heads), block, tile * sizeof(float), stream>>>(
                query.get(), layer.keys.get(), layer.values.get(), decode_attention_scratch.get(),
                c.dim, kv_heads, heads / kv_heads, position, tile);
            merge_causal_attention<<<heads, block, 0, stream>>>(
                decode_attention_scratch.get(), attention.get(), c.dim, parts);
        } else {
            attention_scores<<<dim3(grid(length, warps), heads), warp * warps, 0, stream>>>(
                query.get(), layer.keys.get(), scores.get(), c.dim, kv_heads, heads / kv_heads, length);
            softmax<<<heads, block, 0, stream>>>(scores.get(), length);
            attention_values<<<heads, block, 0, stream>>>(
                scores.get(), layer.values.get(), attention.get(), c.dim, kv_heads, heads / kv_heads, length);
        }
        if (layer.modelopt)
            project_modelopt(attention.get(), layer.modelopt->o, attention_partial.get(), layer_index, "self_attn.o_proj");
        else
            project(attention.get(), layer.o.get(), attention_partial.get(), c.hidden, qw);
        check(cudaGetLastError(), "launch TP2 attention partial");
    }

    void mlp_rank(const Config& c, size_t layer_index, bool fused) {
        const Layer& layer = layers[layer_index];
        const size_t width = c.intermediate / 2;
        rms<<<1, block, 0, stream>>>(residual.get(), layer.post.get(), norm.get(), c.hidden, float(c.epsilon));
        if (layer.modelopt) {
            project_modelopt(norm.get(), layer.modelopt->gate, gate.get(), layer_index, "mlp.gate_proj");
            project_modelopt(norm.get(), layer.modelopt->up, up.get(), layer_index, "mlp.up_proj");
        } else {
            project_group(c.hidden, fused, {layer.gate.get(), gate.get(), width}, {layer.up.get(), up.get(), width});
        }
        swiglu<<<grid(width), block, 0, stream>>>(gate.get(), up.get(), width);
        if (layer.modelopt)
            project_modelopt(gate.get(), layer.modelopt->down, mlp_partial.get(), layer_index, "mlp.down_proj");
        else
            project(gate.get(), layer.down.get(), mlp_partial.get(), c.hidden, width);
        check(cudaGetLastError(), "launch TP2 MLP partial");
    }

    void publish(cudaEvent_t event) const { check(cudaEventRecord(event, stream), "publish TP2 partial"); }

    void reduce(cudaEvent_t event, float* residual, const float* local, const float* peer, size_t width, float alpha) {
        check(cudaStreamWaitEvent(stream, event), "wait for remote TP2 partial");
        if (alpha)
            modelopt_add_residual<true><<<grid(width), block, 0, stream>>>(residual, local, peer, width, alpha);
        else
            sum_peer_residual<<<grid(width), block, 0, stream>>>(residual, local, peer, width);
        check(cudaGetLastError(), "launch peer FP32 reduction");
    }

    int predict(const Config& c, const float* last_residual, std::span<float> output) {
        rms<<<1, block, 0, stream>>>(last_residual, final_norm.get(), norm.get(), c.hidden, float(c.epsilon));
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
    std::optional<ModelOptTrace> trace;
    size_t position = 0, returned_ids = 0, logit_copies = 0;
    size_t target_forward_vectors = 0, input_vectors = 0;
    size_t collective_groups = 0, prefill_chunk_size = 0, prefill_chunks = 0;
    size_t modelopt_matrix_chunks = 0;
    bool prefill_partitioned = false;
    const char* prefill_projection = "simt-fp32";
    size_t verified_blocks = 0, verified_proposals = 0;
    bool pending_verification = false;
    size_t pending_position = 0, pending_count = 0;
    Rank first{0}, second{1};
    std::unique_ptr<dflash2::Runtime<Rank>> draft;
    std::optional<BlockBuffers> verify_first, verify_second;

    void trace_reduction(size_t layer, std::string_view projection, const float* a, const float* b) {
        if (!first.trace) return;
        first.select();
        first.trace_residual(layer, projection, c.hidden, a);
        second.select();
        second.trace_residual(layer, projection, c.hidden, b);
    }

    void trace_input(size_t base, std::span<const int> inputs) {
        const bool active = trace && trace->position >= base && trace->position - base < inputs.size();
        first.trace = second.trace = active ? &*trace : nullptr;
        if (active) {
            first.trace_row = second.trace_row = trace->position - base;
            first.trace_token = second.trace_token = inputs[first.trace_row];
        }
    }

#ifdef SM120_TP2_NCCL
    NcclPair nccl;

    void all_reduce(float* a, float* b, float* residual_a, float* residual_b, size_t width, float alpha) {
        nccl.sum(a, b, width, first.stream, second.stream);
        const auto add = [&](Rank& rank, float* residual, const float* result) {
            rank.select();
            if (alpha)
                modelopt_add_residual<false><<<grid(width), block, 0, rank.stream>>>(residual, result, nullptr, width, alpha);
            else
                add_residual<<<grid(width), block, 0, rank.stream>>>(residual, result, width);
            check(cudaGetLastError(), "add NCCL result to the residual");
        };
        add(first, residual_a, a);
        add(second, residual_b, b);
    }

    void layer_nccl(size_t i, float attention_alpha, float mlp_alpha) {
        first.select();
        first.attention_rank(c, i, position, fused);
        second.select();
        second.attention_rank(c, i, position, fused);
        all_reduce(first.attention_partial.get(), second.attention_partial.get(),
                   first.residual.get(), second.residual.get(), c.hidden, attention_alpha);
        trace_reduction(i, "self_attn.o_proj", first.residual.get(), second.residual.get());
        first.select();
        first.mlp_rank(c, i, fused);
        second.select();
        second.mlp_rank(c, i, fused);
        all_reduce(first.mlp_partial.get(), second.mlp_partial.get(),
                   first.residual.get(), second.residual.get(), c.hidden, mlp_alpha);
        trace_reduction(i, "mlp.down_proj", first.residual.get(), second.residual.get());
    }

    void layer_nccl_block(size_t i, size_t base_position, size_t count, float attention_alpha, float mlp_alpha,
                         BlockBuffers& a, BlockBuffers& b) {
        const size_t width = product(c.hidden, count);
        first.select();
        first.attention_rank_block(c, i, base_position, count, fused, a);
        second.select();
        second.attention_rank_block(c, i, base_position, count, fused, b);
        all_reduce(a.attention_partial.get(), b.attention_partial.get(),
                   a.residual.get(), b.residual.get(), width, attention_alpha);
        trace_reduction(i, "self_attn.o_proj", a.residual.get(), b.residual.get());
        first.select();
        first.mlp_rank_block(c, i, count, fused, a);
        second.select();
        second.mlp_rank_block(c, i, count, fused, b);
        all_reduce(a.mlp_partial.get(), b.mlp_partial.get(), a.residual.get(), b.residual.get(), width, mlp_alpha);
        trace_reduction(i, "mlp.down_proj", a.residual.get(), b.residual.get());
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
    TP2(const Model& model, Config config, size_t length, bool fused_projections, bool nccl_collective,
        const std::filesystem::path* packed)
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
        first.initialize(model, c, capacity, !use_nccl, staging, packed);
        second.initialize(model, c, capacity, !use_nccl, staging, packed);
        if (packed) prefill_projection = "cublaslt-nvfp4-w4a4";
    }

    ~TP2() {
#ifdef SM120_TP2_NCCL
        nccl.abort();
#endif
        if (cudaSetDevice(first.id) == cudaSuccess) cudaStreamSynchronize(first.stream);
        if (cudaSetDevice(second.id) == cudaSuccess) cudaStreamSynchronize(second.stream);
    }

    void enable_dflash2(const Model& model, dflash2::DFlash2Config config, bool tiled_top_k) {
        draft = std::make_unique<dflash2::Runtime<Rank>>(second, model, std::move(config), capacity, tiled_top_k);
    }

    dflash2::Proposal propose_dflash2(int anchor, bool trace) {
        if (!draft || pending_verification || anchor < 0 || size_t(anchor) >= c.vocab)
            throw std::runtime_error("Invalid DFlash2 proposal request");
        return draft->propose(anchor, position, trace);
    }

    size_t cursor() const { return position; }
    size_t conditioned_rows() const { return draft ? draft->conditioned() : 0; }

    void trace_modelopt(ModelOptTrace settings) { trace = std::move(settings); }

    int step(int input, bool predict, std::span<float> output = {}, bool capture_draft = true) {
        if (pending_verification || input < 0 || size_t(input) >= c.vocab || position >= capacity ||
            (!output.empty() && (!predict || output.size() != c.vocab)))
            throw std::runtime_error("Invalid TP2 token, context or logit span");
        trace_input(position, std::span(&input, 1));
        first.begin(c, position, input);
        second.begin(c, position, input);
        for (size_t i = 0; i < c.layers; ++i) {
            const auto* fp4 = first.layers[i].modelopt.get();
            const float attention_alpha = fp4 ? fp4->o.alpha : 0.0f;
            const float mlp_alpha = fp4 ? fp4->down.alpha : 0.0f;
#ifdef SM120_TP2_NCCL
            if (use_nccl) {
                layer_nccl(i, attention_alpha, mlp_alpha);
                if (draft && capture_draft) draft->capture_boundary(i + 1, position, second.residual.get());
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
            first.reduce(second.attention_ready, first.residual.get(), first.attention_partial.get(),
                         second.attention_partial.get(), c.hidden, attention_alpha);
            first.trace_residual(i, "self_attn.o_proj", c.hidden, first.residual.get());
            first.mlp_rank(c, i, fused);
            first.publish(first.mlp_ready);
            second.select();
            second.reduce(first.attention_ready, second.residual.get(), second.attention_partial.get(),
                          first.attention_partial.get(), c.hidden, attention_alpha);
            second.trace_residual(i, "self_attn.o_proj", c.hidden, second.residual.get());
            second.mlp_rank(c, i, fused);
            second.publish(second.mlp_ready);

            first.select();
            first.reduce(second.mlp_ready, first.residual.get(), first.mlp_partial.get(),
                         second.mlp_partial.get(), c.hidden, mlp_alpha);
            second.select();
            second.reduce(first.mlp_ready, second.residual.get(), second.mlp_partial.get(),
                          first.mlp_partial.get(), c.hidden, mlp_alpha);
            trace_reduction(i, "mlp.down_proj", first.residual.get(), second.residual.get());
            if (draft && capture_draft) draft->capture_boundary(i + 1, position, second.residual.get());
        }
        int result = -1;
        if (predict) {
            result = second.predict(c, second.residual.get(), output);
            ++returned_ids;
            logit_copies += !output.empty();
        }
        ++position;
        ++target_forward_vectors;
        ++input_vectors;
        ++collective_groups;
        return result;
    }

private:
    void forward_block(std::span<const int> inputs, size_t base_position, BlockBuffers& a, BlockBuffers& b) {
        const size_t count = inputs.size();
        const size_t width = product(c.hidden, count);
        trace_input(base_position, inputs);
        first.select();
        check(cudaMemcpyAsync(a.tokens.get(), inputs.data(), inputs.size_bytes(),
                              cudaMemcpyHostToDevice, first.stream), "upload TP2 block tokens to rank 0");
        second.select();
        check(cudaMemcpyAsync(b.tokens.get(), inputs.data(), inputs.size_bytes(),
                              cudaMemcpyHostToDevice, second.stream), "upload TP2 block tokens to rank 1");
        first.begin_block(c, base_position, a, count);
        second.begin_block(c, base_position, b, count);
        for (size_t i = 0; i < c.layers; ++i) {
            const auto* fp4 = first.layers[i].modelopt.get();
            const float attention_alpha = fp4 ? fp4->o.alpha : 0.0f;
            const float mlp_alpha = fp4 ? fp4->down.alpha : 0.0f;
#ifdef SM120_TP2_NCCL
            if (use_nccl) {
                layer_nccl_block(i, base_position, count, attention_alpha, mlp_alpha, a, b);
                if (draft) draft->capture_boundary(i + 1, base_position, b.residual.get(), count);
                continue;
            }
#endif
            first.select();
            first.attention_rank_block(c, i, base_position, count, fused, a);
            first.publish(first.attention_ready);
            second.select();
            second.attention_rank_block(c, i, base_position, count, fused, b);
            second.publish(second.attention_ready);

            first.select();
            first.reduce(second.attention_ready, a.residual.get(), a.attention_partial.get(),
                         b.attention_partial.get(), width, attention_alpha);
            first.trace_residual(i, "self_attn.o_proj", c.hidden, a.residual.get());
            first.mlp_rank_block(c, i, count, fused, a);
            first.publish(first.mlp_ready);
            second.select();
            second.reduce(first.attention_ready, b.residual.get(), b.attention_partial.get(),
                          a.attention_partial.get(), width, attention_alpha);
            second.trace_residual(i, "self_attn.o_proj", c.hidden, b.residual.get());
            second.mlp_rank_block(c, i, count, fused, b);
            second.publish(second.mlp_ready);

            first.select();
            first.reduce(second.mlp_ready, a.residual.get(), a.mlp_partial.get(), b.mlp_partial.get(), width, mlp_alpha);
            second.select();
            second.reduce(first.mlp_ready, b.residual.get(), b.mlp_partial.get(), a.mlp_partial.get(), width, mlp_alpha);
            trace_reduction(i, "mlp.down_proj", a.residual.get(), b.residual.get());
            if (draft) draft->capture_boundary(i + 1, base_position, b.residual.get(), count);
        }
        target_forward_vectors += count;
        input_vectors += count;
        ++collective_groups;
    }

    void synchronize_block() {
        first.select();
        check(cudaStreamSynchronize(first.stream), "complete TP2 block rank 0");
        second.select();
        check(cudaStreamSynchronize(second.stream), "complete TP2 block rank 1");
    }

public:
    int prefill(std::span<const int> inputs, size_t chunk_size, BlockProjection projection,
                bool partitioned_attention, std::span<float> output) {
        if (position || pending_verification || inputs.empty() || inputs.size() > capacity ||
            !chunk_size || chunk_size > max_prefill_chunk ||
            (!output.empty() && output.size() != c.vocab) ||
            std::any_of(inputs.begin(), inputs.end(), [&](int token) {
                return token < 0 || size_t(token) >= c.vocab;
            }))
            throw std::runtime_error("Invalid TP2 chunked prefill request");

        if (projection == BlockProjection::bf16 || projection == BlockProjection::bf16x2) {
            first.initialize_gemm();
            second.initialize_gemm();
        }
        const size_t rows = std::min(chunk_size, inputs.size());
        auto a = first.allocate_block(c, inputs.size(), rows, projection, false, partitioned_attention);
        auto b = second.allocate_block(c, inputs.size(), rows, projection, false, partitioned_attention);
        size_t last_row = 0;
        for (size_t offset = 0; offset < inputs.size(); offset += rows) {
            const auto part = inputs.subspan(offset, std::min(rows, inputs.size() - offset));
            forward_block(part, offset, a, b);
            ++prefill_chunks;
            if (projection == BlockProjection::modelopt && part.size() > 1) ++modelopt_matrix_chunks;
            last_row = part.size() - 1;
        }
        second.select();
        const int prediction = second.predict(c, b.residual.get() + last_row * c.hidden, output);
        synchronize_block();
        position = inputs.size();
        prefill_chunk_size = chunk_size;
        prefill_partitioned = partitioned_attention;
        if (projection == BlockProjection::bf16) prefill_projection = "cublas-bf16-fp32";
        if (projection == BlockProjection::bf16x2) prefill_projection = "cublas-bf16x2-fp32";
        if (modelopt_matrix_chunks) prefill_projection = "cublaslt-nvfp4-w4a4-matrix";
        ++returned_ids;
        logit_copies += !output.empty();
        return prediction;
    }

    void enable_partitioned_decode() {
        const size_t entries = product(product(c.heads / 2, attention_parts(capacity)), c.dim + 2);
        for (auto* rank : {&first, &second}) {
            rank->select();
            rank->decode_attention_scratch = rank->allocate<float>(entries);
        }
    }

    void enable_gemm_verification() {
        first.initialize_gemm();
        second.initialize_gemm();
        const size_t rows = std::min(capacity, size_t(16));
        verify_first.emplace(first.allocate_block(c, capacity, rows, BlockProjection::bf16x2, false, true));
        verify_second.emplace(second.allocate_block(c, capacity, rows, BlockProjection::bf16x2, true, true));
    }

    std::vector<int> verify_block(std::span<const int> proposals) {
        const size_t count = proposals.size();
        if (pending_verification || !count || count > 16 || position > capacity ||
            count > capacity - position ||
            std::any_of(proposals.begin(), proposals.end(), [&](int token) {
                return token < 0 || size_t(token) >= c.vocab;
            }))
            throw std::runtime_error("Invalid TP2 greedy block verification request");

        std::optional<BlockBuffers> temporary_first, temporary_second;
        if (!verify_first) {
            temporary_first.emplace(first.allocate_block(c, position + count, count, BlockProjection::simt, false));
            temporary_second.emplace(second.allocate_block(c, position + count, count, BlockProjection::simt, true));
        }
        auto& a = verify_first ? *verify_first : *temporary_first;
        auto& b = verify_second ? *verify_second : *temporary_second;
        const size_t base_position = position;
        forward_block(proposals, base_position, a, b);
        second.predict_block(c, count, b);
        synchronize_block();
        std::vector<int> predictions(count);
        check(cudaMemcpy(predictions.data(), b.predictions.get(), count * sizeof(int), cudaMemcpyDeviceToHost),
              "return TP2 block target tokens");
        if (std::any_of(predictions.begin(), predictions.end(), [](int token) { return token < 0; }))
            throw std::runtime_error("TP2 block produced a non-finite target logit");

        pending_verification = true;
        pending_position = base_position;
        pending_count = count;
        ++verified_blocks;
        verified_proposals += count;
        returned_ids += count;
        return predictions;
    }

    void compare_block_sequential(std::span<const int> proposals, std::span<const int> block_predictions) {
        if (!pending_verification || proposals.size() != pending_count ||
            block_predictions.size() != pending_count || position != pending_position)
            throw std::runtime_error("Invalid TP2 sequential verification oracle request");
        const size_t base = pending_position;
        const size_t width = product(c.kv_heads / 2, c.dim);
        const size_t entries = product(product(product(c.layers, 2), pending_count), width);
        first.select();
        auto saved_first = first.allocate_temporary<float>(entries);
        second.select();
        auto saved_second = second.allocate_temporary<float>(entries);
        first.transfer_cache_range(saved_first.get(), base, pending_count, width, false);
        second.transfer_cache_range(saved_second.get(), base, pending_count, width, false);
        pending_verification = false;
        position = base;
        std::vector<int> sequential;
        sequential.reserve(proposals.size());
        for (const int proposal : proposals) sequential.push_back(step(proposal, true, {}, false));
        first.transfer_cache_range(saved_first.get(), base, pending_count, width, true);
        second.transfer_cache_range(saved_second.get(), base, pending_count, width, true);
        synchronize_block();
        position = base;
        pending_verification = true;
        pending_position = base;
        if (sequential.size() != block_predictions.size() ||
            !std::equal(sequential.begin(), sequential.end(), block_predictions.begin()))
            throw std::runtime_error("TP2 block target argmax differs from sequential target oracle");
    }

    void commit_verified(std::size_t accepted) {
        if (!pending_verification || position != pending_position || accepted > pending_count)
            throw std::runtime_error("Invalid TP2 greedy verification commit");
        position += accepted;
        pending_verification = false;
        pending_position = pending_count = 0;
    }

    void report() const {
        const size_t collectives = target_forward_vectors * c.layers * 2;
        const size_t peer_reads = use_nccl ? 0 : collectives * 2;
        std::cout << ",\"placement\":\"tp2\",\"collective_transport\":\""
                  << (use_nccl ? "nccl" : "p2p-peer-load") << '"';
#ifdef SM120_TP2_NCCL
        if (use_nccl) std::cout << ",\"nccl_version\":" << nccl.version;
#endif
        if (first.modelopt)
            std::cout << ",\"weights\":\"sm120-p42\",\"head\":\"bf16-fp32-cuda\""
                      << ",\"decode_projection\":\"cublaslt-nvfp4-w4a4\""
                      << ",\"column_projection_reduction\":\"unscaled-fp32-sum-then-alpha-bf16\""
                      << ",\"native_w4a4_calls\":" << collective_groups * c.layers * 7 * 2
                      << ",\"native_w4a4_matrix_calls\":" << modelopt_matrix_chunks * c.layers * 7 * 2;
        std::cout
                  << ",\"fused_projections\":" << (fused ? "true" : "false")
                  << ",\"prefill_attention\":\"" << (prefill_partitioned ? "partitioned-fp32" : "dense-fp32") << '"'
                  << ",\"decode_attention\":\"" << (first.decode_attention_scratch ? "partitioned-fp32" : "dense-fp32") << '"'
                  << ",\"prefill_projection\":\"" << prefill_projection << '"'
                  << ",\"prefill_chunk_size\":" << prefill_chunk_size
                  << ",\"prefill_chunks\":" << prefill_chunks
                  << ",\"logical_position\":" << position
                  << ",\"verification_projection\":\"" << (verify_first ? "cublas-bf16x2-fp32" : "simt-fp32") << '"'
                  << ",\"speculative_verify_blocks\":" << verified_blocks
                  << ",\"speculative_verified_proposals\":" << verified_proposals
                  << ",\"resident_bytes\":[" << first.resident_bytes << ',' << second.resident_bytes << ']'
                  << ",\"kv_format\":\"fp32\",\"kv_bytes_per_token\":"
                  << 2 * c.layers * c.dim * c.kv_heads * sizeof(float)
                  << ",\"transfers\":{\"forward_steps\":" << target_forward_vectors
                  << ",\"fp32_collectives\":" << collectives
                  << ",\"fp32_collective_launches\":" << collective_groups * c.layers * 2
                  << ",\"collective_vector_bytes\":" << collectives * c.hidden * sizeof(float)
                  << ",\"peer_partial_reads\":" << peer_reads
                  << ",\"peer_partial_read_bytes\":" << peer_reads * c.hidden * sizeof(float)
                  << ",\"weight_upload_bytes\":" << first.uploaded_bytes + second.uploaded_bytes
                  << ",\"host_to_device_token_args\":" << input_vectors * 2
                  << ",\"host_to_device_token_arg_bytes\":" << input_vectors * 2 * sizeof(int)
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
    "Usage: sm120-tp2 MODEL --ids ID[,ID...] [--generate N | --verify-ids ID[,ID...] [--verify-sequential]] [--fused-projections] "
    "[--prefill-chunk N [--prefill-simt | --prefill-bf16x2] [--prefill-partitioned]] [--collective p2p|nccl] [--logits] [--timings] "
    "[--dflash2 DRAFT [--dflash2-trace] [--dflash2-tiled-top-k] [--verify-sequential]] "
    "[--verify-bf16x2] [--decode-partitioned] [--modelopt [--modelopt-trace POSITION [--modelopt-replay DIR]]]";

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
    std::vector<size_t> ids, verify_ids;
    size_t count = 1, prefill_chunk = 0;
    std::optional<std::filesystem::path> draft_path;
    std::optional<size_t> trace_position;
    std::filesystem::path trace_replay;
    bool draft_trace = false, draft_tiled_top_k = false, verify_gemm = false, decode_partitioned = false;
    bool show_logits = false, timings = false, fused = false, use_nccl = false;
    bool modelopt = false;
    bool prefill_simt = false, prefill_bf16x2 = false, prefill_partitioned = false;
    bool verify_requested = false, verify_sequential = false, generate_requested = false;
    for (int i = 2; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--json") continue;
        if (flag == "--logits") { show_logits = true; continue; }
        if (flag == "--modelopt") { modelopt = true; continue; }
        if (flag == "--fused-projections") { fused = true; continue; }
        if (flag == "--prefill-partitioned") { prefill_partitioned = true; continue; }
        if (flag == "--prefill-simt") { prefill_simt = true; continue; }
        if (flag == "--prefill-bf16x2") { prefill_bf16x2 = true; continue; }
        if (flag == "--timings") { timings = true; continue; }
        if (flag == "--decode-partitioned") { decode_partitioned = true; continue; }
        if (flag == "--verify-bf16x2") { verify_gemm = true; continue; }
        if (flag == "--verify-sequential") { verify_sequential = true; continue; }
        if (flag == "--dflash2-trace") { draft_trace = true; continue; }
        if (flag == "--dflash2-tiled-top-k") { draft_tiled_top_k = true; continue; }
        if (flag != "--ids" && flag != "--generate" && flag != "--verify-ids" && flag != "--collective" &&
            flag != "--dflash2" && flag != "--prefill-chunk" &&
            flag != "--modelopt-trace" && flag != "--modelopt-replay")
            throw std::runtime_error("Unknown option: " + std::string(flag));
        if (++i == argc) throw std::runtime_error("Missing option value: " + std::string(flag));
        if (flag == "--ids") ids = parse_ids(argv[i]);
        else if (flag == "--modelopt-trace") trace_position = natural(argv[i]);
        else if (flag == "--modelopt-replay") trace_replay = argv[i];
        else if (flag == "--generate") { count = natural(argv[i]); generate_requested = true; }
        else if (flag == "--verify-ids") { verify_ids = parse_ids(argv[i]); verify_requested = true; }
        else if (flag == "--prefill-chunk") {
            prefill_chunk = natural(argv[i]);
            if (!prefill_chunk || prefill_chunk > max_prefill_chunk)
                throw std::runtime_error("--prefill-chunk must be between 1 and " + std::to_string(max_prefill_chunk));
        }
        else if (flag == "--dflash2") draft_path = argv[i];
        else {
            const std::string_view name(argv[i]);
            if (name != "p2p" && name != "nccl") throw std::runtime_error("Unknown TP2 collective: " + std::string(name));
            use_nccl = name == "nccl";
        }
    }
    if (ids.empty()) throw std::runtime_error("A nonempty prompt is required");
    if (trace_position && (!modelopt || *trace_position >= ids.size()))
        throw std::runtime_error("--modelopt-trace requires --modelopt and a prompt position");
    if (!trace_replay.empty() && (prefill_chunk || !trace_position || !std::filesystem::is_directory(trace_replay)))
        throw std::runtime_error("--modelopt-replay requires sequential prefill, --modelopt-trace and a replay directory");
    if (modelopt && (fused || prefill_simt || prefill_bf16x2 ||
                     draft_path || draft_trace || draft_tiled_top_k || verify_requested || verify_sequential || verify_gemm))
        throw std::runtime_error("--modelopt cannot be combined with fused projections, BF16 prefill overrides or speculation");
    if (prefill_partitioned && !prefill_chunk) throw std::runtime_error("--prefill-partitioned requires --prefill-chunk");
    if (prefill_simt && !prefill_chunk) throw std::runtime_error("--prefill-simt requires --prefill-chunk");
    if (prefill_bf16x2 && !prefill_chunk) throw std::runtime_error("--prefill-bf16x2 requires --prefill-chunk");
    if (prefill_simt && prefill_bf16x2) throw std::runtime_error("--prefill-simt and --prefill-bf16x2 cannot be combined");
    if (verify_requested && (verify_ids.empty() || generate_requested || show_logits))
        throw std::runtime_error("--verify-ids requires a nonempty proposal list and cannot be combined with --generate or --logits");
    if (verify_sequential && !verify_requested && !draft_path)
        throw std::runtime_error("--verify-sequential requires --verify-ids or --dflash2");
    if (draft_path && (verify_requested || show_logits))
        throw std::runtime_error("--dflash2 cannot be combined with --verify-ids or --logits");
    if (verify_gemm && !draft_path && !verify_requested)
        throw std::runtime_error("--verify-bf16x2 requires --verify-ids or --dflash2");
    if (draft_trace && !draft_path) throw std::runtime_error("--dflash2-trace requires --dflash2");
    if (draft_tiled_top_k && !draft_path) throw std::runtime_error("--dflash2-tiled-top-k requires --dflash2");
#ifndef SM120_TP2_NCCL
    if (use_nccl) throw std::runtime_error("NCCL is available in the optional sm120-tp2-nccl binary");
#endif
    const auto start = Clock::now();
    const std::filesystem::path model_path(argv[1]);
    const Model model(model_path);
    const auto c = Config::read(model);
    if (ids.size() > c.context) throw std::runtime_error("Context exhausted");
    if (verify_requested) {
        if (verify_ids.size() > 16 || verify_ids.size() > c.context - ids.size())
            throw std::runtime_error("TP2 greedy verification supports 1-16 proposals within the context limit");
    } else if (count > c.context - ids.size()) {
        throw std::runtime_error("Context exhausted");
    }
    if (std::any_of(ids.begin(), ids.end(), [&](size_t id) { return id >= c.vocab; }))
        throw std::runtime_error("Prompt token ID is outside the vocabulary");
    if (std::any_of(verify_ids.begin(), verify_ids.end(), [&](size_t id) { return id >= c.vocab; }))
        throw std::runtime_error("Verification token ID is outside the vocabulary");
    const double eos = model.number("eos_token_id", -1);
    const int eos_token = eos >= 0 && eos < double(c.vocab) ? int(eos) : -1;
    const int additional_eos_token = c.vocab == 151936 ? 151643 : -1;
    const auto is_eos = [&](int id) { return id == eos_token || id == additional_eos_token; };
    const size_t runtime_capacity = ids.size() + (verify_requested ? verify_ids.size() : count);
    std::optional<Model> draft_model;
    std::optional<dflash2::DFlash2Config> draft_config;
    if (draft_path) {
        draft_model.emplace(*draft_path, ModelKind::dflash2);
        draft_config = dflash2::DFlash2Config::read(draft_model->config, c.hidden, c.vocab, c.layers);
    }
    TP2 runtime(model, c, runtime_capacity, fused, use_nccl, modelopt ? &model_path : nullptr);
    if (trace_position) runtime.trace_modelopt({*trace_position, trace_replay});
    if (draft_model) runtime.enable_dflash2(*draft_model, *draft_config, draft_tiled_top_k);
    if (verify_gemm) runtime.enable_gemm_verification();
    if (decode_partitioned) runtime.enable_partitioned_decode();
    const auto loaded = Clock::now();
    std::vector<float> logits(show_logits ? c.vocab : 0);
    int token;
    if (prefill_chunk) {
        const std::vector<int> input(ids.begin(), ids.end());
        const auto projection = modelopt ? BlockProjection::modelopt : prefill_simt ? BlockProjection::simt :
                                prefill_bf16x2 ? BlockProjection::bf16x2 : BlockProjection::bf16;
        token = runtime.prefill(input, prefill_chunk, projection, prefill_partitioned, logits);
    } else {
        for (size_t i = 0; i + 1 < ids.size(); ++i) runtime.step(int(ids[i]), false);
        token = runtime.step(int(ids.back()), true, logits);
    }
    const auto prefilled = Clock::now();
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10) << '{';
    if (show_logits) {
        std::cout << "\"prefill_logits\":";
        array(logits);
        std::cout << ",\"decode_logits\":[";
    }
    const int seed_prediction = token;
    std::vector<int> generated, verified_targets;
    std::vector<double> intervals;
    std::optional<sm120::speculative::m06::GreedyBlockDecision> decision;
    auto verify_started = Clock::now(), verify_finished = verify_started;
    auto oracle_started = verify_started, oracle_finished = verify_started;
    bool stopped_on_seed_eos = false;
    struct DraftCycle {
        size_t before, after, accepted, committed;
        int anchor;
        std::vector<int> proposed, candidates, target;
        double draft_ms, target_ms, oracle_ms;
    };
    std::vector<DraftCycle> draft_cycles;
    if (draft_path) {
        if (count) generated.push_back(token);
        while (generated.size() < count && !is_eos(token)) {
            const size_t remaining = count - generated.size();
            if (remaining == 1) {
                const auto before = Clock::now();
                token = runtime.step(token, true);
                intervals.push_back(ms(before, Clock::now()));
                generated.push_back(token);
                break;
            }
            const auto draft_start = Clock::now();
            auto proposed = runtime.propose_dflash2(token, draft_trace);
            const auto draft_end = Clock::now();
            const size_t available = std::min(proposed.tokens.size(), remaining - 1);
            std::vector<int> block_inputs{token};
            block_inputs.insert(block_inputs.end(), proposed.tokens.begin(), proposed.tokens.begin() + available);
            const auto before = runtime.cursor();
            const auto target_start = Clock::now();
            auto targets = runtime.verify_block(block_inputs);
            const auto target_end = Clock::now();
            const auto decided = sm120::speculative::m06::decide_greedy_block(
                std::span(block_inputs).subspan(1), std::span(targets).subspan(1), targets.front(),
                eos_token, additional_eos_token);
            const auto oracle_start = Clock::now();
            if (verify_sequential) runtime.compare_block_sequential(block_inputs, targets);
            const auto oracle_end = Clock::now();
            runtime.commit_verified(1 + decided.committed);
            draft_cycles.push_back({before, runtime.cursor(), decided.accepted, decided.committed, token,
                std::move(proposed.tokens), std::move(proposed.candidates), std::move(targets),
                ms(draft_start, draft_end), ms(target_start, target_end), ms(oracle_start, oracle_end)});
            generated.insert(generated.end(), decided.emitted.begin(), decided.emitted.end());
            if (decided.stopped_on_eos) break;
            token = decided.next_token;
        }
    } else if (verify_requested) {
        std::vector<int> proposals;
        proposals.reserve(verify_ids.size());
        for (const size_t id : verify_ids) proposals.push_back(int(id));
        if (is_eos(seed_prediction)) {
            stopped_on_seed_eos = true;
            decision.emplace();
            decision->next_token = seed_prediction;
            decision->stopped_on_eos = true;
            decision->emitted.push_back(seed_prediction);
        } else {
            verify_started = Clock::now();
            verified_targets = runtime.verify_block(proposals);
            verify_finished = Clock::now();
            decision = sm120::speculative::m06::decide_greedy_block(
                proposals, verified_targets, seed_prediction, eos_token, additional_eos_token);
            if (verify_sequential) {
                oracle_started = Clock::now();
                runtime.compare_block_sequential(proposals, verified_targets);
                oracle_finished = Clock::now();
            }
            runtime.commit_verified(decision->committed);
        }
        generated = decision->emitted;
    } else {
        for (size_t i = 0; i < count; ++i) {
            generated.push_back(token);
            if (is_eos(token) || i + 1 == count) break;
            const auto before = Clock::now();
            token = runtime.step(token, true, logits);
            intervals.push_back(ms(before, Clock::now()));
            if (show_logits) {
                if (i) std::cout << ',';
                array(logits);
            }
        }
    }
    runtime.finish();

    if (verify_requested) {
        std::cout << "\"speculative_verification\":{\"feature\":\"tp2-greedy-block-verify\",\"semantics\":\"exact-greedy\",\"seed_prediction\":"
                  << seed_prediction << ",\"candidate_ids\":";
        array(verify_ids);
        std::cout << ",\"target_after_candidate_ids\":";
        array(verified_targets);
        if (stopped_on_seed_eos) std::cout << ",\"stopped_on_seed_eos\":true";
        if (verify_sequential)
            std::cout << ",\"sequential_oracle\":\""
                      << (stopped_on_seed_eos ? "skipped_seed_eos" : "passed") << '"';
        std::cout << ",\"accepted_proposals\":" << decision->accepted
                  << ",\"committed_proposals\":" << decision->committed
                  << ",\"stopped_on_eos\":" << (decision->stopped_on_eos ? "true" : "false")
                  << ",\"logical_rollback_position\":" << ids.size() + decision->committed << "},";
    }
    if (draft_config) {
        std::cout << "\"dflash2\":{\"rank\":1,\"block_size\":" << draft_config->block_size
                  << ",\"top_k_backend\":\"" << (draft_tiled_top_k ? "tiled" : "scan") << '"'
                  << ",\"conditioned_rows\":" << runtime.conditioned_rows()
                  << ",\"capture_boundaries\":";
        array(draft_config->boundaries);
        std::cout << ",\"cycles\":[";
        for (size_t i = 0; i < draft_cycles.size(); ++i) {
            const auto& cycle = draft_cycles[i];
            if (i) std::cout << ',';
            std::cout << "{\"anchor\":" << cycle.anchor << ",\"before\":" << cycle.before
                      << ",\"after\":" << cycle.after << ",\"accepted_proposals\":" << cycle.accepted
                      << ",\"committed_proposals\":" << cycle.committed << ",\"proposed_ids\":";
            array(cycle.proposed);
            std::cout << ",\"target_after_input_ids\":";
            array(cycle.target);
            if (draft_trace) {
                std::cout << ",\"candidate_ids\":[";
                for (size_t slot = 0; slot < cycle.proposed.size(); ++slot) {
                    if (slot) std::cout << ',';
                    array(std::span(cycle.candidates).subspan(slot * draft_config->top_k, draft_config->top_k));
                }
                std::cout << ']';
            }
            if (timings) std::cout << ",\"draft_ms\":" << cycle.draft_ms << ",\"target_ms\":" << cycle.target_ms;
            if (verify_sequential) {
                std::cout << ",\"sequential_oracle\":\"passed\"";
                if (timings) std::cout << ",\"sequential_oracle_ms\":" << cycle.oracle_ms;
            }
            std::cout << '}';
        }
        std::cout << "]},";
    }
    if (show_logits) std::cout << "],";
    std::cout << "\"generated_ids\":";
    array(generated);
    if (timings) {
        std::cout << ",\"load_ms\":" << ms(start, loaded)
                  << ",\"prefill_ms\":" << ms(loaded, prefilled)
                  << ",\"first_token_ms\":" << ms(start, prefilled);
        if (verify_requested) {
            std::cout << ",\"verify_block_ms\":" << ms(verify_started, verify_finished);
            if (verify_sequential && !stopped_on_seed_eos)
                std::cout << ",\"sequential_oracle_ms\":" << ms(oracle_started, oracle_finished);
        }
        else {
            std::cout << ",\"decode_step_ms\":";
            array(intervals);
        }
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
