#include "kernels.cuh"
#include "../model_formats/model.hpp"
#include "../runtime/qwen.hpp"

#include <array>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <memory>
#include <span>
#include <string_view>

namespace sm120::resident {
namespace {

constexpr size_t mib = 1024 * 1024;
constexpr size_t free_reserve = 256 * mib;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

size_t elements(std::initializer_list<size_t> shape) {
    size_t count = 1;
    for (size_t n : shape) {
        if (!n || count > std::numeric_limits<size_t>::max() / n)
            throw std::runtime_error("Invalid resident allocation shape");
        count *= n;
    }
    return count;
}

size_t blocks_for(size_t count, unsigned lanes) { return 1 + (count - 1) / lanes; }
unsigned grid(size_t count, unsigned lanes = block) {
    return static_cast<unsigned>(blocks_for(count, lanes));
}

struct DeviceFree {
    int device = 0;
    void operator()(void* data) const noexcept {
        if (cudaSetDevice(device) == cudaSuccess) cudaFree(data);
    }
};

template<class T> using Device = std::unique_ptr<T, DeviceFree>;

struct KVPrecision {
    bool key_fp4 = false;
    bool value_fp4 = false;

    bool compressed() const { return key_fp4 || value_fp4; }
};

struct Layer {
    Device<BF16> pre, post, q, k, v, o, qnorm, knorm, gate, up, down;
    Device<float> keys, values;
    Device<NVFP4Block> packed_keys, packed_values;
};

struct Stage {
    int id;
    cudaStream_t stream = nullptr;
    cudaEvent_t complete = nullptr;
    cudaGraphExec_t decode_graph = nullptr;
    Device<DecodeStep> decode_step;
    size_t allocated_bytes = 0;
    size_t weight_bytes = 0;
    Device<BF16> embedding, final_norm, head;
    Device<float> residual, norm, q, k, attention, scores, update, gate, up, logits, frequencies;
    Device<float> unpacked_key, unpacked_value;
    Device<float2> coefficients;
    Device<int> token;
    std::vector<Layer> layers;

    explicit Stage(int device) : id(device) {}
    Stage(const Stage&) = delete;
    Stage& operator=(const Stage&) = delete;

    ~Stage() {
        if (cudaSetDevice(id) != cudaSuccess) return;
        if (decode_graph) cudaGraphExecDestroy(decode_graph);
        if (complete) cudaEventDestroy(complete);
        if (stream) cudaStreamDestroy(stream);
    }

    void select() const { check(cudaSetDevice(id), "select stage CUDA device"); }

    void init() {
        select();
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create stage stream");
        check(cudaEventCreateWithFlags(&complete, cudaEventDisableTiming), "create stage event");
    }

    template<class T> Device<T> allocate(size_t count) {
        const size_t bytes = elements({count, sizeof(T)});
        size_t free = 0, total = 0;
        check(cudaMemGetInfo(&free, &total), "query free CUDA memory");
        if (free < free_reserve || bytes > free - free_reserve)
            throw std::runtime_error("Resident allocation would exceed free VRAM minus 256 MiB on CUDA stage " +
                                     std::to_string(id));
        T* pointer = nullptr;
        check(cudaMalloc(&pointer, bytes), "allocate resident tensor");
        allocated_bytes += bytes;
        return Device<T>(pointer, DeviceFree{id});
    }

    Device<BF16> load(const Model& model, const std::string& name,
                      std::initializer_list<size_t> shape, std::span<unsigned char> staging) {
        auto device = allocate<BF16>(elements(shape));
        auto* bytes = reinterpret_cast<unsigned char*>(device.get());
        model.read_tensor_bf16(name, shape, staging.data(), staging.size(),
                              [&](size_t offset, const unsigned char* chunk, size_t count) {
            check(cudaMemcpy(bytes + offset, chunk, count, cudaMemcpyHostToDevice),
                  "upload checkpoint BF16 tensor");
            weight_bytes += count;
        });
        return device;
    }

    void load_stage(const Model& model, const Config& c, size_t capacity,
                    size_t first, size_t end, KVPrecision kv, std::span<unsigned char> staging) {
        init();
        const size_t qw = c.heads * c.dim, kw = c.kv_heads * c.dim;
        residual = allocate<float>(c.hidden);
        norm = allocate<float>(c.hidden);
        q = allocate<float>(qw);
        k = allocate<float>(kw);
        attention = allocate<float>(qw);
        scores = allocate<float>(elements({c.heads, capacity}));
        update = allocate<float>(c.hidden);
        gate = allocate<float>(c.intermediate);
        up = allocate<float>(c.intermediate);
        frequencies = allocate<float>(c.dim / 2);
        coefficients = allocate<float2>(c.dim / 2);
        if (kv.key_fp4) unpacked_key = allocate<float>(kw);
        if (kv.value_fp4) unpacked_value = allocate<float>(kw);

        layers.resize(end - first);
        for (auto& layer : layers) {
            const size_t count = elements({kw, capacity});
            if (kv.key_fp4) layer.packed_keys = allocate<NVFP4Block>(count / nvfp4_group);
            else layer.keys = allocate<float>(count);
            if (kv.value_fp4) layer.packed_values = allocate<NVFP4Block>(count / nvfp4_group);
            else layer.values = allocate<float>(count);
        }
        if (first == 0)
            embedding = load(model, "model.embed_tokens.weight", {c.vocab, c.hidden}, staging);
        if (end == c.layers) {
            logits = allocate<float>(c.vocab);
            token = allocate<int>(1);
            final_norm = load(model, "model.norm.weight", {c.hidden}, staging);
            const char* head_name = model.number("tie_word_embeddings", 0)
                ? "model.embed_tokens.weight" : "lm_head.weight";
            head = load(model, head_name, {c.vocab, c.hidden}, staging);
        }

        for (size_t i = first; i < end; ++i) {
            auto& layer = layers[i - first];
            const auto prefix = "model.layers." + std::to_string(i) + ".";
            const auto weight = [&](const char* name, std::initializer_list<size_t> shape) {
                return load(model, prefix + name + ".weight", shape, staging);
            };
            layer.pre = weight("input_layernorm", {c.hidden});
            layer.post = weight("post_attention_layernorm", {c.hidden});
            layer.q = weight("self_attn.q_proj", {qw, c.hidden});
            layer.k = weight("self_attn.k_proj", {kw, c.hidden});
            layer.v = weight("self_attn.v_proj", {kw, c.hidden});
            layer.o = weight("self_attn.o_proj", {c.hidden, qw});
            layer.qnorm = weight("self_attn.q_norm", {c.dim});
            layer.knorm = weight("self_attn.k_norm", {c.dim});
            layer.gate = weight("mlp.gate_proj", {c.intermediate, c.hidden});
            layer.up = weight("mlp.up_proj", {c.intermediate, c.hidden});
            layer.down = weight("mlp.down_proj", {c.hidden, c.intermediate});
        }
        rope_frequencies<<<grid(c.dim / 2), block, 0, stream>>>(frequencies.get(), c.dim / 2, float(c.theta));
        check(cudaGetLastError(), "launch RoPE frequency initialization");
        check(cudaStreamSynchronize(stream), "initialize resident stage");
    }

    void project(const float* x, const BF16* w, float* y, size_t rows, size_t width, const DecodeStep* step = nullptr) const {
        linear<<<grid(rows, warps), warps * warp, 0, stream>>>(x, w, y, rows, width, step);
    }

    void project_fused(const float* x, size_t width, ProjectionRows first,
                       ProjectionRows second, ProjectionRows third = {},
                       const DecodeStep* value_step = nullptr) const {
        const auto rows = first.rows + second.rows + third.rows;
        linear_fused<<<grid(rows, warps), warps * warp, 0, stream>>>(x, width, first, second, third, value_step);
    }

    template<class KeyCache, class ValueCache>
    void attend(const Config& c, size_t length, const KeyCache* keys, const ValueCache* values,
                const DecodeStep* step = nullptr) {
        const size_t groups = c.heads / c.kv_heads;
        attention_scores<<<dim3(grid(length, warps), c.heads), warp * warps, 0, stream>>>(
            q.get(), keys, scores.get(), c.dim, c.kv_heads, groups, length, step);
        softmax<<<c.heads, block, 0, stream>>>(scores.get(), length, step);
        attention_values<<<c.heads, block, 0, stream>>>(
            scores.get(), values, attention.get(), c.dim, c.kv_heads, groups, length, step);
    }

    void forward(const Config& c, size_t position, KVPrecision kv, bool fused_projections,
                 const DecodeStep* step = nullptr, size_t graph_capacity = 0) {
        const size_t qw = c.heads * c.dim, kw = c.kv_heads * c.dim;
        const size_t length = step ? graph_capacity : position + 1;
        const float epsilon = float(c.epsilon);
        rope_coefficients<<<grid(c.dim / 2), block, 0, stream>>>(
            frequencies.get(), coefficients.get(), c.dim / 2, position, step);
        for (const auto& layer : layers) {
            auto* key = kv.key_fp4 ? unpacked_key.get() : layer.keys.get() + position * kw;
            auto* value = kv.value_fp4 ? unpacked_value.get() : layer.values.get() + position * kw;
            rms<<<1, block, 0, stream>>>(residual.get(), layer.pre.get(), norm.get(), c.hidden, epsilon);
            if (fused_projections) {
                project_fused(norm.get(), c.hidden, {layer.q.get(), q.get(), qw},
                              {layer.k.get(), k.get(), kw}, {layer.v.get(), value, kw}, step);
            } else {
                project(norm.get(), layer.q.get(), q.get(), qw, c.hidden);
                project(norm.get(), layer.k.get(), k.get(), kw, c.hidden);
                project(norm.get(), layer.v.get(), value, kw, c.hidden, step);
            }
            prepare_heads<<<c.heads + c.kv_heads, block, 0, stream>>>(
                q.get(), k.get(), layer.qnorm.get(), layer.knorm.get(), key, coefficients.get(),
                c.dim, c.heads, epsilon, step);
            if (kv.compressed()) {
                const size_t groups = kw / nvfp4_group, offset = position * groups;
                store_nvfp4<<<grid(groups), block, 0, stream>>>(
                    key, value, kv.key_fp4 ? layer.packed_keys.get() + offset : nullptr,
                    kv.value_fp4 ? layer.packed_values.get() + offset : nullptr, groups);
                if (kv.key_fp4 && kv.value_fp4)
                    attend(c, length, layer.packed_keys.get(), layer.packed_values.get());
                else if (kv.key_fp4)
                    attend(c, length, layer.packed_keys.get(), layer.values.get());
                else
                    attend(c, length, layer.keys.get(), layer.packed_values.get());
            } else {
                attend(c, length, layer.keys.get(), layer.values.get(), step);
            }
            project(attention.get(), layer.o.get(), update.get(), c.hidden, qw);
            add_residual<<<grid(c.hidden), block, 0, stream>>>(residual.get(), update.get(), c.hidden);
            rms<<<1, block, 0, stream>>>(residual.get(), layer.post.get(), norm.get(), c.hidden, epsilon);
            if (fused_projections) {
                project_fused(norm.get(), c.hidden, {layer.gate.get(), gate.get(), c.intermediate},
                              {layer.up.get(), up.get(), c.intermediate});
            } else {
                project(norm.get(), layer.gate.get(), gate.get(), c.intermediate, c.hidden);
                project(norm.get(), layer.up.get(), up.get(), c.intermediate, c.hidden);
            }
            swiglu<<<grid(c.intermediate), block, 0, stream>>>(gate.get(), up.get(), c.intermediate);
            project(gate.get(), layer.down.get(), update.get(), c.hidden, c.intermediate);
            add_residual<<<grid(c.hidden), block, 0, stream>>>(residual.get(), update.get(), c.hidden);
        }
        check(cudaGetLastError(), "launch resident layer kernels");
    }

    void predict(const Config& c) {
        rms<<<1, block, 0, stream>>>(
            residual.get(), final_norm.get(), norm.get(), c.hidden, float(c.epsilon));
        project(norm.get(), head.get(), logits.get(), c.vocab, c.hidden);
        greedy<<<1, block, 0, stream>>>(logits.get(), int(c.vocab), token.get());
        check(cudaGetLastError(), "launch resident logits and argmax kernels");
    }

    void capture_decode(const Config& c, size_t capacity, bool fused) {
        select();
        decode_step = allocate<DecodeStep>(1);
        cudaGraph_t graph = nullptr;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "begin decode capture");
        try {
            if (embedding)
                embed<<<grid(c.hidden), block, 0, stream>>>(
                    embedding.get(), residual.get(), c.hidden, 0, decode_step.get());
            // Capacity bounds the grid. The device cursor supplies the actual context length.
            forward(c, 0, {}, fused, decode_step.get(), capacity);
            if (head) predict(c);
        } catch (...) {
            cudaStreamEndCapture(stream, &graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        check(cudaStreamEndCapture(stream, &graph), "end decode capture");
        const auto status = cudaGraphInstantiate(&decode_graph, graph, 0);
        cudaGraphDestroy(graph);
        check(status, "instantiate decode graph");
    }

    void launch_decode(size_t position, int id) {
        set_decode_step<<<1, 1, 0, stream>>>(decode_step.get(), position, id);
        check(cudaGetLastError(), "set graph decode cursor");
        check(cudaGraphLaunch(decode_graph, stream), "launch decode graph");
    }
};

using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

class Session {
    const Config c;
    const size_t capacity;
    const KVPrecision kv;
    const bool fused_projections, mono;
    size_t position = 0;
    size_t graph_steps = 0;
    double graph_prepare_ms = 0;
    size_t exported_ids = 0, exported_logits = 0;
    Stage first{0}, second{1};

    void check_device(int source, int peer) const {
        cudaDeviceProp property{};
        check(cudaGetDeviceProperties(&property, source), "query CUDA device properties");
        const size_t groups = c.heads + (fused_projections ? 2 * c.kv_heads : 0);
        const size_t intermediate = (fused_projections ? 2 : 1) * c.intermediate;
        if (property.major != 12 || property.minor != 0 || property.warpSize != warp ||
            property.maxThreadsPerBlock < block || c.heads > size_t(property.maxGridSize[1]) ||
            c.heads + c.kv_heads > size_t(property.maxGridSize[0]) ||
            blocks_for(std::max({c.vocab, groups * c.dim, intermediate, c.hidden, capacity}), warps) >
                size_t(property.maxGridSize[0]))
            throw std::runtime_error("Resident runtime requires compatible SM120 devices and launch shapes");
        if (mono) return;
        int accessible = 0;
        check(cudaDeviceCanAccessPeer(&accessible, source, peer), "query CUDA peer access");
        if (!accessible) throw std::runtime_error("Resident runtime requires CUDA P2P access between both devices");
    }

public:
    Session(const Model& model, Config config, size_t length, size_t split, KVPrecision precision, bool fused)
        : c(config), capacity(length), kv(precision), fused_projections(fused), mono(split == c.layers) {
        if (split == 0 || split > c.layers || c.heads % c.kv_heads || c.dim % 2 ||
            !(float(c.epsilon) > 0) || !(float(c.theta) > 0) ||
            !std::isfinite(float(c.epsilon)) || !std::isfinite(float(c.theta)))
            throw std::runtime_error("Invalid resident Qwen configuration or layer split");
        if (kv.compressed() && c.dim % nvfp4_group)
            throw std::runtime_error("NVFP4 KV requires a head dimension divisible by 16");
        int count = 0;
        check(cudaGetDeviceCount(&count), "query CUDA device count");
        if (count < (mono ? 1 : 2)) throw std::runtime_error("Insufficient visible CUDA devices for resident placement");
        check_device(first.id, second.id);
        if (!mono) {
            check_device(second.id, first.id);
            first.select();
            check(cudaDeviceEnablePeerAccess(second.id, 0), "enable peer access from CUDA0 to CUDA1");
            second.select();
            check(cudaDeviceEnablePeerAccess(first.id, 0), "enable peer access from CUDA1 to CUDA0");
        }

        std::vector<unsigned char> staging(2 * mib);
        first.load_stage(model, c, capacity, 0, split, kv, staging);
        if (!mono) second.load_stage(model, c, capacity, split, c.layers, kv, staging);
    }

    ~Session() {
        // The producer can still reference the consumer's allocation on failure.
        if (cudaSetDevice(first.id) == cudaSuccess) cudaStreamSynchronize(first.stream);
        if (!mono && cudaSetDevice(second.id) == cudaSuccess) cudaStreamSynchronize(second.stream);
    }

    void prepare_decode_graphs() {
        const auto start = Clock::now();
        first.capture_decode(c, capacity, fused_projections);
        if (!mono) second.capture_decode(c, capacity, fused_projections);
        graph_prepare_ms = ms(start, Clock::now());
    }

    int step(int id, bool predict, std::span<float> logits = {}) {
        if (id < 0 || size_t(id) >= c.vocab || position >= capacity ||
            (!logits.empty() && (!predict || logits.size() != c.vocab)))
            throw std::runtime_error("Invalid resident token, context or logit span");
        first.select();
        if (first.decode_graph) {
            first.launch_decode(position, id);
        } else {
            embed<<<grid(c.hidden), block, 0, first.stream>>>(
                first.embedding.get(), first.residual.get(), c.hidden, id);
            first.forward(c, position, kv, fused_projections);
        }
        Stage& output = mono ? first : second;
        if (mono) {
            if (first.decode_graph) ++graph_steps;
            else if (predict) first.predict(c);
        } else {
            // The next GPU0 forward can overlap GPU1. Its copy must wait until GPU1 releases its residual.
            if (position)
                check(cudaStreamWaitEvent(first.stream, second.complete), "wait for CUDA1 residual to be released");
            check(cudaMemcpyPeerAsync(second.residual.get(), second.id, first.residual.get(), first.id,
                                      c.hidden * sizeof(float), first.stream), "copy boundary residual by P2P");
            check(cudaEventRecord(first.complete, first.stream), "record P2P boundary completion");

            second.select();
            check(cudaStreamWaitEvent(second.stream, first.complete), "wait for P2P boundary on CUDA1");
            if (second.decode_graph) {
                second.launch_decode(position, id);
                ++graph_steps;
            } else {
                second.forward(c, position, kv, fused_projections);
                if (predict) second.predict(c);
            }
            check(cudaEventRecord(second.complete, second.stream), "record CUDA1 residual release");
        }
        int result = -1;
        if (predict) {
            check(cudaStreamSynchronize(output.stream), "complete resident prediction");
            check(cudaMemcpy(&result, output.token.get(), sizeof(result), cudaMemcpyDeviceToHost),
                  "read greedy token ID");
            ++exported_ids;
            if (result < 0) throw std::runtime_error("Non-finite logit");
            if (!logits.empty()) {
                check(cudaMemcpy(logits.data(), output.logits.get(), logits.size_bytes(), cudaMemcpyDeviceToHost),
                      "export verification logits");
                ++exported_logits;
            }
        }
        ++position;
        return result;
    }

    std::array<size_t, 2> bytes() const { return {first.allocated_bytes, second.allocated_bytes}; }
    size_t boundary_bytes() const { return mono ? 0 : position * c.hidden * sizeof(float); }
    const char* boundary_transport() const { return mono ? "none" : "p2p"; }

    void report_kv() const {
        const size_t compressed_bytes = c.dim / nvfp4_group * sizeof(NVFP4Block);
        const size_t full_bytes = c.dim * sizeof(float);
        const size_t key_bytes = kv.key_fp4 ? compressed_bytes : full_bytes;
        const size_t value_bytes = kv.value_fp4 ? compressed_bytes : full_bytes;
        const char* format = kv.key_fp4 ? (kv.value_fp4 ? "nvfp4" : "k-nvfp4") :
                                         (kv.value_fp4 ? "v-nvfp4" : "fp32");
        std::cout << ",\"kv_format\":\"" << format << '"'
                  << ",\"kv_bytes_per_token\":" << c.layers * c.kv_heads * (key_bytes + value_bytes);
    }

    void report_transfers() const {
        std::cout << ",\"transfers\":{\"forward_steps\":" << position
                  << ",\"peer_residual_copies\":" << (mono ? 0 : position)
                  << ",\"peer_residual_bytes\":" << boundary_bytes()
                  << ",\"weight_upload_bytes\":" << first.weight_bytes + second.weight_bytes
                  << ",\"host_to_device_token_args\":" << position
                  << ",\"host_to_device_token_arg_bytes\":" << position * sizeof(int)
                  << ",\"device_to_host_token_ids\":" << exported_ids
                  << ",\"device_to_host_token_id_bytes\":" << exported_ids * sizeof(int)
                  << ",\"device_to_host_logit_copies\":" << exported_logits
                  << ",\"device_to_host_logit_bytes\":" << exported_logits * c.vocab * sizeof(float)
                  << ",\"host_activation_bytes\":0}";
    }

    void report_graphs() const {
        std::cout << ",\"graph_decode_steps\":" << graph_steps
                  << ",\"graph_launches\":" << (mono ? 1 : 2) * graph_steps
                  << ",\"graph_prepare_ms\":" << graph_prepare_ms;
    }

    void report_projections() const {
        const size_t launches = position * c.layers * (fused_projections ? 4 : 7) + exported_ids;
        std::cout << ",\"fused_projections\":" << (fused_projections ? "true" : "false")
                  << ",\"projection_kernel_launches\":" << launches;
    }
};

constexpr std::string_view usage =
    "Usage: sm120-resident MODEL --ids ID[,ID...] [--generate N] [--split N] "
    "[--kv-nvfp4] [--k-nvfp4] [--v-nvfp4] [--cuda-graphs] [--fused-projections] [--logits] [--timings]";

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

int run(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage << '\n';
        return 0;
    }
    if (argc < 2) throw std::runtime_error(std::string(usage));
    std::vector<size_t> ids;
    size_t count = 1, split = 0;
    bool show_logits = false, timings = false, has_split = false, fused_projections = false;
    KVPrecision kv;
    bool cuda_graphs = false;
    for (int i = 2; i < argc; ++i) {
        const std::string_view flag(argv[i]);
        if (flag == "--json") continue;
        if (flag == "--cuda-graphs") { cuda_graphs = true; continue; }
        if (flag == "--logits") { show_logits = true; continue; }
        if (flag == "--kv-nvfp4") { kv = {true, true}; continue; }
        if (flag == "--k-nvfp4") { kv.key_fp4 = true; continue; }
        if (flag == "--v-nvfp4") { kv.value_fp4 = true; continue; }
        if (flag == "--fused-projections") { fused_projections = true; continue; }
        if (flag == "--timings") { timings = true; continue; }
        if (flag != "--ids" && flag != "--generate" && flag != "--split")
            throw std::runtime_error("Unknown option: " + std::string(flag));
        if (++i == argc) throw std::runtime_error("Missing option value: " + std::string(flag));
        if (flag == "--ids") ids = parse_ids(argv[i]);
        if (flag == "--generate") count = natural(argv[i]);
        if (flag == "--split") { split = natural(argv[i]); has_split = true; }
    }
    if (ids.empty()) throw std::runtime_error("A nonempty prompt is required");

    if (cuda_graphs && kv.compressed()) throw std::runtime_error("CUDA Graphs require FP32 KV");
    const auto start = Clock::now();
    const Model model{std::filesystem::path(argv[1])};
    const auto c = Config::read(model);
    if (ids.size() > c.context || count > c.context - ids.size()) throw std::runtime_error("Context exhausted");
    if (std::any_of(ids.begin(), ids.end(), [&](size_t id) { return id >= c.vocab; }))
        throw std::runtime_error("Prompt token ID is outside the vocabulary");
    if (!has_split) split = c.layers / 2;
    const double eos = model.number("eos_token_id", -1);
    Session session(model, c, ids.size() + count, split, kv, fused_projections);
    const auto loaded = Clock::now();

    std::vector<float> logits(show_logits ? c.vocab : 0);
    for (size_t i = 0; i + 1 < ids.size(); ++i) session.step(int(ids[i]), false);
    int token = session.step(int(ids.back()), true, logits);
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
        if (cuda_graphs && i == 0) session.prepare_decode_graphs();
        const auto before = Clock::now();
        token = session.step(token, true, logits);
        intervals.push_back(ms(before, Clock::now()));
        if (show_logits) {
            if (i) std::cout << ',';
            array(logits);
        }
    }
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
    std::cout << ",\"layer_split\":";
    array(std::array{split, c.layers - split});
    std::cout << ",\"resident_bytes\":";
    array(session.bytes());
    std::cout << ",\"boundary_transport\":\"" << session.boundary_transport()
              << "\",\"boundary_bytes\":" << session.boundary_bytes();
    session.report_kv();
    session.report_transfers();
    session.report_projections();
    session.report_graphs();
    std::cout << "}\n";
    return 0;
}

}
}

int main(int argc, char** argv) try {
    return sm120::resident::run(argc, argv);
} catch (const std::exception& e) {
    std::cerr << "sm120-resident: " << e.what() << '\n';
    return 1;
}
