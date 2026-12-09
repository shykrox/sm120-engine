#pragma once

#include "qwen4_graph.hpp"
#include "qwen4_verify.hpp"
#include "../backends/qwen4_gdn_tp2_config.hpp"
#include "../backends/qwen4_qsa_tp2_config.hpp"
#include "../model_formats/f011_ninfer_index.hpp"
#include <cstdlib>
#include "qwen4_head.hpp"
#include "qwen4_ple.hpp"
#include "qwen4_qsa.hpp"

#include <chrono>
#include <type_traits>

#ifdef SM120_QWEN4_CUDA
#include "../backends/qwen4_head_cuda.hpp"
#include "../backends/qwen4_experts_cuda.hpp"
#include <future>
#endif

namespace sm120 {

using Qwen4CpuGraph = Qwen4Graph<Qwen4Ple, Qwen4Qsa>;

struct Qwen4Generation {
    std::vector<uint64_t> generated_ids;
    std::vector<float> logits;
    std::vector<double> decode_ms;
    double load_ms = 0;
    double prefill_ms = 0;
    struct Traffic {
        uint64_t resident_bytes, load_weight_h2d_bytes, weight_h2d_bytes, activation_h2d_bytes,
                 routing_h2d_bytes, output_d2h_bytes, projections, routed_layers;
    };
    std::vector<Traffic> expert_traffic;
};

struct Qwen4TokenPolicy {
    std::vector<bool> public_ids;
    std::vector<uint64_t> stop_ids;

    explicit Qwen4TokenPolicy(Qwen4Weights& pack) : public_ids(pack.vocab_size()) {
        const auto tokenizer = detail::parse(pack.text_resource("tokenizer.json"));
        const auto mark = [&](const detail::Json& field) {
            const auto id = field.integer();
            if (id >= public_ids.size())
                throw std::runtime_error("tokenizer ID exceeds Qwen4 vocabulary");
            public_ids[id] = true;
        };
        for (const auto& [text, id] : tokenizer.at("model").at("vocab").fields)
            mark(id);
        for (const auto& item : tokenizer.at("added_tokens").list)
            mark(item.at("id"));
        const auto generation = detail::parse(pack.text_resource("generation_config.json"));
        const auto& eos = generation.at("eos_token_id");
        if (eos.type == detail::Json::array) {
            for (const auto& id : eos.list)
                stop_ids.push_back(id.integer());
        } else {
            stop_ids.push_back(eos.integer());
        }
        for (auto id : stop_ids)
            if (id >= public_ids.size() || !public_ids[id])
                throw std::runtime_error("invalid Qwen4 stop token");
    }

    size_t greedy(std::span<const float> logits) const {
        if (logits.size() != public_ids.size())
            throw std::runtime_error("Qwen4 head returned wrong vocabulary size");
        size_t best = logits.size();
        for (size_t id = 0; id < logits.size(); ++id) {
            if (!std::isfinite(logits[id]))
                throw std::runtime_error("non-finite Qwen4 logit");
            if (public_ids[id] && (best == logits.size() || logits[id] > logits[best]))
                best = id;
        }
        if (best == logits.size())
            throw std::runtime_error("empty Qwen4 public vocabulary");
        return best;
    }
};

struct Qwen4GpuMode {
    int head_device = -1;
    bool recurrence = false;
    bool experts = false;
    bool resident = false;
    bool hc = false;
    bool dense = false;
    bool qsa = false;
    bool shared = false;
    bool routed = false;
    bool greedy = false;
    bool router = false;
    bool fast_hc = false;
    bool ple = false;
    bool device_route = false;
    bool route_graph = false;
    bool grouped_q8 = false;
    bool native_w4a4 = false;
    bool resident_residual = false;
    bool gdn_aligned = false;
    bool gdn_device = false;
    bool qsa_device = false;
    bool resident_head = false;
    bool qsa_tp2 = false;
    bool layer_graph = false;
    size_t prefill_chunk = 1;
#if defined(SM120_QWEN4_CUDA) && defined(SM120_F011_RESIDUAL_TRACE)
    Qwen4ResidentResidualTrace* residual_trace = nullptr;
#endif
};

template<class Trace = std::nullptr_t>
Qwen4Generation qwen4_generate(Qwen4Weights& pack, const std::vector<uint64_t>& input,
                               size_t count, Qwen4GpuMode mode = {}, Trace* trace = nullptr) {
    using Clock = std::chrono::steady_clock;
    const auto elapsed = [](auto a, auto b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    const auto& config = pack.configuration();
    const auto depth = config.at("num_hidden_layers").integer();
    const auto capacity = config.at("max_position_embeddings").integer();
    if (input.empty() || input.size() > capacity || (count && count - 1 > capacity - input.size()))
        throw std::invalid_argument("Qwen4 input and generation exceed context");
    if (std::ranges::any_of(input, [&](auto id) { return id >= pack.vocab_size(); }))
        throw std::invalid_argument("token ID outside Qwen4 vocabulary");
    if (!mode.prefill_chunk || mode.prefill_chunk > Qwen4CpuGraph::max_chunk_tokens)
        throw std::invalid_argument("Qwen4 prefill chunk must be between 1 and 64");

    if (trace && mode.prefill_chunk != 1)
        throw std::invalid_argument("Qwen4 layer traces require the single-token prefill path");

#if defined(SM120_QWEN4_CUDA) && defined(SM120_F011_RESIDUAL_TRACE)
    if (mode.residual_trace && (!mode.resident_head || mode.qsa_tp2 || mode.prefill_chunk != 1 || count ||
                                mode.residual_trace->position != input.size() - 1 ||
                                !mode.residual_trace->layers.empty()))
        throw std::invalid_argument("resident residual trace requires the final forced position and prefill chunk 1");
#endif
    if (mode.qsa_tp2 && (!mode.resident_residual || !mode.qsa || !mode.qsa_device || !mode.dense))
        throw std::invalid_argument("QSA TP2 requires resident residuals, QSA and CUDA dense weights");
#ifndef SM120_QWEN4_CUDA
    if (mode.layer_graph) throw std::invalid_argument("F015 requires the CUDA backend");
    if (mode.qsa_tp2)
        throw std::invalid_argument("this executable has no CUDA QSA TP2 backend");
#endif

    if (std::getenv("SM120_F012_INDEX") && !mode.resident)
        throw std::invalid_argument("SM120_F012_INDEX requires resident expert mode");
#if !defined(SM120_QWEN4_CUDA) || !defined(SM120_F024B_GDN_TP2)
    reject_unavailable_gdn_tp2_env(
        std::getenv("SM120_F024C_GDN_TP2_LAYERS"),
        std::getenv("SM120_F024B_GDN_TP2"),
        std::getenv("SM120_F024C_GDN_TP2_GRAPH"),
        std::getenv("SM120_F024B2_GRAPH"));
#endif
#if !defined(SM120_QWEN4_CUDA) || !defined(SM120_F024D_QSA_TP2)
    reject_unavailable_qsa_tp2_env(std::getenv("SM120_F024D_QSA_TP2_LAYERS"));
#endif
    [[maybe_unused]] qwen4_profile::Run profiler;
    qwen4_profile::at("load");
    const auto started = Clock::now();
    const Qwen4TokenPolicy tokens(pack);
#ifdef SM120_QWEN4_CUDA
    if (mode.resident_head && (trace || !mode.resident_residual || mode.head_device != -2 || !mode.greedy))
        throw std::invalid_argument("Qwen4 resident head requires the untraced resident graph and two greedy head shards");
    std::unique_ptr<Qwen4CudaExperts> experts0, experts1;
    if (mode.resident) {
        std::array<std::vector<size_t>, 2> placement;
        if (const char* path = std::getenv("SM120_F012_INDEX")) {
            if (!*path)
                throw std::invalid_argument("SM120_F012_INDEX must name a verified F011 index");
            F011NinferIndex index(path, pack.source_path());
            placement = index.f009_placement(depth, pack.vocab_size());
        } else {
            for (size_t layer = 0; layer < depth; ++layer)
                placement[layer % 2].push_back(layer);
        }
        experts0 = std::make_unique<Qwen4CudaExperts>(pack, 0, placement[0], mode.routed, mode.native_w4a4);
        experts1 = std::make_unique<Qwen4CudaExperts>(pack, 1, placement[1], mode.routed, mode.native_w4a4);
    } else if (mode.experts) {
        experts0 = std::make_unique<Qwen4CudaExperts>(pack, 0);
        experts1 = std::make_unique<Qwen4CudaExperts>(pack, 1);
    }
    Qwen4CpuGraph graph(pack, depth, experts0.get(), experts1.get(),
                        mode.dense, mode.shared, mode.router, mode.ple, mode.qsa_tp2);
#else
    Qwen4CpuGraph graph(pack, depth);
#endif
    Qwen4Head head(pack);
#ifdef SM120_QWEN4_CUDA
    if (mode.device_route)
        graph.use_cuda_device_route(mode.route_graph, mode.grouped_q8);
    if (mode.recurrence)
        graph.use_cuda_recurrence_tp2(mode.gdn_aligned);
    if (mode.hc)
        graph.use_cuda_hc_tp2(mode.fast_hc);
    if (mode.resident_residual)
        graph.use_cuda_residuals();
    if (mode.gdn_device)
        graph.use_cuda_gdn_device();
#ifdef SM120_F024B_GDN_TP2
    if (const size_t tp2_layers = validate_gdn_tp2_runtime_options(
            std::getenv("SM120_F024C_GDN_TP2_LAYERS"),
            std::getenv("SM120_F024B_GDN_TP2"),
            std::getenv("SM120_F024C_GDN_TP2_GRAPH"),
            std::getenv("SM120_F024B2_GRAPH"),
            graph.gdn_layer_count()))
        graph.use_cuda_full_gdn_tp2(tp2_layers);
#endif
#ifdef SM120_F015_LAYER_GRAPH
    if (mode.layer_graph) graph.use_cuda_layer0_graph();
#else
    if (mode.layer_graph) throw std::invalid_argument("F015 layer graph unavailable in this build");
#endif
    if (mode.qsa)
        graph.use_cuda_qsa_tp2(input.size() + (count ? count - 1 : 0), mode.qsa_device);
#ifdef SM120_F024D_QSA_TP2
    if (const size_t qsa_tp2_layers = validate_qsa_tp2_runtime_options(
            std::getenv("SM120_F024D_QSA_TP2_LAYERS"),
            mode.qsa_tp2,
            graph.qsa_layer_count()))
        graph.use_cuda_full_qsa_tp2(qsa_tp2_layers);
#endif
#ifdef SM120_F011_RESIDUAL_TRACE
    if (mode.residual_trace)
        graph.observe_resident_residuals(*mode.residual_trace);
#endif
    std::unique_ptr<Qwen4CudaHead> cuda_head;
    std::unique_ptr<Qwen4CudaHead> peer_head;
    if (mode.head_device == -2) {
        const auto rows = head.projection().rows;
        cuda_head = std::make_unique<Qwen4CudaHead>(head, 0, 0, rows / 2);
        peer_head = std::make_unique<Qwen4CudaHead>(head, 1, rows / 2, rows - rows / 2);
    } else if (mode.head_device >= 0) {
        cuda_head = std::make_unique<Qwen4CudaHead>(head, mode.head_device);
    }
    if (mode.greedy) {
        if (!cuda_head || !peer_head)
            throw std::invalid_argument("Qwen4 CUDA greedy requires both head shards");
        cuda_head->set_public_ids(tokens.public_ids);
        peer_head->set_public_ids(tokens.public_ids);
    }
    Qwen4CudaHead* resident_head = nullptr;
    Qwen4CudaHead* resident_peer = nullptr;
    if (mode.resident_head) {
        const bool last_on_peer = (depth - 1) % 2;
        resident_head = (last_on_peer ? peer_head : cuda_head).get();
        resident_peer = (last_on_peer ? cuda_head : peer_head).get();
        resident_head->enable_resident(*resident_peer);
    }
    const auto greedy_device = [&](std::span<const float> residual) {
        const auto activation = head.collapse(residual);
        auto future = std::async(std::launch::async, [&] { return peer_head->greedy(activation); });
        const auto left = cuda_head->greedy(activation);
        const auto right = future.get();
        if (!left && !right)
            throw std::logic_error("empty public vocabulary on CUDA");
        if (!right || (left && (left->logit > right->logit ||
                               (left->logit == right->logit && left->id < right->id))))
            return left->id;
        return right->id;
    };
    const auto project = [&](std::span<const float> residual) {
        if (!cuda_head)
            return head.forward(residual);
        if (!peer_head)
            return cuda_head->forward(residual);

        const auto activation = head.collapse(residual);
        auto peer = std::async(std::launch::async, [&] { return peer_head->project(activation); });
        auto logits = cuda_head->project(activation);
        const auto tail = peer.get();
        logits.insert(logits.end(), tail.begin(), tail.end());
        return logits;
    };
#else
    if (mode.head_device != -1 || mode.recurrence || mode.experts || mode.resident || mode.hc || mode.dense ||
        mode.qsa || mode.shared || mode.routed || mode.greedy || mode.router || mode.fast_hc || mode.ple ||
        mode.device_route || mode.route_graph || mode.grouped_q8 || mode.native_w4a4 ||
        mode.resident_residual || mode.gdn_aligned || mode.gdn_device || mode.qsa_device || mode.resident_head)
        throw std::invalid_argument("this executable has no CUDA vocabulary backend");
    const auto project = [&](std::span<const float> residual) { return head.forward(residual); };
#endif
    const auto loaded = Clock::now();

    std::vector<float> residual;
#ifdef SM120_QWEN4_CUDA
    Qwen4DeviceActivation resident_residual{};
#endif
    for (size_t offset = 0; offset < input.size();) {
        const auto chunk_size = std::min(mode.prefill_chunk, input.size() - offset);
        if (chunk_size == 1) {
            qwen4_profile::at("prefill", static_cast<int>(graph.position()));
            qwen4_profile::Scope token_scope("token", true);
            if constexpr (!std::is_same_v<Trace, std::nullptr_t>) {
                if (trace && trace->begin(graph.position())) {
                    residual = graph.step(input[offset], *trace);
                    if (graph.position() < input.size()) {
                        qwen4_profile::Scope head_scope("head");
                        trace->head(graph.position() - 1, project(residual), tokens);
                    }
                    ++offset;
                    continue;
                }
            }
#ifdef SM120_QWEN4_CUDA
            if (resident_head)
                resident_residual = graph.template step_resident<false>(input[offset]);
            else
#endif
                residual = graph.step(input[offset]);
        } else {
            qwen4_profile::at("prefill-chunk", static_cast<int>(graph.position()));
            qwen4_profile::Scope chunk_scope("chunk", true);
            auto chunk = graph.step_chunk(std::span(input).subspan(offset, chunk_size));
            residual = std::move(chunk.back());
#ifdef SM120_QWEN4_CUDA
            resident_residual = {};
#endif
        }
        offset += chunk_size;
    }

    Qwen4Generation result;
    result.load_ms = elapsed(started, loaded);
    const auto evaluate = [&](std::span<const float> state, bool full) {
#ifdef SM120_QWEN4_CUDA
        if (mode.greedy && !full) {
            const auto token = greedy_device(state);
            // Preserve a full vector for an early stop as well as a length stop.
            if (std::ranges::find(tokens.stop_ids, token) != tokens.stop_ids.end())
                result.logits = project(state);
            return token;
        }
#else
        (void)full;
#endif
        result.logits = project(state);
        return tokens.greedy(result.logits);
    };
#ifdef SM120_QWEN4_CUDA
    const auto evaluate_resident = [&](Qwen4DeviceActivation state, bool full) {
        auto head_result = resident_head->evaluate_resident(state, *resident_peer, !full, tokens.stop_ids);
        if (!head_result.logits.empty())
            result.logits = std::move(head_result.logits);
        return head_result.best ? head_result.best->id : tokens.greedy(result.logits);
    };
#endif

    size_t token;
    {
        qwen4_profile::at("prefill-head");
        qwen4_profile::Scope head_scope("head");
#ifdef SM120_QWEN4_CUDA
        if (resident_residual.data)
            token = evaluate_resident(resident_residual, count <= 1);
        else
#endif
            token = evaluate(residual, count <= 1);
    }
    if constexpr (!std::is_same_v<Trace, std::nullptr_t>) {
        if (trace && trace->observes(graph.position() - 1))
            trace->head(graph.position() - 1, result.logits, tokens);
    }
    result.prefill_ms = elapsed(loaded, Clock::now());

    for (size_t i = 0; i < count; ++i) {
        result.generated_ids.push_back(token);
        if (std::ranges::find(tokens.stop_ids, token) != tokens.stop_ids.end() || i + 1 == count)
            break;
        const auto before = Clock::now();
        qwen4_profile::at("decode", static_cast<int>(graph.position()));
        {
            qwen4_profile::Scope token_scope("token", true);
#ifdef SM120_QWEN4_CUDA
            if (resident_head) {
                const auto state = graph.template step_resident<false>(token);
                qwen4_profile::Scope head_scope("head");
                token = evaluate_resident(state, i + 2 == count);
            } else
#endif
            {
                auto state = graph.step(token);
                qwen4_profile::Scope head_scope("head");
                token = evaluate(state, i + 2 == count);
            }
        }
        result.decode_ms.push_back(elapsed(before, Clock::now()));
    }
#ifdef SM120_QWEN4_CUDA
    for (auto* expert : {experts0.get(), experts1.get()}) {
        if (expert) {
            const auto& t = expert->traffic();
            result.expert_traffic.push_back({t.resident_bytes, t.load_weight_h2d_bytes, t.weight_h2d_bytes,
                t.activation_h2d_bytes, t.routing_h2d_bytes, t.output_d2h_bytes, t.projections, t.routed_layers});
        }
    }
#endif
    return result;
}

} // namespace sm120
