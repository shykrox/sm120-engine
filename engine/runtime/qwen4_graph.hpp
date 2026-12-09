#pragma once
#include <cstdlib>

#include "qwen4_block.hpp"
#ifdef SM120_QWEN4_CUDA
#include "../backends/qwen4_qsa_cuda.hpp"
#ifdef SM120_F024D_QSA_TP2
#include "../backends/qwen4_qsa_layer_tp2.hpp"
#endif
#include "qwen4_qsa_trace.hpp"
#endif
#include "../profiling/qwen4_profile.hpp"
#include "../moe/qwen4_experts.hpp"
#if defined(SM120_QWEN4_CUDA) && defined(SM120_F015_LAYER_GRAPH)
#include "../backends/qwen4_experts_cuda.hpp"
#endif

#include <chrono>
#include <functional>
#include <memory>
#include <type_traits>
#include <utility>

namespace sm120 {

#if defined(SM120_QWEN4_CUDA) && defined(SM120_F011_RESIDUAL_TRACE)
struct Qwen4ResidentResidualTrace {
    size_t position;
    std::vector<std::vector<float>> layers;
    std::vector<std::vector<float>> attention;
#if defined(SM120_F024A_ROUTE_TRACE) || defined(SM120_F024A2_TRACE)
    std::vector<Qwen4RouteResult> routes;
#endif
};
#endif

#ifdef SM120_QWEN4_CUDA
// Non-owning synchronous observer. capture() must finish consuming the view
// before returning; the HC scratch may be overwritten by the same layer.
struct Qwen4AttentionTap {
    virtual ~Qwen4AttentionTap() = default;
    virtual bool wants(size_t layer) const = 0;
    virtual void capture(size_t position, size_t layer, Qwen4DeviceActivation input) = 0;
};
#endif

template<class Ple, class Qsa>
class Qwen4Graph {
    struct Layer {
        Qwen4Block block;
        Qwen4Experts experts;
        std::unique_ptr<Qsa> qsa;
#ifdef SM120_QWEN4_CUDA
        std::unique_ptr<Qwen4CudaShared> shared;
        std::unique_ptr<Qwen4CudaRouter> router;
#else
        std::unique_ptr<Qwen4SharedFfn> shared;
        std::unique_ptr<Qwen4RouteProjector> router;
#endif

        Layer(Qwen4Weights& pack, size_t index, int dense_device, bool gpu_shared, bool gpu_router,
              bool qsa_tp2)
            : block(pack, index, dense_device), experts(pack, index) {
            if (!block.is_gdn())
                qsa = std::make_unique<Qsa>(pack, index, dense_device, qsa_tp2);
#ifdef SM120_QWEN4_CUDA
            if (gpu_shared)
                shared = std::make_unique<Qwen4CudaShared>(pack, index, static_cast<int>(index % 2));
            if (gpu_router) {
                const auto weights = experts.router_weights();
                router = std::make_unique<Qwen4CudaRouter>(static_cast<int>(index % 2),
                    weights.experts, weights.hidden, weights.selected, weights.weights, weights.shared);
            }
#else
            if (gpu_shared || gpu_router)
                throw std::invalid_argument("this executable has no CUDA shared expert or router");
#endif
        }
    };

    std::vector<std::unique_ptr<Layer>> layers_;
    std::unique_ptr<Ple> ple_;
    std::array<Qwen4Nvfp4Projection*, 2> expert_projection_;
    size_t ple_layer_ = 0;
    size_t position_ = 0;
    bool failed_ = false;
#ifdef SM120_QWEN4_CUDA
    Qwen4AttentionTap* attention_tap_ = nullptr;
#ifdef SM120_F019C_DEVICE_CHAIN
    const std::function<void(Qwen4DeviceActivation)>* final_batch_consumer_ = nullptr;
    bool final_batch_consumed_ = false;
#endif
    size_t transaction_revision_ = 0;
    size_t placement_revision_ = 0;
    bool placement_corrupted_ = false;
    bool cuda_dense_ = false;
    bool device_route_ = false, route_graph_ = false, resident_residual_ = false, gdn_aligned_ = false;
#ifdef SM120_F024_TP2_OUTPUT
    bool f024_output_layer0_ = false;
#ifdef SM120_F024B_GDN_TP2
    std::shared_ptr<Qwen4CudaGdnTp2Workspace> gdn_tp2_workspace_;
    size_t f024_gdn_tp2_layers_ = 0;
#if defined(SM120_F007_TEST) || defined(SM120_F024A2_INJECT)
    std::function<void(const char*, size_t)> gdn_tp2_convert_inject_;
#endif
#endif
#endif
#ifdef SM120_F024D_QSA_TP2
    std::shared_ptr<Qwen4CudaQsaTp2Workspace> qsa_tp2_workspace_;
    size_t f024d_qsa_tp2_layers_ = 0;
#if defined(SM120_F007_TEST) || defined(SM120_F024A2_INJECT)
    std::function<void(const char*, size_t)> qsa_tp2_convert_inject_;
#endif
#endif
#ifdef SM120_F016_GROUPED
    bool grouped_chunk_ = true;
#ifdef SM120_F019B_RESIDENT_MOE
    bool resident_batch_layer0_ = true;
    double layer0_chunk_ms_ = 0;
#endif
#endif
#ifdef SM120_F015_LAYER_GRAPH
    bool layer0_graph_ = false;
#endif
#ifdef SM120_F011_RESIDUAL_TRACE
    Qwen4ResidentResidualTrace* residual_trace_ = nullptr;
#endif
#endif
    size_t max_positions_ = 0;
    size_t total_layers_ = 0;

    Qwen4MoeResult finish_layer(size_t index, Qwen4BlockTrace& trace, std::vector<float>& residual) {
        auto& layer = *layers_[index];
        auto moe = [&] {
            qwen4_profile::Scope phase("moe");
#ifdef SM120_QWEN4_CUDA
            if (device_route_)
                return layer.experts.forward_device_route(trace.ffn_input,
                    *expert_projection_[index % expert_projection_.size()],
                    *layer.shared,
                    *layer.router, route_graph_);
#endif
            return layer.experts.forward(trace.ffn_input, expert_projection_[index % expert_projection_.size()],
                                         layer.shared.get(), layer.router.get());
        }();
        residual = std::move(trace.attention_residual);
        qwen4_profile::Scope phase("residual");
        layer.block.combine(residual, trace.ffn_inject, moe.output);
        return moe;
    }

#ifdef SM120_F016_GROUPED
    void finish_layer_chunk(size_t index, std::vector<Qwen4BlockTrace>& traces,
                            std::vector<std::vector<float>>& residuals) {
        auto& layer = *layers_[index];
        auto* projection = expert_projection_[index % expert_projection_.size()];
        if (!device_route_ || !projection || !projection->supports_device_batch()) {
            for (size_t i = 0; i < traces.size(); ++i) finish_layer(index, traces[i], residuals[i]);
            return;
        }
        std::vector<std::vector<float>> inputs;
        inputs.reserve(traces.size());
        for (const auto& trace : traces) inputs.push_back(trace.ffn_input);
        qwen4_profile::Scope phase("moe_grouped");
        auto outputs = layer.experts.forward_device_batch(inputs,
            *expert_projection_[index % expert_projection_.size()], *layer.shared, *layer.router);
        if (outputs.size() != traces.size()) throw std::runtime_error("invalid grouped Qwen4 output count");
        for (size_t i = 0; i < traces.size(); ++i) {
            residuals[i] = std::move(traces[i].attention_residual);
            layer.block.combine(residuals[i], traces[i].ffn_inject, outputs[i]);
        }
    }
#endif

public:
    static constexpr size_t max_chunk_tokens = 64;

    Qwen4Graph(const Qwen4Graph&) = delete;
    Qwen4Graph& operator=(const Qwen4Graph&) = delete;

    Qwen4Graph(Qwen4Weights& pack, size_t depth, Qwen4Nvfp4Projection* expert_projection = nullptr,
               Qwen4Nvfp4Projection* peer_projection = nullptr, bool gpu_dense = false, bool gpu_shared = false,
               bool gpu_router = false, bool gpu_ple = false, bool qsa_tp2 = false)
        : expert_projection_{expert_projection, peer_projection ? peer_projection : expert_projection} {
#ifdef SM120_QWEN4_CUDA
        cuda_dense_ = gpu_dense;
#endif
        const auto& config = pack.configuration();
        total_layers_ = config.at("num_hidden_layers").integer();
        max_positions_ = config.at("max_position_embeddings").integer();
        const auto& types = config.at("layer_types");
        if (!depth || depth > total_layers_ || types.list.size() != total_layers_ || !max_positions_)
            throw std::invalid_argument("invalid Qwen4 graph depth or context");
        const auto ple = config.fields.find("ple_layer_ids");
        if (ple != config.fields.end() && !ple->second.list.empty()) {
            if (ple->second.type != detail::Json::array || ple->second.list.size() != 1)
                throw std::runtime_error("expected at most one Qwen4 PLE layer");
            const auto one_based = ple->second.list.front().integer();
            if (!one_based || one_based > total_layers_)
                throw std::runtime_error("invalid Qwen4 PLE layer");
            ple_layer_ = one_based - 1;
            if (ple_layer_ < depth)
                ple_ = std::make_unique<Ple>(pack, gpu_ple ? static_cast<int>(ple_layer_ % 2) : -1);
        }
        layers_.reserve(depth);
        for (size_t layer = 0; layer < depth; ++layer)
            layers_.push_back(std::make_unique<Layer>(pack, layer, gpu_dense ? int(layer % 2) : -1,
                                                       gpu_shared, gpu_router, qsa_tp2));
    }

#ifdef SM120_QWEN4_CUDA
    ~Qwen4Graph() {
        if (resident_residual_) {
            for (auto& layer : layers_) {
                layer->block.cuda_residual().synchronize();
                layer->block.synchronize_gdn_device();
                if (layer->qsa)
                    layer->qsa->synchronize_device();
            }
#ifdef SM120_F024B_GDN_TP2
            if (gdn_tp2_workspace_)
                gdn_tp2_workspace_->synchronize();
#endif
#ifdef SM120_F024D_QSA_TP2
            if (qsa_tp2_workspace_)
                qsa_tp2_workspace_->synchronize();
#endif
        }
        if (device_route_)
            for (size_t i = 0; i < layers_.size(); ++i)
                expert_projection_[i % expert_projection_.size()]->release_device_route(i, *layers_[i]->router);
    }

    class Checkpoint {
        friend class Qwen4Graph;
        struct HostState {
            std::span<std::byte> state;
            std::vector<std::byte> saved;
        };
        struct DeviceState {
            Qwen4CudaGdn* state;
#ifdef SM120_F024B_GDN_TP2
            Qwen4CudaGdnLayerTp2* tp2_layer = nullptr;
            int tp2_rank = -1; size_t tp2_key_width = 0, tp2_value_width = 0;
#endif
            std::vector<float> saved;
            Qwen4DeviceSnapshotPtr image;
            Qwen4CudaGdnPrepare* prepare = nullptr;
            std::vector<float> convolution;
            Qwen4DeviceSnapshotPtr convolution_image;
            std::vector<float> recurrent_values() const { return image ? qwen4_snapshot_read(image) : saved; }
            std::vector<float> convolution_values() const { return convolution_image ? qwen4_snapshot_read(convolution_image) : convolution; }
        };

        const Qwen4Graph* owner_;
        size_t position_;
        size_t revision_;
        size_t placement_revision_;
        std::vector<HostState> host_;
        std::vector<DeviceState> device_;

        Checkpoint(const Qwen4Graph* owner, size_t position, size_t revision, size_t placement_revision)
            : owner_(owner), position_(position), revision_(revision),
              placement_revision_(placement_revision) {}

    public:
        Checkpoint(Checkpoint&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)), position_(other.position_),
              revision_(other.revision_), placement_revision_(other.placement_revision_),
              host_(std::move(other.host_)), device_(std::move(other.device_)) {}
        Checkpoint& operator=(Checkpoint&&) = delete;
#if defined(SM120_F004_INJECT) || defined(SM120_F007_TEST)
#ifdef SM120_F016_GROUPED
        std::string first_difference(const Checkpoint& other) const {
            if (owner_ != other.owner_ || position_ != other.position_ ||
                host_.size() != other.host_.size() || device_.size() != other.device_.size())
                return "checkpoint metadata";
            for (size_t i = 0; i < host_.size(); ++i) {
                if (host_[i].saved.size() != other.host_[i].saved.size()) return "host size " + std::to_string(i);
                for (size_t j = 0; j < host_[i].saved.size(); ++j)
                    if (host_[i].saved[j] != other.host_[i].saved[j])
                        return "host state " + std::to_string(i) + " byte " + std::to_string(j);
            }
            for (size_t i = 0; i < device_.size(); ++i) {
                const auto a = device_[i].recurrent_values(), b = other.device_[i].recurrent_values();
                if (a.size() != b.size()) return "device size " + std::to_string(i);
                for (size_t j = 0; j < a.size(); ++j)
                    if (std::bit_cast<uint32_t>(a[j]) != std::bit_cast<uint32_t>(b[j]))
                        return "device GDN " + std::to_string(i) + " element " + std::to_string(j);
                if (device_[i].convolution_values() != other.device_[i].convolution_values())
                    return "convolution " + std::to_string(i);
            }
            return "none";
        }
#endif
#ifdef SM120_F016_GROUPED
        bool bitwise_equivalent(const Checkpoint& other) const {
            if (owner_ != other.owner_ || position_ != other.position_ || host_.size() != other.host_.size()) return false;
            for (size_t i = 0; i < host_.size(); ++i) if (host_[i].saved != other.host_[i].saved) return false;
#ifdef SM120_F024B_GDN_TP2
            const auto canonical=[](const auto& states) {
                std::vector<std::pair<std::vector<float>,std::vector<float>>> result;
                for(size_t i=0;i<states.size();++i) {
                    const auto& left=states[i];auto state=left.recurrent_values();auto conv=left.convolution_values();
                    if(left.tp2_rank==0) {
                        if(i+1>=states.size()||states[i+1].tp2_rank!=1||states[i+1].tp2_layer!=left.tp2_layer)throw std::logic_error("invalid TP2 checkpoint layout");
                        const auto& right=states[++i];auto rs=right.recurrent_values(),rc=right.convolution_values();
                        state.insert(state.end(),rs.begin(),rs.end());
                        const size_t kw=left.tp2_key_width, vw=left.tp2_value_width, local=kw+vw/2, full=2*kw+vw;
                        if(!local||conv.size()!=rc.size()||conv.size()%local)throw std::logic_error("invalid TP2 convolution image");
                        std::vector<float> joined(conv.size()*2);
                        for(size_t t=0;t<conv.size()/local;++t)for(size_t r=0;r<2;++r){const auto& src=r?rc:conv;auto* dst=joined.data()+t*full;
                            std::copy_n(src.data()+t*local,kw/2,dst+r*kw/2);
                            std::copy_n(src.data()+t*local+kw/2,kw/2,dst+kw+r*kw/2);
                            std::copy_n(src.data()+t*local+kw,vw/2,dst+2*kw+r*vw/2);}
                        conv=std::move(joined);
                    } else if(left.tp2_rank==1) throw std::logic_error("orphan TP2 checkpoint rank");
                    result.emplace_back(std::move(state),std::move(conv));
                }return result;
            };
            const auto a=canonical(device_),b=canonical(other.device_);
            if(a.size()!=b.size())return false;
            for(size_t i=0;i<a.size();++i)for(int j=0;j<2;++j){const auto& x=j?a[i].second:a[i].first;const auto& y=j?b[i].second:b[i].first;
                if(x.size()!=y.size())return false;for(size_t k=0;k<x.size();++k)if(std::bit_cast<uint32_t>(x[k])!=std::bit_cast<uint32_t>(y[k]))return false;}
#else
            if (device_.size() != other.device_.size()) return false;
            for (size_t i = 0; i < device_.size(); ++i) {
                const auto a = device_[i].recurrent_values(), b = other.device_[i].recurrent_values();
                const auto c = device_[i].convolution_values(), d = other.device_[i].convolution_values();
                if (a.size() != b.size() || c.size() != d.size()) return false;
                for (size_t j = 0; j < a.size(); ++j)
                    if (std::bit_cast<uint32_t>(a[j]) != std::bit_cast<uint32_t>(b[j])) return false;
                for (size_t j = 0; j < c.size(); ++j)
                    if (std::bit_cast<uint32_t>(c[j]) != std::bit_cast<uint32_t>(d[j])) return false;
            }
#endif
            return true;
        }
#endif
        bool equivalent(const Checkpoint& other) const {
            if (owner_ != other.owner_ || position_ != other.position_ ||
                host_.size() != other.host_.size() || device_.size() != other.device_.size())
                return false;
            for (size_t i = 0; i < host_.size(); ++i)
                if (host_[i].saved != other.host_[i].saved)
                    return false;
            for (size_t i = 0; i < device_.size(); ++i)
                if (device_[i].recurrent_values() != other.device_[i].recurrent_values() ||
                    device_[i].convolution_values() != other.device_[i].convolution_values())
                    return false;
            return true;
        }

#endif
        // Diagnostic barrier: not used by the asynchronous inference path.
        void wait_for_images() const {
            for (const auto& state : device_) {
                qwen4_snapshot_wait(state.image);
                qwen4_snapshot_wait(state.convolution_image);
            }
        }
        size_t device_bytes() const noexcept {
            size_t result = 0;
            for (const auto& state : device_)
                result += state.saved.size() * sizeof(float) + qwen4_snapshot_bytes(state.image);
            return result;
        }
    };

#if defined(SM120_F019C_DEVICE_CHAIN) && defined(SM120_F019C_ALL_RESIDENT_MOE) && defined(SM120_F017_DEVICE_GDN) && defined(SM120_F016_GROUPED) && !defined(SM120_F016_NO_MOE)
private:
    std::vector<Checkpoint>* prefix_capture_ = nullptr;
    double prefix_capture_ms_ = 0;
    void capture_prefix_host(size_t token, std::span<std::byte> state) {
        if (prefix_capture_ && token < prefix_capture_->size())
            (*prefix_capture_)[token].host_.push_back({state, {state.begin(), state.end()}});
    }
    void capture_prefix_gdn(size_t token, Layer& layer) {
        if (!prefix_capture_ || token >= prefix_capture_->size()) return;
        auto* recurrence = layer.block.cuda_recurrence();
        auto* prepare = layer.block.cuda_gdn_prepare();
        typename Checkpoint::DeviceState state{};
        state.state = recurrence;
        state.prepare = prepare;
        try {
            state.image = recurrence->checkpoint_device();
            if (state.image) state.convolution_image = prepare->checkpoint_device();
        } catch (const Qwen4SnapshotAllocationFailure&) {
            // Treat a full device like a full pool; the pre-existing F021
            // checkpoint remains valid and permits rollback with replay.
            prefix_capture_->clear();
            prefix_capture_ = nullptr;
            return;
        }
        if (!state.image || !state.convolution_image) {
            // F021 permits unlimited live checkpoints via its host fallback.
            // Here abandon the entire optional journal and use replay instead.
            prefix_capture_->clear();
            prefix_capture_ = nullptr;
            return;
        }
        (*prefix_capture_)[token].device_.push_back(std::move(state));
    }
public:
    double prefix_capture_ms() const noexcept { return prefix_capture_ms_; }
    std::vector<std::vector<float>> step_chunk_with_prefixes(std::span<const uint64_t> tokens,
                                                              std::vector<Checkpoint>& prefixes) {
        prefix_capture_ms_ = 0;
        if (!prefixes.empty() || prefix_capture_) throw std::logic_error("nested Qwen4 prefix transaction");
        bool compatible = resident_batch_layer0_ && grouped_chunk_ && device_route_ && resident_residual_ &&
                          (tokens.size() == 2 || tokens.size() == 4 || tokens.size() == 8) &&
                          !std::getenv("SM120_F021_HOST_CHECKPOINT");
        for (size_t i = 0; compatible && i < layers_.size(); ++i) {
            const auto& layer = layers_[i];
            compatible = expert_projection_[i % 2]->supports_device_batch() &&
                (layer->qsa ? layer->qsa->uses_cuda_device() :
                 (layer->block.uses_cuda_gdn_device() && layer->block.cuda_recurrence()));
        }
        if (!compatible) return step_chunk(tokens);
        prefixes.reserve(tokens.size() - 1);
        for (size_t i = 1; i < tokens.size(); ++i)
            prefixes.push_back(Checkpoint(this, position_ + i, transaction_revision_, placement_revision_));
        prefix_capture_ = &prefixes;
        try {
            auto result = step_chunk(tokens);
            prefix_capture_ = nullptr;
            return result;
        } catch (...) {
            prefix_capture_ = nullptr;
            prefixes.clear();
            throw;
        }
    }
#ifdef SM120_F019C_DEVICE_CHAIN
    // The consumer must finish using the view before returning: the final HC
    // layer owns its storage and can reuse it on the next step or restore.
    std::vector<std::vector<float>> step_chunk_with_prefixes_device(
        std::span<const uint64_t> tokens, std::vector<Checkpoint>& prefixes,
        const std::function<void(Qwen4DeviceActivation)>& consume, bool& consumed) {
        if (final_batch_consumer_) throw std::logic_error("nested Qwen4 final batch consumer");
        final_batch_consumer_ = &consume;
        final_batch_consumed_ = false;
        try {
            auto states = step_chunk_with_prefixes(tokens, prefixes);
            consumed = final_batch_consumed_;
            final_batch_consumer_ = nullptr;
            return states;
        } catch (...) {
            final_batch_consumer_ = nullptr;
            throw;
        }
    }
#endif
#endif

    // Reference transaction. K/V and pooled keys are append-only until a restore.
    // Resident GDN images are copied on their producer streams. Set the environment
    // variable SM120_F021_HOST_CHECKPOINT to retain the host reference path.
    Checkpoint checkpoint() {
        validate_cache_position();
        Checkpoint result(this, position_, transaction_revision_, placement_revision_);
        const auto save = [&](std::span<std::byte> state) {
            result.host_.push_back({state, {state.begin(), state.end()}});
        };
        if (ple_)
            for (auto state : ple_->transaction_state())
                save(state);
        for (auto& layer : layers_) {
            if (layer->qsa) {
#ifdef SM120_F024D_QSA_TP2
                if (auto* qsa_tp2 = layer->qsa->full_qsa_tp2(); qsa_tp2 && qsa_tp2->failed())
                    throw std::logic_error("failed QSA TP2 requires recovery");
#endif
                save(layer->qsa->transaction_state());
#ifdef SM120_F024B_GDN_TP2
            } else if (auto* tp2 = layer->block.full_gdn_tp2()) {
                if (tp2->failed()) throw std::logic_error("failed GDN TP2 requires reconstruction");
                const bool need_conv = tp2->convolution_size() > 0;
                for (int r = 0; r < 2; ++r) {
                    typename Checkpoint::DeviceState state{};
                    state.state = nullptr; state.prepare = nullptr; state.tp2_layer = tp2;
                    state.tp2_rank = r; state.tp2_key_width = tp2->key_width(); state.tp2_value_width = tp2->value_width();
                    if (!std::getenv("SM120_F021_HOST_CHECKPOINT")) {
                        try {
                            state.image = tp2->checkpoint_recurrent_device(static_cast<size_t>(r));
                            if (state.image && need_conv)
                                state.convolution_image = tp2->checkpoint_convolution_device(static_cast<size_t>(r));
                        } catch (const Qwen4SnapshotAllocationFailure&) {
                            state.image.reset();
                            state.convolution_image.reset();
                        }
                    }
                    if (!state.image || (need_conv && !state.convolution_image)) {
                        state.image.reset(); state.convolution_image.reset();
                        state.saved = tp2->checkpoint_recurrent(static_cast<size_t>(r));
                        state.convolution = tp2->checkpoint_convolution(static_cast<size_t>(r));
                    }
                    result.device_.push_back(std::move(state));
                }
#endif
            } else if (auto* device = layer->block.cuda_recurrence()) {
                typename Checkpoint::DeviceState state{};
                state.state = device;
                state.prepare = layer->block.cuda_gdn_prepare();
                if (state.prepare && !std::getenv("SM120_F021_HOST_CHECKPOINT")) {
                    state.image = device->checkpoint_device();
                    if (state.image) state.convolution_image = state.prepare->checkpoint_device();
                }
                if (!state.image || (state.prepare && !state.convolution_image)) {
                    state.image.reset();
                    state.convolution_image.reset();
                    state.saved = device->checkpoint();
                    if (state.prepare) state.convolution = state.prepare->checkpoint();
                    else save(layer->block.convolution_state());
                }
                result.device_.push_back(std::move(state));
            } else {
                for (auto state : layer->block.transaction_state())
                    save(state);
            }
        }
        return result;
    }

#ifdef SM120_F007_TEST
    void synchronize_transaction_streams() {
        for (auto& layer : layers_) layer->block.synchronize_gdn_device();
    }
#endif
#if defined(SM120_F007_TEST) || defined(SM120_F023C3_BENCH)
    // Benchmark only: the caller guarantees that the prefix predating this
    // checkpoint has never been overwritten. Placement revision and corruption
    // guards remain strict so stale backend pointers can never be restored.
    void restore_benchmark_prefix(Checkpoint& saved) {
        if (placement_corrupted_ || saved.owner_ != this ||
            saved.placement_revision_ != placement_revision_ || saved.position_ > position_)
            throw std::invalid_argument("invalid benchmark prefix");
        saved.revision_ = transaction_revision_;
        restore(saved);
    }
#endif
    // Keep an enclosing transaction valid when a nested verifier restores a
    // descendant. Both checkpoints must describe the same untouched prefix.
    void restore_preserving_ancestor(const Checkpoint& saved, Checkpoint& ancestor) {
        if (placement_corrupted_ || saved.owner_ != this || ancestor.owner_ != this ||
            saved.placement_revision_ != placement_revision_ ||
            ancestor.placement_revision_ != placement_revision_ ||
            saved.revision_ != transaction_revision_ || ancestor.revision_ != transaction_revision_ ||
            ancestor.position_ > saved.position_)
            throw std::invalid_argument("invalid enclosing Qwen4 transaction");
        restore(saved);
        ancestor.revision_ = transaction_revision_;
    }

    void restore(const Checkpoint& saved) {
        if (placement_corrupted_ || saved.owner_ != this ||
            saved.placement_revision_ != placement_revision_ ||
            saved.revision_ != transaction_revision_ || saved.position_ > position_)
            throw std::invalid_argument("stale or foreign Qwen4 checkpoint");

        for (const auto& layer : layers_)
            if (layer->qsa && layer->qsa->size() < saved.position_)
                throw std::logic_error("Qwen4 QSA prefix was overwritten");
        if (resident_residual_ && failed_)
            for (auto& layer : layers_) {
                layer->block.cuda_residual().synchronize();
                layer->block.synchronize_gdn_device();
                if (layer->qsa)
                    layer->qsa->synchronize_device();
            }
        failed_ = true;
#ifdef SM120_F024B_GDN_TP2
        bool tp2_needs_recovery = gdn_tp2_workspace_ && gdn_tp2_workspace_->failed();
        if (!tp2_needs_recovery)
            for (const auto& layer : layers_)
                if (auto* tp2 = layer->block.full_gdn_tp2(); tp2 && tp2->failed()) {
                    tp2_needs_recovery = true;
                    break;
                }
        if (tp2_needs_recovery) {
            struct Tp2RecoveryTarget {
                Qwen4CudaGdnLayerTp2* layer = nullptr;
                std::array<Qwen4DeviceSnapshotPtr, 2> recurrent{};
                std::array<Qwen4DeviceSnapshotPtr, 2> convolution{};
                std::array<std::vector<float>, 2> host_recurrent;
                std::array<std::vector<float>, 2> host_convolution;
            };
            std::vector<Tp2RecoveryTarget> targets;
            std::shared_ptr<Qwen4CudaGdnTp2Workspace> shared_ws = gdn_tp2_workspace_;
            for (const auto& layer : layers_) {
                auto* tp2 = layer->block.full_gdn_tp2();
                if (!tp2)
                    continue;
                if (!shared_ws)
                    shared_ws = tp2->workspace();
                Tp2RecoveryTarget target{};
                target.layer = tp2;
                std::array<bool, 2> found{};
                for (const auto& item : saved.device_) {
                    if (item.tp2_layer != tp2)
                        continue;
                    if (item.tp2_rank < 0 || item.tp2_rank >= 2)
                        throw std::invalid_argument("invalid GDN TP2 checkpoint rank");
                    const size_t r = static_cast<size_t>(item.tp2_rank);
                    if (found[r])
                        throw std::invalid_argument("duplicate GDN TP2 checkpoint rank");
                    found[r] = true;
                    target.recurrent[r] = item.image;
                    target.convolution[r] = item.convolution_image;
                    target.host_recurrent[r] = item.saved;
                    target.host_convolution[r] = item.convolution;
                }
                if (!found[0] || !found[1])
                    throw std::invalid_argument("incomplete GDN TP2 checkpoint");
                targets.push_back(std::move(target));
            }
            if (shared_ws) {
                shared_ws->begin_recovery();
                for (const auto& target : targets)
                    target.layer->restore_during_recovery(
                        target.recurrent, target.convolution,
                        target.host_recurrent, target.host_convolution);
                shared_ws->finish_recovery();
            } else {
                for (const auto& target : targets)
                    target.layer->recover(
                        target.recurrent, target.convolution,
                        target.host_recurrent, target.host_convolution);
            }
        }
#endif
#ifdef SM120_F024D_QSA_TP2
        bool qsa_tp2_needs_recovery = qsa_tp2_workspace_ && qsa_tp2_workspace_->failed();
        if (!qsa_tp2_needs_recovery)
            for (const auto& layer : layers_)
                if (layer->qsa)
                    if (auto* qsa_tp2 = layer->qsa->full_qsa_tp2(); qsa_tp2 && qsa_tp2->failed()) {
                        qsa_tp2_needs_recovery = true;
                        break;
                    }
        if (qsa_tp2_needs_recovery) {
            std::vector<Qwen4CudaQsaLayerTp2*> qsa_targets;
            std::shared_ptr<Qwen4CudaQsaTp2Workspace> shared_qsa_ws = qsa_tp2_workspace_;
            for (const auto& layer : layers_) {
                if (!layer->qsa)
                    continue;
                auto* qsa_tp2 = layer->qsa->full_qsa_tp2();
                if (!qsa_tp2)
                    continue;
                if (!shared_qsa_ws)
                    shared_qsa_ws = qsa_tp2->workspace();
                qsa_targets.push_back(qsa_tp2);
            }
            if (shared_qsa_ws) {
                shared_qsa_ws->begin_recovery();
                for (auto* target : qsa_targets)
                    target->restore_during_recovery();
                shared_qsa_ws->finish_recovery();
            } else {
                for (auto* target : qsa_targets)
                    target->recover();
            }
        }
#endif
        for (const auto& item : saved.device_) {
#ifdef SM120_F024B_GDN_TP2
            if (item.tp2_layer) {
                if (tp2_needs_recovery) continue;
                const size_t r = static_cast<size_t>(item.tp2_rank);
                if (item.image) item.tp2_layer->restore_recurrent_device(r, item.image);
                else item.tp2_layer->restore_recurrent(r, item.saved);
                if (item.convolution_image) item.tp2_layer->restore_convolution_device(r, item.convolution_image);
                else item.tp2_layer->restore_convolution(r, item.convolution);
                continue;
            }
#endif
            if (item.image) item.state->restore_device(item.image);
            else item.state->restore(item.saved);
            if (item.prepare) {
                if (item.convolution_image) item.prepare->restore_device(item.convolution_image);
                else item.prepare->restore(item.convolution);
            }
        }
        for (const auto& item : saved.host_)
            std::ranges::copy(item.saved, item.state.begin());
        for (auto& layer : layers_)
            if (layer->block.is_gdn() && !layer->block.cuda_gdn_prepare())
                layer->block.upload_convolution_state();
        truncate(saved.position_);
    }

#ifdef SM120_F015_LAYER_GRAPH
    void use_cuda_layer0_graph() {
#ifdef SM120_F024_TP2_OUTPUT
        if (f024_output_layer0_) throw std::logic_error("F024 TP2 output is not CUDA-graph compatible");
#endif
#ifdef SM120_F024D_QSA_TP2
        if (f024d_qsa_tp2_layers_) throw std::logic_error("F024D QSA TP2 is not CUDA-graph compatible");
#endif
        if (position_ || failed_ || !resident_residual_ || layers_.empty() || !layers_.front()->block.uses_cuda_gdn_device())
            throw std::logic_error("F015 requires resident GDN layer zero");
        layer0_graph_ = true;
    }
#endif
#ifdef SM120_F016_GROUPED
#ifdef SM120_F019B_RESIDENT_MOE
    void use_resident_batch_layer0(bool enabled) noexcept { resident_batch_layer0_ = enabled; }
    double layer0_chunk_ms() const noexcept { return layer0_chunk_ms_; }
#endif
    void use_grouped_chunk(bool enabled) {
        if (failed_ || !device_route_) throw std::logic_error("grouped chunk requires a healthy device-routed graph");
        grouped_chunk_ = enabled;
    }
#endif

    void use_cuda_device_route(bool capture, bool grouped_q8 = false) {
        if (position_ || failed_)
            throw std::logic_error("CUDA routing placement must precede inference");
        for (size_t i = 0; i < layers_.size(); ++i) {
            const auto* device = expert_projection_[i % expert_projection_.size()];
            if (!device || !device->runs_routed_on_device() || !layers_[i]->shared || !layers_[i]->router)
                throw std::invalid_argument("CUDA device routing requires resident experts, a CUDA router and a shared expert");
        }
        if (grouped_q8 && !cuda_dense_)
            throw std::invalid_argument("Qwen4 grouped projections require CUDA dense weights");
        if (grouped_q8)
            for (auto& layer : layers_) {
                layer->block.use_grouped_q8();
                if (layer->qsa)
                    layer->qsa->use_grouped_q8();
            }
        device_route_ = true;
        route_graph_ = capture;
    }

    void use_cuda_residuals() {
        if (position_ || failed_ || resident_residual_ || !device_route_)
            throw std::logic_error("Qwen4 resident residual placement must precede inference and use device MoE");
        Qwen4CudaHc* predecessor = nullptr;
        for (auto& layer : layers_) {
            auto& current = layer->block.cuda_residual();
            current.prepare_resident(predecessor);
            predecessor = &current;
        }
        resident_residual_ = true;
    }

    void use_cuda_gdn_device() {
        if (placement_corrupted_ || position_ || failed_ || !resident_residual_ || !gdn_aligned_)
            throw std::logic_error("Qwen4 device GDN requires aligned recurrent and resident execution");
        ++placement_revision_;
        ++transaction_revision_;
        for (size_t i = 0; i < layers_.size(); ++i)
            if (layers_[i]->block.is_gdn())
                layers_[i]->block.use_cuda_gdn_device(static_cast<int>(i % 2));
    }

#ifdef SM120_F024_TP2_OUTPUT
    void use_cuda_gdn_tp2_output_layer0() {
        if (placement_corrupted_ || position_ || failed_ || f024_output_layer0_ || layers_.empty())
            throw std::logic_error("F024 TP2 output must be installed before inference");
#ifdef SM120_F015_LAYER_GRAPH
        if (layer0_graph_) throw std::logic_error("F024 TP2 output is not CUDA-graph compatible");
#endif
        layers_.front()->block.use_cuda_gdn_tp2_output_layer0();
        f024_output_layer0_ = true;
        ++placement_revision_;
        ++transaction_revision_;
    }
#ifdef SM120_F024A2_ROWS
    void use_cuda_gdn_tp2_rows_layer0() {
        if (placement_corrupted_ || position_ || failed_ || f024_output_layer0_ || layers_.empty())
            throw std::logic_error("F024A2 placement must precede inference");
#ifdef SM120_F015_LAYER_GRAPH
        if (layer0_graph_) throw std::logic_error("F024A2 is not CUDA-graph compatible");
#endif
        layers_.front()->block.use_cuda_gdn_tp2_rows_layer0();
        f024_output_layer0_=true;
        ++placement_revision_;
        ++transaction_revision_;
    }
#ifdef SM120_F024B_GDN_TP2
    size_t gdn_layer_count() const noexcept {
        size_t count = 0;
        for (const auto& layer : layers_)
            if (layer->block.is_gdn())
                ++count;
        return count;
    }

    size_t gdn_tp2_layer_count() const noexcept { return f024_gdn_tp2_layers_; }

    bool has_gdn_tp2_layer(size_t index) const noexcept {
        return index < layers_.size() && layers_[index]->block.full_gdn_tp2() != nullptr;
    }

#if defined(SM120_F007_TEST) || defined(SM120_F024A2_INJECT)
    void set_gdn_tp2_convert_injector(std::function<void(const char*, size_t)> f) {
        gdn_tp2_convert_inject_ = std::move(f);
    }
#endif

    // Install resident GDN TP2 on the first `gdn_layers` GDN layers (e.g. 1/10/20/30)
    // using one persistent shared workspace across both owner GPU directions (0 and 1).
    // Passing 0 leaves all GDN layers on the historical single-GPU path (fallback).
    // QSA and MoE layers are untouched.
    //
    // Two-phase conversion:
    //   Phase 1 stages all TP2 layers without mutating existing cuda_prepare_/cuda_gdn_,
    //           giving a clean rollback if any layer fails to allocate or load.
    //   Phase 2 bumps placement_revision_ and transaction_revision_ BEFORE destroying any
    //           single-GPU GDN backend, guaranteeing fail-closed invalidation of all
    //           preexisting checkpoints even under an injected mid-commit failure.
    void use_cuda_full_gdn_tp2(size_t gdn_layers) {
        if (!gdn_layers)
            return;
        if (placement_corrupted_ || position_ || failed_ || f024_output_layer0_ ||
            !resident_residual_ || layers_.empty())
            throw std::logic_error("F024C GDN TP2 placement must precede inference on a healthy resident graph");
#ifdef SM120_F015_LAYER_GRAPH
        if (layer0_graph_)
            throw std::logic_error("F024C GDN TP2 is not compatible with F015 layer graph");
#endif
        std::vector<uint8_t> is_gdn;
        is_gdn.reserve(layers_.size());
        for (const auto& layer : layers_)
            is_gdn.push_back(layer->block.is_gdn() ? 1u : 0u);
        const auto selected = select_gdn_tp2_layers(is_gdn, gdn_layers);
        for (size_t idx : selected) {
            const auto& block = layers_[idx]->block;
            if (!block.cuda_gdn_prepare() || !block.cuda_recurrence() ||
                (block.gdn_device() != 0 && block.gdn_device() != 1) ||
                block.full_gdn_tp2())
                throw std::logic_error("F024C requires aligned CUDA GDN on every selected layer");
        }

        // Phase 1: validate P2P, allocate shared workspace, and stage every TP2 layer
        // without destroying any existing single-GPU GDN state.
        auto workspace = layers_[selected.front()]->block.make_gdn_tp2_workspace();
        std::vector<std::unique_ptr<Qwen4CudaGdnLayerTp2>> staged;
        staged.reserve(selected.size());
        for (size_t idx : selected) {
#if defined(SM120_F007_TEST) || defined(SM120_F024A2_INJECT)
            if (gdn_tp2_convert_inject_)
                gdn_tp2_convert_inject_("stage", idx);
#endif
            staged.push_back(layers_[idx]->block.build_cuda_full_gdn_tp2(workspace));
        }

        // Phase 2: invalidate preexisting checkpoints before any single-GPU backend
        // destruction, then commit all staged TP2 layers.
        ++placement_revision_;
        ++transaction_revision_;
        size_t committed = 0;
        try {
            for (size_t k = 0; k < selected.size(); ++k) {
                const size_t idx = selected[k];
#if defined(SM120_F007_TEST) || defined(SM120_F024A2_INJECT)
                if (gdn_tp2_convert_inject_)
                    gdn_tp2_convert_inject_("commit", idx);
#endif
                layers_[idx]->block.commit_cuda_full_gdn_tp2(std::move(staged[k]));
                ++committed;
            }
        } catch (...) {
            placement_corrupted_ = true;
            failed_ = true;
            if (committed) {
                gdn_tp2_workspace_ = std::move(workspace);
                f024_gdn_tp2_layers_ = committed;
                f024_output_layer0_ = true;
            }
            throw;
        }
        gdn_tp2_workspace_ = std::move(workspace);
        f024_gdn_tp2_layers_ = selected.size();
        f024_output_layer0_ = true;
    }

    // Explicit fallback helper: returns false without mutating the graph when
    // gdn_layers == 0 or bidirectional GPU0 <-> GPU1 P2P is unavailable.
    bool try_use_cuda_full_gdn_tp2(size_t gdn_layers) {
        if (!gdn_layers || !Qwen4CudaGdnTp2Workspace::p2p_available())
            return false;
        use_cuda_full_gdn_tp2(gdn_layers);
        return true;
    }

    void use_cuda_full_gdn_tp2_layer0() {
        use_cuda_full_gdn_tp2(1);
    }
#ifdef SM120_F024A2_INJECT
    uint64_t gdn_tp2_workspace_generation() const noexcept {
        return gdn_tp2_workspace_ ? gdn_tp2_workspace_->generation() : 0;
    }

    void inject_full_gdn_tp2_p2p_failure(size_t layer_index = 0) {
        if (layer_index >= layers_.size())
            throw std::out_of_range("GDN TP2 injection layer out of range");
        auto* tp2 = layers_[layer_index]->block.full_gdn_tp2();
        if (!tp2)
            throw std::logic_error("GDN TP2 is not installed on requested layer");
        tp2->inject_p2p_error_once();
    }
#endif
#endif
#endif
#endif

    void use_cuda_hc_tp2(bool fast = false) {
        if (placement_corrupted_ || position_ || failed_)
            throw std::logic_error("CUDA HC placement must precede inference");
        ++placement_revision_;
        ++transaction_revision_;
        for (size_t i = 0; i < layers_.size(); ++i)
            layers_[i]->block.use_cuda_hc(static_cast<int>(i % 2), fast);
    }

    void use_cuda_qsa_tp2(size_t capacity, bool resident = false) {
        if (placement_corrupted_ || position_ || failed_ || (resident && (!resident_residual_ || !cuda_dense_))
#ifdef SM120_F024D_QSA_TP2
            || f024d_qsa_tp2_layers_
#endif
        )
            throw std::logic_error("CUDA QSA placement must precede inference");
        ++placement_revision_;
        ++transaction_revision_;
        size_t ordinal = 0;
        for (size_t i = 0; i < layers_.size(); ++i)
            if (layers_[i]->qsa)
                layers_[i]->qsa->use_cuda_cache(static_cast<int>((resident ? i : ordinal++) % 2),
                                                capacity, resident);
    }

#ifdef SM120_F024D_QSA_TP2
    size_t qsa_layer_count() const noexcept {
        size_t count = 0;
        for (const auto& layer : layers_)
            if (layer->qsa)
                ++count;
        return count;
    }

    size_t qsa_tp2_layer_count() const noexcept { return f024d_qsa_tp2_layers_; }

    bool has_qsa_tp2_layer(size_t index) const noexcept {
        return index < layers_.size() && layers_[index]->qsa &&
               layers_[index]->qsa->full_qsa_tp2() != nullptr;
    }

#if defined(SM120_F007_TEST) || defined(SM120_F024A2_INJECT)
    void set_qsa_tp2_convert_injector(std::function<void(const char*, size_t)> f) {
        qsa_tp2_convert_inject_ = std::move(f);
    }
#endif

    // Install resident full QSA TP2 on the first `qsa_layers` QSA layers
    // (1 selects layer 3; 10 or all selects all 10 QSA layers) using one
    // persistent shared workspace supporting both owner GPU directions (0 and 1).
    // Passing 0 leaves all QSA layers on the historical single-GPU path (fallback).
    // GDN and MoE layers are untouched.
    //
    // Two-phase conversion:
    //   Phase 1 stages all TP2 layers without mutating existing QSA weights/caches,
    //           giving a clean rollback if any layer fails to allocate or load.
    //   Phase 2 bumps placement_revision_ and transaction_revision_ BEFORE releasing
    //           any single-GPU QSA backend, guaranteeing fail-closed invalidation of
    //           all preexisting checkpoints even under an injected mid-commit failure.
    void use_cuda_full_qsa_tp2(size_t qsa_layers) {
        if (!qsa_layers)
            return;
        if (placement_corrupted_ || position_ || failed_ || f024d_qsa_tp2_layers_ ||
            !resident_residual_ || layers_.empty())
            throw std::logic_error("F024D QSA TP2 placement must precede inference on a healthy resident graph");
#ifdef SM120_F015_LAYER_GRAPH
        if (layer0_graph_)
            throw std::logic_error("F024D QSA TP2 is not compatible with F015 layer graph");
#endif
        std::vector<uint8_t> is_qsa;
        is_qsa.reserve(layers_.size());
        for (const auto& layer : layers_)
            is_qsa.push_back(layer->qsa ? 1u : 0u);
        const auto selected = select_qsa_tp2_layers(is_qsa, qsa_layers);
        for (size_t idx : selected) {
            const auto& qsa = *layers_[idx]->qsa;
            if (!qsa.uses_cuda_device() || (qsa.cuda_device() != 0 && qsa.cuda_device() != 1) ||
                qsa.full_qsa_tp2())
                throw std::logic_error("F024D requires resident single-GPU CUDA QSA on every selected layer");
        }

        // Phase 1: validate P2P, allocate shared workspace, and stage every QSA TP2 layer
        // without destroying any existing single-GPU QSA weights or caches.
        auto workspace = layers_[selected.front()]->qsa->make_qsa_tp2_workspace();
        std::vector<std::unique_ptr<Qwen4CudaQsaLayerTp2>> staged;
        staged.reserve(selected.size());
        for (size_t idx : selected) {
#if defined(SM120_F007_TEST) || defined(SM120_F024A2_INJECT)
            if (qsa_tp2_convert_inject_)
                qsa_tp2_convert_inject_("stage", idx);
#endif
            staged.push_back(layers_[idx]->qsa->build_cuda_full_qsa_tp2(workspace));
        }

        // Phase 2: invalidate preexisting checkpoints before releasing any single-GPU
        // QSA weights/cache, then commit all staged TP2 layers.
        ++placement_revision_;
        ++transaction_revision_;
        size_t committed = 0;
        try {
            for (size_t k = 0; k < selected.size(); ++k) {
                const size_t idx = selected[k];
#if defined(SM120_F007_TEST) || defined(SM120_F024A2_INJECT)
                if (qsa_tp2_convert_inject_)
                    qsa_tp2_convert_inject_("commit", idx);
#endif
                layers_[idx]->qsa->commit_cuda_full_qsa_tp2(std::move(staged[k]));
                ++committed;
            }
        } catch (...) {
            placement_corrupted_ = true;
            failed_ = true;
            if (committed) {
                qsa_tp2_workspace_ = std::move(workspace);
                f024d_qsa_tp2_layers_ = committed;
            }
            throw;
        }
        qsa_tp2_workspace_ = std::move(workspace);
        f024d_qsa_tp2_layers_ = selected.size();
    }

    // Explicit fallback helper: returns false without mutating the graph when
    // qsa_layers == 0 or bidirectional GPU0 <-> GPU1 P2P is unavailable.
    bool try_use_cuda_full_qsa_tp2(size_t qsa_layers) {
        if (!qsa_layers || !Qwen4CudaQsaTp2Workspace::p2p_available())
            return false;
        use_cuda_full_qsa_tp2(qsa_layers);
        return true;
    }

    void use_cuda_full_qsa_tp2_layer3() {
        if (layers_.size() <= 3 || !layers_[3]->qsa)
            throw std::logic_error("F024D layer 3 QSA TP2 requires QSA at layer index 3");
        use_cuda_full_qsa_tp2(1);
    }

#ifdef SM120_F024A2_INJECT
    uint64_t qsa_tp2_workspace_generation() const noexcept {
        return qsa_tp2_workspace_ ? qsa_tp2_workspace_->generation() : 0;
    }

    void inject_qsa_tp2_workspace_failure_for_test() {
        if (!qsa_tp2_workspace_)
            throw std::logic_error("QSA TP2 workspace is not installed");
        qsa_tp2_workspace_->begin_recovery();
    }

    void inject_full_qsa_tp2_p2p_failure(size_t layer_index = 3, int stage = 0) {
        if (layer_index >= layers_.size())
            throw std::out_of_range("QSA TP2 injection layer out of range");
        auto* qsa = layers_[layer_index]->qsa.get();
        auto* tp2 = qsa ? qsa->full_qsa_tp2() : nullptr;
        if (!tp2)
            throw std::logic_error("QSA TP2 is not installed on requested layer");
        tp2->inject_p2p_error_once(stage);
    }
#endif
#endif

    void use_cuda_recurrence_tp2(bool align_layers = false) {
        if (placement_corrupted_ || position_ || failed_)
            throw std::logic_error("CUDA GDN placement must precede inference");
        ++placement_revision_;
        ++transaction_revision_;
        int device = 0;
        for (size_t i = 0; i < layers_.size(); ++i) {
            auto& layer = layers_[i];
            if (layer->block.is_gdn()) {
                layer->block.use_cuda_recurrence(align_layers ? static_cast<int>(i % 2) : device);
                device ^= 1;
            }
        }
        gdn_aligned_ = align_layers;
    }
#endif

    bool complete() const noexcept { return layers_.size() == total_layers_; }
    size_t position() const noexcept { return position_; }
    size_t max_positions() const noexcept { return max_positions_; }

    size_t size() const noexcept { return position_; }

    void validate_cache_position() const {
#ifdef SM120_QWEN4_CUDA
        if (placement_corrupted_)
            throw std::runtime_error("Qwen4 graph placement is corrupted and unusable");
#endif
        if (failed_)
            throw std::runtime_error("Qwen4 graph needs rollback after an incomplete step");
        for (const auto& layer : layers_)
            if (layer->qsa && layer->qsa->size() != position_)
                throw std::logic_error("Qwen4 QSA cache position differs from graph cursor");
    }

    // StateTransaction restores the mutable byte spans before truncating KV.
    void truncate(size_t prefix) {
#ifdef SM120_QWEN4_CUDA
        if (placement_corrupted_)
            throw std::runtime_error("Qwen4 graph placement is corrupted and unusable");
#endif
        if (prefix > position_)
            throw std::out_of_range("Qwen4 graph cannot extend by truncation");
        for (auto& layer : layers_)
            if (layer->qsa)
                layer->qsa->truncate(prefix);
#ifdef SM120_QWEN4_CUDA
        ++transaction_revision_;
#endif
        position_ = prefix;
        failed_ = false;
    }

#if defined(SM120_QWEN4_CUDA) && defined(SM120_F019_CACHE_TRACE)
    std::vector<std::vector<unsigned char>> read_valid_qsa_caches() const {
        std::vector<std::vector<unsigned char>> result;
        for (const auto& layer : layers_)
            if (layer->qsa) result.push_back(layer->qsa->read_valid_cache());
        return result;
    }
#endif

    std::vector<std::span<std::byte>> transaction_state() {
        std::vector<std::span<std::byte>> spans;
        if (ple_)
            spans = ple_->transaction_state();
        for (auto& layer : layers_) {
            if (layer->qsa) {
                spans.push_back(layer->qsa->transaction_state());
            } else {
                const auto block = layer->block.transaction_state();
                spans.insert(spans.end(), block.begin(), block.end());
            }
        }
        return spans;
    }

    template<class Trace>
    std::vector<float> step(uint64_t token, Trace&& observe) {
#if defined(SM120_QWEN4_CUDA) && defined(SM120_F024_TP2_OUTPUT)
        if (f024_output_layer0_)
            throw std::logic_error("F024 TP2 requires resident execution");
#endif
#if defined(SM120_QWEN4_CUDA) && defined(SM120_F024D_QSA_TP2)
        if (f024d_qsa_tp2_layers_)
            throw std::logic_error("F024D QSA TP2 requires resident execution");
#endif
        validate_cache_position();
        if (position_ == max_positions_)
            throw std::out_of_range("Qwen4 context limit reached");
        auto residual = [&] {
            qwen4_profile::Scope phase("embedding");
            return layers_.front()->block.embed(token);
        }();
        failed_ = true;
        for (size_t index = 0; index < layers_.size(); ++index) {
            qwen4_profile::at_layer(static_cast<int>(index));
            qwen4_profile::Scope layer_scope("layer");
            auto& layer = *layers_[index];
            if constexpr (requires { observe.before_layer(index, std::span<const float>(residual)); })
                observe.before_layer(index, std::span<const float>(residual));
            if (ple_ && index == ple_layer_) {
                qwen4_profile::Scope phase("ple");
                ple_->apply(token, residual);
                if constexpr (requires { observe.after_ple(std::span<const float>(residual)); })
                    observe.after_ple(std::span<const float>(residual));
            }
#ifdef SM120_QWEN4_CUDA
            layer.block.download_convolution_state();
#endif
            auto trace = layer.block.step_residual(std::move(residual), [&layer](auto input) {
                qwen4_profile::Scope phase("qsa");
                return layer.qsa->forward(input);
            });
#ifdef SM120_QWEN4_CUDA
            layer.block.upload_convolution_state();
#endif
            if constexpr (requires { observe.after_attention(std::span<const float>(trace.attention_residual)); })
                observe.after_attention(std::span<const float>(trace.attention_residual));
            const auto moe = finish_layer(index, trace, residual);
            observe(index, trace, moe, residual);
        }
        qwen4_profile::at_layer(-1);
        ++position_;
        failed_ = false;
        return residual;
    }

#ifdef SM120_QWEN4_CUDA
    // Caller owns the observer and must keep it alive throughout step().
    void set_attention_tap(Qwen4AttentionTap* tap) {
        if (tap && !resident_residual_) throw std::logic_error("Qwen4 attention taps require resident execution");
        attention_tap_ = tap;
    }

    // Diagnostic staging for an eventual tree forward. This computes only the
    // real layer-zero HC inputs; it neither runs GDN nor publishes tree states.
    // HC output buffers are ephemeral, so copy each row before reusing them.
    std::vector<std::vector<float>> tree_layer0_hc_inputs(std::span<const uint64_t> tokens) {
        validate_cache_position();
        if (tokens.empty() || tokens.size() > 8 || !resident_residual_ || layers_.empty() ||
            !layers_.front()->block.uses_cuda_gdn_device())
            throw std::invalid_argument("tree HC staging requires one to eight resident GDN inputs");
        auto& block = layers_.front()->block;
        auto& hc = block.cuda_residual();
        std::vector<std::vector<float>> result;
        result.reserve(tokens.size());
        try {
            for (const auto token : tokens) {
                const auto residual = block.embed(token);
                hc.upload_residual(residual);
                result.push_back(qwen4_download_activation(hc.mix_device(false)));
            }
        } catch (...) {
            hc.synchronize();
            throw;
        }
        return result;
    }

#if defined(SM120_F019B_RESIDENT_MOE) && defined(SM120_F016_GROUPED) && !defined(SM120_F016_NO_MOE)
    struct Layer0TreeResult {
        std::vector<std::vector<float>> residuals;
        std::vector<Qwen4DeviceSnapshotPtr> recurrent, convolution;
        std::vector<std::vector<float>> attention_inputs;
        Qwen4CudaQsaCache::TreeHostResult qsa_suffix;
        Qwen4DeviceActivation resident_residual{};
        Qwen4DeviceSnapshotPtr attention_snapshot;
    };

    // Experimental read-only layer-zero path. Recurrent work is replayed per
    // parent on an independent GDN instance; only the MoE is grouped.
    Layer0TreeResult tree_layer0_readonly(std::span<const int> parents, std::span<const uint64_t> tokens) {
        validate_cache_position();
        if (tokens.empty() || tokens.size() > 8 || parents.size() != tokens.size() || parents[0] != -1 ||
            !resident_residual_ || !device_route_ || layers_.empty() || !layers_[0]->block.uses_cuda_gdn_device() ||
            !expert_projection_[0] || !expert_projection_[0]->supports_device_batch())
            throw std::invalid_argument("invalid resident layer-zero tree");
        for (size_t i = 1; i < parents.size(); ++i)
            if (parents[i] < 0 || static_cast<size_t>(parents[i]) >= i)
                throw std::invalid_argument("invalid layer-zero tree parent");
        auto& layer = *layers_[0];
        auto& hc = layer.block.cuda_residual();
        auto* expert = expert_projection_[0];
        std::vector<std::vector<float>> inputs;
        inputs.reserve(tokens.size());
        for (auto token : tokens) inputs.push_back(layer.block.embed(token));
        auto tree = layer.block.make_gdn_tree_context(0);
        try {
            hc.begin_ffn_batch(tokens.size());
            for (size_t i = 0; i < tokens.size(); ++i) {
                hc.upload_residual(inputs[i]);
                const auto activation = hc.mix_device(false);
                const auto attention = layer.block.tree_gdn_device(tree, parents[i], activation);
                const auto consumed = hc.combine_device(attention);
                layer.block.finish_gdn_device(consumed);
                hc.save_ffn_batch_row(i);
            }
            const auto output = expert->project_device_batch_output(0, *layer.router, *layer.shared,
                                                                      hc.ffn_batch_input(), tokens.size());
            auto residuals = hc.finish_ffn_batch(output);
            expert->wait_device_output(hc.residual_device());
            return {std::move(residuals), std::move(tree.recurrent_nodes), std::move(tree.convolution_nodes)};
        } catch (...) {
            hc.synchronize();
            layer.block.synchronize_gdn_device();
            expert->drain_device_token();
            throw;
        }
    }

    std::pair<std::vector<float>, std::vector<float>> layer0_gdn_values() const {
        if (layers_.empty() || !layers_[0]->block.uses_cuda_gdn_device())
            throw std::logic_error("layer zero has no resident GDN state");
        return {layers_[0]->block.cuda_recurrence()->checkpoint(),
                layers_[0]->block.cuda_gdn_prepare()->checkpoint()};
    }
#ifdef SM120_F023D5_TREE
    // F023D2 kernels run the parent-aware GDN; host staging is intentional in
    // this qualification path and does not mutate the target GDN state.
    Layer0TreeResult tree_gdn_layer_parallel(size_t index, std::span<const int> parents,
                                              std::span<const std::vector<float>> inputs,
                                              Qwen4DeviceActivation source = {}, Qwen4CudaHc* source_owner = nullptr) {
        validate_cache_position();
        if (parents.empty() || parents.size() > 8 || (!source.data && parents.size() != inputs.size()) || parents[0] != -1 ||
            !resident_residual_ || !device_route_ || index >= layers_.size() ||
            !layers_[index]->block.uses_cuda_gdn_device() ||
            !expert_projection_[index % expert_projection_.size()] ||
            !expert_projection_[index % expert_projection_.size()]->supports_device_batch())
            throw std::invalid_argument("invalid parallel GDN tree layer");
        for (size_t i = 1; i < parents.size(); ++i)
            if (parents[i] < 0 || static_cast<size_t>(parents[i]) >= i)
                throw std::invalid_argument("invalid GDN tree parent");
        auto& layer = *layers_[index];
        auto& hc = layer.block.cuda_residual();
        auto* expert = expert_projection_[index % expert_projection_.size()];
        std::vector<std::vector<float>> activations;
        activations.reserve(parents.size());
#ifdef SM120_F019C_DEVICE_CHAIN
        if (std::getenv("SM120_F023D9C_GDN")) {
            try {
                hc.begin_attention_batch(parents.size());
                for (size_t i = 0; i < parents.size(); ++i) {
                    if (source.data) hc.load_resident_batch_row(source, i);
                    else hc.upload_residual(inputs[i]);
                    hc.save_attention_batch_row(i);
                }
                const auto mixed = hc.attention_batch_input();
                if (source_owner) source_owner->wait_for_batch_consumer(mixed);
                const bool chain = std::getenv("SM120_F023D9C_CHAIN");
                const bool tap_layer = index==20 || index==24 || index==28 || index==32 || index==36;
                auto tap = chain && tap_layer ? hc.snapshot_attention_batch() : Qwen4DeviceSnapshotPtr{};
                const bool need_taps = !chain || std::getenv("SM120_F023D9C_TRACE");
                if (need_taps) {
                    const auto host_mixed = qwen4_download_activation(mixed);
                    const size_t width = host_mixed.size() / parents.size();
                    for (size_t i = 0; i < parents.size(); ++i)
                        activations.emplace_back(host_mixed.begin()+i*width, host_mixed.begin()+(i+1)*width);
                }
                auto tree = layer.block.tree_gdn_batch_device(parents, mixed);
                hc.begin_ffn_batch(parents.size());
                for (size_t i = 0; i < parents.size(); ++i) {
                    hc.combine_attention_batch_row(i, tree.output);
                    hc.save_ffn_batch_row(i);
                }
                layer.block.finish_gdn_tree_device(hc.ffn_batch_input());
                const auto output = expert->project_device_batch_output(index, *layer.router, *layer.shared,
                                                                          hc.ffn_batch_input(), parents.size());
                if (chain) {
                    auto residual = hc.finish_ffn_batch_device(output);
                    expert->wait_device_output(residual);
                    std::vector<std::vector<float>> rows;
                    if (std::getenv("SM120_F023D9C_TRACE")) rows = hc.download_resident_batch(residual);
                    Layer0TreeResult result{std::move(rows), std::move(tree.states.recurrent),
                                            std::move(tree.states.convolution), std::move(activations), {}};
                    result.resident_residual = residual;
                    result.attention_snapshot = std::move(tap);
                    return result;
                }
                auto residuals = hc.finish_ffn_batch(output);
                expert->wait_device_output(hc.residual_device());
                return {std::move(residuals), std::move(tree.states.recurrent), std::move(tree.states.convolution), std::move(activations), {}};
            } catch (...) {
                hc.synchronize();
                layer.block.synchronize_gdn_device();
                expert->drain_device_token();
                throw;
            }
        }
#endif
        try {
            for (const auto& input : inputs) {
                hc.upload_residual(input);
                activations.push_back(qwen4_download_activation(hc.mix_device(false)));
            }
            auto tree = layer.block.tree_gdn_batch(parents, activations);
            hc.begin_ffn_batch(inputs.size());
            for (size_t i = 0; i < inputs.size(); ++i) {
                hc.upload_residual(inputs[i]);
                (void)hc.mix_device(false);
                hc.combine_resident(tree.outputs[i]);
                // The pinned output staging is shared across rows.
                hc.synchronize();
                hc.save_ffn_batch_row(i);
            }
            const auto output = expert->project_device_batch_output(index, *layer.router, *layer.shared,
                                                                      hc.ffn_batch_input(), inputs.size());
            auto residuals = hc.finish_ffn_batch(output);
            expert->wait_device_output(hc.residual_device());
            return {std::move(residuals), std::move(tree.states.recurrent), std::move(tree.states.convolution), std::move(activations), {}};
        } catch (...) {
            hc.synchronize();
            layer.block.synchronize_gdn_device();
            expert->drain_device_token();
            throw;
        }
    }

    Layer0TreeResult tree_qsa_layer_parallel(size_t index, std::span<const int> parents,
                                              std::span<const std::vector<float>> inputs,
                                              Qwen4DeviceActivation source = {}, Qwen4CudaHc* source_owner = nullptr) {
        validate_cache_position();
#ifdef SM120_F024D_QSA_TP2
        if (f024d_qsa_tp2_layers_)
            throw std::logic_error("DDTree is not integrated with F024D QSA TP2");
#endif
        if (parents.empty() || parents.size() > 8 || (!source.data && parents.size() != inputs.size()) ||
            index >= layers_.size() || !resident_residual_ || !device_route_ ||
            !layers_[index]->qsa || !layers_[index]->qsa->uses_cuda_device() ||
            !expert_projection_[index % expert_projection_.size()] ||
            !expert_projection_[index % expert_projection_.size()]->supports_device_batch())
            throw std::invalid_argument("invalid parallel QSA tree layer");
        auto& layer = *layers_[index];
        auto& hc = layer.block.cuda_residual();
        auto* expert = expert_projection_[index % expert_projection_.size()];
        std::vector<std::vector<float>> activations;
#ifdef SM120_F019C_DEVICE_CHAIN
        if (std::getenv("SM120_F023D9C_QSA")) {
            try {
                hc.begin_attention_batch(parents.size());
                for (size_t i = 0; i < parents.size(); ++i) {
                    if (source.data) hc.load_resident_batch_row(source, i);
                    else hc.upload_residual(inputs[i]);
                    hc.save_attention_batch_row(i);
                }
                const auto mixed = hc.attention_batch_input();
                if (source_owner) source_owner->wait_for_batch_consumer(mixed);
                const bool chain = std::getenv("SM120_F023D9C_CHAIN");
                const bool tap_layer = index==20 || index==24 || index==28 || index==32 || index==36;
                auto tap = chain && tap_layer ? hc.snapshot_attention_batch() : Qwen4DeviceSnapshotPtr{};
                const bool need_taps = !chain || std::getenv("SM120_F023D9C_TRACE");
                if (need_taps) {
                    const auto host_mixed = qwen4_download_activation(mixed);
                    const size_t width = host_mixed.size() / parents.size();
                    for (size_t i = 0; i < parents.size(); ++i)
                        activations.emplace_back(host_mixed.begin()+i*width, host_mixed.begin()+(i+1)*width);
                }
                auto tree = layer.qsa->forward_tree_device(parents, mixed);
                hc.begin_ffn_batch(parents.size());
                for (size_t i = 0; i < parents.size(); ++i) {
                    hc.combine_attention_batch_row(i, tree.output);
                    hc.save_ffn_batch_row(i);
                }
                layer.qsa->finish_tree_device(hc.ffn_batch_input());
                const auto output = expert->project_device_batch_output(index, *layer.router, *layer.shared,
                                                                          hc.ffn_batch_input(), parents.size());
                if (chain) {
                    auto residual = hc.finish_ffn_batch_device(output);
                    expert->wait_device_output(residual);
                    std::vector<std::vector<float>> rows;
                    if (std::getenv("SM120_F023D9C_TRACE")) rows = hc.download_resident_batch(residual);
                    Layer0TreeResult result{std::move(rows), {}, {}, std::move(activations), std::move(tree.suffix)};
                    result.resident_residual = residual;
                    result.attention_snapshot = std::move(tap);
                    return result;
                }
                auto residuals = hc.finish_ffn_batch(output);
                expert->wait_device_output(hc.residual_device());
                return {std::move(residuals), {}, {}, std::move(activations), std::move(tree.suffix)};
            } catch (...) {
                hc.synchronize(); layer.qsa->synchronize_device(); expert->drain_device_token(); throw;
            }
        }
#endif
        try {
            for (const auto& input : inputs) {
                hc.upload_residual(input);
                activations.push_back(qwen4_download_activation(hc.mix_device(false)));
            }
            auto [attention, suffix] = layer.qsa->forward_tree(parents, activations);
            hc.begin_ffn_batch(inputs.size());
            for (size_t i = 0; i < inputs.size(); ++i) {
                hc.upload_residual(inputs[i]);
                (void)hc.mix_device(false);
                hc.combine_resident(attention[i]);
                hc.synchronize();
                hc.save_ffn_batch_row(i);
            }
            const auto output = expert->project_device_batch_output(index, *layer.router, *layer.shared,
                                                                      hc.ffn_batch_input(), inputs.size());
            auto residuals = hc.finish_ffn_batch(output);
            expert->wait_device_output(hc.residual_device());
            return {std::move(residuals), {}, {}, std::move(activations), std::move(suffix)};
        } catch (...) {
            hc.synchronize();
            layer.qsa->synchronize_device();
            expert->drain_device_token();
            throw;
        }
    }

    Layer0TreeResult tree_layer0_parallel(std::span<const int> parents, std::span<const uint64_t> tokens) {
        if (tokens.empty() || tokens.size() > 8 || layers_.empty())
            throw std::invalid_argument("invalid layer-zero tree");
        std::vector<std::vector<float>> inputs;
        inputs.reserve(tokens.size());
        for (auto token : tokens) inputs.push_back(layers_[0]->block.embed(token));
        return tree_gdn_layer_parallel(0, parents, inputs);
    }

    struct ThreeGdnTreeResult {
        std::vector<Layer0TreeResult> layers;
        std::vector<typename Ple::TreeState> ple_states;
        typename Ple::TreeResult ple_result;
    };

    ThreeGdnTreeResult tree_prefix_layers(std::span<const int> parents, std::span<const uint64_t> tokens, size_t count,
                                         std::function<void(Qwen4DeviceActivation)> final_consumer = {}) {
#ifdef SM120_F024_TP2_OUTPUT
        if (f024_output_layer0_) throw std::logic_error("F024 TP2 output is not integrated into tree execution");
#endif
        validate_cache_position();
        if (!count || count > layers_.size() || tokens.empty() || tokens.size() > 8 || !ple_ || ple_layer_ >= count)
            throw std::invalid_argument("three GDN tree layers and PLE required");
        std::vector<std::vector<float>> inputs;
        inputs.reserve(tokens.size());
        for (auto token : tokens) inputs.push_back(layers_[0]->block.embed(token));
        ThreeGdnTreeResult result;
        result.layers.reserve(count);
        const bool chain = std::getenv("SM120_F023D9C_CHAIN");
        if (chain && (!std::getenv("SM120_F023D9C_GDN") || !std::getenv("SM120_F023D9C_QSA")))
            throw std::invalid_argument("resident tree chain requires GDN and QSA device paths");
        Qwen4DeviceActivation resident{};
        Qwen4CudaHc* resident_owner = nullptr;
        for (size_t layer = 0; layer < count; ++layer) {
            if (layer == ple_layer_) {
                if (resident_owner) {
                    inputs = resident_owner->download_resident_batch(resident);
                    resident = {}; resident_owner = nullptr;
                }
                const size_t width = inputs.front().size();
                std::vector<float> flat;
                flat.reserve(inputs.size() * width);
                for (const auto& row : inputs) {
                    if (row.size() != width) throw std::invalid_argument("inconsistent PLE input width");
                    flat.insert(flat.end(), row.begin(), row.end());
                }
                auto ple = ple_->forward_tree(parents, tokens, flat);
                result.ple_states = ple.states;
                for (size_t i = 0; i < inputs.size(); ++i)
                    std::copy_n(ple.output.begin() + i * width, width, inputs[i].begin());
                result.ple_result = std::move(ple);
            }
            result.layers.push_back(layers_[layer]->block.is_gdn() ? tree_gdn_layer_parallel(layer, parents, inputs, resident, resident_owner)
                                                               : tree_qsa_layer_parallel(layer, parents, inputs, resident, resident_owner));
            if (chain) {
                resident = result.layers.back().resident_residual;
                resident_owner = &layers_[layer]->block.cuda_residual();
                if (!resident.data || !resident.ready) throw std::runtime_error("missing resident tree residual");
                inputs.clear();
            } else inputs = result.layers.back().residuals;
        }
        if (final_consumer) {
            if (!resident_owner || !resident.data || !resident.ready) throw std::logic_error("resident tree head requires device chain");
            final_consumer(resident);
        }
        if (!final_consumer && resident_owner && result.layers.back().residuals.empty())
            result.layers.back().residuals = resident_owner->download_resident_batch(resident);
        for (auto& layer : result.layers) layer.resident_residual = {};
        return result;
    }

    struct FullTreeResult {
        ThreeGdnTreeResult tree;
        std::vector<std::vector<float>> logits;
        std::vector<uint64_t> predictions;
    };

    // Head is supplied by the caller so the qualified reference or resident
    // Q6 implementation can be selected explicitly without publishing tokens.
    template<class Head>
    FullTreeResult tree_forward(std::span<const int> parents, std::span<const uint64_t> tokens, Head& head) {
        if (layers_.size() != total_layers_)
            throw std::logic_error("full tree forward requires every model layer");
        FullTreeResult result{tree_prefix_layers(parents, tokens, layers_.size()), {}};
        result.logits.reserve(tokens.size());
        for (const auto& residual : result.tree.layers.back().residuals)
            result.logits.push_back(head.forward(residual));
        return result;
    }

    template<class Head>
    FullTreeResult tree_forward_resident(std::span<const int> parents, std::span<const uint64_t> tokens,
                                         Head& owner, Head& peer, bool greedy) {
        if (layers_.size() != total_layers_) throw std::logic_error("full tree forward requires every model layer");
        std::vector<std::vector<float>> logits;
        std::vector<uint64_t> predictions;
        auto tree = tree_prefix_layers(parents, tokens, layers_.size(), [&](Qwen4DeviceActivation input) {
            auto results = owner.evaluate_resident_batch(input, tokens.size(), peer, greedy);
            if (results.size() != tokens.size()) throw std::runtime_error("invalid resident tree head result count");
            for (auto& result : results) {
                if (greedy) {
                    if (!result.best) throw std::runtime_error("resident tree head has no public token");
                    predictions.push_back(result.best->id);
                } else logits.push_back(std::move(result.logits));
            }
        });
        return {std::move(tree), std::move(logits), std::move(predictions)};
    }

    template<class Head>
    FullTreeResult tree_forward_compact(std::span<const int> parents, std::span<const uint64_t> tokens,
                                        Head& head, bool diagnostic) {
        std::vector<std::vector<float>> logits;
        std::vector<uint64_t> predictions;
        auto tree = tree_prefix_layers(parents, tokens, layers_.size(), [&](Qwen4DeviceActivation input) {
            auto results = head.resident_tree_batch(input, tokens.size(), diagnostic);
            if (results.size() != tokens.size()) throw std::runtime_error("invalid resident tree head result count");
            for (auto& result : results) {
                if (diagnostic) logits.push_back(std::move(result.logits));
                else {
                    if (!result.best) throw std::runtime_error("resident tree head has no public token");
                    predictions.push_back(result.best->id);
                }
            }
        });
        return {std::move(tree), std::move(logits), std::move(predictions)};
    }


#ifdef SM120_F007_TEST
    std::function<void(const char*, size_t)> tree_commit_inject_;
    void set_tree_commit_injector(std::function<void(const char*, size_t)> f) { tree_commit_inject_ = std::move(f); }
#endif

    class TreeTransaction {
        friend class Qwen4Graph;
        Qwen4Graph* owner_;
        size_t prefix_, revision_;
        std::vector<int> parents_;
        std::vector<uint64_t> tokens_;
        Checkpoint checkpoint_;
        FullTreeResult result_;
        bool used_ = false;
        TreeTransaction(Qwen4Graph* owner, size_t prefix, size_t revision,
                        std::vector<int> parents, std::vector<uint64_t> tokens,
                        Checkpoint saved, FullTreeResult result)
            : owner_(owner), prefix_(prefix), revision_(revision), parents_(std::move(parents)),
              tokens_(std::move(tokens)), checkpoint_(std::move(saved)), result_(std::move(result)) {}
    public:
        TreeTransaction(const TreeTransaction&) = delete;
        TreeTransaction& operator=(const TreeTransaction&) = delete;
        TreeTransaction(TreeTransaction&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)), prefix_(other.prefix_), revision_(other.revision_),
              parents_(std::move(other.parents_)), tokens_(std::move(other.tokens_)),
              checkpoint_(std::move(other.checkpoint_)), result_(std::move(other.result_)), used_(other.used_) {}
        const FullTreeResult& result() const noexcept { return result_; }
    };

    struct TreeCommitResult {
        struct DeviceTap { Qwen4DeviceSnapshotPtr snapshot; size_t row = 0; size_t width = 0; };
        std::vector<uint64_t> tokens;
        std::vector<std::vector<float>> logits;
        std::vector<uint64_t> predictions;
        // Per accepted position, the five true DFlash2 source layers.
        std::vector<std::array<std::vector<float>, 5>> taps;
        std::vector<std::array<DeviceTap, 5>> device_taps;
    };

    template<class Head>
    TreeTransaction begin_tree_transaction(std::span<const int> parents, std::span<const uint64_t> tokens, Head& head,
                                           bool diagnostic = false) {
#ifdef SM120_F024D_QSA_TP2
        if (f024d_qsa_tp2_layers_)
            throw std::logic_error("DDTree is not integrated with F024D QSA TP2");
#endif
        if (!resident_residual_ || !device_route_ || layers_.size() != total_layers_)
            throw std::invalid_argument("tree transaction requires a complete resident graph");
        for (const auto& layer : layers_)
            if (layer->qsa ? !layer->qsa->uses_cuda_device() :
                (!layer->block.uses_cuda_gdn_device() || !layer->block.cuda_recurrence() ||
                 !layer->block.cuda_gdn_prepare()))
                throw std::invalid_argument("tree transaction requires resident QSA and GDN states");
        auto saved = checkpoint();
        try {
            auto result = [&] {
                if constexpr (requires { head.resident_tree_enabled(); head.resident_tree_batch(Qwen4DeviceActivation{}, size_t{}, bool{}); }) {
                    if (head.resident_tree_enabled()) return tree_forward_compact(parents, tokens, head, diagnostic);
                }
                return tree_forward(parents, tokens, head);
            }();
            return TreeTransaction(this, position_, transaction_revision_, {parents.begin(), parents.end()},
                                   {tokens.begin(), tokens.end()}, std::move(saved), std::move(result));
        } catch (...) {
            auto error = std::current_exception();
            try {
                for (auto& layer : layers_) {
                    if (layer->qsa) layer->qsa->synchronize_transaction_checked();
                    else {
                        layer->block.cuda_recurrence()->synchronize_checked();
                        layer->block.cuda_gdn_prepare()->synchronize_checked();
                    }
                }
            } catch (...) {
                failed_ = true;
                throw std::runtime_error("tree forward failed and CUDA state could not be verified; graph unusable");
            }
            std::rethrow_exception(error);
        }
    }

    TreeCommitResult commit_tree_transaction(TreeTransaction& tx, std::span<const size_t> path) {
        if (tx.owner_ != this || tx.used_ || tx.prefix_ != position_ || tx.revision_ != transaction_revision_ || failed_)
            throw std::invalid_argument("stale or foreign tree transaction");
        if (path.size() > tx.parents_.size() || (!path.empty() && path.front() != 0))
            throw std::invalid_argument("invalid tree commit path");
        for (size_t i = 0; i < path.size(); ++i)
            if (path[i] >= tx.parents_.size() || (i && tx.parents_[path[i]] != int(path[i-1])))
                throw std::invalid_argument("invalid tree commit ancestry");
        TreeCommitResult published;
        published.tokens.reserve(path.size());
        published.logits.reserve(path.size());
        published.taps.reserve(path.size());
        published.device_taps.reserve(path.size());
        constexpr std::array<size_t, 5> tap_layers{20,24,28,32,36};
        for (size_t node : path) {
            published.tokens.push_back(tx.tokens_[node]);
            if (!tx.result_.logits.empty()) published.logits.push_back(tx.result_.logits[node]);
            if (!tx.result_.predictions.empty()) published.predictions.push_back(tx.result_.predictions[node]);
            std::array<std::vector<float>,5> taps;
            std::array<typename TreeCommitResult::DeviceTap,5> device_taps;
            for (size_t i=0;i<tap_layers.size();++i) {
                auto& tap_layer = tx.result_.tree.layers[tap_layers[i]];
                if (!tap_layer.attention_inputs.empty()) taps[i] = tap_layer.attention_inputs.at(node);
                if (tap_layer.attention_snapshot)
                    device_taps[i] = {tap_layer.attention_snapshot, node, qwen4_snapshot_bytes(tap_layer.attention_snapshot)/(8*sizeof(float))};
                else if (taps[i].empty()) throw std::logic_error("missing committed DFlash tap");
            }
            published.taps.push_back(std::move(taps));
            published.device_taps.push_back(std::move(device_taps));
#ifdef SM120_F007_TEST
            if (tree_commit_inject_) tree_commit_inject_("capture", node);
#endif
        }
        tx.used_ = true;
        if (path.empty()) return published;
        for (size_t i = 0; i < layers_.size(); ++i) {
            auto& layer = *layers_[i]; auto& suffix = tx.result_.tree.layers[i].qsa_suffix;
            if (layer.qsa && suffix.owned) layer.qsa->validate_tree_owned(tx.parents_, path, suffix.owned);
        }
        failed_ = true;
        try {
            const size_t last = path.back();
            for (size_t i=0;i<layers_.size();++i) {
                auto& layer=*layers_[i];
                auto& tree=tx.result_.tree.layers[i];
                if (layer.qsa) {
                    if (tree.qsa_suffix.owned) layer.qsa->commit_tree_owned(tx.parents_, path, tree.qsa_suffix.owned);
                    else layer.qsa->commit_tree_host(tx.parents_, path, tree.qsa_suffix);
                }
                else {
                    layer.block.cuda_recurrence()->restore_device(tree.recurrent.at(last));
                    layer.block.cuda_gdn_prepare()->restore_device(tree.convolution.at(last));
                }
#ifdef SM120_F007_TEST
                if (tree_commit_inject_) tree_commit_inject_(layer.qsa ? "qsa" : "gdn", i);
#endif
            }
            ple_->commit_tree(tx.result_.tree.ple_result, last);
#ifdef SM120_F007_TEST
            if (tree_commit_inject_) tree_commit_inject_("ple", ple_layer_);
#endif
            for (auto& layer : layers_) {
                if (layer->qsa) layer->qsa->synchronize_transaction_checked();
                else {
                    layer->block.cuda_recurrence()->synchronize_checked();
                    layer->block.cuda_gdn_prepare()->synchronize_checked();
                }
            }
            position_ = tx.prefix_ + path.size();
            ++transaction_revision_;
            failed_ = false;
            return published;
        } catch (...) {
            auto error = std::current_exception();
            try {
                restore(tx.checkpoint_);
                // restore() enqueues snapshots; verify the CUDA streams before
                // declaring the rollback successful.
                for (auto& layer : layers_) {
                    if (layer->qsa) layer->qsa->synchronize_transaction_checked();
                    else {
                        layer->block.cuda_recurrence()->synchronize_checked();
                        layer->block.cuda_gdn_prepare()->synchronize_checked();
                    }
                }
            } catch (...) {
                failed_ = true;
                throw std::runtime_error("tree commit failed and rollback could not be verified; graph unusable");
            }
            std::rethrow_exception(error);
        }
    }

    // Keep an enclosing checkpoint usable after a successful tree commit or
    // a verified rollback of a failed commit. The ancestor must be the exact
    // unchanged prefix from which the tree was built.
    TreeCommitResult commit_tree_preserving_ancestor(TreeTransaction& tx, std::span<const size_t> path,
                                                    Checkpoint& ancestor) {
        if (placement_corrupted_ || ancestor.owner_ != this || ancestor.position_ != tx.prefix_ ||
            ancestor.placement_revision_ != placement_revision_ ||
            ancestor.revision_ != transaction_revision_ || tx.owner_ != this ||
            tx.revision_ != transaction_revision_ || tx.prefix_ != position_)
            throw std::invalid_argument("invalid enclosing tree checkpoint");
        try {
            auto result = commit_tree_transaction(tx, path);
            ancestor.revision_ = transaction_revision_;
            return result;
        } catch (...) {
            if (!failed_ && position_ == tx.prefix_) ancestor.revision_ = transaction_revision_;
            throw;
        }
    }

    void restore_tree_ancestor_checked(const Checkpoint& saved) {
        try {
            restore(saved);
            for (auto& layer : layers_) {
                if (layer->qsa) layer->qsa->synchronize_transaction_checked();
                else {
                    layer->block.cuda_recurrence()->synchronize_checked();
                    layer->block.cuda_gdn_prepare()->synchronize_checked();
                }
            }
        } catch (...) {
            failed_ = true;
            throw;
        }
    }

    ThreeGdnTreeResult tree_three_gdn_layers(std::span<const int> parents, std::span<const uint64_t> tokens) {
        if (layers_.size() < 3 || !layers_[0]->block.is_gdn() || !layers_[1]->block.is_gdn() ||
            !layers_[2]->block.is_gdn()) throw std::invalid_argument("three GDN layers required");
        return tree_prefix_layers(parents, tokens, 3);
    }

    std::pair<std::vector<float>, std::vector<float>> layer_gdn_values(size_t index) const {
        if (index >= layers_.size() || !layers_[index]->block.uses_cuda_gdn_device())
            throw std::invalid_argument("layer has no resident GDN state");
        return {layers_[index]->block.cuda_recurrence()->checkpoint(),
                layers_[index]->block.cuda_gdn_prepare()->checkpoint()};
    }

    Qwen4QsaTrace tree_test_qsa_selection(size_t layer) {
        if (layer >= layers_.size() || !layers_[layer]->qsa)
            throw std::invalid_argument("tree selection requires a QSA layer");
        Qwen4QsaTrace result;
        layers_[layer]->qsa->trace_device_selection(result);
        return result;
    }

    typename Ple::TreeState ple_tree_state() const {
        if (!ple_) throw std::logic_error("graph has no PLE");
        return ple_->tree_state();
    }

#endif
#endif
#ifdef SM120_F011_RESIDUAL_TRACE
    void observe_resident_residuals(Qwen4ResidentResidualTrace& trace) noexcept {
        residual_trace_ = &trace;
    }
#ifdef SM120_F024A_ROUTE_TRACE
    void force_test_routes(const std::vector<Qwen4RouteResult>* routes) {
        if (routes && routes->size()!=layers_.size()) throw std::invalid_argument("invalid diagnostic routes");
        for(size_t i=0;i<layers_.size();++i) layers_[i]->router->force_test_route(routes ? &(*routes)[i] : nullptr);
    }
#endif
#endif
#ifdef SM120_F007_QSA_TRACE
    template<bool Download = true, class Observer = void>
    auto step_resident(uint64_t token, Observer* observer = nullptr) {
#else
    template<bool Download = true>
    auto step_resident(uint64_t token) {
#endif
        if (!resident_residual_)
            throw std::logic_error("Qwen4 resident graph is not initialized");
        validate_cache_position();
        if (position_ == max_positions_)
            throw std::out_of_range("Qwen4 context limit reached");
        auto boundary = [&] {
            qwen4_profile::Scope phase("embedding");
            return layers_.front()->block.embed(token);
        }();
        failed_ = true;
        Qwen4CudaHc* previous = nullptr;
        std::conditional_t<Download, std::vector<float>, Qwen4DeviceActivation> output;
        try {
            for (auto* expert : expert_projection_)
                expert->begin_device_token();
            for (size_t index = 0; index < layers_.size(); ++index) {
                qwen4_profile::at_layer(static_cast<int>(index));
                qwen4_profile::Scope layer_scope("layer");
                auto& layer = *layers_[index];
                auto& residual = layer.block.cuda_residual();
                {
                    qwen4_profile::Scope phase("residual_boundary");
                    if (ple_ && index == ple_layer_) {
                        if (previous)
                            boundary = previous->download_residual();
                        qwen4_profile::Scope phase("ple");
                        ple_->apply(token, boundary);
                        residual.upload_residual(boundary);
                    } else if (previous) {
                        residual.receive_residual(*previous);
                    } else {
                        residual.upload_residual(boundary);
                    }
                }

#ifdef SM120_F015_LAYER_GRAPH
                const bool capture_layer = layer0_graph_ && index == 0 && position_ > 0;
                auto* graph_expert = capture_layer ? dynamic_cast<Qwen4CudaExperts*>(expert_projection_[index % expert_projection_.size()]) : nullptr;
                if (capture_layer && !graph_expert) throw std::logic_error("F015 requires CUDA experts");
                if (capture_layer) graph_expert->wait_token_reset(residual.capture_stream());
                if (capture_layer && attention_tap_ && attention_tap_->wants(index))
                    throw std::logic_error("Qwen4 attention taps are unavailable in captured layers");
                if (capture_layer && residual.has_layer_graph()) {
                    residual.replay_layer_graph();
                    graph_expert->record_layer_graph_replay();
                    graph_expert->wait_device_output(residual.residual_device());
                    previous = &residual;
                    continue;
                }
                if (capture_layer) residual.begin_layer_capture();
#endif
                if (layer.block.uses_cuda_gdn_device()) {
                    qwen4_profile::Scope phase("gdn");
                    const auto input = residual.mix_device(false);
                    if (attention_tap_ && attention_tap_->wants(index)) attention_tap_->capture(position_, index, input);
                    const auto attention = layer.block.resident_gdn_device(input
#ifdef SM120_F007_GDN_ALPHA_TRACE
                                                                          , position_, index
#endif
                    );
                    const auto consumed = residual.combine_device(attention);
                    layer.block.finish_gdn_device(consumed);
                } else if (layer.qsa && layer.qsa->uses_cuda_device()) {
                    qwen4_profile::Scope phase("qsa");
                    const auto input = residual.mix_device(false);
                    if (attention_tap_ && attention_tap_->wants(index)) attention_tap_->capture(position_, index, input);
#ifdef SM120_F007_QSA_TRACE
                    bool capture = false;
                    if constexpr (!std::is_void_v<Observer>)
                        capture = observer && observer->layer() == index && observer->capture(position_);
                    const auto attention = layer.qsa->forward_device(input, capture);
                    if constexpr (!std::is_void_v<Observer>)
                        if (observer && observer->layer() == index)
                            observer->record(position_, input, attention, *layer.qsa);
#else
                    const auto attention = layer.qsa->forward_device(input);
#endif
                    const auto consumed = residual.combine_device(attention);
                    layer.qsa->finish_device(consumed);
                } else {
                    if (attention_tap_ && attention_tap_->wants(index))
                        throw std::logic_error("Qwen4 attention tap requires device-resident input");
                    const auto attention = layer.block.resident_attention([&](auto input) {
                        qwen4_profile::Scope phase("qsa");
                        return layer.qsa->forward(input);
                    });
                    residual.combine_resident(attention);
                }
#ifdef SM120_F011_RESIDUAL_TRACE
                if (residual_trace_ && residual_trace_->position == position_)
                    residual_trace_->attention.push_back(residual.download_residual());
#endif
                Qwen4DeviceActivation ffn{};
                {
                    qwen4_profile::Scope phase("hc");
                    ffn = residual.mix_device_ffn();
                }
#if defined(SM120_F011_RESIDUAL_TRACE) && (defined(SM120_F024A_ROUTE_TRACE) || defined(SM120_F024A2_TRACE))
                if (residual_trace_ && residual_trace_->position == position_)
                    residual_trace_->routes.push_back(layer.router->forward(qwen4_download_activation(ffn)));
#endif
                auto* expert = expert_projection_[index % expert_projection_.size()];
                Qwen4DeviceActivation moe{};
                {
                    qwen4_profile::Scope phase("moe");
                    moe = expert->project_device_output(index, *layer.router, *layer.shared, ffn,
#ifdef SM120_F015_LAYER_GRAPH
                                                         capture_layer ? false : route_graph_
#else
                                                         route_graph_
#endif
                                                         );
                }
                {
                    qwen4_profile::Scope phase("residual");
                    const auto consumed = residual.combine_device(moe);
                    expert->wait_device_output(consumed);
                }
#ifdef SM120_F015_LAYER_GRAPH
                if (capture_layer) {
                    auto* root = residual.capture_stream();
                    layer.block.capture_join_gdn(root);
                    graph_expert->capture_join(root);
                    residual.finish_layer_capture();
                    residual.replay_layer_graph();
                    expert->wait_device_output(residual.residual_device());
                }
#endif
#ifdef SM120_F011_RESIDUAL_TRACE
                if (residual_trace_ && residual_trace_->position == position_)
                    residual_trace_->layers.push_back(residual.download_residual());
#endif
                previous = &residual;
            }
            qwen4_profile::at_layer(-1);
            if constexpr (Download)
                output = previous->download_residual();
            else
                output = previous->residual_device();
            for (auto* expert : expert_projection_)
                expert->verify_device_token();
        } catch (...) {
#ifdef SM120_F015_LAYER_GRAPH
            for (auto& layer : layers_) layer->block.cuda_residual().abort_layer_capture();
#endif
            // HC may have failed before waiting on a submitted expert output.
            for (auto* expert : expert_projection_)
                expert->drain_device_token();
            for (auto& layer : layers_) {
                layer->block.cuda_residual().synchronize();
                layer->block.synchronize_gdn_device();
                if (layer->qsa)
                    layer->qsa->synchronize_device();
            }
            throw;
        }
        ++position_;
        failed_ = false;
        return output;
    }
#endif

#ifdef SM120_QWEN4_CUDA
    // The returned view is borrowed until the next mutation of the graph.
    Qwen4DeviceActivation last_resident_output() {
        if (!resident_residual_ || layers_.empty() || failed_ || !position_)
            throw std::logic_error("resident target output unavailable");
        return layers_.back()->block.cuda_residual().residual_device();
    }
#endif

    std::vector<float> step(uint64_t token) {
#ifdef SM120_QWEN4_CUDA
        if (resident_residual_)
            return step_resident(token);
#endif
        return step(token, [](auto, const auto&, const auto&, const auto&) {});
    }

    // Process a causal slice layer by layer and publish its cursor after all layers finish.
    std::vector<std::vector<float>> step_chunk(std::span<const uint64_t> tokens) {
#ifdef SM120_F024_TP2_OUTPUT
        if (f024_output_layer0_ && tokens.size() != 1)
            throw std::logic_error("F024 TP2 output is not integrated into grouped execution");
#endif
#if defined(SM120_QWEN4_CUDA) && defined(SM120_F024D_QSA_TP2)
        if (f024d_qsa_tp2_layers_ && tokens.size() != 1)
            throw std::logic_error("F024D QSA TP2 is not integrated into grouped execution");
#endif
        validate_cache_position();
        if (tokens.empty() || tokens.size() > max_chunk_tokens)
            throw std::invalid_argument("invalid Qwen4 prefill chunk size");
        if (tokens.size() > max_positions_ - position_)
            throw std::out_of_range("Qwen4 context limit reached");
#ifdef SM120_QWEN4_CUDA
        if (tokens.size() == 1 && resident_residual_)
            return {step(tokens.front())};
#endif
        std::vector<std::vector<float>> residuals;
#ifdef SM120_F019C_DEVICE_CHAIN
        Qwen4DeviceActivation resident_chunk{};
        Qwen4CudaHc* resident_owner = nullptr;
#endif
        residuals.reserve(tokens.size());
        {
            qwen4_profile::Scope phase("embedding");
            for (const auto token : tokens)
                residuals.push_back(layers_.front()->block.embed(token));
        }

        failed_ = true;
        for (size_t index = 0; index < layers_.size(); ++index) {
            qwen4_profile::at_layer(static_cast<int>(index));
            qwen4_profile::Scope layer_scope("layer");
            auto& layer = *layers_[index];
#ifdef SM120_F019B_RESIDENT_MOE
            const auto f019b_start = std::chrono::steady_clock::now();
#endif
#if defined(SM120_QWEN4_CUDA) && defined(SM120_F011_RESIDUAL_TRACE)
            const auto capture_chunk_residual = [&] {
                if (residual_trace_ && residual_trace_->position >= position_ &&
                    residual_trace_->position - position_ < tokens.size())
                    residual_trace_->layers.push_back(residuals[residual_trace_->position - position_]);
            };
#endif
            if (ple_ && index == ple_layer_) {
#ifdef SM120_F019C_DEVICE_CHAIN
                if (resident_owner) {
                    residuals = resident_owner->download_resident_batch(resident_chunk);
                    resident_owner = nullptr;
                }
#endif
                qwen4_profile::Scope phase("ple");
                for (size_t i = 0; i < tokens.size(); ++i) {
                    ple_->apply(tokens[i], residuals[i]);
#if defined(SM120_F019C_DEVICE_CHAIN) && defined(SM120_F019C_ALL_RESIDENT_MOE) && defined(SM120_F017_DEVICE_GDN) && defined(SM120_F016_GROUPED) && !defined(SM120_F016_NO_MOE)
                    if (prefix_capture_ && i < prefix_capture_->size())
                        for (auto state : ple_->transaction_state()) capture_prefix_host(i, state);
#endif
                }
            }
#ifdef SM120_QWEN4_CUDA
#if defined(SM120_F019B_RESIDENT_MOE) && defined(SM120_F017_DEVICE_GDN) && defined(SM120_F016_GROUPED) && !defined(SM120_F016_NO_MOE)
            if (
#ifdef SM120_F019C_ALL_RESIDENT_MOE
                (layer.block.uses_cuda_gdn_device() || (layer.qsa && layer.qsa->uses_cuda_device())) &&
#else
                index < 2 && layer.block.uses_cuda_gdn_device() &&
#endif
                resident_batch_layer0_ && tokens.size() > 1 && grouped_chunk_ && device_route_ &&
                expert_projection_[index % 2]->supports_device_batch()) {
                auto& hc = layer.block.cuda_residual();
                auto* expert = expert_projection_[index % 2];
                try {
                    hc.begin_ffn_batch(tokens.size());
                    for (size_t i=0; i<tokens.size(); ++i) {
#ifdef SM120_F019C_DEVICE_CHAIN
                        if (resident_owner) hc.load_resident_batch_row(resident_chunk, i);
                        else hc.upload_residual(residuals[i]);
#else
                        hc.upload_residual(residuals[i]);
#endif
                        const auto activation = hc.mix_device(false);
                        if (attention_tap_ && attention_tap_->wants(index))
                            attention_tap_->capture(position_ + i, index, activation);
                        if (layer.qsa) {
                            const auto attention = layer.qsa->forward_device(activation);
                            const auto consumed = hc.combine_device(attention);
                            layer.qsa->finish_device(consumed);
#if defined(SM120_F019C_DEVICE_CHAIN) && defined(SM120_F019C_ALL_RESIDENT_MOE)
                            if (prefix_capture_ && i < prefix_capture_->size()) {
                                const auto capture_start = std::chrono::steady_clock::now();
                                capture_prefix_host(i, layer.qsa->transaction_state());
                                prefix_capture_ms_ += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - capture_start).count();
                            }
#endif
                        } else {
                            const auto attention = layer.block.resident_gdn_device(activation
#ifdef SM120_F007_GDN_ALPHA_TRACE
                                                                                   , position_+i, index
#endif
                            );
                            const auto consumed = hc.combine_device(attention);
                            layer.block.finish_gdn_device(consumed);
#if defined(SM120_F019C_DEVICE_CHAIN) && defined(SM120_F019C_ALL_RESIDENT_MOE)
                            if (prefix_capture_ && i < prefix_capture_->size()) {
                                const auto capture_start = std::chrono::steady_clock::now();
                                capture_prefix_gdn(i, layer);
                                prefix_capture_ms_ += std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - capture_start).count();
                            }
#endif
                        }
                        hc.save_ffn_batch_row(i);
                    }
                    const auto output = expert->project_device_batch_output(index, *layer.router, *layer.shared,
                                                                              hc.ffn_batch_input(), tokens.size());
#ifdef SM120_F019C_DEVICE_CHAIN
                    resident_chunk = hc.finish_ffn_batch_device(output);
                    resident_owner = &hc;
#else
                    residuals = hc.finish_ffn_batch(output);
#endif
                    expert->wait_device_output(hc.residual_device());
                } catch (...) {
                    hc.synchronize();
                    layer.block.synchronize_gdn_device();
                    if (layer.qsa) layer.qsa->synchronize_device();
                    expert->drain_device_token();
                    throw;
                }
#ifdef SM120_F011_RESIDUAL_TRACE
#ifdef SM120_F019C_DEVICE_CHAIN
                if (residual_trace_ && resident_owner) {
                    residuals = resident_owner->download_resident_batch(resident_chunk);
                    resident_owner = nullptr;
                }
#endif
                capture_chunk_residual();
#endif
                if (index == 0) layer0_chunk_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-f019b_start).count();
                continue;
            }
#endif
#ifdef SM120_QWEN4_CUDA
            if (attention_tap_ && attention_tap_->wants(index))
                throw std::logic_error("Qwen4 multi-token taps require the resident grouped path");
#endif
#ifdef SM120_F019C_DEVICE_CHAIN
            if (resident_owner) {
                residuals = resident_owner->download_resident_batch(resident_chunk);
                resident_owner = nullptr;
            }
#endif
            if (layer.qsa && layer.qsa->uses_grouped_q8() && tokens.size() > 1) {
#ifdef SM120_F017_DEVICE_GDN
                auto traces = layer.qsa->uses_cuda_device()
                    ? layer.block.step_qsa_resident_chunk(residuals, [&](auto& hc) {
                        const auto activation = hc.mix_device(false);
                        const auto attention = layer.qsa->forward_device(activation);
                        const auto consumed = hc.combine_device(attention);
                        layer.qsa->finish_device(consumed);
                    })
                    : layer.block.step_qsa_chunk(residuals, [&](auto& input) {
                        qwen4_profile::Scope phase("qsa-projection-batch");
                        return layer.qsa->forward_chunk(input);
                    });
#else
                auto traces = layer.block.step_qsa_chunk(residuals, [&](auto& input) {
                    qwen4_profile::Scope phase("qsa-projection-batch");
                    return layer.qsa->forward_chunk(input);
                });
#endif
#ifdef SM120_F011_RESIDUAL_TRACE
                if (residual_trace_ && residual_trace_->position >= position_ &&
                    residual_trace_->position - position_ < tokens.size())
                    residual_trace_->attention.push_back(traces[residual_trace_->position - position_].attention_residual);
#endif
#if defined(SM120_F016_GROUPED) && !defined(SM120_F016_NO_MOE)
                if (grouped_chunk_) finish_layer_chunk(index, traces, residuals);
                else for (size_t i = 0; i < tokens.size(); ++i) finish_layer(index, traces[i], residuals[i]);
#else
                for (size_t i = 0; i < tokens.size(); ++i)
                    finish_layer(index, traces[i], residuals[i]);
#endif
#ifdef SM120_F011_RESIDUAL_TRACE
                capture_chunk_residual();
#endif
                continue;
            }
            if (layer.block.cuda_recurrence() && tokens.size() > 1) {
#ifdef SM120_F017_DEVICE_GDN
                auto traces = [&] {
                    if (layer.block.uses_cuda_gdn_device())
                        return layer.block.step_gdn_resident_chunk(residuals, position_, index);
                    layer.block.download_convolution_state();
                    auto result = layer.block.step_gdn_chunk(residuals, position_, index);
                    layer.block.upload_convolution_state();
                    return result;
                }();
#else
                layer.block.download_convolution_state();
                auto traces = layer.block.step_gdn_chunk(residuals, position_, index);
                layer.block.upload_convolution_state();
#endif
#ifdef SM120_F011_RESIDUAL_TRACE
                if (residual_trace_ && residual_trace_->position >= position_ &&
                    residual_trace_->position - position_ < tokens.size())
                    residual_trace_->attention.push_back(traces[residual_trace_->position - position_].attention_residual);
#endif
#if defined(SM120_F016_GROUPED) && !defined(SM120_F016_NO_MOE)
                if (grouped_chunk_) finish_layer_chunk(index, traces, residuals);
                else for (size_t i = 0; i < tokens.size(); ++i) finish_layer(index, traces[i], residuals[i]);
#else
                for (size_t i = 0; i < tokens.size(); ++i)
                    finish_layer(index, traces[i], residuals[i]);
#endif
#ifdef SM120_F011_RESIDUAL_TRACE
                capture_chunk_residual();
#endif
#ifdef SM120_F019B_RESIDENT_MOE
                if (index == 0) layer0_chunk_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-f019b_start).count();
#endif
                continue;
            }
#endif
            for (auto& residual : residuals) {
                auto trace = layer.block.step_residual(std::move(residual), [&layer](auto input) {
                    qwen4_profile::Scope phase("qsa");
                    return layer.qsa->forward(input);
                });
                finish_layer(index, trace, residual);
            }
#if defined(SM120_QWEN4_CUDA) && defined(SM120_F011_RESIDUAL_TRACE)
            capture_chunk_residual();
#endif
        }
#ifdef SM120_F019C_DEVICE_CHAIN
        if (resident_owner) {
            if (final_batch_consumer_) {
                (*final_batch_consumer_)(resident_chunk);
                final_batch_consumed_ = true;
            } else residuals = resident_owner->download_resident_batch(resident_chunk);
        }
#endif
        qwen4_profile::at_layer(-1);
        position_ += tokens.size();
        failed_ = false;
        return residuals;
    }
};

} // namespace sm120
