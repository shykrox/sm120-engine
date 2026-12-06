#pragma once

#include "qwen4_block.hpp"
#include "../profiling/qwen4_profile.hpp"
#include "../moe/qwen4_experts.hpp"

#include <memory>

namespace sm120 {

template<class Ple, class Qsa>
class Qwen4Graph {
    struct Layer {
        Qwen4Block block;
        Qwen4Experts experts;
        std::unique_ptr<Qsa> qsa;
        std::unique_ptr<Qwen4SharedFfn> shared;

        Layer(Qwen4Weights& pack, size_t index, int dense_device, bool gpu_shared)
            : block(pack, index, dense_device), experts(pack, index) {
            if (!block.is_gdn())
                qsa = std::make_unique<Qsa>(pack, index, dense_device);
#ifdef SM120_QWEN4_CUDA
            if (gpu_shared)
                shared = std::make_unique<Qwen4CudaShared>(pack, index, static_cast<int>(index % 2));
#else
            if (gpu_shared)
                throw std::invalid_argument("this executable has no CUDA shared expert");
#endif
        }
    };

    std::vector<std::unique_ptr<Layer>> layers_;
    std::unique_ptr<Ple> ple_;
    std::array<Qwen4Nvfp4Projection*, 2> expert_projection_;
    size_t ple_layer_ = 0;
    size_t position_ = 0;
    bool failed_ = false;
    size_t max_positions_ = 0;
    size_t total_layers_ = 0;

public:
    Qwen4Graph(Qwen4Weights& pack, size_t depth, Qwen4Nvfp4Projection* expert_projection = nullptr,
               Qwen4Nvfp4Projection* peer_projection = nullptr, bool gpu_dense = false, bool gpu_shared = false)
        : expert_projection_{expert_projection, peer_projection ? peer_projection : expert_projection} {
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
                ple_ = std::make_unique<Ple>(pack);
        }
        layers_.reserve(depth);
        for (size_t layer = 0; layer < depth; ++layer)
            layers_.push_back(std::make_unique<Layer>(pack, layer, gpu_dense ? int(layer % 2) : -1, gpu_shared));
    }

#ifdef SM120_QWEN4_CUDA
    void use_cuda_hc_tp2() {
        for (size_t i = 0; i < layers_.size(); ++i)
            layers_[i]->block.use_cuda_hc(static_cast<int>(i % 2));
    }

    void use_cuda_qsa_tp2(size_t capacity) {
        size_t ordinal = 0;
        for (auto& layer : layers_)
            if (layer->qsa)
                layer->qsa->use_cuda_cache(static_cast<int>(ordinal++ % 2), capacity);
    }

    void use_cuda_recurrence_tp2() {
        if (position_ || failed_)
            throw std::logic_error("CUDA GDN placement must precede inference");
        int device = 0;
        for (auto& layer : layers_) {
            if (layer->block.is_gdn()) {
                layer->block.use_cuda_recurrence(device);
                device ^= 1;
            }
        }
    }
#endif

    bool complete() const noexcept { return layers_.size() == total_layers_; }
    size_t position() const noexcept { return position_; }
    size_t max_positions() const noexcept { return max_positions_; }

    size_t size() const noexcept { return position_; }

    void validate_cache_position() const {
        if (failed_)
            throw std::runtime_error("Qwen4 graph needs rollback after an incomplete step");
        for (const auto& layer : layers_)
            if (layer->qsa && layer->qsa->size() != position_)
                throw std::logic_error("Qwen4 QSA cache position differs from graph cursor");
    }

    // StateTransaction restores the mutable byte spans before truncating KV.
    void truncate(size_t prefix) {
        if (prefix > position_)
            throw std::out_of_range("Qwen4 graph cannot extend by truncation");
        for (auto& layer : layers_)
            if (layer->qsa)
                layer->qsa->truncate(prefix);
        position_ = prefix;
        failed_ = false;
    }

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
            if (ple_ && index == ple_layer_) {
                qwen4_profile::Scope phase("ple");
                ple_->apply(token, residual);
            }
            auto trace = layer.block.step_residual(std::move(residual), [&layer](auto input) {
                qwen4_profile::Scope phase("qsa");
                return layer.qsa->forward(input);
            });
            auto moe = [&] {
                qwen4_profile::Scope phase("moe");
                return layer.experts.forward(trace.ffn_input, expert_projection_[index % expert_projection_.size()],
                                             layer.shared.get());
            }();
            residual = std::move(trace.attention_residual);
            {
                qwen4_profile::Scope phase("residual");
                layer.block.combine(residual, trace.ffn_inject, moe.output);
            }
            observe(index, trace, moe, residual);
        }
        qwen4_profile::at_layer(-1);
        ++position_;
        failed_ = false;
        return residual;
    }

    std::vector<float> step(uint64_t token) {
        return step(token, [](auto, const auto&, const auto&, const auto&) {});
    }
};

} // namespace sm120
