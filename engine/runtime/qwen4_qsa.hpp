#pragma once

#include "qwen4_dense.hpp"
#include "qwen4_qsa_trace.hpp"

#include <charconv>
#include <numeric>

#ifdef SM120_QWEN4_CUDA
#include "../backends/qwen4_qsa_cuda.hpp"
#ifdef SM120_F024D_QSA_TP2
#include "../backends/qwen4_qsa_layer_tp2.hpp"
#endif
#endif

namespace sm120 {

// Single-sequence, text-only reference for the unquantized QSA cache profile.
class Qwen4Qsa {
    struct KvEntry {
        std::vector<float> key, value;
    };

    Qwen4Weights& pack_;
    size_t layer_ = 0;
    bool mtp_ = false;
    size_t hidden_, max_positions_, heads_, kv_heads_, head_dim_, index_heads_, index_dim_;
    size_t block_size_, block_budget_;
    float epsilon_;
    std::vector<float> inverse_frequency_;
    bool grouped_q8_ = false;
    Qwen4DenseMatrix query_, key_, gate_, value_, output_, index_query_, index_key_;
    std::vector<float> query_norm_, key_norm_, index_query_norm_, index_key_norm_;
    std::vector<KvEntry> cache_;
    std::vector<std::vector<float>> pooled_keys_;
    std::vector<float> pending_index_sum_;
#ifdef SM120_QWEN4_CUDA
    std::unique_ptr<Qwen4CudaQsaProjections> projections_tp2_;
    std::unique_ptr<Qwen4CudaQsaCache> cuda_cache_;
#ifdef SM120_F024D_QSA_TP2
    std::unique_ptr<Qwen4CudaQsaLayerTp2> full_qsa_tp2_;
#endif
    int cuda_device_ = -1;
    size_t cuda_position_ = 0;
    bool resident_ = false, pending_index_host_current_ = true;
    bool device_selection_current_ = false;

    void refresh_pending_index_sum() {
        if (resident_ && !pending_index_host_current_) {
#ifdef SM120_F024D_QSA_TP2
            if (full_qsa_tp2_)
                full_qsa_tp2_->read_pending_sum(cuda_position_, pending_index_sum_);
            else
#endif
                cuda_cache_->read_pending_sum(cuda_position_, pending_index_sum_);
            pending_index_host_current_ = true;
        }
    }
#endif

    static size_t dimension(const detail::Json& config, const char* name, size_t limit) {
        const size_t value = config.at(name).integer();
        if (!value || value > limit)
            throw std::runtime_error(std::string("unsupported Qwen4 QSA geometry: ") + name);
        return value;
    }

    static float positive_number(const detail::Json& config, const char* name) {
        const auto& node = config.at(name);
        float value = 0;
        const auto* end = node.text.data() + node.text.size();
        const auto [parsed, error] = std::from_chars(node.text.data(), end, value);
        if (node.type != detail::Json::number || error != std::errc{} || parsed != end ||
            !std::isfinite(value) || value <= 0)
            throw std::runtime_error(std::string("invalid Qwen4 QSA parameter: ") + name);
        return value;
    }

    static float bf16(float x) {
        const uint32_t bits = std::bit_cast<uint32_t>(x);
        const float rounded = std::bit_cast<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
        if (!std::isfinite(rounded))
            throw std::runtime_error("non-finite Qwen4 QSA activation");
        return rounded;
    }

    // Return the IEEE binary16 rounding as a float, including gradual underflow.
    static float fp16(float x) {
        constexpr float min_normal = 0x1p-14f;
        const float magnitude = std::abs(x);
        if (magnitude < min_normal) {
            const float units = magnitude * 0x1p24f;
            const auto lower = static_cast<unsigned>(units);
            const float rest = units - lower;
            const unsigned rounded = lower + (rest > 0.5f || (rest == 0.5f && (lower & 1u)));
            return std::copysign(rounded * 0x1p-24f, x);
        }
        if (!std::isfinite(x) || magnitude >= 65520.0f)
            throw std::runtime_error("Qwen4 QSA activation outside FP16 range");
        const uint32_t bits = std::bit_cast<uint32_t>(x);
        return std::bit_cast<float>((bits + 0xfffu + ((bits >> 13) & 1u)) & 0xffffe000u);
    }

    static float dot(std::span<const float> a, std::span<const float> b) {
        return std::inner_product(a.begin(), a.end(), b.begin(), 0.0f);
    }

    static std::vector<float> rotary_frequencies(const detail::Json& rope, size_t head_dim,
                                                  size_t index_dim) {
        const float factor = positive_number(rope, "partial_rotary_factor");
        if (factor > 1 || index_dim < head_dim * factor)
            throw std::runtime_error("unsupported Qwen4 QSA rotary width");
        const auto width = static_cast<size_t>(head_dim * factor);
        if (!width || width % 2)
            throw std::runtime_error("unsupported Qwen4 QSA rotary width");
        if (const auto type = rope.fields.find("rope_type");
            type != rope.fields.end() && type->second.str() != "default")
            throw std::runtime_error("unsupported Qwen4 QSA rotary type");
        const auto& sections = rope.at("mrope_section");
        if (sections.type != detail::Json::array || sections.list.size() != 3)
            throw std::runtime_error("invalid Qwen4 QSA rotary sections");
        size_t pairs = 0;
        for (const auto& section : sections.list) {
            const size_t count = section.integer();
            if (count > width / 2 - pairs)
                throw std::runtime_error("invalid Qwen4 QSA rotary sections");
            pairs += count;
        }
        if (pairs != width / 2)
            throw std::runtime_error("invalid Qwen4 QSA rotary sections");
        const float theta = positive_number(rope, "rope_theta");
        std::vector<float> frequencies(pairs);
        for (size_t i = 0; i < pairs; ++i)
            frequencies[i] = 1.0f / std::pow(theta, static_cast<float>(i) / pairs);
        return frequencies;
    }

    void normalize(std::span<float> x, std::span<const float> weight) const {
        const float inv = 1.0f / std::sqrt(dot(x, x) / x.size() + epsilon_);
        for (size_t i = 0; i < x.size(); ++i)
            x[i] *= inv * (1.0f + weight[i]);
    }

    // All three M-RoPE axes have this position for a text token.
    void rotate(std::span<float> x, size_t position) const {
        const size_t half = inverse_frequency_.size();
        for (size_t i = 0; i < half; ++i) {
            const float angle = static_cast<float>(position) * inverse_frequency_[i];
            const float cosine = std::cos(angle), sine = std::sin(angle);
            const float a = x[i], b = x[i + half];
            x[i] = a * cosine - b * sine;
            x[i + half] = b * cosine + a * sine;
        }
    }

    void prepare_attention(std::span<float> x, std::span<const float> weight, size_t position) const {
        for (size_t offset = 0; offset < x.size(); offset += head_dim_) {
            auto head = x.subspan(offset, head_dim_);
            normalize(head, weight);
            for (float& v : head) v = bf16(v);
            rotate(head, position);
            for (float& v : head) v = bf16(v);
        }
    }

    std::vector<size_t> select(std::span<const float> index_query, std::span<const float> new_pool,
                               size_t visible, Qwen4QsaTrace* trace) const {
        const size_t complete = visible / block_size_;
        if (complete <= block_budget_) {
            std::vector<size_t> selected(visible);
            std::iota(selected.begin(), selected.end(), size_t{0});
            return selected;
        }

        std::vector<float> scores(complete);
        for (size_t b = 0; b < complete; ++b) {
            const auto key = b < pooled_keys_.size() ? std::span<const float>(pooled_keys_[b]) : new_pool;
            for (size_t head = 0; head < index_heads_; ++head) {
                const float score = dot(index_query.subspan(head * index_dim_, index_dim_), key);
                scores[b] += std::max(0.0f, score);
            }
            scores[b] /= std::sqrt(static_cast<float>(index_dim_));
        }
        std::vector<size_t> blocks(complete);
        std::iota(blocks.begin(), blocks.end(), size_t{0});
        const auto middle = blocks.begin() + block_budget_;
        std::nth_element(blocks.begin(), middle, blocks.end(), [&](size_t a, size_t b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
        std::sort(blocks.begin(), middle);
        std::vector<size_t> selected;
        selected.reserve(block_budget_ * block_size_ + visible % block_size_);
        for (auto block = blocks.begin(); block != middle; ++block)
            for (size_t i = 0; i < block_size_; ++i)
                selected.push_back(*block * block_size_ + i);
        for (size_t i = complete * block_size_; i < visible; ++i)
            selected.push_back(i);
        if (trace) trace->block_scores = std::move(scores);
        return selected;
    }

    size_t attention_split_width() const {
        constexpr size_t key_alignment = 16;
        constexpr size_t min_split_keys = 2 * key_alignment;
        constexpr size_t split_target = 256;
        const size_t max_selected = block_budget_ * block_size_ + block_size_ - 1;
        const size_t splits = std::min((split_target + kv_heads_ - 1) / kv_heads_,
                                       (max_selected + min_split_keys - 1) / min_split_keys);
        const size_t tiles = (max_selected + key_alignment - 1) / key_alignment;
        return (tiles + splits - 1) / splits * key_alignment;
    }

    std::vector<float> attend(std::span<const float> query, const KvEntry& current,
                              std::span<const size_t> selected) const {
        constexpr size_t tile_width = 32;
        const size_t split_width = attention_split_width();
        const size_t group_width = heads_ / kv_heads_;
        const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));
        std::vector<float> output(query.size());
        std::vector<float> logits(selected.size()), partial(head_dim_);
        const auto entry = [&](size_t i) -> const KvEntry& {
            return i == cache_.size() ? current : cache_[i];
        };
        for (size_t head = 0; head < heads_; ++head) {
            const size_t kv_offset = head / group_width * head_dim_;
            const auto q = query.subspan(head * head_dim_, head_dim_);
            auto out = std::span(output).subspan(head * head_dim_, head_dim_);
            for (size_t j = 0; j < selected.size(); ++j) {
                const auto k = std::span(entry(selected[j]).key).subspan(kv_offset, head_dim_);
                logits[j] = dot(q, k) * scale;
            }
            const float maximum = *std::max_element(logits.begin(), logits.end());
            float denominator = 0;
            for (size_t split = 0; split < selected.size(); split += split_width) {
                const size_t split_end = std::min(selected.size(), split + split_width);
                float split_max = -std::numeric_limits<float>::infinity(), split_sum = 0;
                std::fill(partial.begin(), partial.end(), 0);
                for (size_t tile = split; tile < split_end; tile += tile_width) {
                    const size_t end = std::min(split_end, tile + tile_width);
                    const float tile_max = *std::max_element(logits.begin() + tile, logits.begin() + end);
                    const float new_max = std::max(split_max, tile_max);
                    const float rescale = std::exp(split_max - new_max);
                    split_sum *= rescale;
                    for (float& v : partial) v *= rescale;
                    for (size_t j = tile; j < end; ++j) {
                        const float exp_score = std::exp(logits[j] - new_max);
                        split_sum += exp_score;
                        const float p = fp16(exp_score);
                        const auto v = std::span(entry(selected[j]).value).subspan(kv_offset, head_dim_);
                        for (size_t d = 0; d < head_dim_; ++d)
                            partial[d] += p * v[d];
                    }
                    split_max = new_max;
                }
                const float rescale = std::exp(split_max - maximum);
                denominator += rescale * split_sum;
                for (size_t d = 0; d < head_dim_; ++d)
                    out[d] += rescale * partial[d];
            }
            for (float& v : out) v = bf16(v / denominator);
        }
        return output;
    }

    std::vector<std::vector<float>> project_input(std::span<const float> input, size_t tokens,
                                                   bool need_index_query) const {
#ifdef SM120_QWEN4_CUDA
        if (projections_tp2_)
            return projections_tp2_->forward(input, tokens, need_index_query);
#endif
        const std::array weights{&query_, &key_, &value_, &gate_, &index_key_, &index_query_};
        return Qwen4DenseMatrix::forward_group(
            std::span(weights).first(need_index_query ? weights.size() : weights.size() - 1), input, tokens);
    }

    std::vector<float> advance(std::span<const float> mixed_input, Qwen4QsaTrace* trace,
                               std::vector<std::vector<float>> projections = {}) {
#if defined(SM120_QWEN4_CUDA) && defined(SM120_F024D_QSA_TP2)
        if (full_qsa_tp2_)
            throw std::logic_error("F024D QSA TP2 requires resident device execution");
#endif
#ifdef SM120_QWEN4_CUDA
        device_selection_current_ = false;
#endif
        const size_t position = size();
        if (mixed_input.size() != hidden_ || position >= max_positions_)
            throw std::runtime_error("invalid Qwen4 QSA input width or context length");
        if (!std::all_of(mixed_input.begin(), mixed_input.end(), [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("non-finite Qwen4 QSA input");
        const size_t visible = position + 1;
        const bool need_index_query = trace || visible / block_size_ > block_budget_;
        std::vector<float> query, gate, index_key, index_query;
        KvEntry current;
        if (projections.empty() && grouped_q8_)
            projections = project_input(mixed_input, 1, need_index_query);
        if (!projections.empty()) {
            query = std::move(projections[0]);
            current = {std::move(projections[1]), std::move(projections[2])};
            gate = std::move(projections[3]);
            index_key = std::move(projections[4]);
            if (need_index_query)
                index_query = std::move(projections.back());
        } else {
            query = query_.forward(mixed_input);
            current = {key_.forward(mixed_input), value_.forward(mixed_input)};
            gate = gate_.forward(mixed_input);
            index_key = index_key_.forward(mixed_input);
            if (need_index_query)
                index_query = index_query_.forward(mixed_input);
        }
        prepare_attention(query, query_norm_, position);
        prepare_attention(current.key, key_norm_, position);
        for (float& v : current.value) v = fp16(v);

#ifdef SM120_QWEN4_CUDA
        refresh_pending_index_sum();
#endif
        auto index_sum = pending_index_sum_;
        for (size_t i = 0; i < index_dim_; ++i)
            index_sum[i] += index_key[i];
        std::vector<float> pooled;
        if (visible % block_size_ == 0) {
            pooled = index_sum;
            for (float& v : pooled) v = bf16(v / block_size_);
            normalize(pooled, index_key_norm_);
            rotate(pooled, visible - block_size_);
            for (float& v : pooled) v = fp16(bf16(v));
            std::fill(index_sum.begin(), index_sum.end(), 0);
        }

        if (need_index_query) {
            for (size_t head = 0; head < index_heads_; ++head) {
                auto row = std::span(index_query).subspan(head * index_dim_, index_dim_);
                normalize(row, index_query_norm_);
                rotate(row, position);
                for (float& v : row) v = fp16(v);
            }
        }
        std::vector<size_t> selected;
        std::vector<float> attended;
#ifdef SM120_QWEN4_CUDA
        if (cuda_cache_) {
            attended = cuda_cache_->attend(position, query, current.key, current.value, index_query, pooled,
                                           trace ? &selected : nullptr, trace ? &trace->block_scores : nullptr,
                                           resident_ ? std::span<const float>(index_key) : std::span<const float>{});
        } else
#endif
        {
            selected = select(index_query, pooled, visible, trace);
            attended = attend(query, current, selected);
        }
        auto gated = attended;
        for (size_t i = 0; i < gated.size(); ++i)
            gated[i] = bf16(gated[i] / (1.0f + std::exp(-gate[i])));
        auto output = output_.forward(gated);

        if (trace) {
            trace->position = position;
            trace->query = std::move(query);
            trace->key = current.key;
            trace->value = current.value;
            trace->index_query = std::move(index_query);
            trace->index_key = index_key;
            trace->pooled_key = pooled;
            trace->selected = selected;
            trace->attended = attended;
            trace->gated = std::move(gated);
#ifdef SM120_F007_QSA_TRACE
            trace->gate = std::move(gate);
#endif
        }

        // Publish the K/V and index state only after the output succeeds.
#ifdef SM120_QWEN4_CUDA
        if (cuda_cache_) {
            ++cuda_position_;
        } else
#endif
        {
            if (!pooled.empty() && pooled_keys_.size() == pooled_keys_.capacity())
                pooled_keys_.reserve(pooled_keys_.size() * 2 + 1);
            cache_.push_back(std::move(current));
            if (!pooled.empty()) pooled_keys_.push_back(std::move(pooled));
        }
        std::ranges::copy(index_sum, pending_index_sum_.begin());
        return output;
    }

public:
    Qwen4Qsa(Qwen4Weights& pack, size_t layer, int dense_device = -1, bool projections_tp2 = false, bool mtp = false)
        : pack_(pack), layer_(layer), mtp_(mtp), hidden_(pack.hidden_size()) {
        if (projections_tp2 && dense_device < 0)
            throw std::invalid_argument("QSA TP2 requires CUDA dense weights");
#ifndef SM120_QWEN4_CUDA
        if (projections_tp2)
            throw std::invalid_argument("this executable has no CUDA QSA TP2 backend");
#endif
        const auto& config = pack.configuration();
        const auto& layers = config.at("layer_types");
        if (layers.type != detail::Json::array || layer >= layers.list.size() ||
            (!mtp && layers.list[layer].str() != "full_attention") || config.at("output_gate_type").str() != "sigmoid")
            throw std::runtime_error("unsupported Qwen4 QSA layer");
        max_positions_ = dimension(config, "max_position_embeddings", 1U << 24);
        heads_ = dimension(config, "num_attention_heads", 64);
        kv_heads_ = dimension(config, "num_key_value_heads", 64);
        head_dim_ = dimension(config, "head_dim", 256);
        index_heads_ = dimension(config, "indexer_n_heads", 16);
        index_dim_ = dimension(config, "indexer_head_dim", 256);
        block_size_ = dimension(config, "indexer_compress_ratio", 4);
        const size_t budget = dimension(config, "indexer_budget", 1U << 24);
        if (heads_ % kv_heads_ || config.at("indexer_kv_heads").integer() != 1 ||
            block_size_ != 4 || budget % block_size_)
            throw std::runtime_error("unsupported Qwen4 QSA geometry");
        block_budget_ = budget / block_size_;
        epsilon_ = positive_number(config, "rms_norm_eps");
        inverse_frequency_ = rotary_frequencies(config.at("rope_parameters"), head_dim_, index_dim_);

        if (mtp && projections_tp2) throw std::invalid_argument("MTP QSA TP2 is not implemented");
        const std::string base = mtp ? "mtp/layers/0/attention/" : "text/layers/" + std::to_string(layer) + "/attention/";
        const size_t query_width = heads_ * head_dim_, kv_width = kv_heads_ * head_dim_;
#ifdef SM120_QWEN4_CUDA
        if (projections_tp2) {
            projections_tp2_ = std::make_unique<Qwen4CudaQsaProjections>(
                pack, layer, dense_device, hidden_, heads_, head_dim_, kv_width, index_heads_, index_dim_);
            grouped_q8_ = true;
        } else
#endif
        {
            query_ = Qwen4DenseMatrix(pack, base + "query", query_width, hidden_, dense_device);
            key_ = Qwen4DenseMatrix(pack, base + "key", kv_width, hidden_, dense_device);
            gate_ = Qwen4DenseMatrix(pack, base + "gate", query_width, hidden_, dense_device);
            value_ = Qwen4DenseMatrix(pack, base + "value", kv_width, hidden_, dense_device);
            index_query_ = Qwen4DenseMatrix(pack, base + "indexer_query", index_heads_ * index_dim_, hidden_, dense_device);
            index_key_ = Qwen4DenseMatrix(pack, base + "indexer_key", index_dim_, hidden_, dense_device);
        }
        output_ = Qwen4DenseMatrix(pack, base + "output", hidden_, query_width, dense_device);
        query_norm_ = pack.dense(base + "query_norm", std::array{head_dim_}, "bf16");
        key_norm_ = pack.dense(base + "key_norm", std::array{head_dim_}, "bf16");
        index_query_norm_ = pack.dense(base + "indexer_query_norm", std::array{index_dim_}, "bf16");
        index_key_norm_ = pack.dense(base + "indexer_key_norm", std::array{index_dim_}, "bf16");
        pending_index_sum_.resize(index_dim_);
    }

#ifdef SM120_QWEN4_CUDA
    size_t layer_index() const noexcept { return layer_; }
    int cuda_device() const noexcept { return cuda_device_; }

    void use_cuda_cache(int device, size_t capacity, bool resident = false) {
        if (size() || cuda_cache_
#ifdef SM120_F024D_QSA_TP2
            || full_qsa_tp2_
#endif
        )
            throw std::logic_error("CUDA QSA placement must precede inference");
        if (!capacity || capacity > max_positions_)
            throw std::invalid_argument("invalid CUDA QSA cache capacity");
        if (projections_tp2_ && (!resident || device != projections_tp2_->device()))
            throw std::invalid_argument("QSA TP2 requires a resident cache on the projection owner");
        const Qwen4CudaQsaCache::Shape shape{capacity, heads_, kv_heads_, head_dim_, index_heads_,
                                            index_dim_, block_size_, block_budget_, attention_split_width()};
        auto cache = std::make_unique<Qwen4CudaQsaCache>(device, shape);
        if (resident)
            cache->prepare_device(epsilon_, inverse_frequency_, query_norm_, key_norm_,
                                  index_query_norm_, index_key_norm_);
        cuda_cache_ = std::move(cache);
        cuda_device_ = device;
        resident_ = resident;
        max_positions_ = capacity;
    }

#ifdef SM120_F024D_QSA_TP2
    Qwen4CudaQsaLayerTp2* full_qsa_tp2() const noexcept { return full_qsa_tp2_.get(); }

    Qwen4CudaQsaCache::Shape cuda_shape() const {
        return {max_positions_, heads_, kv_heads_, head_dim_, index_heads_,
                index_dim_, block_size_, block_budget_, attention_split_width()};
    }

    std::shared_ptr<Qwen4CudaQsaTp2Workspace> make_qsa_tp2_workspace() const {
        if (!resident_ || !cuda_cache_)
            throw std::logic_error("QSA TP2 workspace requires a resident CUDA QSA cache");
        return std::make_shared<Qwen4CudaQsaTp2Workspace>(hidden_, cuda_shape());
    }

    std::unique_ptr<Qwen4CudaQsaLayerTp2> build_cuda_full_qsa_tp2(
        std::shared_ptr<Qwen4CudaQsaTp2Workspace> workspace = nullptr) {
        if (mtp_ || size() || !resident_ || !cuda_cache_ || projections_tp2_ || full_qsa_tp2_ ||
            (cuda_device_ != 0 && cuda_device_ != 1))
            throw std::logic_error("F024D requires an untouched resident single-GPU CUDA QSA layer on GPU0 or GPU1");
        return std::make_unique<Qwen4CudaQsaLayerTp2>(
            pack_, layer_, cuda_device_, hidden_, cuda_shape(), epsilon_, inverse_frequency_,
            query_norm_, key_norm_, index_query_norm_, index_key_norm_, std::move(workspace));
    }

    void commit_cuda_full_qsa_tp2(std::unique_ptr<Qwen4CudaQsaLayerTp2> next) noexcept {
        synchronize_device();
        query_ = Qwen4DenseMatrix{};
        key_ = Qwen4DenseMatrix{};
        value_ = Qwen4DenseMatrix{};
        gate_ = Qwen4DenseMatrix{};
        index_query_ = Qwen4DenseMatrix{};
        index_key_ = Qwen4DenseMatrix{};
        output_ = Qwen4DenseMatrix{};
        cuda_cache_.reset();
        full_qsa_tp2_ = std::move(next);
    }

    void use_cuda_full_qsa_tp2(std::shared_ptr<Qwen4CudaQsaTp2Workspace> workspace = nullptr) {
        auto next = build_cuda_full_qsa_tp2(std::move(workspace));
        commit_cuda_full_qsa_tp2(std::move(next));
    }
#endif

    bool uses_cuda_device() const noexcept { return resident_; }

    Qwen4DeviceActivation forward_device(Qwen4DeviceActivation input
#ifdef SM120_F007_QSA_TRACE
                                         , bool capture = false
#endif
    ) {
        device_selection_current_ = false;
        const size_t position = size();
        if (!resident_ || position >= max_positions_)
            throw std::logic_error("invalid resident Qwen4 QSA position or placement");
#ifdef SM120_F024D_QSA_TP2
        if (full_qsa_tp2_) {
#ifdef SM120_F007_QSA_TRACE
            if (capture)
                throw std::logic_error("QSA trace capture is not supported with F024D QSA TP2");
#endif
            try {
                const auto output = full_qsa_tp2_->step(position, input);
                ++cuda_position_;
                pending_index_host_current_ = false;
                device_selection_current_ = true;
                return output;
            } catch (...) {
                full_qsa_tp2_->synchronize();
                throw;
            }
        }
#endif
        const std::array weights{&query_, &key_, &value_, &gate_, &index_key_, &index_query_};
        const bool sparse = (position + 1) / block_size_ > block_budget_;
        try {
            const auto projections = projections_tp2_
                ? projections_tp2_->project_device(input, sparse)
                : Qwen4DenseMatrix::project_device_group(
                    std::span(weights).first(sparse ? weights.size() : weights.size() - 1), input);
            const auto gated = cuda_cache_->attend_device(position, projections
#ifdef SM120_F007_QSA_TRACE
                                                          , capture
#endif
            );
            if (projections_tp2_)
                projections_tp2_->wait_for_consumer(gated);
            else
                query_.wait_device_consumer(gated);
            const std::array output_weights{&output_};
            const auto output = Qwen4DenseMatrix::project_device_group(output_weights, gated).front();
            cuda_cache_->wait_for_consumer(output);
            ++cuda_position_;
            pending_index_host_current_ = false;
            device_selection_current_ = true;
            return output;
        } catch (...) {
            synchronize_device();
            throw;
        }
    }

    void finish_device(Qwen4DeviceActivation consumer) {
        try {
#ifdef SM120_F024D_QSA_TP2
            if (full_qsa_tp2_) {
                full_qsa_tp2_->wait_for_consumer(consumer);
                return;
            }
#endif
            output_.wait_device_consumer(consumer);
        } catch (...) {
            device_selection_current_ = false;
            throw;
        }
    }

    // Read-only, layer-major qualification path. Projections and final output
    // use the same Q8 implementations as the resident sequential path.
    std::pair<std::vector<std::vector<float>>, Qwen4CudaQsaCache::TreeHostResult> forward_tree(std::span<const int> parents,
                                                  std::span<const std::vector<float>> inputs) {
        if (!resident_ || !cuda_cache_ || projections_tp2_ || inputs.empty() || inputs.size() != parents.size())
            throw std::invalid_argument("invalid resident QSA tree input");
        std::vector<size_t> positions(inputs.size(), size());
        std::vector<float> flat;
        flat.reserve(inputs.size() * hidden_);
        for (size_t i = 0; i < inputs.size(); ++i) {
            if (inputs[i].size() != hidden_ || (i == 0 ? parents[i] != -1 :
                parents[i] < 0 || static_cast<size_t>(parents[i]) >= i))
                throw std::invalid_argument("invalid resident QSA tree row or parent");
            if (i) positions[i] = positions[parents[i]] + 1;
            flat.insert(flat.end(), inputs[i].begin(), inputs[i].end());
        }
        const bool sparse = (*std::max_element(positions.begin(), positions.end()) + 1) / block_size_ > block_budget_;
        Qwen4CudaQsaCache::TreeHostResult result;
        if (std::getenv("SM120_F023D9B_HOST_QSA")) {
            auto projections = project_input(flat, inputs.size(), sparse);
            result = cuda_cache_->tree_forward_host(size(), parents, positions, projections);
        } else {
            const std::array weights{&query_, &key_, &value_, &gate_, &index_key_, &index_query_};
            const auto used = std::span(weights).first(sparse ? weights.size() : weights.size() - 1);
            try {
                auto projections = Qwen4DenseMatrix::project_host_batch_device(used, flat, inputs.size());
                if (std::getenv("SM120_F023D9B4_OWNED")) {
                    result.owned = cuda_cache_->tree_forward_owned(size(), parents, positions, projections);
                    const std::array out_weights{&output_};
                    const auto output = Qwen4DenseMatrix::project_device_batch(out_weights, result.owned.gated(), inputs.size());
#ifdef SM120_F023D9B5_INJECT
                    if (std::getenv("SM120_F023D9B5_INJECT_Q8_FAILURE")) {
                        unsetenv("SM120_F023D9B5_INJECT_Q8_FAILURE");
                        throw std::runtime_error("injected QSA Q8 consumer failure");
                    }
#endif
                    if (output.size() != 1) throw std::runtime_error("invalid owned QSA output view");
                    result.owned.finish_gated(output.front());
                    auto rows = Qwen4CudaDense::read_device_group(output);
                    if (rows.size() != 1 || rows[0].size() != inputs.size() * hidden_)
                        throw std::runtime_error("invalid owned QSA projection");
                    std::vector<std::vector<float>> outputs;
                    for (size_t i = 0; i < inputs.size(); ++i)
                        outputs.emplace_back(rows[0].begin() + i * hidden_, rows[0].begin() + (i + 1) * hidden_);
                    return {std::move(outputs), std::move(result)};
                }
                result = cuda_cache_->tree_forward_device(size(), parents, positions, projections);
            } catch (...) {
                try {
                    output_.synchronize_device_checked();
                    result.owned.cancel_gated_after_sync();
                } catch (...) {
                    query_.synchronize_device();
                    cuda_cache_->synchronize();
                    throw std::runtime_error("QSA output consumer could not be drained; suffix remains unavailable");
                }
                query_.synchronize_device();
                cuda_cache_->synchronize();
                throw;
            }
        }
        const size_t width = heads_ * head_dim_;
        std::vector<std::vector<float>> outputs;
        outputs.reserve(inputs.size());
        if (std::getenv("SM120_F023D9B_HOST_QSA")) {
            for (size_t i = 0; i < inputs.size(); ++i)
                outputs.push_back(output_.forward(std::span(result.gated).subspan(i * width, width)));
        } else {
            const std::array weights{&output_};
            auto grouped = Qwen4DenseMatrix::forward_group(weights, result.gated, inputs.size());
            if (grouped.size() != 1 || grouped[0].size() != inputs.size() * hidden_)
                throw std::runtime_error("invalid QSA tree output projection");
            for (size_t i = 0; i < inputs.size(); ++i)
                outputs.emplace_back(grouped[0].begin() + i * hidden_, grouped[0].begin() + (i + 1) * hidden_);
        }
        return {std::move(outputs), std::move(result)};
    }

    struct TreeDeviceResult {
        Qwen4DeviceActivation output;
        Qwen4CudaQsaCache::TreeHostResult suffix;
    };
    TreeDeviceResult forward_tree_device(std::span<const int> parents, Qwen4DeviceActivation input) {
        if (!resident_ || !cuda_cache_ || projections_tp2_ || parents.empty() || !input.data || !input.ready ||
            input.size != parents.size()*hidden_)
            throw std::invalid_argument("invalid device QSA tree input");
        std::vector<size_t> positions(parents.size(), size());
        for (size_t i = 0; i < parents.size(); ++i) {
            if ((i == 0 && parents[i] != -1) || (i && (parents[i] < 0 || size_t(parents[i]) >= i)))
                throw std::invalid_argument("invalid QSA tree parent");
            if (i) positions[i] = positions[parents[i]] + 1;
        }
        const bool sparse = (*std::max_element(positions.begin(), positions.end()) + 1) / block_size_ > block_budget_;
        const std::array weights{&query_, &key_, &value_, &gate_, &index_key_, &index_query_};
        const auto used = std::span(weights).first(sparse ? weights.size() : weights.size() - 1);
        Qwen4CudaQsaCache::TreeHostResult result;
        try {
            auto projections = Qwen4DenseMatrix::project_device_batch(used, input, parents.size());
            result.owned = cuda_cache_->tree_forward_owned(size(), parents, positions, projections);
            const std::array out_weights{&output_};
            auto output = Qwen4DenseMatrix::project_device_batch(out_weights, result.owned.gated(), parents.size());
            if (output.size()!=1) throw std::runtime_error("invalid device QSA projection count");
            result.owned.finish_gated(output.front());
            return {output.front(), std::move(result)};
        } catch (...) {
            try {
                output_.synchronize_device_checked();
                result.owned.cancel_gated_after_sync();
            } catch (...) {
                query_.synchronize_device(); cuda_cache_->synchronize();
                throw std::runtime_error("QSA output consumer could not be drained; suffix remains unavailable");
            }
            query_.synchronize_device(); cuda_cache_->synchronize(); throw;
        }
    }
    void finish_tree_device(Qwen4DeviceActivation consumer) {
#ifdef SM120_F024D_QSA_TP2
        if (full_qsa_tp2_)
            throw std::logic_error("F024D QSA TP2 does not support tree execution");
#endif
        output_.wait_device_consumer(consumer);
    }

    Qwen4QsaTreePrefixView tree_prefix_view() {
        if (!resident_ || !cuda_cache_) throw std::logic_error("QSA tree prefix requires a resident cache");
        return cuda_cache_->tree_prefix_view(cuda_position_);
    }

    void finish_tree_read(Qwen4QsaTreePrefixView view, void* consumer_ready) {
        if (!resident_ || !cuda_cache_) throw std::logic_error("QSA tree read requires a resident cache");
        cuda_cache_->finish_tree_read(view, consumer_ready);
    }

    void commit_tree(std::span<const int> parents, std::span<const size_t> path,
                     Qwen4QsaTreeCommitView suffix) {
        if (!resident_ || !cuda_cache_) throw std::logic_error("QSA tree commit requires a resident cache");
        cuda_cache_->commit_tree(cuda_position_,parents,path,suffix);
        cuda_position_+=path.size();
        device_selection_current_=false;
        pending_index_host_current_=false;
    }

    void validate_tree_owned(std::span<const int> parents, std::span<const size_t> path, const Qwen4CudaQsaCache::OwnedTreeSuffix& suffix) const {
        if (!resident_ || !cuda_cache_) throw std::logic_error("QSA tree commit requires resident cache");
        cuda_cache_->validate_tree_owned(suffix, cuda_position_, parents, path);
    }

    void commit_tree_owned(std::span<const int> parents, std::span<const size_t> path, const Qwen4CudaQsaCache::OwnedTreeSuffix& suffix) {
        if (!resident_ || !cuda_cache_ || !suffix.matches(cuda_position_, parents)) throw std::logic_error("QSA tree commit requires resident cache");
        cuda_cache_->commit_tree_owned(suffix, path);
        cuda_position_ += path.size();
        device_selection_current_ = false;
        pending_index_host_current_ = false;
    }

    void commit_tree_host(std::span<const int> parents, std::span<const size_t> path,
                          const Qwen4CudaQsaCache::TreeHostResult& suffix) {
        if (!resident_ || !cuda_cache_) throw std::logic_error("QSA tree commit requires resident cache");
        cuda_cache_->commit_tree_host(cuda_position_, parents, path, suffix);
        cuda_position_ += path.size();
        device_selection_current_ = false;
        pending_index_host_current_ = false;
    }

    void trace_device_selection(Qwen4QsaTrace& trace) {
        if (!device_selection_current_)
            throw std::logic_error("resident Qwen4 QSA has no selection to trace");
        trace.position = cuda_position_ - 1;
#ifdef SM120_F024D_QSA_TP2
        if (full_qsa_tp2_) {
            full_qsa_tp2_->read_selection(trace.position, trace.selected, trace.block_scores);
            return;
        }
#endif
        cuda_cache_->read_selection(trace.position, trace.selected, trace.block_scores);
    }

#ifdef SM120_F007_QSA_TRACE
    Qwen4QsaTrace trace_device_tensors() {
#ifdef SM120_F024D_QSA_TP2
        if (full_qsa_tp2_)
            throw std::logic_error("QSA trace tensors are not supported with F024D QSA TP2");
#endif
        Qwen4QsaTrace trace;
        trace_device_selection(trace);
        cuda_cache_->read_trace(trace);
        return trace;
    }
#endif

    void synchronize_transaction_checked() {
#ifdef SM120_F024D_QSA_TP2
        if (full_qsa_tp2_) {
            full_qsa_tp2_->synchronize_checked();
            return;
        }
#endif
        if (!resident_ || !cuda_cache_) throw std::logic_error("QSA transaction requires resident cache");
        cuda_cache_->synchronize_checked();
    }

    void synchronize_device() noexcept {
        if (resident_) {
#ifdef SM120_F024D_QSA_TP2
            if (full_qsa_tp2_) {
                full_qsa_tp2_->synchronize();
                return;
            }
#endif
            if (projections_tp2_)
                projections_tp2_->synchronize();
            else
                query_.synchronize_device();
            cuda_cache_->synchronize();
            output_.synchronize_device();
        }
    }
#endif

    size_t size() const noexcept {
#ifdef SM120_QWEN4_CUDA
        if (cuda_cache_
#ifdef SM120_F024D_QSA_TP2
            || full_qsa_tp2_
#endif
        )
            return cuda_position_;
#endif
        return cache_.size();
    }

    // Pair truncation with the pending sum restored by the sequence journal.
    void truncate(size_t prefix) {
        if (prefix > size())
            throw std::out_of_range("Qwen4 QSA cannot extend cache by truncation");
#ifdef SM120_QWEN4_CUDA
        if (cuda_cache_
#ifdef SM120_F024D_QSA_TP2
            || full_qsa_tp2_
#endif
        ) {
            device_selection_current_ = false;
            if (cuda_cache_)
                cuda_cache_->invalidate_tree_views();
            cuda_position_ = prefix;
            if (resident_)
                pending_index_host_current_ = false;
            return;
        }
#endif
        cache_.resize(prefix);
        pooled_keys_.resize(prefix / block_size_);
    }

    std::span<std::byte> transaction_state() {
#ifdef SM120_QWEN4_CUDA
        refresh_pending_index_sum();
#endif
        return std::as_writable_bytes(std::span(pending_index_sum_));
    }

#if defined(SM120_QWEN4_CUDA) && defined(SM120_F019_CACHE_TRACE)
    std::vector<unsigned char> read_valid_cache() const {
#ifdef SM120_F024D_QSA_TP2
        if (full_qsa_tp2_)
            return full_qsa_tp2_->read_valid_cache(size());
#endif
        if (!cuda_cache_) throw std::logic_error("QSA cache snapshot requires a device cache");
        return cuda_cache_->read_valid_cache(size());
    }
#endif

    bool uses_grouped_q8() const noexcept { return grouped_q8_; }

    std::vector<std::vector<float>> forward_chunk(std::span<const std::vector<float>> input) {
#if defined(SM120_QWEN4_CUDA) && defined(SM120_F024D_QSA_TP2)
        if (full_qsa_tp2_)
            throw std::logic_error("F024D QSA TP2 does not support grouped chunk execution");
#endif
#ifdef SM120_QWEN4_CUDA
        device_selection_current_ = false;
#endif
        if (!grouped_q8_ || input.empty() || input.size() > 64 || input.size() > max_positions_ - size() ||
            std::ranges::any_of(input, [&](const auto& row) { return row.size() != hidden_; }))
            throw std::invalid_argument("invalid Qwen4 QSA projection batch");
        const auto flattened = [&] {
            std::vector<float> result;
            result.reserve(hidden_ * input.size());
            for (const auto& row : input)
                result.insert(result.end(), row.begin(), row.end());
            return result;
        }();
        const bool need_index_query = (size() + input.size()) / block_size_ > block_budget_;
        auto projections = project_input(flattened, input.size(), need_index_query);
        std::vector<std::vector<float>> output;
        output.reserve(input.size());
        for (size_t i = 0; i < input.size(); ++i) {
            std::vector<std::vector<float>> rows;
            rows.reserve(projections.size());
            for (const auto& projection : projections) {
                const auto width = projection.size() / input.size();
                const auto row = std::span(projection).subspan(i * width, width);
                rows.emplace_back(row.begin(), row.end());
            }
            output.push_back(advance(input[i], nullptr, std::move(rows)));
        }
        return output;
    }

    void use_grouped_q8() noexcept { grouped_q8_ = true; }

    std::vector<float> forward(std::span<const float> mixed_input) {
        return advance(mixed_input, nullptr);
    }

    Qwen4QsaTrace trace_forward(std::span<const float> mixed_input) {
        Qwen4QsaTrace trace;
        trace.output = advance(mixed_input, &trace);
        return trace;
    }
};

} // namespace sm120
