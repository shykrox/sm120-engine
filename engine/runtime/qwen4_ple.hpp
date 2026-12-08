#pragma once

#include "qwen4_dense.hpp"

#include <charconv>
#include <numeric>

namespace sm120 {

// Sequential CPU reference for the single FP8-row PLE in the Feyd89 text pack.
// One instance owns the n-gram and convolution state of one sequence.
class Qwen4Ple {
public:
    struct Trace {
        std::vector<uint64_t> rows;
        std::vector<float> embedding, key_value, gates, gated, normalized, convolution;
    };

private:
    struct HashHead {
        uint64_t modulus, offset;
    };

    Qwen4Weights& pack_;
    const detail::Json* table_;
    size_t hidden_, streams_, wide_, ngram_, heads_per_order_, embed_, row_width_, taps_;
    size_t history_, oldest_ = 0;
    uint64_t revision_ = 0;
    uint64_t scale_plane_;
    uint32_t eos_;
    float epsilon_;
    std::vector<uint32_t> tokens_;
    std::vector<uint16_t> convolution_state_;
    std::vector<uint64_t> multipliers_;
    std::vector<HashHead> heads_;
    Qwen4DenseMatrix key_, value_;
    std::vector<float> query_norm_, key_norm_, conv_norm_, convolution_;

    static size_t dimension(const detail::Json& config, const char* name, size_t limit) {
        const auto value = config.at(name).integer();
        if (!value || value > limit)
            throw std::runtime_error(std::string("unsupported Qwen4 PLE geometry: ") + name);
        return value;
    }

    static float epsilon(const detail::Json& config) {
        const auto& value = config.at("rms_norm_eps");
        const auto* end = value.text.data() + value.text.size();
        float epsilon = 0;
        const auto [parsed, error] = std::from_chars(value.text.data(), end, epsilon);
        if (value.type != detail::Json::number || error != std::errc{} || parsed != end ||
            !std::isfinite(epsilon) || epsilon <= 0)
            throw std::runtime_error("invalid Qwen4 PLE RMS epsilon");
        return epsilon;
    }

    static uint64_t splitmix64(uint64_t word) {
        word += 0x9e3779b97f4a7c15ull;
        word = (word ^ (word >> 30)) * 0xbf58476d1ce4e5b9ull;
        word = (word ^ (word >> 27)) * 0x94d049bb133111ebull;
        return word ^ (word >> 31);
    }

    static bool is_prime(uint64_t candidate) {
        if (candidate < 2 || candidate % 2 == 0)
            return candidate == 2;
        for (uint64_t divisor = 3; divisor <= candidate / divisor; divisor += 2) {
            if (candidate % divisor == 0)
                return false;
        }
        return true;
    }

    static uint16_t bf16_bits(float value) {
        const auto word = std::bit_cast<uint32_t>(value);
        return static_cast<uint16_t>((word + 0x7fffu + ((word >> 16) & 1u)) >> 16);
    }

    static float from_bf16(uint16_t word) {
        return std::bit_cast<float>(static_cast<uint32_t>(word) << 16);
    }

    static float bf16(float value) {
        return from_bf16(bf16_bits(value));
    }

    static float e4m3fn(unsigned code) {
        const unsigned magnitude = code & 0x7fu;
        if (magnitude == 0x7fu)
            throw std::runtime_error("non-finite Qwen4 PLE FP8 code");
        const int exponent = static_cast<int>(magnitude >> 3);
        const int fraction = magnitude & 7u;
        const float decoded = exponent ? std::ldexp(float(8 + fraction), exponent - 10)
                                       : std::ldexp(float(fraction), -9);
        return code & 0x80u ? -decoded : decoded;
    }

    static float sigmoid(float value) {
        const float exponential = std::exp(-std::abs(value));
        return (value >= 0 ? 1.0f : exponential) / (1.0f + exponential);
    }

    std::vector<uint64_t> row_ids(uint64_t token, std::span<const uint32_t> tokens) const {
        std::vector<uint64_t> rows;
        rows.reserve(heads_.size());
        uint64_t mixed = token * multipliers_.front();
        bool closed = false;
        for (size_t back = 1; back < ngram_; ++back) {
            const uint64_t previous = tokens[back - 1];
            closed = closed || previous == eos_;
            mixed ^= (closed ? eos_ : previous) * multipliers_[back];
            const size_t first = (back - 1) * heads_per_order_;
            for (size_t head = first; head < first + heads_per_order_; ++head) {
                const auto [modulus, offset] = heads_[head];
                rows.push_back(offset + mixed % modulus);
            }
        }
        return rows;
    }

    std::vector<float> gather(std::span<const uint64_t> rows) {
        std::vector<float> embedding;
        embedding.reserve(embed_);
        for (const uint64_t row : rows) {
            const auto codes = pack_.tensor_bytes(*table_, row * row_width_, row_width_);
            const auto scale_bytes = pack_.tensor_bytes(*table_, scale_plane_ + row * 2, 2);
            const float scale = from_bf16(uint16_t(scale_bytes[0]) | (uint16_t(scale_bytes[1]) << 8));
            if (!std::isfinite(scale))
                throw std::runtime_error("non-finite Qwen4 PLE row scale");
            for (const auto code : codes) {
                const float value = bf16(e4m3fn(code) * scale);
                if (!std::isfinite(value))
                    throw std::runtime_error("non-finite Qwen4 PLE embedding value");
                embedding.push_back(value);
            }
        }
        return embedding;
    }

    static std::vector<float> concatenated(std::span<const float> key, std::span<const float> value) {
        std::vector<float> row(key.begin(), key.end());
        row.insert(row.end(), value.begin(), value.end());
        return row;
    }

    float gate(std::span<const float> residual, std::span<const float> key, size_t start) const {
        float qq = 0, kk = 0, qk = 0;
        for (size_t h = 0; h < hidden_; ++h) {
            const float q = residual[start + h], k = key[start + h];
            qq += q * q;
            kk += k * k;
            qk += (q * (1.0f + query_norm_[start + h])) * (k * (1.0f + key_norm_[start + h]));
        }
        const float dot = qk / std::sqrt(qq / hidden_ + epsilon_) /
                          std::sqrt(kk / hidden_ + epsilon_) / std::sqrt(float(hidden_));
        const float root = std::sqrt(std::max(std::abs(dot), 1e-6f));
        return sigmoid(dot == 0 ? 0.0f : std::copysign(root, dot));
    }

public:
    explicit Qwen4Ple(Qwen4Weights& pack, int dense_device = -1) : pack_(pack), hidden_(pack.hidden_size()) {
        const auto& config = pack.configuration();
        const auto& layers = config.at("ple_layer_ids");
        const auto& types = config.at("layer_types");
        if (layers.type != detail::Json::array || layers.list.size() != 1)
            throw std::runtime_error("expected one Qwen4 PLE layer");
        const auto layer = layers.list.front().integer();
        if (!layer || types.type != detail::Json::array || layer > types.list.size() ||
            types.list[layer - 1].str() != "linear_attention")
            throw std::runtime_error("invalid Qwen4 PLE layer");
        const auto vocab = config.at("vocab_size").integer();
        const auto eos = config.at("eos_token_id").integer();
        if (!vocab || vocab > std::numeric_limits<uint32_t>::max() || eos >= vocab)
            throw std::runtime_error("invalid Qwen4 PLE vocabulary");
        eos_ = static_cast<uint32_t>(eos);
        streams_ = dimension(config, "hc_count", 4);
        wide_ = hidden_ * streams_;
        ngram_ = dimension(config, "ngram_size", 8);
        heads_per_order_ = dimension(config, "heads_per_ngram", 32);
        embed_ = dimension(config, "ple_embed_dim", 2048);
        taps_ = dimension(config, "ple_conv_kernel_size", 33);
        history_ = (taps_ - 1) * ngram_;
        const size_t heads = (ngram_ - 1) * heads_per_order_;
        if (streams_ != 4 || !heads || heads > 32 || embed_ % heads || history_ > 32)
            throw std::runtime_error("unsupported Qwen4 PLE geometry");
        row_width_ = embed_ / heads;
        epsilon_ = epsilon(config);

        const uint64_t seed = config.at("seed").integer();
        const uint64_t bound = (std::numeric_limits<int64_t>::max() / vocab) / 2;
        for (size_t i = 0; i < ngram_; ++i)
            multipliers_.push_back(2 * (splitmix64(seed + 0x9e3779b97f4a7c15ull * (i + 1)) % bound) + 1);
        uint64_t candidate = dimension(config, "ngram_vocab_size_base", 100'000'000);
        const uint64_t divisor = dimension(config, "make_ngram_vocab_size_divisible_by", 1'000'000);
        uint64_t offset = 0;
        for (size_t i = 0; i < heads; ++i) {
            while (!is_prime(candidate))
                ++candidate;
            heads_.push_back({candidate, offset});
            offset += candidate++;
        }
        const uint64_t rows = (offset + divisor - 1) / divisor * divisor;
        scale_plane_ = (rows * row_width_ + 255) / 256 * 256;

        const std::string base = "text/layers/" + std::to_string(layer - 1) + "/ple/";
        table_ = &pack.tensor(pack.binding(base + "table").at("object").str());
        const auto& shape = table_->at("shape");
        if (table_->at("format").str() != "fp8_e4m3fn_row_bf16" ||
            table_->at("layout").str() != "row_scale_v1" ||
            shape.type != detail::Json::array || shape.list.size() != 2 ||
            shape.list[0].integer() != rows || shape.list[1].integer() != row_width_ ||
            table_->at("bytes").integer() != scale_plane_ + 2 * rows)
            throw std::runtime_error("unsupported Qwen4 PLE table representation");
        pack.tensor_bytes(*table_, 0, 0); // Validate the full logical range without reading it.
        key_ = Qwen4DenseMatrix(pack, base + "key", wide_, embed_, dense_device);
        value_ = Qwen4DenseMatrix(pack, base + "value", hidden_, embed_, dense_device);
        query_norm_ = pack.dense(base + "query_norm", std::array{wide_}, "bf16");
        key_norm_ = pack.dense(base + "key_norm", std::array{wide_}, "bf16");
        conv_norm_ = pack.dense(base + "conv_norm", std::array{wide_}, "bf16");
        convolution_ = pack.dense(base + "convolution", std::array{taps_, wide_}, "bf16");
        tokens_.resize(ngram_ - 1, eos_);
        convolution_state_.resize(history_ * wide_);
    }


    // Borrowed spans remain valid until this object is moved or destroyed.
    std::vector<std::span<std::byte>> transaction_state() {
        return {std::as_writable_bytes(std::span(tokens_)),
                std::as_writable_bytes(std::span(convolution_state_)),
                std::as_writable_bytes(std::span(&oldest_, 1))};
    }

    void reset() {
        std::ranges::fill(tokens_, eos_);
        std::ranges::fill(convolution_state_, 0);
        oldest_ = 0;
        ++revision_;
    }

private:
    // residual is stream-major at the PLE block entrance. State advances after a successful apply.
    void apply_state(uint64_t token, std::span<float> residual, std::vector<uint32_t>& tokens,
                     std::vector<uint16_t>& convolution_state, size_t& oldest, Trace* trace = nullptr) {
        if (token >= pack_.configuration().at("vocab_size").integer() || residual.size() != wide_)
            throw std::runtime_error("invalid Qwen4 PLE input");
        auto rows = row_ids(token, tokens);
        auto embedding = gather(rows);
        const auto key = key_.forward(embedding);
        const auto value = value_.forward(embedding);
        const auto finite = [](float x) { return std::isfinite(x); };
        if (!std::ranges::all_of(key, finite) || !std::ranges::all_of(value, finite))
            throw std::runtime_error("non-finite Qwen4 PLE projection");
        std::vector<float> input(wide_), gated(wide_), normalized(wide_), gates(streams_);
        std::ranges::transform(residual, input.begin(), bf16);
        for (size_t stream = 0; stream < streams_; ++stream) {
            const size_t start = stream * hidden_;
            const float probability = gate(input, key, start);
            gates[stream] = probability;
            auto values = std::span(gated).subspan(start, hidden_);
            for (size_t h = 0; h < hidden_; ++h)
                values[h] = bf16(probability * value[h]);
            const float square_sum = std::inner_product(values.begin(), values.end(), values.begin(), 0.0f);
            const float inverse_rms = 1.0f / std::sqrt(square_sum / hidden_ + epsilon_);
            for (size_t h = 0; h < hidden_; ++h)
                normalized[start + h] = bf16(values[h] * inverse_rms * (1.0f + conv_norm_[start + h]));
        }

        std::vector<float> convolution(wide_);
        for (size_t tap = 0; tap + 1 < taps_; ++tap) {
            const size_t row = (oldest + tap * ngram_) % history_;
            for (size_t channel = 0; channel < wide_; ++channel)
                convolution[channel] += convolution_[tap * wide_ + channel] *
                                        from_bf16(convolution_state[row * wide_ + channel]);
        }
        for (size_t channel = 0; channel < wide_; ++channel) {
            float& sum = convolution[channel];
            sum += convolution_[(taps_ - 1) * wide_ + channel] * normalized[channel];
            sum *= sigmoid(sum);
            input[channel] = bf16(input[channel] + gated[channel] + sum);
            if (!std::isfinite(input[channel]))
                throw std::runtime_error("non-finite Qwen4 PLE residual");
        }

        if (history_) {
            std::ranges::transform(normalized, convolution_state.begin() + oldest * wide_, bf16_bits);
            oldest = (oldest + 1) % history_;
        }
        std::copy_backward(tokens.begin(), tokens.end() - 1, tokens.end());
        tokens.front() = static_cast<uint32_t>(token);
        std::ranges::copy(input, residual.begin());
        if (trace) {
            *trace = {std::move(rows), std::move(embedding), concatenated(key, value), std::move(gates),
                      std::move(gated), std::move(normalized), std::move(convolution)};
        }
    }
public:
    void apply(uint64_t token, std::span<float> residual, Trace* trace = nullptr) {
        apply_state(token, residual, tokens_, convolution_state_, oldest_, trace);
        ++revision_;
    }

    struct TreeState {
        std::vector<uint32_t> tokens;
        std::vector<uint16_t> convolution;
        size_t oldest = 0;
        bool operator==(const TreeState&) const = default;
    };
    TreeState tree_state() const { return {tokens_, convolution_state_, oldest_}; }
    struct TreeResult {
        const Qwen4Ple* owner = nullptr;
        uint64_t revision = 0;
        TreeState prefix;
        std::vector<TreeState> states;
        std::vector<float> output;
        std::vector<Trace> traces;
    };

    TreeResult forward_tree(std::span<const int> parents, std::span<const uint64_t> ids,
                            std::span<const float> residuals) {
        if (parents.empty() || parents.size() > 8 || ids.size() != parents.size() ||
            parents.front() != -1 || residuals.size() != parents.size() * wide_)
            throw std::invalid_argument("invalid Qwen4 PLE tree");
        for (size_t i = 1; i < parents.size(); ++i)
            if (parents[i] < 0 || static_cast<size_t>(parents[i]) >= i)
                throw std::invalid_argument("invalid Qwen4 PLE parent");
        TreeResult result;
        result.owner = this;
        result.revision = revision_;
        result.prefix = {tokens_, convolution_state_, oldest_};
        result.output.assign(residuals.begin(), residuals.end());
        result.states.reserve(parents.size());
        result.traces.resize(parents.size());
        for (size_t i = 0; i < parents.size(); ++i) {
            TreeState state = parents[i] < 0 ? result.prefix : result.states[parents[i]];
            apply_state(ids[i], std::span(result.output).subspan(i * wide_, wide_),
                        state.tokens, state.convolution, state.oldest, &result.traces[i]);
            result.states.push_back(std::move(state));
        }
        return result;
    }

    void commit_tree(const TreeResult& result, size_t node) {
        if (result.owner != this || result.revision != revision_ || node >= result.states.size() ||
            result.prefix != TreeState{tokens_, convolution_state_, oldest_})
            throw std::invalid_argument("stale or foreign Qwen4 PLE tree");
        const auto& state = result.states[node];
        if (state.tokens.size() != tokens_.size() || state.convolution.size() != convolution_state_.size() ||
            (history_ && state.oldest >= history_))
            throw std::invalid_argument("invalid Qwen4 PLE tree state");
        std::ranges::copy(state.tokens, tokens_.begin());
        std::ranges::copy(state.convolution, convolution_state_.begin());
        oldest_ = state.oldest;
        ++revision_;
    }

};

} // namespace sm120
