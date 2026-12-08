#pragma once

#include "qwen4_dense.hpp"

#if defined(SM120_F024B_GDN_TP2) && (!defined(SM120_F024_TP2_OUTPUT) || !defined(SM120_F024A2_ROWS) || !defined(SM120_F017_DEVICE_GDN))
#error "F024B requires resident GDN and the F024A2 output-row backend"
#endif

#if defined(SM120_F017_DIAG_TARGET) && (!defined(SM120_F006_VALIDATE) || !defined(SM120_F007_GDN_ALPHA_TRACE))
#error "F017 target diagnostic requires F006 validation and F007 alpha trace"
#endif

#include <charconv>
#include <numeric>
#ifdef SM120_F024A_ROUTE_TRACE
#include <bit>
#include <iomanip>
#include <iostream>
#endif
#ifdef SM120_F006_VALIDATE
#include <iostream>
#endif
#ifdef SM120_F007_GDN_ALPHA_TRACE
#include <cstdio>
#endif

#ifdef SM120_QWEN4_CUDA
#include "../backends/qwen4_gdn_cuda.hpp"
#include "../backends/qwen4_gdn_prepare_cuda.hpp"
#include "../backends/qwen4_hc_cuda.hpp"
#ifdef SM120_F024_TP2_OUTPUT
#include "../backends/qwen4_q8_tp2_runtime.hpp"
#ifdef SM120_F024A2_ROWS
#include "../backends/qwen4_q8_rows_tp2.hpp"
#ifdef SM120_F024B_GDN_TP2
#include "../backends/qwen4_gdn_layer_tp2.hpp"
#endif
#endif
#endif
#ifdef SM120_F023D5_TREE
#include "../backends/qwen4_gdn_tree_host.hpp"
#endif
#endif

namespace sm120 {

#ifdef SM120_F017_DIAG_TARGET
inline void f017_trace_vector(const char* path, size_t position, const char* name, std::span<const float> values) {
    std::fprintf(stderr, "F017_VECTOR,%s,%zu,%s,", path, position, name);
    for (float value : values) std::fprintf(stderr, "%08x", std::bit_cast<uint32_t>(value));
    std::fputc('\n', stderr);
}
#endif

struct Qwen4BlockTrace {
    std::vector<float> embedding;
    std::vector<float> attention_input;
    std::vector<float> attention_inject;
    std::vector<float> gdn_qkv;
    std::vector<float> gdn_convolution;
    std::vector<float> gdn_decay;
    std::vector<float> gdn_beta;
    std::vector<float> gdn_z;
    std::vector<float> gdn_recurrent;
    double gdn_state_l2 = 0;
    std::vector<float> gdn_gated;
    std::vector<float> gdn_output;
    std::vector<float> attention_residual;
    std::vector<float> ffn_input;
    std::vector<float> ffn_inject;
};

// Sequential reference for the Q8 Feyd89 text pack. Each block owns the
// recurrent state of one sequence.
class Qwen4Block {
    struct HcWeights {
        std::vector<float> norm, down, up, inject;
    };

    Qwen4Weights& pack_;
    size_t layer_ = 0;
    bool mtp_ = false;
    size_t hidden_, streams_, rank_, key_heads_, value_heads_, dk_, dv_, taps_;
    size_t key_width_, value_width_, conv_width_;
    float epsilon_;
    bool is_gdn_;
    HcWeights attention_, ffn_;
    Qwen4DenseMatrix query_, key_, value_, z_, a_, b_, output_;
    std::vector<float> a_log_, dt_bias_, convolution_, norm_;
    std::vector<float> conv_history_, state_;
#ifdef SM120_QWEN4_CUDA
    std::unique_ptr<Qwen4CudaGdn> cuda_gdn_;
    std::unique_ptr<Qwen4CudaGdnPrepare> cuda_prepare_;
    std::unique_ptr<Qwen4CudaHc> cuda_hc_;
#ifdef SM120_F023D5_TREE
    std::unique_ptr<Qwen4GdnTreeResident> tree_resident_;
#endif
    int gdn_device_ = -1;
#ifdef SM120_F024_TP2_OUTPUT
    std::unique_ptr<Qwen4CudaQ8Tp2> tp2_output_;
#ifdef SM120_F024A2_ROWS
    std::unique_ptr<Qwen4CudaQ8RowsTp2> rows_tp2_output_;
#ifdef SM120_F024B_GDN_TP2
    std::unique_ptr<Qwen4CudaGdnLayerTp2> full_gdn_tp2_;
#endif
#endif
#endif
#endif

    static size_t dimension(const detail::Json& config, const char* name, size_t limit) {
        const size_t value = config.at(name).integer();
        if (!value || value > limit)
            throw std::runtime_error(std::string("unsupported Qwen4 geometry: ") + name);
        return value;
    }

    static float epsilon(const detail::Json& config) {
        const auto& value = config.at("rms_norm_eps");
        float out = 0;
        const auto* end = value.text.data() + value.text.size();
        const auto [parsed, error] = std::from_chars(value.text.data(), end, out);
        if (value.type != detail::Json::number || error != std::errc{} || parsed != end ||
            !std::isfinite(out) || out <= 0)
            throw std::runtime_error("invalid Qwen4 RMS epsilon");
        return out;
    }

    static float bf16(float value) {
        const uint32_t bits = std::bit_cast<uint32_t>(value);
        return std::bit_cast<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
    }

    static float sigmoid(float value) {
        return 1.0f / (1.0f + std::exp(-value));
    }

    static float silu(float value) {
        return value * sigmoid(value);
    }

    static float dot(std::span<const float> a, std::span<const float> b) {
        return std::inner_product(a.begin(), a.end(), b.begin(), 0.0f);
    }

    static std::vector<float> project(std::span<const float> weights, std::span<const float> input) {
        std::vector<float> result(weights.size() / input.size());
        for (size_t row = 0; row < result.size(); ++row)
            result[row] = bf16(dot(weights.subspan(row * input.size(), input.size()), input));
        return result;
    }

    HcWeights load_hc(const std::string& base) {
        const size_t width = hidden_ * streams_;
        return {pack_.dense(base + "norm", std::array{width}, "bf16"),
                pack_.q8_rows(base + "down", rank_, width),
                pack_.q8_rows(base + "up", width, rank_),
                pack_.q8_rows(base + "inject", streams_, width)};
    }

    void mix(bool ffn, std::span<const float> wide, std::vector<float>& mixed,
             std::vector<float>& inject) const {
#ifdef SM120_QWEN4_CUDA
        if (cuda_hc_) {
            cuda_hc_->mix(ffn, wide, mixed, inject);
            return;
        }
#endif
        const auto& weights = ffn ? ffn_ : attention_;
        std::vector<float> normalized(wide.size());
        for (size_t stream = 0; stream < streams_; ++stream) {
            const size_t start = stream * hidden_;
            const auto part = wide.subspan(start, hidden_);
            const float rms = 1.0f / std::sqrt(dot(part, part) / hidden_ + epsilon_);
            for (size_t h = 0; h < hidden_; ++h)
                normalized[start + h] = bf16(part[h] * rms * (1.0f + weights.norm[start + h]));
        }
        auto low_rank = project(weights.down, normalized);
        for (float& activation : low_rank)
            activation = bf16(silu(activation / streams_));
        const auto up = project(weights.up, low_rank);
        inject = project(weights.inject, normalized);
        for (float& gate : inject)
            gate = 2.0f * sigmoid(gate / streams_);
        mixed.resize(hidden_);
        for (size_t h = 0; h < hidden_; ++h) {
            float collapsed = 0;
            for (size_t stream = 0; stream < streams_; ++stream) {
                const size_t i = stream * hidden_ + h;
                collapsed += sigmoid(up[i]) * normalized[i];
            }
            mixed[h] = bf16(collapsed / streams_);
        }
    }

    void convolve(std::span<const float> qkv, std::vector<float>& activated) {
        activated.resize(conv_width_);
        for (size_t channel = 0; channel < conv_width_; ++channel) {
            float total = 0;
            for (size_t tap = 0; tap + 1 < taps_; ++tap)
                total += convolution_[tap * conv_width_ + channel] *
                         conv_history_[tap * conv_width_ + channel];
            total += convolution_[(taps_ - 1) * conv_width_ + channel] * qkv[channel];
            activated[channel] = bf16(silu(total));
        }
        if (taps_ > 1) {
            std::copy(conv_history_.begin() + conv_width_, conv_history_.end(), conv_history_.begin());
            std::copy(qkv.begin(), qkv.end(), conv_history_.end() - conv_width_);
        }
    }

    void normalize_qk(std::span<float> q, std::span<float> k) const {
        for (auto values : {q, k}) {
            for (size_t head = 0; head < key_heads_; ++head) {
                auto chunk = values.subspan(head * dk_, dk_);
                const float inv = 1.0f / std::sqrt(dot(chunk, chunk) + 1e-6f);
                for (auto& x : chunk)
                    x *= inv;
            }
        }
    }

    float recurrent_scale() const { return 1.0f / std::sqrt(static_cast<float>(dk_)); }

    void recurrent(Qwen4BlockTrace& trace) {
        const auto conv = std::span(trace.gdn_convolution);
        std::vector<float> q(conv.begin(), conv.begin() + key_width_);
        std::vector<float> k(conv.begin() + key_width_, conv.begin() + 2 * key_width_);
        normalize_qk(q, k);
        const auto v = conv.last(value_width_);
        const float scale = recurrent_scale();
#ifdef SM120_QWEN4_CUDA
        if (cuda_gdn_) {
            std::vector<float> alpha(value_heads_);
            std::ranges::transform(trace.gdn_decay, alpha.begin(), [](float decay) { return std::exp(decay); });
            trace.gdn_recurrent = cuda_gdn_->step(q, k, v, alpha, trace.gdn_beta, scale);
            return;
        }
#endif
        trace.gdn_recurrent.resize(value_width_);
        double state_squared = 0;
        for (size_t head = 0; head < value_heads_; ++head) {
            const size_t key_head = head / (value_heads_ / key_heads_);
            const auto qh = std::span(q).subspan(key_head * dk_, dk_);
            const auto kh = std::span(k).subspan(key_head * dk_, dk_);
            const float alpha = std::exp(trace.gdn_decay[head]);
            for (size_t d = 0; d < dv_; ++d) {
                const size_t row = head * dv_ + d;
                auto matrix_row = std::span(state_).subspan(row * dk_, dk_);
                const float delta = trace.gdn_beta[head] * (v[row] - alpha * dot(matrix_row, kh));
                for (size_t col = 0; col < dk_; ++col) {
                    const float update = alpha * matrix_row[col] + delta * kh[col];
                    matrix_row[col] = update;
                    state_squared += static_cast<double>(update) * update;
                }
                trace.gdn_recurrent[row] = bf16(scale * dot(matrix_row, qh));
            }
        }
        trace.gdn_state_l2 = std::sqrt(state_squared);
    }

    bool grouped_q8_ = false;

    void gdn_prepare(Qwen4BlockTrace& trace) {
        trace.gdn_qkv.reserve(conv_width_);
        if (grouped_q8_) {
            const std::array weights{&a_, &b_, &query_, &key_, &value_, &z_};
            auto projections = Qwen4DenseMatrix::forward_group(weights, trace.attention_input);
            trace.gdn_decay = std::move(projections[0]);
            trace.gdn_beta = std::move(projections[1]);
            for (size_t i = 2; i < 5; ++i)
                trace.gdn_qkv.insert(trace.gdn_qkv.end(), projections[i].begin(), projections[i].end());
            trace.gdn_z = std::move(projections[5]);
        } else {
            trace.gdn_decay = a_.forward(trace.attention_input);
            trace.gdn_beta = b_.forward(trace.attention_input);
            for (const auto* weights : {&query_, &key_, &value_}) {
                const auto part = weights->forward(trace.attention_input);
                trace.gdn_qkv.insert(trace.gdn_qkv.end(), part.begin(), part.end());
            }
            trace.gdn_z = z_.forward(trace.attention_input);
        }
        gdn_prepare_state(trace);
    }

#ifdef SM120_QWEN4_CUDA
    void gdn_prepare_device(Qwen4BlockTrace& trace, Qwen4DeviceActivation input) {
        const std::array weights{&a_, &b_, &query_, &key_, &value_, &z_};
        auto projections = Qwen4DenseMatrix::forward_device_group(weights, input);
#ifdef SM120_F005_VALIDATE
        std::vector<float> reference_input;
        cuda_residual().mix_resident(false, reference_input);
        if (projections != Qwen4DenseMatrix::forward_group(weights, reference_input))
            throw std::runtime_error("Q8 device projections differ from host-staged reference");
#endif
        trace.gdn_decay = std::move(projections[0]);
        trace.gdn_beta = std::move(projections[1]);
        trace.gdn_qkv.reserve(conv_width_);
        for (size_t i = 2; i < 5; ++i)
            trace.gdn_qkv.insert(trace.gdn_qkv.end(), projections[i].begin(), projections[i].end());
        trace.gdn_z = std::move(projections[5]);
        gdn_prepare_state(trace);
    }
#endif

    void gdn_prepare_state(Qwen4BlockTrace& trace) {
        for (size_t head = 0; head < value_heads_; ++head) {
            const float control = trace.gdn_decay[head] + dt_bias_[head];
            // Keep the FP32 exp and BF16 boundaries. Double log1p avoids the
            // libc-dependent float log1pf approximation seen on this checkpoint.
            const float correction = static_cast<float>(std::log1p(double(std::exp(-std::abs(control)))));
            const float softplus = std::max(control, 0.0f) + correction;
            trace.gdn_decay[head] = -std::exp(a_log_[head]) * softplus;
            trace.gdn_beta[head] = sigmoid(trace.gdn_beta[head]);
        }
        convolve(trace.gdn_qkv, trace.gdn_convolution);
    }

    void gdn_gate(Qwen4BlockTrace& trace) {
        trace.gdn_gated.resize(value_width_);
        for (size_t head = 0; head < value_heads_; ++head) {
            const size_t start = head * dv_;
            const auto values = std::span(trace.gdn_recurrent).subspan(start, dv_);
            const float rms = 1.0f / std::sqrt(dot(values, values) / dv_ + epsilon_);
            for (size_t d = 0; d < dv_; ++d) {
                const size_t i = start + d;
                trace.gdn_gated[i] = bf16(values[d] * rms * norm_[d] * sigmoid(trace.gdn_z[i]));
            }
        }
    }

    void gdn_finish(Qwen4BlockTrace& trace) {
        gdn_gate(trace);
        trace.gdn_output = output_.forward(trace.gdn_gated);
    }

    Qwen4BlockTrace prepare_attention(std::vector<float> residual) {
        if (residual.size() != hidden_ * streams_)
            throw std::runtime_error("invalid Qwen4 input residual geometry");
        Qwen4BlockTrace trace;
        trace.attention_residual = std::move(residual);
        qwen4_profile::Scope phase("hc");
        mix(false, trace.attention_residual, trace.attention_input, trace.attention_inject);
        return trace;
    }

    void prepare_ffn(Qwen4BlockTrace& trace) {
        qwen4_profile::Scope phase("hc");
        combine(trace.attention_residual, trace.attention_inject, trace.gdn_output);
        mix(true, trace.attention_residual, trace.ffn_input, trace.ffn_inject);
    }

public:
    void use_grouped_q8() noexcept { grouped_q8_ = true; }

    explicit Qwen4Block(Qwen4Weights& pack, size_t layer = 0, int dense_device = -1, bool mtp = false)
        : pack_(pack), layer_(layer), mtp_(mtp), hidden_(pack.hidden_size()) {
        const auto& config = pack.configuration();
        const auto& layers = config.at("layer_types");
        if (layers.type != detail::Json::array || layer >= layers.list.size() ||
            config.at("output_gate_type").str() != "sigmoid")
            throw std::runtime_error("unsupported Qwen4 block configuration");
        const auto type = mtp ? std::string("full_attention") : layers.list[layer].str();
        if (type != "linear_attention" && type != "full_attention")
            throw std::runtime_error("unsupported Qwen4 mixer");
        is_gdn_ = type == "linear_attention";
        streams_ = dimension(config, "hc_count", 4);
        rank_ = dimension(config, "hc_lowrank", 1024);
        epsilon_ = epsilon(config);
        if (streams_ != 4)
            throw std::runtime_error("unsupported Qwen4 residual geometry");
        const std::string base = mtp ? "mtp/layers/0/" : "text/layers/" + std::to_string(layer) + "/";
        attention_ = load_hc(base + "attn_hc/");
        ffn_ = load_hc(base + "ffn_hc/");
        if (!is_gdn_)
            return;
        key_heads_ = dimension(config, "linear_num_key_heads", 64);
        value_heads_ = dimension(config, "linear_num_value_heads", 64);
        dk_ = dimension(config, "linear_key_head_dim", 256);
        dv_ = dimension(config, "linear_value_head_dim", 256);
        taps_ = dimension(config, "linear_conv_kernel_dim", 32);
        if (value_heads_ % key_heads_)
            throw std::runtime_error("unsupported Qwen4 first block geometry");
        key_width_ = dk_ * key_heads_;
        value_width_ = dv_ * value_heads_;
        conv_width_ = 2 * key_width_ + value_width_;
        const std::string gdn = base + "gdn/";
        query_ = Qwen4DenseMatrix(pack, gdn + "query", key_width_, hidden_, dense_device);
        key_ = Qwen4DenseMatrix(pack, gdn + "key", key_width_, hidden_, dense_device);
        value_ = Qwen4DenseMatrix(pack, gdn + "value", value_width_, hidden_, dense_device);
        z_ = Qwen4DenseMatrix(pack, gdn + "z", value_width_, hidden_, dense_device);
        a_ = Qwen4DenseMatrix(pack, gdn + "a_projection", value_heads_, hidden_, dense_device);
        b_ = Qwen4DenseMatrix(pack, gdn + "b_projection", value_heads_, hidden_, dense_device);
        a_log_ = pack.dense(gdn + "a_log", std::array{value_heads_}, "fp32");
        dt_bias_ = pack.dense(gdn + "dt_bias", std::array{value_heads_}, "fp32");
        convolution_ = pack.dense(gdn + "convolution", std::array{taps_, conv_width_}, "bf16");
        norm_ = pack.dense(gdn + "norm", std::array{dv_}, "bf16");
        output_ = Qwen4DenseMatrix(pack, gdn + "output", hidden_, value_width_, dense_device);
        conv_history_.resize((taps_ - 1) * conv_width_);
        state_.resize(value_width_ * dk_);
    }

#ifdef SM120_QWEN4_CUDA
    void use_cuda_hc(int device, bool fast = false) {
        if (cuda_hc_)
            throw std::logic_error("CUDA HC placement is already configured");
        const auto view = [](const HcWeights& w) -> Qwen4HcWeightsView {
            return {w.norm, w.down, w.up, w.inject};
        };
        cuda_hc_ = std::make_unique<Qwen4CudaHc>(device, hidden_, streams_, rank_, epsilon_,
                                               view(attention_), view(ffn_), fast);
        attention_ = {};
        ffn_ = {};
    }

    Qwen4CudaHc& cuda_residual() {
        if (!cuda_hc_)
            throw std::logic_error("Qwen4 CUDA hyper-connections are required");
        return *cuda_hc_;
    }

    template<class Attention>
    std::vector<float> resident_attention(Attention&& attention) {
        Qwen4BlockTrace trace;
        if (!is_gdn_) {
            qwen4_profile::Scope phase("hc");
            cuda_residual().mix_resident(false, trace.attention_input);
            return attention(trace.attention_input);
        }
        if (!grouped_q8_) {
            {
                qwen4_profile::Scope phase("hc");
                cuda_residual().mix_resident(false, trace.attention_input);
            }
            qwen4_profile::Scope phase("gdn");
            gdn_prepare(trace);
            recurrent(trace);
            gdn_finish(trace);
            return std::move(trace.gdn_output);
        }
        Qwen4DeviceActivation activation;
        {
            qwen4_profile::Scope phase("hc");
            activation = cuda_residual().mix_device(false);
        }
        qwen4_profile::Scope phase("gdn");
        gdn_prepare_device(trace, activation);
        recurrent(trace);
        gdn_finish(trace);
        return std::move(trace.gdn_output);
    }

    void use_cuda_gdn_device(int device) {
        if (!is_gdn_ || !cuda_gdn_ || !cuda_hc_ || !grouped_q8_ || cuda_prepare_)
            throw std::logic_error("Qwen4 GDN device mode requires aligned CUDA components");
        cuda_prepare_ = std::make_unique<Qwen4CudaGdnPrepare>(
            device, key_heads_, dk_, value_width_, taps_, convolution_, a_log_, dt_bias_);
        cuda_gdn_->prepare_output(norm_, epsilon_);
        gdn_device_ = device;
    }

    size_t layer_index() const noexcept { return layer_; }
    int gdn_device() const noexcept { return gdn_device_; }
    bool uses_cuda_gdn_device() const noexcept {
#ifdef SM120_F024B_GDN_TP2
        return bool(cuda_prepare_) || bool(full_gdn_tp2_);
#else
        return bool(cuda_prepare_);
#endif
    }
#ifdef SM120_F024B_GDN_TP2
    Qwen4CudaGdnLayerTp2* full_gdn_tp2() const noexcept { return full_gdn_tp2_.get(); }
    std::shared_ptr<Qwen4CudaGdnTp2Workspace> make_gdn_tp2_workspace() const {
        if (!is_gdn_)
            throw std::logic_error("GDN TP2 workspace requires a GDN block");
        return std::make_shared<Qwen4CudaGdnTp2Workspace>(
            hidden_, key_heads_, value_heads_, dk_, dv_, taps_);
    }
    std::unique_ptr<Qwen4CudaGdnLayerTp2> build_cuda_full_gdn_tp2(
        std::shared_ptr<Qwen4CudaGdnTp2Workspace> workspace = nullptr) {
        if (!is_gdn_ || mtp_ || !cuda_prepare_ || !cuda_gdn_ ||
            (gdn_device_ != 0 && gdn_device_ != 1) ||
            tp2_output_ || rows_tp2_output_ || full_gdn_tp2_)
            throw std::logic_error("F024C requires aligned CUDA GDN on GPU0 or GPU1");
        return std::make_unique<Qwen4CudaGdnLayerTp2>(
            pack_, layer_, gdn_device_, hidden_, key_heads_, value_heads_, dk_, dv_, taps_,
            epsilon_, convolution_, a_log_, dt_bias_, norm_, std::move(workspace));
    }
    void commit_cuda_full_gdn_tp2(std::unique_ptr<Qwen4CudaGdnLayerTp2> next) noexcept {
        synchronize_gdn_device();
        a_ = Qwen4DenseMatrix{}; b_ = Qwen4DenseMatrix{}; query_ = Qwen4DenseMatrix{}; key_ = Qwen4DenseMatrix{};
        value_ = Qwen4DenseMatrix{}; z_ = Qwen4DenseMatrix{}; output_ = Qwen4DenseMatrix{};
        cuda_prepare_.reset();
        cuda_gdn_.reset();
        full_gdn_tp2_ = std::move(next);
    }
    void use_cuda_full_gdn_tp2(std::shared_ptr<Qwen4CudaGdnTp2Workspace> workspace = nullptr) {
        auto next = build_cuda_full_gdn_tp2(std::move(workspace));
        commit_cuda_full_gdn_tp2(std::move(next));
    }
    void use_cuda_full_gdn_tp2_layer0() {
        if (layer_ != 0 || gdn_device_ != 0)
            throw std::logic_error("F024B requires aligned GPU0 GDN layer zero");
        use_cuda_full_gdn_tp2();
    }
#endif

#ifdef SM120_F024_TP2_OUTPUT
    // Experimental layer-zero output projection only. The remainder of GDN
    // is still local; this is not a full TP2 GDN implementation.
    void use_cuda_gdn_tp2_output_layer0() {
        if (!is_gdn_ || !cuda_prepare_ || !cuda_gdn_ || gdn_device_ != 0 || tp2_output_ || value_width_%64)
            throw std::logic_error("F024 layer-zero output requires aligned GPU0 GDN");
        auto whole=pack_.packed_q8_rows("text/layers/0/gdn/output",hidden_,value_width_);
        auto left=Qwen4Weights::q8_column_shard(whole,0,value_width_/2);
        auto right=Qwen4Weights::q8_column_shard(whole,value_width_/2,value_width_);
        const auto view=[](const auto& w){return Qwen4Q8Tp2Shard{w.rows,w.columns,w.code_stride,w.scale_stride,w.codes,w.scales};};
        tp2_output_=std::make_unique<Qwen4CudaQ8Tp2>(view(left),view(right));
    }
#ifdef SM120_F024A2_ROWS
    void use_cuda_gdn_tp2_rows_layer0() {
        if (!is_gdn_ || !cuda_prepare_ || !cuda_gdn_ || gdn_device_ != 0 || tp2_output_ || rows_tp2_output_)
            throw std::logic_error("F024A2 requires aligned GPU0 GDN");
        auto weights=pack_.packed_q8_rows("text/layers/0/gdn/output",hidden_,value_width_);
        rows_tp2_output_=std::make_unique<Qwen4CudaQ8RowsTp2>(weights);
        output_=Qwen4DenseMatrix{};
    }
#endif
#endif

    void synchronize_gdn_device() noexcept {
#ifdef SM120_F024B_GDN_TP2
        if (full_gdn_tp2_) full_gdn_tp2_->synchronize();
#endif
#ifdef SM120_F024_TP2_OUTPUT
        if (tp2_output_) tp2_output_->synchronize();
#ifdef SM120_F024A2_ROWS
        if (rows_tp2_output_) rows_tp2_output_->synchronize();
#endif
#endif
        a_.synchronize_device();
        output_.synchronize_device();
        if (cuda_prepare_) cuda_prepare_->synchronize();
        if (cuda_gdn_) cuda_gdn_->synchronize();
    }

    Qwen4CudaGdnPrepare* cuda_gdn_prepare() const noexcept { return cuda_prepare_.get(); }

    void download_convolution_state() {
        if (cuda_prepare_) {
            const auto saved = cuda_prepare_->checkpoint();
            if (saved.size() != conv_history_.size())
                throw std::logic_error("CUDA GDN convolution state size changed");
            std::ranges::copy(saved, conv_history_.begin());
        }
    }

    void upload_convolution_state() {
        if (cuda_prepare_)
            cuda_prepare_->restore(conv_history_);
    }

    Qwen4DeviceActivation resident_gdn_device(Qwen4DeviceActivation input
#ifdef SM120_F007_GDN_ALPHA_TRACE
                                             , size_t position, size_t layer
#endif
    ) {
#ifdef SM120_F024B_GDN_TP2
        if (full_gdn_tp2_) return full_gdn_tp2_->step(input, recurrent_scale());
#endif
        if (!cuda_prepare_ || !cuda_gdn_)
            throw std::logic_error("Qwen4 GDN device path is not configured");
        const std::array weights{&a_, &b_, &query_, &key_, &value_, &z_};
        const auto projections = Qwen4DenseMatrix::project_device_group(weights, input);
#ifdef SM120_F006_VALIDATE
        download_convolution_state();
        const auto host = Qwen4CudaDense::read_device_group(projections);
#ifdef SM120_F017_DIAG_TARGET
        if (layer == 17 && position >= 17 && position <= 18) {
            const auto activation_host = Qwen4CudaDense::read_device_group(std::array{input});
            f017_trace_vector("gpu", position, "hc", activation_host.front());
            f017_trace_vector("gpu", position, "a", host[0]);
            f017_trace_vector("gpu", position, "b", host[1]);
            std::vector<float> qkv;
            for (size_t i = 2; i < 5; ++i) qkv.insert(qkv.end(), host[i].begin(), host[i].end());
            f017_trace_vector("gpu", position, "qkv", qkv);
            f017_trace_vector("gpu", position, "z", host[5]);
        }
#endif
        Qwen4BlockTrace diagnostic;
        diagnostic.gdn_decay = host[0];
        diagnostic.gdn_beta = host[1];
        for (size_t i = 2; i < 5; ++i)
            diagnostic.gdn_qkv.insert(diagnostic.gdn_qkv.end(), host[i].begin(), host[i].end());
        diagnostic.gdn_z = host[5];
        gdn_prepare_state(diagnostic);
        std::vector<float> q(diagnostic.gdn_convolution.begin(), diagnostic.gdn_convolution.begin() + key_width_);
        std::vector<float> k(diagnostic.gdn_convolution.begin() + key_width_, diagnostic.gdn_convolution.begin() + 2 * key_width_);
        normalize_qk(q, k);
        std::vector<float> v(diagnostic.gdn_convolution.end() - value_width_, diagnostic.gdn_convolution.end());
        std::vector<float> alpha(value_heads_);
        std::ranges::transform(diagnostic.gdn_decay, alpha.begin(), [](float x) { return std::exp(x); });
#endif
        const auto prepared = cuda_prepare_->prepare(std::span(projections).first(5));
#ifdef SM120_F007_GDN_ALPHA_TRACE
#ifndef SM120_F006_VALIDATE
#error "SM120_F007_GDN_ALPHA_TRACE requires SM120_F006_VALIDATE"
#endif
        const auto device_trace = cuda_prepare_->alpha_trace();
        const auto bits = [](float x) { return std::bit_cast<uint32_t>(x); };
        for (size_t head = 0; head < value_heads_; ++head) {
#ifdef SM120_F017_DIAG_TARGET
            if (layer != 17 || position < 17 || position > 18) continue;
#endif
            const auto cpu = qwen4_gdn_alpha_host_trace(host[0][head], a_log_[head], dt_bias_[head]);
            const auto& gpu = device_trace[head];
            if (bits(cpu.decay) != bits(diagnostic.gdn_decay[head]) || bits(cpu.alpha) != bits(alpha[head]))
                throw std::logic_error("F007 GDN host trace does not match the F006 host oracle");
            std::fprintf(stderr, "F007_GDN_ALPHA,%zu,%zu,%d,%zu,%08x,%08x,%08x"
                         ",%08x,%08x,%08x,%08x,%08x,%08x,%08x"
                         ",%08x,%08x,%08x,%08x,%08x,%08x,%08x\n",
                         position, layer, input.device, head,
                         bits(host[0][head]), bits(a_log_[head]), bits(dt_bias_[head]),
                         bits(cpu.control), bits(cpu.inner_exp), bits(cpu.correction), bits(cpu.softplus),
                         bits(cpu.scale), bits(cpu.decay), bits(cpu.alpha),
                         bits(gpu.control), bits(gpu.inner_exp), bits(gpu.correction), bits(gpu.softplus),
                         bits(gpu.scale), bits(gpu.decay), bits(gpu.alpha));
        }
#endif
#ifdef SM120_F006_VALIDATE
        const std::array views{prepared.q, prepared.k, prepared.v, prepared.alpha, prepared.beta};
        const auto actual = Qwen4CudaDense::read_device_group(views);
        const std::array expected{q, k, v, alpha, diagnostic.gdn_beta};
        for (size_t n = 0; n < views.size(); ++n) {
            size_t different = 0; float max_abs = 0;
            for (size_t i = 0; i < expected[n].size(); ++i) {
                different += std::bit_cast<uint32_t>(actual[n][i]) != std::bit_cast<uint32_t>(expected[n][i]);
                max_abs = std::max(max_abs, std::abs(actual[n][i] - expected[n][i]));
            }
#ifdef SM120_F017_DIAG_TARGET
            if (layer == 17 && position >= 17 && position <= 18)
                std::cerr << "F017_PREP layer=" << layer << " position=" << position << " stage=" << n
                          << " elements=" << expected[n].size() << " different=" << different
                          << " max_abs=" << max_abs << '\n';
#else
            std::cerr << "F006_PREP stage=" << n << " elements=" << expected[n].size()
                      << " different=" << different << " max_abs=" << max_abs << '\n';
#endif
        }
#endif
        a_.wait_device_consumer(prepared.q);
        const auto recurrent = cuda_gdn_->step_device(prepared.q, prepared.k, prepared.v,
                                                       prepared.alpha, prepared.beta, recurrent_scale());
        cuda_prepare_->wait_for_consumer(recurrent);
        const auto gated = cuda_gdn_->gate_device(recurrent, projections[5]);
#ifdef SM120_F006_VALIDATE
        diagnostic.gdn_recurrent = Qwen4CudaDense::read_device_group(std::array{recurrent}).front();
        gdn_gate(diagnostic);
        const auto actual_gate = Qwen4CudaDense::read_device_group(std::array{gated}).front();
        size_t gate_different = 0; float gate_max = 0;
        for (size_t i = 0; i < actual_gate.size(); ++i) {
            gate_different += std::bit_cast<uint32_t>(actual_gate[i]) != std::bit_cast<uint32_t>(diagnostic.gdn_gated[i]);
            gate_max = std::max(gate_max, std::abs(actual_gate[i] - diagnostic.gdn_gated[i]));
        }
#ifdef SM120_F017_DIAG_TARGET
        if (layer == 17 && position >= 17 && position <= 18)
#endif
        std::cerr << "F006_GATE elements=" << actual_gate.size() << " different=" << gate_different
                  << " max_abs=" << gate_max << '\n';
#endif
        a_.wait_device_consumer(gated);
        Qwen4DeviceActivation output;
#ifdef SM120_F024A2_ROWS
        if (rows_tp2_output_) output=rows_tp2_output_->project(gated);
        else
#endif
#ifdef SM120_F024_TP2_OUTPUT
        if (tp2_output_) {
#ifdef SM120_F024A_ROUTE_TRACE
            const std::array reference_weights{&output_};
            const auto reference=Qwen4DenseMatrix::project_device_group(reference_weights,gated).front();
            const auto historical=qwen4_download_activation(reference);
            const auto diagnostic_input=qwen4_download_activation(gated);
#endif
            const auto candidate=tp2_output_->project(gated);
            output=candidate.rounded;
#ifdef SM120_F024A_ROUTE_TRACE
            const auto sums=qwen4_download_activation(candidate.sum);
            const auto rounded=qwen4_download_activation(candidate.rounded);
            size_t changed=0;
            for(size_t i=0;i<rounded.size();++i) if(std::bit_cast<uint32_t>(historical[i])!=std::bit_cast<uint32_t>(rounded[i])) {
                ++changed;
                const auto weights=pack_.packed_q8_rows("text/layers/0/gdn/output",hidden_,value_width_);
                double partial[2]{};
                for(size_t c=0;c<value_width_;++c){const size_t s=i*weights.scale_stride+2*(c/32);const uint16_t bits=uint16_t(weights.scales[s])|(uint16_t(weights.scales[s+1])<<8);
                    partial[c/(value_width_/2)]+=double(std::bit_cast<int8_t>(weights.codes[i*weights.code_stride+c]))*double(std::bit_cast<_Float16>(bits))*double(diagnostic_input[c]);}
                std::cerr << "PROJECTION row=" << i << " fp32=" << std::setprecision(9) << sums[i]
                          << " tp_bf16=" << rounded[i] << " historical_bf16=" << historical[i]
                          << std::setprecision(17) << " fp64_rank0=" << partial[0] << " fp64_rank1=" << partial[1]
                          << " fp64_sum=" << partial[0]+partial[1] << '\n';
            }
            std::cerr << "PROJECTION changed=" << changed << '\n';
#endif
        }
        else
#endif
        {
            const std::array output_weights{&output_};
            output=Qwen4DenseMatrix::project_device_group(output_weights, gated).front();
        }
        cuda_gdn_->wait_for_consumer(output);
        return output;
    }

#ifdef SM120_F015_LAYER_GRAPH
    void capture_join_gdn(void* root) {
        a_.capture_join(root);
        output_.capture_join(root);
        cuda_prepare_->capture_join(root);
        cuda_gdn_->capture_join(root);
    }
#endif
    void finish_gdn_device(Qwen4DeviceActivation consumer) {
#ifdef SM120_F024B_GDN_TP2
        if (full_gdn_tp2_) {full_gdn_tp2_->wait_for_consumer(consumer);return;}
#endif
#ifdef SM120_F024A2_ROWS
        if (rows_tp2_output_) {rows_tp2_output_->wait_for_consumer(consumer);return;}
#endif
#ifdef SM120_F024_TP2_OUTPUT
        if (tp2_output_) {tp2_output_->wait_for_consumers(consumer,consumer);return;}
#endif
        output_.wait_device_consumer(consumer);
    }

    Qwen4CudaGdn* cuda_recurrence() const noexcept { return cuda_gdn_.get(); }

#ifdef SM120_F023D5_TREE
    struct GdnTreeBatch {
        std::vector<std::vector<float>> outputs;
        Qwen4GdnTreeHostResult states;
    };
    struct GdnTreeDeviceBatch {
        Qwen4DeviceActivation output;
        Qwen4GdnTreeHostResult states;
    };
    GdnTreeDeviceBatch tree_gdn_batch_device(std::span<const int> parents, Qwen4DeviceActivation input) {
        if (!cuda_prepare_ || !cuda_gdn_ || parents.empty() || !input.data || !input.ready ||
            input.device != gdn_device_ || input.size != parents.size()*hidden_)
            throw std::invalid_argument("invalid device GDN tree batch");
        auto history = cuda_prepare_->checkpoint_device();
        auto state = cuda_gdn_->checkpoint_device();
        if (!history || !state) throw std::runtime_error("GDN tree prefix snapshot pool exhausted");
        const auto resident = cuda_prepare_->tree_weights();
        const Qwen4GdnTreeDeviceWeights tree_weights{resident.device, resident.convolution, resident.scale,
                                                       resident.bias, cuda_gdn_->tree_norm(gdn_device_)};
        const auto create = [&] { return std::make_unique<Qwen4GdnTreeResident>(
            gdn_device_,key_heads_,dk_,value_heads_,value_width_,taps_,epsilon_,tree_weights); };
        if (!tree_resident_) tree_resident_ = create();
        const std::array weights{&a_, &b_, &query_, &key_, &value_, &z_};
        const std::array output_weights{&output_};
        try {
            const auto projections = Qwen4DenseMatrix::project_device_batch(weights, input, parents.size());
            Qwen4GdnTreeDeviceResult result;
            try { result = tree_resident_->run_device(parents, projections, history, state); }
            catch (const Qwen4GdnTreePoolExhausted&) {
                tree_resident_ = create();
                result = tree_resident_->run_device(parents, projections, history, state);
            }
            a_.wait_device_consumer(result.gated);
            const auto projected = Qwen4DenseMatrix::project_device_batch(output_weights, result.gated, parents.size());
            if (projected.size()!=1) throw std::runtime_error("invalid device GDN projection count");
            tree_resident_->wait_for_consumer(projected.front());
            return {projected.front(), std::move(result.states)};
        } catch (...) {
            a_.synchronize_device();
            if (tree_resident_) tree_resident_->synchronize();
            output_.synchronize_device();
            throw;
        }
    }
    void finish_gdn_tree_device(Qwen4DeviceActivation consumer) { output_.wait_device_consumer(consumer); }

    GdnTreeBatch tree_gdn_batch(std::span<const int> parents,
                                 std::span<const std::vector<float>> activations) {
        if (!cuda_prepare_ || !cuda_gdn_ || parents.empty() || activations.size() != parents.size())
            throw std::invalid_argument("invalid GDN tree batch");
        std::vector<float> flat;
        flat.reserve(activations.size() * hidden_);
        for (const auto& row : activations) {
            if (row.size() != hidden_) throw std::invalid_argument("invalid tree activation width");
            flat.insert(flat.end(), row.begin(), row.end());
        }
        const std::array weights{&a_, &b_, &query_, &key_, &value_, &z_};
        if (gdn_device_ < 0) throw std::logic_error("GDN tree has no owning device");
        Qwen4GdnTreeHostResult tree;
        Qwen4DeviceSnapshotPtr history, state;
        if (!std::getenv("SM120_F023D9A_HOST_ROOT")) {
            try {
                history = cuda_prepare_->checkpoint_device();
                state = cuda_gdn_->checkpoint_device();
            } catch (const Qwen4SnapshotAllocationFailure&) {
                history.reset();
                state.reset();
            }
        }
        const std::array output_weights{&output_};
        std::vector<std::vector<float>> output;
        if (history && state) {
            const auto resident = cuda_prepare_->tree_weights();
            const Qwen4GdnTreeDeviceWeights tree_weights{resident.device, resident.convolution, resident.scale,
                                                          resident.bias, cuda_gdn_->tree_norm(gdn_device_)};
            const auto create = [&] { return std::make_unique<Qwen4GdnTreeResident>(
                gdn_device_,key_heads_,dk_,value_heads_,value_width_,taps_,epsilon_,tree_weights); };
            if (!tree_resident_) tree_resident_ = create();
            try {
                const auto projections = Qwen4DenseMatrix::project_host_batch_device(weights, flat, parents.size());
                Qwen4GdnTreeDeviceResult resident_result;
                try {
                    resident_result = tree_resident_->run_device(parents, projections, history, state);
                } catch (const Qwen4GdnTreePoolExhausted&) {
                    tree_resident_ = create();
                    resident_result = tree_resident_->run_device(parents, projections, history, state);
                }
                a_.wait_device_consumer(resident_result.gated);
                const auto projected = Qwen4DenseMatrix::project_device_batch(output_weights, resident_result.gated, parents.size());
                tree_resident_->wait_for_consumer(projected.front());
                output = Qwen4CudaDense::read_device_group(projected);
                tree = std::move(resident_result.states);
            } catch (...) {
                a_.synchronize_device();
                if (tree_resident_) tree_resident_->synchronize();
                output_.synchronize_device();
                throw;
            }
        } else {
            // Pool exhaustion preserves the pre-existing host fallback.
            const auto projections = Qwen4DenseMatrix::forward_group(weights, flat, parents.size());
            const auto history_host = cuda_prepare_->checkpoint();
            const auto state_host = cuda_gdn_->checkpoint();
            tree = qwen4_gdn_tree_host(gdn_device_, key_heads_, dk_, value_heads_, value_width_, taps_, epsilon_,
                                       parents, projections, convolution_, a_log_, dt_bias_, norm_, history_host, state_host);
            output = Qwen4DenseMatrix::forward_group(output_weights, tree.gated, parents.size());
        }
        if (output.size() != 1 || output[0].size() != parents.size() * hidden_)
            throw std::runtime_error("invalid GDN tree output projection");
        std::vector<std::vector<float>> rows;
        rows.reserve(parents.size());
        for (size_t i = 0; i < parents.size(); ++i)
            rows.emplace_back(output[0].begin()+i*hidden_, output[0].begin()+(i+1)*hidden_);
        return {std::move(rows), std::move(tree)};
    }
#endif

    // Independent recurrent state for the experimental layer-zero tree path.
    // Parent states are replayed in node order; the live target is never mutated.
    struct GdnTreeContext {
        std::unique_ptr<Qwen4CudaGdn> recurrent;
        std::unique_ptr<Qwen4CudaGdnPrepare> prepare;
        Qwen4DeviceSnapshotPtr root_recurrent, root_convolution;
        std::vector<Qwen4DeviceSnapshotPtr> recurrent_nodes, convolution_nodes;
    };

    GdnTreeContext make_gdn_tree_context(int device) {
        if (!cuda_prepare_ || !cuda_gdn_ || !is_gdn_)
            throw std::logic_error("GDN tree requires a resident GDN block");
        GdnTreeContext tree;
        tree.root_recurrent = cuda_gdn_->checkpoint_device();
        tree.root_convolution = cuda_prepare_->checkpoint_device();
        if (!tree.root_recurrent || !tree.root_convolution)
            throw std::runtime_error("GDN tree prefix snapshot pool exhausted");
        tree.recurrent = std::make_unique<Qwen4CudaGdn>(device, key_heads_, value_heads_, dk_, dv_);
        tree.prepare = std::make_unique<Qwen4CudaGdnPrepare>(device, key_heads_, dk_, value_width_,
                                                            taps_, convolution_, a_log_, dt_bias_);
        tree.recurrent->prepare_output(norm_, epsilon_);
        return tree;
    }

    Qwen4DeviceActivation tree_gdn_device(GdnTreeContext& tree, int parent, Qwen4DeviceActivation input) {
        if (parent < -1 || (parent >= 0 && static_cast<size_t>(parent) >= tree.recurrent_nodes.size()))
            throw std::invalid_argument("invalid GDN tree parent");
        const auto& recurrent = parent < 0 ? tree.root_recurrent : tree.recurrent_nodes[parent];
        const auto& convolution = parent < 0 ? tree.root_convolution : tree.convolution_nodes[parent];
        tree.recurrent->restore_device(recurrent);
        tree.prepare->restore_device(convolution);
        const std::array weights{&a_, &b_, &query_, &key_, &value_, &z_};
        const auto projections = Qwen4DenseMatrix::project_device_group(weights, input);
        const auto prepared = tree.prepare->prepare(std::span(projections).first(5));
        a_.wait_device_consumer(prepared.q);
        const auto state_output = tree.recurrent->step_device(prepared.q, prepared.k, prepared.v,
                                                               prepared.alpha, prepared.beta, recurrent_scale());
        tree.prepare->wait_for_consumer(state_output);
        const auto gated = tree.recurrent->gate_device(state_output, projections[5]);
        a_.wait_device_consumer(gated);
        const std::array output_weights{&output_};
        const auto output = Qwen4DenseMatrix::project_device_group(output_weights, gated).front();
        tree.recurrent->wait_for_consumer(output);
        auto next_recurrent = tree.recurrent->checkpoint_device();
        auto next_convolution = tree.prepare->checkpoint_device();
        if (!next_recurrent || !next_convolution)
            throw std::runtime_error("GDN tree node snapshot pool exhausted");
        tree.recurrent_nodes.push_back(std::move(next_recurrent));
        tree.convolution_nodes.push_back(std::move(next_convolution));
        return output;
    }

    std::span<std::byte> convolution_state() {
        return std::as_writable_bytes(std::span(conv_history_));
    }

    void use_cuda_recurrence(int device) {
        if (!is_gdn_ || cuda_gdn_)
            throw std::logic_error("expected a fresh GDN block");
        cuda_gdn_ = std::make_unique<Qwen4CudaGdn>(device, key_heads_, value_heads_, dk_, dv_);
        std::vector<float>().swap(state_);
    }
#endif

    // The returned spans are valid while this block instance remains alive.
    std::vector<std::span<std::byte>> transaction_state() {
#ifdef SM120_QWEN4_CUDA
        if (cuda_gdn_)
            throw std::logic_error("Use Qwen4Graph::checkpoint for CUDA GDN transactions");
#endif
        return {std::as_writable_bytes(std::span(state_)),
                std::as_writable_bytes(std::span(conv_history_))};
    }

    // Commit the output of either sublayer to each stream using its own injection gate.
    void combine(std::span<float> residual, std::span<const float> injection,
                 std::span<const float> output) const {
        if (residual.size() != streams_ * hidden_ || injection.size() != streams_ || output.size() != hidden_)
            throw std::runtime_error("invalid Qwen4 residual geometry");
#ifdef SM120_QWEN4_CUDA
        if (cuda_hc_) {
            cuda_hc_->combine(residual, injection, output);
            return;
        }
#endif
        for (size_t stream = 0; stream < streams_; ++stream) {
            for (size_t h = 0; h < hidden_; ++h) {
                const size_t i = stream * hidden_ + h;
                residual[i] = bf16(residual[i] + injection[stream] * output[h]);
            }
        }
    }

    bool is_gdn() const noexcept { return is_gdn_; }

    std::vector<float> embed(uint64_t token) {
        auto row = pack_.embedding_row(token);
        for (auto& x : row)
            x = bf16(x);
        std::vector<float> residual;
        residual.reserve(hidden_ * streams_);
        for (size_t stream = 0; stream < streams_; ++stream)
            residual.insert(residual.end(), row.begin(), row.end());
        return residual;
    }

    template<class Attention>
    Qwen4BlockTrace step_residual(std::vector<float> residual, Attention&& attention) {
        auto trace = prepare_attention(std::move(residual));
        if (is_gdn_) {
            qwen4_profile::Scope phase("gdn");
            gdn_prepare(trace);
            recurrent(trace);
            gdn_finish(trace);
        } else
            trace.gdn_output = attention(trace.attention_input);
        prepare_ffn(trace);
        return trace;
    }

#ifdef SM120_QWEN4_CUDA
    template<class Attention>
    std::vector<Qwen4BlockTrace> step_qsa_chunk(std::span<std::vector<float>> residuals, Attention&& attention) {
        std::vector<Qwen4BlockTrace> traces;
        std::vector<std::vector<float>> inputs;
        traces.reserve(residuals.size());
        inputs.reserve(residuals.size());
        for (auto& residual : residuals) {
            auto& trace = traces.emplace_back(prepare_attention(std::move(residual)));
            inputs.push_back(std::move(trace.attention_input));
        }
        auto outputs = attention(inputs);
        for (size_t i = 0; i < traces.size(); ++i) {
            traces[i].attention_input = std::move(inputs[i]);
            traces[i].gdn_output = std::move(outputs[i]);
            prepare_ffn(traces[i]);
        }
        return traces;
    }

#ifdef SM120_F017_DEVICE_GDN
    // Preserve the single-token resident QSA arithmetic and cache updates in chunked prefill.
    template<class Attention>
    std::vector<Qwen4BlockTrace> step_qsa_resident_chunk(std::span<std::vector<float>> residuals,
                                                          Attention&& attention) {
        if (!cuda_hc_ || residuals.size() < 2)
            throw std::invalid_argument("F018 requires resident QSA and HC");
        std::vector<Qwen4BlockTrace> traces;
        traces.reserve(residuals.size());
        for (auto& input : residuals) {
            auto& hc = cuda_residual();
            hc.upload_residual(input);
            auto& trace = traces.emplace_back();
            attention(hc);
            trace.attention_residual = hc.download_residual();
            mix(true, trace.attention_residual, trace.ffn_input, trace.ffn_inject);
        }
        return traces;
    }

    std::vector<Qwen4BlockTrace> step_gdn_resident_chunk(std::span<std::vector<float>> residuals,
                                                          [[maybe_unused]] size_t position,
                                                          [[maybe_unused]] size_t layer) {
        if (!cuda_prepare_ || !cuda_gdn_ || !cuda_hc_ || residuals.size() < 2)
            throw std::invalid_argument("F017 requires resident GDN and HC");
        qwen4_profile::Scope phase("gdn-resident-chunk");
        std::vector<Qwen4BlockTrace> traces;
        traces.reserve(residuals.size());
        size_t token_offset = 0;
        for (auto& input : residuals) {
            auto& hc = cuda_residual();
            hc.upload_residual(input);
            const auto activation = hc.mix_device(false);
            const auto attention = resident_gdn_device(activation
#ifdef SM120_F007_GDN_ALPHA_TRACE
                                                        , position + token_offset, layer
#endif
            );
            ++token_offset;
            hc.combine_device(attention);
            auto& trace = traces.emplace_back();
            trace.attention_residual = hc.download_residual();
            mix(true, trace.attention_residual, trace.ffn_input, trace.ffn_inject);
        }
        return traces;
    }
#endif

    std::vector<Qwen4BlockTrace> step_gdn_chunk(std::span<std::vector<float>> residuals,
                                                 [[maybe_unused]] size_t position = 0,
                                                 [[maybe_unused]] size_t layer = 0) {
        if (!cuda_gdn_ || residuals.size() < 2)
            throw std::invalid_argument("expected multiple residuals and CUDA GDN placement");
        if (std::ranges::any_of(residuals, [&](const auto& residual) {
                return residual.size() != hidden_ * streams_;
            }))
            throw std::invalid_argument("invalid Qwen4 input residual geometry");

        const size_t tokens = residuals.size();
        std::vector<Qwen4BlockTrace> traces;
        traces.reserve(tokens);
        std::vector<float> q(tokens * key_width_), k(q.size()), v(tokens * value_width_);
        std::vector<float> alpha(tokens * value_heads_), beta(alpha.size());
        for (auto& residual : residuals)
            traces.push_back(prepare_attention(std::move(residual)));
        if (grouped_q8_) {
            qwen4_profile::Scope phase("gdn-projection-batch");
            const std::array weights{&a_, &b_, &query_, &key_, &value_, &z_};
            std::vector<float> input;
            input.reserve(tokens * hidden_);
            for (const auto& trace : traces)
                input.insert(input.end(), trace.attention_input.begin(), trace.attention_input.end());
            auto projections = Qwen4DenseMatrix::forward_group(weights, input, tokens);
            const auto copy = [&](size_t matrix, size_t token, std::vector<float>& output) {
                const auto width = projections[matrix].size() / tokens;
                auto row = std::span(projections[matrix]).subspan(token * width, width);
                output.insert(output.end(), row.begin(), row.end());
            };
            for (size_t i = 0; i < tokens; ++i) {
                auto& trace = traces[i];
                copy(0, i, trace.gdn_decay);
                copy(1, i, trace.gdn_beta);
                trace.gdn_qkv.reserve(conv_width_);
                for (size_t term = 2; term < 5; ++term)
                    copy(term, i, trace.gdn_qkv);
                copy(5, i, trace.gdn_z);
            }
        }
        for (size_t i = 0; i < tokens; ++i) {
            qwen4_profile::Scope phase("gdn");
            auto& trace = traces[i];
#ifdef SM120_F017_DIAG_TARGET
            if (grouped_q8_ && layer == 17 && position + i >= 17 && position + i <= 18) {
                f017_trace_vector("host", position + i, "hc", trace.attention_input);
                f017_trace_vector("host", position + i, "a", trace.gdn_decay);
                f017_trace_vector("host", position + i, "b", trace.gdn_beta);
                f017_trace_vector("host", position + i, "qkv", trace.gdn_qkv);
                f017_trace_vector("host", position + i, "z", trace.gdn_z);
            }
#endif
            if (grouped_q8_)
                gdn_prepare_state(trace);
            else
                gdn_prepare(trace);
            const auto convolution = std::span(trace.gdn_convolution);
            const auto token_q = std::span(q).subspan(i * key_width_, key_width_);
            const auto token_k = std::span(k).subspan(i * key_width_, key_width_);
            std::ranges::copy(convolution.first(key_width_), token_q.begin());
            std::ranges::copy(convolution.subspan(key_width_, key_width_), token_k.begin());
            normalize_qk(token_q, token_k);
            std::ranges::copy(convolution.last(value_width_), v.begin() + i * value_width_);
            std::ranges::transform(trace.gdn_decay, alpha.begin() + i * value_heads_,
                                   [](float decay) { return std::exp(decay); });
            std::ranges::copy(trace.gdn_beta, beta.begin() + i * value_heads_);
        }
        std::vector<float> recurrent_output;
        {
            qwen4_profile::Scope phase("gdn-chunk");
            recurrent_output = cuda_gdn_->step_chunk(tokens, q, k, v, alpha, beta, recurrent_scale());
        }
        for (size_t i = 0; i < tokens; ++i) {
            qwen4_profile::Scope phase("gdn");
            auto& trace = traces[i];
            const auto output = std::span(recurrent_output).subspan(i * value_width_, value_width_);
            trace.gdn_recurrent.assign(output.begin(), output.end());
            if (grouped_q8_)
                gdn_gate(trace);
            else
                gdn_finish(trace);
        }
        if (grouped_q8_) {
            qwen4_profile::Scope phase("gdn-projection-batch");
            const std::array weights{&output_};
            std::vector<float> input;
            input.reserve(tokens * value_width_);
            for (const auto& trace : traces)
                input.insert(input.end(), trace.gdn_gated.begin(), trace.gdn_gated.end());
            auto projections = Qwen4DenseMatrix::forward_group(weights, input, tokens);
            for (size_t i = 0; i < tokens; ++i) {
                auto row = std::span(projections.front()).subspan(i * hidden_, hidden_);
                traces[i].gdn_output.assign(row.begin(), row.end());
            }
        }
        for (auto& trace : traces)
            prepare_ffn(trace);
        return traces;
    }
#endif

    Qwen4BlockTrace step(uint64_t token) {
        auto residual = embed(token);
        std::vector<float> embedding(residual.begin(), residual.begin() + hidden_);
        auto trace = step_residual(std::move(residual), [](auto) -> std::vector<float> {
            throw std::logic_error("QSA mixer is required for this block");
        });
        trace.embedding = std::move(embedding);
        return trace;
    }
};

using Qwen4FirstBlock = Qwen4Block;

} // namespace sm120
