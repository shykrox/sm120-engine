#pragma once
#include "../memory/paged_kv.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace sm120 {
using Vector = std::vector<float>;
using Projection = Vector (*)(const Vector&, const Vector&, size_t);

struct Config {
    size_t hidden, intermediate, layers, heads, kv_heads, dim, vocab, context;
    double epsilon, theta;

    template<class Model> static Config read(const Model& m) {
        auto size = [&](const char* key) {
            double n = m.number(key, 0);
            if (!(n >= 1 && n <= 1048576 && std::floor(n) == n))
                throw std::runtime_error(std::string("Invalid dimension: ") + key);
            return static_cast<size_t>(n);
        };
        return {size("hidden_size"), size("intermediate_size"), size("num_hidden_layers"),
                size("num_attention_heads"), size("num_key_value_heads"), size("head_dim"),
                size("vocab_size"), size("max_position_embeddings"),
                m.number("rms_norm_eps", 1e-6), m.number("rope_theta", 1000000)};
    }
};

inline Vector linear(const Vector& x, const Vector& w, size_t rows) {
    Vector y(rows);
    #pragma omp parallel for if(rows * x.size() >= 1048576)
    for (size_t r = 0; r < rows; ++r) {
        double dot = 0;
        #pragma omp simd reduction(+:dot)
        for (size_t i = 0; i < x.size(); ++i)
            dot += double(w[r * x.size() + i]) * x[i];
        y[r] = static_cast<float>(dot);
    }
    return y;
}

inline void norm(float* x, size_t n, const Vector& weight, double eps) {
    double sum = 0;
    for (size_t i = 0; i < n; ++i) sum += double(x[i]) * x[i];
    double inv = 1 / std::sqrt(sum / n + eps);
    for (size_t i = 0; i < n; ++i) x[i] = float(x[i] * inv * weight[i]);
}

inline void rope(float* x, size_t dim, size_t pos, double theta) {
    const size_t half = dim / 2;
    for (size_t i = 0; i < half; ++i) {
        double angle = pos / std::pow(theta, double(i) / half);
        float a = x[i], b = x[i + half];
        x[i] = float(a * std::cos(angle) - b * std::sin(angle));
        x[i + half] = float(b * std::cos(angle) + a * std::sin(angle));
    }
}

using PackedProjection = Vector (*)(const Vector&, const std::string&, size_t);

class Qwen {
    struct Matrix {
        std::string name;
        Vector weight;
    };
    struct Layer {
        Vector pre, post, qnorm, knorm;
        Matrix q, k, v, o, gate, up, down;
        PagedKV cache;
    };
    Config c;
    Projection project, project_head;
    PackedProjection packed;
    const bool unpacked_head;
    size_t pos = 0;
    bool usable = true;
    Vector embedding, final_norm, head;
    std::vector<Layer> layers;

    Vector apply(const Vector& x, const Matrix& matrix, size_t rows) const {
        return packed ? packed(x, matrix.name, rows) : project(x, matrix.weight, rows);
    }

public:
    template<class Model> explicit Qwen(const Model& m, size_t budget, Projection projection = linear,
                                          Projection head_projection = nullptr,
                                          PackedProjection packed_projection = nullptr)
        : c(Config::read(m)), project(projection),
          project_head(head_projection ? head_projection : projection),
          packed(packed_projection), unpacked_head(head_projection != nullptr) {
        if (c.heads % c.kv_heads || c.dim % 2 || !(c.epsilon > 0) || !(c.theta > 0) ||
            !std::isfinite(c.epsilon) || !std::isfinite(c.theta) || !budget)
            throw std::runtime_error("Invalid Qwen configuration");
        c.context = std::min(c.context, budget);
        embedding = m.tensor("model.embed_tokens.weight", {c.vocab, c.hidden});
        final_norm = m.tensor("model.norm.weight", {c.hidden});
        const bool tied = m.number("tie_word_embeddings", 0);
        if (packed && tied) throw std::runtime_error("Packed weights require an untied head");
        if (!tied && (!packed || unpacked_head))
            head = m.tensor("lm_head.weight", {c.vocab, c.hidden});
        layers.reserve(c.layers);
        for (size_t i = 0; i < c.layers; ++i) {
            std::string p = "model.layers." + std::to_string(i) + ".";
            auto w = [&](std::string key, std::vector<size_t> shape) {
                return m.tensor(p + key + ".weight", shape);
            };
            auto matrix = [&](const char* key, std::vector<size_t> shape) {
                Matrix result{p + key + ".weight", {}};
                if (!packed) result.weight = m.tensor(result.name, shape);
                return result;
            };
            Layer l;
            l.pre = w("input_layernorm", {c.hidden});
            l.post = w("post_attention_layernorm", {c.hidden});
            l.q = matrix("self_attn.q_proj", {c.heads * c.dim, c.hidden});
            l.k = matrix("self_attn.k_proj", {c.kv_heads * c.dim, c.hidden});
            l.v = matrix("self_attn.v_proj", {c.kv_heads * c.dim, c.hidden});
            l.o = matrix("self_attn.o_proj", {c.hidden, c.heads * c.dim});
            l.qnorm = w("self_attn.q_norm", {c.dim});
            l.knorm = w("self_attn.k_norm", {c.dim});
            l.gate = matrix("mlp.gate_proj", {c.intermediate, c.hidden});
            l.up = matrix("mlp.up_proj", {c.intermediate, c.hidden});
            l.down = matrix("mlp.down_proj", {c.hidden, c.intermediate});
            l.cache.configure(c.kv_heads * c.dim, c.context);
            layers.push_back(std::move(l));
        }
    }

    Vector step(size_t token, bool logits = true) {
        if (!usable || token >= c.vocab || pos >= c.context)
            throw std::runtime_error("Invalid token, context exhausted, or sequence failed");
        usable = false;
        Vector x(embedding.begin() + token*c.hidden, embedding.begin() + (token+1)*c.hidden);
        for (auto& l : layers) {
            Vector a = x;
            norm(a.data(), c.hidden, l.pre, c.epsilon);
            Vector q = apply(a, l.q, c.heads*c.dim);
            Vector k = apply(a, l.k, c.kv_heads*c.dim);
            Vector v = apply(a, l.v, c.kv_heads*c.dim);
            for (size_t h = 0; h < c.kv_heads; ++h) {
                norm(k.data()+h*c.dim, c.dim, l.knorm, c.epsilon);
                rope(k.data()+h*c.dim, c.dim, pos, c.theta);
            }
            l.cache.append(k, v);
            Vector output(q.size()), scores(pos+1);
            for (size_t h = 0; h < c.heads; ++h) {
                float* query = q.data()+h*c.dim;
                norm(query, c.dim, l.qnorm, c.epsilon);
                rope(query, c.dim, pos, c.theta);
                size_t kv = h / (c.heads / c.kv_heads) * c.dim;
                for (size_t t = 0; t <= pos; ++t) {
                    const float* key = l.cache.key(t)+kv;
                    scores[t] = float(std::inner_product(query, query+c.dim, key, 0.0) / std::sqrt(double(c.dim)));
                }
                float max = *std::max_element(scores.begin(), scores.end());
                double total = 0;
                for (float& s : scores) { s = std::exp(s-max); total += s; }
                for (size_t d = 0; d < c.dim; ++d) {
                    double y = 0;
                    for (size_t t = 0; t <= pos; ++t)
                        y += double(scores[t]) * l.cache.value(t)[kv+d];
                    output[h*c.dim+d] = float(y/total);
                }
            }
            a = apply(output, l.o, c.hidden);
            for (size_t i = 0; i < x.size(); ++i) x[i] += a[i];
            a = x;
            norm(a.data(), c.hidden, l.post, c.epsilon);
            Vector gate = apply(a, l.gate, c.intermediate);
            Vector up = apply(a, l.up, c.intermediate);
            for (size_t i = 0; i < gate.size(); ++i)
                gate[i] = (gate[i] / (1 + std::exp(-gate[i]))) * up[i];
            a = apply(gate, l.down, c.hidden);
            for (size_t i = 0; i < x.size(); ++i) x[i] += a[i];
        }
        Vector y;
        if (logits) {
            norm(x.data(), c.hidden, final_norm, c.epsilon);
            y = packed && !unpacked_head ? packed(x, "lm_head.weight", c.vocab)
                 : project_head(x, head.empty() ? embedding : head, c.vocab);
            for (float value : y)
                if (!std::isfinite(value)) throw std::runtime_error("Non-finite logit");
        }
        ++pos;
        usable = true;
        return y;
    }
};
}
