#include "../runtime/qwen.hpp"
#include <iostream>

struct Fixture {
    bool active_attention = false;
    double number(const std::string& k, double fallback) const {
        if (k == "hidden_size" || k == "head_dim" || k == "intermediate_size") return 2;
        if (k == "num_hidden_layers" || k == "num_attention_heads" || k == "num_key_value_heads") return 1;
        if (k == "vocab_size" || k == "max_position_embeddings") return 3;
        return fallback;
    }
    sm120::Vector tensor(const std::string& name, const std::vector<size_t>& s) const {
        if (name == "model.embed_tokens.weight" || name == "lm_head.weight") return {1,0,0,1,-1,0};
        if (active_attention && (name.ends_with("v_proj.weight") || name.ends_with("o_proj.weight")))
            return {1,0,0,1};
        size_t n = 1;
        for (auto x : s) n *= x;
        return sm120::Vector(n, s.size() == 1 ? 1 : 0);
    }
};

int main() {
    sm120::Qwen q(Fixture{}, 2);
    auto a = q.step(0);
    auto b = q.step(1);
    if (std::abs(a[0]-std::sqrt(2.0)) > 1e-5 || a[1] != 0 ||
        std::abs(b[1]-std::sqrt(2.0)) > 1e-5 || b[0] != 0) return 1;
    try { q.step(2); return 1; } catch (const std::runtime_error&) {}
    sm120::Qwen attention(Fixture{true}, 2);
    attention.step(0, false);
    auto mixed = attention.step(1);
    // Q and K are zero, so the second token attends uniformly to both values.
    double v = 1 / std::sqrt(0.5 + 1e-6);
    double x = v / 2, y = 1 + x;
    double rms = std::sqrt((x*x + y*y)/2 + 1e-6);
    if (std::abs(mixed[0] - x/rms) > 1e-5 || std::abs(mixed[1] - y/rms) > 1e-5) return 1;
    sm120::PagedKV kv;
    kv.configure(2, 17);
    for (size_t t = 0; t < 17; ++t) kv.append({float(t), 1}, {float(t+100), -1});
    if (kv.key(15)[0] != 15 || kv.key(16)[0] != 16 || kv.value(16)[0] != 116) return 1;
    std::cout << "synthetic forward, decode and context bound PASS\n";
}
