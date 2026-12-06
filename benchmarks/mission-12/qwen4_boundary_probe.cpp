#include "runtime/qwen4_inference.hpp"
#include "qwen4_hc_replay.hpp"

#include <iomanip>
#include <iostream>

namespace {

template<class T>
void field(std::string_view name, const std::vector<T>& values) {
    std::cout << ",\"" << name << "\":[";
    for (size_t i = 0; i < values.size(); ++i)
        std::cout << (i ? "," : "") << values[i];
    std::cout << ']';
}

void native(sm120::Qwen4Weights& pack, int argc, char** argv) {
    sm120::Qwen4CpuGraph graph(pack, 5);
    for (int i = 3; i < argc; ++i) {
        const auto token = std::stoull(argv[i]);
        graph.step(token, [&](size_t layer, const auto&, const auto& moe, const auto& output) {
            if (layer < 2)
                return;
            std::cout << "{\"position\":" << graph.position() << ",\"layer\":" << layer;
            field("experts", moe.expert_ids);
            field("residual", output);
            std::cout << "}\n";
        });
    }
}

void decay_control(sm120::Qwen4Weights& pack, uint64_t token) {
    sm120::Qwen4Block block(pack);
    const auto trace = block.step(token);
    const auto hidden = pack.hidden_size();
    const auto heads = trace.gdn_decay.size();
    const std::string base = "text/layers/0/gdn/";
    const auto weights = pack.q8_rows(base + "a_projection", heads, hidden);
    const auto bias = pack.dense(base + "dt_bias", std::array{heads}, "fp32");
    const auto logs = pack.dense(base + "a_log", std::array{heads}, "fp32");
    for (size_t head = 0; head < heads; ++head) {
        const auto row = std::span(weights).subspan(head * hidden, hidden);
        const float sum = std::inner_product(row.begin(), row.end(), trace.attention_input.begin(), 0.0F);
        const uint32_t bits = std::bit_cast<uint32_t>(sum);
        const float score = std::bit_cast<float>((bits + 0x7fffU + ((bits >> 16) & 1U)) & 0xffff0000U);
        const float control = score + bias[head];
        const float exponential = std::exp(-std::abs(control));
        const float logarithm = std::log1p(exponential);
        const float softplus = std::max(control, 0.0F) + logarithm;
        const float scale = std::exp(logs[head]);
        const float decay = -scale * softplus;
        if (decay != trace.gdn_decay[head])
            throw std::runtime_error("decay arithmetic probe differs from native graph");
        std::cout << "{\"head\":" << head << ",\"projection\":" << score
                  << ",\"control\":" << control << ",\"exp_of_control\":" << exponential
                  << ",\"log1p\":" << logarithm << ",\"softplus\":" << softplus
                  << ",\"exp_of_a_log\":" << scale << ",\"decay\":" << decay << "}\n";
    }
}

void replay(sm120::Qwen4Weights& pack, size_t layer, std::string_view arithmetic) {
    const auto width = pack.hidden_size() * pack.configuration().at("hc_count").integer();
    sm120::Qwen4Block block(pack, layer);
    sm120::Qwen4Experts experts(pack, layer);
    std::unique_ptr<sm120::Qwen4Qsa> qsa;
    if (!block.is_gdn())
        qsa = std::make_unique<sm120::Qwen4Qsa>(pack, layer);
    std::optional<qwen4_boundary::HcReplay> hc;
    if (!arithmetic.empty()) {
        if (block.is_gdn())
            throw std::invalid_argument("the HC arithmetic ablation requires a QSA layer");
        using qwen4_boundary::HcArithmetic;
        if (arithmetic == "native_hc")
            hc.emplace(pack, layer, HcArithmetic::native);
        else if (arithmetic == "hc_double_sum")
            hc.emplace(pack, layer, HcArithmetic::double_sum);
        else if (arithmetic == "hc_small_batch_approx")
            hc.emplace(pack, layer, HcArithmetic::small_batch);
        else
            throw std::invalid_argument("unsupported HC arithmetic");
    }
    for (size_t position = 0; std::cin.peek() != std::char_traits<char>::eof(); ++position) {
        std::vector<float> input(width);
        if (!std::cin.read(reinterpret_cast<char*>(input.data()), width * sizeof(float)))
            throw std::runtime_error("incomplete replay residual");
        if (!std::ranges::all_of(input, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("non-finite replay residual");

        sm120::Qwen4QsaTrace qsa_trace;
        const auto attention = [&](auto mixed) {
            qsa_trace = qsa->trace_forward(mixed);
            return qsa_trace.output;
        };
        const auto trace = hc ? hc->step(std::move(input), attention)
                              : block.step_residual(std::move(input), attention);
        const auto moe = experts.forward(trace.ffn_input);
        auto output = trace.attention_residual;
        if (hc)
            hc->combine(output, trace.ffn_inject, moe.output);
        else
            block.combine(output, trace.ffn_inject, moe.output);

        std::cout << "{\"position\":" << position << ",\"layer\":" << layer
                  << ",\"state_l2\":" << trace.gdn_state_l2 << ",\"shared_gate\":" << moe.shared_weight;
        field("attention_input", trace.attention_input);
        field("attention_gate", trace.attention_inject);
        field("attention_output", trace.gdn_output);
        field("attention_residual", trace.attention_residual);
        field("qsa_query", qsa_trace.query);
        field("qsa_key", qsa_trace.key);
        field("qsa_value", qsa_trace.value);
        field("qsa_attended", qsa_trace.attended);
        field("gdn_qkv", trace.gdn_qkv);
        field("gdn_convolution", trace.gdn_convolution);
        field("gdn_recurrent", trace.gdn_recurrent);
        field("ffn_input", trace.ffn_input);
        field("ffn_gate", trace.ffn_inject);
        field("experts", moe.expert_ids);
        field("router_logits", moe.logits);
        field("expert_weights", moe.expert_weights);
        field("routed", moe.routed);
        field("shared", moe.shared);
        field("moe_output", moe.output);
        field("residual", output);
        std::cout << "}\n";
    }
}

} // namespace

int main(int argc, char** argv) try {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    if (argc < 4)
        throw std::invalid_argument("usage: boundary-probe PACK native ID... | PACK decay ID | PACK replay LAYER [HC_ARITHMETIC] < residuals.f32");
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    const std::string_view operation = argv[2];
    if (operation == "native")
        native(pack, argc, argv);
    else if (operation == "decay" && argc == 4)
        decay_control(pack, std::stoull(argv[3]));
    else if (operation == "replay" && (argc == 4 || argc == 5))
        replay(pack, std::stoul(argv[3]), argc == 5 ? argv[4] : "");
    else
        throw std::invalid_argument("expected native, decay or replay operation");
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
