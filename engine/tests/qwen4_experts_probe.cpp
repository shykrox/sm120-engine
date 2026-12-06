#include "../moe/qwen4_experts.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>

template<class T>
static void array(const std::vector<T>& values) {
    std::cout << '[';
    for (size_t index = 0; index < values.size(); ++index)
        std::cout << (index ? "," : "") << values[index];
    std::cout << ']';
}

int main(int argc, char** argv) try {
    if (argc != 4)
        throw std::runtime_error("Usage: qwen4-experts-probe PACK LAYER STATE.txt");
    const std::string_view layer_text(argv[2]);
    unsigned layer;
    const auto [end, error] = std::from_chars(layer_text.begin(), layer_text.end(), layer);
    if (error != std::errc{} || end != layer_text.end())
        throw std::runtime_error("expected unsigned layer index");

    using sm120::Qwen4Weights;
    Qwen4Weights weights(argv[1], Qwen4Weights::Tensor::embedding);
    std::ifstream state(argv[3]);
    if (!state)
        throw std::runtime_error("cannot open MoE input state");
    std::vector<float> input(weights.hidden_size());
    for (auto& value : input)
        if (!(state >> value))
            throw std::runtime_error("invalid MoE input state");
    if (!(state >> std::ws).eof())
        throw std::runtime_error("excess values in MoE input state");

    sm120::Qwen4Experts experts(weights, layer);
    const auto result = experts.forward(input);
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
              << "{\"packed_bytes_read\":" << result.packed_bytes_read
              << ",\"routed_nvfp4_bytes_read\":" << result.routed_nvfp4_bytes_read
              << ",\"shared_logit\":" << result.shared_logit
              << ",\"shared_weight\":" << result.shared_weight << ",\"logits\":";
    array(result.logits);
    std::cout << ",\"expert_ids\":";
    array(result.expert_ids);
    std::cout << ",\"expert_weights\":";
    array(result.expert_weights);
    std::cout << ",\"routed\":";
    array(result.routed);
    std::cout << ",\"shared\":";
    array(result.shared);
    std::cout << ",\"output\":";
    array(result.output);
    std::cout << "}\n";
    return 0;
} catch (const std::exception& exception) {
    std::cerr << exception.what() << '\n';
    return 1;
}
