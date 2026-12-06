#include "../model_formats/qwen4_weights.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>

static uint64_t natural(std::string_view input) {
    uint64_t value;
    const auto [end, error] = std::from_chars(input.data(), input.data() + input.size(), value);
    if (error != std::errc{} || end != input.data() + input.size())
        throw std::runtime_error("expected unsigned integer");
    return value;
}

template<class T>
static void array(const std::vector<T>& values) {
    std::cout << '[';
    for (size_t index = 0; index < values.size(); ++index)
        std::cout << (index ? "," : "") << values[index];
    std::cout << ']';
}

int main(int argc, char** argv) try {
    using Weights = sm120::Qwen4Weights;
    const std::string_view operation = argc > 1 ? argv[1] : "";
    if (operation == "generate" || operation == "forward" || operation == "prefill" ||
        operation == "decode" || operation == "logits")
        throw std::runtime_error(
            "Qwen4 inference requires hyper-connections, GDN, QSA, PLE, MoE, final norm and output head");
    if (argc < 4 || (operation != "embed" && operation != "router-probe") ||
        (operation == "router-probe" && argc != 4))
        throw std::runtime_error(
            "Usage: sm120-qwen4 embed PACK.ninfer TOKEN_ID [TOKEN_ID ...]\n"
            "       sm120-qwen4 router-probe PACK.ninfer BASIS_INDEX");

    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    if (operation == "router-probe") {
        const auto index = natural(argv[3]);
        Weights weights(argv[2], Weights::Tensor::router);
        const auto logits = weights.router_basis_logits(index);
        std::cout << "{\"input\":{\"kind\":\"synthetic_basis_vector\",\"index\":" << index
                  << "},\"hidden_size\":" << weights.hidden_size() << ",\"logits\":";
        array(logits);
        std::cout << "}\n";
        return 0;
    }

    std::vector<uint64_t> ids;
    for (int index = 3; index < argc; ++index)
        ids.push_back(natural(argv[index]));
    Weights weights(argv[2], Weights::Tensor::embedding);
    for (const auto id : ids) {
        if (id >= weights.vocab_size())
            throw std::runtime_error("token ID outside Qwen4 vocabulary");
    }

    std::cout << "{\"hidden_size\":" << weights.hidden_size() << ",\"token_ids\":";
    array(ids);
    std::cout << ",\"embeddings\":[";
    for (size_t index = 0; index < ids.size(); ++index) {
        if (index)
            std::cout << ',';
        array(weights.embedding_row(ids[index]));
    }
    std::cout << "]}\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << "sm120-qwen4: " << error.what() << '\n';
    return 1;
}
