#include "../runtime/qwen4_mtp_stem.hpp"
#include <array>
#include <bit>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
        sm120::Qwen4MtpStem stem(pack);
        const size_t h = pack.hidden_size();
        std::vector<float> wide(4*h, 0.0f);
        const auto first = stem.forward(wide, 2229);
        if (first.size() != wide.size()) throw std::runtime_error("invalid MTP stem width");
        for (size_t s = 1; s < 4; ++s)
            for (size_t j = 0; j < h; ++j)
                if (std::bit_cast<uint32_t>(first[j]) != std::bit_cast<uint32_t>(first[s*h+j]))
                    throw std::runtime_error("zero hidden must replicate projected embedding across streams");
        const auto next = stem.forward(wide, 5631);
        if (next == first) throw std::runtime_error("shifted token did not condition the MTP stem");
        for (size_t j=0; j<h; ++j) wide[j] = 0.25f;
        const auto changed = stem.forward(wide, 2229);
        if (changed == first) throw std::runtime_error("wide target residual did not condition the MTP stem");
        bool invalid = false;
        try { stem.forward(std::span<const float>(wide).first(h), 2229); }
        catch (const std::invalid_argument&) { invalid = true; }
        if (!invalid) throw std::runtime_error("accepted invalid target residual width");
        std::cout << "MTP stem real weights: token, four streams and wide conditioning PASS\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
