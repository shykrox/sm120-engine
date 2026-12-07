#include "../runtime/qwen4_mtp.hpp"
#include <bit>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
        sm120::Qwen4MtpDraft draft(pack);
        auto embedding = pack.embedding_row(2229);
        std::vector<float> wide;
        for (int i=0; i<4; ++i) wide.insert(wide.end(), embedding.begin(), embedding.end());
        auto saved = draft.checkpoint();
        auto first = draft.forward(wide, 5631);
        if (draft.position() != 1 || first.first.size() != wide.size() || first.second.size() != pack.hidden_size())
            throw std::runtime_error("MTP draft output geometry or position differs");
        draft.restore(saved);
        auto replay = draft.forward(wide, 5631);
        if (first != replay || draft.position() != 1)
            throw std::runtime_error("MTP draft rollback and replay differ");
        std::cout << "MTP real layer W4A16 draft and QSA rollback PASS\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
