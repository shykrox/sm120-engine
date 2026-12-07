#include "../runtime/qwen4_inference.hpp"
#include "../runtime/qwen4_mtp.hpp"
#include <iostream>
#include <bit>
#include <limits>
#include <stdexcept>

static bool bits_equal(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i=0; i<a.size(); ++i)
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) return false;
    return true;
}
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    try {
        sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
        sm120::Qwen4CudaExperts staging(pack,0);
        sm120::Qwen4MtpDraft draft(pack,0,32,&staging);
        auto embedding = pack.embedding_row(2229);
        std::vector<float> wide;
        for (int i=0; i<4; ++i) wide.insert(wide.end(),embedding.begin(),embedding.end());
        auto saved = draft.checkpoint();
        {
            sm120::Qwen4MtpDraft foreign(pack,0,32,&staging);
            bool rejected = false;
            try { foreign.restore(saved); } catch (const std::invalid_argument&) { rejected = true; }
            if (!rejected) throw std::runtime_error("MTP draft accepted a foreign checkpoint");
        }
        const auto first = draft.forward(wide,5631);
        {
            const std::array<size_t,1> mtp_layer{0};
            sm120::Qwen4CudaExperts resident(pack,0,mtp_layer,false,false,true);
            sm120::Qwen4MtpDraft resident_draft(pack,0,32,&resident);
            const auto resident_first = resident_draft.forward(wide,5631);
            if (!bits_equal(first.first,resident_first.first) || !bits_equal(first.second,resident_first.second))
                throw std::runtime_error("MTP resident experts changed draft tensors");
            sm120::Qwen4Head head(pack);
            const auto rows = head.projection().rows;
            sm120::Qwen4CudaHead left(head,0,0,rows/2), right(head,1,rows/2,rows-rows/2);
            auto original_logits = left.project(first.second);
            const auto original_right = right.project(first.second);
            original_logits.insert(original_logits.end(),original_right.begin(),original_right.end());
            auto resident_logits = left.project(resident_first.second);
            const auto resident_right = right.project(resident_first.second);
            resident_logits.insert(resident_logits.end(),resident_right.begin(),resident_right.end());
            if (!bits_equal(original_logits,resident_logits))
                throw std::runtime_error("MTP resident experts changed draft logits");
        }
        draft.restore(saved);
        bool stale = false;
        try { draft.restore(saved); } catch (const std::invalid_argument&) { stale = true; }
        if (!stale) throw std::runtime_error("MTP draft accepted a stale checkpoint");
        const auto replay = draft.forward(wide,5631);
        if (!bits_equal(first.first,replay.first) || !bits_equal(first.second,replay.second) || draft.position() != 1) throw std::runtime_error("MTP CUDA draft replay differs");
        const auto position = draft.position();
        bool caught = false;
        try { draft.forward(wide,pack.vocab_size()); } catch (const std::exception&) { caught = true; }
        if (!caught || draft.position() != position) throw std::runtime_error("MTP invalid input changed state");
        for (float invalid : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
            auto bad = wide; bad[0] = invalid; caught = false;
            try { draft.forward(bad,5631); } catch (const std::exception&) { caught = true; }
            if (!caught || draft.position() != position) throw std::runtime_error("MTP nonfinite input changed state");
        }
        std::cout << "MTP real CUDA Q8/QSA/W4A16 replay and invalid-input recovery PASS\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
