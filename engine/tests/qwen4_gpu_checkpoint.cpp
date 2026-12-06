#include "../runtime/qwen4_inference.hpp"

#include <cassert>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
    sm120::Qwen4CpuGraph graph(pack, 4), sequential(pack, 4);
    for (auto* branch : {&graph, &sequential}) {
        branch->use_cuda_recurrence_tp2();
        branch->use_cuda_qsa_tp2(64);
        for (auto id : {2229, 5631, 1725})
            branch->step(id);
    }
    constexpr std::array proposals{56485, 13, 1900, 5631};
    for (size_t accepted : {0, 1, 4, 0}) {
        const auto saved = graph.checkpoint();
        assert(saved.device_bytes() == 3 * 32 * 128 * 128 * sizeof(float));
        std::vector<float> last;
        for (auto id : proposals)
            last = graph.step(id);
        graph.restore(saved);
        bool stale = false;
        try {
            graph.restore(saved);
        } catch (const std::invalid_argument&) {
            stale = true;
        }
        assert(stale);
        for (size_t i = 0; i < accepted; ++i) {
            const auto observed = graph.step(proposals[i]);
            assert(observed == sequential.step(proposals[i]));
            if (i + 1 == proposals.size())
                assert(observed == last);
        }
        assert(graph.step(42) == sequential.step(42));
        assert(graph.position() == sequential.position());
        std::cout << "accepted=" << accepted << " device_bytes=" << saved.device_bytes()
                  << " next residual exact PASS\n";
    }

    const auto saved = graph.checkpoint();
    bool interrupted = false;
    try {
        graph.step(17, [](size_t layer, const auto&, const auto&, const auto&) {
            if (layer == 3)
                throw std::runtime_error("interrupted");
        });
    } catch (const std::runtime_error& error) {
        interrupted = std::string_view(error.what()) == "interrupted";
    }
    assert(interrupted);
    graph.restore(saved);
    assert(graph.step(17) == sequential.step(17));
    std::cout << "partially committed fourth layer rolled back: exact PASS\n";
}
