#include "../runtime/qwen4_ple.hpp"
#include "../memory/state_transaction.hpp"

#include <iostream>

namespace {

template <class Range>
void write(const Range& range) {
    const auto bytes = std::as_bytes(std::span(range));
    std::cout.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}

std::vector<std::vector<std::byte>> snapshot(sm120::Qwen4Ple& ple) {
    std::vector<std::vector<std::byte>> result;
    for (auto region : ple.transaction_state())
        result.emplace_back(region.begin(), region.end());
    return result;
}

void probe(sm120::Qwen4Ple& ple, std::span<const uint64_t> ids, size_t width) {
    if (ids.size() < 4)
        throw std::runtime_error("PLE probe needs at least four positions");
    std::vector<std::vector<float>> inputs(ids.size(), std::vector<float>(width));
    for (auto& input : inputs) {
        std::cin.read(reinterpret_cast<char*>(input.data()), input.size() * sizeof(float));
        if (!std::cin)
            throw std::runtime_error("short PLE input");
    }

    std::vector<std::vector<std::vector<std::byte>>> states{snapshot(ple)};
    std::vector<std::vector<float>> outputs;
    for (size_t step = 0; step < ids.size(); ++step) {
        auto residual = inputs[step];
        sm120::Qwen4Ple::Trace trace;
        ple.apply(ids[step], residual, &trace);
        write(trace.rows);
        write(trace.embedding);
        write(trace.key_value);
        write(trace.gates);
        write(trace.gated);
        write(trace.normalized);
        write(trace.convolution);
        write(residual);
        states.push_back(snapshot(ple));
        outputs.push_back(std::move(residual));
    }

    // Replay the final window with the same transaction journal as the model runtime.
    // The prefix straddles the nine-column convolution history boundary.
    const size_t first = std::min<size_t>(8, ids.size() - 4), proposals = 3;
    for (size_t accepted : {0, 1, 3}) {
        ple.reset();
        sm120::PagedKV cursor;
        cursor.configure(1, ids.size());
        const std::vector<float> marker{0};
        const auto step = [&](size_t position) {
            auto residual = inputs[position];
            ple.apply(ids[position], residual);
            cursor.append(marker, marker);
            if (residual != outputs[position])
                throw std::runtime_error("PLE replay output differs");
        };
        for (size_t position = 0; position < first; ++position)
            step(position);
        sm120::StateTransaction journal({&cursor}, ple.transaction_state(), proposals);
        for (size_t position = first; position < first + proposals; ++position) {
            step(position);
            journal.checkpoint();
        }
        journal.restore(accepted);
        if (cursor.size() != first + accepted || snapshot(ple) != states[first + accepted])
            throw std::runtime_error("PLE restored state differs");
        step(first + accepted);
    }

    const auto before = snapshot(ple);
    auto residual = inputs.front();
    const auto rejects = [&](uint64_t token, std::span<float> buffer) {
        try {
            ple.apply(token, buffer);
            throw std::logic_error("invalid PLE input accepted");
        } catch (const std::runtime_error&) {
            if (before != snapshot(ple) || residual != inputs.front())
                throw std::runtime_error("invalid PLE input altered state or residual");
        }
    };
    rejects(std::numeric_limits<uint64_t>::max(), residual);
    rejects(ids.front(), std::span(residual).first(width - 1));
    if (!std::cout)
        throw std::runtime_error("failed to write PLE trace");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 3)
            throw std::runtime_error("usage: qwen4-ple-probe PACK TOKEN...");
        sm120::Qwen4Weights pack(argv[1], sm120::Qwen4Weights::Tensor::embedding);
        std::vector<uint64_t> ids;
        for (int i = 2; i < argc; ++i)
            ids.push_back(std::stoull(argv[i]));
        sm120::Qwen4Ple ple(pack);
        probe(ple, ids, pack.hidden_size() * pack.configuration().at("hc_count").integer());
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
