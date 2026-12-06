#include "../memory/state_transaction.hpp"

#include <array>
#include <cmath>
#include <iostream>

using sm120::PagedKV;
using sm120::StateTransaction;

namespace {
struct Rank {
    std::array<float, 13> recurrent{};
    std::array<float, 4> convolution{};
    std::array<int, 3> ngram{};
    PagedKV kv;

    Rank() { kv.configure(2, 128); }

    void advance(int token, unsigned rank) {
        const auto position = kv.size();
        convolution[position % convolution.size()] = float(token + rank) / 17;
        ngram = {token, ngram[0], ngram[1]};
        for (size_t i = 0; i < recurrent.size(); ++i)
            recurrent[i] = std::fma(recurrent[i], 0.875f, convolution[(i + position) % convolution.size()]);
        kv.append({recurrent[0], recurrent[1]}, {recurrent[2], recurrent[3]});
    }
};

struct Sequence {
    std::array<Rank, 2> ranks;

    void advance(int token) {
        for (unsigned rank = 0; rank < ranks.size(); ++rank) ranks[rank].advance(token, rank);
    }
    StateTransaction transaction(size_t count) {
        return StateTransaction({&ranks[0].kv, &ranks[1].kv}, {
            std::as_writable_bytes(std::span(ranks[0].recurrent)), std::as_writable_bytes(std::span(ranks[1].recurrent)),
            std::as_writable_bytes(std::span(ranks[0].convolution)), std::as_writable_bytes(std::span(ranks[1].convolution)),
            std::as_writable_bytes(std::span(ranks[0].ngram)), std::as_writable_bytes(std::span(ranks[1].ngram)),
        }, count);
    }

    std::array<float, 3> logits() const {
        std::array<float, 3> result{};
        for (const auto& rank : ranks)
            for (size_t i = 0; i < result.size(); ++i)
                result[i] += rank.recurrent[i] + rank.kv.value(rank.kv.size() - 1)[i % 2];
        return result;
    }
};

void require(bool condition) {
    if (!condition) throw std::runtime_error("state transaction invariant failed");
}

void equal(const Sequence& actual, const Sequence& expected) {
    for (unsigned r = 0; r < actual.ranks.size(); ++r) {
        const auto& a = actual.ranks[r];
        const auto& b = expected.ranks[r];
        require(a.recurrent == b.recurrent && a.convolution == b.convolution && a.ngram == b.ngram);
        require(a.kv.size() == b.kv.size());
        for (size_t i = 0; i < a.kv.size(); ++i) {
            require(std::equal(a.kv.key(i), a.kv.key(i) + 2, b.kv.key(i)));
            require(std::equal(a.kv.value(i), a.kv.value(i) + 2, b.kv.value(i)));
        }
        try {
            a.kv.key(a.kv.size());
            throw std::logic_error("uncommitted KV row still visible");
        } catch (const std::out_of_range&) {}
    }
    require(actual.logits() == expected.logits());
}

void exercise(size_t prefill, size_t accepted) {
    Sequence candidate, serial;
    for (size_t i = 0; i < prefill; ++i) {
        candidate.advance(int(i));
        serial.advance(int(i));
    }
    for (int cycle = 0; cycle < 2; ++cycle) {
        auto checkpoint = candidate.transaction(8);
        for (int proposal = 0; proposal < 8; ++proposal) {
            candidate.advance(32 + proposal);
            checkpoint.checkpoint();
            if (size_t(proposal) < accepted) serial.advance(32 + proposal);
        }
        checkpoint.restore(accepted);
        equal(candidate, serial);
        const auto logits = serial.logits();
        const int next = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
        candidate.advance(next);
        serial.advance(next);
        equal(candidate, serial);
    }
}

void incomplete_rank() {
    Sequence s, serial;
    s.advance(1);
    serial.advance(1);
    auto checkpoint = s.transaction(2);
    s.ranks[0].advance(42, 0);
    try {
        checkpoint.checkpoint();
        throw std::logic_error("incomplete step was captured");
    } catch (const std::runtime_error&) {}
    checkpoint.restore(0);
    equal(s, serial);
}
} // namespace

int main() try {
    for (size_t prefill : {size_t(15), size_t(31), size_t(63)})
        for (size_t accepted : {size_t(0), size_t(3), size_t(8)})
            exercise(prefill, accepted);
    incomplete_rank();
    std::cout << "18 transactions and incomplete rank: full state, KV, logits and next IDs PASS\n";
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
