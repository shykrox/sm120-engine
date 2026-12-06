#pragma once

#include "paged_kv.hpp"

#include <cstring>
#include <limits>
#include <span>
#include <utility>

namespace sm120 {

// The caller owns stable, disjoint state spans and append-only caches. A CPU
// transaction checkpoints all participants at one logical prefix. GPU streams
// need a separate completion barrier before exposing their state to a caller.
class StateTransaction {
public:
    class Cache {
        void* context_;
        size_t (*size_)(const void*);
        void (*truncate_)(void*, size_t);

    public:
        template<class Sequence>
        explicit Cache(Sequence& sequence)
            : context_(&sequence),
              size_([](const void* p) { return static_cast<const Sequence*>(p)->size(); }),
              truncate_([](void* p, size_t n) { static_cast<Sequence*>(p)->truncate(n); }) {}

        size_t size() const { return size_(context_); }
        void truncate(size_t n) const { truncate_(context_, n); }
    };

private:
    std::vector<Cache> caches;
    std::vector<std::span<std::byte>> states;
    std::vector<std::byte> journal;
    size_t bytes = 0, base = 0, recorded = 0, limit = 0;
    bool closed = false;

    void save(size_t offset) {
        for (auto state : states) {
            std::memcpy(journal.data() + offset, state.data(), state.size());
            offset += state.size();
        }
    }

    static std::vector<Cache> participants_for(const std::vector<PagedKV*>& participants) {
        std::vector<Cache> result;
        for (auto* cache : participants) {
            if (!cache)
                throw std::invalid_argument("Missing transaction participant");
            result.emplace_back(*cache);
        }
        return result;
    }

    struct InternalCacheTag {};

    StateTransaction(InternalCacheTag, std::vector<Cache> participants,
                     std::vector<std::span<std::byte>> buffers,
                     size_t capacity)
        : caches(std::move(participants)), states(std::move(buffers)), limit(capacity) {
        if (caches.empty() || states.empty())
            throw std::invalid_argument("Missing transaction participant");
        base = caches.front().size();
        for (const auto& cache : caches)
            if (cache.size() != base)
                throw std::invalid_argument("Unaligned starting KV positions");
        const auto maximum = std::numeric_limits<size_t>::max();
        for (auto state : states) {
            if (state.empty() || state.size() > maximum - bytes)
                throw std::invalid_argument("Invalid transaction state span");
            bytes += state.size();
        }
        if (limit == maximum || limit > maximum - base || limit + 1 > maximum / bytes)
            throw std::length_error("State journal exceeds addressable size");
        journal.resize((limit + 1) * bytes);
        save(0);
    }

public:
    StateTransaction(std::vector<PagedKV*> participants, std::vector<std::span<std::byte>> buffers,
                     size_t capacity)
        : StateTransaction(InternalCacheTag{}, participants_for(participants), std::move(buffers), capacity) {}

    StateTransaction(Cache participant, std::vector<std::span<std::byte>> buffers, size_t capacity)
        : StateTransaction(InternalCacheTag{}, std::vector<Cache>{participant}, std::move(buffers), capacity) {}

    StateTransaction(const StateTransaction&) = delete;
    StateTransaction& operator=(const StateTransaction&) = delete;

    void checkpoint() {
        if (closed || recorded == limit) throw std::logic_error("State journal is closed or full");
        const size_t expected = base + recorded + 1;
        for (const auto& cache : caches)
            if (cache.size() != expected)
                throw std::runtime_error("Checkpoint requires the next complete prefix on every participant");
        save(++recorded * bytes);
    }

    void restore(size_t accepted) {
        if (closed || accepted > recorded) throw std::logic_error("Cannot restore an unrecorded prefix");
        const size_t target = base + accepted;
        for (const auto& cache : caches)
            if (cache.size() < target)
                throw std::logic_error("Cache prefix has been overwritten");

        size_t offset = accepted * bytes;
        for (auto state : states) {
            std::memcpy(state.data(), journal.data() + offset, state.size());
            offset += state.size();
        }
        for (const auto& cache : caches) cache.truncate(target);
        closed = true;
    }
};

} // namespace sm120
