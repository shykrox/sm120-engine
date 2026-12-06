#pragma once

#ifdef SM120_QWEN4_PROFILE

#include <chrono>
#include <cstdio>
#include <vector>
#include <nvtx3/nvToolsExt.h>
#include <sys/resource.h>

namespace sm120::qwen4_profile {
using Clock = std::chrono::steady_clock;

struct Entry {
    const char* phase;
    const char* name;
    int position;
    int layer;
    long long inclusive_ns;
    long long exclusive_ns;
    long minor_faults;
    long major_faults;
};

inline thread_local const char* phase = "load";
inline thread_local int position = -1;
inline thread_local int layer = -1;
inline thread_local std::vector<Entry>* sink = nullptr;

class Run {
    std::vector<Entry> entries_;

public:
    Run() {
        entries_.reserve(32768);
        sink = &entries_;
    }

    ~Run() {
        sink = nullptr;
        for (const auto& entry : entries_) {
            std::fprintf(stderr, "M12WALL,%s,%d,%d,%s,%lld,%lld,%ld,%ld\n",
                         entry.phase, entry.position, entry.layer, entry.name, entry.inclusive_ns,
                         entry.exclusive_ns, entry.minor_faults, entry.major_faults);
        }
    }

    Run(const Run&) = delete;
    Run& operator=(const Run&) = delete;
};

class Scope;
inline thread_local Scope* parent = nullptr;

class Scope {
    Scope* outer_;
    const char* phase_;
    const char* name_;
    int position_;
    int layer_;
    Clock::time_point start_;
    long long children_ns_ = 0;
    rusage before_{};
    bool token_;

public:
    explicit Scope(const char* name, bool token = false)
        : outer_(parent), phase_(phase), name_(name), position_(position), layer_(layer),
          token_(token && sink) {
        if (sink) {
            nvtxRangePushA(name_);
            if (token_)
                getrusage(RUSAGE_SELF, &before_);
            start_ = Clock::now();
            parent = this;
        }
    }

    ~Scope() {
        if (!sink)
            return;
        const auto count = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start_).count();
        parent = outer_;
        if (outer_)
            outer_->children_ns_ += count;
        rusage after{};
        if (token_)
            getrusage(RUSAGE_SELF, &after);
        sink->push_back({phase_, name_, position_, layer_, count, count - children_ns_,
                         after.ru_minflt - before_.ru_minflt, after.ru_majflt - before_.ru_majflt});
        nvtxRangePop();
    }

    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

inline void at(const char* name, int token = -1) {
    phase = name;
    position = token;
    layer = -1;
}

inline void at_layer(int index) { layer = index; }
} // namespace sm120::qwen4_profile

#else
namespace sm120::qwen4_profile {
class Run {};
class Scope {
public:
    explicit Scope(const char*, bool = false) {}
};
inline void at(const char*, int = -1) {}
inline void at_layer(int) {}
}
#endif
