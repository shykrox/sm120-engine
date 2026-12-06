#pragma once

#include <cuda_runtime.h>

#ifdef SM120_QWEN4_PROFILE
#include <cstdio>
#include <cstdlib>
#endif

namespace sm120::qwen4_profile {

// Opt-in stream timing. Events are allocated once, with the owning device current.
class CudaEvents {
#ifdef SM120_QWEN4_PROFILE
    cudaEvent_t begin_ = nullptr, end_ = nullptr;
    bool enabled_ = false;
#endif

public:
    void initialize() {
#ifdef SM120_QWEN4_PROFILE
        if (!std::getenv("SM120_QWEN4_EVENTS"))
            return;
        enabled_ = cudaEventCreate(&begin_) == cudaSuccess && cudaEventCreate(&end_) == cudaSuccess;
#endif
    }

    ~CudaEvents() = default;

    void release() {
#ifdef SM120_QWEN4_PROFILE
        if (begin_)
            cudaEventDestroy(begin_);
        if (end_)
            cudaEventDestroy(end_);
#endif
    }

    void start([[maybe_unused]] cudaStream_t stream) const {
#ifdef SM120_QWEN4_PROFILE
        if (enabled_)
            cudaEventRecord(begin_, stream);
#endif
    }

    void finish([[maybe_unused]] cudaStream_t stream) const {
#ifdef SM120_QWEN4_PROFILE
        if (enabled_)
            cudaEventRecord(end_, stream);
#endif
    }

    void report([[maybe_unused]] const char* label, [[maybe_unused]] int device) const {
#ifdef SM120_QWEN4_PROFILE
        if (enabled_) {
            float ms = 0;
            if (cudaEventElapsedTime(&ms, begin_, end_) == cudaSuccess)
                std::fprintf(stderr, "M12GPU,%s,%d,%.9g\n", label, device, ms);
        }
#endif
    }
};
}
