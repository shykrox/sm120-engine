#pragma once
#include "qwen4_hc_cuda.hpp"
#include <cstddef>
#include <memory>
#include <span>

namespace sm120 {
struct Qwen4Q8Tp2Shard {
    size_t rows, columns, code_stride, scale_stride;
    std::span<const unsigned char> codes, scales;
};
struct Qwen4Q8Tp2Result { Qwen4DeviceActivation sum, rounded; };

// Experimental row-parallel output projection. Original Q8 codes/scales are
// uploaded once, split by K. Input and output belong to GPU0. The output views
// are borrowed until the next submission; join every downstream consumer first.
// This object is single-submitter and does not provide transaction ownership.
class Qwen4CudaQ8Tp2 {
    struct Storage;
    std::unique_ptr<Storage> storage_;
public:
    Qwen4CudaQ8Tp2(Qwen4Q8Tp2Shard first, Qwen4Q8Tp2Shard second);
    ~Qwen4CudaQ8Tp2();
    Qwen4Q8Tp2Result project(Qwen4DeviceActivation input);
    void wait_for_consumers(Qwen4DeviceActivation sum, Qwen4DeviceActivation rounded);
    void synchronize() noexcept;
    void synchronize_checked();
};
}
