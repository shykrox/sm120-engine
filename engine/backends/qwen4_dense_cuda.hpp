#pragma once

#include "qwen4_hc_cuda.hpp"
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace sm120 {

class Qwen4Weights;

class Qwen4CudaDense {
    friend class Qwen4CudaShared;
    struct Storage;
    std::unique_ptr<Storage> weights_;

public:
    Qwen4CudaDense(int device, size_t rows, size_t columns, size_t code_stride, size_t scale_stride,
                   std::span<const unsigned char> codes, std::span<const unsigned char> scales);
    ~Qwen4CudaDense();
    void synchronize() const noexcept;
    void wait_for_consumer(Qwen4DeviceActivation consumer) const;
    std::vector<float> forward(std::span<const float> activation) const;
    // Borrowed outputs remain valid until these matrices are reused or destroyed.
    // The consumer must wait for each output event and finish before reuse.
    static std::vector<Qwen4DeviceActivation> project_device_group(
        std::span<const Qwen4CudaDense* const> matrices, Qwen4DeviceActivation input);
    static std::vector<std::vector<float>> read_device_group(
        std::span<const Qwen4DeviceActivation> outputs);
    static std::vector<std::vector<float>> forward_group(
        std::span<const Qwen4CudaDense* const> matrices, std::span<const float> activation, size_t tokens = 1);
};

class Qwen4SharedFfn {
public:
    virtual ~Qwen4SharedFfn() = default;
    virtual std::vector<float> forward(std::span<const float> activation) const = 0;
};

// Keeps the complete shared expert's three Q8 projections resident.
class Qwen4CudaShared final : public Qwen4SharedFfn {
    struct Storage;
    std::unique_ptr<Storage> weights_;

public:
    Qwen4CudaShared(Qwen4Weights& pack, size_t layer, int device);
    ~Qwen4CudaShared() override;
    bool matches(int device, size_t hidden) const noexcept;
    const float* enqueue(const float* device_input, void* stream) const;
    std::vector<float> forward(std::span<const float> activation) const override;
};

} // namespace sm120
