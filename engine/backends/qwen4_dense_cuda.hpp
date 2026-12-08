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
    friend class Qwen4CudaQsaProjections;
    struct Storage;
    std::unique_ptr<Storage> weights_;

public:
#ifdef SM120_F015_LAYER_GRAPH
    void capture_join(void* root) const;
#endif
    Qwen4CudaDense(int device, size_t rows, size_t columns, size_t code_stride, size_t scale_stride,
                   std::span<const unsigned char> codes, std::span<const unsigned char> scales);
    ~Qwen4CudaDense();
    void synchronize() const noexcept;
    void synchronize_checked() const;
    void wait_for_consumer(Qwen4DeviceActivation consumer) const;
    std::vector<float> forward(std::span<const float> activation) const;
    // Borrowed outputs remain valid until these matrices are reused or destroyed.
    // The consumer must wait for each output event and finish before reuse; use
    // wait_for_consumer on the first matrix, whose stream runs the group.
    // The input must not overlap any member output (the fused path rejects it).
    static std::vector<Qwen4DeviceActivation> project_device_group(
        std::span<const Qwen4CudaDense* const> matrices, Qwen4DeviceActivation input);
    static std::vector<Qwen4DeviceActivation> project_host_batch_device(
        std::span<const Qwen4CudaDense* const> matrices, std::span<const float> input, size_t tokens);
    static std::vector<Qwen4DeviceActivation> project_device_batch(
        std::span<const Qwen4CudaDense* const> matrices, Qwen4DeviceActivation input, size_t tokens);
    static std::vector<std::vector<float>> read_device_group(
        std::span<const Qwen4DeviceActivation> outputs);
    static std::vector<std::vector<float>> forward_group(
        std::span<const Qwen4CudaDense* const> matrices, std::span<const float> activation, size_t tokens = 1);
};

// Shards Q and gate by head rows. K/V and the indexer stay on the QSA cache owner.
// Like the unsharded QSA projections, this workspace has one submitting sequence.
class Qwen4CudaQsaProjections {
    struct Storage;
    std::unique_ptr<Storage> weights_;

public:
    Qwen4CudaQsaProjections(Qwen4Weights& pack, size_t layer, int owner, size_t hidden,
                            size_t heads, size_t head_dim, size_t kv_width,
                            size_t index_heads, size_t index_dim);
    ~Qwen4CudaQsaProjections();
    int device() const noexcept;
    void synchronize() const noexcept;
    void wait_for_consumer(Qwen4DeviceActivation consumer) const;
    std::vector<Qwen4DeviceActivation> project_device(Qwen4DeviceActivation input, bool index_query) const;
    std::vector<std::vector<float>> forward(std::span<const float> input, size_t tokens, bool index_query) const;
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
