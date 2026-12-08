#pragma once
#include "qwen4_device_snapshot.hpp"
#include "qwen4_hc_cuda.hpp"
#include <span>
#include <memory>
#include <stdexcept>
#include <vector>
namespace sm120 {
struct Qwen4GdnTreePoolExhausted : std::runtime_error { Qwen4GdnTreePoolExhausted() : std::runtime_error("GDN tree snapshot pool exhausted") {} };
struct Qwen4GdnTreeDeviceWeights {
    int device;
    const float *convolution, *scale, *bias, *norm;
};
struct Qwen4GdnTreeHostResult {
    std::vector<float> gated;
    std::vector<Qwen4DeviceSnapshotPtr> recurrent, convolution;
};
Qwen4GdnTreeHostResult qwen4_gdn_tree_host(
    int device, size_t key_heads, size_t key_dim, size_t value_heads, size_t value_width, size_t taps,
    float epsilon, std::span<const int> parents, std::span<const std::vector<float>> projections,
    std::span<const float> weights, std::span<const float> a_log, std::span<const float> bias,
    std::span<const float> norm, std::span<const float> root_history, std::span<const float> root_state);
// Root images are device-owned snapshots; their events protect asynchronous reuse.
Qwen4GdnTreeHostResult qwen4_gdn_tree_host(
    int device, size_t key_heads, size_t key_dim, size_t value_heads, size_t value_width, size_t taps,
    float epsilon, std::span<const int> parents, std::span<const std::vector<float>> projections,
    std::span<const float> weights, std::span<const float> a_log, std::span<const float> bias,
    std::span<const float> norm, const Qwen4DeviceSnapshotPtr& root_history,
    const Qwen4DeviceSnapshotPtr& root_state);
// Weights are immutable views owned by the resident GDN backends.
Qwen4GdnTreeHostResult qwen4_gdn_tree_host(
    int device, size_t key_heads, size_t key_dim, size_t value_heads, size_t value_width, size_t taps,
    float epsilon, std::span<const int> parents, std::span<const std::vector<float>> projections,
    Qwen4GdnTreeDeviceWeights weights, const Qwen4DeviceSnapshotPtr& root_history,
    const Qwen4DeviceSnapshotPtr& root_state);
struct Qwen4GdnTreeDeviceResult {
    Qwen4GdnTreeHostResult states;
    Qwen4DeviceActivation gated;
};
class Qwen4GdnTreeResident {
    struct Storage;
    std::unique_ptr<Storage> storage_;
public:
    Qwen4GdnTreeResident(int device, size_t key_heads, size_t key_dim, size_t value_heads,
                         size_t value_width, size_t taps, float epsilon, Qwen4GdnTreeDeviceWeights weights);
    ~Qwen4GdnTreeResident();
    Qwen4GdnTreeResident(const Qwen4GdnTreeResident&)=delete;
    Qwen4GdnTreeResident& operator=(const Qwen4GdnTreeResident&)=delete;
    Qwen4GdnTreeDeviceResult run_device(std::span<const int> parents,
        std::span<const Qwen4DeviceActivation> projections,
        const Qwen4DeviceSnapshotPtr& history, const Qwen4DeviceSnapshotPtr& state);
    void wait_for_consumer(Qwen4DeviceActivation consumer);
    void synchronize() noexcept;
};

}
