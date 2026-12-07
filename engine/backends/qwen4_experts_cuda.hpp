#pragma once

#include "../moe/qwen4_experts.hpp"

#include <memory>

namespace sm120 {

struct Qwen4CudaExpertTraffic {
    uint64_t resident_bytes = 0;
    uint64_t load_packed_bytes_read = 0;
    uint64_t load_weight_h2d_bytes = 0;
    uint64_t weight_h2d_bytes = 0;
    uint64_t activation_h2d_bytes = 0;
    uint64_t routing_h2d_bytes = 0;
    uint64_t output_d2h_bytes = 0;
    uint64_t projections = 0;
    uint64_t routed_layers = 0;
#ifdef SM120_F019B_RESIDENT_MOE
    uint64_t resident_batches = 0;
#endif
};

#ifdef SM120_F019B_TRACE
struct Qwen4GroupedTrace {
    std::vector<unsigned> ids;
    std::vector<float> weights, output;
};
#endif

class Qwen4CudaExperts final : public Qwen4Nvfp4Projection {
    struct Storage;
    std::unique_ptr<Storage> storage_;

    Qwen4CudaExperts(const Qwen4Weights& pack, int device, bool staging);

public:
#ifdef SM120_F015_LAYER_GRAPH
    void capture_join(void* root);
    void wait_token_reset(void* root);
    void record_layer_graph_replay() noexcept;
#endif
    Qwen4CudaExperts(const Qwen4Weights& pack, int device);
    Qwen4CudaExperts(Qwen4Weights& pack, int device, std::span<const size_t> resident_layers,
                     bool device_routed = false, bool native_w4a4 = false);
    Qwen4CudaExperts(Qwen4Weights& pack, int device, std::span<const size_t> resident_layers,
                     bool device_routed, bool native_w4a4, bool mtp);
    ~Qwen4CudaExperts() override;

    const Qwen4CudaExpertTraffic& traffic() const noexcept;
#ifdef SM120_F019B_TRACE
    const Qwen4GroupedTrace& grouped_trace() const noexcept;
#endif
    bool uses_resident_weights() const noexcept override;
    std::vector<float> project_device_route(
        size_t layer, const Qwen4CudaRouter& router, const Qwen4CudaShared& shared,
        std::span<const float> input, bool capture) override;
    std::vector<float> project_device_activation(size_t layer, const Qwen4CudaRouter& router,
        const Qwen4CudaShared& shared, Qwen4DeviceActivation input, bool capture) override;
    Qwen4DeviceActivation project_device_output(size_t layer, const Qwen4CudaRouter& router,
        const Qwen4CudaShared& shared, Qwen4DeviceActivation input, bool capture) override;
#ifdef SM120_F004_INJECT
    void inject_test_error(int layer, int kind);
#endif
#ifdef SM120_F016_GROUPED
    bool supports_device_batch() const noexcept override;
#ifdef SM120_F019B_RESIDENT_MOE
    Qwen4DeviceActivation project_device_batch_output(size_t, const Qwen4CudaRouter&,
        const Qwen4CudaShared&, Qwen4DeviceActivation, size_t) override;
#endif
    std::vector<std::vector<float>> project_device_batch(size_t, const Qwen4CudaRouter&,
        const Qwen4CudaShared&, std::span<const std::vector<float>>) override;
#endif
    void begin_device_token() override;
    void verify_device_token() override;
    void drain_device_token() noexcept override;
    void wait_device_output(Qwen4DeviceActivation input) override;
    void release_device_route(size_t layer, const Qwen4CudaRouter& router) noexcept override;
    bool runs_routed_on_device() const noexcept override;
    std::vector<float> project_routed(size_t layer, std::span<const size_t> experts,
                                     std::span<const float> weights, std::span<const float> input) override;
    std::vector<float> project(const Qwen4Nvfp4Matrix& matrix,
                               std::span<const float> input) override;
    std::vector<float> project_resident(size_t layer, size_t expert, Qwen4ExpertTerm term,
                                        std::span<const float> input) override;
};

} // namespace sm120
