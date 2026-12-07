#pragma once

#include <memory>
#include <span>
#include <vector>

namespace sm120 {

struct Qwen4DeviceActivation {
    const float* data;
    size_t size;
    int device;
    void* ready;
};

struct Qwen4HcWeightsView {
    std::span<const float> norm, down, up, inject;
};

// One block's weights and reusable scratch for the hybrid HC sublayers.
class Qwen4CudaHc {
    struct Storage;
    std::unique_ptr<Storage> storage_;

public:
    Qwen4CudaHc(int device, size_t hidden, size_t streams, size_t rank, float epsilon,
                Qwen4HcWeightsView attention, Qwen4HcWeightsView ffn, bool fast = false);
    ~Qwen4CudaHc();

#ifdef SM120_F015_LAYER_GRAPH
    void begin_layer_capture();
    void finish_layer_capture();
    void abort_layer_capture() noexcept;
    bool has_layer_graph() const noexcept;
    void replay_layer_graph();
    void* capture_stream() const noexcept;
#endif
    void synchronize() noexcept;
    void prepare_resident(const Qwen4CudaHc* predecessor);
    void upload_residual(std::span<const float> residual);
    void receive_residual(const Qwen4CudaHc& predecessor);
    std::vector<float> download_residual();
    Qwen4DeviceActivation residual_device() const;
    Qwen4DeviceActivation mix_device(bool ffn);
    Qwen4DeviceActivation mix_device_ffn();
    void mix_resident(bool ffn, std::vector<float>& mixed);
    void combine_resident(std::span<const float> output);
    Qwen4DeviceActivation combine_device(Qwen4DeviceActivation output);
#ifdef SM120_F019B_RESIDENT_MOE
    void begin_ffn_batch(size_t count);
    void save_ffn_batch_row(size_t row);
    Qwen4DeviceActivation ffn_batch_input() const;
#ifdef SM120_F020_Q8_TENSOR
    void save_attention_batch_row(size_t row);
    Qwen4DeviceActivation attention_batch_residual() const;
    void wait_batch_projection(Qwen4DeviceActivation projection);
#endif
    std::vector<std::vector<float>> finish_ffn_batch(Qwen4DeviceActivation output);
#ifdef SM120_F019C_DEVICE_CHAIN
    void load_resident_batch_row(Qwen4DeviceActivation source, size_t row);
    Qwen4DeviceActivation finish_ffn_batch_device(Qwen4DeviceActivation output);
    std::vector<std::vector<float>> download_resident_batch(Qwen4DeviceActivation source);
#endif
#endif

    void mix(bool ffn, std::span<const float> residual, std::vector<float>& mixed,
             std::vector<float>& injection);
    void combine(std::span<float> residual, std::span<const float> injection,
                 std::span<const float> output);
};

} // namespace sm120
