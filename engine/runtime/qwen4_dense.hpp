#pragma once

#include "../model_formats/qwen4_weights.hpp"

#include <memory>
#include <numeric>

#ifdef SM120_QWEN4_CUDA
#include "../backends/qwen4_dense_cuda.hpp"
#endif

namespace sm120 {

class Qwen4DenseMatrix {
    std::vector<float> cpu_;
    size_t columns_ = 0;
#ifdef SM120_QWEN4_CUDA
    std::unique_ptr<Qwen4CudaDense> cuda_;
#endif

public:
    Qwen4DenseMatrix() = default;
    Qwen4DenseMatrix(Qwen4Weights& pack, const std::string& name, size_t rows, size_t columns, int device)
        : columns_(columns) {
#ifdef SM120_QWEN4_CUDA
        if (device >= 0) {
            const auto view = pack.packed_q8_rows(name, rows, columns);
            cuda_ = std::make_unique<Qwen4CudaDense>(device, rows, columns, view.code_stride,
                                                   view.scale_stride, view.codes, view.scales);
            return;
        }
#else
        if (device >= 0)
            throw std::invalid_argument("this executable has no CUDA Q8 backend");
#endif
        cpu_ = pack.q8_rows(name, rows, columns);
    }

#ifdef SM120_QWEN4_CUDA
#ifdef SM120_F015_LAYER_GRAPH
    void capture_join(void* root) const { if (!cuda_) throw std::logic_error("F015 requires CUDA Q8"); cuda_->capture_join(root); }
#endif
    void wait_device_consumer(Qwen4DeviceActivation consumer) const {
        if (!cuda_)
            throw std::logic_error("Q8 consumer requires CUDA weights");
        cuda_->wait_for_consumer(consumer);
    }

    void synchronize_device() const noexcept {
        if (cuda_)
            cuda_->synchronize();
    }

    void synchronize_device_checked() const {
        if (cuda_) cuda_->synchronize_checked();
    }

    static std::vector<Qwen4DeviceActivation> project_device_group(
        std::span<const Qwen4DenseMatrix* const> matrices, Qwen4DeviceActivation input) {
        std::vector<const Qwen4CudaDense*> cuda;
        cuda.reserve(matrices.size());
        for (const auto* matrix : matrices) {
            if (!matrix || !matrix->cuda_)
                throw std::invalid_argument("Q8 device projection requires CUDA weights");
            cuda.push_back(matrix->cuda_.get());
        }
        return Qwen4CudaDense::project_device_group(cuda, input);
    }

    static std::vector<Qwen4DeviceActivation> project_host_batch_device(
        std::span<const Qwen4DenseMatrix* const> matrices, std::span<const float> input, size_t tokens) {
        std::vector<const Qwen4CudaDense*> cuda;
        for (const auto* matrix : matrices) {
            if (!matrix || !matrix->cuda_) throw std::invalid_argument("Q8 batch requires CUDA weights");
            cuda.push_back(matrix->cuda_.get());
        }
        return Qwen4CudaDense::project_host_batch_device(cuda, input, tokens);
    }
    static std::vector<Qwen4DeviceActivation> project_device_batch(
        std::span<const Qwen4DenseMatrix* const> matrices, Qwen4DeviceActivation input, size_t tokens) {
        std::vector<const Qwen4CudaDense*> cuda;
        for (const auto* matrix : matrices) {
            if (!matrix || !matrix->cuda_) throw std::invalid_argument("Q8 batch requires CUDA weights");
            cuda.push_back(matrix->cuda_.get());
        }
        return Qwen4CudaDense::project_device_batch(cuda, input, tokens);
    }
    static std::vector<std::vector<float>> forward_device_group(
        std::span<const Qwen4DenseMatrix* const> matrices, Qwen4DeviceActivation input) {
        return Qwen4CudaDense::read_device_group(project_device_group(matrices, input));
    }
#endif

    static std::vector<std::vector<float>> forward_group(std::span<const Qwen4DenseMatrix* const> matrices,
                                                         std::span<const float> input, size_t tokens = 1) {
#ifdef SM120_QWEN4_CUDA
        if (!matrices.empty() && std::ranges::all_of(matrices, [](auto* matrix) { return bool(matrix->cuda_); })) {
            std::vector<const Qwen4CudaDense*> cuda;
            cuda.reserve(matrices.size());
            for (const auto* matrix : matrices)
                cuda.push_back(matrix->cuda_.get());
            return Qwen4CudaDense::forward_group(cuda, input, tokens);
        }
#endif
        if (tokens != 1)
            throw std::invalid_argument("Qwen4 Q8 batches require CUDA weights");
        std::vector<std::vector<float>> result;
        result.reserve(matrices.size());
        for (const auto* matrix : matrices)
            result.push_back(matrix->forward(input));
        return result;
    }

    std::vector<float> forward(std::span<const float> activation) const {
        if (!columns_ || activation.size() != columns_)
            throw std::invalid_argument("invalid Qwen4 dense activation width");
#ifdef SM120_QWEN4_CUDA
        if (cuda_)
            return cuda_->forward(activation);
#endif
        std::vector<float> output(cpu_.size() / columns_);
        for (size_t row = 0; row < output.size(); ++row) {
            const auto offset = cpu_.begin() + row * columns_;
            const float dot = std::inner_product(offset, offset + columns_, activation.begin(), 0.0f);
            const uint32_t bits = std::bit_cast<uint32_t>(dot);
            output[row] = std::bit_cast<float>((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
        }
        return output;
    }
};
} // namespace sm120
