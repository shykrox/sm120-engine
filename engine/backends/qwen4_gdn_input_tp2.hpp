#pragma once
#include "qwen4_hc_cuda.hpp"
#include <array>
#include <memory>
namespace sm120 {
class Qwen4Weights;
// One submitting sequence. Outputs and the peer input are borrowed until the
// consumers are joined; the original GPU0 input remains live until then too.
class Qwen4CudaGdnInputTp2 {
 struct Storage; std::unique_ptr<Storage> state_;
public:
 Qwen4CudaGdnInputTp2(Qwen4Weights& pack, size_t hidden, size_t key_width, size_t value_width, size_t value_heads);
 ~Qwen4CudaGdnInputTp2();
 std::array<std::array<Qwen4DeviceActivation,6>,2> project(Qwen4DeviceActivation input);
 void wait_for_consumers(const std::array<Qwen4DeviceActivation,2>& consumers);
 void synchronize() noexcept;
};
}
