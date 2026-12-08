#pragma once
#include "qwen4_hc_cuda.hpp"
#include "../model_formats/qwen4_weights.hpp"
#include <memory>
namespace sm120 {
// Single-submitter, GPU0-owned borrowed output. Consumer must be joined before reuse.
class Qwen4CudaQ8RowsTp2 {
 struct Storage; std::unique_ptr<Storage> state_;
public:
 explicit Qwen4CudaQ8RowsTp2(const Qwen4Weights::Q8Rows& weights);
 ~Qwen4CudaQ8RowsTp2();
 Qwen4DeviceActivation project(Qwen4DeviceActivation input);
 void wait_for_consumer(Qwen4DeviceActivation consumer);
 void synchronize() noexcept;
#ifdef SM120_F024A2_INJECT
 void inject_p2p_error_once();
#endif
};
}
