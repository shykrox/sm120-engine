#include "../backends/qwen4_qsa_cuda.hpp"
#include <type_traits>
using namespace sm120;
using Sig=Qwen4CudaQsaCache::TreeHostResult(Qwen4CudaQsaCache::*)(size_t,std::span<const int>,std::span<const size_t>,std::span<const Qwen4DeviceActivation>);
static_assert(std::is_same_v<decltype(static_cast<Sig>(&Qwen4CudaQsaCache::tree_forward_device)),Sig>);
int main() {}
