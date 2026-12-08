#include "../backends/qwen4_qsa_cuda.hpp"
#include <type_traits>
using namespace sm120;
using S=Qwen4CudaQsaCache::OwnedTreeSuffix;
using F=S(Qwen4CudaQsaCache::*)(size_t,std::span<const int>,std::span<const size_t>,std::span<const Qwen4DeviceActivation>);
using C=void(Qwen4CudaQsaCache::*)(const S&,std::span<const size_t>);
static_assert(std::is_same_v<decltype(static_cast<F>(&Qwen4CudaQsaCache::tree_forward_owned)),F>);
static_assert(std::is_same_v<decltype(static_cast<C>(&Qwen4CudaQsaCache::commit_tree_owned)),C>);
