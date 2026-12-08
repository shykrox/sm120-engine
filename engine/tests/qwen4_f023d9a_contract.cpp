#include "../backends/qwen4_gdn_tree_host.hpp"
#include <type_traits>
using namespace sm120;
using Sig=Qwen4GdnTreeHostResult(*)(int,size_t,size_t,size_t,size_t,size_t,float,
 std::span<const int>,std::span<const std::vector<float>>,std::span<const float>,std::span<const float>,
 std::span<const float>,std::span<const float>,const Qwen4DeviceSnapshotPtr&,const Qwen4DeviceSnapshotPtr&);
static_assert(std::is_same_v<decltype(static_cast<Sig>(&qwen4_gdn_tree_host)),Sig>);
int main(){}
