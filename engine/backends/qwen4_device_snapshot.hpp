#pragma once
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <vector>
namespace sm120 {
// An immutable image, owned independently of its source backend. Images are
// retained in a bounded per-backend pool and returned only when unreferenced.
struct Qwen4SnapshotAllocationFailure : std::runtime_error {
    Qwen4SnapshotAllocationFailure() : std::runtime_error("insufficient VRAM for GDN checkpoint") {}
};
struct Qwen4DeviceSnapshot;
using Qwen4DeviceSnapshotPtr = std::shared_ptr<Qwen4DeviceSnapshot>;
void qwen4_snapshot_wait(const Qwen4DeviceSnapshotPtr& snapshot);
std::vector<float> qwen4_snapshot_read(const Qwen4DeviceSnapshotPtr& snapshot);
size_t qwen4_snapshot_bytes(const Qwen4DeviceSnapshotPtr& snapshot) noexcept;
int qwen4_snapshot_device(const Qwen4DeviceSnapshotPtr& snapshot) noexcept;
}
