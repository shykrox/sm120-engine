#pragma once
#include "qwen4_device_snapshot.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <vector>
namespace sm120 {
inline void snapshot_check(cudaError_t s, const char* op) {
    if (s != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(s));
}
struct Qwen4DeviceSnapshot {
    int device;
    size_t bytes;
    void* data = nullptr;
    cudaEvent_t ready = nullptr;
    Qwen4DeviceSnapshot(int d, size_t n) : device(d), bytes(n) {
        const auto allocated = cudaMalloc(&data, bytes);
        if (allocated == cudaErrorMemoryAllocation) throw Qwen4SnapshotAllocationFailure();
        snapshot_check(allocated, "allocate device checkpoint");
        const auto status = cudaEventCreateWithFlags(&ready, cudaEventDisableTiming);
        if (status != cudaSuccess) { cudaFree(data); data = nullptr; snapshot_check(status, "create checkpoint event"); }
    }
    ~Qwen4DeviceSnapshot() {
        int previous;
        if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device) != cudaSuccess) return;
        if (ready) { cudaEventSynchronize(ready); cudaEventDestroy(ready); }
        if (data) cudaFree(data);
        cudaSetDevice(previous);
    }
};
// All operations on a pool use its backend's stream. The event also tracks a
// pending restore, so recycling an image cannot race a consumer of that image.
struct Qwen4SnapshotPool {
    std::vector<Qwen4DeviceSnapshotPtr> slots;
    static constexpr size_t max_live = 16;
    Qwen4DeviceSnapshotPtr save(int device, const void* src, size_t bytes, cudaStream_t stream) {
        if (!bytes) return {};
        Qwen4DeviceSnapshotPtr slot;
        for (auto& candidate : slots) if (candidate.use_count() == 1) { slot = candidate; break; }
        if (!slot) {
            if (slots.size() == max_live) return {}; // Preserve unlimited live checkpoints via the host fallback.
            slot = std::make_shared<Qwen4DeviceSnapshot>(device, bytes);
            slots.push_back(slot);
        }
        if (slot->device != device || slot->bytes != bytes) throw std::logic_error("checkpoint pool geometry changed");
        snapshot_check(cudaStreamWaitEvent(stream, slot->ready, 0), "wait for checkpoint slot");
        snapshot_check(cudaMemcpyAsync(slot->data, src, bytes, cudaMemcpyDeviceToDevice, stream), "save device checkpoint");
        snapshot_check(cudaEventRecord(slot->ready, stream), "record device checkpoint");
        return slot;
    }
    static void restore(int device, void* dst, size_t bytes, cudaStream_t stream, const Qwen4DeviceSnapshotPtr& slot) {
        if (!bytes && !slot) return;
        if (!slot || slot->device != device || slot->bytes != bytes) throw std::invalid_argument("invalid device checkpoint");
        snapshot_check(cudaStreamWaitEvent(stream, slot->ready, 0), "wait for device checkpoint");
        snapshot_check(cudaMemcpyAsync(dst, slot->data, bytes, cudaMemcpyDeviceToDevice, stream), "restore device checkpoint");
        snapshot_check(cudaEventRecord(slot->ready, stream), "record checkpoint consumer");
    }
};
}
