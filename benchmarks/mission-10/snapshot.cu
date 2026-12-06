#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string_view>

static void check(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

// Thirty GDN layers, sixteen local value heads, three BF16 convolution rows.
constexpr size_t bytes = 30 * (16 * 128 * 128 * sizeof(float) + 4096 * 3 * sizeof(uint16_t));

struct Rank {
    int id;
    cudaStream_t stream{};
    cudaEvent_t start{}, stop{};
    cudaGraphExec_t graph[2]{};
    unsigned char *live{}, *journal{};

    explicit Rank(int device) : id(device) {}

    void init() {
        check(cudaSetDevice(id));
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&stop));
        check(cudaMalloc(&live, bytes));
        check(cudaMalloc(&journal, bytes));
        check(cudaMemsetAsync(live, id + 41, bytes, stream));
        check(cudaMemsetAsync(journal, 0, bytes, stream));
        check(cudaStreamSynchronize(stream));
        for (int restore : {0, 1}) {
            cudaGraph_t captured{};
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            copy(restore);
            check(cudaStreamEndCapture(stream, &captured));
            check(cudaGraphInstantiate(&graph[restore], captured, 0));
            check(cudaGraphDestroy(captured));
        }
    }

    void copy(bool restore) const {
        check(cudaMemcpyAsync(restore ? live : journal, restore ? journal : live, bytes,
                              cudaMemcpyDeviceToDevice, stream));
    }

    void run(bool restore, bool captured) const {
        if (captured) check(cudaGraphLaunch(graph[restore], stream));
        else copy(restore);
    }

    ~Rank() {
        cudaSetDevice(id);
        for (auto item : graph) if (item) cudaGraphExecDestroy(item);
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
        if (stream) cudaStreamDestroy(stream);
        cudaFree(live);
        cudaFree(journal);
    }
};

__global__ void verify_restored(const unsigned char* live, unsigned expected, unsigned* mismatches) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < bytes;
         i += size_t(blockDim.x) * gridDim.x)
        if (live[i] != expected) atomicExch(mismatches, 1);
}

int main() try {
    constexpr int repetitions = 20;
    std::array<Rank, 2> ranks{Rank(0), Rank(1)};
    for (auto& rank : ranks) rank.init();
    std::cout << "op,mode,trial,bytes_per_rank,rank0_us,rank1_us,host_barrier_us\n";
    for (bool captured : {false, true}) {
        for (bool restore : {false, true}) {
            for (int trial = 0; trial < 5; ++trial) {
                for (auto& rank : ranks) {
                    check(cudaSetDevice(rank.id));
                    for (int i = 0; i < 4; ++i) rank.run(restore, captured);
                    check(cudaStreamSynchronize(rank.stream));
                }
                std::array<float, 2> milliseconds{};
                double host_us = 0;
                for (int i = 0; i < repetitions; ++i) {
                    const auto begin = std::chrono::steady_clock::now();
                    for (auto& rank : ranks) {
                        check(cudaSetDevice(rank.id));
                        check(cudaEventRecord(rank.start, rank.stream));
                        rank.run(restore, captured);
                        check(cudaEventRecord(rank.stop, rank.stream));
                    }
                    for (auto& rank : ranks) {
                        check(cudaSetDevice(rank.id));
                        check(cudaEventSynchronize(rank.stop));
                    }
                    host_us += std::chrono::duration<double, std::micro>(
                        std::chrono::steady_clock::now() - begin).count();
                    for (auto& rank : ranks) {
                        check(cudaSetDevice(rank.id));
                        float elapsed = 0;
                        check(cudaEventElapsedTime(&elapsed, rank.start, rank.stop));
                        milliseconds[rank.id] += elapsed;
                    }
                }
                std::cout << (restore ? "restore" : "snapshot") << ',' << (captured ? "graph" : "eager")
                          << ',' << trial + 1 << ',' << bytes << ',' << milliseconds[0] * 1000 / repetitions
                          << ',' << milliseconds[1] * 1000 / repetitions << ',' << host_us / repetitions << '\n';
            }
        }
        for (auto& rank : ranks) {
            check(cudaSetDevice(rank.id));
            check(cudaMemsetAsync(rank.live, 0, bytes, rank.stream));
            rank.run(true, captured);
            unsigned* mismatch{};
            check(cudaMalloc(&mismatch, sizeof(unsigned)));
            check(cudaMemsetAsync(mismatch, 0, sizeof(unsigned), rank.stream));
            verify_restored<<<256, 256, 0, rank.stream>>>(rank.live, rank.id + 41, mismatch);
            check(cudaGetLastError());
            unsigned host = 0;
            check(cudaMemcpyAsync(&host, mismatch, sizeof(host), cudaMemcpyDeviceToHost, rank.stream));
            check(cudaStreamSynchronize(rank.stream));
            check(cudaFree(mismatch));
            if (host) throw std::runtime_error("restored bytes did not match");
        }
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
