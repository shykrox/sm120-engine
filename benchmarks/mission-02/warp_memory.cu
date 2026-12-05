#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CUDA(call) do { \
    const cudaError_t status_for_cuda_call = (call); \
    if (status_for_cuda_call != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status_for_cuda_call)); \
        std::exit(1); \
    } \
} while (false)

constexpr int threads = 128;
constexpr int samples = 7;
constexpr uint32_t seed = 0x5080135;

__device__ __forceinline__ void nvfp4(float (&acc)[4], uint32_t a, uint32_t b,
                                      uint32_t a_scale, uint32_t b_scale) {
    const uint16_t selector = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %4, %4, %4}, {%5, %5},"
        " {%0, %1, %2, %3}, {%6}, {%8, %8}, {%7}, {%8, %8};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a), "r"(b), "r"(a_scale), "r"(b_scale), "h"(selector));
}

__device__ __forceinline__ void mxfp4(float (&acc)[4], uint32_t a, uint32_t b,
                                      uint32_t a_scale, uint32_t b_scale) {
    const uint16_t selector = 0;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X."
        "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %4, %4, %4}, {%5, %5},"
        " {%0, %1, %2, %3}, {%6}, {%8, %8}, {%7}, {%8, %8};\n"
        : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
        : "r"(a), "r"(b), "r"(a_scale), "r"(b_scale), "h"(selector));
}

template <bool use_mxfp4 = false>
__global__ void warp_mma(float *out, int iterations, uint32_t a, uint32_t b,
                          uint32_t as, uint32_t bs) {
    float acc[4] = {0, 0, 0, 0};
    for (int step = 0; step < iterations; ++step) {
        if constexpr (use_mxfp4) mxfp4(acc, a, b, as, bs);
        else nvfp4(acc, a, b, as, bs);
    }
    const size_t base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    for (int j = 0; j < 4; ++j) out[base + j] = acc[j];
}

__global__ void initialize(uint4 *dst, size_t count) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        uint32_t x = static_cast<uint32_t>(i) ^ seed;
        dst[i] = make_uint4(x, x + 1U, ~x, x * 2654435761U);
    }
}

__global__ void stream_copy(uint4 *dst, const uint4 *src, size_t count) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

__global__ void verify_memory(const uint4 *dst, size_t count, unsigned *errors) {
    unsigned local = 0;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        uint32_t x = static_cast<uint32_t>(i) ^ seed;
        uint4 row = dst[i];
        local += row.x != x || row.y != x + 1U || row.z != ~x || row.w != x * 2654435761U;
    }
    if (local) atomicAdd(errors, local);
}

class Events {
public:
    Events() { CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&stop)); }
    ~Events() { cudaEventDestroy(start); cudaEventDestroy(stop); }
    cudaEvent_t start{}, stop{};
    void begin() { CUDA(cudaEventRecord(start)); }
    float end() {
        CUDA(cudaEventRecord(stop));
        CUDA(cudaEventSynchronize(stop));
        float ms = 0;
        CUDA(cudaEventElapsedTime(&ms, start, stop));
        return ms;
    }
};

static double since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

template <bool use_mxfp4 = false>
static int inspect_mma(const char *test, uint32_t a, uint32_t b, uint32_t scale, float expected,
                       int iterations, int repeats, int blocks, int gpu, uint32_t b_scale = 0x38383838U) {
    std::vector<float> output(size_t(blocks) * threads * 4);
    float *device;
    CUDA(cudaMalloc(&device, output.size() * sizeof(float)));
    Events timer;
    int failed = 0;
    for (int rep = -1; rep < repeats; ++rep) {
        const auto host = std::chrono::steady_clock::now();
        timer.begin();
        warp_mma<use_mxfp4><<<blocks, threads>>>(device, iterations, a, b, scale, b_scale);
        CUDA(cudaGetLastError());
        const float ms = timer.end();
        const double host_ms = since(host);
        CUDA(cudaMemcpy(output.data(), device, output.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float max_error = 0;
        for (float value : output) {
            if (!std::isfinite(value)) { max_error = INFINITY; break; }
            max_error = std::max(max_error, std::fabs(value - expected * iterations));
        }
        failed |= max_error != 0.0f;
        const double flops = (double)blocks * (threads / 32) * iterations * (2 * 16 * 8 * 64);
        std::printf("%s,%d,%d,0,%d,%d,%d,%.9g,%.9g,%.9g,%.9g,%u\n",
                    test, gpu, rep, blocks, threads, iterations, ms, host_ms,
                    ms > 0 ? flops / ms / 1e9 : 0, max_error, seed);
    }
    CUDA(cudaFree(device));
    return failed;
}

static int copy_memory(size_t mib, int gpu, int blocks) {
    const size_t bytes = mib * 1024 * 1024;
    const size_t count = bytes / sizeof(uint4);
    uint4 *a, *b;
    unsigned *errors;
    CUDA(cudaMalloc(&a, bytes));
    CUDA(cudaMalloc(&b, bytes));
    CUDA(cudaMalloc(&errors, sizeof(*errors)));
    initialize<<<blocks, threads>>>(a, count);
    CUDA(cudaMemset(b, 0, bytes));
    CUDA(cudaDeviceSynchronize());
    Events timer;
    const int iterations = 5;
    int failed = 0;
    for (int rep = -1; rep < samples; ++rep) {
        const auto host = std::chrono::steady_clock::now();
        timer.begin();
        for (int iter = 0; iter < iterations; ++iter) stream_copy<<<blocks, threads>>>(b, a, count);
        CUDA(cudaGetLastError());
        const float ms = timer.end();
        const double host_ms = since(host);
        CUDA(cudaMemset(errors, 0, sizeof(*errors)));
        verify_memory<<<blocks, threads>>>(b, count, errors);
        unsigned mismatch = 0;
        CUDA(cudaMemcpy(&mismatch, errors, sizeof(mismatch), cudaMemcpyDeviceToHost));
        failed |= mismatch != 0;
        std::printf("copy_GBs,%d,%d,%zu,%d,%d,%d,%.9g,%.9g,%.9g,%u,%u\n", gpu, rep, bytes,
                    blocks, threads, iterations, ms, host_ms, 2.0 * bytes * iterations / ms / 1e6,
                    mismatch, seed);
    }
    CUDA(cudaFree(errors));
    CUDA(cudaFree(b));
    CUDA(cudaFree(a));
    return failed;
}

static int overlap(int src, int blocks) {
    const int dst = 1 - src;
    const size_t bytes = 32UL * 1024 * 1024;
    const size_t count = bytes / sizeof(uint4);
    const int steps = 8192;
    const size_t outputs = size_t(blocks) * threads * 4;
    uint4 *input, *remote;
    float *device_output;
    unsigned *errors;
    CUDA(cudaSetDevice(dst));
    CUDA(cudaMalloc(&remote, bytes));
    CUDA(cudaMalloc(&errors, sizeof(*errors)));
    CUDA(cudaSetDevice(src));
    CUDA(cudaDeviceEnablePeerAccess(dst, 0));
    CUDA(cudaMalloc(&input, bytes));
    CUDA(cudaMalloc(&device_output, outputs * sizeof(float)));
    initialize<<<blocks, threads>>>(input, count);
    CUDA(cudaDeviceSynchronize());
    cudaStream_t compute, transfer;
    CUDA(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
    Events mma_timer, copy_timer;
    std::vector<float> output(outputs);
    bool passed = true;
    std::puts("src,dst,bytes,mode,sample,seed,mma_steps,mma_event_ms,copy_event_ms,host_ms,mma_errors,copy_errors,status");
    for (int rep = -1; rep < samples; ++rep) {
        for (const bool concurrent : {rep % 2 == 0, rep % 2 != 0}) {
            CUDA(cudaSetDevice(dst));
            CUDA(cudaMemset(remote, 0, bytes));
            CUDA(cudaDeviceSynchronize());
            CUDA(cudaSetDevice(src));
            const auto start = std::chrono::steady_clock::now();
            CUDA(cudaEventRecord(mma_timer.start, compute));
            warp_mma<><<<blocks, threads, 0, compute>>>(device_output, steps, 0x22222222U, 0x22222222U,
                                                     0x38383838U, 0x38383838U);
            CUDA(cudaGetLastError());
            CUDA(cudaEventRecord(mma_timer.stop, compute));
            if (!concurrent) CUDA(cudaStreamWaitEvent(transfer, mma_timer.stop));
            CUDA(cudaEventRecord(copy_timer.start, transfer));
            CUDA(cudaMemcpyPeerAsync(remote, dst, input, src, bytes, transfer));
            CUDA(cudaEventRecord(copy_timer.stop, transfer));
            CUDA(cudaStreamSynchronize(transfer));
            CUDA(cudaStreamSynchronize(compute));
            const double host_ms = since(start);
            float mma_ms, copy_ms;
            CUDA(cudaEventElapsedTime(&mma_ms, mma_timer.start, mma_timer.stop));
            CUDA(cudaEventElapsedTime(&copy_ms, copy_timer.start, copy_timer.stop));
            CUDA(cudaMemcpy(output.data(), device_output, outputs * sizeof(float), cudaMemcpyDeviceToHost));
            const auto mma_errors = std::count_if(output.begin(), output.end(),
                                                   [](float value) { return value != steps * 64.0f; });
            CUDA(cudaSetDevice(dst));
            CUDA(cudaMemset(errors, 0, sizeof(*errors)));
            verify_memory<<<blocks, threads>>>(remote, count, errors);
            CUDA(cudaGetLastError());
            unsigned copy_errors;
            CUDA(cudaMemcpy(&copy_errors, errors, sizeof(copy_errors), cudaMemcpyDeviceToHost));
            const bool exact = mma_errors == 0 && copy_errors == 0;
            passed &= exact;
            std::printf("%d,%d,%zu,%s,%d,%u,%d,%.9g,%.9g,%.9g,%zu,%u,%s\n",
                        src, dst, bytes, concurrent ? "concurrent" : "serial", rep, seed, steps,
                        mma_ms, copy_ms, host_ms, size_t(mma_errors), copy_errors, exact ? "ok" : "failed");
        }
    }
    CUDA(cudaSetDevice(dst));
    CUDA(cudaFree(errors));
    CUDA(cudaFree(remote));
    CUDA(cudaSetDevice(src));
    CUDA(cudaFree(device_output));
    CUDA(cudaFree(input));
    CUDA(cudaStreamDestroy(transfer));
    CUDA(cudaStreamDestroy(compute));
    return passed ? 0 : 4;
}

static int peer_event(int src, int blocks) {
    const int dst = 1 - src;
    bool passed = true;
    std::puts("src,dst,bytes,sample,seed,host_ms,mismatches,status");
    for (size_t bytes : {8192UL, 33554432UL}) {
        const size_t count = bytes / sizeof(uint4);
        uint4 *input, *remote;
        unsigned *errors;
        cudaStream_t producer, consumer;
        cudaEvent_t ready;
        CUDA(cudaSetDevice(src));
        CUDA(cudaMalloc(&input, bytes));
        CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
        CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        initialize<<<blocks, threads, 0, producer>>>(input, count);
        CUDA(cudaGetLastError());
        CUDA(cudaSetDevice(dst));
        CUDA(cudaMalloc(&remote, bytes));
        CUDA(cudaMalloc(&errors, sizeof(*errors)));
        CUDA(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
        for (int rep = -1; rep < samples; ++rep) {
            CUDA(cudaMemsetAsync(remote, 0, bytes, consumer));
            CUDA(cudaMemsetAsync(errors, 0, sizeof(*errors), consumer));
            CUDA(cudaStreamSynchronize(consumer));
            const auto start = std::chrono::steady_clock::now();
            CUDA(cudaSetDevice(src));
            CUDA(cudaMemcpyPeerAsync(remote, dst, input, src, bytes, producer));
            CUDA(cudaEventRecord(ready, producer));
            CUDA(cudaSetDevice(dst));
            CUDA(cudaStreamWaitEvent(consumer, ready));
            verify_memory<<<blocks, threads, 0, consumer>>>(remote, count, errors);
            CUDA(cudaGetLastError());
            CUDA(cudaStreamSynchronize(consumer));
            const double host_ms = since(start);
            unsigned mismatches;
            CUDA(cudaMemcpy(&mismatches, errors, sizeof(mismatches), cudaMemcpyDeviceToHost));
            passed &= mismatches == 0;
            std::printf("%d,%d,%zu,%d,%u,%.9g,%u,%s\n", src, dst, bytes, rep, seed,
                        host_ms, mismatches, mismatches == 0 ? "ok" : "failed");
        }
        CUDA(cudaStreamDestroy(consumer));
        CUDA(cudaFree(errors));
        CUDA(cudaFree(remote));
        CUDA(cudaSetDevice(src));
        CUDA(cudaEventDestroy(ready));
        CUDA(cudaStreamDestroy(producer));
        CUDA(cudaFree(input));
    }
    return passed ? 0 : 4;
}

static int graph_mma(int gpu) {
    constexpr int launches = 16;
    constexpr int steps = 32;
    constexpr int blocks = 84;
    constexpr size_t elements = size_t(blocks) * threads * 4;
    float *output;
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    CUDA(cudaMalloc(&output, elements * sizeof(float)));
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const auto eager = [&] {
        for (int i = 0; i < launches; ++i) {
            warp_mma<><<<blocks, threads, 0, stream>>>(output, steps, 0x22222222U, 0x22222222U,
                                                       0x38383838U, 0x38383838U);
        }
        CUDA(cudaGetLastError());
    };
    const auto setup = std::chrono::steady_clock::now();
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    eager();
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&executable, graph, 0));
    const double setup_ms = since(setup);
    Events timer;
    bool passed = true;
    std::vector<float> result(elements);
    std::puts("mode,gpu,launches,mma_steps,sample,seed,setup_ms,event_ms,host_ms,mismatches,status");
    for (int rep = -1; rep < samples; ++rep) {
        for (const bool captured : {rep % 2 == 0, rep % 2 != 0}) {
            CUDA(cudaMemsetAsync(output, 0, elements * sizeof(float), stream));
            CUDA(cudaStreamSynchronize(stream));
            const auto start = std::chrono::steady_clock::now();
            CUDA(cudaEventRecord(timer.start, stream));
            if (captured) CUDA(cudaGraphLaunch(executable, stream));
            else eager();
            CUDA(cudaEventRecord(timer.stop, stream));
            CUDA(cudaEventSynchronize(timer.stop));
            const double wall = since(start);
            float elapsed;
            CUDA(cudaEventElapsedTime(&elapsed, timer.start, timer.stop));
            CUDA(cudaMemcpy(result.data(), output, elements * sizeof(float), cudaMemcpyDeviceToHost));
            const auto mismatches = std::count_if(result.begin(), result.end(),
                                                   [](float value) { return value != steps * 64.0f; });
            passed &= mismatches == 0;
            std::printf("%s,%d,%d,%d,%d,%u,%.9g,%.9g,%.9g,%zu,%s\n",
                        captured ? "graph" : "eager", gpu, launches, steps, rep, seed,
                        captured ? setup_ms : 0.0, elapsed, wall, size_t(mismatches),
                        mismatches ? "failed" : "ok");
        }
    }
    CUDA(cudaGraphExecDestroy(executable));
    CUDA(cudaGraphDestroy(graph));
    CUDA(cudaStreamDestroy(stream));
    CUDA(cudaFree(output));
    return passed ? 0 : 4;
}

int main(int argc, char **argv) {
    if (argc != 3 || (std::strcmp(argv[1], "warp") && std::strcmp(argv[1], "memory") &&
                       std::strcmp(argv[1], "overlap") && std::strcmp(argv[1], "mxwarp") &&
                       std::strcmp(argv[1], "peer-event") && std::strcmp(argv[1], "graph")) ||
            (std::strcmp(argv[2], "0") && std::strcmp(argv[2], "1"))) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const int gpu = argv[2][0] - '0';
    CUDA(cudaSetDevice(gpu));
    cudaDeviceProp property{};
    CUDA(cudaGetDeviceProperties(&property, gpu));
    if (property.major != 12 || property.minor != 0) return 3;
    const int blocks = property.multiProcessorCount * 8;
    if (std::strcmp(argv[1], "overlap") == 0) return overlap(gpu, blocks);
    if (std::strcmp(argv[1], "graph") == 0) return graph_mma(gpu);
    if (std::strcmp(argv[1], "peer-event") == 0) {
        CUDA(cudaDeviceEnablePeerAccess(1 - gpu, 0));
        return peer_event(gpu, blocks);
    }
    std::puts("test,gpu,sample,bytes,blocks,threads,iterations,event_ms,host_ms,rate,error,seed");
    int failed = 0;
    if (std::strcmp(argv[1], "warp") == 0) {
        failed |= inspect_mma("nvfp4_ones", 0x22222222U, 0x22222222U, 0x38383838U, 64.0f, 1, 1, 1, gpu);
        failed |= inspect_mma("nvfp4_group_scale", 0x22222222U, 0x22222222U, 0x38383840U, 80.0f, 1, 1, 1, gpu);
        failed |= inspect_mma("nvfp4_signed", 0xAAAAAAAAU, 0x33333333U, 0x38383838U, -96.0f, 1, 1, 1, gpu);
        if (!failed) failed |= inspect_mma("nvfp4_dependent_TFLOPs", 0x22222222U, 0x22222222U,
                                            0x38383838U, 64.0f, 512, samples, blocks, gpu);
    } else if (std::strcmp(argv[1], "mxwarp") == 0) {
        constexpr uint32_t scales = 0x00007f7fU;
        failed |= inspect_mma<true>("mxfp4_ones", 0x22222222U, 0x22222222U, scales, 64.0f,
                                    1, 1, 1, gpu, scales);
        failed |= inspect_mma<true>("mxfp4_group_scale", 0x22222222U, 0x22222222U, 0x00007f80U, 96.0f,
                                    1, 1, 1, gpu, scales);
        failed |= inspect_mma<true>("mxfp4_signed", 0xAAAAAAAAU, 0x33333333U, scales, -96.0f,
                                    1, 1, 1, gpu, scales);
        if (!failed) failed |= inspect_mma<true>("mxfp4_dependent_TFLOPs", 0x22222222U, 0x22222222U,
                                                 scales, 64.0f, 512, samples, blocks, gpu, scales);
    } else {
        for (size_t size : {1UL, 8UL, 24UL, 48UL, 128UL, 256UL}) failed |= copy_memory(size, gpu, blocks);
    }
    CUDA(cudaDeviceReset());
    return failed ? 4 : 0;
}
