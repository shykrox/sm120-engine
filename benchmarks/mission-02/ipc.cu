#include <cuda_runtime.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#define CUDA(call) do { \
    const cudaError_t code = (call); \
    if (code != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s (%d)\n", #call, cudaGetErrorString(code), int(code)); \
        std::exit(2); \
    } \
} while (false)

__host__ __device__ uint32_t pattern(size_t index, uint32_t seed) {
    uint32_t word = uint32_t(index) ^ seed;
    word ^= word >> 16;
    word *= 0x7feb352du;
    word ^= word >> 15;
    word *= 0x846ca68bu;
    return word ^ (word >> 16);
}

__global__ void fill(uint32_t* data, size_t count, uint32_t seed) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        data[i] = pattern(i, seed);
}

__global__ void copy_remote(const uint32_t* source, uint32_t* destination, size_t count) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
        destination[i] = source[i];
}

void exchange(int fd, void* buffer, size_t bytes, bool sending) {
    auto* data = static_cast<char*>(buffer);
    while (bytes) {
        ssize_t transferred = sending ? send(fd, data, bytes, MSG_NOSIGNAL) : recv(fd, data, bytes, 0);
        if (transferred < 0 && errno == EINTR) continue;
        if (transferred <= 0) {
            std::fprintf(stderr, "closed CUDA IPC control channel\n");
            std::exit(3);
        }
        data += transferred;
        bytes -= transferred;
    }
}

int reader(int fd, int dst, size_t words, int repeats, uint32_t seed) {
    cudaIpcMemHandle_t handle{};
    exchange(fd, &handle, sizeof(handle), false);
    CUDA(cudaSetDevice(dst));
    void* imported = nullptr;
    uint32_t* local = nullptr;
    CUDA(cudaIpcOpenMemHandle(&imported, handle, cudaIpcMemLazyEnablePeerAccess));
    CUDA(cudaMalloc(&local, words * sizeof(uint32_t)));
    std::vector<uint32_t> result(words);
    cudaEvent_t start, finish;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&finish));
    std::puts("src,dst,bytes,sample,seed,event_ms,mismatches,status");
    bool passed = true;
    for (int sample = -1; sample < repeats; ++sample) {
        const uint32_t sample_seed = seed + uint32_t(sample + 1);
        // Refresh the exporting allocation every trial to detect stale reads.
        uint32_t ready = 0;
        exchange(fd, &ready, sizeof(ready), false);
        if (ready != sample_seed) return 4;
        CUDA(cudaEventRecord(start));
        copy_remote<<<512, 256>>>(static_cast<const uint32_t*>(imported), local, words);
        CUDA(cudaGetLastError());
        CUDA(cudaEventRecord(finish));
        CUDA(cudaEventSynchronize(finish));
        float elapsed;
        CUDA(cudaEventElapsedTime(&elapsed, start, finish));
        CUDA(cudaMemcpy(result.data(), local, words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        size_t mismatches = 0;
        for (size_t i = 0; i < words; ++i) mismatches += result[i] != pattern(i, sample_seed);
        passed &= mismatches == 0;
        std::printf("%d,%d,%zu,%d,%u,%.9f,%zu,%s\n", 1 - dst, dst, words * sizeof(uint32_t),
                    sample, sample_seed, elapsed, mismatches, mismatches ? "failed" : "ok");
        exchange(fd, &ready, sizeof(ready), true);
    }
    CUDA(cudaEventDestroy(finish));
    CUDA(cudaEventDestroy(start));
    CUDA(cudaFree(local));
    CUDA(cudaIpcCloseMemHandle(imported));
    int closed = 1;
    exchange(fd, &closed, sizeof(closed), true);
    return passed ? 0 : 1;
}

int main(int argc, char** argv) {
    if (argc != 3 || (std::strcmp(argv[1], "0") && std::strcmp(argv[1], "1"))) return 2;
    const int src = std::atoi(argv[1]);
    char* end = nullptr;
    const unsigned long bytes = std::strtoul(argv[2], &end, 10);
    if (*end || bytes < 4 || bytes > 64 * 1024 * 1024 || bytes % 4) return 2;
    const size_t words = bytes / 4;
    const int repeats = 7;
    const uint32_t seed = 0x5080135u;
    int channel[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, channel)) return 3;
    const pid_t child = fork();
    if (child < 0) return 3;
    if (child == 0) {
        close(channel[0]);
        return reader(channel[1], 1 - src, words, repeats, seed);
    }
    close(channel[1]);
    CUDA(cudaSetDevice(src));
    uint32_t* source = nullptr;
    CUDA(cudaMalloc(&source, bytes));
    cudaIpcMemHandle_t handle{};
    CUDA(cudaIpcGetMemHandle(&handle, source));
    exchange(channel[0], &handle, sizeof(handle), true);
    for (int sample = -1; sample < repeats; ++sample) {
        uint32_t sample_seed = seed + uint32_t(sample + 1);
        fill<<<512, 256>>>(source, words, sample_seed);
        CUDA(cudaGetLastError());
        CUDA(cudaDeviceSynchronize());
        exchange(channel[0], &sample_seed, sizeof(sample_seed), true);
        uint32_t finished = 0;
        exchange(channel[0], &finished, sizeof(finished), false);
        if (finished != sample_seed) return 4;
    }
    int closed = 0;
    exchange(channel[0], &closed, sizeof(closed), false);
    CUDA(cudaFree(source));
    close(channel[0]);
    int status = 0;
    if (waitpid(child, &status, 0) != child || !WIFEXITED(status) || closed != 1) return 4;
    return WEXITSTATUS(status);
}
