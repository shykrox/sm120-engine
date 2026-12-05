#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nccl.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Scalar = __nv_bfloat16;
using Clock = std::chrono::steady_clock;
constexpr std::size_t MiB = 1024 * 1024;
constexpr std::size_t max_bytes = 32 * MiB;
constexpr int threads = 256;
enum Op { all_reduce, all_gather, reduce_scatter, custom_all_reduce };
constexpr std::array<std::string_view, 4> names{
    "all_reduce", "all_gather", "reduce_scatter", "custom_all_reduce"};
constexpr const char* usage =
    "Usage: collectives [--list | --case all_reduce|all_gather|reduce_scatter|custom_all_reduce]\n"
    "  [--bytes N] [--gpu-a N --gpu-b N] [--warmup N] [--samples N] [--iterations N]\n"
    "  BF16 input per rank, 8 bytes to 32 MiB in multiples of 8. Defaults: all_reduce, 8192 B.\n"
    "  Exit status: 0 success, 1 execution error, 2 invalid arguments, 3 unsupported peer access.\n";

struct Options {
    Op op = all_reduce;
    int devices[2] = {0, 1};
    int warmup = 3;
    int samples = 3;
    int iterations = 0;
    std::size_t bytes = 8192;
    bool list = false;
    bool help = false;
};

int number(std::string_view value, int min, int max) {
    int parsed = 0;
    const auto* end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, parsed);
    if (result.ec != std::errc{} || result.ptr != end || parsed < min || parsed > max) {
        throw std::invalid_argument("value out of range: " + std::string(value));
    }
    return parsed;
}

int iteration_limit(std::size_t bytes) { return std::min<std::size_t>(128, 64 * MiB / bytes); }

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view key = argv[i];
        if (key == "--list") { options.list = true; continue; }
        if (key == "--help" || key == "-h") { options.help = true; continue; }
        if (++i == argc) throw std::invalid_argument("missing value for " + std::string(key));
        const std::string_view value = argv[i];
        if (key == "--case") {
            const auto operation = std::find(names.begin(), names.end(), value);
            if (operation == names.end()) throw std::invalid_argument("unknown case: " + std::string(value));
            options.op = static_cast<Op>(operation - names.begin());
        } else if (key == "--bytes") options.bytes = number(value, 8, max_bytes);
        else if (key == "--gpu-a") options.devices[0] = number(value, 0, 1024);
        else if (key == "--gpu-b") options.devices[1] = number(value, 0, 1024);
        else if (key == "--warmup") options.warmup = number(value, 1, 8);
        else if (key == "--samples") options.samples = number(value, 1, 15);
        else if (key == "--iterations") options.iterations = number(value, 1, 128);
        else throw std::invalid_argument("unknown option: " + std::string(key));
    }
    if (options.bytes % 8) throw std::invalid_argument("byte counts must be multiples of 8");
    if (options.devices[0] == options.devices[1]) throw std::invalid_argument("use two distinct GPU ordinals");
    const int limit = iteration_limit(options.bytes);
    if (options.iterations > limit) throw std::invalid_argument("--iterations exceeds the 64 MiB input budget");
    if (!options.iterations) options.iterations = limit;
    return options;
}

std::size_t output_bytes(Op op, std::size_t bytes) {
    if (op == all_gather) return 2 * bytes;
    if (op == reduce_scatter) return bytes / 2;
    return bytes;
}

struct Error : std::runtime_error {
    const char* domain;
    int code;
    Error(const char* domain, int code, const char* call, const char* detail)
        : std::runtime_error(std::string(call) + ": " + detail), domain(domain), code(code) {}
};

void cuda_check(cudaError_t code, const char* call) {
    if (code != cudaSuccess) throw Error("cuda", code, call, cudaGetErrorString(code));
}
void nccl_check(ncclResult_t code, const char* call) {
    if (code != ncclSuccess) throw Error("nccl", code, call, ncclGetErrorString(code));
}
#define CUDA(call) cuda_check((call), #call)
#define NCCL(call) nccl_check((call), #call)

// The result remains exactly representable in BF16. Scatter slices carry different offsets.
__host__ __device__ int input_value(std::size_t index, int rank, int seed, std::size_t split) {
    std::uint32_t bits = static_cast<std::uint32_t>(index) + 0x9e3779b9u * (2 * seed + rank + 1);
    bits ^= bits >> 16;
    bits *= 0x7feb352du;
    bits ^= bits >> 15;
    return int(bits & 15u) + 24 * rank + 32 * (index >= split);
}

__global__ void initialize(Scalar* buffer, std::size_t count, int rank, int seed, std::size_t split) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        buffer[i] = __float2bfloat16_rn(rank < 0 ? -1.0f : float(input_value(i, rank, seed, split)));
    }
}

__global__ void sum_remote(Scalar* output, const Scalar* local, const Scalar* peer, std::size_t count) {
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        output[i] = __float2bfloat16_rn(__bfloat162float(local[i]) + __bfloat162float(peer[i]));
    }
}

int blocks(std::size_t count) { return std::min<std::size_t>((count + threads - 1) / threads, 1024); }

struct Rank {
    cudaStream_t stream{};
    cudaEvent_t start{}, stop{};
    Scalar* input = nullptr;
    Scalar* output = nullptr;
    bool peer_enabled = false;
};

struct Job {
    const Options& options;
    Rank rank[2]{};
    ncclComm_t comm[2]{};
    bool prepared = false;

    explicit Job(const Options& options) : options(options) {}
    Job(const Job&) = delete;
    Job& operator=(const Job&) = delete;

    ~Job() {
        if (comm[0] || comm[1]) {
            const auto code = ncclGroupStart();
            report_cleanup(code, "ncclGroupStart(abort)");
            if (code == ncclSuccess) {
                for (auto handle : comm) if (handle) report_cleanup(ncclCommAbort(handle), "ncclCommAbort");
                report_cleanup(ncclGroupEnd(), "ncclGroupEnd(abort)");
            }
        }
        if (!prepared) return;
        // Both ranks must stop accessing peer buffers before either buffer is released.
        for (int i = 0; i < 2; ++i) {
            if (!rank[i].stream) continue;
            const auto code = cudaSetDevice(options.devices[i]);
            report_cleanup(code, "cudaSetDevice(drain)");
            if (code == cudaSuccess) report_cleanup(cudaStreamSynchronize(rank[i].stream), "cudaStreamSynchronize");
        }
        for (int i = 0; i < 2; ++i) {
            auto& current = rank[i];
            const auto code = cudaSetDevice(options.devices[i]);
            report_cleanup(code, "cudaSetDevice(cleanup)");
            if (code != cudaSuccess) continue;
            if (current.input) report_cleanup(cudaFree(current.input), "cudaFree(input)");
            if (current.output) report_cleanup(cudaFree(current.output), "cudaFree(output)");
            if (current.start) report_cleanup(cudaEventDestroy(current.start), "cudaEventDestroy(start)");
            if (current.stop) report_cleanup(cudaEventDestroy(current.stop), "cudaEventDestroy(stop)");
            if (current.stream) report_cleanup(cudaStreamDestroy(current.stream), "cudaStreamDestroy");
            if (current.peer_enabled) {
                report_cleanup(cudaDeviceDisablePeerAccess(options.devices[1 - i]), "cudaDeviceDisablePeerAccess");
            }
        }
    }

    static inline bool cleanup_failed = false;
    static void report_cleanup(cudaError_t code, const char* call) {
        if (code == cudaSuccess) return;
        cleanup_failed = true;
        std::fprintf(stderr, "%s: %s\n", call, cudaGetErrorString(code));
    }
    static void report_cleanup(ncclResult_t code, const char* call) {
        if (code == ncclSuccess) return;
        cleanup_failed = true;
        std::fprintf(stderr, "%s: %s\n", call, ncclGetErrorString(code));
    }

    bool prepare() {
        const bool custom = options.op == custom_all_reduce;
        if (custom) {
            for (int i = 0; i < 2; ++i) {
                int accessible = 0;
                CUDA(cudaDeviceCanAccessPeer(&accessible, options.devices[i], options.devices[1 - i]));
                if (!accessible) return false;
            }
        }
        prepared = true;
        for (int i = 0; i < 2; ++i) {
            auto& current = rank[i];
            CUDA(cudaSetDevice(options.devices[i]));
            if (custom) {
                const auto code = cudaDeviceEnablePeerAccess(options.devices[1 - i], 0);
                if (code == cudaErrorPeerAccessAlreadyEnabled) (void)cudaGetLastError();
                else {
                    cuda_check(code, "cudaDeviceEnablePeerAccess");
                    current.peer_enabled = true;
                }
            }
            CUDA(cudaStreamCreateWithFlags(&current.stream, cudaStreamNonBlocking));
            CUDA(cudaEventCreate(&current.start));
            CUDA(cudaEventCreate(&current.stop));
            CUDA(cudaMalloc(&current.input, options.bytes));
            CUDA(cudaMalloc(&current.output, output_bytes(options.op, options.bytes)));
        }
        if (!custom) NCCL(ncclCommInitAll(comm, 2, options.devices));
        return true;
    }

    ncclResult_t enqueue(int i, std::size_t count) const {
        const auto& r = rank[i];
        switch (options.op) {
            case all_reduce: return ncclAllReduce(r.input, r.output, count, ncclBfloat16, ncclSum, comm[i], r.stream);
            case all_gather: return ncclAllGather(r.input, r.output, count, ncclBfloat16, comm[i], r.stream);
            case reduce_scatter: return ncclReduceScatter(r.input, r.output, count / 2, ncclBfloat16, ncclSum, comm[i], r.stream);
            case custom_all_reduce: break;
        }
        return ncclInvalidArgument;
    }

    void finalize() {
        if (!comm[0]) return;
        NCCL(ncclGroupStart());
        const auto first = ncclCommFinalize(comm[0]);
        const auto second = ncclCommFinalize(comm[1]);
        const auto end = ncclGroupEnd();
        nccl_check(first, "ncclCommFinalize(A)");
        nccl_check(second, "ncclCommFinalize(B)");
        nccl_check(end, "ncclGroupEnd(finalize)");
        ncclResult_t destroyed[2];
        for (int i = 0; i < 2; ++i) {
            destroyed[i] = ncclCommDestroy(comm[i]);
            comm[i] = nullptr;
        }
        nccl_check(destroyed[0], "ncclCommDestroy(A)");
        nccl_check(destroyed[1], "ncclCommDestroy(B)");
    }
};

void csv_text(const char* value) {
    std::putchar('"');
    for (; *value; ++value) {
        if (*value == '"') std::putchar('"');
        std::putchar(*value);
    }
    std::putchar('"');
}

struct Record {
    int sample = -2;
    int repetitions = 0;
    float a_ms = 0, b_ms = 0;
    double host_ms = 0;
    bool timed = false;
};

void row(const Options& options, int version, const Record& result, const char* record,
         const char* status, const char* domain = "", int code = 0, const char* detail = "") {
    std::printf("%s,%s,bf16,%d,%d,%zu,%zu,%d,%d,%d,%s,", record, names[options.op].data(),
                options.devices[0], options.devices[1], options.bytes, output_bytes(options.op, options.bytes),
                result.sample, result.repetitions, version, status);
    if (result.timed) std::printf("%.9f,%.9f,%.9f,", result.a_ms, result.b_ms, result.host_ms);
    else std::fputs(",,,", stdout);
    std::printf("%s,%d,", domain, code);
    csv_text(detail);
    std::putchar('\n');
}

int expected(Op op, int rank, int seed, std::size_t index, std::size_t count) {
    if (op == all_gather) return input_value(index % count, index / count, seed, count);
    if (op == reduce_scatter) index += rank * (count / 2);
    const std::size_t split = op == reduce_scatter ? count / 2 : count;
    return input_value(index, 0, seed, split) + input_value(index, 1, seed, split);
}

void verify(const Job& job, int seed, std::vector<Scalar>& scratch) {
    const auto& options = job.options;
    const auto input = options.bytes / sizeof(Scalar);
    const auto output = output_bytes(options.op, options.bytes) / sizeof(Scalar);
    for (int rank = 0; rank < 2; ++rank) {
        CUDA(cudaSetDevice(options.devices[rank]));
        for (std::size_t offset = 0; offset < output; offset += scratch.size()) {
            const auto count = std::min(scratch.size(), output - offset);
            CUDA(cudaMemcpy(scratch.data(), job.rank[rank].output + offset, count * sizeof(Scalar), cudaMemcpyDeviceToHost));
            for (std::size_t i = 0; i < count; ++i) {
                const int match = expected(options.op, rank, seed, offset + i, input);
                const float actual = __bfloat162float(scratch[i]);
                if (actual == float(match)) continue;
                throw Error("validation", 1, "mismatch", ("rank=" + std::to_string(rank) +
                    " index=" + std::to_string(offset + i) + " expected=" + std::to_string(match) +
                    " actual=" + std::to_string(actual)).c_str());
            }
        }
    }
}

void measure(Job& job, Record& result) {
    const auto& options = job.options;
    const auto input = options.bytes / sizeof(Scalar);
    const auto output = output_bytes(options.op, options.bytes) / sizeof(Scalar);
    const auto split = options.op == reduce_scatter ? input / 2 : input;
    const int seed = result.sample + 2;
    for (int i = 0; i < 2; ++i) {
        const auto& r = job.rank[i];
        CUDA(cudaSetDevice(options.devices[i]));
        initialize<<<blocks(input), threads, 0, r.stream>>>(r.input, input, i, seed, split);
        CUDA(cudaGetLastError());
        initialize<<<blocks(output), threads, 0, r.stream>>>(r.output, output, -1, seed, split);
        CUDA(cudaGetLastError());
        CUDA(cudaStreamSynchronize(r.stream));
    }
    const auto start = Clock::now();
    for (int i = 0; i < 2; ++i) {
        CUDA(cudaSetDevice(options.devices[i]));
        CUDA(cudaEventRecord(job.rank[i].start, job.rank[i].stream));
    }
    for (int rep = 0; rep < result.repetitions; ++rep) {
        if (options.op == custom_all_reduce) {
            for (int i = 0; i < 2; ++i) {
                const auto& r = job.rank[i];
                CUDA(cudaSetDevice(options.devices[i]));
                sum_remote<<<blocks(input), threads, 0, r.stream>>>(r.output, r.input, job.rank[1 - i].input, input);
                CUDA(cudaGetLastError());
            }
        } else {
            NCCL(ncclGroupStart());
            const auto first = job.enqueue(0, input);
            const auto second = job.enqueue(1, input);
            const auto end = ncclGroupEnd();
            nccl_check(first, "collective enqueue A");
            nccl_check(second, "collective enqueue B");
            nccl_check(end, "ncclGroupEnd(collective)");
        }
    }
    for (int i = 0; i < 2; ++i) {
        CUDA(cudaSetDevice(options.devices[i]));
        CUDA(cudaEventRecord(job.rank[i].stop, job.rank[i].stream));
    }
    for (const auto& r : job.rank) CUDA(cudaEventSynchronize(r.stop));
    result.host_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    for (int i = 0; i < 2; ++i) {
        const auto& r = job.rank[i];
        CUDA(cudaSetDevice(options.devices[i]));
        CUDA(cudaEventElapsedTime(i == 0 ? &result.a_ms : &result.b_ms, r.start, r.stop));
        if (job.comm[i]) {
            ncclResult_t asynchronous;
            NCCL(ncclCommGetAsyncError(job.comm[i], &asynchronous));
            nccl_check(asynchronous, "collective async state");
        }
    }
    result.timed = true;
}

int run(const Options& options) {
    std::puts("record,case,dtype,gpu_a,gpu_b,bytes,output_bytes,sample,iterations,nccl_version,status,event_a_ms,event_b_ms,host_ms,error_domain,error_code,detail");
    Record result;
    int version = 0;
    Job::cleanup_failed = false;
    Job job(options);
    try {
        NCCL(ncclGetVersion(&version));
        row(options, version, result, "case", "started");
        int count = 0;
        CUDA(cudaGetDeviceCount(&count));
        if (std::max(options.devices[0], options.devices[1]) >= count) {
            throw Error("device", 1, "startup", "selected CUDA ordinal is not visible");
        }
        if (!job.prepare()) {
            row(options, version, result, "case", "skipped", "peer", 0, "bilateral access unavailable");
            return 3;
        }
        std::vector<Scalar> scratch(std::min(output_bytes(options.op, options.bytes), MiB) / sizeof(Scalar));
        for (int sample = -1; sample < options.samples; ++sample) {
            result = Record{sample, sample < 0 ? options.warmup : options.iterations};
            measure(job, result);
            verify(job, sample + 2, scratch);
            if (sample >= 0) row(options, version, result, "measurement", "ok");
        }
        result = Record{};
        job.finalize();
        return 0;
    } catch (const Error& error) {
        std::fprintf(stderr, "%s\n", error.what());
        row(options, version, result, "error", "error", error.domain, error.code, error.what());
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        row(options, version, result, "error", "error", "host", 1, error.what());
    }
    return 1;
}
}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        const Options options = parse(argc, argv);
        if (options.help) {
            std::fputs(usage, stdout);
            return 0;
        }
        if (options.list) {
            std::puts("case,bytes,output_bytes,iterations");
            for (std::size_t bytes = 8; bytes <= max_bytes; bytes *= 2) {
                for (int i = 0; i < int(names.size()); ++i) {
                    std::printf("%s,%zu,%zu,%d\n", names[i].data(), bytes,
                                output_bytes(static_cast<Op>(i), bytes), iteration_limit(bytes));
                }
            }
            return 0;
        }
        const int status = run(options);
        if (status != 0 || !Job::cleanup_failed) return status;
        row(options, 0, {}, "error", "error", "cleanup", 1, "CUDA cleanup failed; see stderr");
        return 1;
    } catch (const std::invalid_argument& error) {
        std::fprintf(stderr, "%s\n%s", error.what(), usage);
        return 2;
    }
}
