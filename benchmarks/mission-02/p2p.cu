#include <cuda_runtime.h>
#if __has_include("../../engine/common/splitmix64.hpp")
#include "../../engine/common/splitmix64.hpp"
#else
#include "splitmix64.hpp" // The isolated Mission 02 runner stages this header.
#endif

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using Word = std::uint64_t;
using Clock = std::chrono::steady_clock;
constexpr std::size_t MiB = 1024 * 1024;
constexpr std::size_t KiB = 1024;
constexpr std::size_t max_payload = 256 * MiB;
constexpr std::size_t batch_budget = 64 * MiB;
constexpr int threads = 256;

// src/dst always describe payload flow. Peer permissions describe pointer access.
enum class Operation { copy_peer, remote_read, remote_write, staged, copy_peer_bidir };
constexpr std::array<std::string_view, 5> names{
    "copy_peer", "remote_read", "remote_write", "staged", "copy_peer_bidir"};

struct Options {
    int gpu_a = 0;
    int gpu_b = 1;
    int samples = 3;
    int warmup = 3;
    int iterations = 0;
    std::size_t max_bytes = max_payload;
    std::size_t bytes = 0;
    std::optional<Operation> operation;
    std::string_view direction;
    bool matrix = false;
    bool smoke = false;
    bool capabilities = false;
    bool list = false;
    bool help = false;
};

constexpr const char* usage =
    "Usage: p2p [--smoke | --matrix | --capabilities] [--gpu-a N --gpu-b N]\n"
    "           [--case copy_peer|remote_read|remote_write|staged|copy_peer_bidir]\n"
    "           [--direction ab|ba] [--bytes N] [--max-bytes N]\n"
    "           [--samples N] [--warmup N] [--iterations N] [--list]\n"
    "Smoke sizes: 8 B, 4 KiB, 1 MiB. Matrix: powers of two from 8 B to 256 MiB.\n"
    "Byte flags accept multiples of 8. --list prints the schedule without CUDA.\n"
    "Exit status: 0 success, 1 execution error, 2 invalid arguments, 3 all cases skipped.\n";

std::size_t parse_integer(std::string_view value, std::size_t min, std::size_t max) {
    std::size_t number = 0;
    const char* end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, number);
    if (parsed.ec != std::errc{} || parsed.ptr != end || number < min || number > max) {
        throw std::invalid_argument("value out of range: " + std::string(value));
    }
    return number;
}

std::size_t parse_bytes(std::string_view value) {
    const auto bytes = parse_integer(value, sizeof(Word), max_payload);
    if (bytes % sizeof(Word) != 0) {
        throw std::invalid_argument("byte counts must be multiples of 8");
    }
    return bytes;
}

Options parse(int argc, char** argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string_view flag = argv[i];
        if (flag == "--help" || flag == "-h") { options.help = true; continue; }
        if (flag == "--smoke") { options.smoke = true; continue; }
        if (flag == "--matrix") { options.matrix = true; continue; }
        if (flag == "--capabilities") { options.capabilities = true; continue; }
        if (flag == "--list") { options.list = true; continue; }
        if (i + 1 == argc || std::string_view(argv[i + 1]).substr(0, 2) == "--") {
            throw std::invalid_argument("missing value for " + std::string(flag));
        }
        const std::string_view value = argv[++i];
        if (flag == "--gpu-a") options.gpu_a = parse_integer(value, 0, 1024);
        else if (flag == "--gpu-b") options.gpu_b = parse_integer(value, 0, 1024);
        else if (flag == "--samples") options.samples = parse_integer(value, 1, 15);
        else if (flag == "--warmup") options.warmup = parse_integer(value, 1, 8);
        else if (flag == "--iterations") options.iterations = parse_integer(value, 1, 1000);
        else if (flag == "--bytes") options.bytes = parse_bytes(value);
        else if (flag == "--max-bytes") options.max_bytes = parse_bytes(value);
        else if (flag == "--direction") {
            if (value != "ab" && value != "ba") throw std::invalid_argument("direction must be ab or ba");
            options.direction = value;
        } else if (flag == "--case") {
            const auto operation = std::find(names.begin(), names.end(), value);
            if (operation == names.end()) throw std::invalid_argument("unknown case: " + std::string(value));
            options.operation = static_cast<Operation>(operation - names.begin());
        } else {
            throw std::invalid_argument("unknown option: " + std::string(flag));
        }
    }
    if (options.gpu_a == options.gpu_b) throw std::invalid_argument("select distinct GPUs");
    if (int(options.smoke) + int(options.matrix) + int(options.capabilities) > 1) {
        throw std::invalid_argument("select one mode");
    }
    if (options.bytes > options.max_bytes) throw std::invalid_argument("--bytes exceeds --max-bytes");
    if (!options.direction.empty() && options.operation == Operation::copy_peer_bidir) {
        throw std::invalid_argument("--direction is implicit for copy_peer_bidir");
    }
    if (options.capabilities && (options.list || options.operation || options.bytes || !options.direction.empty() ||
                                 options.max_bytes != max_payload || options.samples != 3 || options.warmup != 3 ||
                                 options.iterations)) {
        throw std::invalid_argument("--capabilities accepts GPU selection only");
    }
    return options;
}

struct Case {
    Operation operation;
    std::string_view direction;
    int src;
    int dst;
    std::size_t bytes;
    int iterations;
};

std::vector<Case> schedule(const Options& options) {
    std::vector<std::size_t> sizes;
    if (options.bytes) {
        sizes.push_back(options.bytes);
    } else if (options.matrix) {
        for (std::size_t bytes = sizeof(Word); bytes <= options.max_bytes; bytes *= 2) sizes.push_back(bytes);
    } else {
        for (std::size_t bytes : {sizeof(Word), 4 * KiB, MiB}) {
            if (bytes <= options.max_bytes) sizes.push_back(bytes);
        }
    }
    std::vector<Case> result;
    for (const auto bytes : sizes) {
        const int limit = std::clamp(batch_budget / bytes, std::size_t(1), std::size_t(1000));
        if (options.iterations > limit) throw std::invalid_argument("--iterations exceeds the 64 MiB batch budget");
        const int iterations = options.iterations ? options.iterations : limit;
        for (std::size_t index = 0; index < names.size(); ++index) {
            const auto operation = static_cast<Operation>(index);
            if (options.operation && options.operation != operation) continue;
            if (operation == Operation::copy_peer_bidir) {
                if (options.direction.empty()) {
                    result.push_back({operation, "ab+ba", options.gpu_a, options.gpu_b, bytes, iterations});
                }
                continue;
            }
            if (options.direction != "ba") result.push_back({operation, "ab", options.gpu_a, options.gpu_b, bytes, iterations});
            if (options.direction != "ab") result.push_back({operation, "ba", options.gpu_b, options.gpu_a, bytes, iterations});
        }
    }
    return result;
}

struct Row {
    std::string record, operation, direction, src, dst, bytes, sample, iterations;
    std::string seed, reverse_seed, event_ms, aux_event_ms, host_ms, status, cuda_code, detail, value;

    void print() const {
        std::string line;
        for (const auto* field : {&record, &operation, &direction, &src, &dst, &bytes, &sample,
                                 &iterations, &seed, &reverse_seed, &event_ms, &aux_event_ms,
                                 &host_ms, &status, &cuda_code, &detail, &value}) {
            if (field != &record) line += ',';
            if (field->find_first_of(",\"\r\n") == std::string::npos) {
                line += *field;
                continue;
            }
            line += '"';
            for (const char c : *field) {
                if (c == '"') line += '"';
                line += c;
            }
            line += '"';
        }
        std::puts(line.c_str());
    }
};

Row case_row(const Case& task, const char* record) {
    Row row;
    row.record = record;
    row.operation = names[static_cast<std::size_t>(task.operation)];
    row.direction = task.direction;
    row.src = std::to_string(task.src);
    row.dst = std::to_string(task.dst);
    row.bytes = std::to_string(task.bytes);
    row.iterations = std::to_string(task.iterations);
    return row;
}

std::string cuda_detail(cudaError_t code, const char* call) {
    return std::string(call) + ": " + cudaGetErrorName(code) + ": " + cudaGetErrorString(code);
}

struct Failure : std::runtime_error {
    cudaError_t code;
    Failure(cudaError_t code, const char* call) : std::runtime_error(cuda_detail(code, call)), code(code) {}
};

void require(cudaError_t code, const char* call) {
    if (code != cudaSuccess) {
        const Failure failure(code, call);
        std::fprintf(stderr, "%s\n", failure.what());
        throw failure;
    }
}

#define CUDA(call) require((call), #call)

bool cleanup_failed = false;
void cleanup(cudaError_t code, const char* call) {
    if (code == cudaSuccess) return;
    cleanup_failed = true;
    std::fprintf(stderr, "cleanup: %s (%d)\n", cuda_detail(code, call).c_str(), static_cast<int>(code));
}

void meta(const char* type, int src, int dst, std::string_view direction, const char* name,
          const std::string& value, cudaError_t code = cudaSuccess) {
    Row row;
    row.record = type;
    row.operation = name;
    row.direction = direction;
    if (src >= 0) row.src = std::to_string(src);
    if (dst >= 0) row.dst = std::to_string(dst);
    row.status = code == cudaSuccess ? "ok" : "error";
    row.cuda_code = std::to_string(int(code));
    row.value = value;
    if (code != cudaSuccess) row.detail = cuda_detail(code, name);
    row.print();
}

bool peer_capability(int src, int dst, std::string_view direction) {
    int access = 0;
    CUDA(cudaDeviceCanAccessPeer(&access, src, dst));
    meta("capability", src, dst, direction, "can_access_peer", std::to_string(access));
    constexpr std::array attributes{
        std::pair{cudaDevP2PAttrPerformanceRank, "performance_rank"},
        std::pair{cudaDevP2PAttrAccessSupported, "access_supported"},
        std::pair{cudaDevP2PAttrNativeAtomicSupported, "native_atomic_supported"},
        std::pair{cudaDevP2PAttrCudaArrayAccessSupported, "cuda_array_access_supported"},
        std::pair{cudaDevP2PAttrOnlyPartialNativeAtomicSupported, "only_partial_native_atomic_supported"},
    };
    for (const auto& [attribute, name] : attributes) {
        int value = 0;
        const auto code = cudaDeviceGetP2PAttribute(&value, attribute, src, dst);
        meta("capability", src, dst, direction, name, code == cudaSuccess ? std::to_string(value) : "", code);
        if (code != cudaSuccess) (void)cudaGetLastError();
    }
    return access != 0;
}

void device_info(int owner) {
    cudaDeviceProp property{};
    char pci[32]{};
    CUDA(cudaGetDeviceProperties(&property, owner));
    CUDA(cudaDeviceGetPCIBusId(pci, sizeof(pci), owner));
    meta("device", owner, -1, "", "name", property.name);
    meta("device", owner, -1, "", "pci_bus_id", pci);
    meta("device", owner, -1, "", "compute_capability", std::to_string(property.major) + "." + std::to_string(property.minor));
    meta("device", owner, -1, "", "total_global_memory_bytes", std::to_string(property.totalGlobalMem));
    meta("device", owner, -1, "", "async_engine_count", std::to_string(property.asyncEngineCount));
    meta("device", owner, -1, "", "can_map_host_memory", std::to_string(property.canMapHostMemory));
    meta("device", owner, -1, "", "unified_addressing", std::to_string(property.unifiedAddressing));
}

struct PeerAccess {
    int owner;
    int peer;
    bool enabled_here = false;

    PeerAccess(int owner, int peer, std::string_view direction) : owner(owner), peer(peer) {
        CUDA(cudaSetDevice(owner));
        const auto result = cudaDeviceEnablePeerAccess(peer, 0);
        if (result == cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
            meta("access", owner, peer, direction, "enable_peer_access", "already_enabled");
            return;
        }
        meta("access", owner, peer, direction, "enable_peer_access", result == cudaSuccess ? "enabled" : "", result);
        require(result, "cudaDeviceEnablePeerAccess");
        enabled_here = true;
    }
    ~PeerAccess() {
        if (!enabled_here) return;
        const auto result = cudaSetDevice(owner);
        cleanup(result, "cudaSetDevice(peer owner)");
        if (result == cudaSuccess) cleanup(cudaDeviceDisablePeerAccess(peer), "cudaDeviceDisablePeerAccess");
    }
    PeerAccess(const PeerAccess&) = delete;
    PeerAccess& operator=(const PeerAccess&) = delete;
};

struct Stream {
    int owner;
    cudaStream_t handle{};

    explicit Stream(int owner) : owner(owner) {
        CUDA(cudaSetDevice(owner));
        CUDA(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking));
    }
    ~Stream() {
        const auto result = cudaSetDevice(owner);
        cleanup(result, "cudaSetDevice(stream owner)");
        if (result == cudaSuccess) cleanup(cudaStreamDestroy(handle), "cudaStreamDestroy");
    }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

struct Event {
    int owner;
    cudaEvent_t handle{};

    explicit Event(int owner) : owner(owner) {
        CUDA(cudaSetDevice(owner));
        CUDA(cudaEventCreate(&handle));
    }
    ~Event() {
        const auto result = cudaSetDevice(owner);
        cleanup(result, "cudaSetDevice(event owner)");
        if (result == cudaSuccess) cleanup(cudaEventDestroy(handle), "cudaEventDestroy");
    }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

struct Channel {
    Stream stream;
    Event start;
    Event stop;

    explicit Channel(int owner) : stream(owner), start(owner), stop(owner) {}
    void select() const { CUDA(cudaSetDevice(stream.owner)); }
    void begin() const { CUDA(cudaEventRecord(start.handle, stream.handle)); }
    void end() const { CUDA(cudaEventRecord(stop.handle, stream.handle)); }
    void sync() const { CUDA(cudaEventSynchronize(stop.handle)); }
    float elapsed() const {
        select();
        float ms = 0;
        CUDA(cudaEventElapsedTime(&ms, start.handle, stop.handle));
        return ms;
    }
};

// Drain any queued work before the pinned and device buffers unwind on error.
struct ErrorDrain {
    const Channel& source;
    const Channel& destination;
    int exception_count = std::uncaught_exceptions();

    ~ErrorDrain() {
        if (std::uncaught_exceptions() <= exception_count) return;
        for (const auto* channel : {&source, &destination}) {
            const auto code = cudaSetDevice(channel->stream.owner);
            cleanup(code, "cudaSetDevice(error drain)");
            if (code == cudaSuccess) cleanup(cudaStreamSynchronize(channel->stream.handle), "cudaStreamSynchronize(error drain)");
        }
    }
};

struct DeviceBuffer {
    int owner;
    Word* data = nullptr;

    DeviceBuffer(int owner, std::size_t bytes) : owner(owner) {
        CUDA(cudaSetDevice(owner));
        CUDA(cudaMalloc(&data, bytes));
    }
    ~DeviceBuffer() {
        const auto result = cudaSetDevice(owner);
        cleanup(result, "cudaSetDevice(buffer owner)");
        if (result == cudaSuccess) cleanup(cudaFree(data), "cudaFree");
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

struct PinnedBuffer {
    void* data = nullptr;

    explicit PinnedBuffer(std::size_t bytes) { CUDA(cudaHostAlloc(&data, bytes, cudaHostAllocPortable)); }
    ~PinnedBuffer() { cleanup(cudaFreeHost(data), "cudaFreeHost"); }
    PinnedBuffer(const PinnedBuffer&) = delete;
    PinnedBuffer& operator=(const PinnedBuffer&) = delete;
};

__host__ __device__ Word pattern(std::size_t index, Word seed) {
    return sm120::splitmix64_mix(static_cast<Word>(index) + seed);
}

__global__ void init_words(Word* data, std::size_t count, Word seed, bool poison) {
    const std::size_t stride = blockDim.x * gridDim.x;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        const Word value = pattern(i, seed);
        data[i] = poison ? ~value : value;
    }
}

__global__ void copy_words(Word* dst, const Word* src, std::size_t count) {
    const std::size_t stride = blockDim.x * gridDim.x;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) dst[i] = src[i];
}

int blocks_for(std::size_t count) { return std::min((count + threads - 1) / threads, std::size_t(1024)); }

struct Payload {
    DeviceBuffer src;
    DeviceBuffer dst;
    std::size_t bytes;

    Payload(int src_device, int dst_device, std::size_t bytes)
        : src(src_device, bytes), dst(dst_device, bytes), bytes(bytes) {}

    void initialize(const Channel& source, const Channel& destination, Word seed) const {
        const auto words = bytes / sizeof(Word);
        source.select();
        init_words<<<blocks_for(words), threads, 0, source.stream.handle>>>(src.data, words, seed, false);
        CUDA(cudaGetLastError());
        destination.select();
        init_words<<<blocks_for(words), threads, 0, destination.stream.handle>>>(dst.data, words, seed, true);
        CUDA(cudaGetLastError());
    }

    void copy_peer(cudaStream_t stream) const {
        CUDA(cudaMemcpyPeerAsync(dst.data, dst.owner, src.data, src.owner, bytes, stream));
    }

    void copy_kernel(cudaStream_t stream) const {
        const auto words = bytes / sizeof(Word);
        copy_words<<<blocks_for(words), threads, 0, stream>>>(dst.data, src.data, words);
        CUDA(cudaGetLastError());
    }

    void verify(Word seed, std::vector<Word>& scratch) const {
        CUDA(cudaSetDevice(dst.owner));
        const auto words = bytes / sizeof(Word);
        for (std::size_t offset = 0; offset < words; offset += scratch.size()) {
            const auto count = std::min(scratch.size(), words - offset);
            CUDA(cudaMemcpy(scratch.data(), dst.data + offset, count * sizeof(Word), cudaMemcpyDeviceToHost));
            for (std::size_t i = 0; i < count; ++i) {
                const Word expected = pattern(offset + i, seed);
                if (scratch[i] == expected) continue;
                std::ostringstream error;
                error << "mismatch src=" << src.owner << " dst=" << dst.owner
                      << " byte_offset=" << (offset + i) * sizeof(Word) << " expected=0x"
                      << std::hex << expected << " got=0x" << scratch[i];
                throw std::runtime_error(error.str());
            }
        }
    }
};

struct Timing {
    double event_ms = 0;
    double aux_event_ms = 0;
    double host_ms = 0;
};

double since(Clock::time_point begin) {
    return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
}

Timing time_staged(const Channel& source, const Channel& destination, const Payload& payload,
                   void* staging, int iterations) {
    Timing timing;
    const auto begin = Clock::now();
    for (int i = 0; i < iterations; ++i) {
        source.select();
        source.begin();
        CUDA(cudaMemcpyAsync(staging, payload.src.data, payload.bytes, cudaMemcpyDeviceToHost, source.stream.handle));
        source.end();
        source.sync();
        destination.select();
        destination.begin();
        CUDA(cudaMemcpyAsync(payload.dst.data, staging, payload.bytes, cudaMemcpyHostToDevice, destination.stream.handle));
        destination.end();
        destination.sync();
        timing.event_ms += source.elapsed();
        timing.aux_event_ms += destination.elapsed();
    }
    timing.host_ms = since(begin);
    return timing;
}

Timing time_direct(Operation operation, const Channel& source, const Channel& destination,
                   const Payload& payload, const std::optional<Payload>& reverse, int iterations) {
    const Channel& primary = operation == Operation::remote_read ? destination : source;
    const auto begin = Clock::now();
    primary.select();
    primary.begin();
    if (reverse) {
        destination.select();
        destination.begin();
    }
    for (int i = 0; i < iterations; ++i) {
        if (reverse) primary.select();
        if (operation == Operation::remote_read || operation == Operation::remote_write) {
            payload.copy_kernel(primary.stream.handle);
        } else {
            payload.copy_peer(primary.stream.handle);
        }
        if (reverse) {
            destination.select();
            reverse->copy_peer(destination.stream.handle);
        }
    }
    primary.select();
    primary.end();
    if (reverse) {
        destination.select();
        destination.end();
    }
    primary.select();
    primary.sync();
    if (reverse) {
        destination.select();
        destination.sync();
    }
    const double host_ms = since(begin);
    return {primary.elapsed(), reverse ? destination.elapsed() : 0, host_ms};
}

std::string ms_string(double ms) {
    std::ostringstream formatted;
    formatted << std::fixed << std::setprecision(9) << ms;
    return formatted.str();
}

void benchmark(const Case& task, const Options& options, Row& progress) {
    const bool reverse_read = task.operation == Operation::remote_read;
    const bool staged = task.operation == Operation::staged;
    const bool bidir = task.operation == Operation::copy_peer_bidir;
    std::optional<PeerAccess> primary_access;
    std::optional<PeerAccess> reverse_access;
    if (!staged) {
        const std::string_view opposite = task.direction == "ab" ? "ba" : "ab";
        primary_access.emplace(reverse_read ? task.dst : task.src, reverse_read ? task.src : task.dst,
                               bidir ? "ab" : (reverse_read ? opposite : task.direction));
        if (bidir) reverse_access.emplace(task.dst, task.src, "ba");
    }

    Channel source(task.src);
    Channel destination(task.dst);
    Payload payload(task.src, task.dst, task.bytes);
    std::optional<Payload> reverse;
    std::optional<PinnedBuffer> pinned;
    if (bidir) reverse.emplace(task.dst, task.src, task.bytes);
    if (staged) pinned.emplace(task.bytes);
    const ErrorDrain drain{source, destination};
    std::vector<Word> scratch(std::min(task.bytes, MiB) / sizeof(Word));
    progress = case_row(task, "measurement");
    for (int sample = -1; sample < options.samples; ++sample) {
        const Word seed = 0x3fc4c78ed4f85233ULL + Word(sample + 1) * 0x9e3779b97f4a7c15ULL
                          + (task.direction == "ba" ? 0x100000000ULL : 0);
        const Word reverse_seed = seed + 0x100000000ULL;
        const int repetitions = sample < 0 ? options.warmup : task.iterations;
        progress.sample = std::to_string(sample);
        progress.iterations = std::to_string(repetitions);
        progress.seed = std::to_string(seed);
        if (bidir) progress.reverse_seed = std::to_string(reverse_seed);
        progress.event_ms.clear();
        progress.aux_event_ms.clear();
        progress.host_ms.clear();
        payload.initialize(source, destination, seed);
        if (reverse) reverse->initialize(destination, source, reverse_seed);
        source.select();
        CUDA(cudaStreamSynchronize(source.stream.handle));
        destination.select();
        CUDA(cudaStreamSynchronize(destination.stream.handle));
        const Timing timing = staged ? time_staged(source, destination, payload, pinned->data, repetitions)
                                     : time_direct(task.operation, source, destination, payload, reverse, repetitions);
        progress.event_ms = ms_string(timing.event_ms);
        if (staged || bidir) progress.aux_event_ms = ms_string(timing.aux_event_ms);
        progress.host_ms = ms_string(timing.host_ms);
        payload.verify(seed, scratch);
        if (reverse) reverse->verify(reverse_seed, scratch);
        if (sample >= 0) {
            auto verified = progress;
            verified.status = "ok";
            verified.cuda_code = "0";
            verified.print();
        }
    }
}

void report_failure(Row row, const std::exception& error) {
    row.status = "error";
    row.detail = error.what();
    if (const auto* cuda_error = dynamic_cast<const Failure*>(&error)) {
        row.cuda_code = std::to_string(static_cast<int>(cuda_error->code));
    } else {
        std::fprintf(stderr, "%s\n", error.what());
    }
    row.print();
}

int run(const Options& options, const std::vector<Case>& tasks) {
    std::puts("record,case,direction,src,dst,bytes,sample,iterations,seed,reverse_seed,event_ms,aux_event_ms,host_ms,status,cuda_code,detail,value");
    Row progress;
    progress.record = "run";
    try {
        int driver = 0;
        int runtime = 0;
        int count = 0;
        CUDA(cudaDriverGetVersion(&driver));
        CUDA(cudaRuntimeGetVersion(&runtime));
        meta("run", -1, -1, "", "driver_version", std::to_string(driver));
        meta("run", -1, -1, "", "runtime_version", std::to_string(runtime));
        CUDA(cudaGetDeviceCount(&count));
        meta("run", -1, -1, "", "device_count", std::to_string(count));
        if (std::max(options.gpu_a, options.gpu_b) >= count) throw std::runtime_error("selected GPU ordinal is not visible");
        device_info(options.gpu_a);
        device_info(options.gpu_b);
        const bool ab = peer_capability(options.gpu_a, options.gpu_b, "ab");
        const bool ba = peer_capability(options.gpu_b, options.gpu_a, "ba");
        if (options.capabilities) return 0;
        int completed = 0;
        for (const auto& task : tasks) {
            progress = case_row(task, "case");
            const bool forward = task.direction == "ba" ? ba : ab;
            const bool backward = task.direction == "ba" ? ab : ba;
            bool supported = forward;
            if (task.operation == Operation::remote_read) supported = backward;
            if (task.operation == Operation::staged) supported = true;
            if (task.operation == Operation::copy_peer_bidir) supported = ab && ba;
            if (!supported) {
                progress.status = "skipped";
                progress.detail = "required direction reports can_access_peer=0";
                progress.print();
                continue;
            }
            {
                auto start = progress;
                start.status = "started";
                start.print();
            }
            benchmark(task, options, progress);
            if (cleanup_failed) throw std::runtime_error("CUDA resource cleanup failed; see stderr");
            ++completed;
        }
        return completed > 0 ? 0 : 3;
    } catch (const std::exception& error) {
        report_failure(progress, error);
        return 1;
    }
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
        const auto tasks = options.capabilities ? std::vector<Case>{} : schedule(options);
        if (options.list) {
            std::puts("case,direction,bytes,iterations");
            for (const auto& task : tasks) {
                std::printf("%s,%s,%zu,%d\n", names[static_cast<std::size_t>(task.operation)].data(),
                            task.direction.data(), task.bytes, task.iterations);
            }
            return 0;
        }
        return run(options, tasks);
    } catch (const std::invalid_argument& error) {
        std::fprintf(stderr, "%s\n%s", error.what(), usage);
        return 2;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
