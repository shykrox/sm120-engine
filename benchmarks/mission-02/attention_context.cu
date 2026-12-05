// Split paged attention correctness probe, with native NVFP4 QK or scalar BF16 QK.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using Word = std::uint32_t;
using Bf16 = __nv_bfloat16;
constexpr int kDim = 128;
constexpr int kGqa = 4;
constexpr int kPage = 16;
constexpr int kTile = 8;
constexpr int kPartition = 256;
constexpr int kMaxContext = 256 * 1024;
constexpr int kMaxPartitions = kMaxContext / kPartition + 1;
constexpr int kWarmSamples = 9;
constexpr float kQFactor = 0.5f;
constexpr float kKFactor = 0.25f;
// A constant logit shift leaves the probabilities unchanged and makes exp(score) overflow.
constexpr float kLogitBias = 96.0f;
constexpr float kNegInf = -std::numeric_limits<float>::infinity();
const float kSoftmaxScale = 1.0f / std::sqrt(float(kDim));

struct PackedRow { Word values[kDim / 8]; Word scales[kDim / 64]; };
struct Bf16Row { Bf16 values[kDim]; };
struct Partial { float maximum, mass; float numerator[kDim]; };
struct Output { float lse; float values[kDim]; };

Word random_bits(Word& state) {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
}

PackedRow make_packed(Word seed) {
    constexpr Word factors[] = {0x28, 0x2c, 0x30, 0x34, 0x38, 0x3a, 0x3c, 0x40};
    PackedRow row{};
    for (Word& word : row.values) {
        word = random_bits(seed);
    }
    for (Word& word : row.scales) {
        for (int byte = 0; byte < 4; ++byte) {
            word |= factors[random_bits(seed) >> 29] << (8 * byte);
        }
    }
    return row;
}

PackedRow logical_key(int token) {
    return make_packed(0xc748b621u + 52711u * token);
}

float decode(const PackedRow& row, int d) {
    constexpr float magnitudes[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    const Word code = (row.values[d / 8] >> (4 * (d % 8))) & 0xf;
    const Word scale = (row.scales[d / 64] >> (8 * ((d / 16) % 4))) & 0xff;
    const float factor = std::ldexp(1.0f + float(scale & 7) / 8.0f, int(scale >> 3) - 7);
    return (code & 8 ? -magnitudes[code & 7] : magnitudes[code & 7]) * factor;
}

float logical_value(int token, int d) {
    Word bits = 0x28ab3c97u + 34379u * token + 11657u * d;
    return (int(random_bits(bits) >> 24) - 128) / 32.0f;
}

Bf16Row to_bf16(const PackedRow& row, float global_scale) {
    Bf16Row result{};
    for (int d = 0; d < kDim; ++d) {
        result.values[d] = __float2bfloat16(decode(row, d) * global_scale);
    }
    return result;
}

struct Fixture {
    explicit Fixture(int context)
        : pages(context / kPage), packed_k(context), bf16_k(context), bf16_v(context) {
        for (int h = 0; h < int(packed_q.size()); ++h) {
            packed_q[h] = make_packed(0xf5ea9193u + 2027u * h);
            if (h < kGqa) {
                bf16_q[h] = to_bf16(packed_q[h], kQFactor);
            }
        }
        for (int page = 0; page < int(pages.size()); ++page) {
            pages[page] = (int(pages.size()) - 1 - page + 17) % int(pages.size());
            for (int slot = 0; slot < kPage; ++slot) {
                const int token = page * kPage + slot;
                const int physical = pages[page] * kPage + slot;
                packed_k[physical] = logical_key(token);
                bf16_k[physical] = to_bf16(packed_k[physical], kKFactor);
                for (int d = 0; d < kDim; ++d) {
                    bf16_v[physical].values[d] = __float2bfloat16(logical_value(token, d));
                }
            }
        }
    }
    std::array<PackedRow, 16> packed_q{};
    std::array<Bf16Row, kGqa> bf16_q{};
    std::vector<int> pages;
    std::vector<PackedRow> packed_k;
    std::vector<Bf16Row> bf16_k, bf16_v;
};

struct Reference {
    std::vector<float> scores;
    std::array<Output, kGqa> output;
};

Reference oracle(const Fixture& fixture, int capacity, int visible) {
    Reference result{std::vector<float>(kGqa * capacity, kNegInf), {}};
    std::array<std::array<float, kDim>, kGqa> query{};
    for (int head = 0; head < kGqa; ++head) {
        for (int d = 0; d < kDim; ++d) {
            query[head][d] = decode(fixture.packed_q[head], d) * kQFactor;
        }
    }
    for (int token = 0; token < visible; ++token) {
        // Regenerate K in logical order without the page table or either GPU path's layout.
        const PackedRow packed = logical_key(token);
        std::array<float, kDim> key{};
        for (int d = 0; d < kDim; ++d) {
            key[d] = decode(packed, d) * kKFactor;
        }
        for (int head = 0; head < kGqa; ++head) {
            double dot = 0.0;
            for (int d = 0; d < kDim; ++d) {
                dot += double(query[head][d]) * key[d];
            }
            result.scores[head * capacity + token] = float(dot * kSoftmaxScale + kLogitBias);
        }
    }
    for (int head = 0; head < kGqa; ++head) {
        const float* row = result.scores.data() + head * capacity;
        const double maximum = *std::max_element(row, row + visible);
        double mass = 0.0;
        std::array<double, kDim> numerator{};
        for (int token = 0; token < visible; ++token) {
            const double weight = std::exp(double(row[token]) - maximum);
            mass += weight;
            for (int d = 0; d < kDim; ++d) {
                numerator[d] += weight * logical_value(token, d);
            }
        }
        result.output[head].lse = float(maximum + std::log(mass));
        for (int d = 0; d < kDim; ++d) {
            result.output[head].values[d] = float(numerator[d] / mass);
        }
    }
    return result;
}

__device__ int physical_slot(const int* pages, int token) {
    return kPage * pages[token / kPage] + token % kPage;
}

__global__ void native_qk(const PackedRow* query, const PackedRow* key_pages, const int* pages,
                          float* scores, int capacity, int visible, float scale) {
    const int group = threadIdx.x / 4;
    const int lane_in_group = threadIdx.x % 4;
    const int token_base = blockIdx.x * kTile;
    const PackedRow& key = key_pages[physical_slot(pages, token_base + group)];
    const PackedRow& q0 = query[group];
    const PackedRow& q1 = query[group + 8];
    const PackedRow& scale_q = query[group + 8 * (lane_in_group % 2)];
    const std::uint16_t selector = 0;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    // Same fragments, scales and PTX as the independently validated paged_qk.cu probe.
#pragma unroll
    for (int half = 0; half < kDim / 64; ++half) {
        const int part = half * 8 + lane_in_group;
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
            "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9},"
            " {%0, %1, %2, %3}, {%10}, {%12, %12}, {%11}, {%12, %12};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(q0.values[part]), "r"(q1.values[part]), "r"(q0.values[part + 4]),
              "r"(q1.values[part + 4]), "r"(key.values[part]), "r"(key.values[part + 4]),
              "r"(scale_q.scales[half]), "r"(key.scales[half]), "h"(selector));
    }
    if (group < kGqa) {
        const int token = token_base + 2 * lane_in_group;
        float* row = scores + group * capacity;
        row[token] = token < visible ? fmaf(d0, scale, kLogitBias) : -CUDART_INF_F;
        row[token + 1] = token + 1 < visible ? fmaf(d1, scale, kLogitBias) : -CUDART_INF_F;
    }
}

__global__ void bf16_qk(const Bf16Row* query, const Bf16Row* key_pages, const int* pages,
                        float* scores, int capacity, int visible, float scale) {
    const int head = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    for (int i = 0; i < kTile; ++i) {
        const int token = blockIdx.x * kTile + i;
        const Bf16Row& key = key_pages[physical_slot(pages, token)];
        float dot = 0.0f;
#pragma unroll
        for (int d = lane; d < kDim; d += 32) {
            dot = fmaf(__bfloat162float(query[head].values[d]), __bfloat162float(key.values[d]), dot);
        }
        for (int step = 16; step > 0; step /= 2) {
            dot += __shfl_down_sync(0xffffffffu, dot, step);
        }
        if (lane == 0) {
            scores[head * capacity + token] = token < visible ? fmaf(dot, scale, kLogitBias) : -CUDART_INF_F;
        }
    }
}

template <bool Max>
__device__ float block_reduce(float value, float* buffer) {
    const int lane = threadIdx.x;
    buffer[lane] = value;
    __syncthreads();
    for (int step = kDim / 2; step > 0; step /= 2) {
        if (lane < step) {
            buffer[lane] = Max ? fmaxf(buffer[lane], buffer[lane + step]) : buffer[lane] + buffer[lane + step];
        }
        __syncthreads();
    }
    const float result = buffer[0];
    __syncthreads();
    return result;
}

__global__ void partition_softmax_pv(const float* scores, const Bf16Row* value_pages,
                                    const int* pages, Partial* partial, int capacity) {
    __shared__ float weight[kPartition];
    __shared__ float reduce[kDim];
    const int d = threadIdx.x;
    const int head = blockIdx.y;
    const int part = blockIdx.x;
    const int token_base = part * kPartition;
    const float* row = scores + head * capacity + token_base;
    const float maximum = block_reduce<true>(fmaxf(row[d], row[d + kDim]), reduce);
    weight[d] = maximum == -CUDART_INF_F ? 0.0f : expf(row[d] - maximum);
    weight[d + kDim] = maximum == -CUDART_INF_F ? 0.0f : expf(row[d + kDim] - maximum);
    const float mass = block_reduce<false>(weight[d] + weight[d + kDim], reduce);
    float acc = 0.0f;
    for (int i = 0; i < kPartition; ++i) {
        const Bf16 val = value_pages[physical_slot(pages, token_base + i)].values[d];
        acc = fmaf(weight[i], __bfloat162float(val), acc);
    }
    Partial& destination = partial[head * gridDim.x + part];
    if (d == 0) {
        destination.maximum = maximum;
        destination.mass = mass;
    }
    destination.numerator[d] = acc;
}

__global__ void merge_partitions(const Partial* partial, Output* output, int count) {
    __shared__ float reduce[kDim];
    __shared__ float factor[kMaxPartitions];
    const int d = threadIdx.x;
    const Partial* row = partial + blockIdx.x * count;
    float local_max = -CUDART_INF_F;
    for (int p = d; p < count; p += kDim) {
        local_max = fmaxf(local_max, row[p].maximum);
    }
    const float maximum = block_reduce<true>(local_max, reduce);
    float local_mass = 0.0f;
    for (int p = d; p < count; p += kDim) {
        factor[p] = row[p].mass == 0.0f ? 0.0f : expf(row[p].maximum - maximum);
        local_mass += factor[p] * row[p].mass;
    }
    const float mass = block_reduce<false>(local_mass, reduce);
    float numerator = 0.0f;
    for (int p = 0; p < count; ++p) {
        numerator = fmaf(factor[p], row[p].numerator[d], numerator);
    }
    if (d == 0) {
        output[blockIdx.x].lse = mass == 0.0f ? -CUDART_INF_F : maximum + logf(mass);
    }
    output[blockIdx.x].values[d] = mass == 0.0f ? 0.0f : numerator / mass;
}

void cuda_check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
    }
}

#define CUDA(call) cuda_check((call), #call)

template <typename T>
struct DeviceBuffer {
    explicit DeviceBuffer(std::size_t count) : size(count) { CUDA(cudaMalloc(&ptr, count * sizeof(T))); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    ~DeviceBuffer() { cudaFree(ptr); }
    void upload(const T* host) { CUDA(cudaMemcpy(ptr, host, size * sizeof(T), cudaMemcpyHostToDevice)); }
    void download(T* host) { CUDA(cudaMemcpy(host, ptr, size * sizeof(T), cudaMemcpyDeviceToHost)); }
    const std::size_t size;
    T* ptr = nullptr;
};

struct Event {
    Event() { CUDA(cudaEventCreate(&event)); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
    ~Event() { cudaEventDestroy(event); }
    cudaEvent_t event = nullptr;
};

struct Timings { float qk, softmax_pv, merge, pipeline; };
struct DeviceFixture {
    DeviceFixture(const Fixture& host, int capacity)
        : pages(host.pages.size()), packed_q(host.packed_q.size()), packed_k(capacity),
          bf16_q(kGqa), bf16_k(capacity), bf16_v(capacity), scores(kGqa * capacity),
          partial(kGqa * capacity / kPartition), output(kGqa) {
        pages.upload(host.pages.data());
        packed_q.upload(host.packed_q.data());
        packed_k.upload(host.packed_k.data());
        bf16_q.upload(host.bf16_q.data());
        bf16_k.upload(host.bf16_k.data());
        bf16_v.upload(host.bf16_v.data());
    }
    DeviceBuffer<int> pages;
    DeviceBuffer<PackedRow> packed_q, packed_k;
    DeviceBuffer<Bf16Row> bf16_q, bf16_k, bf16_v;
    DeviceBuffer<float> scores;
    DeviceBuffer<Partial> partial;
    DeviceBuffer<Output> output;
};

bool report_sample(DeviceFixture& device, const Reference& reference, bool native, int ordinal,
                   int capacity, int visible, Timings timing, int sample, bool validate) {
    std::printf("%s,%d,%d,%d,%d,%d,%s,%d,%.6f,%.6f,%.6f,%.6f",
                native ? "native_nvfp4_qk" : "scalar_bf16_qk", ordinal, capacity, visible,
                kGqa * visible, kGqa * (capacity - visible), sample == 0 ? "cold" : "warm", sample,
                timing.qk, timing.softmax_pv, timing.merge, timing.pipeline);
    if (!validate) {
        std::puts(",,,,,,,,NOT_CHECKED");
        std::fflush(stdout);
        return true;
    }
    std::vector<float> scores(reference.scores.size());
    std::array<Output, kGqa> output{};
    device.scores.download(scores.data());
    device.output.download(output.data());
    int score_errors = 0, mask_errors = 0, pv_errors = 0, lse_errors = 0;
    float max_qk = 0, max_pv = 0, max_lse = 0;
    auto error = [](float got, float expected, float tolerance, int& count, float& max_abs) {
        if (!std::isfinite(got)) {
            ++count;
            max_abs = std::numeric_limits<float>::infinity();
            return;
        }
        const float difference = std::abs(got - expected);
        max_abs = std::max(max_abs, difference);
        count += difference > tolerance;
    };
    for (int head = 0; head < kGqa; ++head) {
        for (int token = 0; token < capacity; ++token) {
            const int index = head * capacity + token;
            if (token < visible) {
                error(scores[index], reference.scores[index], 2e-5f, score_errors, max_qk);
            } else {
                mask_errors += scores[index] != kNegInf;
            }
        }
        error(output[head].lse, reference.output[head].lse, 2e-5f, lse_errors, max_lse);
        for (int d = 0; d < kDim; ++d) {
            error(output[head].values[d], reference.output[head].values[d], 2e-5f, pv_errors, max_pv);
        }
    }
    const bool pass = score_errors + mask_errors + pv_errors + lse_errors == 0;
    std::printf(",%d,%d,%d,%d,%.9g,%.9g,%.9g,%s\n", score_errors, mask_errors, pv_errors, lse_errors,
                max_qk, max_pv, max_lse, pass ? "PASS" : "FAIL");
    std::fflush(stdout);
    return pass;
}

bool run(DeviceFixture& device, const Reference& reference, bool native, int ordinal,
         int capacity, int visible) {
    Event begin, after_qk, after_pv, after_merge;
    auto launch_qk = [&] {
        if (native) {
            native_qk<<<capacity / kTile, 32>>>(device.packed_q.ptr, device.packed_k.ptr, device.pages.ptr,
                device.scores.ptr, capacity, visible, kQFactor * kKFactor * kSoftmaxScale);
        } else {
            bf16_qk<<<capacity / kTile, kGqa * 32>>>(device.bf16_q.ptr, device.bf16_k.ptr, device.pages.ptr,
                device.scores.ptr, capacity, visible, kSoftmaxScale);
        }
        CUDA(cudaGetLastError());
    };
    auto launch_pv = [&] {
        partition_softmax_pv<<<dim3(capacity / kPartition, kGqa), kDim>>>(
            device.scores.ptr, device.bf16_v.ptr, device.pages.ptr, device.partial.ptr, capacity);
        CUDA(cudaGetLastError());
    };
    auto launch_merge = [&] {
        merge_partitions<<<kGqa, kDim>>>(device.partial.ptr, device.output.ptr, capacity / kPartition);
        CUDA(cudaGetLastError());
    };
    auto sample_pipeline = [&] {
        CUDA(cudaEventRecord(begin.event));
        launch_qk();
        CUDA(cudaEventRecord(after_qk.event));
        launch_pv();
        CUDA(cudaEventRecord(after_pv.event));
        launch_merge();
        CUDA(cudaEventRecord(after_merge.event));
        CUDA(cudaEventSynchronize(after_merge.event));
        Timings timing{};
        CUDA(cudaEventElapsedTime(&timing.qk, begin.event, after_qk.event));
        CUDA(cudaEventElapsedTime(&timing.softmax_pv, after_qk.event, after_pv.event));
        CUDA(cudaEventElapsedTime(&timing.merge, after_pv.event, after_merge.event));
        CUDA(cudaEventElapsedTime(&timing.pipeline, begin.event, after_merge.event));
        return timing;
    };
    CUDA(cudaMemset(device.scores.ptr, 0xff, device.scores.size * sizeof(float)));
    CUDA(cudaMemset(device.output.ptr, 0xff, device.output.size * sizeof(Output)));
    CUDA(cudaMemset(device.partial.ptr, 0xff, device.partial.size * sizeof(Partial)));
    const Timings cold = sample_pipeline();
    bool pass = report_sample(device, reference, native, ordinal, capacity, visible, cold, 0, true);

    // Warm up after downloading and checking the first launch, then take individual event samples.
    launch_qk();
    launch_pv();
    launch_merge();
    CUDA(cudaDeviceSynchronize());
    for (int sample = 1; sample <= kWarmSamples; ++sample) {
        const Timings timing = sample_pipeline();
        pass = report_sample(device, reference, native, ordinal, capacity, visible, timing, sample,
                             sample == kWarmSamples) && pass;
    }
    return pass;
}
}  // namespace

int main(int argc, char** argv) {
    int query_context = 0;
    const std::string_view context = argc == 3 ? argv[2] : "";
    const char* end = context.data() + context.size();
    const auto parsed = std::from_chars(context.data(), end, query_context);
    if (argc != 3 || (std::string_view(argv[1]) != "0" && std::string_view(argv[1]) != "1") ||
        parsed.ec != std::errc{} || parsed.ptr != end || query_context < 1024 || query_context > kMaxContext ||
        (query_context & (query_context - 1)) != 0) {
        std::fprintf(stderr, "usage: %s GPU(0|1) CONTEXT(power of two, 1024..262144)\n", argv[0]);
        return 2;
    }
    const int ordinal = argv[1][0] - '0';
    const int capacity = query_context + kPartition;
    const int sequence_length = query_context + 1;
    const int query_position = query_context - 1;
    const int visible = std::min(sequence_length, query_position + 1);
    try {
        Fixture host(capacity);
        const Reference reference = oracle(host, capacity, visible);
        std::puts("mode,gpu,capacity,visible,finite,masked,phase,sample,qk_ms,softmax_pv_ms,merge_ms,"
                  "pipeline_ms,score_errors,mask_errors,pv_errors,lse_errors,max_qk_abs,max_pv_abs,max_lse_abs,status");
        bool pass = true;
        for (bool native : {true, false}) {
            CUDA(cudaSetDevice(ordinal));
            {
                DeviceFixture device(host, capacity);
                pass = run(device, reference, native, ordinal, capacity, visible) && pass;
            }
            // Each mode starts with a fresh process-owned context and separately uploaded inputs.
            CUDA(cudaDeviceReset());
        }
        return pass ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
