#include "../backends/qwen4_experts_w4a4.cuh"
#include "../runtime/qwen4_inference.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>

namespace {

using namespace sm120;

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

template<typename T>
struct DeviceBuffer {
    T* pointer = nullptr;

    explicit DeviceBuffer(size_t count) {
        check(cudaMalloc(&pointer, count * sizeof(T)), "allocate probe buffer");
    }

    ~DeviceBuffer() { cudaFree(pointer); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void upload(std::span<const T> data) {
        check(cudaMemcpy(pointer, data.data(), data.size_bytes(), cudaMemcpyHostToDevice), "upload probe input");
    }

    std::vector<T> download(size_t count) const {
        std::vector<T> data(count);
        check(cudaMemcpy(data.data(), pointer, count * sizeof(T), cudaMemcpyDeviceToHost), "read probe result");
        return data;
    }
};

struct EventPair {
    cudaEvent_t start = nullptr, end = nullptr;

    ~EventPair() {
        if (start) cudaEventDestroy(start);
        if (end) cudaEventDestroy(end);
    }

    template<typename Launch>
    float mean_microseconds(Launch launch) {
        constexpr int repetitions = 100;
        check(cudaEventCreate(&start), "create start event");
        check(cudaEventCreate(&end), "create end event");
        launch();
        check(cudaEventRecord(start), "record start event");
        for (int repeat = 0; repeat < repetitions; ++repeat)
            launch();
        check(cudaEventRecord(end), "record end event");
        check(cudaEventSynchronize(end), "finish measured launches");
        float elapsed;
        check(cudaEventElapsedTime(&elapsed, start, end), "measure launches");
        return elapsed * 1000 / repetitions;
    }
};

void exercise_quantization() {
    constexpr size_t columns = 128, vectors = 2;
    std::array<__nv_bfloat16, vectors * columns> activation{};
    activation[columns] = __float2bfloat16_rn(6.F);
    activation[columns + 1] = __float2bfloat16_rn(-3.F);
    activation[columns + 2] = __float2bfloat16_rn(1.5F);
    activation[columns + 16] = __float2bfloat16_rn(3.F);
    activation[columns + 17] = __float2bfloat16_rn(-1.5F);
    activation[columns + 32] = __float2bfloat16_rn(std::ldexp(1.F, -20));
    DeviceBuffer<__nv_bfloat16> input(activation.size());
    DeviceBuffer<unsigned char> codes(activation.size() / 2), scales(activation.size() / 16);
    DeviceBuffer<float> factors(vectors);
    input.upload(activation);
    const Qwen4W4A4Activation packed{codes.pointer, scales.pointer, factors.pointer};
    check(qwen4_w4a4_quantize(input.pointer, packed, columns, vectors, nullptr), "pack synthetic activation");

    std::vector<unsigned char> expected_codes(activation.size() / 2), expected_scales(activation.size() / 16);
    expected_codes[columns / 2] = 0xd7;
    expected_codes[columns / 2 + 1] = 0x03;
    expected_codes[columns / 2 + 8] = 0xd7;
    expected_scales[columns / 16] = 126;
    expected_scales[columns / 16 + 1] = 118;
    const auto host_factors = factors.download(vectors);
    if (codes.download(expected_codes.size()) != expected_codes ||
        scales.download(expected_scales.size()) != expected_scales ||
        host_factors[0] != 1.F || std::abs(host_factors[1] - 1.F / 448.F) > 1e-9F)
        throw std::runtime_error("NVFP4 activation fixture has unexpected codes, scales, or factors");
}

struct ExpertBank {
    std::vector<unsigned char> data;
    std::vector<Qwen4RoutedMatrix> matrices;

    ExpertBank(Qwen4Weights& pack, size_t layer, std::span<const size_t> selected)
        : matrices(pack.configuration().at("num_experts").integer() * 3) {
        const Qwen4Experts source(pack, layer);
        for (size_t id : selected) {
            for (const auto term : {Qwen4ExpertTerm::gate, Qwen4ExpertTerm::up, Qwen4ExpertTerm::down}) {
                const auto matrix = source.routed_slice(id, term);
                const auto append = [&](size_t offset, size_t bytes) {
                    const size_t start = data.size();
                    const auto plane = pack.tensor_bytes(matrix.descriptor, offset, bytes);
                    data.insert(data.end(), plane.begin(), plane.end());
                    return start;
                };
                const size_t elements = matrix.rows * matrix.columns;
                matrices.at(id * 3 + static_cast<size_t>(term)) = {
                    append(matrix.code_offset, elements / 2),
                    append(matrix.scale_offset, elements / 16),
                    append(matrix.divisor_offset, 4)
                };
            }
        }
    }
};

double e2m1(unsigned char code) {
    constexpr double magnitude[]{0., .5, 1., 1.5, 2., 3., 4., 6.};
    return (code & 8) ? -magnitude[code & 7] : magnitude[code & 7];
}

double ue4m3(unsigned char code) {
    if (code > 126)
        throw std::runtime_error("invalid scale in quantized oracle");
    const int exponent = code >> 3;
    return exponent ? std::ldexp(1.0 + (code & 7) / 8.0, exponent - 7)
                    : std::ldexp(double(code & 7), -9);
}

double encoded_value(std::span<const unsigned char> bytes, size_t element) {
    return e2m1((bytes[element / 2] >> ((element % 2) * 4)) & 15);
}

std::vector<float> scalar_projection(const ExpertBank& bank, size_t expert, size_t term,
                                     size_t rows, size_t columns, std::span<const double> input,
                                     float factor) {
    const auto& matrix = bank.matrices.at(expert * 3 + term);
    const auto data = std::span(bank.data);
    const auto codes = data.subspan(matrix.code_offset, rows * columns / 2);
    const auto scales = data.subspan(matrix.scale_offset, rows * columns / 16);
    const auto divisor = Qwen4Nvfp4Slice::decode_divisor(
        std::span<const unsigned char, 4>(data.data() + matrix.divisor_offset, 4));
    std::vector<float> expected(rows);
    for (size_t row = 0; row < rows; ++row) {
        double sum = 0;
        for (size_t group = 0; group < columns / 16; ++group) {
            const size_t tile = row / 128 * (columns / 64) + group / 4;
            const size_t scale = tile * 512 + (row % 32) * 16 + (row / 32 % 4) * 4 + group % 4;
            double dot = 0;
            for (size_t k = group * 16; k < (group + 1) * 16; ++k)
                dot += encoded_value(codes, row * columns + k) * input[k];
            sum += dot * ue4m3(scales[scale]);
        }
        expected[row] = __bfloat162float(__float2bfloat16_rn(static_cast<float>(sum * factor / divisor)));
    }
    return expected;
}

struct Projection {
    std::vector<float> values;
    float oracle_max_abs = 0;
    float mean_us = 0;
};

Projection exercise_projection(const ExpertBank& bank, const DeviceBuffer<unsigned char>& resident,
                                const DeviceBuffer<Qwen4RoutedMatrix>& matrices, std::span<const uint32_t> ids,
                                const DeviceBuffer<uint32_t>& experts, std::span<const __nv_bfloat16> input,
                                size_t rows, size_t columns, bool gate_up) {
    const size_t vectors = gate_up ? 1 : ids.size();
    const size_t terms = gate_up ? 2 : 1;
    DeviceBuffer<__nv_bfloat16> activation(input.size());
    DeviceBuffer<unsigned char> codes(input.size() / 2), scales(input.size() / 16);
    DeviceBuffer<float> factors(vectors), output(rows * ids.size() * terms);
    const Qwen4W4A4Activation packed{codes.pointer, scales.pointer, factors.pointer};
    activation.upload(input);
    EventPair events;
    const float elapsed = events.mean_microseconds([&] {
        check(qwen4_w4a4_quantize(activation.pointer, packed, columns, vectors, nullptr), "pack probe activation");
        check(qwen4_w4a4_project(resident.pointer, matrices.pointer, experts.pointer, packed, output.pointer,
                               rows, columns, ids.size(), gate_up, nullptr), "launch native expert projection");
    });

    const auto host_codes = codes.download(input.size() / 2);
    const auto host_scales = scales.download(input.size() / 16);
    const auto host_factors = factors.download(vectors);
    Projection actual{output.download(rows * ids.size() * terms), 0, elapsed};
    std::vector<double> quantized(input.size());
    for (size_t i = 0; i < quantized.size(); ++i)
        quantized[i] = encoded_value(host_codes, i) * ue4m3(host_scales[i / 16]);
    for (size_t slot = 0; slot < ids.size(); ++slot) {
        const size_t vector = gate_up ? 0 : slot;
        const auto operand = std::span(quantized).subspan(vector * columns, columns);
        for (size_t term = 0; term < terms; ++term) {
            const auto reference = scalar_projection(bank, ids[slot], gate_up ? term : 2,
                                                     rows, columns, operand, host_factors[vector]);
            for (size_t row = 0; row < rows; ++row) {
                const auto value = actual.values[(slot * terms + term) * rows + row];
                const auto error = std::abs(value - reference[row]);
                if (!std::isfinite(value) || error > 5e-6F + 0.008F * std::abs(reference[row]))
                    throw std::runtime_error("native projection differs from quantized oracle at expert " +
                                             std::to_string(ids[slot]) + ", term " +
                                             std::to_string(gate_up ? term : 2) + ", row " +
                                             std::to_string(row) + ": " + std::to_string(value) + " vs " +
                                             std::to_string(reference[row]));
                actual.oracle_max_abs = std::max(actual.oracle_max_abs, error);
            }
        }
    }
    return actual;
}

void exercise_routed(Qwen4Weights& pack, size_t position, size_t layer, std::span<const float> input,
                     const Qwen4MoeResult& w4a16) {
    const size_t hidden = input.size();
    const size_t intermediate = pack.configuration().at("moe_intermediate_size").integer();
    const auto& selected = w4a16.expert_ids;
    ExpertBank bank(pack, layer, selected);
    if (bank.data.size() != w4a16.routed_nvfp4_bytes_read)
        throw std::runtime_error("probe changed logical weight bytes");
    const std::vector<uint32_t> ids(selected.begin(), selected.end());
    DeviceBuffer<unsigned char> resident(bank.data.size());
    DeviceBuffer<Qwen4RoutedMatrix> matrices(bank.matrices.size());
    DeviceBuffer<uint32_t> experts(ids.size());
    resident.upload(bank.data);
    matrices.upload(bank.matrices);
    experts.upload(ids);

    std::vector<__nv_bfloat16> activation(hidden), swiglu(ids.size() * intermediate);
    std::transform(input.begin(), input.end(), activation.begin(),
                   [](float value) { return __float2bfloat16_rn(value); });
    const auto gate_up = exercise_projection(bank, resident, matrices, ids, experts,
                                             activation, intermediate, hidden, true);
    for (size_t slot = 0; slot < ids.size(); ++slot) {
        for (size_t i = 0; i < intermediate; ++i) {
            const float gate = gate_up.values[slot * 2 * intermediate + i];
            const float up = gate_up.values[(slot * 2 + 1) * intermediate + i];
            swiglu[slot * intermediate + i] = __float2bfloat16_rn(gate * qwen4_moe_sigmoid(gate) * up);
        }
    }
    const auto down = exercise_projection(bank, resident, matrices, ids, experts, swiglu, hidden, intermediate, false);
    double drift_squared = 0, reference_squared = 0;
    float drift_max_abs = 0;
    for (size_t row = 0; row < hidden; ++row) {
        float sum = 0;
        for (size_t slot = 0; slot < ids.size(); ++slot)
            sum = std::fma(w4a16.expert_weights[slot], down.values[slot * hidden + row], sum);
        const float delta = sum - w4a16.routed[row];
        drift_squared += double(delta) * delta;
        reference_squared += double(w4a16.routed[row]) * w4a16.routed[row];
        drift_max_abs = std::max(drift_max_abs, std::abs(delta));
    }
    std::cout << "{\"position\":" << position << ",\"layer\":" << layer << ",\"expert_ids\":[";
    for (size_t slot = 0; slot < ids.size(); ++slot)
        std::cout << (slot ? "," : "") << ids[slot];
    std::cout << "],\"weight_bytes\":" << bank.data.size()
              << ",\"gate_up_oracle_max_abs\":" << gate_up.oracle_max_abs
              << ",\"down_oracle_max_abs\":" << down.oracle_max_abs
              << ",\"gate_up_quantized_mean_us\":" << gate_up.mean_us
              << ",\"down_quantized_mean_us\":" << down.mean_us
              << ",\"routed_w4a16_max_abs\":" << drift_max_abs
              << ",\"routed_w4a16_rms\":" << std::sqrt(drift_squared / hidden)
              << ",\"routed_w4a16_relative_rms\":" << std::sqrt(drift_squared / reference_squared) << "}\n";
}

} // namespace

int main(int argc, char** argv) try {
    if (argc != 2 && argc != 3)
        throw std::runtime_error("usage: test-qwen4-experts-w4a4 FEYD89_PACK [DEVICE]");
    int device = 0;
    if (argc == 3) {
        const std::string_view argument(argv[2]);
        const auto [end, error] = std::from_chars(argument.begin(), argument.end(), device);
        if (error != std::errc{} || end != argument.end() || device < 0)
            throw std::runtime_error("invalid probe device index");
    }
    check(cudaSetDevice(device), "select probe device");
    exercise_quantization();
    Qwen4Weights pack(argv[1], Qwen4Weights::Tensor::embedding);
    Qwen4CpuGraph graph(pack, 5);
    constexpr std::array tokens{2229, 5631, 1725, 56485, 13};
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (size_t position = 0; position < tokens.size(); ++position) {
        graph.step(tokens[position], [&](size_t layer, const auto& trace, const auto& moe, const auto&) {
            if (layer == 0 || layer == 4)
                exercise_routed(pack, position, layer, trace.ffn_input, moe);
        });
    }
} catch (const std::exception& exception) {
    std::cerr << exception.what() << '\n';
    return 1;
}
