#include "../backends/qwen4_experts_cuda.cu"

#include <array>
#include <bit>
#include <iostream>

namespace {
using namespace sm120;

template<class T>
struct DeviceBuffer {
    T* pointer = nullptr;

    explicit DeviceBuffer(size_t count) {
        check(cudaMalloc(&pointer, count * sizeof(T)), "allocate W4A16 test buffer");
    }

    ~DeviceBuffer() { cudaFree(pointer); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    void upload(std::span<const T> input) {
        check(cudaMemcpy(pointer, input.data(), input.size_bytes(), cudaMemcpyHostToDevice), "upload W4A16 test data");
    }

    std::vector<T> download(size_t count) const {
        std::vector<T> output(count);
        check(cudaMemcpy(output.data(), pointer, output.size() * sizeof(T), cudaMemcpyDeviceToHost),
              "download W4A16 test data");
        return output;
    }
};

constexpr size_t hidden = 2048, intermediate = 512;
constexpr std::array<uint32_t, 8> selections{255, 0, 7, 128, 31, 127, 1, 64};

template<bool GateUp>
std::vector<float> compare_projections(const unsigned char* banks, const Qwen4RoutedMatrix* matrices,
                                       const uint32_t* ids, std::span<const __nv_bfloat16> input) {
    constexpr size_t rows = GateUp ? intermediate : hidden;
    constexpr size_t columns = GateUp ? hidden : intermediate;
    constexpr size_t planes = selections.size() * (GateUp ? 2 : 1);
    DeviceBuffer<__nv_bfloat16> activation(input.size());
    DeviceBuffer<float> output(rows * planes);
    activation.upload(input);
    const dim3 grid(rows / warps, planes);
    routed_projection<GateUp><<<grid, warp_size * warps>>>(
        banks, matrices, ids, activation.pointer, output.pointer, rows, columns);
    check(cudaGetLastError(), "launch reference W4A16 test projection");
    const auto reference = output.download(rows * planes);
    routed_projection_vectorized<GateUp><<<grid, warp_size * warps>>>(
        banks, matrices, ids, activation.pointer, output.pointer);
    check(cudaGetLastError(), "launch vectorized W4A16 test projection");
    const auto candidate = output.download(rows * planes);
    for (size_t i = 0; i < reference.size(); ++i)
        if (std::bit_cast<uint32_t>(reference[i]) != std::bit_cast<uint32_t>(candidate[i]))
            throw std::runtime_error(std::string(GateUp ? "Gate/Up" : "Down") +
                                     " projection differs at element " + std::to_string(i));
    return reference;
}

void exercise(Qwen4Weights& pack, size_t layer) {
    const Qwen4Experts source(pack, layer);
    std::vector<unsigned char> data;
    std::vector<Qwen4RoutedMatrix> matrices(256 * 3);
    for (const auto id : selections) {
        for (const auto term : {Qwen4ExpertTerm::gate, Qwen4ExpertTerm::up, Qwen4ExpertTerm::down}) {
            const auto slice = source.routed_slice(id, term);
            const auto append = [&](size_t offset, size_t bytes) {
                const size_t start = (data.size() + 7) / 8 * 8;
                data.resize(start);
                const auto plane = pack.tensor_bytes(slice.descriptor, offset, bytes);
                data.insert(data.end(), plane.begin(), plane.end());
                return start;
            };
            const size_t elements = slice.rows * slice.columns;
            matrices.at(id * 3 + static_cast<size_t>(term)) = {
                append(slice.code_offset, elements / 2),
                append(slice.scale_offset, elements / 16),
                append(slice.divisor_offset, sizeof(float))
            };
        }
    }
    DeviceBuffer<unsigned char> banks(data.size());
    DeviceBuffer<Qwen4RoutedMatrix> descriptors(matrices.size());
    DeviceBuffer<uint32_t> ids(selections.size());
    banks.upload(data);
    descriptors.upload(matrices);
    ids.upload(selections);
    for (unsigned sample = 0; sample < 3; ++sample) {
        std::vector<__nv_bfloat16> activation(hidden);
        for (size_t col = 0; col < hidden; ++col)
            activation[col] = __float2bfloat16_rn((int((col * (3 * sample + 7)) % 1021) - 510) / 997.0f);
        const auto gate_up = compare_projections<true>(banks.pointer, descriptors.pointer, ids.pointer, activation);
        std::vector<__nv_bfloat16> gated(selections.size() * intermediate);
        for (size_t i = 0; i < gated.size(); ++i) {
            const size_t offset = i + i / intermediate * intermediate;
            const float gate = gate_up[offset];
            gated[i] = __float2bfloat16_rn(gate * qwen4_moe_sigmoid(gate) * gate_up[offset + intermediate]);
        }
        compare_projections<false>(banks.pointer, descriptors.pointer, ids.pointer, gated);
    }
}
} // namespace

int main(int argc, char** argv) try {
    if (argc != 2)
        throw std::runtime_error("usage: test-qwen4-f008-w4a16 FEYD89_PACK");
    Qwen4Weights pack(argv[1], Qwen4Weights::Tensor::embedding);
    const auto& config = pack.configuration();
    if (pack.hidden_size() != hidden || config.at("moe_intermediate_size").integer() != intermediate ||
        config.at("num_experts").integer() != 256 || config.at("num_hidden_layers").integer() != 40)
        throw std::runtime_error("unexpected Feyd89 expert geometry");
    int devices = 0;
    check(cudaGetDeviceCount(&devices), "enumerate W4A16 test GPUs");
    if (devices < 1)
        throw std::runtime_error("no CUDA devices available for the W4A16 test");
    for (int device = 0; device < devices; ++device) {
        check(cudaSetDevice(device), "select W4A16 test GPU");
        const size_t layer = device % 2 == 0 ? 0 : 39;
        exercise(pack, layer);
        std::cout << "GPU " << device << ", layer " << layer << ": Gate/Up and Down exact on real expert weights\n";
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
