#include "../moe/qwen4_grouped_w4a16.cuh"
#include "../backends/qwen4_experts_cuda.cu"

#include <array>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {
using namespace sm120;
namespace grouped = sm120::grouped_w4a16;
using grouped::expert_count;
using grouped::hidden;
using grouped::intermediate;
using grouped::top_k;

template<class T>
struct Buffer {
    T* data = nullptr;
    size_t count;

    explicit Buffer(size_t size) : count(size) {
        check(cudaMalloc(&data, count * sizeof(T)), "allocate grouped W4A16 probe buffer");
    }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void upload(std::span<const T> input) {
        if (input.size() != count)
            throw std::invalid_argument("grouped W4A16 probe upload size mismatch");
        check(cudaMemcpy(data, input.data(), input.size_bytes(), cudaMemcpyHostToDevice), "upload grouped W4A16 data");
    }

    std::vector<T> download() const {
        std::vector<T> result(count);
        check(cudaMemcpy(result.data(), data, count * sizeof(T), cudaMemcpyDeviceToHost), "download grouped W4A16 data");
        return result;
    }

    void poison() { check(cudaMemset(data, 0xff, count * sizeof(T)), "poison grouped W4A16 output"); }
};

struct Event {
    cudaEvent_t handle = nullptr;
    Event() { check(cudaEventCreate(&handle), "create grouped W4A16 timing event"); }
    ~Event() { cudaEventDestroy(handle); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;
};

void check_dispatch() {
    using namespace grouped;
    const std::array<unsigned, 7> ids{7, 42, 7, 7, 0, 42, 7};
    const std::vector<Tile> expected{{7, 0, 2}, {42, 1, 5}, {7, 3, 6}, {0, 4, missing_slot}};
    if (make_tiles(ids) != expected)
        throw std::runtime_error("grouped dispatch lost or reordered a route slot");
}

struct Fixture {
    std::vector<__nv_bfloat16> activations;
    std::vector<unsigned> experts;
    std::vector<float> weights;
};

Fixture make_fixture(Qwen4Experts& source, int device, unsigned tokens) {
    const auto weights = source.router_weights();
    Qwen4CudaRouter router(device, weights.experts, weights.hidden, weights.selected, weights.weights, weights.shared);
    Fixture fixture;
    fixture.activations.reserve(tokens * hidden);
    std::vector<float> input(hidden);
    for (unsigned token = 0; token < tokens; ++token) {
        for (unsigned col = 0; col < hidden; ++col) {
            const auto code = (col + 32768 * token) * 747796405u + 2891336453u;
            const auto bf16 = __float2bfloat16_rn(float(int((code ^ (code >> 16)) % 1021) - 510) / 997.0f);
            fixture.activations.push_back(bf16);
            input[col] = __bfloat162float(bf16);
        }
        const auto route = router.forward(input);
        fixture.experts.insert(fixture.experts.end(), route.expert_ids.begin(), route.expert_ids.end());
        fixture.weights.insert(fixture.weights.end(), route.expert_weights.begin(), route.expert_weights.end());
    }
    return fixture;
}

struct ExpertPlanes {
    std::vector<unsigned char> bytes;
    std::array<Qwen4RoutedMatrix, expert_count * 3> matrices{};
};

ExpertPlanes read_experts(Qwen4Weights& pack, const Qwen4Experts& source, std::span<const unsigned> selected) {
    std::array<bool, expert_count> loaded{};
    ExpertPlanes planes;
    for (const auto id : selected) {
        if (loaded.at(id))
            continue;
        loaded[id] = true;
        for (const auto term : {Qwen4ExpertTerm::gate, Qwen4ExpertTerm::up, Qwen4ExpertTerm::down}) {
            const auto slice = source.routed_slice(id, term);
            const auto append = [&](size_t offset, size_t count) {
                const size_t start = (planes.bytes.size() + 7) / 8 * 8;
                planes.bytes.resize(start);
                const auto bytes = pack.tensor_bytes(slice.descriptor, offset, count);
                planes.bytes.insert(planes.bytes.end(), bytes.begin(), bytes.end());
                return start;
            };
            const size_t elements = slice.rows * slice.columns;
            planes.matrices.at(id * 3 + static_cast<size_t>(term)) = {
                append(slice.code_offset, elements / 2), append(slice.scale_offset, elements / 16),
                append(slice.divisor_offset, sizeof(float)),
            };
        }
    }
    return planes;
}

void require_exact(std::span<const float> expected, std::span<const float> actual, const char* projection) {
    for (size_t i = 0; i < expected.size(); ++i)
        if (!std::isfinite(expected[i]) || std::bit_cast<uint32_t>(expected[i]) != std::bit_cast<uint32_t>(actual[i]))
            throw std::runtime_error(std::string(projection) + " differs at element " + std::to_string(i));
}

enum class Projection { serial, batched, grouped };

void examine(unsigned tokens, const Fixture& fixture, const Buffer<unsigned char>& banks,
             const Buffer<Qwen4RoutedMatrix>& matrices, const Buffer<float>& sigmoid, bool check_only) {
    constexpr unsigned threads = grouped::warp_size * grouped::warps;
    const unsigned routes = tokens * top_k;
    const auto ids_host = std::span{fixture.experts}.first(routes);
    const auto start = std::chrono::steady_clock::now();
    const auto pairs = grouped::make_tiles(ids_host);
    const auto dispatch_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    const auto single = grouped::make_tiles(ids_host, false);
    std::array<bool, expert_count> present{};
    for (const auto id : ids_host)
        present.at(id) = true;
    const auto active_experts = std::ranges::count(present, true);

    Buffer<grouped::Tile> tiles_one(single.size()), tiles_two(pairs.size());
    Buffer<__nv_bfloat16> input(tokens * hidden), gated(routes * intermediate);
    Buffer<unsigned> ids(routes);
    Buffer<float> weight(routes), gate_up(routes * 2 * intermediate), down(routes * hidden), output(tokens * hidden);
    tiles_one.upload(single);
    tiles_two.upload(pairs);
    ids.upload(ids_host);
    Buffer<grouped::Tile> device_tiles(routes);
    Buffer<unsigned> device_tile_count(1);
    Buffer<int> device_dispatch_bad(1);
    grouped::build_tiles<<<1, 1>>>(ids.data, routes, device_tiles.data, device_tile_count.data, device_dispatch_bad.data);
    check(cudaGetLastError(), "launch device grouped dispatch");
    const auto got_tiles = device_tiles.download();
    if (device_dispatch_bad.download()[0] || device_tile_count.download()[0] != pairs.size() ||
        !std::equal(pairs.begin(), pairs.end(), got_tiles.begin()))
        throw std::runtime_error("device grouped dispatch differs from stable host dispatch");
    auto bad_ids = std::vector<unsigned>(ids_host.begin(), ids_host.end());
    bad_ids[0] = expert_count;
    ids.upload(bad_ids);
    grouped::build_tiles<<<1, 1>>>(ids.data, routes, device_tiles.data, device_tile_count.data, device_dispatch_bad.data);
    check(cudaGetLastError(), "launch invalid device grouped dispatch");
    if (!device_dispatch_bad.download()[0])
        throw std::runtime_error("device grouped dispatch accepted invalid expert");
    ids.upload(ids_host);
    grouped::build_tiles<<<1, 1>>>(ids.data, routes, device_tiles.data, device_tile_count.data, device_dispatch_bad.data);
    check(cudaGetLastError(), "reset device grouped dispatch");
    input.upload(std::span{fixture.activations}.first(tokens * hidden));
    ids.upload(ids_host);
    weight.upload(std::span{fixture.weights}.first(routes));

    const auto launch = [&](Projection variant) {
        const auto projections = [&]<bool GateUp>() {
            constexpr unsigned rows = GateUp ? intermediate : hidden;
            constexpr unsigned cols = GateUp ? hidden : intermediate;
            constexpr unsigned terms = GateUp ? 2 : 1;
            const auto* activation = GateUp ? input.data : gated.data;
            auto* values = GateUp ? gate_up.data : down.data;
            if (variant == Projection::serial) {
                for (unsigned token = 0; token < tokens; ++token)
                    routed_projection_vectorized<GateUp><<<dim3(rows / grouped::warps, top_k * terms), threads>>>(
                        banks.data, matrices.data, ids.data + token * top_k,
                        activation + token * (GateUp ? cols : top_k * cols), values + token * top_k * terms * rows);
            } else if (variant == Projection::batched) {
                grouped::project<GateUp, false><<<dim3(rows / grouped::warps, tiles_one.count * terms), threads>>>(
                    banks.data, matrices.data, tiles_one.data, activation, values);
            } else {
                grouped::project<GateUp, true><<<dim3(rows / grouped::warps, routes * terms), threads>>>(
                    banks.data, matrices.data, device_tiles.data, activation, values);
            }
            check(cudaGetLastError(), "launch grouped W4A16 projections");
        };
        projections.template operator()<true>();
        routed_swiglu<<<routes * intermediate / threads, threads>>>(gate_up.data, sigmoid.data, gated.data,
                                                                   intermediate, routes * intermediate);
        check(cudaGetLastError(), "launch grouped W4A16 SwiGLU");
        projections.template operator()<false>();
        grouped::aggregate<<<dim3(hidden / threads, tokens), threads>>>(down.data, weight.data, output.data);
        check(cudaGetLastError(), "launch grouped W4A16 aggregation");
    };

    launch(Projection::serial);
    const auto expected_gate_up = gate_up.download();
    const auto expected_down = down.download();
    const auto expected_output = output.download();
    for (const auto variant : {Projection::batched, Projection::grouped}) {
        gate_up.poison();
        down.poison();
        output.poison();
        launch(variant);
        require_exact(expected_gate_up, gate_up.download(), "Gate/Up");
        require_exact(expected_down, down.download(), "Down");
        require_exact(expected_output, output.download(), "routed output");
    }

    if (check_only) {
        std::cout << "tokens=" << tokens << " exact_values="
                  << expected_gate_up.size() + expected_down.size() + expected_output.size() << " PASS\n";
        return;
    }

    constexpr unsigned runs = 3, repetitions = 20;
    constexpr std::array variants{Projection::serial, Projection::batched, Projection::grouped};
    std::array<std::array<float, runs>, variants.size()> us{};
    Event before, after;
    for (unsigned run = 0; run < runs; ++run) {
        for (unsigned i = 0; i < variants.size(); ++i) {
            const auto index = (i + run) % variants.size();
            check(cudaEventRecord(before.handle), "begin grouped W4A16 timing");
            for (unsigned iteration = 0; iteration < repetitions; ++iteration)
                launch(variants[index]);
            check(cudaEventRecord(after.handle), "finish grouped W4A16 timing");
            check(cudaEventSynchronize(after.handle), "synchronize grouped W4A16 timing");
            float ms = 0;
            check(cudaEventElapsedTime(&ms, before.handle, after.handle), "measure grouped W4A16 timing");
            us[index][run] = ms * 1000 / repetitions;
        }
    }
    for (auto& sample : us)
        std::ranges::sort(sample);
    std::cout << "tokens=" << tokens << " experts=" << active_experts << " routes=" << routes
              << " paired_tiles=" << routes - pairs.size() << " solo_tiles=" << 2 * pairs.size() - routes
              << " host_dispatch_us=" << dispatch_us << " serial_us=" << us[0][1] << " batched_us=" << us[1][1]
              << " grouped_us=" << us[2][1] << " exact_values="
              << expected_gate_up.size() + expected_down.size() + expected_output.size() << '\n';
}

void exercise(Qwen4Weights& pack, unsigned layer, int device, bool check_only) {
    check(cudaSetDevice(device), "select grouped W4A16 probe device");
    Qwen4Experts source(pack, layer);
    const auto fixture = make_fixture(source, device, 64);
    const auto planes = read_experts(pack, source, fixture.experts);
    Buffer<unsigned char> banks(planes.bytes.size());
    Buffer<Qwen4RoutedMatrix> matrices(planes.matrices.size());
    banks.upload(planes.bytes);
    matrices.upload(planes.matrices);
    std::vector<float> table(65536);
    for (uint32_t i = 0; i < table.size(); ++i) {
        const float input = std::bit_cast<float>(i << 16);
        table[i] = std::isfinite(input) ? qwen4_moe_sigmoid(input) : std::numeric_limits<float>::quiet_NaN();
    }
    Buffer<float> sigmoid(table.size());
    sigmoid.upload(table);
    std::cout << "gpu=" << device << " layer=" << layer << " packed_bytes=" << planes.bytes.size() << '\n';
    for (const auto tokens : {2, 4, 8, 16, 32, 64})
        examine(tokens, fixture, banks, matrices, sigmoid, check_only);
}
}

int main(int argc, char** argv) try {
    if (argc != 2 && !(argc == 3 && std::string_view(argv[2]) == "--check-only"))
        return 2;
    check_dispatch();
    if (std::string_view(argv[1]) == "--host-check") {
        std::cout << "Stable grouped route slots PASS\n";
        return 0;
    }
    Qwen4Weights pack(argv[1], Qwen4Weights::Tensor::embedding);
    const auto& config = pack.configuration();
    if (pack.hidden_size() != hidden || config.at("moe_intermediate_size").integer() != intermediate ||
        config.at("num_experts").integer() != expert_count || config.at("num_experts_per_tok").integer() != top_k ||
        config.at("num_hidden_layers").integer() != 40)
        throw std::runtime_error("unexpected Feyd89 expert geometry");
    exercise(pack, 0, 0, argc == 3);
    exercise(pack, 39, 1, argc == 3);
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
