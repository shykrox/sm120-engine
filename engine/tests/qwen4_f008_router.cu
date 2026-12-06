#include "../backends/qwen4_router_cuda.cu"

#include <bit>
#include <iostream>
#include <limits>

namespace {
using namespace sm120;

struct TestRun {
    RoutingPacket* device_packet = nullptr;
    cudaStream_t stream = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    const unsigned experts, count;

    void initialize() {
        check(cudaMalloc(&device_packet, sizeof(RoutingPacket)), "allocate routing test packet");
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create routing test stream");
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "start test graph");
        launch(true);
        check(cudaStreamEndCapture(stream, &graph), "end test graph");
        check(cudaGraphInstantiate(&executable, graph, 0), "instantiate test graph");
    }

    ~TestRun() {
        if (executable) cudaGraphExecDestroy(executable);
        if (graph) cudaGraphDestroy(graph);
        if (stream) cudaStreamDestroy(stream);
        if (device_packet) cudaFree(device_packet);
    }

    void launch(bool parallel) {
        if (parallel)
            select_router_parallel<<<1, max_experts, 0, stream>>>(device_packet, experts, count);
        else
            select_router<<<1, 1, 0, stream>>>(device_packet, experts, count);
        check(cudaGetLastError(), "launch routing test kernel");
    }

    RoutingPacket run(const RoutingPacket& initial, bool parallel, bool captured = false) {
        RoutingPacket result{};
        check(cudaMemcpyAsync(device_packet, &initial, sizeof(initial), cudaMemcpyHostToDevice, stream),
              "upload routing test packet");
        if (captured)
            check(cudaGraphLaunch(executable, stream), "replay parallel test graph");
        else
            launch(parallel);
        check(cudaMemcpyAsync(&result, device_packet, sizeof(result), cudaMemcpyDeviceToHost, stream),
              "download routing test packet");
        check(cudaStreamSynchronize(stream), "wait for routing test result");
        return result;
    }
};

unsigned bits(float value) { return std::bit_cast<unsigned>(value); }

void compare(const RoutingPacket& expected, const RoutingPacket& actual, unsigned count) {
    if (expected.status.bad != actual.status.bad ||
        bits(expected.status.shared_weight) != bits(actual.status.shared_weight))
        throw std::runtime_error("parallel router changed the status or shared coefficient");
    for (unsigned i = 0; i < count; ++i)
        if (expected.ids[i] != actual.ids[i] || bits(expected.weights[i]) != bits(actual.weights[i]))
            throw std::runtime_error("parallel router changed a selected ID or coefficient at rank " +
                                     std::to_string(i));
}

void exercise(unsigned experts, unsigned count) {
    TestRun test{.experts = experts, .count = count};
    test.initialize();
    RoutingPacket input{};
    input.status = {-1.0f, 9};
    for (unsigned i = 0; i < count; ++i) {
        input.ids[i] = 999;
        input.weights[i] = -1.0f;
    }
    const auto probe = [&] {
        const auto reference = test.run(input, false);
        compare(reference, test.run(input, true), count);
        compare(reference, test.run(input, true, true), count);
        return reference;
    };

    // Both signs of zero compare equal. More scores tie than fit in the requested top-k.
    for (unsigned id = 0; id < experts; ++id)
        input.logits[id] = id % 2 == 0 ? -0.0f : 0.0f;
    const auto tied = probe();
    for (unsigned i = 0; i < count; ++i)
        if (tied.ids[i] != i || tied.weights[i] != 1.0f / float(count))
            throw std::runtime_error("equal scores must rank in ascending expert ID order");

    for (unsigned observation = 0; observation < 64; ++observation) {
        for (unsigned id = 0; id <= experts; ++id)
            input.logits[id] = (float((id * 73 + observation * (id * 27 + 31)) % 973) - 450.0f) / 61.0f;
        probe();
    }

    if (experts > 1) {
        input.logits[0] = -std::numeric_limits<float>::denorm_min();
        for (unsigned id = 1; id < experts - 1; ++id)
            input.logits[id] = 0.0f;
        input.logits[experts - 1] = std::numeric_limits<float>::denorm_min();
        if (probe().ids[0] != experts - 1)
            throw std::runtime_error("positive subnormal score must rank above zero");
    }

    for (unsigned id = 0; id < experts; ++id)
        input.logits[id] = -std::numeric_limits<float>::max();
    probe();
    input.logits[experts - 1] = std::numeric_limits<float>::max();
    if (probe().ids[0] != experts - 1)
        throw std::runtime_error("largest finite score must rank first");
    for (unsigned bad : {0u, experts - 1, experts}) {
        for (float value : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()}) {
            const float previous = input.logits[bad];
            input.logits[bad] = value;
            const auto invalid = probe();
            if (invalid.status.bad != 1 || invalid.status.shared_weight != input.status.shared_weight)
                throw std::runtime_error("invalid score must flag the packet and preserve its shared coefficient");
            for (unsigned i = 0; i < count; ++i)
                if (invalid.ids[i] != 0 || bits(invalid.weights[i]) != 0)
                    throw std::runtime_error("invalid score must clear all selected IDs and coefficients");
            input.logits[bad] = previous;
            if (probe().status.bad != 0)
                throw std::runtime_error("valid scores must clear the prior failure");
        }
    }
}
} // namespace

int main() try {
    int devices = 0;
    check(cudaGetDeviceCount(&devices), "enumerate test GPUs");
    if (devices < 1)
        throw std::runtime_error("no CUDA devices available for the routing test");
    for (int device = 0; device < devices; ++device) {
        check(cudaSetDevice(device), "select test GPU");
        exercise(256, 8);
        exercise(256, 32);
        exercise(37, 5);
        exercise(1, 1);
        std::cout << "GPU " << device << ": router IDs, coefficients and status exact with and without graph capture\n";
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
