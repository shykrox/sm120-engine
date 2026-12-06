#include "../backends/qwen4_experts_cuda.cu"

#include <cassert>
#include <limits>
#include <iostream>

int main() {
    using namespace sm120;
    unsigned *ids;
    float *values;
    int *token;
    Qwen4DeviceRouteStatus *local;
    assert(cudaMalloc(&ids, 8 * sizeof(unsigned)) == cudaSuccess);
    assert(cudaMalloc(&values, 2 * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&token, sizeof(int)) == cudaSuccess);
    assert(cudaMalloc(&local, sizeof(Qwen4DeviceRouteStatus)) == cudaSuccess);
    for (bool capture : {false, true}) {
        for (int kind = 0; kind < 3; ++kind) {
            unsigned host_ids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            if (kind == 0) host_ids[3] = 999;
            float host_values[2] = {1, kind == 1 ? std::numeric_limits<float>::quiet_NaN() :
                                          kind == 2 ? std::numeric_limits<float>::infinity() : 1};
            Qwen4DeviceRouteStatus clear{};
            assert(cudaMemcpy(ids, host_ids, sizeof(host_ids), cudaMemcpyHostToDevice) == cudaSuccess);
            assert(cudaMemcpy(values, host_values, sizeof(host_values), cudaMemcpyHostToDevice) == cudaSuccess);
            assert(cudaMemcpy(local, &clear, sizeof(clear), cudaMemcpyHostToDevice) == cudaSuccess);
            assert(cudaMemset(token, 0, sizeof(int)) == cudaSuccess);
            cudaStream_t stream;
            assert(cudaStreamCreate(&stream) == cudaSuccess);
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t executable = nullptr;
            if (capture) assert(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
            validate_route<<<1, 32, 0, stream>>>(ids, 8, 8, local);
            check_output_finite<<<1, 32, 0, stream>>>(values, 2, local);
            accumulate_status<<<1, 1, 0, stream>>>(local, token);
            assert(cudaMemsetAsync(local, 0, sizeof(clear), stream) == cudaSuccess);
            if (capture) {
                assert(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
                assert(cudaGraphInstantiate(&executable, graph, 0) == cudaSuccess);
                assert(cudaGraphLaunch(executable, stream) == cudaSuccess);
            }
            int result = 0;
            assert(cudaMemcpyAsync(&result, token, sizeof(result), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
            assert(cudaStreamSynchronize(stream) == cudaSuccess);
            assert(result == 1);
            assert(cudaMemcpy(host_ids, ids, sizeof(host_ids), cudaMemcpyDeviceToHost) == cudaSuccess);
            for (auto id : host_ids) assert(id < 8);
            assert(cudaMemsetAsync(token, 0, sizeof(int), stream) == cudaSuccess);
            assert(cudaMemcpyAsync(&result, token, sizeof(result), cudaMemcpyDeviceToHost, stream) == cudaSuccess);
            assert(cudaStreamSynchronize(stream) == cudaSuccess && result == 0);
            if (executable) cudaGraphExecDestroy(executable);
            if (graph) cudaGraphDestroy(graph);
            cudaStreamDestroy(stream);
        }
    }
    cudaFree(local); cudaFree(token); cudaFree(values); cudaFree(ids);
    std::cout << "invalid expert, NaN, Inf, status persistence and reset with/without graphs PASS\n";
}
