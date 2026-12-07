#include "../backends/qwen4_hc_cuda.hpp"
#include <cuda_runtime.h>
#include <array>
#include <iostream>
#include <stdexcept>
extern "C" cudaError_t __real_cudaStreamEndCapture(cudaStream_t, cudaGraph_t*);
static bool fail_next = false;
extern "C" cudaError_t __wrap_cudaStreamEndCapture(cudaStream_t stream, cudaGraph_t* graph) {
    if (fail_next) { fail_next = false; return cudaErrorUnknown; }
    return __real_cudaStreamEndCapture(stream, graph);
}
int main() {
    for (int device : {0, 1}) {
        std::array<float, 8> norm{}; std::array<float, 16> down{}, up{}; std::array<float,32> inject{};
        sm120::Qwen4HcWeightsView w{norm,down,up,inject};
        sm120::Qwen4CudaHc hc(device,2,4,2,1e-6f,w,w);
        hc.prepare_resident(nullptr); std::array<float,8> input{1,2,3,4,5,6,7,8}; hc.upload_residual(input);
        hc.begin_layer_capture(); (void)hc.mix_device(false); fail_next=true;
        bool failed=false;try {hc.finish_layer_capture();}catch(const std::exception&){failed=true;hc.abort_layer_capture();}
        if(!failed)throw std::runtime_error("injected end capture failure not observed");
        hc.begin_layer_capture(); (void)hc.mix_device(false); hc.finish_layer_capture(); hc.replay_layer_graph();
        const auto output=hc.download_residual();if(output!=std::vector<float>(input.begin(),input.end()))throw std::runtime_error("capture recovery changed residual");
        std::cout << "GPU " << device << " capture failure recovery PASS\n";
    }
}
