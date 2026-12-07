#include "../runtime/qwen4_inference.hpp"
#include <array>
#include <bit>
#include <chrono>
#include <iostream>
#include <stdexcept>
using namespace sm120;
[[maybe_unused]] static bool same(const std::vector<std::vector<float>>& x,const std::vector<std::vector<float>>& y) {
    if(x.size()!=y.size()) return false;
    for(size_t i=0;i<x.size();++i) {
        if(x[i].size()!=y[i].size()) return false;
        for(size_t j=0;j<x[i].size();++j)
            if(std::bit_cast<uint32_t>(x[i][j])!=std::bit_cast<uint32_t>(y[i][j])) return false;
    }
    return true;
}
int main(int argc,char** argv) {
    if(argc!=2) return 2;
    try {
        Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);
        std::array<std::vector<size_t>,2> placement;
        for(size_t i=0;i<40;++i) placement[i%2].push_back(i);
        Qwen4CudaExperts a(pack,0,placement[0],true),b(pack,1,placement[1],true);
        Qwen4CpuGraph graph(pack,40,&a,&b,true,true,true,true);
        graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);
        graph.use_cuda_device_route(true,true);graph.use_cuda_residuals();graph.use_cuda_gdn_device();
        graph.use_cuda_qsa_tp2(256,true);
        for(auto id:{2229,5631,1725}) graph.step(id);
        for(size_t n:{2,4,8,16,32,64}) {
            std::vector<uint64_t> ids(n); for(size_t i=0;i<n;++i) ids[i]=17+i%7;
            auto base=graph.checkpoint();
            graph.use_tensor_prefill(false);
            auto before=a.traffic(); auto before1=b.traffic(); auto t0=std::chrono::steady_clock::now();
            auto expected=graph.step_chunk(ids); auto t1=std::chrono::steady_clock::now();
            const double baseline_layer_ms=graph.layer0_chunk_ms();
            auto expected_state=graph.checkpoint(); auto old=a.traffic(); auto old1=b.traffic();
#ifdef SM120_F019B_TRACE
            auto expected_trace=a.grouped_trace(); auto expected_trace1=b.grouped_trace();
#endif
            graph.restore(base);
            graph.use_tensor_prefill(true);
            auto c0=std::chrono::steady_clock::now();
            auto actual=graph.step_chunk(ids); auto t2=std::chrono::steady_clock::now();
            const double candidate_layer_ms=graph.layer0_chunk_ms();
            auto fresh=a.traffic(); auto fresh1=b.traffic();
            size_t different=0; double squared=0,max_abs=0; size_t values=0;
            for(size_t i=0;i<actual.size();++i) for(size_t j=0;j<actual[i].size();++j) {
                const double e=double(actual[i][j])-double(expected[i][j]);
                different += std::bit_cast<uint32_t>(actual[i][j])!=std::bit_cast<uint32_t>(expected[i][j]);
                squared+=e*e;max_abs=std::max(max_abs,std::abs(e));++values;
            }
            const bool exact_state=graph.checkpoint().bitwise_equivalent(expected_state);
            std::cout << "full_residual n=" << n << " different=" << different << " values=" << values
                      << " max_abs=" << max_abs << " rms=" << std::sqrt(squared/values)
                      << " state_bitwise=" << exact_state << std::endl;
#ifdef SM120_F019B_TRACE
            const std::array expected_traces{expected_trace,expected_trace1};
            const std::array actual_traces{a.grouped_trace(),b.grouped_trace()};
            for (size_t rank=0;rank<2;++rank) {
                const auto& x=expected_traces[rank];const auto& y=actual_traces[rank];
                if(x.ids.size()!=y.ids.size() || x.weights.size()!=y.weights.size() || x.output.size()!=y.output.size())
                    throw std::runtime_error("F020 trace geometry mismatch");
                size_t iddiff=0,weightdiff=0,outputdiff=0;
                for(size_t j=0;j<x.ids.size();++j) iddiff+=x.ids[j]!=y.ids[j];
                for(size_t j=0;j<x.weights.size();++j) weightdiff+=std::bit_cast<uint32_t>(x.weights[j])!=std::bit_cast<uint32_t>(y.weights[j]);
                for(size_t j=0;j<x.output.size();++j) outputdiff+=std::bit_cast<uint32_t>(x.output[j])!=std::bit_cast<uint32_t>(y.output[j]);
                std::cout << "route n=" << n << " layer=" << rank << " id_different=" << iddiff
                          << " id_values=" << x.ids.size() << " coefficient_different=" << weightdiff
                          << " output_different=" << outputdiff << " output_values=" << x.output.size() << std::endl;
            }
#endif
            if(fresh1.resident_batches!=old1.resident_batches+20 || fresh.resident_batches!=old.resident_batches+20)
                throw std::runtime_error("F020 resident layers not executed");
            std::cout << "n=" << n << " resident_batches_per_gpu=20"
                      << " gpu1_baseline_moe_h2d=" << old1.activation_h2d_bytes-before1.activation_h2d_bytes
                      << " gpu1_candidate_moe_h2d=" << fresh1.activation_h2d_bytes-old1.activation_h2d_bytes
                      << " gpu1_baseline_moe_d2h=" << old1.output_d2h_bytes-before1.output_d2h_bytes
                      << " gpu1_candidate_moe_d2h=" << fresh1.output_d2h_bytes-old1.output_d2h_bytes
                      << " baseline_moe_h2d=" << old.activation_h2d_bytes-before.activation_h2d_bytes
                      << " candidate_moe_h2d=" << fresh.activation_h2d_bytes-old.activation_h2d_bytes
                      << " baseline_moe_d2h=" << old.output_d2h_bytes-before.output_d2h_bytes
                      << " candidate_moe_d2h=" << fresh.output_d2h_bytes-old.output_d2h_bytes
                      << " baseline_layer_ms=" << baseline_layer_ms
                      << " candidate_layer_ms=" << candidate_layer_ms
                      << " baseline_ms=" << std::chrono::duration<double,std::milli>(t1-t0).count()
                      << " candidate_ms=" << std::chrono::duration<double,std::milli>(t2-c0).count() << std::endl;
        }
        return 0;
    } catch(const std::exception& e){std::cerr << e.what() << '\n';return 1;}
}
