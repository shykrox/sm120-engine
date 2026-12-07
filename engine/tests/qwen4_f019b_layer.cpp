#include "../runtime/qwen4_inference.hpp"
#include <array>
#include <bit>
#include <chrono>
#include <iostream>
#include <stdexcept>
using namespace sm120;
static bool same(const std::vector<std::vector<float>>& x,const std::vector<std::vector<float>>& y) {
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
        for(size_t n:{2,8,32,64}) {
            std::vector<uint64_t> ids(n); for(size_t i=0;i<n;++i) ids[i]=17+i%7;
            auto base=graph.checkpoint();
            graph.use_resident_batch_layer0(false);
            auto before=a.traffic(); auto before1=b.traffic(); auto t0=std::chrono::steady_clock::now();
            auto expected=graph.step_chunk(ids); auto t1=std::chrono::steady_clock::now();
            const double baseline_layer_ms=graph.layer0_chunk_ms();
            auto expected_state=graph.checkpoint(); auto old=a.traffic(); auto old1=b.traffic();
#ifdef SM120_F019B_TRACE
            auto expected_trace=a.grouped_trace(); auto expected_trace1=b.grouped_trace();
#endif
            graph.restore(base);
            graph.use_resident_batch_layer0(true);
            auto c0=std::chrono::steady_clock::now();
            auto actual=graph.step_chunk(ids); auto t2=std::chrono::steady_clock::now();
            const double candidate_layer_ms=graph.layer0_chunk_ms();
            auto fresh=a.traffic(); auto fresh1=b.traffic();
            if(!same(expected,actual) || !graph.checkpoint().bitwise_equivalent(expected_state))
                throw std::runtime_error("F019B residual or state mismatch");
#ifdef SM120_F019B_TRACE
            const auto& actual_trace=a.grouped_trace();
            const auto& actual_trace1=b.grouped_trace();
            if (expected_trace1.ids != actual_trace1.ids || expected_trace1.weights.size() != actual_trace1.weights.size() ||
                expected_trace1.output.size() != actual_trace1.output.size()) throw std::runtime_error("F019B GPU1 route shape or ids differ");
            for (size_t j=0; j<expected_trace1.weights.size(); ++j)
                if (std::bit_cast<uint32_t>(expected_trace1.weights[j]) != std::bit_cast<uint32_t>(actual_trace1.weights[j]))
                    throw std::runtime_error("F019B GPU1 route coefficients differ");
            for (size_t j=0; j<expected_trace1.output.size(); ++j)
                if (std::bit_cast<uint32_t>(expected_trace1.output[j]) != std::bit_cast<uint32_t>(actual_trace1.output[j]))
                    throw std::runtime_error("F019B GPU1 MoE outputs differ");
            if (expected_trace.ids != actual_trace.ids || expected_trace.weights.size() != actual_trace.weights.size() ||
                expected_trace.output.size() != actual_trace.output.size()) throw std::runtime_error("F019B route shape or ids differ");
            for (size_t j=0; j<expected_trace.weights.size(); ++j)
                if (std::bit_cast<uint32_t>(expected_trace.weights[j]) != std::bit_cast<uint32_t>(actual_trace.weights[j]))
                    throw std::runtime_error("F019B route coefficients differ");
            for (size_t j=0; j<expected_trace.output.size(); ++j)
                if (std::bit_cast<uint32_t>(expected_trace.output[j]) != std::bit_cast<uint32_t>(actual_trace.output[j]))
                    throw std::runtime_error("F019B MoE outputs differ");
#endif
            if(fresh1.resident_batches!=old1.resident_batches+1) throw std::runtime_error("GPU1 resident layer not executed exactly once");
            if(fresh.resident_batches!=old.resident_batches+1) throw std::runtime_error("resident layer not executed exactly once");
            std::cout << "n=" << n << " residuals_states_bitwise=1 resident_batches=1"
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
