#include "../runtime/qwen4_inference.hpp"
#include "../runtime/qwen4_dflash2_generation.hpp"
#include "../backends/qwen4_dflash2_cuda.hpp"
#include "../speculative/dflash2_config.hpp"
#include <array>
#include <iostream>
#include <optional>
using namespace sm120;
struct Tap final:Qwen4AttentionTap {
    Qwen4CudaDflash2& draft; explicit Tap(Qwen4CudaDflash2& d):draft(d) {}
    bool wants(size_t l) const override { return l==20||l==24||l==28||l==32||l==36; }
    void capture(size_t p,size_t l,Qwen4DeviceActivation x) override { draft.capture(l,p,x); }
};
struct InjectingDraft {
    Qwen4CudaDflash2& draft; Qwen4CudaExperts& rank; Qwen4CpuGraph& graph;
    int device,kind,stage; std::optional<Qwen4CpuGraph::Checkpoint> expected;
    std::vector<int> original; std::vector<uint16_t> cache; int anchor=0; size_t position=0;
    void synchronize_prefix(size_t p){draft.synchronize_prefix(p);}
    void discard_uncommitted(size_t p){draft.discard_uncommitted(p);}
    void commit_prefix(size_t p){draft.commit_prefix(p);}
    void rewind(size_t p){draft.rewind(p);}
    std::vector<int> propose(int a,size_t p){
        anchor=a;position=p;original=draft.propose(a,p);cache=draft.prefix_cache(p);expected.emplace(graph.checkpoint());
        auto x=original; if(stage==1) rank.inject_test_error(device,kind); else if(stage==2) x[0]=0; return x;
    }
};
int main(int argc,char** argv){
 if(argc!=4)return 2;
 try {
    Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding); auto cfg=detail::parse(detail::read_text(argv[3]));
    auto dc=speculative::DFlash2Config::read_qwen4(cfg,2048,248320,40); Model model(argv[2],45359300608ULL,790326352ULL,cfg);
    std::array<std::vector<size_t>,2> placement;for(size_t i=0;i<40;++i)placement[i%2].push_back(i);
    Qwen4CudaExperts rank0(pack,0,placement[0],true),rank1(pack,1,placement[1],true);
    Qwen4Head head(pack);Qwen4TokenPolicy policy(pack);auto rows=head.projection().rows;
    Qwen4CudaHead left(head,0,0,rows/2),right(head,1,rows/2,rows-rows/2);
    auto greedy=[&](const std::vector<float>& logits){return uint64_t(policy.greedy(logits));};
    for(bool capture:{false,true}) {
      Qwen4CpuGraph graph(pack,40,&rank0,&rank1,true,true,true,true);
      graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);graph.use_cuda_device_route(capture,true);
      graph.use_cuda_residuals();graph.use_cuda_gdn_device();graph.use_cuda_qsa_tp2(32,true);
      auto root=graph.checkpoint();Qwen4CudaDflash2 draft(pack,model,dc,left,right,32,0);Tap tap(draft);graph.set_attention_tap(&tap);
      for(int device:{0,1}) for(int kind:{1,2,3}) for(int stage:{1,2}) {
        auto& rank=device?rank1:rank0;InjectingDraft proxy{draft,rank,graph,device,kind,stage,{},{},{},0,0};size_t projections=0;bool armed=false;
        auto project=[&](const std::vector<float>& residual){auto x=head.collapse(residual);auto a=left.project(x),b=right.project(x);a.insert(a.end(),b.begin(),b.end());
          if(stage==2 && ++projections==9){rank.inject_test_error(device,kind);armed=true;} return a;};
        bool failed=false;try{(void)qwen4_generate_dflash2(graph,proxy,std::vector<uint64_t>{78768},8,project,greedy,[](auto){return false;});}
        catch(const std::exception&){failed=true;} rank.inject_test_error(-1,0);
        if(!failed || !proxy.expected || (stage==2&&!armed) || graph.position()!=1 || !graph.checkpoint().bitwise_equivalent(*proxy.expected))
          throw std::runtime_error("DFlash error did not restore target cycle");
        const auto replay=draft.propose(proxy.anchor,proxy.position);
        if(replay!=proxy.original || draft.prefix_cache(proxy.position)!=proxy.cache) throw std::runtime_error("DFlash error changed draft cache");
        std::cout << "DFlash error stage=" << stage << " capture=" << capture << " gpu=" << device << " kind=" << kind << " PASS\n";
        draft.rewind(0);graph.restore_benchmark_prefix(root);
      }
    }
 } catch(const std::exception& e){std::cerr << e.what() << '\n';return 1;}
}
