#include "../runtime/qwen4_dflash2_generation.hpp"
#include <cassert>
#include <stdexcept>
struct Target {
    size_t cursor=0; bool fail_correction=false;
    struct Checkpoint { size_t cursor; };
    size_t position() const { return cursor; } size_t max_positions() const { return 64; }
    Checkpoint checkpoint() const { return {cursor}; }
    void restore(Checkpoint x) { cursor=x.cursor; }
    std::vector<float> step(uint64_t id) { if(fail_correction && id==2) throw std::runtime_error("injected correction"); ++cursor; return {float(id)}; }
    std::vector<std::vector<float>> step_chunk(std::span<const uint64_t> ids) { std::vector<std::vector<float>> out; for(auto id:ids) out.push_back(step(id)); return out; }
};
struct Draft {
    size_t cursor=0; int mismatch=-1;
    void synchronize_prefix(size_t p) { cursor=p; }
    void discard_uncommitted(size_t) {}
    void commit_prefix(size_t p) { cursor=p; }
    void rewind(size_t p) { cursor=p; }
    std::vector<int> propose(int a,size_t p) { assert(p==cursor); std::vector<int> v; for(int i=0;i<7;++i) v.push_back(i==mismatch?99:a+i+1); return v; }
};
int main() {
    auto project=[](const std::vector<float>& x){return std::vector<float>{x[0]+1};};
    auto greedy=[](const std::vector<float>& x){return uint64_t(x.at(0));};
    for(int mismatch:{-1,0,3}) for(bool eos:{false,true}) {
        Target t; Draft d; d.mismatch=mismatch;
        auto out=sm120::qwen4_generate_dflash2(t,d,std::vector<uint64_t>{0},16,project,greedy,[=](uint64_t id){return eos&&id==3;});
        const size_t count=eos?3:16; assert(out.ids.size()==count);
        for(size_t i=0;i<count;++i) assert(out.ids[i]==i+1);
        assert(t.position()==count+1 && d.cursor==t.position());
    }
    Target t; t.fail_correction=true; Draft d;d.mismatch=0;
    try { (void)sm120::qwen4_generate_dflash2(t,d,std::vector<uint64_t>{0},8,project,greedy,[](auto){return false;}); assert(false); }
    catch(const std::runtime_error&) { assert(t.position()==1 && d.cursor==1); }
}
