#include "../backends/qwen4_gdn_tp2_layout.hpp"
#include "../model_formats/qwen4_weights.hpp"
#include <bit>
#include <iostream>
int main(int argc, char** argv) {
    if(argc!=2) throw std::invalid_argument("expected checkpoint");
    using W=sm120::Qwen4Weights; W pack(argv[1],W::Tensor::embedding);
    constexpr size_t kw=2048,vw=4096,taps=4,width=kw*2+vw;
    auto conv=pack.dense("text/layers/0/gdn/convolution",std::array{taps,width},"bf16");
    auto shard=sm120::gdn_split_qkv_taps(conv,taps,kw,vw);
    for(size_t t=0;t<taps;++t)for(size_t r=0;r<2;++r)for(size_t c=0;c<width/2;++c){
        size_t source = c<kw/2 ? r*kw/2+c : c<kw ? kw+r*kw/2+c-kw/2 : 2*kw+r*vw/2+c-kw;
        if(std::bit_cast<uint32_t>(shard[r][t*width/2+c])!=std::bit_cast<uint32_t>(conv[t*width+source])) throw std::runtime_error("QKV shard mismatch");
    }
    bool caught=false;try {(void)sm120::gdn_split_qkv_taps(conv,taps,kw+1,vw);}catch(const std::invalid_argument&){caught=true;}
    if(!caught)throw std::runtime_error("invalid geometry accepted");
    std::cout << "F013 real GDN convolution layout round-trip PASS\n";
}
