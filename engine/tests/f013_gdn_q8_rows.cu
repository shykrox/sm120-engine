#include "../model_formats/qwen4_weights.hpp"
#include "../backends/qwen4_dense_cuda.hpp"
#include <array>
#include <bit>
#include <iostream>
#include <fstream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) throw std::invalid_argument("expected checkpoint and optional activation file");
    using W = sm120::Qwen4Weights;
    W pack(argv[1], W::Tensor::embedding);
    const std::array<std::pair<const char*, size_t>, 6> shapes{{
        {"a_projection",32},{"b_projection",32},{"query",2048},{"key",2048},{"value",4096},{"z",4096}}};
    std::vector<float> input(2048);
    if (argc == 3) {
        std::ifstream source(argv[2]);
        for (auto& value : input) if (!(source >> value)) throw std::runtime_error("invalid activation fixture");
    } else for (size_t i=0;i<input.size();++i) input[i]=float(int(i%101)-50)/100.0f;
    for (const auto& [name, rows]:shapes) {
        auto whole=pack.packed_q8_rows(std::string("text/layers/0/gdn/")+name,rows,2048);
        auto left=W::q8_row_shard(whole,0,rows/2);
        auto right=W::q8_row_shard(whole,rows/2,rows);
        if(left.codes.size()+right.codes.size()!=whole.codes.size() || left.scales.size()+right.scales.size()!=whole.scales.size()) throw std::runtime_error("unexpected shard size");
        for(size_t row=0;row<rows;++row) {
            const auto& part=row<rows/2?left:right; size_t local=row%(rows/2);
            for(size_t col=0;col<whole.code_stride;++col)
                if(whole.codes[row*whole.code_stride+col]!=part.codes[local*part.code_stride+col]) throw std::runtime_error("code mismatch");
            for(size_t col=0;col<whole.scale_stride;++col)
                if(whole.scales[row*whole.scale_stride+col]!=part.scales[local*part.scale_stride+col]) throw std::runtime_error("scale mismatch");
        }
        sm120::Qwen4CudaDense ref(0,rows,2048,whole.code_stride,whole.scale_stride,whole.codes,whole.scales);
        sm120::Qwen4CudaDense rank0(0,rows/2,2048,left.code_stride,left.scale_stride,left.codes,left.scales);
        sm120::Qwen4CudaDense rank1(1,rows/2,2048,right.code_stride,right.scale_stride,right.codes,right.scales);
        const auto expected=ref.forward(input), a=rank0.forward(input), b=rank1.forward(input);
        for(size_t row=0;row<rows;++row) {
            float v=row<rows/2?a[row]:b[row-rows/2];
            if(std::bit_cast<uint32_t>(v)!=std::bit_cast<uint32_t>(expected[row])) throw std::runtime_error(std::string(name)+" projection mismatch");
        }
        std::cout << name << " row shards exact on both GPU\n";
    }
    bool caught=false; W::Q8Rows empty{};
    try {(void) W::q8_row_shard(empty,0,1);} catch(const std::invalid_argument&) {caught=true;}
    if(!caught) throw std::runtime_error("invalid shard accepted");
    std::cout << "F013 GDN real Q8 row shards PASS\n";
}
