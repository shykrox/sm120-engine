#include "../runtime/qwen4_block.hpp"
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
using namespace sm120;
int main(int argc,char** argv) {
 if(argc!=2) return 2;
 try {
  Qwen4Weights pack(argv[1],Qwen4Weights::Tensor::embedding);
  const auto& c=pack.configuration();const size_t hidden=pack.hidden_size();
  const size_t kh=c.at("linear_num_key_heads").integer()*c.at("linear_key_head_dim").integer();
  const size_t vh=c.at("linear_num_value_heads").integer()*c.at("linear_value_head_dim").integer();
  const size_t controls=c.at("linear_num_value_heads").integer();
  const std::array<size_t,6> widths{controls,controls,kh,kh,vh,vh};
  const std::array<const char*,6> names{"a_projection","b_projection","query","key","value","z"};
  std::array<std::unique_ptr<Qwen4DenseMatrix>,6> owned;
  std::array<const Qwen4DenseMatrix*,6> matrices{};
  for(size_t j=0;j<6;++j){owned[j]=std::make_unique<Qwen4DenseMatrix>(pack,std::string("text/layers/0/gdn/")+names[j],widths[j],hidden,0);matrices[j]=owned[j].get();}
  Qwen4Block block(pack,0,0);block.use_cuda_hc(0,true);auto& hc=block.cuda_residual();hc.prepare_resident(nullptr);
  constexpr std::array<uint64_t,10> ids{2229,5631,1725,56485,13,1900,5631,1725,56485,13};
  for(size_t n:{2,4,8,16,32,64}) {
   hc.begin_ffn_batch(n);
   for(size_t i=0;i<n;++i){hc.upload_residual(block.embed(ids[i%ids.size()]));hc.save_attention_batch_row(i);}
   auto device=hc.ffn_batch_input();auto activation=Qwen4CudaDense::read_device_group(std::array{device}).front();
   auto start=std::chrono::steady_clock::now();auto reference=Qwen4DenseMatrix::forward_group(matrices,activation,n);auto mid=std::chrono::steady_clock::now();
   auto views=Qwen4DenseMatrix::project_tensor_group(matrices,device,n);auto tensor=Qwen4CudaDense::read_device_group(views);auto end=std::chrono::steady_clock::now();
   for(size_t j=0;j<6;++j){
    const auto weight=pack.q8_rows(std::string("text/layers/0/gdn/")+names[j],widths[j],hidden);
    size_t different=0;double squared=0,max_abs=0,oracle_squared=0,oracle_max=0,simt_squared=0;size_t samples=0;
    for(size_t i=0;i<tensor[j].size();++i){double err=double(tensor[j][i])-reference[j][i];different+=std::bit_cast<uint32_t>(tensor[j][i])!=std::bit_cast<uint32_t>(reference[j][i]);squared+=err*err;max_abs=std::max(max_abs,std::abs(err));}
    for(size_t t=0;t<std::min(n,size_t(2));++t) for(size_t row=0;row<std::min(widths[j],size_t(32));++row){
      double exact=0;for(size_t k=0;k<hidden;++k)exact+=double(weight[row*hidden+k])*double(activation[t*hidden+k]);
      double e=double(tensor[j][t*widths[j]+row])-exact, r=double(reference[j][t*widths[j]+row])-exact;
      oracle_squared+=e*e;simt_squared+=r*r;oracle_max=std::max(oracle_max,std::abs(e));++samples;
    }
    std::cout << "n="<<n<<" projection="<<names[j]<<" values="<<tensor[j].size()<<" different="<<different
      <<" max_abs="<<max_abs<<" rms="<<std::sqrt(squared/tensor[j].size())<<" oracle_samples="<<samples
      <<" tensor_oracle_rms="<<std::sqrt(oracle_squared/samples)<<" tensor_oracle_max="<<oracle_max
      <<" simt_oracle_rms="<<std::sqrt(simt_squared/samples)<<" simt_group_ms="<<std::chrono::duration<double,std::milli>(mid-start).count()
      <<" tensor_group_ms="<<std::chrono::duration<double,std::milli>(end-mid).count()<<std::endl;
   }
  }
  return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
