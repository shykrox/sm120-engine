#pragma once
#include "qwen4_gdn_input_tp2.hpp"
#include "qwen4_gdn_prepare_cuda.hpp"
#include "qwen4_gdn_tp2.hpp"
#include "qwen4_gdn_tp2_layout.hpp"
#include "qwen4_q8_rows_tp2.hpp"
#include "../model_formats/qwen4_weights.hpp"
#include <array>
#include <memory>
#include <stdexcept>
namespace sm120 {
// Experimental layer-zero owner: FP32 recurrent state and convolution history
// stay on their respective ranks; full-K Q8 output preserves historical FMA.
class Qwen4CudaGdnLayerTp2 {
 std::unique_ptr<Qwen4CudaGdnInputTp2> input_;
 std::array<std::unique_ptr<Qwen4CudaGdnPrepare>,2> prepare_;
 std::unique_ptr<Qwen4CudaGdnTp2> recurrence_;
 std::unique_ptr<Qwen4CudaQ8RowsTp2> output_;
 bool failed_=false; size_t key_width_=0, value_width_=0, hidden_=0, value_heads_=0;
 Qwen4Weights* pack_=nullptr;
public:
 Qwen4CudaGdnLayerTp2(Qwen4Weights& pack,size_t hidden,size_t key_heads,size_t value_heads,
                      size_t dk,size_t dv,size_t taps,float epsilon,std::span<const float> convolution,
                      std::span<const float> a_log,std::span<const float> bias,std::span<const float> norm) {
  const size_t kw=key_heads*dk, vw=value_heads*dv; key_width_=kw; value_width_=vw;
  hidden_=hidden; value_heads_=value_heads; pack_=&pack;
  if(key_heads%2||value_heads%2||a_log.size()!=value_heads||bias.size()!=value_heads)
   throw std::invalid_argument("invalid GDN TP2 layer geometry");
  auto parts=gdn_split_qkv_taps(convolution,taps,kw,vw);
  input_=std::make_unique<Qwen4CudaGdnInputTp2>(pack,hidden,kw,vw,value_heads);
  for(size_t r=0;r<2;++r)prepare_[r]=std::make_unique<Qwen4CudaGdnPrepare>(
      int(r),key_heads/2,dk,vw/2,taps,parts[r],a_log.subspan(r*value_heads/2,value_heads/2),
      bias.subspan(r*value_heads/2,value_heads/2));
  recurrence_=std::make_unique<Qwen4CudaGdnTp2>(std::array<int,2>{0,1},key_heads,value_heads,dk,dv);
  recurrence_->prepare_output(norm,epsilon);
  auto weights=pack.packed_q8_rows("text/layers/0/gdn/output",hidden,vw);
  output_=std::make_unique<Qwen4CudaQ8RowsTp2>(weights);
 }
 Qwen4DeviceActivation step(Qwen4DeviceActivation x,float scale) {
  if(failed_)throw std::logic_error("GDN TP2 layer requires restoration or reconstruction");
  try {
   const auto projected=input_->project(x);std::array<Qwen4GdnRankInput,2> operands;
   for(size_t r=0;r<2;++r){const auto p=prepare_[r]->prepare(std::span(projected[r]).first(5));
    operands[r]={p.q,p.k,p.v,p.alpha,p.beta,projected[r][5]};}
   auto result=recurrence_->step(operands,scale);
   for(size_t r=0;r<2;++r)prepare_[r]->wait_for_consumer(result.recurrent[r]);
   input_->wait_for_consumers(result.gated);
   auto out=output_->project_sharded(result.gated[0],result.gated[1]);
   std::array<Qwen4DeviceActivation,2> finished{Qwen4DeviceActivation{nullptr,0,0,out.ready},Qwen4DeviceActivation{nullptr,0,1,out.ready}};
   recurrence_->wait_for_consumers(finished,finished);
   return out;
  }catch(...){failed_=true;synchronize();throw;}
 }
 // The graph validates checkpoint owner/revision before calling this method.
 void recover(const std::array<Qwen4DeviceSnapshotPtr,2>& recurrent,
              const std::array<Qwen4DeviceSnapshotPtr,2>& convolution,
              const std::array<std::vector<float>,2>& host_recurrent,
              const std::array<std::vector<float>,2>& host_convolution) {
  if(!failed_)return;
  synchronize();
  auto next_input=std::make_unique<Qwen4CudaGdnInputTp2>(*pack_,hidden_,key_width_,value_width_,value_heads_);
  auto w=pack_->packed_q8_rows("text/layers/0/gdn/output",hidden_,value_width_);
  auto next_output=std::make_unique<Qwen4CudaQ8RowsTp2>(w);
  for(size_t r=0;r<2;++r) {
   if(convolution[r])prepare_[r]->restore_device(convolution[r]);
   else prepare_[r]->restore(host_convolution[r]);
  }
  if(recurrent[0]&&recurrent[1]) recurrence_->restore_device_parts(recurrent);
  else if(!recurrent[0]&&!recurrent[1]) recurrence_->restore(Qwen4GdnTp2Checkpoint{host_recurrent});
  else {
   auto restored=host_recurrent;
   for(size_t r=0;r<2;++r)if(recurrent[r])restored[r]=qwen4_snapshot_read(recurrent[r]);
   recurrence_->restore(Qwen4GdnTp2Checkpoint{std::move(restored)});
  }
  for(auto& p:prepare_)p->synchronize_checked();recurrence_->synchronize_checked();
  input_=std::move(next_input);output_=std::move(next_output);failed_=false;
 }
#ifdef SM120_F024A2_INJECT
 void inject_p2p_error_once(){output_->inject_p2p_error_once();}
#endif
 bool failed() const noexcept {return failed_;}
 size_t key_width() const noexcept{return key_width_;}
 size_t value_width() const noexcept{return value_width_;}
 Qwen4CudaGdn& rank_recurrence(size_t rank){return recurrence_->rank(rank);}
 Qwen4CudaGdnPrepare& rank_prepare(size_t rank){if(rank>=2)throw std::out_of_range("GDN TP2 rank");return *prepare_[rank];}
 void wait_for_consumer(Qwen4DeviceActivation consumer){
  if(failed_)throw std::logic_error("GDN TP2 layer requires restoration or reconstruction");
  try {output_->wait_for_consumer(consumer);}catch(...){failed_=true;synchronize();throw;}
 }
 void synchronize() noexcept {if(input_)input_->synchronize();for(auto& x:prepare_)if(x)x->synchronize();if(recurrence_)recurrence_->synchronize();if(output_)output_->synchronize();}
};
}
