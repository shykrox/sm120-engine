#include "../runtime/qwen4_inference.hpp"
#include "../backends/qwen4_head_cuda.hpp"
#include <array>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include <bit>
#include <iostream>
struct Tap final : sm120::Qwen4AttentionTap {
 std::array<std::vector<float>,40> rows;
 bool wants(size_t layer) const override { return layer==19||layer==23||layer==27||layer==31||layer==35; }
 void capture(size_t, size_t layer, sm120::Qwen4DeviceActivation value) override { rows[layer]=sm120::qwen4_download_activation(value); }
};
static bool equal_bits(std::span<const float> a,std::span<const float> b){return std::ranges::equal(a,b,[](float x,float y){return std::bit_cast<uint32_t>(x)==std::bit_cast<uint32_t>(y);});}
int main(int argc,char** argv) try {
 if(argc!=2&&argc!=3)throw std::invalid_argument("expected PACK [PREFIX]");
 const size_t prefix=argc==3?std::stoull(argv[2]):1;
 if(!prefix||prefix>8192)throw std::invalid_argument("invalid prefix");
 sm120::Qwen4Weights pack(argv[1],sm120::Qwen4Weights::Tensor::embedding);std::vector<size_t> p0,p1; for(size_t i=0;i<40;++i)(i%2?p1:p0).push_back(i);
 sm120::Qwen4CudaExperts rank0(pack,0,p0,true),rank1(pack,1,p1,true);sm120::Qwen4CpuGraph graph(pack,40,&rank0,&rank1,true,true,true,false);
 graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);graph.use_cuda_device_route(false,true);graph.use_cuda_residuals();graph.use_cuda_gdn_device();graph.use_cuda_qsa_tp2(prefix+16,true);
 const std::array<uint64_t,4> history{2229,5631,1725,13};for(size_t i=0;i<prefix;++i)graph.step(history[i%history.size()]);
 auto root=graph.checkpoint();const auto caches=graph.read_valid_qsa_caches();const auto position=graph.position();const std::array<uint64_t,8> ids{5631,1725,56485,13,1900,271,13682,59};const std::array<int,8> parents{-1,0,0,1,2,3,4,0};
 sm120::Qwen4Head head(pack);sm120::Qwen4CudaHead cuda_head(head,0);

 auto run=[&](bool host){if(host)setenv("SM120_F023D9B_HOST_QSA","1",1);else unsetenv("SM120_F023D9B_HOST_QSA");auto t=std::chrono::steady_clock::now();auto result=graph.tree_forward(parents,ids,cuda_head);auto elapsed=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-t).count();return std::pair{std::move(result),elapsed};};
 {auto warm=run(true);auto warm2=run(false);}
 std::array<double,3> host_ms{},device_ms{};
 for(size_t trial=0;trial<3;++trial){
  auto first=run(trial%2==0);auto second=run(trial%2!=0);
  const auto& old=trial%2==0?first.first:second.first;const auto& newer=trial%2==0?second.first:first.first;
  host_ms[trial]=trial%2==0?first.second:second.second;device_ms[trial]=trial%2==0?second.second:first.second;
  for(size_t layer=0;layer<40;++layer)for(size_t node=0;node<ids.size();++node){
   if(!equal_bits(old.tree.layers[layer].residuals[node],newer.tree.layers[layer].residuals[node]))throw std::runtime_error("host/device residual differs");
   if(layer%4==3){const auto& a=old.tree.layers[layer].qsa_suffix;const auto& b=newer.tree.layers[layer].qsa_suffix;
    if(a.keys!=b.keys || a.values!=b.values || a.pools!=b.pools || !equal_bits(a.raw_index,b.raw_index) ||
       a.selected_blocks!=b.selected_blocks || a.selected_stride!=b.selected_stride)
      throw std::runtime_error("host/device QSA suffix differs");}
   if(layer%4!=3&&(!equal_bits(sm120::qwen4_snapshot_read(old.tree.layers[layer].recurrent[node]),sm120::qwen4_snapshot_read(newer.tree.layers[layer].recurrent[node]))||!equal_bits(sm120::qwen4_snapshot_read(old.tree.layers[layer].convolution[node]),sm120::qwen4_snapshot_read(newer.tree.layers[layer].convolution[node]))))throw std::runtime_error("host/device GDN state differs");
  }
  for(size_t node=0;node<ids.size();++node)if(!equal_bits(old.logits[node],newer.logits[node]))throw std::runtime_error("host/device logits differ");
 }
 std::cout<<"F023D9B_PAIRED host_ms="<<host_ms[0]<<","<<host_ms[1]<<","<<host_ms[2]<<" device_ms="<<device_ms[0]<<","<<device_ms[1]<<","<<device_ms[2]<<"\n";
 auto final=run(false);const auto elapsed_ms=final.second;const auto& full=final.first;const auto& tree=full.tree;if(graph.position()!=position||!root.bitwise_equivalent(graph.checkpoint())||graph.read_valid_qsa_caches()!=caches)throw std::runtime_error("tree changed prefix");
 sm120::Qwen4ResidentResidualTrace trace{};graph.observe_resident_residuals(trace);Tap tap;graph.set_attention_tap(&tap);
 for(size_t node=0;node<ids.size();++node){graph.restore_benchmark_prefix(root);std::vector<size_t> path;for(int cursor=int(node);cursor>=0;cursor=parents[size_t(cursor)])path.push_back(size_t(cursor));std::ranges::reverse(path);
  for(size_t slot:path){trace.position=graph.position();trace.layers.clear();trace.attention.clear();graph.step(ids[slot]);}
  if(trace.layers.size()!=40)throw std::runtime_error("missing real per-layer residuals");
  for(size_t layer=0;layer<40;++layer){
   if(!equal_bits(trace.layers[layer],tree.layers[layer].residuals[node]))throw std::runtime_error("residual mismatch layer="+std::to_string(layer)+" node="+std::to_string(node));
   if(layer%4!=3){auto state=graph.layer_gdn_values(layer);if(!equal_bits(state.first,sm120::qwen4_snapshot_read(tree.layers[layer].recurrent[node]))||!equal_bits(state.second,sm120::qwen4_snapshot_read(tree.layers[layer].convolution[node])))throw std::runtime_error("state mismatch layer="+std::to_string(layer)+" node="+std::to_string(node));}
  }
  const auto qsa_caches=graph.read_valid_qsa_caches();
  const size_t length=prefix+path.size(), at=length-1, kv=512, dim=128;
  for(size_t q=0;q<10;++q){
   const auto& c=qsa_caches[q];const auto& t=tree.layers[4*q+3].qsa_suffix;
   const size_t kvbytes=length*kv*2,poolbytes=(length/4)*dim*2;
   auto equal16=[&](size_t offset,uint16_t value){uint16_t observed;std::memcpy(&observed,c.data()+offset,2);return observed==value;};
   for(size_t d=0;d<kv;++d){
    if(!equal16((d*length+at)*2,t.keys[d*ids.size()+node])||!equal16(kvbytes+(at*kv+d)*2,t.values[node*kv+d]))throw std::runtime_error("QSA KV mismatch");
   }
   if(length/4>512){
    const auto selection=graph.tree_test_qsa_selection(4*q+3).selected;
    if(selection.size()<2048||t.selected_stride<512)throw std::runtime_error("QSA selection shape mismatch");
    for(size_t block=0;block<512;++block)
     if(selection[block*4]/4!=t.selected_blocks[node*t.selected_stride+block])throw std::runtime_error("QSA selected block mismatch");
   }
   for(size_t d=0;d<dim;++d){
    float observed;std::memcpy(&observed,c.data()+2*kvbytes+poolbytes+(at*dim+d)*sizeof(float),sizeof(float));
    if(std::bit_cast<uint32_t>(observed)!=std::bit_cast<uint32_t>(t.raw_index[node*dim+d]))throw std::runtime_error("QSA index mismatch");
    if(length%4==0&&!equal16(2*kvbytes+((length/4-1)*dim+d)*2,t.pools[node*dim+d]))throw std::runtime_error("QSA pool mismatch");
   }
  }
  for(size_t layer : {19,23,27,31,35})if(!equal_bits(tap.rows[layer],tree.layers[layer].attention_inputs[node]))throw std::runtime_error("tap mismatch");
  if(!equal_bits(cuda_head.forward(trace.layers.back()),full.logits[node]))throw std::runtime_error("logits mismatch node="+std::to_string(node));
  if(graph.ple_tree_state()!=tree.ple_states[node])throw std::runtime_error("PLE state mismatch node="+std::to_string(node));
 }
 graph.set_attention_tap(nullptr);graph.restore_benchmark_prefix(root);auto bad=ids;bad.back()=UINT64_MAX;bool rejected=false;try{(void)graph.tree_prefix_layers(parents,bad,40);}catch(const std::exception&){rejected=true;}if(!rejected||graph.position()!=position||!root.bitwise_equivalent(graph.checkpoint()))throw std::runtime_error("error changed prefix");
 auto invalid_parents=parents;invalid_parents[4]=4;rejected=false;
 try{(void)graph.tree_prefix_layers(invalid_parents,ids,40);}catch(const std::invalid_argument&){rejected=true;}
 if(!rejected||graph.position()!=position||!root.bitwise_equivalent(graph.checkpoint()))throw std::runtime_error("invalid parent changed prefix");
 const auto again=graph.tree_prefix_layers(parents,ids,40);
 for(size_t layer=0;layer<40;++layer)for(size_t node=0;node<ids.size();++node){
  if(!equal_bits(tree.layers[layer].residuals[node],again.layers[layer].residuals[node])||
     (layer%4!=3 && !equal_bits(sm120::qwen4_snapshot_read(tree.layers[layer].recurrent[node]),sm120::qwen4_snapshot_read(again.layers[layer].recurrent[node])))||
     (layer%4!=3 && !equal_bits(sm120::qwen4_snapshot_read(tree.layers[layer].convolution[node]),sm120::qwen4_snapshot_read(again.layers[layer].convolution[node]))))
   throw std::runtime_error("repeated tree differs");
 }
 if(tree.ple_states!=again.ple_states||graph.position()!=position||!root.bitwise_equivalent(graph.checkpoint()))throw std::runtime_error("repeated tree changed prefix");

 std::cout<<"F023D7_FORTY_GDN_QSA_PLE prefix="<<prefix<<" layers=40 nodes=8 taps=5 logits=1 bitwise=1 prefix_preserved=1 tree_ms="<<elapsed_ms<<" PASS\n";
} catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
