#include "../runtime/qwen4_inference.hpp"
#include "../backends/qwen4_head_cuda.hpp"
#include <array>
#include <chrono>
#include <cstring>
#include <bit>
#include <iostream>
extern "C" size_t qwen4_test_device_free_bytes(int);
struct Tap final : sm120::Qwen4AttentionTap {
 std::array<std::vector<float>,40> rows;
 bool wants(size_t layer) const override { return layer==20||layer==24||layer==28||layer==32||layer==36; }
 void capture(size_t, size_t layer, sm120::Qwen4DeviceActivation value) override { rows[layer]=sm120::qwen4_download_activation(value); }
};
static bool equal_bits(std::span<const float> a,std::span<const float> b){return std::ranges::equal(a,b,[](float x,float y){return std::bit_cast<uint32_t>(x)==std::bit_cast<uint32_t>(y);});}
int main(int argc,char** argv) try {
 if(argc<2||argc>4)throw std::invalid_argument("expected PACK [PREFIX] [quick]");
 const size_t prefix=argc>=3?std::stoull(argv[2]):1;const bool quick=argc==4&&std::string_view(argv[3])=="quick";
 if(!prefix||prefix>8192)throw std::invalid_argument("invalid prefix");
 sm120::Qwen4Weights pack(argv[1],sm120::Qwen4Weights::Tensor::embedding);std::vector<size_t> p0,p1; for(size_t i=0;i<40;++i)(i%2?p1:p0).push_back(i);
 sm120::Qwen4CudaExperts rank0(pack,0,p0,true),rank1(pack,1,p1,true);sm120::Qwen4CpuGraph graph(pack,40,&rank0,&rank1,true,true,true,false);
 graph.use_cuda_recurrence_tp2(true);graph.use_cuda_hc_tp2(true);graph.use_cuda_device_route(false,true);graph.use_cuda_residuals();graph.use_cuda_gdn_device();graph.use_cuda_qsa_tp2(prefix+16,true);
 const std::array<uint64_t,4> history{2229,5631,1725,13};for(size_t i=0;i<prefix;++i)graph.step(history[i%history.size()]);
 auto root=graph.checkpoint();const auto caches=graph.read_valid_qsa_caches();const auto position=graph.position();const std::array<uint64_t,8> ids{5631,1725,56485,13,1900,271,13682,59};const std::array<int,8> parents{-1,0,0,1,2,3,4,0};
 sm120::Qwen4Head head(pack);sm120::Qwen4CudaHead cuda_head(head,0);
 std::vector<double> commit_times;
 const std::array<size_t,2> free_before{qwen4_test_device_free_bytes(0),qwen4_test_device_free_bytes(1)};
 if (std::getenv("SM120_F023D9B5_POOL")) {
  setenv("SM120_F023D9B5_INJECT_Q8_FAILURE", "1", 1);
  bool injected=false;
  try { (void)graph.tree_prefix_layers(parents,ids,40); }
  catch (const std::runtime_error& e) { injected=std::string_view(e.what())=="injected QSA Q8 consumer failure"; }
  if(!injected || graph.position()!=position || !root.bitwise_equivalent(graph.checkpoint()) || graph.read_valid_qsa_caches()!=caches)
   throw std::runtime_error("QSA consumer injection changed prefix");
 }
 const auto start=std::chrono::steady_clock::now();auto transaction=graph.begin_tree_transaction(parents,ids,cuda_head);const auto& full=transaction.result();const auto elapsed_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();const std::array<size_t,2> free_after{qwen4_test_device_free_bytes(0),qwen4_test_device_free_bytes(1)};const auto& tree=full.tree;std::array<size_t,2> snapshot_bytes{};for(const auto& layer:tree.layers){for(const auto& image:layer.recurrent)snapshot_bytes[sm120::qwen4_snapshot_device(image)]+=sm120::qwen4_snapshot_bytes(image);for(const auto& image:layer.convolution)snapshot_bytes[sm120::qwen4_snapshot_device(image)]+=sm120::qwen4_snapshot_bytes(image);}if(graph.position()!=position||!root.bitwise_equivalent(graph.checkpoint())||graph.read_valid_qsa_caches()!=caches)throw std::runtime_error("tree changed prefix");
 sm120::Qwen4ResidentResidualTrace trace{};graph.observe_resident_residuals(trace);Tap tap;graph.set_attention_tap(&tap);
 for(size_t node=0;node<(quick?1:ids.size());++node){graph.restore_benchmark_prefix(root);std::vector<size_t> path;for(int cursor=int(node);cursor>=0;cursor=parents[size_t(cursor)])path.push_back(size_t(cursor));std::ranges::reverse(path);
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
   if (t.owned) continue;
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
  for(size_t layer : {20,24,28,32,36})if(!equal_bits(tap.rows[layer],tree.layers[layer].attention_inputs[node]))throw std::runtime_error("tap mismatch");
  if(!equal_bits(cuda_head.forward(trace.layers.back()),full.logits[node]))throw std::runtime_error("logits mismatch node="+std::to_string(node));
  if(graph.ple_tree_state()!=tree.ple_states[node])throw std::runtime_error("PLE state mismatch node="+std::to_string(node));
  const auto expected=graph.checkpoint();const auto expected_caches=graph.read_valid_qsa_caches();
  const auto next_expected=graph.step(13);const auto next_state=graph.checkpoint();const auto next_caches=graph.read_valid_qsa_caches();
  graph.set_attention_tap(nullptr);graph.restore_benchmark_prefix(root);
  auto tx=graph.begin_tree_transaction(parents,ids,cuda_head);auto commit_start=std::chrono::steady_clock::now();auto committed=graph.commit_tree_transaction(tx,path);commit_times.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-commit_start).count());
  if(graph.position()!=prefix+path.size()||!expected.bitwise_equivalent(graph.checkpoint())||graph.read_valid_qsa_caches()!=expected_caches)throw std::runtime_error("tree commit mismatch");
  if(committed.tokens.size()!=path.size()||committed.logits.size()!=path.size()||committed.taps.size()!=path.size())throw std::runtime_error("committed path size mismatch");
  for(size_t depth=0;depth<path.size();++depth){
   if(committed.tokens[depth]!=ids[path[depth]]||!equal_bits(committed.logits[depth],full.logits[path[depth]]))throw std::runtime_error("committed path content mismatch");
   for(size_t t=0;t<5;++t)if(!equal_bits(committed.taps[depth][t],tree.layers[std::array<size_t,5>{20,24,28,32,36}[t]].attention_inputs[path[depth]]))throw std::runtime_error("committed path tap mismatch");
  }
  if(!equal_bits(committed.logits.back(),full.logits[node]))throw std::runtime_error("committed logits mismatch");
  for(size_t t=0;t<5;++t)if(!equal_bits(committed.taps.back()[t],tree.layers[std::array<size_t,5>{20,24,28,32,36}[t]].attention_inputs[node]))throw std::runtime_error("committed tap mismatch");
  const auto next=graph.step(13);if(!equal_bits(next,next_expected)||!next_state.bitwise_equivalent(graph.checkpoint())||graph.read_valid_qsa_caches()!=next_caches)throw std::runtime_error("continuation mismatch");
  bool twice=false;try{(void)graph.commit_tree_transaction(tx,path);}catch(const std::invalid_argument&){twice=true;}if(!twice)throw std::runtime_error("double commit accepted");
  graph.set_attention_tap(&tap);
 }
 graph.set_attention_tap(nullptr);graph.restore_benchmark_prefix(root);
 {
  auto first=graph.begin_tree_transaction(parents,ids,cuda_head);
  auto second=graph.begin_tree_transaction(parents,ids,cuda_head);
  auto third=graph.begin_tree_transaction(parents,ids,cuda_head);
  (void)graph.commit_tree_transaction(second,std::array<size_t,1>{0});
  for(auto* stale : {&first,&third}) { bool rejected=false; try {(void)graph.commit_tree_transaction(*stale,std::array<size_t,1>{0});} catch(const std::invalid_argument&) {rejected=true;} if(!rejected)throw std::runtime_error("concurrent stale transaction accepted"); }
 }
 graph.restore_benchmark_prefix(root);
 const auto recovery_expected=graph.step(13);const auto recovery_state=graph.checkpoint();const auto recovery_caches=graph.read_valid_qsa_caches();graph.restore_benchmark_prefix(root);
 {
  auto tx=graph.begin_tree_transaction(parents,ids,cuda_head);auto abandoned=graph.commit_tree_transaction(tx,{});
  if(!abandoned.tokens.empty()||graph.position()!=prefix||!root.bitwise_equivalent(graph.checkpoint()))throw std::runtime_error("abandon changed state");
  bool twice=false;try{(void)graph.commit_tree_transaction(tx,{});}catch(const std::invalid_argument&){twice=true;}if(!twice)throw std::runtime_error("double abandon accepted");
 }
 {
  auto tx=graph.begin_tree_transaction(parents,ids,cuda_head);bool badpath=false;
  try{(void)graph.commit_tree_transaction(tx,std::array<size_t,2>{0,4});}catch(const std::invalid_argument&){badpath=true;}
  if(!badpath||graph.position()!=prefix)throw std::runtime_error("invalid ancestry accepted");
  { sm120::Qwen4CpuGraph other(pack,1);bool foreign=false;try{(void)other.commit_tree_transaction(tx,std::array<size_t,1>{0});}catch(const std::invalid_argument&){foreign=true;}if(!foreign)throw std::runtime_error("foreign tree accepted"); }
  graph.step(13);graph.restore_benchmark_prefix(root);bool stale=false;
  try{(void)graph.commit_tree_transaction(tx,std::array<size_t,1>{0});}catch(const std::invalid_argument&){stale=true;}
  if(!stale)throw std::runtime_error("stale tree accepted");
 }
 for(const auto& [phase,layer]:std::array<std::pair<const char*,size_t>,6>{{{"gdn",0},{"gdn",1},{"qsa",3},{"qsa",7},{"ple",1},{"capture",0}}}) {
  if(quick && !(std::string_view(phase)=="qsa" && layer==3))continue;
  auto tx=graph.begin_tree_transaction(parents,ids,cuda_head);
  graph.set_tree_commit_injector([&](const char* p,size_t i){if(std::string_view(p)==phase && i==layer)throw std::runtime_error("injected tree commit failure");});
  bool caught=false;try{(void)graph.commit_tree_transaction(tx,std::array<size_t,3>{0,1,3});}catch(const std::runtime_error&){caught=true;}
  graph.set_tree_commit_injector({});
  if(!caught||graph.position()!=prefix||!root.bitwise_equivalent(graph.checkpoint())||graph.read_valid_qsa_caches()!=caches)throw std::runtime_error("failed tree rollback mismatch");
  const auto recovered=graph.step(13);if(!equal_bits(recovered,recovery_expected)||!recovery_state.bitwise_equivalent(graph.checkpoint())||graph.read_valid_qsa_caches()!=recovery_caches)throw std::runtime_error("failure continuation mismatch");graph.restore_benchmark_prefix(root);
 }
 auto bad=ids;bad.back()=UINT64_MAX;bool rejected=false;try{(void)graph.tree_prefix_layers(parents,bad,40);}catch(const std::exception&){rejected=true;}if(!rejected||graph.position()!=position||!root.bitwise_equivalent(graph.checkpoint()))throw std::runtime_error("error changed prefix");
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

 std::ranges::sort(commit_times);
 std::cout<<"F023D8_TREE_COMMIT commit_median_ms="<<commit_times[commit_times.size()/2]<<" free_delta_gpu0_bytes="<<int64_t(free_before[0])-int64_t(free_after[0])<<" free_delta_gpu1_bytes="<<int64_t(free_before[1])-int64_t(free_after[1])<<" snapshots_gpu0_bytes="<<snapshot_bytes[0]<<" snapshots_gpu1_bytes="<<snapshot_bytes[1]<<" prefix="<<prefix<<" layers=40 nodes=8 taps=5 logits=1 bitwise=1 prefix_preserved=1 tree_ms="<<elapsed_ms<<" PASS\n";
} catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
