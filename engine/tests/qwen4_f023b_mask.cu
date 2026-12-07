#include "../resident/dflash2.cuh"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>
using namespace sm120::resident;
static void check(cudaError_t s){if(s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));}
int main(){
  constexpr size_t dim=128,heads=16,kv=2,count=8;
  BF16 *q=nullptr,*k=nullptr;float *scores=nullptr;
  check(cudaMalloc(&q,count*heads*dim*sizeof(BF16)));check(cudaMalloc(&k,count*kv*dim*sizeof(BF16)));
  check(cudaMalloc(&scores,count*heads*count*sizeof(float)));
  std::vector<BF16> hq(count*heads*dim,__float2bfloat16(1)),hk(count*kv*dim,__float2bfloat16(1));
  check(cudaMemcpy(q,hq.data(),hq.size()*sizeof(BF16),cudaMemcpyHostToDevice));check(cudaMemcpy(k,hk.data(),hk.size()*sizeof(BF16),cudaMemcpyHostToDevice));
  std::vector<float> out(count*heads*count);
  for(bool causal:{false,true}){
    dflash2::attention_scores<<<dim3(2,heads,count),128>>>(q,k,scores,dim,kv,heads/kv,0,count,count,0,2047,causal);
    check(cudaGetLastError()); check(cudaMemcpy(out.data(),scores,out.size()*sizeof(float),cudaMemcpyDeviceToHost));
    for(size_t slot=0;slot<count;++slot) for(size_t head=0;head<heads;++head) for(size_t key=0;key<count;++key){
      const float v=out[(slot*heads+head)*count+key];
      assert((causal && key>slot) ? (std::isinf(v)&&v<0) : std::isfinite(v));
    }
  }
  check(cudaFree(q));check(cudaFree(k));check(cudaFree(scores));std::cout << "causal and noncausal DFlash block masks PASS\n";
}
