#include "../resident/dflash2_qwen4_precision.cuh"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace sm120::resident::dflash2::qwen4_precision;
static void check(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
int main(){
 constexpr size_t width=16,rows=2;
 float *in,*delta,*res,*norm; __nv_bfloat16 *base,*packed,*weight;
 check(cudaMalloc(&in,rows*width*4)); check(cudaMalloc(&delta,rows*4*4));check(cudaMalloc(&res,rows*width*4));check(cudaMalloc(&norm,rows*width*4));
 check(cudaMalloc(&base,4*width*2));check(cudaMalloc(&packed,rows*width*2));check(cudaMalloc(&weight,width*2));
 std::vector<float> x(rows*width,1.0f),d(rows*4,0.0f),r(rows*width,2.0f); d[0]=1.0038f;d[4]=1.0038f;d[5]=0.011f;
 std::vector<__nv_bfloat16> b(4*width,__float2bfloat16(0)),w(width,__float2bfloat16(1));
 check(cudaMemcpy(in,x.data(),x.size()*4,cudaMemcpyHostToDevice));check(cudaMemcpy(delta,d.data(),d.size()*4,cudaMemcpyHostToDevice));
 check(cudaMemcpy(res,r.data(),r.size()*4,cudaMemcpyHostToDevice));check(cudaMemcpy(base,b.data(),b.size()*2,cudaMemcpyHostToDevice));check(cudaMemcpy(weight,w.data(),w.size()*2,cudaMemcpyHostToDevice));
 normalize<<<rows,normalization_threads>>>(in,weight,norm,packed,width,1e-6f); check(cudaGetLastError());
 std::vector<float> h(rows*width);check(cudaMemcpy(h.data(),norm,h.size()*4,cudaMemcpyDeviceToHost));
 for(float v:h)if(std::abs(v-1.0f)>1e-5f)throw std::runtime_error("FP32 norm mismatch");
 convolve_add<<<dim3(1,rows),128>>>(in,delta,base,res,width,16,0);check(cudaGetLastError());check(cudaMemcpy(h.data(),res,h.size()*4,cudaMemcpyDeviceToHost));
 for(size_t row=0;row<rows;row++)for(size_t i=0;i<width;i++)if(std::abs(h[row*width+i]-(2+d[row*4]+(row?d[row*4+1]:0)))>1e-6f)throw std::runtime_error("FP32 residual mismatch");
 cudaFree(in);cudaFree(delta);cudaFree(res);cudaFree(norm);cudaFree(base);cudaFree(packed);cudaFree(weight);std::cout << "FP32 normalization and convolution residual PASS\n";
}
