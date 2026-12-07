#include "../resident/dflash2.cuh"
#include <cmath>
#include <iostream>
using namespace sm120::resident;
static void check(cudaError_t s){if(s!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));}
int main(){
 constexpr size_t hidden=16,rows=2,taps=2;
 BF16 *in,*base,*out; float *delta;
 check(cudaMalloc(&in,hidden*rows*sizeof(BF16)));check(cudaMalloc(&base,hidden*4*sizeof(BF16)));
 check(cudaMalloc(&out,hidden*rows*sizeof(BF16)));check(cudaMalloc(&delta,rows*4*sizeof(float)));
 std::vector<BF16> x(hidden*rows,__float2bfloat16(1.0f)),b(hidden*4,__float2bfloat16(0.0f));
 std::vector<float> d(rows*4,0);d[0]=1.0038f; d[4]=1.0038f; d[5]=0.011f;
 check(cudaMemcpy(in,x.data(),x.size()*sizeof(BF16),cudaMemcpyHostToDevice));
 check(cudaMemcpy(base,b.data(),b.size()*sizeof(BF16),cudaMemcpyHostToDevice));
 check(cudaMemcpy(delta,d.data(),d.size()*sizeof(float),cudaMemcpyHostToDevice));
 dflash2::convolve_float_delta<<<dim3(1,rows),128>>>(in,delta,base,out,hidden,taps,16,0);
 check(cudaGetLastError());std::vector<BF16> actual(hidden*rows);check(cudaMemcpy(actual.data(),out,actual.size()*sizeof(BF16),cudaMemcpyDeviceToHost));
 for(size_t row=0;row<rows;row++){float expected=d[row*4]+(row?d[row*4+1]:0);auto bits=__bfloat16_as_ushort(__float2bfloat16_rn(expected));for(size_t i=0;i<hidden;i++) if(__bfloat16_as_ushort(actual[row*hidden+i])!=bits)throw std::runtime_error("FP32 convolution coefficient mismatch");}
 cudaFree(in);cudaFree(base);cudaFree(out);cudaFree(delta);std::cout << "FP32 convolution coefficients PASS\n";
}
