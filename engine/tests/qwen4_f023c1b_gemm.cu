#include "../resident/dflash2.cuh"
#include <cublas_v2.h>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
using namespace sm120::resident;
static void ck(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
static void cb(cublasStatus_t s){if(s!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLAS error "+std::to_string(int(s)));}
template<class T>std::vector<T> load(std::string p,size_t n){std::vector<T> v(n);std::ifstream f(p,std::ios::binary);if(!f.read((char*)v.data(),n*sizeof(T))||f.peek()!=EOF)throw std::runtime_error("bad fixture "+p);return v;}
int main(int argc,char** argv){
 if(argc!=2)return 2;try {
 constexpr int K=2048,N=512,M=8,H=2048;std::string dir=argv[1];
 auto x=load<BF16>(dir+"/input.bf16",M*K),w=load<BF16>(dir+"/weight.bf16",N*K),base=load<BF16>(dir+"/base.bf16",4*H),old=load<BF16>(dir+"/observed.bf16",M*H);
 BF16 *dx,*dw,*db,*dy,*dc;float *df;ck(cudaMalloc(&dx,x.size()*2));ck(cudaMalloc(&dw,w.size()*2));ck(cudaMalloc(&db,base.size()*2));ck(cudaMalloc(&dy,M*N*2));ck(cudaMalloc(&dc,M*H*2));ck(cudaMalloc(&df,M*N*4));
 ck(cudaMemcpy(dx,x.data(),x.size()*2,cudaMemcpyHostToDevice));ck(cudaMemcpy(dw,w.data(),w.size()*2,cudaMemcpyHostToDevice));ck(cudaMemcpy(db,base.data(),base.size()*2,cudaMemcpyHostToDevice));
 cublasHandle_t h;cb(cublasCreate(&h));const float alpha=1,beta=0;std::vector<BF16> out(M*H),deltas(M*N);std::vector<std::vector<BF16>> ds;
 std::cout << "{\"results\":[";
 for(int mode=0;mode<3;mode++){
  cb(cublasSetMathMode(h,mode==1?CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION:CUBLAS_DEFAULT_MATH));
  cb(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,N,M,K,&alpha,dw,CUDA_R_16BF,K,dx,CUDA_R_16BF,K,&beta,mode==2?(void*)df:(void*)dy,mode==2?CUDA_R_32F:CUDA_R_16BF,N,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  if(mode==2) dflash2::f32_to_bf16<<<dflash2::grid(M*N),block>>>(df,dy,M*N);
  dflash2::convolve<<<dim3(dflash2::grid(H),M),block>>>(dx,dy,db,dc,H,2,16,0);ck(cudaGetLastError());ck(cudaMemcpy(out.data(),dc,M*H*2,cudaMemcpyDeviceToHost));ck(cudaMemcpy(deltas.data(),dy,M*N*2,cudaMemcpyDeviceToHost));ds.push_back(deltas);
  size_t diff=0;double err=0,den=0;float maxe=0;for(size_t i=0;i<out.size();++i){float a=__bfloat162float(out[i]),b=__bfloat162float(old[i]);float e=std::abs(a-b);diff+=__bfloat16_as_ushort(out[i])!=__bfloat16_as_ushort(old[i]);err+=double(e)*e;den+=double(b)*b;maxe=std::max(maxe,e);}
  if(mode)std::cout << ",";std::cout << "{\"mode\":"<<mode<<",\"different_from_archived\":"<<diff<<",\"total\":"<<out.size()<<",\"relative_l2\":"<<std::sqrt(err/den)<<",\"max_abs\":"<<maxe<<"}";
 }
 size_t d01=0,d02=0;for(size_t i=0;i<ds[0].size();i++){d01+=__bfloat16_as_ushort(ds[0][i])!=__bfloat16_as_ushort(ds[1][i]);d02+=__bfloat16_as_ushort(ds[0][i])!=__bfloat16_as_ushort(ds[2][i]);}std::cout << "],\"delta_diff_default_vs_disallow\":"<<d01<<",\"delta_diff_default_vs_fp32_output\":"<<d02<<",\"total_delta\":"<<ds[0].size()<<"}\n";
 cublasDestroy(h);cudaFree(dx);cudaFree(dw);cudaFree(db);cudaFree(dy);cudaFree(dc);cudaFree(df);
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
