#include "../resident/dflash2_qwen4_precision.cuh"
#include <cublas_v2.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
using BF=__nv_bfloat16;
static void ck(cudaError_t s){if(s!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(s));}
static void cb(cublasStatus_t s){if(s!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLAS error");}
template<class T>std::vector<T> load(std::string p,size_t n){std::vector<T> v(n);std::ifstream f(p,std::ios::binary);if(!f.read((char*)v.data(),n*sizeof(T))||f.peek()!=EOF)throw std::runtime_error("bad input "+p);return v;}
int main(int argc,char**argv){if(argc!=2)return 2;try{
 constexpr int K=10240,N=2048;std::string p=argv[1];auto x=load<BF>(p+"/fc_input.bf16",K);auto w=load<BF>(p+"/fc_weight.bf16",size_t(K)*N);auto weight=load<BF>(p+"/fc_norm.bf16",N);auto ref=load<float>(p+"/commit_fc.f32",N);auto refn=load<BF>(p+"/commit_norm.bf16",N);
 BF *dx,*dw,*dn,*packed;float *out,*norm;ck(cudaMalloc(&dx,K*2));ck(cudaMalloc(&dw,size_t(K)*N*2));ck(cudaMalloc(&dn,N*2));ck(cudaMalloc(&out,N*4));ck(cudaMalloc(&norm,N*4));ck(cudaMalloc(&packed,N*2));
 ck(cudaMemcpy(dx,x.data(),K*2,cudaMemcpyHostToDevice));ck(cudaMemcpy(dw,w.data(),size_t(K)*N*2,cudaMemcpyHostToDevice));ck(cudaMemcpy(dn,weight.data(),N*2,cudaMemcpyHostToDevice));
 cublasHandle_t h;cb(cublasCreate(&h));float a=1,b=0;cb(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,N,1,K,&a,dw,CUDA_R_16BF,K,dx,CUDA_R_16BF,K,&b,out,CUDA_R_32F,N,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
 sm120::resident::dflash2::qwen4_precision::normalize<<<1,512>>>(out,dn,norm,packed,N,1e-6f);ck(cudaGetLastError());std::vector<float> actual(N);std::vector<BF> actualn(N);ck(cudaMemcpy(actual.data(),out,N*4,cudaMemcpyDeviceToHost));ck(cudaMemcpy(actualn.data(),packed,N*2,cudaMemcpyDeviceToHost));
 size_t diff=0,diffn=0;double e=0,base=0,en=0,bn=0;float maxe=0,maxen=0;for(int i=0;i<N;i++){float d=std::abs(actual[i]-ref[i]);e+=double(d)*d;base+=double(ref[i])*ref[i];maxe=std::max(maxe,d);diff+=std::bit_cast<uint32_t>(actual[i])!=std::bit_cast<uint32_t>(ref[i]);float av=__bfloat162float(actualn[i]),bv=__bfloat162float(refn[i]);d=std::abs(av-bv);en+=double(d)*d;bn+=double(bv)*bv;maxen=std::max(maxen,d);diffn+=__bfloat16_as_ushort(actualn[i])!=__bfloat16_as_ushort(refn[i]);}
 double baseline_err=0,candidate_err=0,exact_norm=0;float baseline_max=0,candidate_max=0;
 for(int i=0;i<N;i++){double exact=0;for(int j=0;j<K;j++)exact+=double(__bfloat162float(w[size_t(i)*K+j]))*double(__bfloat162float(x[j]));
  const double da=double(actual[i])-exact,db=double(ref[i])-exact;candidate_err+=da*da;baseline_err+=db*db;exact_norm+=exact*exact;
  candidate_max=std::max(candidate_max,float(std::abs(da)));baseline_max=std::max(baseline_max,float(std::abs(db)));}
 std::cout << "{\"projection_fp32\":{\"elements\":"<<N<<",\"different_bits\":"<<diff<<",\"relative_l2\":"<<std::sqrt(e/base)<<",\"max_abs\":"<<maxe<<"},\"normalized_bf16\":{\"elements\":"<<N<<",\"different_bits\":"<<diffn<<",\"relative_l2\":"<<std::sqrt(en/bn)<<",\"max_abs\":"<<maxen<<"},\"fp64_oracle\":{\"basalt_relative_l2\":"<<std::sqrt(baseline_err/exact_norm)<<",\"cublas_relative_l2\":"<<std::sqrt(candidate_err/exact_norm)<<",\"basalt_max_abs\":"<<baseline_max<<",\"cublas_max_abs\":"<<candidate_max<<"}}\n";
 cublasDestroy(h);cudaFree(dx);cudaFree(dw);cudaFree(dn);cudaFree(out);cudaFree(norm);cudaFree(packed);
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
