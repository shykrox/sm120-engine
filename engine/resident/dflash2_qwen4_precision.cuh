#pragma once

// Numerical contracts studied from Basalt (MIT), commit
// 4b9700c3a438f5de12df57c228c42c9e7a12bd21; independent CUDA implementation.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstddef>

namespace sm120::resident::dflash2::qwen4_precision {

constexpr unsigned normalization_threads = 512;

// Match the reduction order of Basalt's FP32 norm_pack. Each block owns one row.
static __global__ void normalize(const float* input, const __nv_bfloat16* weight,
                                 float* normalized, __nv_bfloat16* packed,
                                 std::size_t width, float epsilon) {
    constexpr unsigned warp_size = 32;
    constexpr unsigned warps = normalization_threads / warp_size;
    __shared__ float warp_sums[warps];
    const unsigned thread = threadIdx.x;
    const std::size_t offset = std::size_t(blockIdx.x) * width;
    float squares = 0.0f;
    for (std::size_t channel = thread; channel < width; channel += normalization_threads) {
        const float value = input[offset + channel];
        squares = __fmaf_rn(value, value, squares);
    }
    for (unsigned distance = warp_size / 2; distance != 0; distance /= 2)
        squares += __shfl_xor_sync(0xffffffffu, squares, distance);
    if (thread % warp_size == 0)
        warp_sums[thread / warp_size] = squares;
    __syncthreads();
    float total = 0.0f;
    for (unsigned i = 0; i < warps; ++i)
        total += warp_sums[i];
    const float inverse = rsqrtf(total / float(width) + epsilon);
    for (std::size_t channel = thread; channel < width; channel += normalization_threads) {
        const float value = input[offset + channel] * inverse * __bfloat162float(weight[channel]);
        if (normalized)
            normalized[offset + channel] = value;
        packed[offset + channel] = __float2bfloat16_rn(value);
    }
}

// One draft block with two causal taps. The four coefficient groups per row are
// ordered by side, then tap. The first row never reads a previous row.
static __device__ __forceinline__ float convolved_value(const float* input, const float* delta,
                                                          const __nv_bfloat16* base, std::size_t row,
                                                          std::size_t channel, std::size_t width,
                                                          std::size_t group, std::size_t side) {
    const std::size_t groups = width / group;
    delta += (row * 2 + side) * 2 * groups + channel / group;
    base += side * 2 * width + channel;
    const std::size_t index = row * width + channel;
    const float current = __bfloat162float(base[0]) + delta[0];
    const float product = current * input[index];
    if (row == 0)
        return product;
    const float previous = __bfloat162float(base[width]) + delta[groups];
    return __fmaf_rn(previous, input[index - width], product);
}

static __global__ void convolve_pack(const float* input, const float* delta, const __nv_bfloat16* base,
                                     __nv_bfloat16* packed, std::size_t width,
                                     std::size_t group, std::size_t side) {
    const std::size_t channel = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t row = blockIdx.y;
    if (channel < width)
        packed[row * width + channel] =
            __float2bfloat16_rn(convolved_value(input, delta, base, row, channel, width, group, side));
}

static __global__ void convolve_add(const float* input, const float* delta, const __nv_bfloat16* base,
                                    float* residual, std::size_t width, std::size_t group, std::size_t side) {
    const std::size_t channel = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t row = blockIdx.y;
    if (channel < width)
        residual[row * width + channel] += convolved_value(input, delta, base, row, channel, width, group, side);
}

static __global__ void swiglu(const float* gate, const float* up, __nv_bfloat16* packed, std::size_t elements) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < elements) {
        const float value = gate[i];
        packed[i] = __float2bfloat16_rn(value / (1.0f + expf(-value)) * up[i]);
    }
}

// FP32 Q/K normalization and RoPE. Q remains FP32; keys are stored in FP16.
static __global__ void rotate(const float* input, const __nv_bfloat16* weight, float* query,
                              __half* keys, const float2* coefficients, std::size_t dim,
                              float epsilon, std::size_t position, std::size_t ring) {
    const std::size_t row=blockIdx.y, head=blockIdx.x, width=std::size_t(gridDim.x)*dim;
    input += row*width+head*dim;
    __shared__ float sums[8];
    float sum=0;
    for(std::size_t i=threadIdx.x;i<dim;i+=blockDim.x) sum=__fmaf_rn(input[i],input[i],sum);
    for(int k=16;k;k/=2) sum+=__shfl_xor_sync(0xffffffffu,sum,k);
    if((threadIdx.x%32)==0) sums[threadIdx.x/32]=sum;
    __syncthreads();
    float total=0; for(unsigned i=0;i<blockDim.x/32;i++) total+=sums[i];
    const float inverse=rsqrtf(total/float(dim)+epsilon);
    for(std::size_t i=threadIdx.x;i<dim/2;i+=blockDim.x) {
        const float a=input[i]*inverse*__bfloat162float(weight[i]);
        const float b=input[i+dim/2]*inverse*__bfloat162float(weight[i+dim/2]);
        const float2 cs=coefficients[row*(dim/2)+i];
        const float x=__fmaf_rn(-b,cs.y,a*cs.x), y=__fmaf_rn(a,cs.y,b*cs.x);
        if(query){query[row*width+head*dim+i]=x;query[row*width+head*dim+i+dim/2]=y;}
        if(keys){const std::size_t offset=((position+row)%ring)*width+head*dim+i;
            keys[offset]=__float2half_rn(x);keys[offset+dim/2]=__float2half_rn(y);}
    }
}
static __global__ void values_to_half(const float* input, __half* cache, std::size_t width,
                                      std::size_t position, std::size_t ring) {
    const std::size_t channel=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(channel<width) cache[((position+blockIdx.y)%ring)*width+channel]=__float2half_rn(input[blockIdx.y*width+channel]);
}
static __global__ void scores(const float* q, const __half* keys, float* out, std::size_t dim,
                              std::size_t ratio, std::size_t base, std::size_t len, std::size_t ring,
                              std::size_t position, std::size_t window, bool causal) {
    const std::size_t token=std::size_t(blockIdx.x)*4+threadIdx.x/32;
    if(token>=len)return;
    const std::size_t slot=blockIdx.z, head=blockIdx.y, lane=threadIdx.x%32, key=base+token;
    float dot=0;
    if(key+window>=position+slot && (!causal || key<=position+slot)) {
        const float* query=q+(slot*gridDim.y+head)*dim;
        const __half* k=keys+((key%ring)*(gridDim.y/ratio)+head/ratio)*dim;
        const float scale=1.4426950408889634f*rsqrtf(float(dim));
        for(std::size_t i=lane;i<dim;i+=32)
            dot=__fmaf_rn(__half2float(__float2half_rn(query[i]*scale)),__half2float(k[i]),dot);
        for(int shift=16;shift;shift/=2)dot+=__shfl_xor_sync(0xffffffffu,dot,shift);
    } else dot=-CUDART_INF_F;
    if(!lane)out[(slot*gridDim.y+head)*len+token]=dot;
}
static __global__ void attention(const float* scores, const __half* values, __nv_bfloat16* out,
                                 std::size_t dim, std::size_t kv_heads, std::size_t ratio,
                                 std::size_t base, std::size_t len, std::size_t ring) {
    const std::size_t row=blockIdx.x, head=row%(kv_heads*ratio), channel=threadIdx.x;
    if(channel>=dim)return;
    const float* s=scores+row*len; float maximum=-CUDART_INF_F;
    for(std::size_t i=0;i<len;i++)maximum=fmaxf(maximum,s[i]);
    float denominator=0,numerator=0;
    for(std::size_t i=0;i<len;i++) {
        const float e=exp2f(s[i]-maximum); denominator+=e;
        const std::size_t offset=((base+i)%ring)*kv_heads*dim+(head/ratio)*dim+channel;
        numerator=__fmaf_rn(__half2float(__float2half_rn(e)),__half2float(values[offset]),numerator);
    }
    out[row*dim+channel]=__float2bfloat16_rn(numerator/denominator);
}

} // namespace sm120::resident::dflash2::qwen4_precision
