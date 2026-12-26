#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "plan.hpp"

namespace ls::rms_qkv {

struct CudaBuffers {
    const __half *input, *gamma;
    const QkvWord *weights;
    const float *weight_scales;
    QkvWord *activation;
    float *activation_scales, *projection;
    __half *norm; // staged only
};

namespace cuda_detail {

__device__ inline float sum_simd(float x) {
    for (unsigned shift = 16; shift; shift >>= 1) x += __shfl_xor_sync(0xffffffffu, x, shift);
    return x;
}

__device__ inline void pack_activation(float x, QkvWord *word, float *scale, unsigned lane, unsigned groups) {
    float amax = fabsf(x);
    for (unsigned shift = 16; shift; shift >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, shift));
    const float s = __fdiv_rn(amax, 127.f);
    const float inv = s ? __fdiv_rn(1.f, s) : 0.f;
    const QkvWord code = QkvWord(int(roundf(x * inv)));
    const auto y = __shfl_down_sync(0xffffffffu, code, 1);
    const auto z = __shfl_down_sync(0xffffffffu, code, 2);
    const auto w = __shfl_down_sync(0xffffffffu, code, 3);
    if (lane == 0) *scale = s;
    if (lane % 4 == 0) word[(lane / 4) * groups] = qkv_pack(code, y, z, w);
}

template<bool Fused>
__global__ void rms_prepass(CudaBuffers b, QkvParams p) {
    __shared__ __half input[qkv_max_dim];
    __shared__ float stats[qkv_tile_columns + 1];
    const unsigned tid = threadIdx.x, lane = tid % qkv_simd;
    const auto base = std::size_t(blockIdx.x) * p.dim;
    float sum = 0;
    for (unsigned i = tid; i < p.dim; i += qkv_threads) {
        const __half x = b.input[base + i];
        input[i] = x;
        const float f = __half2float(x);
        sum = fmaf(f, f, sum);
    }
    sum = sum_simd(sum);
    if (!lane) stats[tid / qkv_simd] = sum;
    __syncthreads();
    if (!tid) {
        float total = 0;
        for (unsigned j = 0; j < qkv_tile_columns; ++j) total += stats[j];
        stats[qkv_tile_columns] = __fdiv_rn(1.f, sqrtf(__fdiv_rn(total, float(p.dim)) + p.eps));
    }
    __syncthreads();
    for (unsigned i = tid; i < p.dim; i += qkv_threads) {
        // Match the staged store's FP16 rounding even when there is no store.
        const __half n = __float2half_rn((__half2float(input[i]) * stats[qkv_tile_columns]) * __half2float(b.gamma[i]));
        if constexpr (Fused) {
            const auto block = (base + i) / qkv_simd;
            pack_activation(__half2float(n), b.activation + base / 4 + i / qkv_simd,
                            b.activation_scales + block, lane, p.dim / qkv_simd);
        } else {
            b.norm[base + i] = n;
        }
    }
}

static __global__ void quant_prepass(CudaBuffers b, QkvParams p) {
    const auto base = std::size_t(blockIdx.x) * p.dim;
    for (unsigned i = threadIdx.x; i < p.dim; i += qkv_threads) {
        const auto block = (base + i) / qkv_simd;
        pack_activation(__half2float(b.norm[base + i]), b.activation + base / 4 + i / qkv_simd,
                        b.activation_scales + block, threadIdx.x % qkv_simd, p.dim / qkv_simd);
    }
}

static __global__ void project_qkv(CudaBuffers b, QkvParams p) {
    __shared__ QkvWord words[qkv_max_dim / 4];
    __shared__ float scales[qkv_max_dim / qkv_simd];
    const unsigned tid = threadIdx.x, lane = tid % qkv_simd, groups = p.dim / qkv_simd;
    const auto row = std::size_t(blockIdx.y);
    const unsigned columns = p.q + p.k + p.v;
    for (unsigned i = tid; i < groups * 8; i += qkv_threads) words[i] = b.activation[row * groups * 8 + i];
    if (tid < groups) scales[tid] = b.activation_scales[row * groups + tid];
    __syncthreads();
    const auto column = std::size_t(blockIdx.x) * qkv_tile_columns + tid / qkv_simd;
    if (column >= columns) return; // all lanes of a warp take the same path
    const auto weight = b.weights + column * groups * 8;
    float sum = 0;
    for (unsigned g = lane; g < groups; g += qkv_simd) {
        int dot = 0;
        for (unsigned j = 0; j < 8; ++j) {
            const auto i = j * groups + g;
            dot = __dp4a(int(words[i]), int(weight[i]), dot);
        }
        sum = fmaf(float(dot), scales[g] * b.weight_scales[column * groups + g], sum);
    }
    sum = sum_simd(sum);
    if (!lane) b.projection[row * columns + column] = sum;
}

} // namespace cuda_detail

inline cudaError_t dispatch_cuda(Plan plan, CudaBuffers b, cudaStream_t stream) {
    if (plan.path == Path::engine) return cudaErrorNotSupported;
    const auto p = plan.shape.p;
    const auto rows = plan.shape.rows;
    if (plan.path == Path::fused) {
        cuda_detail::rms_prepass<true><<<rows, qkv_threads, 0, stream>>>(b, p);
    } else {
        cuda_detail::rms_prepass<false><<<rows, qkv_threads, 0, stream>>>(b, p);
        if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
        cuda_detail::quant_prepass<<<rows, qkv_threads, 0, stream>>>(b, p);
    }
    if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
    cuda_detail::project_qkv<<<dim3(unsigned(plan.tiles()), rows), qkv_threads, 0, stream>>>(b, p);
    return cudaGetLastError();
}

} // namespace ls::rms_qkv
