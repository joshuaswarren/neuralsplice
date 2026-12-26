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

// K-tiled multi-row projection: loads each weight word once across RowTile
// activation rows staged in 32-group shared slices (<= 9 KiB smem), using an
// L2-friendly (row_tile, col_tile) grid so row tiles share cached weights.
// Per-(row, column) integer dot products and FMA reduction order match
// project_qkv bit-for-bit.
template<unsigned RowTile, bool FullTile>
__global__ void project_qkv_tiled(
    const QkvWord * __restrict__ weights,
    const float * __restrict__ weight_scales,
    const QkvWord * __restrict__ activation,
    const float * __restrict__ activation_scales,
    float * __restrict__ projection,
    QkvParams p, QkvWord total_rows) {
    __shared__ QkvWord sh_words[RowTile][8][qkv_simd];
    __shared__ float sh_scales[RowTile][qkv_simd];
    const unsigned tid = threadIdx.x, lane = tid & 31u, warp = tid >> 5u;
    const unsigned groups = p.dim / qkv_simd;
    const unsigned columns = p.q + p.k + p.v;
    const unsigned row0 = blockIdx.x * RowTile;
    const unsigned rem = total_rows - row0;
    const unsigned row_count = FullTile ? RowTile : (rem < RowTile ? rem : RowTile);
    const auto column = std::size_t(blockIdx.y) * qkv_tile_columns + warp;
    const bool active_col = column < columns;
    const QkvWord * __restrict__ weight = active_col ? (weights + column * groups * 8) : nullptr;
    const float * __restrict__ wscales = active_col ? (weight_scales + column * groups) : nullptr;

    float sum[RowTile];
    #pragma unroll
    for (unsigned r = 0; r < RowTile; ++r) sum[r] = 0.f;

    for (unsigned g0 = 0; g0 < groups; g0 += qkv_simd) {
        const unsigned g = g0 + lane;
        const bool valid_g = g < groups;
        for (unsigned r = warp; r < row_count; r += qkv_tile_columns) {
            if (valid_g) sh_scales[r][lane] = activation_scales[std::size_t(row0 + r) * groups + g];
        }
        for (unsigned idx = warp; idx < row_count * 8u; idx += qkv_tile_columns) {
            const unsigned r = idx >> 3u;
            const unsigned j = idx & 7u;
            if (valid_g) {
                sh_words[r][j][lane] = activation[(std::size_t(row0 + r) * 8u + j) * groups + g];
            }
        }
        __syncthreads();

        if (active_col && valid_g) {
            int dot[RowTile];
            #pragma unroll
            for (unsigned r = 0; r < RowTile; ++r) dot[r] = 0;
            #pragma unroll
            for (unsigned j = 0; j < 8u; ++j) {
                const int w = int(__ldg(&weight[j * groups + g]));
                #pragma unroll
                for (unsigned r = 0; r < RowTile; ++r) {
                    if (FullTile || r < row_count) {
                        dot[r] = __dp4a(int(sh_words[r][j][lane]), w, dot[r]);
                    }
                }
            }
            const float ws_g = __ldg(&wscales[g]);
            #pragma unroll
            for (unsigned r = 0; r < RowTile; ++r) {
                if (FullTile || r < row_count) {
                    sum[r] = fmaf(float(dot[r]), sh_scales[r][lane] * ws_g, sum[r]);
                }
            }
        }
        if (g0 + qkv_simd < groups) __syncthreads();
    }

    if (active_col) {
        #pragma unroll
        for (unsigned r = 0; r < RowTile; ++r) {
            if (FullTile || r < row_count) {
                const float total = sum_simd(sum[r]);
                if (!lane) projection[std::size_t(row0 + r) * columns + column] = total;
            }
        }
    }
}

template<unsigned RowTile>
inline void launch_project_qkv_tiled(Plan plan, CudaBuffers b, cudaStream_t stream) {
    const auto p = plan.shape.p;
    const auto rows = plan.shape.rows;
    const unsigned row_tiles = (rows + RowTile - 1u) / RowTile;
    const dim3 grid(row_tiles, unsigned(plan.tiles()));
    if (rows % RowTile == 0u) {
        project_qkv_tiled<RowTile, true><<<grid, qkv_threads, 0, stream>>>(
            b.weights, b.weight_scales, b.activation, b.activation_scales, b.projection, p, rows);
    } else {
        project_qkv_tiled<RowTile, false><<<grid, qkv_threads, 0, stream>>>(
            b.weights, b.weight_scales, b.activation, b.activation_scales, b.projection, p, rows);
    }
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
    if (rows == 1u) {
        cuda_detail::project_qkv<<<dim3(unsigned(plan.tiles()), 1u), qkv_threads, 0, stream>>>(b, p);
    } else if (rows <= 4u) {
        cuda_detail::launch_project_qkv_tiled<4u>(plan, b, stream);
    } else {
        cuda_detail::launch_project_qkv_tiled<8u>(plan, b, stream);
    }
    return cudaGetLastError();
}

} // namespace ls::rms_qkv
