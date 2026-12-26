#include <metal_stdlib>
using namespace metal;
#include "layout.h"

inline float sum_simd(float x) {
    for (ushort shift = 16; shift; shift >>= 1) x += simd_shuffle_xor(x, shift);
    return x;
}

inline void pack_activation(float x, device uint *word, device float *scale, uint lane, uint groups) {
    float s = simd_max(abs(x)) / 127.f;
    float inv = s ? 1.f / s : 0.f;
    const float scaled = x * inv, mag = abs(scaled), whole = floor(mag);
    const uint code = uint(int(copysign(whole + float(mag - whole >= 0.5f), scaled)));
    const uint y = simd_shuffle_down(code, 1), z = simd_shuffle_down(code, 2), w = simd_shuffle_down(code, 3);
    if (!lane) *scale = s;
    if (lane % 4 == 0) word[(lane / 4) * groups] = qkv_pack(code, y, z, w);
}

template<bool Fused>
inline void rms_prepass(device const half *x, device const half *gamma, device uint *activation,
    device float *activation_scales, device half *norm, constant QkvParams &p, uint row, uint tid,
    threadgroup half *input, threadgroup float *stats) {
    uint lane = tid % qkv_simd;
    ulong base = ulong(row) * p.dim;
    float sum = 0;
    for (uint i = tid; i < p.dim; i += qkv_threads) {
        half value = x[base + i];
        input[i] = value;
        float f = float(value);
        sum = fma(f, f, sum);
    }
    sum = sum_simd(sum);
    if (!lane) stats[tid / qkv_simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
        float total = 0;
        for (uint i = 0; i < qkv_tile_columns; ++i) total += stats[i];
        stats[qkv_tile_columns] = 1.f / sqrt(total / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < p.dim; i += qkv_threads) {
        half n = half((float(input[i]) * stats[qkv_tile_columns]) * float(gamma[i]));
        if (Fused) {
            pack_activation(float(n), activation + base / 4 + i / qkv_simd,
                            activation_scales + (base + i) / qkv_simd, lane, p.dim / qkv_simd);
        } else {
            norm[base + i] = n;
        }
    }
}

kernel void qkv_norm(device const half *x [[buffer(0)]], device const half *gamma [[buffer(1)]],
    device half *norm [[buffer(7)]], constant QkvParams &p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    threadgroup half input[qkv_max_dim];
    threadgroup float stats[qkv_tile_columns + 1];
    rms_prepass<false>(x, gamma, nullptr, nullptr, norm, p, row, tid, input, stats);
}

kernel void qkv_fused_prepass(device const half *x [[buffer(0)]], device const half *gamma [[buffer(1)]],
    device uint *activation [[buffer(4)]], device float *scales [[buffer(5)]],
    constant QkvParams &p [[buffer(8)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]) {
    threadgroup half input[qkv_max_dim];
    threadgroup float stats[qkv_tile_columns + 1];
    rms_prepass<true>(x, gamma, activation, scales, nullptr, p, row, tid, input, stats);
}

kernel void qkv_quant(device uint *activation [[buffer(4)]], device float *scales [[buffer(5)]],
    device const half *norm [[buffer(7)]], constant QkvParams &p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]]) {
    ulong base = ulong(row) * p.dim;
    for (uint i = tid; i < p.dim; i += qkv_threads)
        pack_activation(float(norm[base + i]), activation + base / 4 + i / qkv_simd,
                        scales + (base + i) / qkv_simd, tid % qkv_simd, p.dim / qkv_simd);
}

kernel void qkv_project(device const uint *weights [[buffer(2)]], device const float *ws [[buffer(3)]],
    device const uint *activation [[buffer(4)]], device const float *act_scales [[buffer(5)]],
    device float *out [[buffer(6)]], constant QkvParams &p [[buffer(8)]],
    uint2 tile [[threadgroup_position_in_grid]], uint2 local [[thread_position_in_threadgroup]]) {
    const uint tid = local.x; // The host dispatches qkv_threads × 1 threads per tile.
    threadgroup uint words[qkv_max_dim / 4];
    threadgroup float scales[qkv_max_dim / qkv_simd];
    uint lane = tid % qkv_simd, groups = p.dim / qkv_simd, columns = p.q + p.k + p.v;
    ulong row = tile.y;
    for (uint i = tid; i < groups * 8; i += qkv_threads) words[i] = activation[row * groups * 8 + i];
    if (tid < groups) scales[tid] = act_scales[row * groups + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong column = ulong(tile.x) * qkv_tile_columns + tid / qkv_simd;
    if (column >= columns) return;
    device const uint *w = weights + column * groups * 8;
    float sum = 0;
    for (uint g = lane; g < groups; g += qkv_simd) {
        int dot = 0;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            uint i = j * groups + g;
            dot += qkv_dot4(words[i], w[i]);
        }
        sum = fma(float(dot), scales[g] * ws[column * groups + g], sum);
    }
    sum = sum_simd(sum);
    if (!lane) out[row * columns + column] = sum;
}

template<uint RowTile, bool FullTile>
inline void qkv_project_tiled_impl(device const uint *weights, device const float *ws,
    device const uint *activation, device const float *act_scales, device float *out,
    constant QkvParams &p, uint total_rows, uint2 tile, uint tid,
    threadgroup uint (*sh_words)[8][qkv_simd], threadgroup float (*sh_scales)[qkv_simd]) {
    const uint lane = tid & 31u, warp = tid >> 5u;
    const uint groups = p.dim / qkv_simd;
    const uint columns = p.q + p.k + p.v;
    const uint row0 = tile.x * RowTile;
    const uint rem = total_rows - row0;
    const uint row_count = FullTile ? RowTile : min(rem, RowTile);
    const ulong column = ulong(tile.y) * qkv_tile_columns + warp;
    const bool active_col = column < columns;
    device const uint *weight = active_col ? (weights + column * groups * 8) : nullptr;
    device const float *wscales = active_col ? (ws + column * groups) : nullptr;

    float sum[RowTile];
    #pragma unroll
    for (uint r = 0; r < RowTile; ++r) sum[r] = 0.f;

    for (uint g0 = 0; g0 < groups; g0 += qkv_simd) {
        const uint g = g0 + lane;
        const bool valid_g = g < groups;
        for (uint r = warp; r < row_count; r += qkv_tile_columns) {
            if (valid_g) sh_scales[r][lane] = act_scales[ulong(row0 + r) * groups + g];
        }
        for (uint idx = warp; idx < row_count * 8u; idx += qkv_tile_columns) {
            const uint r = idx >> 3u;
            const uint j = idx & 7u;
            if (valid_g) {
                sh_words[r][j][lane] = activation[(ulong(row0 + r) * 8u + j) * groups + g];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active_col && valid_g) {
            int dot[RowTile];
            #pragma unroll
            for (uint r = 0; r < RowTile; ++r) dot[r] = 0;
            #pragma unroll
            for (uint j = 0; j < 8u; ++j) {
                const uint w = weight[j * groups + g];
                #pragma unroll
                for (uint r = 0; r < RowTile; ++r) {
                    if (FullTile || r < row_count) {
                        dot[r] += qkv_dot4(sh_words[r][j][lane], w);
                    }
                }
            }
            const float ws_g = wscales[g];
            #pragma unroll
            for (uint r = 0; r < RowTile; ++r) {
                if (FullTile || r < row_count) {
                    sum[r] = fma(float(dot[r]), sh_scales[r][lane] * ws_g, sum[r]);
                }
            }
        }
        if (g0 + qkv_simd < groups) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active_col) {
        #pragma unroll
        for (uint r = 0; r < RowTile; ++r) {
            if (FullTile || r < row_count) {
                const float total = sum_simd(sum[r]);
                if (!lane) out[ulong(row0 + r) * columns + column] = total;
            }
        }
    }
}

#define DEFINE_PROJECT_TILED(NAME, ROW_TILE, FULL_TILE) \
kernel void NAME(device const uint *weights [[buffer(2)]], device const float *ws [[buffer(3)]], \
    device const uint *activation [[buffer(4)]], device const float *act_scales [[buffer(5)]], \
    device float *out [[buffer(6)]], constant QkvParams &p [[buffer(8)]], \
    constant uint &total_rows [[buffer(9)]], \
    uint2 tile [[threadgroup_position_in_grid]], uint2 local [[thread_position_in_threadgroup]]) { \
    threadgroup uint sh_words[ROW_TILE][8][qkv_simd]; \
    threadgroup float sh_scales[ROW_TILE][qkv_simd]; \
    qkv_project_tiled_impl<ROW_TILE, FULL_TILE>(weights, ws, activation, act_scales, out, p, \
        total_rows, tile, local.x, sh_words, sh_scales); \
}

DEFINE_PROJECT_TILED(qkv_project_r4_full, 4, true)
DEFINE_PROJECT_TILED(qkv_project_r4_tail, 4, false)
DEFINE_PROJECT_TILED(qkv_project_r8_full, 8, true)
DEFINE_PROJECT_TILED(qkv_project_r8_tail, 8, false)
#undef DEFINE_PROJECT_TILED
