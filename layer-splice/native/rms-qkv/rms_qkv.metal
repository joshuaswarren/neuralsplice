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
        for (uint j = 0; j < 8; ++j) {
            uint i = j * groups + g;
            dot += qkv_dot4(words[i], w[i]);
        }
        sum = fma(float(dot), scales[g] * ws[column * groups + g], sum);
    }
    sum = sum_simd(sum);
    if (!lane) out[row * columns + column] = sum;
}
