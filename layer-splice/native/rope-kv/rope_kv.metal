#include <metal_stdlib>
using namespace metal;
#include "kernel_layout.h"

struct Rotated { half low, high; };

inline Rotated rotate_pair(half x, half y, KvAngle w) {
    float a = float(x), b = float(y);
    return {half(fma(-b, w.sin, a * w.cos)), half(fma(a, w.sin, b * w.cos))};
}

kernel void rope_stage(device const half *k [[buffer(0)]], device const KvAngle *angles [[buffer(2)]],
    constant KvParams &p [[buffer(7)]], device half *scratch [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]], uint d [[thread_position_in_threadgroup]]) {
    ulong base = ulong(row) * p.dim;
    if (d < p.rotary / 2) {
        uint i = kv_pair_first(p, d), j = kv_pair_second(p, i);
        auto v = rotate_pair(k[base + i], k[base + j], angles[ulong(row / p.heads) * (p.rotary / 2) + d]);
        scratch[base + i] = v.low;
        scratch[base + j] = v.high;
    } else if (d >= p.rotary) {
        scratch[base + d] = k[base + d];
    }
}

inline void write_q8(float x, device KvQ8 *block, uint lane) {
    float amax = simd_max(abs(x));
    float scale = amax / 127.f;
    float inv = scale ? 1.f / scale : 0.f;
    float product = x * inv;
    float mag = abs(product), integral = floor(mag);
    if (lane == 0) block->scale = as_type<ushort>(half(scale));
    block->code[lane] = char(copysign(integral + float(mag - integral >= 0.5f), product));
}

inline void append_kv(float k, float v, ulong target, uint head, uint d, constant KvParams &p,
    device const KvScale *scales, device uchar *cache_k, device uchar *cache_v) {
    if (p.fp8) {
        const KvScale s = scales[head];
        ulong offset = target * p.dim + d;
        cache_k[offset] = uchar(kv_e4m3(as_type<uint>(k * s.k_inv)));
        cache_v[offset] = uchar(kv_e4m3(as_type<uint>(v * s.v_inv)));
    } else {
        ulong block = target * (p.dim / 32) + d / 32;
        write_q8(k, reinterpret_cast<device KvQ8 *>(cache_k) + block, d % 32);
        write_q8(v, reinterpret_cast<device KvQ8 *>(cache_v) + block, d % 32);
    }
}

kernel void rope_quant(device const half *v [[buffer(1)]], device const uint *slot [[buffer(3)]],
    device const KvScale *scales [[buffer(4)]], device uchar *cache_k [[buffer(5)]],
    device uchar *cache_v [[buffer(6)]], constant KvParams &p [[buffer(7)]],
    device const half *scratch [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]], uint d [[thread_position_in_threadgroup]]) {
    uint token = row / p.heads, head = row % p.heads;
    ulong i = ulong(row) * p.dim + d, target = ulong(slot[token]) * p.heads + head;
    append_kv(float(scratch[i]), float(v[i]), target, head, d, p, scales, cache_k, cache_v);
}

kernel void rope_fused(device const half *k [[buffer(0)]], device const half *v [[buffer(1)]],
    device const KvAngle *angles [[buffer(2)]], device const uint *slot [[buffer(3)]],
    device const KvScale *scales [[buffer(4)]], device uchar *cache_k [[buffer(5)]],
    device uchar *cache_v [[buffer(6)]], constant KvParams &p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]], uint d [[thread_position_in_threadgroup]]) {
    threadgroup half scratch[256];
    uint token = row / p.heads, head = row % p.heads;
    ulong base = ulong(row) * p.dim;
    if (d < p.rotary / 2) {
        uint i = kv_pair_first(p, d), j = kv_pair_second(p, i);
        auto kv = rotate_pair(k[base + i], k[base + j], angles[ulong(token) * (p.rotary / 2) + d]);
        scratch[i] = kv.low;
        scratch[j] = kv.high;
    } else if (d >= p.rotary) {
        scratch[d] = k[base + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    append_kv(float(scratch[d]), float(v[base + d]), ulong(slot[token]) * p.heads + head,
              head, d, p, scales, cache_k, cache_v);
}
