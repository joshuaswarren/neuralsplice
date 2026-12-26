#ifndef LS_ROPE_KV_KERNEL_LAYOUT_H
#define LS_ROPE_KV_KERNEL_LAYOUT_H

// Shared by the C++ host, CUDA device, and Metal shader. All indexing uses
// token-major / head-minor dense rows. Only K is rotated.
#ifdef __METAL_VERSION__
using KvU32 = uint;
using KvU16 = ushort;
using KvI8 = char;
#define KV_FN inline
#else
#include <cstdint>
using KvU32 = std::uint32_t;
using KvU16 = std::uint16_t;
using KvI8 = std::int8_t;
#ifdef __CUDACC__
#define KV_FN __host__ __device__ inline
#else
#define KV_FN inline
#endif
#endif

struct KvParams {
    KvU32 heads, dim, rotary, split_half;
    KvU32 fp8; // 0: packed Q8_0. 1: FP8 E4M3FN with out-of-band per-head scales.
};
struct KvAngle { float cos, sin; };
struct KvScale { float k_inv, v_inv; }; // FP32 multipliers; scaled result is rounded to FP8
struct KvQ8 { KvU16 scale; KvI8 code[32]; };
static_assert(sizeof(KvParams) == 20 && sizeof(KvQ8) == 34, "KV layout ABI mismatch");

KV_FN KvU32 kv_pair_first(KvParams p, KvU32 pair) { return p.split_half ? pair : 2 * pair; }
KV_FN KvU32 kv_pair_second(KvParams p, KvU32 first) { return first + (p.split_half ? p.rotary / 2 : 1); }

// E4M3FN round-to-nearest-even, including subnormals, with saturating finite
// extrema. Input is already scaled and supplied as its binary32 bits.
KV_FN KvU32 kv_e4m3(KvU32 bits) {
    KvU32 sign = (bits >> 24) & 128u, mag = bits & 0x7fffffffu;
    if (mag >= 0x43e00000u) return sign | (mag > 0x7f800000u ? 127u : 126u);
    KvU32 exp = mag >> 23;
    if (exp < 117u) return sign;
    KvU32 shift = exp < 121u ? 141u - exp : 20u;
    KvU32 sig = exp < 121u ? (mag & 0x7fffffu) | 0x800000u : mag;
    KvU32 code = sig >> shift;
    KvU32 rem = sig & ((1u << shift) - 1u), midpoint = 1u << (shift - 1u);
    code += rem > midpoint || (rem == midpoint && (code & 1u));
    if (exp >= 121u) code -= 120u * 8u;
    return sign | code;
}

#undef KV_FN
#endif
