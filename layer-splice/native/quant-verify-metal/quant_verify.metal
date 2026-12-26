#include <metal_stdlib>
using namespace metal;

// Byte layouts: ggml-org/llama.cpp@525dba5653262812d0a607e9ef1d81a9c74a2fee,
// ggml/src/{ggml-common.h,ggml-quants.c}: block_q4_K, block_q6_K, block_mxfp4.
// Projection contract: round each decoded weight to half, then use float32
// activation, FMA and a fixed SIMD reduction. No activation quantization.
struct Shape {
    uint rows, cols, batch;
};

enum Format : uint { Q4K, Q6K, MXFP4 };

template <uint F> constexpr uint block_elements() { return F == MXFP4 ? 32 : 256; }
template <uint F> constexpr uint block_bytes() { return F == Q4K ? 144 : (F == Q6K ? 210 : 17); }

static inline float read_half(const device uchar *p) {
    return float(as_type<half>(ushort(uint(p[0]) | uint(p[1]) << 8)));
}

constant char e2m1_twice[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
constant float e2m1_twice_f[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

template <uint F>
static inline half dequant(const device uchar *p, uint i) {
    if (F == Q4K) {
        const uint g = i / 32;
        const device uchar *s = p + 4;
        const uint scale = g < 4 ? s[g] & 63u : (s[g + 4] & 15u) | (uint(s[g - 4] >> 6) << 4);
        const uint minval = g < 4 ? s[g + 4] & 63u : (s[g + 4] >> 4) | (uint(s[g] >> 6) << 4);
        const uint pair = p[16 + (g / 2) * 32 + i % 32];
        const uint q = (pair >> (4 * (g % 2))) & 15u;
        return half((read_half(p) * float(scale)) * float(q) - read_half(p + 2) * float(minval));
    } else if (F == Q6K) {
        const uint h = i / 128, lane = i % 32, g = i / 32 % 4;
        const uint low = (p[h * 64 + (g % 2) * 32 + lane] >> (4 * (g / 2))) & 15u;
        const uint high = (p[128 + h * 32 + lane] >> (2 * g)) & 3u;
        const int q = int(low | high << 4) - 32;
        const auto scale = as_type<char>(p[192 + i / 16]);
        return half((read_half(p + 208) * float(scale)) * float(q));
    } else {
        const uint e = p[0], pair = p[1 + i % 16];
        const uint q = (pair >> (4 * (i / 16))) & 15u;
        // GGML stores the E2M1 decode values doubled and uses E8M0 / 2.
        const uint scale_bits = e < 2 ? 0x00200000u << e : (e - 1) << 23;
        return half(as_type<float>(scale_bits) * float(e2m1_twice[q]));
    }
}

template <uint F>
kernel void materialize(const device uchar *packed [[buffer(0)]],
                        device half *weights [[buffer(1)]],
                        constant Shape &s [[buffer(2)]],
                        uint2 ij [[thread_position_in_grid]]) {
    constexpr uint QK = block_elements<F>(), Bytes = block_bytes<F>();
    const ulong block = ulong(ij.y) * (s.cols / QK) + ij.x / QK;
    weights[ulong(ij.y) * s.cols + ij.x] = dequant<F>(packed + block * Bytes, ij.x % QK);
}

#define MATERIALIZE(F, NAME) \
    template [[host_name("expand_" #NAME)]] kernel void materialize<F>( \
        const device uchar *, device half *, constant Shape &, uint2);
MATERIALIZE(Q4K, q4k)
MATERIALIZE(Q6K, q6k)
MATERIALIZE(MXFP4, mxfp4)
#undef MATERIALIZE

template <uint W>
static inline void accumulate(thread float (&sum)[W], const device float *x,
                              uint col, constant Shape &s, float w) {
    #pragma unroll
    for (uint b = 0; b < W; ++b)
        if (b < s.batch) sum[b] = fma(w, x[ulong(b) * s.cols + col], sum[b]);
}

template <uint W>
static inline void store_dot(thread float (&sum)[W], device float *y,
                             uint row, uint lane, constant Shape &s) {
    #pragma unroll
    for (uint b = 0; b < W; ++b) {
        if (b < s.batch) {
            // Use the same tree in both arms, not an unspecified reduction.
            float v = sum[b];
            #pragma unroll
            for (uint delta = 16; delta > 0; delta >>= 1) v += simd_shuffle_xor(v, delta);
            if (lane == 0) y[ulong(b) * s.rows + row] = v;
        }
    }
}

template <uint W>
kernel void fp16_dot(const device half *weights [[buffer(0)]],
                   const device float *x [[buffer(1)]],
                   device float *y [[buffer(2)]],
                   constant Shape &s [[buffer(3)]],
                   uint group [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    const uint row = group * 4 + sg;
    if (row >= s.rows) return;
    const device half *w = weights + ulong(row) * s.cols;
    float sum[W] = {};
    for (uint col = lane; col < s.cols; col += 32) accumulate<W>(sum, x, col, s, float(w[col]));
    store_dot<W>(sum, y, row, lane, s);
}

#define FP16_DOT(W) \
    template [[host_name("fp16_dot_w" #W)]] kernel void fp16_dot<W>( \
        const device half *, const device float *, device float *, constant Shape &, uint, uint, uint);
FP16_DOT(1)
FP16_DOT(2)
FP16_DOT(4)
FP16_DOT(8)
#undef FP16_DOT

#define ALWAYS_INLINE __attribute__((always_inline)) inline

// Fixed-width vector register tiles eliminate thread-private stack allocas on W=2/4/8.
template <uint W> struct Vec;
template <> struct Vec<1> { float a; };
template <> struct Vec<2> { float2 a; };
template <> struct Vec<4> { float4 a; };
template <> struct Vec<8> { float4 a; float4 b; };

template <uint W> static ALWAYS_INLINE Vec<W> vec_zero();
template <> ALWAYS_INLINE Vec<1> vec_zero<1>() { return {0.0f}; }
template <> ALWAYS_INLINE Vec<2> vec_zero<2>() { return {float2(0.0f)}; }
template <> ALWAYS_INLINE Vec<4> vec_zero<4>() { return {float4(0.0f)}; }
template <> ALWAYS_INLINE Vec<8> vec_zero<8>() { return {float4(0.0f), float4(0.0f)}; }

template <uint W> static ALWAYS_INLINE Vec<W> vec_fma(float w, Vec<W> xv, Vec<W> acc);
template <> ALWAYS_INLINE Vec<1> vec_fma<1>(float w, Vec<1> xv, Vec<1> acc) { return {fma(w, xv.a, acc.a)}; }
template <> ALWAYS_INLINE Vec<2> vec_fma<2>(float w, Vec<2> xv, Vec<2> acc) { return {fma(w, xv.a, acc.a)}; }
template <> ALWAYS_INLINE Vec<4> vec_fma<4>(float w, Vec<4> xv, Vec<4> acc) { return {fma(w, xv.a, acc.a)}; }
template <> ALWAYS_INLINE Vec<8> vec_fma<8>(float w, Vec<8> xv, Vec<8> acc) {
    return {fma(w, xv.a, acc.a), fma(w, xv.b, acc.b)};
}

// Precomputed lane-offset activation pointers clamped to s.batch - 1 remove
// per-element batch branches and 64-bit stride multiplies from the inner loop.
template <uint W> struct XPtrs;
template <> struct XPtrs<1> {
    const device float *p0;
    ALWAYS_INLINE XPtrs(const device float *x, uint, uint, uint lane) : p0(x + lane) {}
    ALWAYS_INLINE Vec<1> load(uint col) const { return {p0[col]}; }
};
template <> struct XPtrs<2> {
    const device float *p0, *p1;
    ALWAYS_INLINE XPtrs(const device float *x, uint cols, uint batch, uint lane)
        : p0(x + lane), p1(x + ulong(min(1u, batch - 1u)) * cols + lane) {}
    ALWAYS_INLINE Vec<2> load(uint col) const { return {float2(p0[col], p1[col])}; }
};
template <> struct XPtrs<4> {
    const device float *p0, *p1, *p2, *p3;
    ALWAYS_INLINE XPtrs(const device float *x, uint cols, uint batch, uint lane) {
        const ulong c = ulong(cols);
        const uint last = batch - 1u;
        p0 = x + lane;
        p1 = x + ulong(min(1u, last)) * c + lane;
        p2 = x + ulong(min(2u, last)) * c + lane;
        p3 = x + ulong(min(3u, last)) * c + lane;
    }
    ALWAYS_INLINE Vec<4> load(uint col) const {
        return {float4(p0[col], p1[col], p2[col], p3[col])};
    }
};
template <> struct XPtrs<8> {
    const device float *p0, *p1, *p2, *p3, *p4, *p5, *p6, *p7;
    ALWAYS_INLINE XPtrs(const device float *x, uint cols, uint batch, uint lane) {
        const ulong c = ulong(cols);
        const uint last = batch - 1u;
        p0 = x + lane;
        p1 = x + ulong(min(1u, last)) * c + lane;
        p2 = x + ulong(min(2u, last)) * c + lane;
        p3 = x + ulong(min(3u, last)) * c + lane;
        p4 = x + ulong(min(4u, last)) * c + lane;
        p5 = x + ulong(min(5u, last)) * c + lane;
        p6 = x + ulong(min(6u, last)) * c + lane;
        p7 = x + ulong(min(7u, last)) * c + lane;
    }
    ALWAYS_INLINE Vec<8> load(uint col) const {
        return {float4(p0[col], p1[col], p2[col], p3[col]),
                float4(p4[col], p5[col], p6[col], p7[col])};
    }
};

static ALWAYS_INLINE float simd_xor_sum(float v) {
    #pragma unroll
    for (uint delta = 16; delta > 0; delta >>= 1) v += simd_shuffle_xor(v, delta);
    return v;
}

template <uint W>
static ALWAYS_INLINE void store_vec(Vec<W> acc, device float *y, uint row, uint lane, constant Shape &s);
template <>
ALWAYS_INLINE void store_vec<1>(Vec<1> acc, device float *y, uint row, uint lane, constant Shape &s) {
    if (row >= s.rows) return;
    const float v0 = simd_xor_sum(acc.a);
    if (lane == 0) y[row] = v0;
}
template <>
ALWAYS_INLINE void store_vec<2>(Vec<2> acc, device float *y, uint row, uint lane, constant Shape &s) {
    if (row >= s.rows) return;
    const float v0 = simd_xor_sum(acc.a.x);
    const float v1 = simd_xor_sum(acc.a.y);
    if (lane == 0) {
        y[row] = v0;
        if (1u < s.batch) y[ulong(s.rows) + row] = v1;
    }
}
template <>
ALWAYS_INLINE void store_vec<4>(Vec<4> acc, device float *y, uint row, uint lane, constant Shape &s) {
    if (row >= s.rows) return;
    const float v0 = simd_xor_sum(acc.a.x);
    const float v1 = simd_xor_sum(acc.a.y);
    const float v2 = simd_xor_sum(acc.a.z);
    const float v3 = simd_xor_sum(acc.a.w);
    if (lane == 0) {
        const ulong rows = ulong(s.rows);
        y[row] = v0;
        if (1u < s.batch) y[rows + row] = v1;
        if (2u < s.batch) y[2u * rows + row] = v2;
        if (3u < s.batch) y[3u * rows + row] = v3;
    }
}
template <>
ALWAYS_INLINE void store_vec<8>(Vec<8> acc, device float *y, uint row, uint lane, constant Shape &s) {
    if (row >= s.rows) return;
    const float v0 = simd_xor_sum(acc.a.x);
    const float v1 = simd_xor_sum(acc.a.y);
    const float v2 = simd_xor_sum(acc.a.z);
    const float v3 = simd_xor_sum(acc.a.w);
    const float v4 = simd_xor_sum(acc.b.x);
    const float v5 = simd_xor_sum(acc.b.y);
    const float v6 = simd_xor_sum(acc.b.z);
    const float v7 = simd_xor_sum(acc.b.w);
    if (lane == 0) {
        const ulong rows = ulong(s.rows);
        y[row] = v0;
        if (1u < s.batch) y[rows + row] = v1;
        if (2u < s.batch) y[2u * rows + row] = v2;
        if (3u < s.batch) y[3u * rows + row] = v3;
        if (4u < s.batch) y[4u * rows + row] = v4;
        if (5u < s.batch) y[5u * rows + row] = v5;
        if (6u < s.batch) y[6u * rows + row] = v6;
        if (7u < s.batch) y[7u * rows + row] = v7;
    }
}

template <uint G>
static ALWAYS_INLINE float q4k_w(uint4 hdr, float d, float dmin, uint q) {
    uint sc, mn;
    if (G < 4u) {
        constexpr uint sh = 8u * G;
        sc = (hdr.y >> sh) & 63u;
        mn = (hdr.z >> sh) & 63u;
    } else {
        constexpr uint sh = 8u * (G - 4u);
        const uint wb = (hdr.w >> sh) & 0xffu;
        const uint yb = (hdr.y >> sh) & 0xffu;
        const uint zb = (hdr.z >> sh) & 0xffu;
        sc = (wb & 15u) | ((yb >> 6) << 4);
        mn = (wb >> 4)  | ((zb >> 6) << 4);
    }
    return float(half((d * float(sc)) * float(q) - dmin * float(mn)));
}

static ALWAYS_INLINE float q4k_w_lo(uint4 hdr, float d, float dmin, uint g, uint q) {
    const uint sh = 8u * g;
    const uint sc = (hdr.y >> sh) & 63u;
    const uint mn = (hdr.z >> sh) & 63u;
    return float(half((d * float(sc)) * float(q) - dmin * float(mn)));
}

static ALWAYS_INLINE float q4k_w_hi(uint4 hdr, float d, float dmin, uint idx, uint q) {
    const uint sh = 8u * idx;
    const uint wb = (hdr.w >> sh) & 0xffu;
    const uint yb = (hdr.y >> sh) & 0xffu;
    const uint zb = (hdr.z >> sh) & 0xffu;
    const uint sc = (wb & 15u) | ((yb >> 6) << 4);
    const uint mn = (wb >> 4)  | ((zb >> 6) << 4);
    return float(half((d * float(sc)) * float(q) - dmin * float(mn)));
}

template <uint W>
static ALWAYS_INLINE Vec<W> q4k_full_row(const device uchar *p, uint lane,
                                         Vec<W> xv0, Vec<W> xv1, Vec<W> xv2, Vec<W> xv3,
                                         Vec<W> xv4, Vec<W> xv5, Vec<W> xv6, Vec<W> xv7,
                                         Vec<W> acc) {
    // block_q4_K is 144 bytes (9 * 16), so every block header is 16-byte aligned.
    const uint4 hdr = *reinterpret_cast<const device uint4 *>(p);
    const float d = float(as_type<half>(ushort(hdr.x & 0xffffu)));
    const float dm = float(as_type<half>(ushort(hdr.x >> 16)));
    const uint p0 = uint(p[16u + lane]);
    const uint p1 = uint(p[48u + lane]);
    const uint p2 = uint(p[80u + lane]);
    const uint p3 = uint(p[112u + lane]);
    acc = vec_fma<W>(q4k_w<0u>(hdr, d, dm, p0 & 15u), xv0, acc);
    acc = vec_fma<W>(q4k_w<1u>(hdr, d, dm, p0 >> 4),  xv1, acc);
    acc = vec_fma<W>(q4k_w<2u>(hdr, d, dm, p1 & 15u), xv2, acc);
    acc = vec_fma<W>(q4k_w<3u>(hdr, d, dm, p1 >> 4),  xv3, acc);
    acc = vec_fma<W>(q4k_w<4u>(hdr, d, dm, p2 & 15u), xv4, acc);
    acc = vec_fma<W>(q4k_w<5u>(hdr, d, dm, p2 >> 4),  xv5, acc);
    acc = vec_fma<W>(q4k_w<6u>(hdr, d, dm, p3 & 15u), xv6, acc);
    acc = vec_fma<W>(q4k_w<7u>(hdr, d, dm, p3 >> 4),  xv7, acc);
    return acc;
}

template <uint W>
static ALWAYS_INLINE Vec<W> q4k_half_row_lo(const device uchar *p, uint lane,
                                            Vec<W> xv0, Vec<W> xv1, Vec<W> xv2, Vec<W> xv3,
                                            Vec<W> acc) {
    const uint4 hdr = *reinterpret_cast<const device uint4 *>(p);
    const float d = float(as_type<half>(ushort(hdr.x & 0xffffu)));
    const float dm = float(as_type<half>(ushort(hdr.x >> 16)));
    const uint pair0 = uint(p[16u + lane]);
    const uint pair1 = uint(p[48u + lane]);
    acc = vec_fma<W>(q4k_w<0u>(hdr, d, dm, pair0 & 15u), xv0, acc);
    acc = vec_fma<W>(q4k_w<1u>(hdr, d, dm, pair0 >> 4),  xv1, acc);
    acc = vec_fma<W>(q4k_w<2u>(hdr, d, dm, pair1 & 15u), xv2, acc);
    acc = vec_fma<W>(q4k_w<3u>(hdr, d, dm, pair1 >> 4),  xv3, acc);
    return acc;
}

template <uint W>
static ALWAYS_INLINE Vec<W> q4k_half_row_hi(const device uchar *p, uint lane,
                                            Vec<W> xv4, Vec<W> xv5, Vec<W> xv6, Vec<W> xv7,
                                            Vec<W> acc) {
    const uint4 hdr = *reinterpret_cast<const device uint4 *>(p);
    const float d = float(as_type<half>(ushort(hdr.x & 0xffffu)));
    const float dm = float(as_type<half>(ushort(hdr.x >> 16)));
    const uint pair2 = uint(p[80u + lane]);
    const uint pair3 = uint(p[112u + lane]);
    acc = vec_fma<W>(q4k_w<4u>(hdr, d, dm, pair2 & 15u), xv4, acc);
    acc = vec_fma<W>(q4k_w<5u>(hdr, d, dm, pair2 >> 4),  xv5, acc);
    acc = vec_fma<W>(q4k_w<6u>(hdr, d, dm, pair3 & 15u), xv6, acc);
    acc = vec_fma<W>(q4k_w<7u>(hdr, d, dm, pair3 >> 4),  xv7, acc);
    return acc;
}

template <uint W>
static ALWAYS_INLINE Vec<W> q6k_half_row(const device uchar *p, float d, uint h, uint lane,
                                         Vec<W> xv0, Vec<W> xv1, Vec<W> xv2, Vec<W> xv3,
                                         Vec<W> acc) {
    const uint ql0 = uint(p[h * 64u + lane]);
    const uint ql1 = uint(p[h * 64u + 32u + lane]);
    const uint qh  = uint(p[128u + h * 32u + lane]);
    const uint sc_off = 192u + h * 8u + (lane >> 4);
    const float sc0 = float(as_type<char>(p[sc_off + 0u]));
    const float sc1 = float(as_type<char>(p[sc_off + 2u]));
    const float sc2 = float(as_type<char>(p[sc_off + 4u]));
    const float sc3 = float(as_type<char>(p[sc_off + 6u]));

    const int q0 = int((ql0 & 15u) | ((qh & 3u) << 4)) - 32;
    const int q1 = int((ql1 & 15u) | (((qh >> 2) & 3u) << 4)) - 32;
    const int q2 = int((ql0 >> 4)  | (((qh >> 4) & 3u) << 4)) - 32;
    const int q3 = int((ql1 >> 4)  | ((qh >> 6) << 4)) - 32;

    acc = vec_fma<W>(float(half((d * sc0) * float(q0))), xv0, acc);
    acc = vec_fma<W>(float(half((d * sc1) * float(q1))), xv1, acc);
    acc = vec_fma<W>(float(half((d * sc2) * float(q2))), xv2, acc);
    acc = vec_fma<W>(float(half((d * sc3) * float(q3))), xv3, acc);
    return acc;
}

static ALWAYS_INLINE float mxfp4_w(const device uchar *p, uint lane_mod16, uint nib_shift) {
    const uint e = uint(p[0]);
    const uint pair = uint(p[1u + lane_mod16]);
    const uint q = (pair >> nib_shift) & 15u;
    const uint scale_bits = (e < 2u) ? (0x00200000u << e) : ((e - 1u) << 23);
    return float(half(as_type<float>(scale_bits) * e2m1_twice_f[q]));
}

// One wave per two output channels. Each lane shares loaded FP32 activations
// across both channels, hoists block headers and packed bytes to avoid redundant
// loads, and keeps all accumulators in vector registers (zero private allocas).
// Half rounding, FMA order, and XOR reduction match the materialized reference bit for bit.
template <uint F, uint W>
kernel void fused_dot(const device uchar *packed [[buffer(0)]],
                      const device float *x [[buffer(1)]],
                      device float *y [[buffer(2)]],
                      constant Shape &s [[buffer(3)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (group * 4u + sg) * 2u;
    if (row0 >= s.rows) return;

    constexpr uint QK = block_elements<F>(), Bytes = block_bytes<F>();
    const uint blocks = s.cols / QK;
    const ulong row_bytes = ulong(blocks) * Bytes;
    const XPtrs<W> xp(x, s.cols, s.batch, lane);

    const device uchar *wp0 = packed + ulong(row0) * row_bytes;
    const device uchar *wp1 = packed + ulong(min(row0 + 1u, s.rows - 1u)) * row_bytes;
    Vec<W> s0 = vec_zero<W>();
    Vec<W> s1 = vec_zero<W>();

    if (F == Q4K) {
        for (uint block = 0; block < blocks; ++block) {
            const ulong off = ulong(block) * 144u;
            const uint col_base = block * 256u;
            const device uchar *p0 = wp0 + off;
            const device uchar *p1 = wp1 + off;
            if (W == 1u) {
                const Vec<W> xv0 = xp.load(col_base + 0u);
                const Vec<W> xv1 = xp.load(col_base + 32u);
                const Vec<W> xv2 = xp.load(col_base + 64u);
                const Vec<W> xv3 = xp.load(col_base + 96u);
                const Vec<W> xv4 = xp.load(col_base + 128u);
                const Vec<W> xv5 = xp.load(col_base + 160u);
                const Vec<W> xv6 = xp.load(col_base + 192u);
                const Vec<W> xv7 = xp.load(col_base + 224u);
                s0 = q4k_full_row<W>(p0, lane, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, s0);
                s1 = q4k_full_row<W>(p1, lane, xv0, xv1, xv2, xv3, xv4, xv5, xv6, xv7, s1);
            } else if (W <= 4u) {
                const Vec<W> xv0 = xp.load(col_base + 0u);
                const Vec<W> xv1 = xp.load(col_base + 32u);
                const Vec<W> xv2 = xp.load(col_base + 64u);
                const Vec<W> xv3 = xp.load(col_base + 96u);
                s0 = q4k_half_row_lo<W>(p0, lane, xv0, xv1, xv2, xv3, s0);
                s1 = q4k_half_row_lo<W>(p1, lane, xv0, xv1, xv2, xv3, s1);

                const Vec<W> xv4 = xp.load(col_base + 128u);
                const Vec<W> xv5 = xp.load(col_base + 160u);
                const Vec<W> xv6 = xp.load(col_base + 192u);
                const Vec<W> xv7 = xp.load(col_base + 224u);
                s0 = q4k_half_row_hi<W>(p0, lane, xv4, xv5, xv6, xv7, s0);
                s1 = q4k_half_row_hi<W>(p1, lane, xv4, xv5, xv6, xv7, s1);
            } else {
                const uint4 h0 = *reinterpret_cast<const device uint4 *>(p0);
                const float d0 = float(as_type<half>(ushort(h0.x & 0xffffu)));
                const float dm0 = float(as_type<half>(ushort(h0.x >> 16)));
                const uint4 h1 = *reinterpret_cast<const device uint4 *>(p1);
                const float d1 = float(as_type<half>(ushort(h1.x & 0xffffu)));
                const float dm1 = float(as_type<half>(ushort(h1.x >> 16)));
                // Rolled 2-phase (groups 0..3 then 4..7) avoids live-x register spilling at W=8.
                #pragma clang loop unroll(disable)
                for (uint k = 0; k < 2u; ++k) {
                    const uint g0 = 2u * k;
                    const uint g1 = g0 + 1u;
                    const uint q_off = 16u + k * 32u + lane;
                    const uint pair0 = uint(p0[q_off]);
                    const uint pair1 = uint(p1[q_off]);
                    {
                        const Vec<W> xv = xp.load(col_base + g0 * 32u);
                        s0 = vec_fma<W>(q4k_w_lo(h0, d0, dm0, g0, pair0 & 15u), xv, s0);
                        s1 = vec_fma<W>(q4k_w_lo(h1, d1, dm1, g0, pair1 & 15u), xv, s1);
                    }
                    {
                        const Vec<W> xv = xp.load(col_base + g1 * 32u);
                        s0 = vec_fma<W>(q4k_w_lo(h0, d0, dm0, g1, pair0 >> 4), xv, s0);
                        s1 = vec_fma<W>(q4k_w_lo(h1, d1, dm1, g1, pair1 >> 4), xv, s1);
                    }
                }
                #pragma clang loop unroll(disable)
                for (uint k = 0; k < 2u; ++k) {
                    const uint idx0 = 2u * k;
                    const uint idx1 = idx0 + 1u;
                    const uint q_off = 80u + k * 32u + lane;
                    const uint pair0 = uint(p0[q_off]);
                    const uint pair1 = uint(p1[q_off]);
                    {
                        const Vec<W> xv = xp.load(col_base + (4u + idx0) * 32u);
                        s0 = vec_fma<W>(q4k_w_hi(h0, d0, dm0, idx0, pair0 & 15u), xv, s0);
                        s1 = vec_fma<W>(q4k_w_hi(h1, d1, dm1, idx0, pair1 & 15u), xv, s1);
                    }
                    {
                        const Vec<W> xv = xp.load(col_base + (4u + idx1) * 32u);
                        s0 = vec_fma<W>(q4k_w_hi(h0, d0, dm0, idx1, pair0 >> 4), xv, s0);
                        s1 = vec_fma<W>(q4k_w_hi(h1, d1, dm1, idx1, pair1 >> 4), xv, s1);
                    }
                }
            }
        }
    } else if (F == Q6K) {
        const uint lane_hi = lane >> 4;
        for (uint block = 0; block < blocks; ++block) {
            const ulong off = ulong(block) * 210u;
            const uint col_base = block * 256u;
            const device uchar *p0 = wp0 + off;
            const device uchar *p1 = wp1 + off;
            // block_q6_K is 210 bytes (105 * 2), so p + 208 is 2-byte aligned for half.
            const float d0 = float(*reinterpret_cast<const device half *>(p0 + 208));
            const float d1 = float(*reinterpret_cast<const device half *>(p1 + 208));
            if (W <= 4u) {
                #pragma unroll
                for (uint h = 0; h < 2u; ++h) {
                    const uint hc = col_base + h * 128u;
                    const Vec<W> xv0 = xp.load(hc + 0u);
                    const Vec<W> xv1 = xp.load(hc + 32u);
                    const Vec<W> xv2 = xp.load(hc + 64u);
                    const Vec<W> xv3 = xp.load(hc + 96u);
                    s0 = q6k_half_row<W>(p0, d0, h, lane, xv0, xv1, xv2, xv3, s0);
                    s1 = q6k_half_row<W>(p1, d1, h, lane, xv0, xv1, xv2, xv3, s1);
                }
            } else {
                #pragma clang loop unroll(disable)
                for (uint h = 0; h < 2u; ++h) {
                    const uint hc = col_base + h * 128u;
                    const uint sc_base = 192u + h * 8u + lane_hi;
                    const uint ql0_0 = uint(p0[h * 64u + lane]);
                    const uint ql1_0 = uint(p0[h * 64u + 32u + lane]);
                    const uint qh_0  = uint(p0[128u + h * 32u + lane]);
                    const uint ql0_1 = uint(p1[h * 64u + lane]);
                    const uint ql1_1 = uint(p1[h * 64u + 32u + lane]);
                    const uint qh_1  = uint(p1[128u + h * 32u + lane]);
                    #pragma clang loop unroll(disable)
                    for (uint g = 0; g < 4u; ++g) {
                        const Vec<W> xv = xp.load(hc + g * 32u);
                        const uint ql_sh = (g >> 1) * 4u;
                        const uint qh_sh = g * 2u;
                        const uint sc_o = sc_base + g * 2u;
                        const uint qlb0 = (g & 1u) ? ql1_0 : ql0_0;
                        const int q0 = int(((qlb0 >> ql_sh) & 15u) | (((qh_0 >> qh_sh) & 3u) << 4)) - 32;
                        s0 = vec_fma<W>(float(half((d0 * float(as_type<char>(p0[sc_o]))) * float(q0))), xv, s0);
                        const uint qlb1 = (g & 1u) ? ql1_1 : ql0_1;
                        const int q1 = int(((qlb1 >> ql_sh) & 15u) | (((qh_1 >> qh_sh) & 3u) << 4)) - 32;
                        s1 = vec_fma<W>(float(half((d1 * float(as_type<char>(p1[sc_o]))) * float(q1))), xv, s1);
                    }
                }
            }
        }
    } else {
        const uint lane_mod16 = lane & 15u;
        const uint nib_shift = (lane >> 4) * 4u;
        uint block = 0;
        if (W <= 4u) {
            for (; block + 4u <= blocks; block += 4u) {
                const uint col_base = block * 32u;
                const Vec<W> xv0 = xp.load(col_base + 0u);
                const Vec<W> xv1 = xp.load(col_base + 32u);
                const Vec<W> xv2 = xp.load(col_base + 64u);
                const Vec<W> xv3 = xp.load(col_base + 96u);
                const device uchar *p0 = wp0 + ulong(block) * 17u;
                s0 = vec_fma<W>(mxfp4_w(p0 +  0u, lane_mod16, nib_shift), xv0, s0);
                s0 = vec_fma<W>(mxfp4_w(p0 + 17u, lane_mod16, nib_shift), xv1, s0);
                s0 = vec_fma<W>(mxfp4_w(p0 + 34u, lane_mod16, nib_shift), xv2, s0);
                s0 = vec_fma<W>(mxfp4_w(p0 + 51u, lane_mod16, nib_shift), xv3, s0);
                const device uchar *p1 = wp1 + ulong(block) * 17u;
                s1 = vec_fma<W>(mxfp4_w(p1 +  0u, lane_mod16, nib_shift), xv0, s1);
                s1 = vec_fma<W>(mxfp4_w(p1 + 17u, lane_mod16, nib_shift), xv1, s1);
                s1 = vec_fma<W>(mxfp4_w(p1 + 34u, lane_mod16, nib_shift), xv2, s1);
                s1 = vec_fma<W>(mxfp4_w(p1 + 51u, lane_mod16, nib_shift), xv3, s1);
            }
        } else {
            #pragma clang loop unroll(disable)
            for (; block + 2u <= blocks; block += 2u) {
                const ulong off = ulong(block) * 17u;
                const uint col_base = block * 32u;
                {
                    const Vec<W> xv = xp.load(col_base);
                    const float w0 = mxfp4_w(wp0 + off, lane_mod16, nib_shift);
                    const float w1 = mxfp4_w(wp1 + off, lane_mod16, nib_shift);
                    s0 = vec_fma<W>(w0, xv, s0);
                    s1 = vec_fma<W>(w1, xv, s1);
                }
                {
                    const Vec<W> xv = xp.load(col_base + 32u);
                    const float w0 = mxfp4_w(wp0 + off + 17u, lane_mod16, nib_shift);
                    const float w1 = mxfp4_w(wp1 + off + 17u, lane_mod16, nib_shift);
                    s0 = vec_fma<W>(w0, xv, s0);
                    s1 = vec_fma<W>(w1, xv, s1);
                }
            }
        }
        for (; block < blocks; ++block) {
            const ulong off = ulong(block) * 17u;
            const Vec<W> xv = xp.load(block * 32u);
            s0 = vec_fma<W>(mxfp4_w(wp0 + off, lane_mod16, nib_shift), xv, s0);
            s1 = vec_fma<W>(mxfp4_w(wp1 + off, lane_mod16, nib_shift), xv, s1);
        }
    }

    store_vec<W>(s0, y, row0, lane, s);
    store_vec<W>(s1, y, row0 + 1u, lane, s);
}

#undef ALWAYS_INLINE

#define FUSED(F, NAME, W) \
    template [[host_name("fused_" #NAME "_w" #W)]] kernel void fused_dot<F, W>( \
        const device uchar *, const device float *, device float *, constant Shape &, uint, uint, uint);
#define FUSED_WIDTHS(F, NAME) FUSED(F, NAME, 1) FUSED(F, NAME, 2) FUSED(F, NAME, 4) FUSED(F, NAME, 8)
FUSED_WIDTHS(Q4K, q4k)
FUSED_WIDTHS(Q6K, q6k)
FUSED_WIDTHS(MXFP4, mxfp4)
#undef FUSED_WIDTHS
#undef FUSED
