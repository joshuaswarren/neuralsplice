#include <metal_stdlib>
using namespace metal;

// Byte layouts follow GGML's block_q4_K, block_q6_K and block_mxfp4.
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
