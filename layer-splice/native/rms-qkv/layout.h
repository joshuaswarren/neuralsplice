#ifndef LS_RMS_QKV_LAYOUT_H
#define LS_RMS_QKV_LAYOUT_H

#ifdef __METAL_VERSION__
using QkvWord = uint;
#define QKV_FN inline
#define QKV_CONST constant
#else
#include <cstdint>
using QkvWord = std::uint32_t;
#define QKV_CONST constexpr
#ifdef __CUDACC__
#define QKV_FN __host__ __device__ inline
#else
#define QKV_FN inline
#endif
#endif

// [row, dim] residual, [dim] gamma. [row, Q | K | V] output.
// Activations and weights use 32-value blocks packed low byte first into eight
// words, laid out [row or column, word-within-block, block]. Consecutive SIMD
// lanes read consecutive words for the same word index.
struct QkvParams {
    QkvWord dim, q, k, v;
    float eps;
};
static_assert(sizeof(QkvParams) == 20, "QKV Metal/CUDA ABI mismatch");

QKV_CONST QkvWord qkv_max_dim = 8192;
QKV_CONST QkvWord qkv_threads = 256;
QKV_CONST QkvWord qkv_simd = 32;
QKV_CONST QkvWord qkv_tile_columns = qkv_threads / qkv_simd;

QKV_FN QkvWord qkv_pack(QkvWord a, QkvWord b, QkvWord c, QkvWord d) {
    return (a & 255u) | ((b & 255u) << 8) | ((c & 255u) << 16) | ((d & 255u) << 24);
}

QKV_FN int qkv_signed_byte(QkvWord x, unsigned i) {
    return int(((x >> (8 * i)) & 255u) ^ 128u) - 128;
}

QKV_FN int qkv_dot4(QkvWord a, QkvWord b) {
#ifdef __METAL_VERSION__
    // Signed char4 * char4 fits in int16 ([-16256, 16384]) without overflow;
    // widening each lane to int32 matches qkv_signed_byte() bit-for-bit.
    const short4 prod = short4(as_type<char4>(a)) * short4(as_type<char4>(b));
    return int(prod.x) + int(prod.y) + int(prod.z) + int(prod.w);
#else
    return qkv_signed_byte(a, 0) * qkv_signed_byte(b, 0) + qkv_signed_byte(a, 1) * qkv_signed_byte(b, 1) +
           qkv_signed_byte(a, 2) * qkv_signed_byte(b, 2) + qkv_signed_byte(a, 3) * qkv_signed_byte(b, 3);
#endif
}

#undef QKV_FN
#undef QKV_CONST
#endif
