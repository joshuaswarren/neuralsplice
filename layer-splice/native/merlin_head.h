// Merlin 2-stage Cauchy-Schwarz exact greedy lm_head pruning.
//
// Reference: existential-birds/merlin (Workbook #11 in the 3090 plan) —
// "256/256 exact greedy parity vs the FP32 oracle", "350 -> 30 MB".
//
// The lm_head GEMV reads every one of V row weights per token (~350 MB for
// Qwen3.5-4B Q5_K, ~9.4% of decode time on RTX 3090). This module replaces
// it with a rank-r sketch plus an exact survivor pass:
//
//   Index (built once):  Q is a d x r matrix with orthonormal columns
//     spanning the dominant right-singular subspace of W (randomized or
//     exact SVD at load). For every row store proj_v = w_v * Q (V*r floats
//     — ~32 MB at V=248320, r=32) and the residual norm
//     ||w_v - proj_v * Q^T||, which for orthonormal Q equals
//     sqrt(||w_v||^2 - ||proj_v||^2).
//
//   Stage 1 (screen):  approx_v = <proj_v, h*Q> — an r-length dot per row,
//     touching only the V*r sketch (~30 MB) instead of V*d weights.
//     Cauchy-Schwarz on the residual gives the rigorous bound
//         UB_v = approx_v + ||resid_v|| * ||h_perp|| * pad
//     where h_perp = h - Q*(Q^T h) is the component of h outside col(Q).
//     Evaluating the best Stage-1 seed via fdot() yields an exact lower bound
//     on the global maximum; a SIMD pass then keeps only rows with UB_v >= best,
//     avoiding a full-vocab bucket scatter when only a handful of rows survive.
//
//   Stage 2 (exact):   fdot() runs ONLY for surviving rows — the ~10-50
//     rows that can still win — reading ~30 MB + survivors instead of
//     ~350 MB per step.
//
// Correctness contract: argmax matches brute force when the sketch basis is
// orthonormal and the padded bounds cover the reference kernel's scores.
// fdot() must be deterministic and reproduce the engine's per-row arithmetic
// bit-for-bit (e.g. the same quantized dot kernel). Ties resolve to the lowest
// row index, matching argmax_f32. temperature > 0 callers bypass this path.
//
// Pruning power depends on spectral decay: low-rank-plus-noise weights
// prune to tens of rows; isotropic full-rank weights degrade gracefully
// to near-full evaluation (still correct, just not faster).
#pragma once

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__SSE2__)
#define MERLIN_X86_SSE2 1
#include <emmintrin.h>
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#define MERLIN_X86_AVX2_DISPATCH 1
#include <immintrin.h>
#elif defined(__AVX2__) && defined(__FMA__)
#define MERLIN_X86_AVX2_STATIC 1
#include <immintrin.h>
#endif
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#define MERLIN_ARM_NEON 1
#include <arm_neon.h>
#endif

struct MerlinHead {
    int32_t  d = 0;
    int32_t  r = 0;   // sketch rank
    uint32_t V = 0;
    // V*r row-major: w_v . Q. After editing or replacing this vector on an
    // existing index, call invalidate_proj_norms() before the next query.
    std::vector<float>  proj;
    std::vector<float>  q;         // d*r row-major sketch basis (columns orthonormal)
    std::vector<double> res_norm;  // ||w_v - proj_v Q^T|| per row
    // Per-query scratch (single-threaded worker): UB per row, rows grouped
    // into UB buckets, bucket offsets. Sized at build, reused per token.
    std::vector<double>   ub;
    std::vector<uint32_t> rows;
    std::vector<uint32_t> start;
    // Internal acceleration metadata & reused per-query scratch (lazily synced
    // if the caller populated proj/res_norm directly, e.g. merlin_build::read_index).
    std::vector<float>    proj_norm_f; // upper-rounded, floored ||proj_v||_2 for error slack
    std::vector<float>    ub_f;        // upper-rounded fp32 UB per row for SIMD filtering
    std::vector<double>   hq_buf;      // reused length-r scratch
    std::vector<float>    hq_f_buf;    // reused length-r fp32 scratch
    std::vector<uint32_t> cand_buf;    // reused survivor indices
    std::vector<uint32_t> pos_buf;     // reused 4096-entry bucket cursor scratch
    int32_t               proj_norm_r = 0;

    // res_norm is read afresh each query and does not need invalidation.
    void invalidate_proj_norms() { proj_norm_r = 0; }
};

namespace merlin_detail {

inline bool has_avx2_fma() {
#if defined(__AVX2__) && defined(__FMA__)
    return true;
#elif defined(MERLIN_X86_AVX2_DISPATCH)
    static const bool supported =
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return supported;
#else
    return false;
#endif
}

// Convert double -> float rounding strictly upward (never below x).
inline float ceil_f32(double x) {
    if (std::isnan(x)) return HUGE_VALF;
    if (x >= (double) FLT_MAX) return HUGE_VALF;
    if (x <= -(double) FLT_MAX) return -FLT_MAX;
    float f = (float) x;
    if ((double) f < x) f = std::nextafter(f, HUGE_VALF);
    return f;
}

// Convert double -> float rounding strictly downward (never above x).
inline float floor_f32(double x) {
    if (std::isnan(x)) return -HUGE_VALF;
    if (x <= -(double) FLT_MAX) return -HUGE_VALF;
    if (x >= (double) FLT_MAX) return FLT_MAX;
    float f = (float) x;
    if ((double) f > x) f = std::nextafter(f, -HUGE_VALF);
    return f;
}

// Floor the norm at the norm of r minimum-normal floats, so relative
// norm-based padding also covers absolute error when projection casts underflow.
inline float proj_norm_floor(int32_t r) {
    return ceil_f32(std::sqrt((double) r) * FLT_MIN);
}

// Roundoff budget for the squared-norm reductions and r projection dots.
inline double residual_roundoff(int32_t d, int32_t r) {
    return (4.0 * d * r + 2.0 * (d + (double) r) + 8.0) * DBL_EPSILON;
}

inline double residual_upper(double full_sq, double proj_sq, double roundoff) {
    return std::sqrt(std::max(0.0, full_sq - proj_sq) + full_sq * roundoff);
}

inline double exact_row_ub(const float * p, int32_t r, const double * hq,
                           double res_norm_v, double hperp, double slack,
                           double projection_error) {
    double approx = 0.0;
    for (int32_t j = 0; j < r; j++) approx += (double) p[j] * hq[j];
    const double rb = res_norm_v * hperp;
    return approx + rb + (std::fabs(approx) + rb) * slack + projection_error;
}

#if defined(MERLIN_X86_AVX2_DISPATCH) || defined(MERLIN_X86_AVX2_STATIC)
#if defined(MERLIN_X86_AVX2_DISPATCH)
#define MERLIN_AVX2_ATTR __attribute__((target("avx2,fma")))
#else
#define MERLIN_AVX2_ATTR
#endif

MERLIN_AVX2_ATTR inline double hsum256_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    return _mm_cvtsd_f64(_mm_add_sd(s, _mm_unpackhi_pd(s, s)));
}

// Horizontal sum of four __m256 accumulators into one __m128 [sum(a0), sum(a1), sum(a2), sum(a3)].
MERLIN_AVX2_ATTR inline __m128 hsum4_256_ps(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
    __m256 u0 = _mm256_unpacklo_ps(a0, a1); // [a00 a10 a01 a11 | a04 a14 a05 a15]
    __m256 u1 = _mm256_unpackhi_ps(a0, a1); // [a02 a12 a03 a13 | a06 a16 a07 a17]
    __m256 u2 = _mm256_unpacklo_ps(a2, a3); // [a20 a30 a21 a31 | a24 a34 a25 a35]
    __m256 u3 = _mm256_unpackhi_ps(a2, a3); // [a22 a32 a23 a33 | a26 a36 a27 a37]
    __m256 s01 = _mm256_add_ps(u0, u1);
    __m256 s23 = _mm256_add_ps(u2, u3);
    __m256 t0 = _mm256_shuffle_ps(s01, s23, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 t1 = _mm256_shuffle_ps(s01, s23, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 sum8 = _mm256_add_ps(t0, t1);
    return _mm_add_ps(_mm256_castps256_ps128(sum8), _mm256_extractf128_ps(sum8, 1));
}

// Compute w2 = ||w||^2 and acc[0..r-1] = <w, Q_j> in fp64, reading w once per 4-column tile.
MERLIN_AVX2_ATTR inline double project_vec_avx2(const float * w, const float * Q,
                                                int32_t d, int32_t r, double * acc) {
    double w2 = 0.0;
    int32_t j = 0;
    // First 4-column tile fused with ||w||^2 so w is read once.
    if (r >= 4) {
        const float * q0 = Q + (size_t) 0 * d;
        const float * q1 = Q + (size_t) 1 * d;
        const float * q2 = Q + (size_t) 2 * d;
        const float * q3 = Q + (size_t) 3 * d;
        __m256d vw2 = _mm256_setzero_pd();
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
        int32_t i = 0;
        for (; i + 4 <= d; i += 4) {
            __m256d vw = _mm256_cvtps_pd(_mm_loadu_ps(w + i));
            vw2 = _mm256_fmadd_pd(vw, vw, vw2);
            a0 = _mm256_fmadd_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(q0 + i)), a0);
            a1 = _mm256_fmadd_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(q1 + i)), a1);
            a2 = _mm256_fmadd_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(q2 + i)), a2);
            a3 = _mm256_fmadd_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(q3 + i)), a3);
        }
        w2 = hsum256_pd(vw2);
        double s0 = hsum256_pd(a0), s1 = hsum256_pd(a1);
        double s2 = hsum256_pd(a2), s3 = hsum256_pd(a3);
        for (; i < d; i++) {
            const double wi = (double) w[i];
            w2 += wi * wi;
            s0 += wi * (double) q0[i]; s1 += wi * (double) q1[i];
            s2 += wi * (double) q2[i]; s3 += wi * (double) q3[i];
        }
        acc[0] = s0; acc[1] = s1; acc[2] = s2; acc[3] = s3;
        j = 4;
    } else {
        __m256d vw2 = _mm256_setzero_pd();
        int32_t i = 0;
        for (; i + 4 <= d; i += 4) {
            __m256d vw = _mm256_cvtps_pd(_mm_loadu_ps(w + i));
            vw2 = _mm256_fmadd_pd(vw, vw, vw2);
        }
        w2 = hsum256_pd(vw2);
        for (; i < d; i++) w2 += (double) w[i] * (double) w[i];
    }
    for (; j + 8 <= r; j += 8) {
        const float * q0 = Q + (size_t) (j + 0) * d;
        const float * q1 = Q + (size_t) (j + 1) * d;
        const float * q2 = Q + (size_t) (j + 2) * d;
        const float * q3 = Q + (size_t) (j + 3) * d;
        const float * q4 = Q + (size_t) (j + 4) * d;
        const float * q5 = Q + (size_t) (j + 5) * d;
        const float * q6 = Q + (size_t) (j + 6) * d;
        const float * q7 = Q + (size_t) (j + 7) * d;
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
        __m256d a4 = _mm256_setzero_pd(), a5 = _mm256_setzero_pd();
        __m256d a6 = _mm256_setzero_pd(), a7 = _mm256_setzero_pd();
        int32_t i = 0;
        for (; i + 4 <= d; i += 4) {
            __m256d vw = _mm256_cvtps_pd(_mm_loadu_ps(w + i));
            a0 = _mm256_fmadd_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(q0 + i)), a0);
            a1 = _mm256_fmadd_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(q1 + i)), a1);
            a2 = _mm256_fmadd_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(q2 + i)), a2);
            a3 = _mm256_fmadd_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(q3 + i)), a3);
            a4 = _mm256_fmadd_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(q4 + i)), a4);
            a5 = _mm256_fmadd_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(q5 + i)), a5);
            a6 = _mm256_fmadd_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(q6 + i)), a6);
            a7 = _mm256_fmadd_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(q7 + i)), a7);
        }
        double s0 = hsum256_pd(a0), s1 = hsum256_pd(a1);
        double s2 = hsum256_pd(a2), s3 = hsum256_pd(a3);
        double s4 = hsum256_pd(a4), s5 = hsum256_pd(a5);
        double s6 = hsum256_pd(a6), s7 = hsum256_pd(a7);
        for (; i < d; i++) {
            const double wi = (double) w[i];
            s0 += wi * (double) q0[i]; s1 += wi * (double) q1[i];
            s2 += wi * (double) q2[i]; s3 += wi * (double) q3[i];
            s4 += wi * (double) q4[i]; s5 += wi * (double) q5[i];
            s6 += wi * (double) q6[i]; s7 += wi * (double) q7[i];
        }
        acc[j + 0] = s0; acc[j + 1] = s1; acc[j + 2] = s2; acc[j + 3] = s3;
        acc[j + 4] = s4; acc[j + 5] = s5; acc[j + 6] = s6; acc[j + 7] = s7;
    }
    for (; j + 4 <= r; j += 4) {
        const float * q0 = Q + (size_t) (j + 0) * d;
        const float * q1 = Q + (size_t) (j + 1) * d;
        const float * q2 = Q + (size_t) (j + 2) * d;
        const float * q3 = Q + (size_t) (j + 3) * d;
        __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd(), a3 = _mm256_setzero_pd();
        int32_t i = 0;
        for (; i + 4 <= d; i += 4) {
            __m256d vw = _mm256_cvtps_pd(_mm_loadu_ps(w + i));
            a0 = _mm256_fmadd_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(q0 + i)), a0);
            a1 = _mm256_fmadd_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(q1 + i)), a1);
            a2 = _mm256_fmadd_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(q2 + i)), a2);
            a3 = _mm256_fmadd_pd(vw, _mm256_cvtps_pd(_mm_loadu_ps(q3 + i)), a3);
        }
        double s0 = hsum256_pd(a0), s1 = hsum256_pd(a1);
        double s2 = hsum256_pd(a2), s3 = hsum256_pd(a3);
        for (; i < d; i++) {
            const double wi = (double) w[i];
            s0 += wi * (double) q0[i]; s1 += wi * (double) q1[i];
            s2 += wi * (double) q2[i]; s3 += wi * (double) q3[i];
        }
        acc[j + 0] = s0; acc[j + 1] = s1; acc[j + 2] = s2; acc[j + 3] = s3;
    }
    for (; j < r; j++) {
        const float * qj = Q + (size_t) j * d;
        __m256d a0 = _mm256_setzero_pd();
        int32_t i = 0;
        for (; i + 4 <= d; i += 4) {
            a0 = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm_loadu_ps(w + i)),
                                 _mm256_cvtps_pd(_mm_loadu_ps(qj + i)), a0);
        }
        double s0 = hsum256_pd(a0);
        for (; i < d; i++) s0 += (double) w[i] * (double) qj[i];
        acc[j] = s0;
    }
    return w2;
}

MERLIN_AVX2_ATTR inline void compute_proj_norms_avx2(const float * proj, uint32_t V,
                                                     int32_t r, float * out) {
    const float min_norm = proj_norm_floor(r);
    for (uint32_t v = 0; v < V; v++) {
        const float * p = proj + (size_t) v * r;
        __m256d acc = _mm256_setzero_pd();
        int32_t j = 0;
        for (; j + 4 <= r; j += 4) {
            __m256d vp = _mm256_cvtps_pd(_mm_loadu_ps(p + j));
            acc = _mm256_fmadd_pd(vp, vp, acc);
        }
        double p2 = hsum256_pd(acc);
        for (; j < r; j++) p2 += (double) p[j] * (double) p[j];
        out[v] = std::max(ceil_f32(std::sqrt(p2)), min_norm);
    }
}

MERLIN_AVX2_ATTR inline void finalize_ub8_avx2(
    __m256 va, const double * res_norm, const float * pnorm_f, uint32_t v,
    __m256 v_hperp, __m256 v_slack, __m256 v_derr,
    __m256 v_sign, __m256 v_eps, float * ub_f,
    float & best_approx, __m256 & v_best_approx, uint32_t & best_v) {
    // Load 8 doubles from res_norm directly (immune to external mutation).
    // v_hperp and v_slack carry conservative upward rounding slack that holds
    // even under complete cancellation of va + vrb.
    __m128 rn_lo = _mm256_cvtpd_ps(_mm256_loadu_pd(res_norm + v));
    __m128 rn_hi = _mm256_cvtpd_ps(_mm256_loadu_pd(res_norm + v + 4));
    __m256 vrn = _mm256_insertf128_ps(_mm256_castps128_ps256(rn_lo), rn_hi, 1);
    __m256 vrb = _mm256_mul_ps(vrn, v_hperp);
    __m256 vabs = _mm256_andnot_ps(v_sign, va);
    __m256 vub = _mm256_add_ps(va, vrb);
    vub = _mm256_fmadd_ps(_mm256_add_ps(vabs, vrb), v_slack, vub);
    vub = _mm256_fmadd_ps(_mm256_loadu_ps(pnorm_f + v), v_derr, vub);
    vub = _mm256_add_ps(vub, v_eps);
    _mm256_storeu_ps(ub_f + v, vub);

    if (_mm256_movemask_ps(_mm256_cmp_ps(va, v_best_approx, _CMP_GT_OQ))) {
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, va);
        for (int k = 0; k < 8; k++) {
            if (tmp[k] > best_approx) {
                best_approx = tmp[k];
                best_v = v + (uint32_t) k;
            }
        }
        v_best_approx = _mm256_set1_ps(best_approx);
    }
}

// Specialized r == 32 AVX2+FMA Stage-1 kernel: keeps all 32 hq floats in 4 YMM registers.
MERLIN_AVX2_ATTR inline uint32_t stage1_fp32_r32_avx2(
    const float * proj, const double * res_norm, const float * pnorm_f,
    const float * hq_f, uint32_t V, float hperp_f, float slack_f,
    float dot_err_coeff, float * ub_f) {
    const __m256 q0 = _mm256_loadu_ps(hq_f + 0);
    const __m256 q1 = _mm256_loadu_ps(hq_f + 8);
    const __m256 q2 = _mm256_loadu_ps(hq_f + 16);
    const __m256 q3 = _mm256_loadu_ps(hq_f + 24);
    const __m256 v_hperp = _mm256_set1_ps(hperp_f);
    const __m256 v_slack = _mm256_set1_ps(slack_f);
    const __m256 v_derr  = _mm256_set1_ps(dot_err_coeff);
    const __m256 v_sign  = _mm256_set1_ps(-0.0f);
    const __m256 v_eps   = _mm256_set1_ps(1e-30f);

    float best_approx = -HUGE_VALF;
    __m256 v_best_approx = _mm256_set1_ps(best_approx);
    uint32_t best_v = 0;

    uint32_t v = 0;
    for (; v + 8 <= V; v += 8) {
        const float * p = proj + (size_t) v * 32;
        __m256 a0 = _mm256_mul_ps(_mm256_loadu_ps(p + 0 * 32 + 0), q0);
        __m256 a1 = _mm256_mul_ps(_mm256_loadu_ps(p + 1 * 32 + 0), q0);
        __m256 a2 = _mm256_mul_ps(_mm256_loadu_ps(p + 2 * 32 + 0), q0);
        __m256 a3 = _mm256_mul_ps(_mm256_loadu_ps(p + 3 * 32 + 0), q0);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 0 * 32 + 8), q1, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 1 * 32 + 8), q1, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 2 * 32 + 8), q1, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 3 * 32 + 8), q1, a3);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 0 * 32 + 16), q2, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 1 * 32 + 16), q2, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 2 * 32 + 16), q2, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 3 * 32 + 16), q2, a3);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 0 * 32 + 24), q3, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 1 * 32 + 24), q3, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 2 * 32 + 24), q3, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 3 * 32 + 24), q3, a3);
        __m128 lo4 = hsum4_256_ps(a0, a1, a2, a3);

        const float * pb = p + 4 * 32;
        __m256 b0 = _mm256_mul_ps(_mm256_loadu_ps(pb + 0 * 32 + 0), q0);
        __m256 b1 = _mm256_mul_ps(_mm256_loadu_ps(pb + 1 * 32 + 0), q0);
        __m256 b2 = _mm256_mul_ps(_mm256_loadu_ps(pb + 2 * 32 + 0), q0);
        __m256 b3 = _mm256_mul_ps(_mm256_loadu_ps(pb + 3 * 32 + 0), q0);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(pb + 0 * 32 + 8), q1, b0);
        b1 = _mm256_fmadd_ps(_mm256_loadu_ps(pb + 1 * 32 + 8), q1, b1);
        b2 = _mm256_fmadd_ps(_mm256_loadu_ps(pb + 2 * 32 + 8), q1, b2);
        b3 = _mm256_fmadd_ps(_mm256_loadu_ps(pb + 3 * 32 + 8), q1, b3);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(pb + 0 * 32 + 16), q2, b0);
        b1 = _mm256_fmadd_ps(_mm256_loadu_ps(pb + 1 * 32 + 16), q2, b1);
        b2 = _mm256_fmadd_ps(_mm256_loadu_ps(pb + 2 * 32 + 16), q2, b2);
        b3 = _mm256_fmadd_ps(_mm256_loadu_ps(pb + 3 * 32 + 16), q2, b3);
        b0 = _mm256_fmadd_ps(_mm256_loadu_ps(pb + 0 * 32 + 24), q3, b0);
        b1 = _mm256_fmadd_ps(_mm256_loadu_ps(pb + 1 * 32 + 24), q3, b1);
        b2 = _mm256_fmadd_ps(_mm256_loadu_ps(pb + 2 * 32 + 24), q3, b2);
        b3 = _mm256_fmadd_ps(_mm256_loadu_ps(pb + 3 * 32 + 24), q3, b3);
        __m128 hi4 = hsum4_256_ps(b0, b1, b2, b3);

        __m256 va = _mm256_insertf128_ps(_mm256_castps128_ps256(lo4), hi4, 1);
        finalize_ub8_avx2(va, res_norm, pnorm_f, v, v_hperp, v_slack, v_derr,
                          v_sign, v_eps, ub_f, best_approx, v_best_approx, best_v);
    }
    for (; v < V; v++) {
        const float * p = proj + (size_t) v * 32;
        __m256 a = _mm256_mul_ps(_mm256_loadu_ps(p + 0), q0);
        a = _mm256_fmadd_ps(_mm256_loadu_ps(p + 8), q1, a);
        a = _mm256_fmadd_ps(_mm256_loadu_ps(p + 16), q2, a);
        a = _mm256_fmadd_ps(_mm256_loadu_ps(p + 24), q3, a);
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        const float approx = _mm_cvtss_f32(s);
        const float rb = (float) res_norm[v] * hperp_f;
        ub_f[v] = approx + rb + (std::fabs(approx) + rb) * slack_f
                + pnorm_f[v] * dot_err_coeff + 1e-30f;
        if (approx > best_approx) { best_approx = approx; best_v = v; }
    }
    return best_v;
}

// Specialized r == 16 AVX2+FMA Stage-1 kernel: keeps all 16 hq floats in 2 YMM registers.
MERLIN_AVX2_ATTR inline uint32_t stage1_fp32_r16_avx2(
    const float * proj, const double * res_norm, const float * pnorm_f,
    const float * hq_f, uint32_t V, float hperp_f, float slack_f,
    float dot_err_coeff, float * ub_f) {
    const __m256 q0 = _mm256_loadu_ps(hq_f + 0);
    const __m256 q1 = _mm256_loadu_ps(hq_f + 8);
    const __m256 v_hperp = _mm256_set1_ps(hperp_f);
    const __m256 v_slack = _mm256_set1_ps(slack_f);
    const __m256 v_derr  = _mm256_set1_ps(dot_err_coeff);
    const __m256 v_sign  = _mm256_set1_ps(-0.0f);
    const __m256 v_eps   = _mm256_set1_ps(1e-30f);

    float best_approx = -HUGE_VALF;
    __m256 v_best_approx = _mm256_set1_ps(best_approx);
    uint32_t best_v = 0;

    uint32_t v = 0;
    for (; v + 8 <= V; v += 8) {
        const float * p = proj + (size_t) v * 16;
        __m256 a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 0 * 16 + 8), q1,
                                    _mm256_mul_ps(_mm256_loadu_ps(p + 0 * 16), q0));
        __m256 a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 1 * 16 + 8), q1,
                                    _mm256_mul_ps(_mm256_loadu_ps(p + 1 * 16), q0));
        __m256 a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 2 * 16 + 8), q1,
                                    _mm256_mul_ps(_mm256_loadu_ps(p + 2 * 16), q0));
        __m256 a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p + 3 * 16 + 8), q1,
                                    _mm256_mul_ps(_mm256_loadu_ps(p + 3 * 16), q0));
        __m128 lo4 = hsum4_256_ps(a0, a1, a2, a3);

        const float * pb = p + 4 * 16;
        __m256 b0 = _mm256_fmadd_ps(_mm256_loadu_ps(pb + 0 * 16 + 8), q1,
                                    _mm256_mul_ps(_mm256_loadu_ps(pb + 0 * 16), q0));
        __m256 b1 = _mm256_fmadd_ps(_mm256_loadu_ps(pb + 1 * 16 + 8), q1,
                                    _mm256_mul_ps(_mm256_loadu_ps(pb + 1 * 16), q0));
        __m256 b2 = _mm256_fmadd_ps(_mm256_loadu_ps(pb + 2 * 16 + 8), q1,
                                    _mm256_mul_ps(_mm256_loadu_ps(pb + 2 * 16), q0));
        __m256 b3 = _mm256_fmadd_ps(_mm256_loadu_ps(pb + 3 * 16 + 8), q1,
                                    _mm256_mul_ps(_mm256_loadu_ps(pb + 3 * 16), q0));
        __m128 hi4 = hsum4_256_ps(b0, b1, b2, b3);

        __m256 va = _mm256_insertf128_ps(_mm256_castps128_ps256(lo4), hi4, 1);
        finalize_ub8_avx2(va, res_norm, pnorm_f, v, v_hperp, v_slack, v_derr,
                          v_sign, v_eps, ub_f, best_approx, v_best_approx, best_v);
    }
    for (; v < V; v++) {
        const float * p = proj + (size_t) v * 16;
        __m256 a = _mm256_fmadd_ps(_mm256_loadu_ps(p + 8), q1,
                                   _mm256_mul_ps(_mm256_loadu_ps(p + 0), q0));
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        const float approx = _mm_cvtss_f32(s);
        const float rb = (float) res_norm[v] * hperp_f;
        ub_f[v] = approx + rb + (std::fabs(approx) + rb) * slack_f
                + pnorm_f[v] * dot_err_coeff + 1e-30f;
        if (approx > best_approx) { best_approx = approx; best_v = v; }
    }
    return best_v;
}

// General rank r AVX2+FMA Stage-1 kernel.
MERLIN_AVX2_ATTR inline uint32_t stage1_fp32_avx2(
    const float * proj, const double * res_norm, const float * pnorm_f,
    const float * hq_f, uint32_t V, int32_t r, float hperp_f, float slack_f,
    float dot_err_coeff, float * ub_f) {
    if (r == 32) {
        return stage1_fp32_r32_avx2(proj, res_norm, pnorm_f, hq_f, V, hperp_f,
                                    slack_f, dot_err_coeff, ub_f);
    }
    if (r == 16) {
        return stage1_fp32_r16_avx2(proj, res_norm, pnorm_f, hq_f, V, hperp_f,
                                    slack_f, dot_err_coeff, ub_f);
    }
    const __m256 v_hperp = _mm256_set1_ps(hperp_f);
    const __m256 v_slack = _mm256_set1_ps(slack_f);
    const __m256 v_derr  = _mm256_set1_ps(dot_err_coeff);
    const __m256 v_sign  = _mm256_set1_ps(-0.0f);
    const __m256 v_eps   = _mm256_set1_ps(1e-30f);

    float best_approx = -HUGE_VALF;
    __m256 v_best_approx = _mm256_set1_ps(best_approx);
    uint32_t best_v = 0;

    uint32_t v = 0;
    for (; v + 8 <= V; v += 8) {
        __m128 halves[2];
        for (int g = 0; g < 2; g++) {
            const float * p0 = proj + (size_t) (v + g * 4 + 0) * r;
            const float * p1 = proj + (size_t) (v + g * 4 + 1) * r;
            const float * p2 = proj + (size_t) (v + g * 4 + 2) * r;
            const float * p3 = proj + (size_t) (v + g * 4 + 3) * r;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            int32_t j = 0;
            for (; j + 8 <= r; j += 8) {
                __m256 q = _mm256_loadu_ps(hq_f + j);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(p0 + j), q, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(p1 + j), q, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(p2 + j), q, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(p3 + j), q, a3);
            }
            __m128 s4 = hsum4_256_ps(a0, a1, a2, a3);
            if (j < r) {
                alignas(16) float tail[4];
                _mm_store_ps(tail, s4);
                for (; j < r; j++) {
                    const float q = hq_f[j];
                    tail[0] += p0[j] * q; tail[1] += p1[j] * q;
                    tail[2] += p2[j] * q; tail[3] += p3[j] * q;
                }
                s4 = _mm_load_ps(tail);
            }
            halves[g] = s4;
        }
        __m256 va = _mm256_insertf128_ps(_mm256_castps128_ps256(halves[0]), halves[1], 1);
        finalize_ub8_avx2(va, res_norm, pnorm_f, v, v_hperp, v_slack, v_derr,
                          v_sign, v_eps, ub_f, best_approx, v_best_approx, best_v);
    }
    for (; v < V; v++) {
        const float * p = proj + (size_t) v * r;
        float approx = 0.0f;
        for (int32_t j = 0; j < r; j++) approx += p[j] * hq_f[j];
        const float rb = (float) res_norm[v] * hperp_f;
        ub_f[v] = approx + rb + (std::fabs(approx) + rb) * slack_f
                + pnorm_f[v] * dot_err_coeff + 1e-30f;
        if (approx > best_approx) { best_approx = approx; best_v = v; }
    }
    return best_v;
}

// AVX2 threshold filter: collects all v where !(ub_f[v] < thresh) (keeps >= thresh, +inf, NaN).
MERLIN_AVX2_ATTR inline uint32_t filter_ub_avx2(const float * ub_f, uint32_t V,
                                                float thresh, uint32_t * out) {
    uint32_t cnt = 0;
    const __m256 vt = _mm256_set1_ps(thresh);
    uint32_t v = 0;
    for (; v + 32 <= V; v += 32) {
        const int m0 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(ub_f + v +  0), vt, _CMP_NLT_UQ));
        const int m1 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(ub_f + v +  8), vt, _CMP_NLT_UQ));
        const int m2 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(ub_f + v + 16), vt, _CMP_NLT_UQ));
        const int m3 = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(ub_f + v + 24), vt, _CMP_NLT_UQ));
        uint32_t mask = (uint32_t) m0 | ((uint32_t) m1 << 8)
                      | ((uint32_t) m2 << 16) | ((uint32_t) m3 << 24);
        while (mask) {
            const uint32_t bit = (uint32_t) __builtin_ctz(mask);
            out[cnt++] = v + bit;
            mask &= mask - 1;
        }
    }
    for (; v < V; v++) {
        if (!(ub_f[v] < thresh)) out[cnt++] = v;
    }
    return cnt;
}

#undef MERLIN_AVX2_ATTR
#endif // MERLIN_X86_AVX2_DISPATCH || MERLIN_X86_AVX2_STATIC

#if defined(MERLIN_X86_SSE2)
inline double hsum128_pd(__m128d v) {
    return _mm_cvtsd_f64(_mm_add_sd(v, _mm_unpackhi_pd(v, v)));
}

inline __m128 hsum4_128_ps(__m128 a0, __m128 a1, __m128 a2, __m128 a3) {
    __m128 u0 = _mm_unpacklo_ps(a0, a1);
    __m128 u1 = _mm_unpackhi_ps(a0, a1);
    __m128 u2 = _mm_unpacklo_ps(a2, a3);
    __m128 u3 = _mm_unpackhi_ps(a2, a3);
    __m128 s01 = _mm_add_ps(u0, u1);
    __m128 s23 = _mm_add_ps(u2, u3);
    return _mm_add_ps(_mm_shuffle_ps(s01, s23, _MM_SHUFFLE(1, 0, 1, 0)),
                      _mm_shuffle_ps(s01, s23, _MM_SHUFFLE(3, 2, 3, 2)));
}

inline double project_vec_sse2(const float * w, const float * Q,
                               int32_t d, int32_t r, double * acc) {
    double w2 = 0.0;
    int32_t j = 0;
    if (r >= 4) {
        const float * q0 = Q + (size_t) 0 * d;
        const float * q1 = Q + (size_t) 1 * d;
        const float * q2 = Q + (size_t) 2 * d;
        const float * q3 = Q + (size_t) 3 * d;
        __m128d vw2 = _mm_setzero_pd();
        __m128d a0 = _mm_setzero_pd(), a1 = _mm_setzero_pd();
        __m128d a2 = _mm_setzero_pd(), a3 = _mm_setzero_pd();
        int32_t i = 0;
        for (; i + 2 <= d; i += 2) {
            __m128d vw = _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(w + i))));
            vw2 = _mm_add_pd(vw2, _mm_mul_pd(vw, vw));
            a0 = _mm_add_pd(a0, _mm_mul_pd(vw, _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(q0 + i))))));
            a1 = _mm_add_pd(a1, _mm_mul_pd(vw, _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(q1 + i))))));
            a2 = _mm_add_pd(a2, _mm_mul_pd(vw, _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(q2 + i))))));
            a3 = _mm_add_pd(a3, _mm_mul_pd(vw, _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(q3 + i))))));
        }
        w2 = hsum128_pd(vw2);
        double s0 = hsum128_pd(a0), s1 = hsum128_pd(a1);
        double s2 = hsum128_pd(a2), s3 = hsum128_pd(a3);
        for (; i < d; i++) {
            const double wi = (double) w[i];
            w2 += wi * wi;
            s0 += wi * (double) q0[i]; s1 += wi * (double) q1[i];
            s2 += wi * (double) q2[i]; s3 += wi * (double) q3[i];
        }
        acc[0] = s0; acc[1] = s1; acc[2] = s2; acc[3] = s3;
        j = 4;
    } else {
        for (int32_t i = 0; i < d; i++) w2 += (double) w[i] * (double) w[i];
    }
    for (; j + 4 <= r; j += 4) {
        const float * q0 = Q + (size_t) (j + 0) * d;
        const float * q1 = Q + (size_t) (j + 1) * d;
        const float * q2 = Q + (size_t) (j + 2) * d;
        const float * q3 = Q + (size_t) (j + 3) * d;
        __m128d a0 = _mm_setzero_pd(), a1 = _mm_setzero_pd();
        __m128d a2 = _mm_setzero_pd(), a3 = _mm_setzero_pd();
        int32_t i = 0;
        for (; i + 2 <= d; i += 2) {
            __m128d vw = _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(w + i))));
            a0 = _mm_add_pd(a0, _mm_mul_pd(vw, _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(q0 + i))))));
            a1 = _mm_add_pd(a1, _mm_mul_pd(vw, _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(q1 + i))))));
            a2 = _mm_add_pd(a2, _mm_mul_pd(vw, _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(q2 + i))))));
            a3 = _mm_add_pd(a3, _mm_mul_pd(vw, _mm_cvtps_pd(_mm_castsi128_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(q3 + i))))));
        }
        double s0 = hsum128_pd(a0), s1 = hsum128_pd(a1);
        double s2 = hsum128_pd(a2), s3 = hsum128_pd(a3);
        for (; i < d; i++) {
            const double wi = (double) w[i];
            s0 += wi * (double) q0[i]; s1 += wi * (double) q1[i];
            s2 += wi * (double) q2[i]; s3 += wi * (double) q3[i];
        }
        acc[j + 0] = s0; acc[j + 1] = s1; acc[j + 2] = s2; acc[j + 3] = s3;
    }
    for (; j < r; j++) {
        const float * qj = Q + (size_t) j * d;
        double s = 0.0;
        for (int32_t i = 0; i < d; i++) s += (double) w[i] * (double) qj[i];
        acc[j] = s;
    }
    return w2;
}

inline uint32_t stage1_fp32_sse2(
    const float * proj, const double * res_norm, const float * pnorm_f,
    const float * hq_f, uint32_t V, int32_t r, float hperp_f, float slack_f,
    float dot_err_coeff, float * ub_f) {
    const __m128 v_hperp = _mm_set1_ps(hperp_f);
    const __m128 v_slack = _mm_set1_ps(slack_f);
    const __m128 v_derr  = _mm_set1_ps(dot_err_coeff);
    const __m128 v_sign  = _mm_set1_ps(-0.0f);
    const __m128 v_eps   = _mm_set1_ps(1e-30f);

    float best_approx = -HUGE_VALF;
    __m128 v_best_approx = _mm_set1_ps(best_approx);
    uint32_t best_v = 0;

    uint32_t v = 0;
    for (; v + 4 <= V; v += 4) {
        const float * p0 = proj + (size_t) (v + 0) * r;
        const float * p1 = proj + (size_t) (v + 1) * r;
        const float * p2 = proj + (size_t) (v + 2) * r;
        const float * p3 = proj + (size_t) (v + 3) * r;
        __m128 a0 = _mm_setzero_ps(), a1 = _mm_setzero_ps();
        __m128 a2 = _mm_setzero_ps(), a3 = _mm_setzero_ps();
        int32_t j = 0;
        for (; j + 4 <= r; j += 4) {
            __m128 q = _mm_loadu_ps(hq_f + j);
            a0 = _mm_add_ps(a0, _mm_mul_ps(_mm_loadu_ps(p0 + j), q));
            a1 = _mm_add_ps(a1, _mm_mul_ps(_mm_loadu_ps(p1 + j), q));
            a2 = _mm_add_ps(a2, _mm_mul_ps(_mm_loadu_ps(p2 + j), q));
            a3 = _mm_add_ps(a3, _mm_mul_ps(_mm_loadu_ps(p3 + j), q));
        }
        __m128 va = hsum4_128_ps(a0, a1, a2, a3);
        if (j < r) {
            alignas(16) float tail[4];
            _mm_store_ps(tail, va);
            for (; j < r; j++) {
                const float q = hq_f[j];
                tail[0] += p0[j] * q; tail[1] += p1[j] * q;
                tail[2] += p2[j] * q; tail[3] += p3[j] * q;
            }
            va = _mm_load_ps(tail);
        }
        __m128 rn01 = _mm_cvtpd_ps(_mm_loadu_pd(res_norm + v));
        __m128 rn23 = _mm_cvtpd_ps(_mm_loadu_pd(res_norm + v + 2));
        __m128 vrn  = _mm_movelh_ps(rn01, rn23);
        __m128 vrb  = _mm_mul_ps(vrn, v_hperp);
        __m128 vabs = _mm_andnot_ps(v_sign, va);
        __m128 vub  = _mm_add_ps(va, vrb);
        vub = _mm_add_ps(vub, _mm_mul_ps(_mm_add_ps(vabs, vrb), v_slack));
        vub = _mm_add_ps(vub, _mm_mul_ps(_mm_loadu_ps(pnorm_f + v), v_derr));
        vub = _mm_add_ps(vub, v_eps);
        _mm_storeu_ps(ub_f + v, vub);

        if (_mm_movemask_ps(_mm_cmpgt_ps(va, v_best_approx))) {
            alignas(16) float tmp[4];
            _mm_store_ps(tmp, va);
            for (int k = 0; k < 4; k++) {
                if (tmp[k] > best_approx) { best_approx = tmp[k]; best_v = v + (uint32_t) k; }
            }
            v_best_approx = _mm_set1_ps(best_approx);
        }
    }
    for (; v < V; v++) {
        const float * p = proj + (size_t) v * r;
        float approx = 0.0f;
        for (int32_t j = 0; j < r; j++) approx += p[j] * hq_f[j];
        const float rb = (float) res_norm[v] * hperp_f;
        ub_f[v] = approx + rb + (std::fabs(approx) + rb) * slack_f
                + pnorm_f[v] * dot_err_coeff + 1e-30f;
        if (approx > best_approx) { best_approx = approx; best_v = v; }
    }
    return best_v;
}

inline uint32_t filter_ub_sse2(const float * ub_f, uint32_t V, float thresh, uint32_t * out) {
    uint32_t cnt = 0;
    const __m128 vt = _mm_set1_ps(thresh);
    uint32_t v = 0;
    for (; v + 16 <= V; v += 16) {
        // cmplt is false for >= thresh, +inf, and NaN -> invert 4-bit mask.
        const uint32_t m0 = 0xFu ^ (uint32_t) _mm_movemask_ps(_mm_cmplt_ps(_mm_loadu_ps(ub_f + v +  0), vt));
        const uint32_t m1 = 0xFu ^ (uint32_t) _mm_movemask_ps(_mm_cmplt_ps(_mm_loadu_ps(ub_f + v +  4), vt));
        const uint32_t m2 = 0xFu ^ (uint32_t) _mm_movemask_ps(_mm_cmplt_ps(_mm_loadu_ps(ub_f + v +  8), vt));
        const uint32_t m3 = 0xFu ^ (uint32_t) _mm_movemask_ps(_mm_cmplt_ps(_mm_loadu_ps(ub_f + v + 12), vt));
        uint32_t mask = m0 | (m1 << 4) | (m2 << 8) | (m3 << 12);
        while (mask) {
            const uint32_t bit = (uint32_t) __builtin_ctz(mask);
            out[cnt++] = v + bit;
            mask &= mask - 1;
        }
    }
    for (; v < V; v++) {
        if (!(ub_f[v] < thresh)) out[cnt++] = v;
    }
    return cnt;
}
#endif // MERLIN_X86_SSE2

#if defined(MERLIN_ARM_NEON)
inline uint32_t stage1_fp32_neon(
    const float * proj, const double * res_norm, const float * pnorm_f,
    const float * hq_f, uint32_t V, int32_t r, float hperp_f, float slack_f,
    float dot_err_coeff, float * ub_f) {
    float best_approx = -HUGE_VALF;
    uint32_t best_v = 0;
    uint32_t v = 0;
    for (; v + 4 <= V; v += 4) {
        const float * p0 = proj + (size_t) (v + 0) * r;
        const float * p1 = proj + (size_t) (v + 1) * r;
        const float * p2 = proj + (size_t) (v + 2) * r;
        const float * p3 = proj + (size_t) (v + 3) * r;
        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
        int32_t j = 0;
        for (; j + 4 <= r; j += 4) {
            float32x4_t q = vld1q_f32(hq_f + j);
            a0 = vmlaq_f32(a0, vld1q_f32(p0 + j), q);
            a1 = vmlaq_f32(a1, vld1q_f32(p1 + j), q);
            a2 = vmlaq_f32(a2, vld1q_f32(p2 + j), q);
            a3 = vmlaq_f32(a3, vld1q_f32(p3 + j), q);
        }
        float ap[4] = {
            vgetq_lane_f32(a0, 0) + vgetq_lane_f32(a0, 1) + vgetq_lane_f32(a0, 2) + vgetq_lane_f32(a0, 3),
            vgetq_lane_f32(a1, 0) + vgetq_lane_f32(a1, 1) + vgetq_lane_f32(a1, 2) + vgetq_lane_f32(a1, 3),
            vgetq_lane_f32(a2, 0) + vgetq_lane_f32(a2, 1) + vgetq_lane_f32(a2, 2) + vgetq_lane_f32(a2, 3),
            vgetq_lane_f32(a3, 0) + vgetq_lane_f32(a3, 1) + vgetq_lane_f32(a3, 2) + vgetq_lane_f32(a3, 3),
        };
        for (; j < r; j++) {
            const float q = hq_f[j];
            ap[0] += p0[j] * q; ap[1] += p1[j] * q;
            ap[2] += p2[j] * q; ap[3] += p3[j] * q;
        }
        for (int k = 0; k < 4; k++) {
            const float approx = ap[k];
            const float rb = (float) res_norm[v + k] * hperp_f;
            float ub = approx + rb + (std::fabs(approx) + rb) * slack_f + pnorm_f[v + k] * dot_err_coeff;
            ub += std::fabs(ub) * 1.0e-6f + 1e-30f;
            ub_f[v + k] = ub;
            if (approx > best_approx) { best_approx = approx; best_v = v + (uint32_t) k; }
        }
    }
    for (; v < V; v++) {
        const float * p = proj + (size_t) v * r;
        float approx = 0.0f;
        for (int32_t j = 0; j < r; j++) approx += p[j] * hq_f[j];
        const float rb = (float) res_norm[v] * hperp_f;
        float ub = approx + rb + (std::fabs(approx) + rb) * slack_f + pnorm_f[v] * dot_err_coeff;
        ub += std::fabs(ub) * 1.0e-6f + 1e-30f;
        ub_f[v] = ub;
        if (approx > best_approx) { best_approx = approx; best_v = v; }
    }
    return best_v;
}
#endif // MERLIN_ARM_NEON

#if !defined(MERLIN_X86_SSE2)
// Portable tiled FP64 projection of w onto Q (4 columns at once, fused ||w||^2).
inline double project_vec_scalar(const float * w, const float * Q,
                                 int32_t d, int32_t r, double * acc) {
    double w2 = 0.0;
    int32_t j = 0;
    if (r >= 4) {
        const float * q0 = Q + (size_t) 0 * d;
        const float * q1 = Q + (size_t) 1 * d;
        const float * q2 = Q + (size_t) 2 * d;
        const float * q3 = Q + (size_t) 3 * d;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int32_t i = 0; i < d; i++) {
            const double wi = (double) w[i];
            w2 += wi * wi;
            s0 += wi * (double) q0[i]; s1 += wi * (double) q1[i];
            s2 += wi * (double) q2[i]; s3 += wi * (double) q3[i];
        }
        acc[0] = s0; acc[1] = s1; acc[2] = s2; acc[3] = s3;
        j = 4;
    } else {
        for (int32_t i = 0; i < d; i++) w2 += (double) w[i] * (double) w[i];
    }
    for (; j + 4 <= r; j += 4) {
        const float * q0 = Q + (size_t) (j + 0) * d;
        const float * q1 = Q + (size_t) (j + 1) * d;
        const float * q2 = Q + (size_t) (j + 2) * d;
        const float * q3 = Q + (size_t) (j + 3) * d;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (int32_t i = 0; i < d; i++) {
            const double wi = (double) w[i];
            s0 += wi * (double) q0[i]; s1 += wi * (double) q1[i];
            s2 += wi * (double) q2[i]; s3 += wi * (double) q3[i];
        }
        acc[j + 0] = s0; acc[j + 1] = s1; acc[j + 2] = s2; acc[j + 3] = s3;
    }
    for (; j < r; j++) {
        const float * qj = Q + (size_t) j * d;
        double s = 0.0;
        for (int32_t i = 0; i < d; i++) s += (double) w[i] * (double) qj[i];
        acc[j] = s;
    }
    return w2;
}
#endif

inline double project_vec(const float * w, const float * Q,
                          int32_t d, int32_t r, double * acc) {
#if defined(MERLIN_X86_AVX2_DISPATCH) || defined(MERLIN_X86_AVX2_STATIC)
    if (has_avx2_fma()) return project_vec_avx2(w, Q, d, r, acc);
#endif
#if defined(MERLIN_X86_SSE2)
    return project_vec_sse2(w, Q, d, r, acc);
#else
    return project_vec_scalar(w, Q, d, r, acc);
#endif
}

inline void ensure_proj_norms(MerlinHead & ix) {
    if (ix.proj_norm_f.size() == ix.V && ix.proj_norm_r == ix.r) return;
    ix.proj_norm_f.resize(ix.V);
    ix.proj_norm_r = ix.r;
#if defined(MERLIN_X86_AVX2_DISPATCH) || defined(MERLIN_X86_AVX2_STATIC)
    if (has_avx2_fma()) {
        compute_proj_norms_avx2(ix.proj.data(), ix.V, ix.r, ix.proj_norm_f.data());
        return;
    }
#endif
    const float min_norm = proj_norm_floor(ix.r);
    for (uint32_t v = 0; v < ix.V; v++) {
        const float * p = ix.proj.data() + (size_t) v * ix.r;
        double p2 = 0.0;
        for (int32_t j = 0; j < ix.r; j++) p2 += (double) p[j] * (double) p[j];
        ix.proj_norm_f[v] = std::max(ceil_f32(std::sqrt(p2)), min_norm);
    }
}

} // namespace merlin_detail

// Build the sketch index.
//   row_at(v) -> d contiguous floats for row v (dequantized view OK).
//   Q        -> d*r row-major matrix, columns orthonormal (from SVD/QR).
template <typename RowAt>
inline MerlinHead merlin_index_build(uint32_t V, int32_t d, int32_t r,
                                     RowAt && row_at, const float * Q) {
    MerlinHead ix;
    ix.d = d;
    ix.r = r;
    ix.V = V;
    ix.proj.resize((size_t) V * r);
    ix.q.assign(Q, Q + (size_t) d * r);
    ix.res_norm.resize(V);
    ix.proj_norm_f.resize(V);
    ix.proj_norm_r = r;
    ix.hq_buf.resize((size_t) std::max(r, 0));
    ix.hq_f_buf.resize((size_t) std::max(r, 0));
    ix.ub_f.resize(V);
    ix.cand_buf.resize(V);
    ix.pos_buf.resize(4096);

    double * acc = ix.hq_buf.data();
    const float * q_ptr = ix.q.data();
    const float min_norm = merlin_detail::proj_norm_floor(r);
    const double roundoff = merlin_detail::residual_roundoff(d, r);
    for (uint32_t v = 0; v < V; v++) {
        const float * w = row_at(v);
        const double w2 = merlin_detail::project_vec(w, q_ptr, d, r, acc);
        float * proj_row = ix.proj.data() + (size_t) v * r;
        double p2 = 0.0, stored_p2 = 0.0;
        for (int32_t j = 0; j < r; j++) {
            const double aj = acc[j];
            proj_row[j] = (float) aj;
            const double stored = proj_row[j];
            p2 += aj * aj;
            stored_p2 += stored * stored;
        }
        ix.res_norm[v] = merlin_detail::residual_upper(w2, p2, roundoff);
        ix.proj_norm_f[v] = std::max(merlin_detail::ceil_f32(std::sqrt(stored_p2)), min_norm);
    }
    ix.ub.resize(V);
    ix.rows.resize(V);
    ix.start.assign(4097, 0); // 4096 UB buckets + sentinel
    return ix;
}

// Contiguous row-major fp32 convenience overload.
inline MerlinHead merlin_index_build(const float * W, uint32_t V, int32_t d,
                                     int32_t r, const float * Q) {
    return merlin_index_build(V, d, r,
        [&](uint32_t v) { return W + (size_t) v * d; }, Q);
}

// Exact greedy argmax with 2-stage CS screening.
//   h:     d fp32 hidden-state values (the lm_head input activation).
//   fdot:  fdot(v, h) -> double, the row's FULL logit in reference
//          arithmetic (same kernel the engine's GEMV uses for that row).
//   n_stage1 / n_evals: optional out-params for sketch dots and full dots.
// Returns the argmax row index (lowest index on ties).
template <typename FDot>
inline int32_t merlin_argmax(MerlinHead & ix, const float * h,
                             FDot && fdot,
                             double * n_stage1 = nullptr,
                             double * n_evals = nullptr) {
    const int32_t d = ix.d, r = ix.r;
    const uint32_t V = ix.V;
    if (V == 0) {
        if (n_stage1) *n_stage1 = 0.0;
        if (n_evals) *n_evals = 0.0;
        return 0;
    }

    // Ensure reused scratch buffers are sized (handles indices created via read_index).
    if (ix.hq_buf.size() < (size_t) r) ix.hq_buf.resize((size_t) r);
    if (ix.hq_f_buf.size() < (size_t) r) ix.hq_f_buf.resize((size_t) r);
    if (ix.ub.size() < V) ix.ub.resize(V);
    if (ix.ub_f.size() < V) ix.ub_f.resize(V);
    if (ix.cand_buf.size() < V) ix.cand_buf.resize(V);
    if (ix.rows.size() < V) ix.rows.resize(V);
    if (ix.start.size() < 4097) ix.start.assign(4097, 0);
    if (ix.pos_buf.size() < 4096) ix.pos_buf.resize(4096);

    double * hq = ix.hq_buf.data();
    float * hq_f = ix.hq_f_buf.data();
    const float * Q = ix.q.data();

    // hq_j = <h, q_j>; for orthonormal Q, ||h||^2 = ||hq||^2 + ||h_perp||^2.
    const double h2 = merlin_detail::project_vec(h, Q, d, r, hq);
    double hq2 = 0.0;
    bool hq_fits_fp32_screen = true;
    for (int32_t j = 0; j < r; j++) {
        hq2 += hq[j] * hq[j];
        const double a = std::fabs(hq[j]);
        // The FP32 dot-error bound assumes a relative error on casting hq.
        // A nonzero subnormal can lose significant bits or round to zero.
        if (!(a <= 1e15) || (a != 0.0 && a < FLT_MIN)) hq_fits_fp32_screen = false;
    }
    const double hperp = merlin_detail::residual_upper(h2, hq2, merlin_detail::residual_roundoff(d, r));

    // Slack covering fp32-class error in both the sketch dot and the
    // residual bound, applied to |approx| + bound scale.
    const double slack = 8.0 * (double) d * 1.1920929e-7;

    // Fast FP32 SIMD Stage-1 when scales fit safely in normal float32 range.
    const bool use_fp32_stage1 =
        r > 0 && r <= 4096 && hq_fits_fp32_screen && hperp <= 1e15 && slack <= 1e-1;

    // Residuals are computed from the unrounded projection, but the sketch
    // stores float32. Keep a norm-based allowance even in the FP64 bound:
    // slack on |approx| alone vanishes when the stored dot cancels.
    merlin_detail::ensure_proj_norms(ix);
    const double hq_norm = std::sqrt(hq2);
    const double projection_coeff = 4.0 * FLT_EPSILON * hq_norm * (1.0 + slack);
    const auto projection_error = [&](uint32_t v) {
        return (double) ix.proj_norm_f[v] * projection_coeff;
    };

    uint32_t v_seed = 0;
    if (use_fp32_stage1) {
        for (int32_t j = 0; j < r; j++) hq_f[j] = (float) hq[j];
        // Upward-padded hperp_f and slack_f cover both fp64->fp32 res_norm rounding
        // and fp32 UB arithmetic even under complete cancellation of approx + rb.
        const float hperp_f = merlin_detail::ceil_f32(hperp * (1.0 + 2.0e-6));
        const float slack_f = merlin_detail::ceil_f32(slack + 4.0e-6);
        // Norm-based allowance for the FP32 dot and query cast (2r + 4
        // epsilons) plus the stored projection cast (4 epsilons).
        const float dot_err_coeff =
            merlin_detail::ceil_f32((double) (2 * r + 8) * 1.1920929e-7 * hq_norm * (1.0 + slack));

#if defined(MERLIN_X86_AVX2_DISPATCH) || defined(MERLIN_X86_AVX2_STATIC)
        if (merlin_detail::has_avx2_fma()) {
            v_seed = merlin_detail::stage1_fp32_avx2(
                ix.proj.data(), ix.res_norm.data(), ix.proj_norm_f.data(),
                hq_f, V, r, hperp_f, slack_f, dot_err_coeff, ix.ub_f.data());
        } else
#endif
#if defined(MERLIN_X86_SSE2)
        {
            v_seed = merlin_detail::stage1_fp32_sse2(
                ix.proj.data(), ix.res_norm.data(), ix.proj_norm_f.data(),
                hq_f, V, r, hperp_f, slack_f, dot_err_coeff, ix.ub_f.data());
        }
#elif defined(MERLIN_ARM_NEON)
        {
            v_seed = merlin_detail::stage1_fp32_neon(
                ix.proj.data(), ix.res_norm.data(), ix.proj_norm_f.data(),
                hq_f, V, r, hperp_f, slack_f, dot_err_coeff, ix.ub_f.data());
        }
#else
        {
            float best_approx = -HUGE_VALF;
            for (uint32_t v = 0; v < V; v++) {
                const float * p = ix.proj.data() + (size_t) v * r;
                float approx = 0.0f;
                for (int32_t j = 0; j < r; j++) approx += p[j] * hq_f[j];
                const float rb = (float) ix.res_norm[v] * hperp_f;
                float ub = approx + rb + (std::fabs(approx) + rb) * slack_f
                         + ix.proj_norm_f[v] * dot_err_coeff;
                ub += std::fabs(ub) * 1.0e-6f + 1e-30f;
                ix.ub_f[v] = ub;
                if (approx > best_approx) { best_approx = approx; v_seed = v; }
            }
        }
#endif
    } else {
        double best_approx = -HUGE_VAL;
        for (uint32_t v = 0; v < V; v++) {
            const float * p = ix.proj.data() + (size_t) v * r;
            double approx = 0.0;
            for (int32_t j = 0; j < r; j++) approx += (double) p[j] * hq[j];
            const double rb = ix.res_norm[v] * hperp;
            const double ub = approx + rb + (std::fabs(approx) + rb) * slack
                            + projection_error(v);
            ix.ub[v] = ub;
            ix.ub_f[v] = merlin_detail::ceil_f32(ub);
            if (approx > best_approx) { best_approx = approx; v_seed = v; }
        }
    }

    // Seed best with one exact fdot() on the strongest Stage-1 candidate.
    // A valid upper bound below that score cannot beat or tie it.
    double best = fdot(v_seed, h);
    uint32_t best_v = v_seed;
    // Match an ascending brute-force scan: ignore NaN and keep row 0 if
    // every score is NaN or -infinity. Positive infinity can win or tie.
    if (std::isnan(best) || best == -HUGE_VAL) {
        best = -HUGE_VAL;
        best_v = 0;
    }
    uint64_t evals = 1;
    const auto finish = [&](uint32_t v) -> int32_t {
        if (n_stage1) *n_stage1 = (double) V;
        if (n_evals) *n_evals = (double) evals;
        return (int32_t) v;
    };
    // Once a reference dot overflows to +inf, finite mathematical bounds
    // cannot exclude an overflow tie. Check lower IDs in reference order.
    const auto finish_pos_inf = [&](uint32_t v) -> int32_t {
        for (uint32_t i = 0; i < v; i++) {
            evals++;
            if (fdot(i, h) == HUGE_VAL) return finish(i);
        }
        return finish(v);
    };
    if (best == HUGE_VAL) return finish_pos_inf(v_seed);

    // Collect only rows whose conservative fp32 UB can reach best.
    const float thresh = merlin_detail::floor_f32(best);
    uint32_t n_cand = 0;
#if defined(MERLIN_X86_AVX2_DISPATCH) || defined(MERLIN_X86_AVX2_STATIC)
    if (merlin_detail::has_avx2_fma()) {
        n_cand = merlin_detail::filter_ub_avx2(ix.ub_f.data(), V, thresh, ix.cand_buf.data());
    } else
#endif
#if defined(MERLIN_X86_SSE2)
    {
        n_cand = merlin_detail::filter_ub_sse2(ix.ub_f.data(), V, thresh, ix.cand_buf.data());
    }
#else
    {
        const float * ubf = ix.ub_f.data();
        uint32_t * out = ix.cand_buf.data();
        for (uint32_t v = 0; v < V; v++) {
            if (!(ubf[v] < thresh)) out[n_cand++] = v;
        }
    }
#endif

    // Filter out v_seed (already evaluated) and refine exact fp64 UBs only for survivors.
    uint32_t * cand = ix.cand_buf.data();
    uint32_t kept = 0;
    double lo = HUGE_VAL, hi = -HUGE_VAL;
    for (uint32_t i = 0; i < n_cand; i++) {
        const uint32_t v = cand[i];
        if (v == v_seed) continue;
        double ub = use_fp32_stage1
            ? merlin_detail::exact_row_ub(ix.proj.data() + (size_t) v * r, r, hq,
                                          ix.res_norm[v], hperp, slack, projection_error(v))
            : ix.ub[v];
        // An unordered bound proves nothing. Score the row as unbounded,
        // and keep NaN out of the sort comparator and bucket arithmetic.
        if (std::isnan(ub)) ub = HUGE_VAL;
        if (ub < best) continue;
        ix.ub[v] = ub;
        cand[kept++] = v;
        lo = std::min(lo, ub);
        hi = std::max(hi, ub);
    }

    if (kept <= 4096) {
        // Common regime (~0..50 survivors): sort descending by exact UB (lowest v on tie).
        std::sort(cand, cand + kept, [&](uint32_t a, uint32_t b) {
            return ix.ub[a] > ix.ub[b] || (ix.ub[a] == ix.ub[b] && a < b);
        });
        for (uint32_t i = 0; i < kept; i++) {
            const uint32_t v = cand[i];
            if (ix.ub[v] < best) break; // all remaining survivors have UB <= ix.ub[v] < best
            const double s = fdot(v, h);
            evals++;
            if (s == HUGE_VAL) return finish_pos_inf(v);
            if (s > best || (s == best && v < best_v)) {
                best = s;
                best_v = v;
            }
        }
    } else if (!std::isfinite(lo) || !std::isfinite(hi) || hi <= lo) {
        for (uint32_t i = 0; i < kept; i++) {
            const uint32_t v = cand[i];
            if (ix.ub[v] < best) continue;
            const double s = fdot(v, h);
            evals++;
            if (s == HUGE_VAL) return finish_pos_inf(v);
            if (s > best || (s == best && v < best_v)) {
                best = s;
                best_v = v;
            }
        }
    } else {
        // Isotropic / high-survivor regime: O(kept) zero-alloc 4096-bucket counting sort.
        const double width = (hi - lo) / 4096.0 + 1e-300;
        const double inv_width = 1.0 / width;
        auto bucket_of = [&](double u) -> int {
            const double t = (u - lo) * inv_width;
            if (!(t > 0.0)) return 0;
            if (t >= 4095.0) return 4095;
            return (int) t;
        };
        std::fill(ix.start.begin(), ix.start.end(), 0);
        for (uint32_t i = 0; i < kept; i++) {
            ix.start[bucket_of(ix.ub[cand[i]]) + 1]++;
        }
        for (int b = 0; b < 4096; b++) ix.start[b + 1] += ix.start[b];
        std::copy(ix.start.begin(), ix.start.begin() + 4096, ix.pos_buf.begin());
        for (uint32_t i = 0; i < kept; i++) {
            const uint32_t v = cand[i];
            ix.rows[ix.pos_buf[bucket_of(ix.ub[v])]++] = v;
        }
        for (int b = 4095; b >= 0; b--) {
            // Buckets give an approximate ordering only. A reconstructed
            // edge can round below a bound in the bucket, so prune by row.
            for (uint32_t i = ix.start[b]; i < ix.start[b + 1]; i++) {
                const uint32_t v = ix.rows[i];
                if (ix.ub[v] < best) continue;
                const double s = fdot(v, h);
                evals++;
                if (s == HUGE_VAL) return finish_pos_inf(v);
                if (s > best || (s == best && v < best_v)) {
                    best = s;
                    best_v = v;
                }
            }
        }
    }

    return finish(best_v);
}
