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
//     Rows are visited in decreasing UB order (bucketed counting sort,
//     O(V), no full sort); the scan stops at the first bound that cannot
//     reach the best exact score.
//
//   Stage 2 (exact):   fdot() runs ONLY for surviving rows — the ~10-50
//     rows that can still win — reading ~30 MB + survivors instead of
//     ~350 MB per step.
//
// Correctness contract: the returned argmax is identical to brute-force
// argmax over all V rows PROVIDED pdot()/fdot() reproduce the reference
// engine's per-row arithmetic bit-for-bit (the ggml op plugs in the same
// quantized dot kernel llama.cpp uses — that is what makes parity 0-ULP,
// not approximate). Ties resolve to the lowest row index, matching
// argmax_f32. temperature > 0 callers bypass this path entirely.
//
// Pruning power depends on spectral decay: low-rank-plus-noise weights
// prune to tens of rows; isotropic full-rank weights degrade gracefully
// to near-full evaluation (still correct, just not faster).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct MerlinHead {
    int32_t  d = 0;
    int32_t  r = 0;   // sketch rank
    uint32_t V = 0;
    std::vector<float>  proj;      // V*r row-major: w_v . Q
    std::vector<float>  q;         // d*r row-major sketch basis (columns orthonormal)
    std::vector<double> res_norm;  // ||w_v - proj_v Q^T|| per row
    // Per-query scratch (single-threaded worker): UB per row, rows grouped
    // into UB buckets, bucket offsets. Sized at build, reused per token.
    std::vector<double>   ub;
    std::vector<uint32_t> rows;
    std::vector<uint32_t> start;
};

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
    std::vector<double> acc(r);
    for (uint32_t v = 0; v < V; v++) {
        const float * w = row_at(v);
        double w2 = 0.0;
        for (int32_t i = 0; i < d; i++) w2 += (double) w[i] * (double) w[i];
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int32_t j = 0; j < r; j++) {
            const float * q = Q + (size_t) j * d; // q_j as d-vector
            double s = 0.0;
            for (int32_t i = 0; i < d; i++) s += (double) w[i] * (double) q[i];
            acc[j] = s;
            ix.proj[(size_t) v * r + j] = (float) s;
        }
        // For orthonormal Q: ||resid||^2 = ||w||^2 - ||proj||^2 exactly.
        double p2 = 0.0;
        for (int32_t j = 0; j < r; j++) p2 += acc[j] * acc[j];
        ix.res_norm[v] = std::sqrt(std::max(0.0, w2 - p2));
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
    const float * Q = ix.q.data();

    // hq_j = <h, q_j>; for orthonormal Q, ||h||^2 = ||hq||^2 + ||h_perp||^2.
    std::vector<double> hq(r, 0.0);
    double h2 = 0.0;
    for (int32_t i = 0; i < d; i++) h2 += (double) h[i] * (double) h[i];
    for (int32_t j = 0; j < r; j++) {
        const float * q = Q + (size_t) j * d;
        double s = 0.0;
        for (int32_t i = 0; i < d; i++) s += (double) h[i] * (double) q[i];
        hq[j] = s;
    }
    double hq2 = 0.0;
    for (int32_t j = 0; j < r; j++) hq2 += hq[j] * hq[j];
    const double hperp = std::sqrt(std::max(0.0, h2 - hq2));

    // Slack covering fp32-class error in both the sketch dot and the
    // residual bound, applied to |approx| + bound scale.
    const double slack = 8.0 * (double) d * 1.1920929e-7;

    double lo = HUGE_VAL, hi = -HUGE_VAL;
    for (uint32_t v = 0; v < V; v++) {
        const float * p = ix.proj.data() + (size_t) v * r;
        double approx = 0.0;
        for (int32_t j = 0; j < r; j++) approx += (double) p[j] * hq[j];
        const double rb = ix.res_norm[v] * hperp;
        const double ub = approx + rb + (std::fabs(approx) + rb) * slack;
        ix.ub[v] = ub;
        lo = std::min(lo, ub);
        hi = std::max(hi, ub);
    }

    // Counting-sort rows into 4096 equal-width UB buckets (descending scan).
    const double width = (hi - lo) / 4096.0 + 1e-300;
    std::fill(ix.start.begin(), ix.start.end(), 0);
    for (uint32_t v = 0; v < V; v++) {
        int b = (int) ((ix.ub[v] - lo) / width);
        ix.start[std::clamp(b, 0, 4095) + 1]++;
    }
    for (int b = 0; b < 4096; b++) ix.start[b + 1] += ix.start[b];
    {
        std::vector<uint32_t> pos(ix.start.begin(), ix.start.end() - 1);
        for (uint32_t v = 0; v < V; v++) {
            int b = std::clamp((int) ((ix.ub[v] - lo) / width), 0, 4095);
            ix.rows[pos[b]++] = v;
        }
    }

    double best = -HUGE_VAL;
    uint32_t best_v = 0;
    uint32_t evals = 0;
    // Scan buckets top-down; a bucket's upper edge bounds every row inside.
    for (int b = 4095; b >= 0; b--) {
        const double edge = lo + (double) (b + 1) * width;
        if (evals && edge < best) break;
        for (uint32_t i = ix.start[b]; i < ix.start[b + 1]; i++) {
            const uint32_t v = ix.rows[i];
            if (ix.ub[v] < best) continue; // this row cannot tie or win
            const double s = fdot(v, h);
            evals++;
            if (s > best || (s == best && v < best_v)) {
                best = s;
                best_v = v;
            }
        }
    }
    if (n_stage1) *n_stage1 = (double) V;
    if (n_evals) *n_evals = (double) evals;
    return (int32_t) best_v;
}
