// Unit tests for merlin_head.h — the 2-stage Cauchy-Schwarz exact greedy
// lm_head pruner. The contract under test: argmax over the screened subset
// is IDENTICAL to brute-force argmax over all V rows, for the same dot
// arithmetic, including tie-breaking to the lowest index. Pruning power is
// asserted only on low-rank-plus-noise weights (the regime the sketch is
// built for); isotropic weights must still be correct, just slower.
#include "merlin_head.h"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

static double dot_f64(uint32_t v, const float * h, const std::vector<float> & W,
                      int32_t d) {
    const float * w = W.data() + (size_t) v * d;
    double s = 0.0;
    for (int32_t i = 0; i < d; i++) s += (double) w[i] * (double) h[i];
    return s;
}

// brute-force argmax, strictly-greater => lowest index wins ties
static int32_t brute(const std::vector<float> & W, uint32_t V, int32_t d,
                     const std::vector<float> & h) {
    double best = -HUGE_VAL;
    uint32_t bv = 0;
    for (uint32_t v = 0; v < V; v++) {
        const double s = dot_f64(v, h.data(), W, d);
        if (s > best) { best = s; bv = v; }
    }
    return (int32_t) bv;
}

// Random orthonormal d x r basis via Gram-Schmidt, stored row-major as
// r vectors of length d (matches merlin_index_build's Q layout).
static std::vector<float> rand_orthonormal(int32_t d, int32_t r,
                                           std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<std::vector<double>> q(r, std::vector<double>(d));
    for (int32_t j = 0; j < r; j++) {
        for (int32_t i = 0; i < d; i++) q[j][i] = nd(rng);
        for (int32_t k = 0; k < j; k++) {
            double s = 0;
            for (int32_t i = 0; i < d; i++) s += q[j][i] * q[k][i];
            for (int32_t i = 0; i < d; i++) q[j][i] -= s * q[k][i];
        }
        double n = 0;
        for (int32_t i = 0; i < d; i++) n += q[j][i] * q[j][i];
        n = std::sqrt(n);
        for (int32_t i = 0; i < d; i++) q[j][i] /= n;
    }
    std::vector<float> Q((size_t) r * d);
    for (int32_t j = 0; j < r; j++)
        for (int32_t i = 0; i < d; i++) Q[(size_t) j * d + i] = (float) q[j][i];
    return Q;
}

// h concentrated near col(Q) — the regime where the residual bound is
// tight (hidden states of a real lm_head live near the weight row space).
static std::vector<float> make_h(int32_t d, int32_t r,
                                 const std::vector<float> & Q, float perp,
                                 std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> h(d, 0.f);
    for (int32_t j = 0; j < r; j++) {
        const float a = nd(rng);
        const float * q = Q.data() + (size_t) j * d;
        for (int32_t i = 0; i < d; i++) h[i] += a * q[i];
    }
    for (auto & x : h) x += perp * nd(rng);
    return h;
}

// W = C * Q^T + noise: rows live mostly in col(Q) -> tight residual bounds.
static std::vector<float> make_lowrank(uint32_t V, int32_t d, int32_t r,
                                       const std::vector<float> & Q,
                                       float noise, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    std::vector<float> W((size_t) V * d, 0.f);
    std::vector<float> C((size_t) V * r);
    for (auto & x : C) x = nd(rng);
    for (uint32_t v = 0; v < V; v++) {
        float * w = W.data() + (size_t) v * d;
        for (int32_t j = 0; j < r; j++) {
            const float c = C[(size_t) v * r + j];
            const float * q = Q.data() + (size_t) j * d;
            for (int32_t i = 0; i < d; i++) w[i] += c * q[i];
        }
        for (int32_t i = 0; i < d; i++) w[i] += noise * ud(rng);
    }
    return W;
}

int main() {
    std::mt19937 rng(20261217);
    std::normal_distribution<float> nd(0.f, 1.f);

    // 1. Low-rank parity + pruning: many shapes, fp64 dots.
    for (int trial = 0; trial < 40; trial++) {
        const uint32_t V = 2000 + (trial % 7) * 1500;
        const int32_t d = 64 + (trial % 5) * 64;
        const int32_t r = 4 + (trial % 4) * 4;
        auto Q = rand_orthonormal(d, r, rng);
        auto W = make_lowrank(V, d, r, Q, 0.02f, rng);
        auto h = make_h(d, r, Q, 0.05f, rng);
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        double s1 = 0, ev = 0;
        const int32_t got = merlin_argmax(ix, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); },
            &s1, &ev);
        const int32_t want = brute(W, V, d, h);
        assert(got == want);
        if (trial < 3)
            fprintf(stderr, "trial%d V=%u d=%d r=%d stage2 evals=%.0f (%.1f%%)\n",
                   trial, V, d, r, ev, 100.0 * ev / V);
        assert(ev < V / 4); // screening must skip the vast majority
    }

    // 2. Adversarial: winner is a pure-residual row (zero projection onto
    //    col(Q)) whose exact score still wins — the CS residual bound must
    //    keep it alive.
    {
        const uint32_t V = 4000; const int32_t d = 96; const int32_t r = 8;
        auto Q = rand_orthonormal(d, r, rng);
        auto W = make_lowrank(V, d, r, Q, 0.005f, rng);
        auto h = make_h(d, r, Q, 0.05f, rng);
        // h_perp = component of h orthogonal to col(Q): the direction a
        // pure-residual row can exploit. u = unit(h_perp).
        std::vector<double> hp(d, 0.0);
        for (int32_t i = 0; i < d; i++) hp[i] = h[i];
        for (int32_t j = 0; j < r; j++) {
            double s = 0;
            for (int32_t i = 0; i < d; i++) s += (double) h[i] * Q[(size_t) j * d + i];
            for (int32_t i = 0; i < d; i++) hp[i] -= s * Q[(size_t) j * d + i];
        }
        double hn = 0;
        for (int32_t i = 0; i < d; i++) hn += hp[i] * hp[i];
        hn = std::sqrt(hn);
        assert(hn > 1e-6);
        // Best score among the ordinary rows; winner must beat it 3x.
        double M = -HUGE_VAL;
        for (uint32_t v = 0; v < V - 1; v++)
            M = std::max(M, dot_f64(v, h.data(), W, d));
        const uint32_t win = V - 1;
        float * w = W.data() + (size_t) win * d;
        const double gamma = (3.0 * std::fabs(M) + 1.0) / hn; // score_win = gamma*hn > M
        for (int32_t i = 0; i < d; i++) w[i] = (float) (gamma * hp[i] / hn);
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        const int32_t got = merlin_argmax(ix, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); });
        assert(got == (int32_t) win);
    }

    // 3. Exact ties: duplicate rows must resolve to the lowest index.
    {
        const uint32_t V = 500; const int32_t d = 32; const int32_t r = 4;
        auto Q = rand_orthonormal(d, r, rng);
        auto W = make_lowrank(V, d, r, Q, 0.001f, rng);
        auto h = make_h(d, r, Q, 0.05f, rng);
        for (int32_t i = 0; i < d; i++) {
            W[(size_t) 100 * d + i] = 10.f * h[i];
            W[(size_t) 300 * d + i] = 10.f * h[i];
        }
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        const int32_t got = merlin_argmax(ix, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); });
        assert(got == 100); // lowest index among tied maxima
    }

    // 4. fp32 dots: parity holds when dot() matches reference arithmetic.
    {
        const uint32_t V = 8000; const int32_t d = 128; const int32_t r = 8;
        auto Q = rand_orthonormal(d, r, rng);
        auto W = make_lowrank(V, d, r, Q, 0.005f, rng);
        auto h = make_h(d, r, Q, 0.05f, rng);
        auto fd = [&](uint32_t v, const float * hh) -> double {
            const float * w = W.data() + (size_t) v * d;
            float s = 0.f;
            for (int32_t i = 0; i < d; i++) s += w[i] * hh[i];
            return (double) s;
        };
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        float best = -HUGE_VALF; uint32_t bv = 0;
        for (uint32_t v = 0; v < V; v++) {
            const float * w = W.data() + (size_t) v * d;
            float s = 0.f;
            for (int32_t i = 0; i < d; i++) s += w[i] * h[i];
            if (s > best) { best = s; bv = v; }
        }
        const int32_t got = merlin_argmax(ix, h.data(), fd);
        assert(got == (int32_t) bv);
    }

    // 5. Degenerate inputs: all-zero weights and hidden state.
    {
        const uint32_t V = 100; const int32_t d = 8; const int32_t r = 2;
        auto Q = rand_orthonormal(d, r, rng);
        std::vector<float> W((size_t) V * d, 0.f), h(d, 0.f);
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        const int32_t got = merlin_argmax(ix, h.data(),
            [&](uint32_t, const float *) { return 0.0; });
        assert(got == 0); // all ties -> lowest index
    }

    // 6. Isotropic full-rank weights: correctness only (pruning degrades
    //    gracefully — residuals are large so most rows survive).
    {
        const uint32_t V = 3000; const int32_t d = 96; const int32_t r = 8;
        auto Q = rand_orthonormal(d, r, rng);
        std::vector<float> W((size_t) V * d), h(d);
        for (auto & x : W) x = nd(rng);
        for (auto & x : h) x = nd(rng);
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        double ev = 0;
        const int32_t got = merlin_argmax(ix, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); },
            nullptr, &ev);
        assert(got == brute(W, V, d, h));
        fprintf(stderr, "isotropic: stage2 evals=%.0f (%.0f%% of V) — correct, unpruned\n",
               ev, 100.0 * ev / V);
    }

    // 7. Production vocab sanity: real V=248320 with d=512, r=32 — same
    //    V*r sketch bytes as the Qwen3.5-4B lm_head (~32 MB), kept small
    //    enough for `make test`. Full d=4096 shape validated separately:
    //    stage2 evals=3 of 248320 on low-rank+noise weights.
    {
        const uint32_t V = 248320; const int32_t d = 512; const int32_t r = 32;
        auto Q = rand_orthonormal(d, r, rng);
        auto W = make_lowrank(V, d, r, Q, 0.005f, rng);
        auto h = make_h(d, r, Q, 0.05f, rng);
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        double s1 = 0, ev = 0;
        const int32_t got = merlin_argmax(ix, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); },
            &s1, &ev);
        assert(got == brute(W, V, d, h));
        fprintf(stderr, "prod shape V=%u d=%d r=%d: stage2 evals=%.0f (%.3f%% of rows)\n",
               V, d, r, ev, 100.0 * ev / V);
        assert(ev < V / 20); // must prune ~95%+ of full dots
    }

    // 8. SIMD boundaries & tail shapes: V and r spanning non-multiples of 4/8,
    //    including specialized r=16/r=32, r=1/2/3/5/7/15/17/29/33/64/65, and
    //    V=1/2/3/7/8/9/15/16/17/31/32/33/63/64/65/129.
    {
        const uint32_t Vs[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129};
        const int32_t rs[] = {1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 29, 31, 32, 33, 64, 65};
        for (int32_t r : rs) {
            const int32_t d = std::max<int32_t>(r + 8, 72);
            auto Q = rand_orthonormal(d, r, rng);
            for (uint32_t V : Vs) {
                auto W = make_lowrank(V, d, r, Q, 0.01f, rng);
                auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
                // Check numerical parity of proj and res_norm against naive fp64 reference.
                for (uint32_t v = 0; v < std::min<uint32_t>(V, 9); v++) {
                    const float * w = W.data() + (size_t) v * d;
                    double w2 = 0.0, p2 = 0.0;
                    for (int32_t i = 0; i < d; i++) w2 += (double) w[i] * (double) w[i];
                    for (int32_t j = 0; j < r; j++) {
                        double s = 0.0;
                        for (int32_t i = 0; i < d; i++)
                            s += (double) w[i] * (double) Q[(size_t) j * d + i];
                        assert(std::fabs((double) ix.proj[(size_t) v * r + j] - (double) (float) s) <= 1e-4 * (1.0 + std::fabs(s)));
                        p2 += s * s;
                    }
                    const double ref_rn = std::sqrt(std::max(0.0, w2 - p2));
                    assert(std::fabs(ix.res_norm[v] - ref_rn) <= 1e-5 * (1.0 + ref_rn));
                }
                for (int q_idx = 0; q_idx < 3; q_idx++) {
                    auto h = make_h(d, r, Q, 0.05f, rng);
                    const int32_t got = merlin_argmax(ix, h.data(),
                        [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); });
                    assert(got == brute(W, V, d, h));
                }
            }
        }
    }

    // 9. Strictly negative scores + multi-way ties spanning SIMD lanes and tails.
    {
        const uint32_t V = 135; const int32_t d = 48; const int32_t r = 16;
        auto Q = rand_orthonormal(d, r, rng);
        auto h = make_h(d, r, Q, 0.05f, rng);
        std::vector<float> W((size_t) V * d);
        for (uint32_t v = 0; v < V; v++) {
            const float scale = -(2.0f + (float) (v % 17));
            for (int32_t i = 0; i < d; i++) W[(size_t) v * d + i] = scale * h[i];
        }
        // Plant exact tied negative maxima across lane boundaries (7, 8, 31, 32, 134).
        for (uint32_t idx : {7u, 8u, 31u, 32u, 134u}) {
            for (int32_t i = 0; i < d; i++) W[(size_t) idx * d + i] = -0.5f * h[i];
        }
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        const int32_t got = merlin_argmax(ix, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); });
        assert(got == 7);
    }

    // 10. Adversarial near-complete cancellation in <proj_v, hq> + extreme scale fallback.
    {
        const uint32_t V = 256; const int32_t d = 64; const int32_t r = 32;
        auto Q = rand_orthonormal(d, r, rng);
        std::vector<float> W((size_t) V * d, 0.f), h(d, 0.f);
        for (int32_t j = 0; j < r; j++) {
            const float c = (j & 1) ? 1000.f : -1000.f;
            for (int32_t i = 0; i < d; i++) h[i] += 100.f * Q[(size_t) j * d + i];
            for (uint32_t v = 0; v < V; v++) {
                float coeff = c + (j == 0 ? 1e-4f * (float) v : 0.f);
                for (int32_t i = 0; i < d; i++) W[(size_t) v * d + i] += coeff * Q[(size_t) j * d + i];
            }
        }
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        const int32_t got = merlin_argmax(ix, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); });
        assert(got == brute(W, V, d, h));

        // Extreme scale (triggers fp64 Stage-1 fallback when max_abs_hq > 1e15).
        std::vector<float> h_big(d);
        for (int32_t i = 0; i < d; i++) h_big[i] = h[i] * 1e14f;
        const int32_t got_big = merlin_argmax(ix, h_big.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); });
        assert(got_big == brute(W, V, d, h_big));
    }

    // 11. Lazy scratch init (read_index-style struct without calling merlin_index_build)
    //     and external mutation of ix.res_norm between queries.
    {
        const uint32_t V = 513; const int32_t d = 64; const int32_t r = 16;
        auto Q = rand_orthonormal(d, r, rng);
        auto W = make_lowrank(V, d, r, Q, 0.01f, rng);
        auto built = merlin_index_build(W.data(), V, d, r, Q.data());
        MerlinHead raw;
        raw.d = built.d; raw.r = built.r; raw.V = built.V;
        raw.q = built.q; raw.proj = built.proj; raw.res_norm = built.res_norm;
        // Leave raw.ub, raw.rows, raw.start, raw.proj_norm_f empty as read_index/caller might.
        auto h = make_h(d, r, Q, 0.05f, rng);
        const int32_t got = merlin_argmax(raw, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); });
        assert(got == brute(W, V, d, h));
        // Mutating res_norm directly must take effect immediately on the next query.
        raw.res_norm[V - 1] = 1e6;
        const int32_t got2 = merlin_argmax(raw, h.data(),
            [&](uint32_t v, const float * hh) {
                return v == V - 1 ? 1e9 : dot_f64(v, hh, W, d);
            });
        assert(got2 == (int32_t) (V - 1));
    }

    // 12. High-survivor isotropic regime with V > 4096 (exercises >4096 bucket fallback).
    {
        const uint32_t V = 6000; const int32_t d = 96; const int32_t r = 16;
        auto Q = rand_orthonormal(d, r, rng);
        std::vector<float> W((size_t) V * d), h(d);
        for (auto & x : W) x = nd(rng);
        for (auto & x : h) x = nd(rng);
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        double ev = 0;
        const int32_t got = merlin_argmax(ix, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); },
            nullptr, &ev);
        assert(got == brute(W, V, d, h));
        fprintf(stderr, "isotropic V=%u: stage2 evals=%.0f (%.0f%% of V) — exact\n",
                V, ev, 100.0 * ev / V);
    }

    // 13. A finite hq component can round to zero in FP32 while its
    //     contribution to the dot is significant. Exercise full SIMD
    //     blocks as well as a vocabulary smaller than a single block.
    for (uint32_t V : {2u, 9u}) {
        constexpr int32_t r = 16, d = 4 * r;
        std::vector<float> Q(r * d), h(d), W((size_t) V * d);
        for (int32_t j = 0; j < r; j++) {
            h[4 * j] = 0x1p-149f;
            for (int32_t k = 0; k < 4; k++) Q[j * d + 4 * j + k] = 0.5f;
        }
        std::fill_n(W.data(), d, 0x1.8p121f);
        std::fill_n(W.data() + d, d, 0x1p122f);
        auto ix = merlin_index_build(W.data(), V, d, r, Q.data());
        assert(brute(W, V, d, h) == 1);
        assert(merlin_argmax(ix, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); }) == 1);
    }

    // 14. The strongest approximate row need not have an ordered score.
    //     A positive infinity, unlike a NaN, can win and tie.
    {
        const float Q[] = {1.0f, 0.0f}, h[] = {1.0f, 1.0f};
        const float W[] = {1.0f, 0.0f, 2.0f, 0.0f};
        auto ix = merlin_index_build(W, 2, 2, 1, Q);
        const double nan = NAN, inf = HUGE_VAL;
        const auto argmax = [&](double a, double b) {
            const double scores[] = {a, b};
            return merlin_argmax(ix, h, [&](uint32_t v, const float *) { return scores[v]; });
        };
        assert(argmax(1.0, nan) == 0);
        assert(argmax(nan, nan) == 0);
        assert(argmax(-inf, -inf) == 0);
        ix.res_norm[0] = ix.res_norm[1] = inf;
        assert(argmax(1.0, inf) == 1);
        assert(argmax(inf, inf) == 0);
    }

    // 15. An unordered upper bound must never hide a winner, including
    //     when there are enough other candidates to trigger bucketing.
    for (uint32_t V : {9u, 4100u}) {
        const float Q[] = {1.0f, 0.0f};
        const std::vector<float> h = {1.0f, 1.0f};
        std::vector<float> W(V * 2);
        W[1] = 64.0f;
        for (uint32_t v = 1; v < V; v++) {
            W[v * 2] = 1.0f + (float) (v % 2);
            W[v * 2 + 1] = 10.0f + (float) (v % 3);
        }
        auto ix = merlin_index_build(W.data(), V, 2, 1, Q);
        ix.res_norm[0] = NAN;
        assert(merlin_argmax(ix, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, 2); }) ==
            brute(W, V, 2, h));
    }

    // 16. Same-size projection edits can reuse the index after explicit
    //     invalidation; the next query must see norms for the new rows.
    {
        const float Q[] = {1.0f}, h[] = {1.0f}, W[] = {1.0f, 2.0f};
        auto ix = merlin_index_build(W, 2, 1, 1, Q);
        const auto fdot = [&](uint32_t v, const float *) { return (double) ix.proj[v]; };
        assert(merlin_argmax(ix, h, fdot) == 1);
        ix.proj[0] = 100.0f;
        ix.invalidate_proj_norms();
        assert(merlin_argmax(ix, h, fdot) == 0);
        assert(ix.proj_norm_f[0] == 100.0f);
    }

    // 17. Cancellation can hide a real score in the rounded sketch.
    //     Exercise both the FP32 screen with refinement and the FP64 fallback.
    {
        constexpr int32_t d = 8, r = 2;
        const float Q[] = {0.5f, 0.5f, 0.5f, 0.5f, 0, 0, 0, 0,
                           0, 0, 0, 0, 0.5f, 0.5f, 0.5f, 0.5f};
        for (float scale : {1.0f, 0x1p60f}) {
            const std::vector<float> h = {scale / 2, scale / 2, scale / 2, scale / 2,
                                         -scale / 2, -scale / 2, -scale / 2, -scale / 2};
            for (bool tie : {false, true}) {
                std::vector<float> W(2 * d);
                float * cancelling = W.data() + (tie ? 0 : d);
                std::fill_n(cancelling, d, 1.0f);
                cancelling[0] = 1.0f + 0x1p-23f;
                W[tie ? d : 0] = tie ? 0x1p-23f : 0x1p-25f;
                auto ix = merlin_index_build(W.data(), 2, d, r, Q);
                assert(brute(W, 2, d, h) == (tie ? 0 : 1));
                assert(merlin_argmax(ix, h.data(),
                    [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, d); }) ==
                    brute(W, 2, d, h));
            }
        }
    }

    // 18. A real FP32 overflow can tie despite finite FP64 sketch bounds.
    {
        const float Q[] = {1.0f}, h[] = {1e20f}, W[] = {1e30f, 2e30f};
        auto ix = merlin_index_build(W, 2, 1, 1, Q);
        const auto fp32_dot = [&](uint32_t v, const float * hh) {
            const float score = W[v] * hh[0];
            return (double) score;
        };
        assert(fp32_dot(0, h) == HUGE_VAL && fp32_dot(1, h) == HUGE_VAL);
        assert(merlin_argmax(ix, h, fp32_dot) == 0);
    }

    // 19. Subtracting near-equal squared norms must not erase a residual.
    // Exercise cancellation in the indexed weight and in the query.
    for (bool query_cancellation : {false, true}) {
        const float Q[] = {1.0f, 0.0f};
        const std::vector<float> h = query_cancellation
            ? std::vector<float>{1.0f, 0x1p-30f} : std::vector<float>{0.0f, 1.0f};
        const std::vector<float> W = query_cancellation
            ? std::vector<float>{0.0f, 0.5f, 0.0f, 1.0f}
            : std::vector<float>{0.0f, 0x1p-31f, 1.0f, 0x1p-30f};
        auto ix = merlin_index_build(W.data(), 2, 2, 1, Q);
        assert(brute(W, 2, 2, h) == 1);
        assert(merlin_argmax(ix, h.data(),
            [&](uint32_t v, const float * hh) { return dot_f64(v, hh, W, 2); }) == 1);
    }

    fprintf(stderr, "merlin_head: all tests passed\n");
    return 0;
}
