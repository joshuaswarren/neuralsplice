// Adapted from llama.blood (Hemant), MIT; see LICENSE.llama.blood.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Must match shared_prefix.hpp. K/V prefix stride is in tokens and rounded to
// eight; values in padded slots are zero. Only prefix_len tokens enter softmax.
struct Params {
    uint prefix_len, prefix_stride, tail_stride, agents, kv_heads;
    uint heads, head_dim, prefix_parts, agent_base;
    float scale;
};
constant uint CHUNK = 512;
constant uint ATTN_TILE = 8;    // rows and columns of a simdgroup_matrix
constant uint ATTN_SIMD = 32;   // threads, tokens, and output columns per simdgroup
constant float LOG2E = 1.4426950408889634f;

// Shared-prefix attention: attn_prefix_b8, attn_prefix_b1, attn_tail, attn_merge.
//
// Partitions store running maxima in base-2 log scale (m * log2(e)) in internal
// scratch part_ms.x so all three passes use single-cycle hardware exp2() while
// preserving the exact final float32 attention output.
//
// For B = 8 (attn_prefix_b8), each threadgroup handles up to 2 query heads
// (16 rows = 2 matrix row tiles) of one KV head and one 512-token chunk:
//   - grid.y = kv_heads * 2 (for R = 4: pairs {0,1} and {2,3}; for R = 3:
//     pair {0,1} and singleton {2}), doubling grid parallelism for short
//     prefixes while halving live matrix tiles and threadgroup SRAM.
//   - At D = 128, static threadgroup SRAM drops from 18,944 B (1 TG/core) to
//     9,728 B (3 TG/core), and explicit SSA matrix/score registers eliminate
//     all thread-private stack allocas (176 B -> 0 B).
//   - Score rows are padded (+8 floats) to avoid 8-way SRAM bank conflicts.
//   - On full 128-token blocks, QK^T overlaps with the previous block's PV
//     before the uniform barrier guarding writes to s[].

template <uint R, uint D>
[[max_total_threads_per_threadgroup(D)]]
kernel void attn_prefix_b8(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ms [[buffer(4)]],
    constant Params &p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint B = 8;
    constexpr uint SG = D / ATTN_SIMD;          // 2 (D=64) or 4 (D=128)
    constexpr uint WT = ATTN_SIMD / ATTN_TILE;  // 4
    constexpr uint BLOCK = SG * ATTN_SIMD;      // 64 or 128
    constexpr uint S_STRIDE = BLOCK + 8;        // 72 or 136 (bank-conflict-free)
    constexpr uint M_MAX = 16;                  // 2 query heads * 8 agents

    threadgroup float s[M_MAX * S_STRIDE];
    threadgroup float rescale[M_MAX * ATTN_TILE];
    threadgroup float sg_top[SG][M_MAX];
    threadgroup float sg_z[SG][M_MAX];

    const uint g = tg.y >> 1;
    const uint pair_idx = tg.y & 1u;
    const uint h0 = pair_idx * 2u;
    // Uniform across the threadgroup: true for both halves of R=4 and pair 0 of R=3.
    const bool two_heads = (R == 4) || (pair_idx == 0u);
    const uint m_active = two_heads ? 16u : 8u;

    const uint start = tg.z * CHUNK;
    const uint n = min(CHUNK, p.prefix_len - start);
    const uint agent_step = p.heads * D;
    const uint a0 = p.agent_base + tg.x * B;

    q += (a0 * p.heads + g * R + h0) * D;
    part_o += ((tg.z * p.agents + a0) * p.heads + g * R + h0) * D;
    part_ms += (tg.z * p.agents + a0) * p.heads + g * R + h0;
    k += (ulong(g) * p.prefix_stride + start) * D;
    v += (ulong(g) * p.prefix_stride + start) * D;

    for (uint i = tid; i < M_MAX * ATTN_TILE; i += D) rescale[i] = 0.0f;
    float m_cur = -FLT_MAX;
    float z_cur = 0.0f;

    simdgroup_float8x8 o00(0.0f), o01(0.0f), o02(0.0f), o03(0.0f);
    simdgroup_float8x8 o10(0.0f), o11(0.0f), o12(0.0f), o13(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float scale_log2e = p.scale * LOG2E;
    const uint last = (n - 1) / BLOCK * BLOCK;
    threadgroup float *own = s + sg * ATTN_SIMD;

    for (uint t0 = 0; t0 <= last; t0 += BLOCK) {
        const uint used = min(BLOCK, n - t0);
        const uint tiles = (used + ATTN_TILE - 1) / ATTN_TILE;
        const uint first = sg * WT;

        // 1. QK^T. Full blocks (uniform condition) overlap K/Q loads and MMAs
        //    with the prior block's PV before syncing to overwrite s[].
        if (used == BLOCK) {
            simdgroup_float8x8 a00(0.0f), a01(0.0f), a02(0.0f), a03(0.0f);
            simdgroup_float8x8 a10(0.0f), a11(0.0f), a12(0.0f), a13(0.0f);
            const device half *kt_base = k + (t0 + first * ATTN_TILE) * D;
            for (uint d = 0; d < D; d += ATTN_TILE) {
                simdgroup_half8x8 k0, k1, k2, k3;
                simdgroup_float8x8 qt0;
                simdgroup_load(k0, kt_base +  0 * D + d, D, ulong2(0), true);
                simdgroup_load(k1, kt_base +  8 * D + d, D, ulong2(0), true);
                simdgroup_load(k2, kt_base + 16 * D + d, D, ulong2(0), true);
                simdgroup_load(k3, kt_base + 24 * D + d, D, ulong2(0), true);
                simdgroup_load(qt0, q + d, agent_step);
                simdgroup_multiply_accumulate(a00, qt0, k0, a00);
                simdgroup_multiply_accumulate(a01, qt0, k1, a01);
                simdgroup_multiply_accumulate(a02, qt0, k2, a02);
                simdgroup_multiply_accumulate(a03, qt0, k3, a03);
                if (two_heads) {
                    simdgroup_float8x8 qt1;
                    simdgroup_load(qt1, q + D + d, agent_step);
                    simdgroup_multiply_accumulate(a10, qt1, k0, a10);
                    simdgroup_multiply_accumulate(a11, qt1, k1, a11);
                    simdgroup_multiply_accumulate(a12, qt1, k2, a12);
                    simdgroup_multiply_accumulate(a13, qt1, k3, a13);
                }
            }
            if (t0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(a00, own + 0 * S_STRIDE +  0, S_STRIDE);
            simdgroup_store(a01, own + 0 * S_STRIDE +  8, S_STRIDE);
            simdgroup_store(a02, own + 0 * S_STRIDE + 16, S_STRIDE);
            simdgroup_store(a03, own + 0 * S_STRIDE + 24, S_STRIDE);
            if (two_heads) {
                simdgroup_store(a10, own + 8 * S_STRIDE +  0, S_STRIDE);
                simdgroup_store(a11, own + 8 * S_STRIDE +  8, S_STRIDE);
                simdgroup_store(a12, own + 8 * S_STRIDE + 16, S_STRIDE);
                simdgroup_store(a13, own + 8 * S_STRIDE + 24, S_STRIDE);
            }
        } else {
            if (t0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint sg_end = min(first + WT, tiles);
            for (uint t = first; t < sg_end; ++t) {
                simdgroup_float8x8 a0(0.0f), a1(0.0f);
                const device half *kt_base = k + (t0 + t * ATTN_TILE) * D;
                for (uint d = 0; d < D; d += ATTN_TILE) {
                    simdgroup_half8x8 kt;
                    simdgroup_float8x8 qt0;
                    simdgroup_load(kt, kt_base + d, D, ulong2(0), true);
                    simdgroup_load(qt0, q + d, agent_step);
                    simdgroup_multiply_accumulate(a0, qt0, kt, a0);
                    if (two_heads) {
                        simdgroup_float8x8 qt1;
                        simdgroup_load(qt1, q + D + d, agent_step);
                        simdgroup_multiply_accumulate(a1, qt1, kt, a1);
                    }
                }
                simdgroup_store(a0, s + 0 * S_STRIDE + t * ATTN_TILE, S_STRIDE);
                if (two_heads) simdgroup_store(a1, s + 8 * S_STRIDE + t * ATTN_TILE, S_STRIDE);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Register-cached online softmax (single TG read of scores, hardware exp2).
        const bool valid = sg * ATTN_SIMD + lane < used;
        const float sc0  = valid ? own[ 0 * S_STRIDE + lane] * scale_log2e : -FLT_MAX;
        const float sc1  = valid ? own[ 1 * S_STRIDE + lane] * scale_log2e : -FLT_MAX;
        const float sc2  = valid ? own[ 2 * S_STRIDE + lane] * scale_log2e : -FLT_MAX;
        const float sc3  = valid ? own[ 3 * S_STRIDE + lane] * scale_log2e : -FLT_MAX;
        const float sc4  = valid ? own[ 4 * S_STRIDE + lane] * scale_log2e : -FLT_MAX;
        const float sc5  = valid ? own[ 5 * S_STRIDE + lane] * scale_log2e : -FLT_MAX;
        const float sc6  = valid ? own[ 6 * S_STRIDE + lane] * scale_log2e : -FLT_MAX;
        const float sc7  = valid ? own[ 7 * S_STRIDE + lane] * scale_log2e : -FLT_MAX;
        float sc8 = -FLT_MAX, sc9 = -FLT_MAX, sc10 = -FLT_MAX, sc11 = -FLT_MAX;
        float sc12 = -FLT_MAX, sc13 = -FLT_MAX, sc14 = -FLT_MAX, sc15 = -FLT_MAX;
        if (two_heads) {
            sc8  = valid ? own[ 8 * S_STRIDE + lane] * scale_log2e : -FLT_MAX;
            sc9  = valid ? own[ 9 * S_STRIDE + lane] * scale_log2e : -FLT_MAX;
            sc10 = valid ? own[10 * S_STRIDE + lane] * scale_log2e : -FLT_MAX;
            sc11 = valid ? own[11 * S_STRIDE + lane] * scale_log2e : -FLT_MAX;
            sc12 = valid ? own[12 * S_STRIDE + lane] * scale_log2e : -FLT_MAX;
            sc13 = valid ? own[13 * S_STRIDE + lane] * scale_log2e : -FLT_MAX;
            sc14 = valid ? own[14 * S_STRIDE + lane] * scale_log2e : -FLT_MAX;
            sc15 = valid ? own[15 * S_STRIDE + lane] * scale_log2e : -FLT_MAX;
        }

        #define TMAX(IDX, V) do { const float tm = simd_max(V); if (lane == 0) sg_top[sg][IDX] = tm; } while (0)
        TMAX(0, sc0); TMAX(1, sc1); TMAX(2, sc2); TMAX(3, sc3);
        TMAX(4, sc4); TMAX(5, sc5); TMAX(6, sc6); TMAX(7, sc7);
        if (two_heads) {
            TMAX(8, sc8);   TMAX(9, sc9);   TMAX(10, sc10); TMAX(11, sc11);
            TMAX(12, sc12); TMAX(13, sc13); TMAX(14, sc14); TMAX(15, sc15);
        }
        #undef TMAX
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool grown = false;
        if (lane < m_active) {
            const float old = m_cur;
            float blk_max = max(sg_top[0][lane], sg_top[1][lane]);
            if (SG == 4) blk_max = max(blk_max, max(sg_top[2][lane], sg_top[3][lane]));
            m_cur = max(old, blk_max);
            grown = (t0 > 0) && (m_cur > old);
            const float fl = grown ? exp2(old - m_cur) : 1.0f;
            if (sg == 0) rescale[lane * ATTN_TILE + (lane & 7u)] = fl;
            z_cur *= fl;
        }
        const bool need_rescale = simd_any(grown);

        #define SEXP(IDX, V) do { \
            const float mr = simd_shuffle(m_cur, IDX); \
            const float w = valid ? exp2((V) - mr) : 0.0f; \
            own[(IDX) * S_STRIDE + lane] = w; \
            const float sm = simd_sum(w); \
            if (lane == (IDX)) z_cur += sm; \
        } while (0)
        SEXP(0, sc0); SEXP(1, sc1); SEXP(2, sc2); SEXP(3, sc3);
        SEXP(4, sc4); SEXP(5, sc5); SEXP(6, sc6); SEXP(7, sc7);
        if (two_heads) {
            SEXP(8, sc8);   SEXP(9, sc9);   SEXP(10, sc10); SEXP(11, sc11);
            SEXP(12, sc12); SEXP(13, sc13); SEXP(14, sc14); SEXP(15, sc15);
        }
        #undef SEXP
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Conditional rescale + P*V accumulation.
        if (need_rescale) {
            simdgroup_float8x8 f;
            simdgroup_load(f, rescale + 0 * 64, ATTN_TILE);
            simdgroup_multiply(o00, f, o00); simdgroup_multiply(o01, f, o01);
            simdgroup_multiply(o02, f, o02); simdgroup_multiply(o03, f, o03);
            if (two_heads) {
                simdgroup_load(f, rescale + 1 * 64, ATTN_TILE);
                simdgroup_multiply(o10, f, o10); simdgroup_multiply(o11, f, o11);
                simdgroup_multiply(o12, f, o12); simdgroup_multiply(o13, f, o13);
            }
        }
        for (uint t = 0; t < tiles; ++t) {
            const device half *vp = v + (t0 + t * ATTN_TILE) * D + sg * ATTN_SIMD;
            simdgroup_half8x8 v0, v1, v2, v3;
            simdgroup_load(v0, vp +  0, D);
            simdgroup_load(v1, vp +  8, D);
            simdgroup_load(v2, vp + 16, D);
            simdgroup_load(v3, vp + 24, D);
            simdgroup_float8x8 w0;
            simdgroup_load(w0, s + 0 * S_STRIDE + t * ATTN_TILE, S_STRIDE);
            simdgroup_multiply_accumulate(o00, w0, v0, o00);
            simdgroup_multiply_accumulate(o01, w0, v1, o01);
            simdgroup_multiply_accumulate(o02, w0, v2, o02);
            simdgroup_multiply_accumulate(o03, w0, v3, o03);
            if (two_heads) {
                simdgroup_float8x8 w1;
                simdgroup_load(w1, s + 8 * S_STRIDE + t * ATTN_TILE, S_STRIDE);
                simdgroup_multiply_accumulate(o10, w1, v0, o10);
                simdgroup_multiply_accumulate(o11, w1, v1, o11);
                simdgroup_multiply_accumulate(o12, w1, v2, o12);
                simdgroup_multiply_accumulate(o13, w1, v3, o13);
            }
        }
    }

    if (lane < m_active) sg_z[sg][lane] = z_cur;
    const uint c = sg * ATTN_SIMD;
    simdgroup_store(o00, part_o + 0 * D + c +  0, agent_step);
    simdgroup_store(o01, part_o + 0 * D + c +  8, agent_step);
    simdgroup_store(o02, part_o + 0 * D + c + 16, agent_step);
    simdgroup_store(o03, part_o + 0 * D + c + 24, agent_step);
    if (two_heads) {
        simdgroup_store(o10, part_o + 1 * D + c +  0, agent_step);
        simdgroup_store(o11, part_o + 1 * D + c +  8, agent_step);
        simdgroup_store(o12, part_o + 1 * D + c + 16, agent_step);
        simdgroup_store(o13, part_o + 1 * D + c + 24, agent_step);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < m_active) {
        float z = sg_z[0][lane] + sg_z[1][lane];
        if (SG == 4) z += sg_z[2][lane] + sg_z[3][lane];
        part_ms[(lane % B) * p.heads + (lane / B)] = float2(m_cur, z);
    }
}

// B == 1 scalar prefix kernel: zero stack allocas, pre-scaled Q in pad[],
// bank-conflict-free S_STRIDE, hardware exp2, register m_cur/z_cur, conditional rescale.
template <uint R, uint D>
[[max_total_threads_per_threadgroup(D)]]
kernel void attn_prefix_b1(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ms [[buffer(4)]],
    constant Params &p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint SG = D / ATTN_SIMD;          // 2 or 4
    constexpr uint WT = ATTN_SIMD / ATTN_TILE;  // 4
    constexpr uint BLOCK = SG * ATTN_SIMD;      // 64 or 128
    constexpr uint S_STRIDE = BLOCK + 8;        // 72 or 136

    threadgroup float s[ATTN_TILE * S_STRIDE];
    threadgroup float rescale[ATTN_TILE * ATTN_TILE];
    threadgroup float sg_top[SG][R];
    threadgroup float sg_z[SG][R];
    threadgroup float pad[ATTN_TILE * D];

    const uint g = tg.y;
    const uint start = tg.z * CHUNK;
    const uint n = min(CHUNK, p.prefix_len - start);
    const uint a0 = p.agent_base + tg.x;
    q += (a0 * p.heads + g * R) * D;
    part_o += ((tg.z * p.agents + a0) * p.heads + g * R) * D;
    part_ms += (tg.z * p.agents + a0) * p.heads + g * R;
    k += (ulong(g) * p.prefix_stride + start) * D;
    v += (ulong(g) * p.prefix_stride + start) * D;

    const float scale_log2e = p.scale * LOG2E;
    for (uint i = tid; i < ATTN_TILE * D; i += D) pad[i] = i < R * D ? q[i] * scale_log2e : 0.0f;
    for (uint i = tid; i < ATTN_TILE * ATTN_TILE; i += D) rescale[i] = 0.0f;
    float m_cur = -FLT_MAX;
    float z_cur = 0.0f;

    simdgroup_float8x8 o0(0.0f), o1(0.0f), o2(0.0f), o3(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint last = (n - 1) / BLOCK * BLOCK;
    threadgroup float *own = s + sg * ATTN_SIMD;

    for (uint t0 = 0; t0 <= last; t0 += BLOCK) {
        const uint used = min(BLOCK, n - t0);
        const uint tiles = (used + ATTN_TILE - 1) / ATTN_TILE;
        const uint first = sg * WT;

        if (used == BLOCK) {
            simdgroup_float8x8 a0m(0.0f), a1m(0.0f), a2m(0.0f), a3m(0.0f);
            const device half *kt_base = k + (t0 + first * ATTN_TILE) * D;
            for (uint d = 0; d < D; d += ATTN_TILE) {
                simdgroup_float8x8 qt;
                simdgroup_half8x8 k0, k1, k2, k3;
                simdgroup_load(qt, (const threadgroup float *)pad + d, D);
                simdgroup_load(k0, kt_base +  0 * D + d, D, ulong2(0), true);
                simdgroup_load(k1, kt_base +  8 * D + d, D, ulong2(0), true);
                simdgroup_load(k2, kt_base + 16 * D + d, D, ulong2(0), true);
                simdgroup_load(k3, kt_base + 24 * D + d, D, ulong2(0), true);
                simdgroup_multiply_accumulate(a0m, qt, k0, a0m);
                simdgroup_multiply_accumulate(a1m, qt, k1, a1m);
                simdgroup_multiply_accumulate(a2m, qt, k2, a2m);
                simdgroup_multiply_accumulate(a3m, qt, k3, a3m);
            }
            if (t0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_store(a0m, own +  0, S_STRIDE);
            simdgroup_store(a1m, own +  8, S_STRIDE);
            simdgroup_store(a2m, own + 16, S_STRIDE);
            simdgroup_store(a3m, own + 24, S_STRIDE);
        } else {
            if (t0 > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint sg_end = min(first + WT, tiles);
            for (uint t = first; t < sg_end; ++t) {
                simdgroup_float8x8 acc(0.0f);
                const device half *kt_base = k + (t0 + t * ATTN_TILE) * D;
                for (uint d = 0; d < D; d += ATTN_TILE) {
                    simdgroup_float8x8 qt;
                    simdgroup_half8x8 kt;
                    simdgroup_load(qt, (const threadgroup float *)pad + d, D);
                    simdgroup_load(kt, kt_base + d, D, ulong2(0), true);
                    simdgroup_multiply_accumulate(acc, qt, kt, acc);
                }
                simdgroup_store(acc, s + t * ATTN_TILE, S_STRIDE);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const bool valid = sg * ATTN_SIMD + lane < used;
        const float sc0 = valid ? own[0 * S_STRIDE + lane] : -FLT_MAX;
        const float sc1 = valid ? own[1 * S_STRIDE + lane] : -FLT_MAX;
        const float sc2 = valid ? own[2 * S_STRIDE + lane] : -FLT_MAX;
        const float sc3 = (R == 4 && valid) ? own[3 * S_STRIDE + lane] : -FLT_MAX;

        const float tm0 = simd_max(sc0); if (lane == 0) sg_top[sg][0] = tm0;
        const float tm1 = simd_max(sc1); if (lane == 0) sg_top[sg][1] = tm1;
        const float tm2 = simd_max(sc2); if (lane == 0) sg_top[sg][2] = tm2;
        if (R == 4) { const float tm3 = simd_max(sc3); if (lane == 0) sg_top[sg][3] = tm3; }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool grown = false;
        if (lane < R) {
            const float old = m_cur;
            float blk_max = max(sg_top[0][lane], sg_top[1][lane]);
            if (SG == 4) blk_max = max(blk_max, max(sg_top[2][lane], sg_top[3][lane]));
            m_cur = max(old, blk_max);
            grown = (t0 > 0) && (m_cur > old);
            const float fl = grown ? exp2(old - m_cur) : 1.0f;
            if (sg == 0) rescale[lane * ATTN_TILE + lane] = fl;
            z_cur *= fl;
        }
        const bool need_rescale = simd_any(grown);

        #define SEXP1(IDX, V) do { \
            const float mr = simd_shuffle(m_cur, IDX); \
            const float w = valid ? exp2((V) - mr) : 0.0f; \
            own[(IDX) * S_STRIDE + lane] = w; \
            const float sm = simd_sum(w); \
            if (lane == (IDX)) z_cur += sm; \
        } while (0)
        SEXP1(0, sc0); SEXP1(1, sc1); SEXP1(2, sc2);
        if (R == 4) { SEXP1(3, sc3); }
        #undef SEXP1
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (need_rescale) {
            simdgroup_float8x8 f;
            simdgroup_load(f, rescale, ATTN_TILE);
            simdgroup_multiply(o0, f, o0); simdgroup_multiply(o1, f, o1);
            simdgroup_multiply(o2, f, o2); simdgroup_multiply(o3, f, o3);
        }
        for (uint t = 0; t < tiles; ++t) {
            const device half *vp = v + (t0 + t * ATTN_TILE) * D + sg * ATTN_SIMD;
            simdgroup_float8x8 w;
            simdgroup_half8x8 v0, v1, v2, v3;
            simdgroup_load(w, s + t * ATTN_TILE, S_STRIDE);
            simdgroup_load(v0, vp +  0, D); simdgroup_load(v1, vp +  8, D);
            simdgroup_load(v2, vp + 16, D); simdgroup_load(v3, vp + 24, D);
            simdgroup_multiply_accumulate(o0, w, v0, o0);
            simdgroup_multiply_accumulate(o1, w, v1, o1);
            simdgroup_multiply_accumulate(o2, w, v2, o2);
            simdgroup_multiply_accumulate(o3, w, v3, o3);
        }
    }

    if (lane < R) sg_z[sg][lane] = z_cur;
    // Wait until all SGs finish reading pad[] in QK^T before reusing pad[] for output store.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint c = sg * ATTN_SIMD;
    simdgroup_store(o0, pad + c +  0, D);
    simdgroup_store(o1, pad + c +  8, D);
    simdgroup_store(o2, pad + c + 16, D);
    simdgroup_store(o3, pad + c + 24, D);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint col = c + lane;
    part_o[0 * D + col] = pad[0 * D + col];
    part_o[1 * D + col] = pad[1 * D + col];
    part_o[2 * D + col] = pad[2 * D + col];
    if (R == 4) part_o[3 * D + col] = pad[3 * D + col];
    if (sg == 0 && lane < R) {
        float z = sg_z[0][lane] + sg_z[1][lane];
        if (SG == 4) z += sg_z[2][lane] + sg_z[3][lane];
        part_ms[lane] = float2(m_cur, z);
    }
}

#define ATTN_PREFIX(R, D) \
    template [[host_name("attn_prefix_b1_r" #R "_d" #D)]] \
    kernel void attn_prefix_b1<R, D>(const device float *, const device half *, const device half *, \
        device float *, device float2 *, constant Params &, uint3, uint, uint, uint); \
    template [[host_name("attn_prefix_b8_r" #R "_d" #D)]] \
    kernel void attn_prefix_b8<R, D>(const device float *, const device half *, const device half *, \
        device float *, device float2 *, constant Params &, uint3, uint, uint, uint);
ATTN_PREFIX(3, 64)
ATTN_PREFIX(3, 128)
ATTN_PREFIX(4, 64)
ATTN_PREFIX(4, 128)
#undef ATTN_PREFIX

// Multi-row parallel softmax-partition merge: 4 simdgroups (4 rows) per 128-thread TG.
// All 32 lanes of each simdgroup cooperate on part_ms (1 exp2 per lane per 32 parts)
// and broadcast weights via simd_shuffle. Up to 64 partitions (32K prefix tokens)
// are read once in registers without a second part_ms pass.
template <typename VecF>
static inline void attn_merge_impl(
    const device VecF *part_o, const device float2 *part_ms, device VecF *out,
    uint rows, uint row, uint nparts, uint lane)
{
    VecF o(0.0f);
    float z = 0.0f;

    if (nparts <= 64u) {
        const bool v0 = lane < nparts;
        const bool v1 = (lane + 32u) < nparts;
        const float2 mz0 = v0 ? part_ms[lane * rows + row] : float2(-FLT_MAX, 0.0f);
        const float2 mz1 = v1 ? part_ms[(lane + 32u) * rows + row] : float2(-FLT_MAX, 0.0f);
        float m = -FLT_MAX;
        if (mz0.y > 0.0f) m = max(m, mz0.x);
        if (mz1.y > 0.0f) m = max(m, mz1.x);
        const float top = simd_max(m);

        const float f0 = (mz0.y > 0.0f) ? exp2(mz0.x - top) : -1.0f;
        const float f1 = (mz1.y > 0.0f) ? exp2(mz1.x - top) : -1.0f;
        z = simd_sum((mz0.y > 0.0f ? f0 * mz0.y : 0.0f) + (mz1.y > 0.0f ? f1 * mz1.y : 0.0f));

        const uint n0 = min(32u, nparts);
        for (uint k = 0; k < n0; ++k) {
            const float f = simd_shuffle(f0, k);
            if (f >= 0.0f) o = fma(VecF(f), part_o[(k * rows + row) * 32u + lane], o);
        }
        if (nparts > 32u) {
            const uint n1 = nparts - 32u;
            for (uint k = 0; k < n1; ++k) {
                const float f = simd_shuffle(f1, k);
                if (f >= 0.0f) o = fma(VecF(f), part_o[((32u + k) * rows + row) * 32u + lane], o);
            }
        }
    } else {
        float top = -FLT_MAX;
        for (uint p0 = 0; p0 < nparts; p0 += 32u) {
            const uint idx = p0 + lane;
            float m = -FLT_MAX;
            if (idx < nparts) {
                const float2 mz = part_ms[idx * rows + row];
                if (mz.y > 0.0f) m = mz.x;
            }
            top = max(top, simd_max(m));
        }
        for (uint p0 = 0; p0 < nparts; p0 += 32u) {
            const uint idx = p0 + lane;
            float f_lane = -1.0f;
            float z_lane = 0.0f;
            if (idx < nparts) {
                const float2 mz = part_ms[idx * rows + row];
                if (mz.y > 0.0f) {
                    f_lane = exp2(mz.x - top);
                    z_lane = f_lane * mz.y;
                }
            }
            z += simd_sum(z_lane);
            const uint chunk = min(32u, nparts - p0);
            for (uint k = 0; k < chunk; ++k) {
                const float f = simd_shuffle(f_lane, k);
                if (f >= 0.0f) o = fma(VecF(f), part_o[((p0 + k) * rows + row) * 32u + lane], o);
            }
        }
    }

    out[row * 32u + lane] = z > 0.0f ? o / z : VecF(0.0f);
}

kernel void attn_merge(
    const device float2 *part_o2 [[buffer(0)]],
    const device float2 *part_ms [[buffer(1)]],
    device float2 *out2 [[buffer(2)]],
    constant Params &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint rows = p.agents * p.heads;
    const uint row = tg * 4u + sg;
    if (row >= rows) return;
    const uint nparts = p.prefix_parts + 1u;
    if (p.head_dim == 128u) {
        attn_merge_impl<float4>((const device float4 *)part_o2, part_ms, (device float4 *)out2,
                                rows, row, nparts, lane);
    } else {
        attn_merge_impl<float2>(part_o2, part_ms, out2, rows, row, nparts, lane);
    }
}

constant uint ATTN_TAIL_SG = 4;     // simdgroups per threadgroup for attn_tail (128 threads)
constant uint ATTN_TAIL_LANES = 32; // threads per simdgroup

// Vectorized private-tail attention: float4/half4 (D=128) or float2/half2 (D=64),
// explicit SSA registers (0 B private alloca), 2,176 B static TG SRAM (down from 8,320 B),
// and hardware exp2().
template <typename VecF, typename VecH, uint R, uint D>
static inline void attn_tail_impl(
    const device float *q_base, const device half *k_base, const device half *v_base,
    device float *part_o, device float2 *part_ms, ulong out_row, uint len, float scale_log2e,
    threadgroup float *o_red, threadgroup float2 *mz_red, uint tid, uint sg, uint lane)
{
    const VecF qr0 = ((const device VecF *)(q_base + 0 * D))[lane] * scale_log2e;
    const VecF qr1 = ((const device VecF *)(q_base + 1 * D))[lane] * scale_log2e;
    const VecF qr2 = ((const device VecF *)(q_base + 2 * D))[lane] * scale_log2e;
    const VecF qr3 = (R == 4) ? ((const device VecF *)(q_base + 3 * D))[lane] * scale_log2e : VecF(0.0f);
    VecF acc0(0.0f), acc1(0.0f), acc2(0.0f), acc3(0.0f);
    float m0 = -FLT_MAX, m1 = -FLT_MAX, m2 = -FLT_MAX, m3 = -FLT_MAX;
    float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;

    #define TAIL_STEP(QR, ACC, M, Z) do { \
        const float s = simd_sum(dot((QR), kk)); \
        float w; \
        if (s > (M)) { \
            const float f = (Z) > 0.0f ? exp2((M) - s) : 0.0f; \
            (Z) *= f; (ACC) *= f; (M) = s; w = 1.0f; \
        } else { \
            w = exp2(s - (M)); \
        } \
        (Z) += w; \
        (ACC) = fma(VecF(w), vv, (ACC)); \
    } while (0)

    for (uint t = sg; t < len; t += ATTN_TAIL_SG) {
        const VecF kk = VecF(((const device VecH *)(k_base + ulong(t) * D))[lane]);
        const VecF vv = VecF(((const device VecH *)(v_base + ulong(t) * D))[lane]);
        TAIL_STEP(qr0, acc0, m0, z0);
        TAIL_STEP(qr1, acc1, m1, z1);
        TAIL_STEP(qr2, acc2, m2, z2);
        if (R == 4) { TAIL_STEP(qr3, acc3, m3, z3); }
    }
    #undef TAIL_STEP

    if (lane == 0) {
        mz_red[sg * R + 0] = float2(m0, z0);
        mz_red[sg * R + 1] = float2(m1, z1);
        mz_red[sg * R + 2] = float2(m2, z2);
        if (R == 4) mz_red[sg * R + 3] = float2(m3, z3);
    }

    #define TAIL_FLUSH(R_IDX, ACC) do { \
        ((threadgroup VecF *)(o_red + sg * D))[lane] = (ACC); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (D == 128 || tid < D) { \
            const float2 y0 = mz_red[0 * R + (R_IDX)]; \
            const float2 y1 = mz_red[1 * R + (R_IDX)]; \
            const float2 y2 = mz_red[2 * R + (R_IDX)]; \
            const float2 y3 = mz_red[3 * R + (R_IDX)]; \
            float top = -FLT_MAX; \
            if (y0.y > 0.0f) top = max(top, y0.x); \
            if (y1.y > 0.0f) top = max(top, y1.x); \
            if (y2.y > 0.0f) top = max(top, y2.x); \
            if (y3.y > 0.0f) top = max(top, y3.x); \
            float x = 0.0f, zz = 0.0f; \
            if (y0.y > 0.0f) { const float f = exp2(y0.x - top); x = fma(f, o_red[0 * D + tid], x); zz = fma(f, y0.y, zz); } \
            if (y1.y > 0.0f) { const float f = exp2(y1.x - top); x = fma(f, o_red[1 * D + tid], x); zz = fma(f, y1.y, zz); } \
            if (y2.y > 0.0f) { const float f = exp2(y2.x - top); x = fma(f, o_red[2 * D + tid], x); zz = fma(f, y2.y, zz); } \
            if (y3.y > 0.0f) { const float f = exp2(y3.x - top); x = fma(f, o_red[3 * D + tid], x); zz = fma(f, y3.y, zz); } \
            part_o[(out_row + (R_IDX)) * D + tid] = x; \
            if (tid == 0) part_ms[out_row + (R_IDX)] = zz > 0.0f ? float2(top, zz) : float2(as_type<float>(0xFF800000u), 0.0f); \
        } \
        if ((R_IDX) + 1 < R) threadgroup_barrier(mem_flags::mem_threadgroup); \
    } while (0)

    TAIL_FLUSH(0, acc0);
    TAIL_FLUSH(1, acc1);
    TAIL_FLUSH(2, acc2);
    if (R == 4) { TAIL_FLUSH(3, acc3); }
    #undef TAIL_FLUSH
}

// Grid: (KV heads, B). Writes part p.prefix_parts of part_o and part_ms.
template <uint R, uint D>
[[max_total_threads_per_threadgroup(ATTN_TAIL_SG * ATTN_TAIL_LANES)]]
kernel void attn_tail(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ms [[buffer(4)]],
    constant Params &p [[buffer(5)]],
    const device uint *tail_len [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint g = tg.x, a = tg.y;
    const uint len = tail_len[a];
    const uint row = a * p.heads + g * R;
    const ulong out_row = ulong(p.prefix_parts) * p.agents * p.heads + row;
    if (len == 0) {
        for (uint i = tid; i < R * D; i += ATTN_TAIL_SG * ATTN_TAIL_LANES) part_o[out_row * D + i] = 0.0f;
        if (tid < R) part_ms[out_row + tid] = float2(as_type<float>(0xFF800000u), 0.0f);
        return;
    }
    threadgroup float o_red[ATTN_TAIL_SG * D];
    threadgroup float2 mz_red[ATTN_TAIL_SG * R];
    const ulong base = (ulong(a) * p.kv_heads + g) * p.tail_stride * D;
    if (D == 128) {
        attn_tail_impl<float4, half4, R, D>(q + ulong(row) * D, k + base, v + base,
            part_o, part_ms, out_row, len, p.scale * LOG2E, o_red, mz_red, tid, sg, lane);
    } else {
        attn_tail_impl<float2, half2, R, D>(q + ulong(row) * D, k + base, v + base,
            part_o, part_ms, out_row, len, p.scale * LOG2E, o_red, mz_red, tid, sg, lane);
    }
}

#define ATTN_TAIL(R, D) \
    template [[host_name("attn_tail_r" #R "_d" #D)]] \
    kernel void attn_tail<R, D>(const device float *, const device half *, const device half *, \
        device float *, device float2 *, constant Params &, const device uint *, uint2, uint, uint, uint);
ATTN_TAIL(3, 64)
ATTN_TAIL(3, 128)
ATTN_TAIL(4, 64)
ATTN_TAIL(4, 128)
#undef ATTN_TAIL
