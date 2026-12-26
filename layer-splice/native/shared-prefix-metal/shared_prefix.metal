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

// Shared-prefix attention: attn_prefix and attn_merge.
//
// One threadgroup of attn_prefix covers one KV head and one chunk of prefix tokens for all
// M = B * R query rows of that head, so K and V are read once for all agents. It walks the
// chunk in blocks of D tokens with a running softmax. In each block:
//   1. every simdgroup scores its own 32 tokens against all rows,
//   2. scores become exp(score - m), where m is the running maximum of the row,
//   3. every simdgroup sums its own 32 output columns over all tokens of the block.
//
// Rows are ordered by head, then agent. With B = 8, one tile of rows is one head of all 8
// agents, evenly spaced in q and part_o, so tiles go to and from those buffers directly.
// Small threadgroup memory matters here: it lets more threadgroups share a GPU core.
//

constant uint ATTN_TILE = 8;    // rows and columns of a simdgroup_matrix
constant uint ATTN_SIMD = 32;   // threads, tokens, and output columns per simdgroup

// Scores N tiles of tokens: s[MT * 8, N * 8] = q * transpose(k). Query tile i starts at
// q + i * tile_step, and its rows are row_step apart. Rows of s are block apart.
template <uint MT, uint D, uint N, typename Q>
static inline void attn_score(const device half *k, Q q, uint tile_step, uint row_step,
                              threadgroup float *s, uint block) {
    simdgroup_float8x8 acc[MT][N];
    for (uint i = 0; i < MT; i++)
        for (uint j = 0; j < N; j++) acc[i][j] = simdgroup_float8x8(0.0f);
    for (uint d = 0; d < D; d += ATTN_TILE) {
        simdgroup_half8x8 kt[N];
        for (uint j = 0; j < N; j++) simdgroup_load(kt[j], k + j * ATTN_TILE * D + d, D, ulong2(0), true);
        for (uint i = 0; i < MT; i++) {
            simdgroup_float8x8 qt;
            simdgroup_load(qt, q + i * tile_step + d, row_step);
            for (uint j = 0; j < N; j++) simdgroup_multiply_accumulate(acc[i][j], qt, kt[j], acc[i][j]);
        }
    }
    for (uint i = 0; i < MT; i++)
        for (uint j = 0; j < N; j++)
            simdgroup_store(acc[i][j], s + i * ATTN_TILE * block + j * ATTN_TILE, block);
}

// B: agents (1 or 8). R: query heads per KV head. D: head size. Threads per threadgroup: D.
template <uint B, uint R, uint D>
[[max_total_threads_per_threadgroup(D)]]
kernel void attn_prefix(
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
    constexpr uint M = B * R;                              // query rows of this KV head
    constexpr uint MT = (M + ATTN_TILE - 1) / ATTN_TILE;   // the same in tiles
    constexpr uint WT = ATTN_SIMD / ATTN_TILE;             // tiles per simdgroup, tokens or columns
    constexpr uint SG = D / ATTN_SIMD;                     // simdgroups
    constexpr uint BLOCK = SG * ATTN_SIMD;                 // tokens per block
    constexpr bool DIRECT = B == ATTN_TILE;                // tiles use q and part_o directly

    threadgroup float s[MT * ATTN_TILE * BLOCK];           // scores, then weights
    threadgroup float rescale[MT * ATTN_TILE * ATTN_TILE]; // one diagonal matrix per row tile
    threadgroup float sg_top[SG][M], sg_m[SG][M], sg_z[SG][M];
    threadgroup float pad[DIRECT ? 1 : MT * ATTN_TILE * D]; // zero-padded q, then the output

    const uint g = tg.y;
    const uint start = tg.z * CHUNK;
    const uint n = min(CHUNK, p.prefix_len - start);
    const uint agent_step = p.heads * D;
    const uint a0 = p.agent_base + tg.x * B;
    q += (a0 * p.heads + g * R) * D;
    part_o += ((tg.z * p.agents + a0) * p.heads + g * R) * D;
    part_ms += (tg.z * p.agents + a0) * p.heads + g * R;
    // Row r is agent r % B and query head r / B of this KV head.
    #define ATTN_ROW(r) (((r) % B) * p.heads + (r) / B)

    k += (ulong(g) * p.prefix_stride + start) * D;
    v += (ulong(g) * p.prefix_stride + start) * D;

    if (!DIRECT)
        for (uint i = tid; i < MT * ATTN_TILE * D; i += D) pad[i] = i < M * D ? q[i] : 0.0f;
    for (uint i = tid; i < MT * ATTN_TILE * ATTN_TILE; i += D) rescale[i] = 0.0f;
    if (lane < M) {
        sg_m[sg][lane] = -FLT_MAX;
        sg_z[sg][lane] = 0.0f;
    }
    simdgroup_float8x8 o[MT][WT];
    for (uint i = 0; i < MT; i++)
        for (uint j = 0; j < WT; j++) o[i][j] = simdgroup_float8x8(0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Read a full final tile from the zero-padded cache, but mask its extra logits.
    // This keeps both K and V single-read even when the prefix ends mid-tile.
    const uint last = (n - 1) / BLOCK * BLOCK;

    for (uint t0 = 0; t0 <= last; t0 += BLOCK) {
        const uint used = min(BLOCK, n - t0);
        const uint tiles = (used + ATTN_TILE - 1) / ATTN_TILE;

        // 1. Scores, then each row's maximum over this simdgroup's tokens.
        const uint first = sg * WT;
        threadgroup float *own = s + sg * ATTN_SIMD;
        const uint wide = first + WT <= tiles ? 1 : 0;
        if (wide) {
            const device half *kt = k + (t0 + first * ATTN_TILE) * D;
            if (DIRECT) attn_score<MT, D, WT>(kt, q, D, agent_step, own, BLOCK);
            else attn_score<MT, D, WT>(kt, (const threadgroup float *)pad, ATTN_TILE * D, D, own, BLOCK);
        }
        for (uint t = first; !wide && t < tiles; t++) {
            const device half *kt = k + (t0 + t * ATTN_TILE) * D;
            if (DIRECT) attn_score<MT, D, 1>(kt, q, D, agent_step, s + t * ATTN_TILE, BLOCK);
            else attn_score<MT, D, 1>(kt, (const threadgroup float *)pad, ATTN_TILE * D, D, s + t * ATTN_TILE, BLOCK);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const bool valid = sg * ATTN_SIMD + lane < used;
        for (uint r = 0; r < M; r++) {
            const float top = simd_max(valid ? own[r * BLOCK + lane] * p.scale : -FLT_MAX);
            if (lane == 0) sg_top[sg][r] = top;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. New running maximum, then weights. Every simdgroup keeps its own copy of m.
        if (lane < M) {
            const float old = sg_m[sg][lane];
            float m = old;
            for (uint i = 0; i < SG; i++) m = max(m, sg_top[i][lane]);
            const float f = precise::exp(old - m);
            sg_m[sg][lane] = m;
            sg_z[sg][lane] *= f;
            if (sg == 0) rescale[lane * ATTN_TILE + lane % ATTN_TILE] = f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < M; r++) {
            const float w = valid ? precise::exp(own[r * BLOCK + lane] * p.scale - sg_m[sg][r]) : 0.0f;
            own[r * BLOCK + lane] = w;
            const float sum = simd_sum(w);
            if (lane == 0) sg_z[sg][r] += sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Rescale the output to the new maximum, then add this block.
        if (t0 > 0) {
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 f;
                simdgroup_load(f, rescale + i * ATTN_TILE * ATTN_TILE, ATTN_TILE);
                for (uint j = 0; j < WT; j++) simdgroup_multiply(o[i][j], f, o[i][j]);
            }
        }
        for (uint t = 0; t < tiles; t++) {
            simdgroup_half8x8 vt[WT];
            for (uint j = 0; j < WT; j++)
                simdgroup_load(vt[j], v + (t0 + t * ATTN_TILE) * D + sg * ATTN_SIMD + j * ATTN_TILE, D);
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 w;
                simdgroup_load(w, s + (i * BLOCK + t) * ATTN_TILE, BLOCK);
                for (uint j = 0; j < WT; j++) simdgroup_multiply_accumulate(o[i][j], w, vt[j], o[i][j]);
            }
        }
        if (t0 < last) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write each partition in the original packed agent-major order.
    for (uint i = 0; i < MT; i++) {
        for (uint j = 0; j < WT; j++) {
            const uint c = sg * ATTN_SIMD + j * ATTN_TILE;
            if (DIRECT) simdgroup_store(o[i][j], part_o + i * D + c, agent_step);
            else simdgroup_store(o[i][j], pad + i * ATTN_TILE * D + c, D);
        }
    }
    if (!DIRECT) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint c = sg * ATTN_SIMD + lane;
        for (uint r = 0; r < M; r++) part_o[ATTN_ROW(r) * D + c] = pad[r * D + c];
    }
    if (sg == 0 && lane < M) {
        float z = 0.0f;
        for (uint i = 0; i < SG; i++) z += sg_z[i][lane];
        part_ms[ATTN_ROW(lane)] = float2(sg_m[0][lane], z);
    }
    #undef ATTN_ROW
}

#define ATTN_PREFIX(B, R, D) \
    template [[host_name("attn_prefix_b" #B "_r" #R "_d" #D)]] \
    kernel void attn_prefix<B, R, D>(const device float *, const device half *, const device half *, \
        device float *, device float2 *, constant Params &, uint3, uint, uint, uint);
ATTN_PREFIX(1, 3, 64)
ATTN_PREFIX(1, 3, 128)
ATTN_PREFIX(1, 4, 64)
ATTN_PREFIX(1, 4, 128)
ATTN_PREFIX(8, 3, 64)
ATTN_PREFIX(8, 3, 128)
ATTN_PREFIX(8, 4, 64)
ATTN_PREFIX(8, 4, 128)
#undef ATTN_PREFIX

// One threadgroup per query row, one thread per 4 output columns.
kernel void attn_merge(
    const device float4 *part_o [[buffer(0)]],
    const device float2 *part_ms [[buffer(1)]],
    device float4 *out [[buffer(2)]],
    constant Params &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint col [[thread_index_in_threadgroup]])
{
    const uint rows = p.agents * p.heads;
    const uint width = p.head_dim / 4;
    float top = -FLT_MAX;
    for (uint i = 0; i < p.prefix_parts + 1; i++) {
        const float2 mz = part_ms[i * rows + row];
        if (mz.y > 0.0f) top = max(top, mz.x);
    }
    float4 o = 0.0f;
    float z = 0.0f;
    for (uint i = 0; i < p.prefix_parts + 1; i++) {
        const float2 mz = part_ms[i * rows + row];
        if (mz.y > 0.0f) {
            const float f = precise::exp(mz.x - top);
            o += f * part_o[(i * rows + row) * width + col];
            z += f * mz.y;
        }
    }
    out[row * width + col] = z > 0.0f ? o / z : float4(0.0f);
}

constant uint ATTN_TAIL_SG = 4;     // simdgroups per threadgroup for attn_tail (128 threads)
constant uint ATTN_TAIL_LANES = 32; // threads per simdgroup

// Streaming single-row attention for R query heads over tokens 0..len-1.
template <uint R, uint D, uint SG>
static inline void attn_stream_n(const device float *q, const device half *k, const device half *v,
                                 uint len, float scale, threadgroup float *o, threadgroup float2 *mz,
                                 uint tid, uint sg, uint lane)
{
    constexpr uint W = D / ATTN_TAIL_LANES;
    float qr[R][W], acc[R][W], m[R], z[R];
    for (uint r = 0; r < R; r++) {
        m[r] = -FLT_MAX;
        z[r] = 0.0f;
        for (uint j = 0; j < W; j++) {
            qr[r][j] = q[r * D + lane + j * ATTN_TAIL_LANES] * scale;
            acc[r][j] = 0.0f;
        }
    }
    for (uint t = sg; t < len; t += SG) {
        float kk[W], vv[W];
        for (uint j = 0; j < W; j++) {
            kk[j] = float(k[ulong(t) * D + lane + j * ATTN_TAIL_LANES]);
            vv[j] = float(v[ulong(t) * D + lane + j * ATTN_TAIL_LANES]);
        }
        for (uint r = 0; r < R; r++) {
            float s = 0.0f;
            for (uint j = 0; j < W; j++) s += qr[r][j] * kk[j];
            s = simd_sum(s);
            if (s > m[r]) {
                const float f = z[r] > 0.0f ? precise::exp(m[r] - s) : 0.0f;
                z[r] *= f;
                for (uint j = 0; j < W; j++) acc[r][j] *= f;
                m[r] = s;
            }
            const float w = precise::exp(s - m[r]);
            z[r] += w;
            for (uint j = 0; j < W; j++) acc[r][j] += w * vv[j];
        }
    }

    for (uint r = 0; r < R; r++) {
        for (uint j = 0; j < W; j++) o[(sg * R + r) * D + lane + j * ATTN_TAIL_LANES] = acc[r][j];
        if (lane == 0) mz[sg * R + r] = float2(m[r], z[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint STEP = SG * ATTN_TAIL_LANES;
    float2 res[(R * D + STEP - 1) / STEP];
    for (uint i = tid, n = 0; i < R * D; i += STEP, n++) {
        const uint r = i / D;
        float top = -FLT_MAX;
        for (uint s = 0; s < SG; s++) {
            const float2 x = mz[s * R + r];
            if (x.y > 0.0f) top = max(top, x.x);
        }
        float x = 0.0f, zz = 0.0f;
        for (uint s = 0; s < SG; s++) {
            const float2 y = mz[s * R + r];
            if (y.y > 0.0f) {
                const float f = precise::exp(y.x - top);
                x += f * o[s * R * D + i];
                zz += f * y.y;
            }
        }
        o[i] = x;
        res[n] = float2(top, zz);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid, n = 0; i < R * D; i += STEP, n++)
        if (i % D == 0) mz[i / D] = res[n];
    threadgroup_barrier(mem_flags::mem_threadgroup);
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
    threadgroup float o[ATTN_TAIL_SG * R * D];
    threadgroup float2 mz[ATTN_TAIL_SG * R];
    const ulong base = (ulong(a) * p.kv_heads + g) * p.tail_stride * D;
    attn_stream_n<R, D, ATTN_TAIL_SG>(q + ulong(row) * D, k + base, v + base, len, p.scale, o, mz, tid, sg, lane);
    for (uint i = tid; i < R * D; i += ATTN_TAIL_SG * ATTN_TAIL_LANES) part_o[out_row * D + i] = o[i];
    if (tid < R) {
        const float2 x = mz[tid];
        part_ms[out_row + tid] = x.y > 0.0f ? x : float2(as_type<float>(0xFF800000u), 0.0f);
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
