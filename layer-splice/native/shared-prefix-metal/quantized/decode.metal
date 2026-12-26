#include <metal_stdlib>
using namespace metal;

// On-disk ggml Q8_0 row format; no unpacked tensor is ever allocated.
struct Q8 { half scale; char q[32]; };
struct Params { uint tokens, heads, ratio, parts; float scale; };
constant uint SIMDS = 4;
constant uint LANES = 32;

// Each simdgroup maintains (m, l, o) for its strided subset of the tile.
// A lane owns one element of each Q8_0 block; MLA's V is the decoded K
// latent prefix (not the rotary suffix), reused directly in registers.
template <uint DK, uint DV, bool MLA>
static inline void tile(const device float *query, const device Q8 *k, const device Q8 *v,
                        uint begin, uint end, float scale, uint sg, uint lane,
                        threadgroup float *partial, threadgroup float2 *stats) {
    float q[DK / LANES], o[DV / LANES] = {};
    for (uint j = 0; j < DK / LANES; ++j) q[j] = query[j * LANES + lane];
    float m = -INFINITY, l = 0;
    for (uint t = begin + sg; t < end; t += SIMDS) {
        const device Q8 *kr = k + ulong(t) * (DK / LANES);
        float decoded[DK / LANES], dot = 0;
        for (uint j = 0; j < DK / LANES; ++j) {
            decoded[j] = float(kr[j].scale) * float(kr[j].q[lane]);
            dot = fma(q[j], decoded[j], dot);
        }
        const float score = simd_sum(dot) * scale;
        const float next = max(score, m);
        const float a = score > m ? precise::exp(m - score) : 1.0f;
        const float b = score > m ? 1.0f : precise::exp(score - m);
        const device Q8 *vr = MLA ? k : v + ulong(t) * (DV / LANES);
        for (uint j = 0; j < DV / LANES; ++j) {
            const float x = MLA ? decoded[j] : float(vr[j].scale) * float(vr[j].q[lane]);
            o[j] = fma(b, x, a * o[j]);
        }
        l = fma(a, l, b);
        m = next;
    }
    if (lane == 0) stats[sg] = float2(m, l);
    for (uint j = 0; j < DV / LANES; ++j) partial[sg * DV + j * LANES + lane] = o[j];
}

template <uint DK, uint DV, bool MLA, bool SPLIT>
kernel void decode_q8(const device float *q [[buffer(0)]], const device Q8 *k [[buffer(1)]],
                      const device Q8 *v [[buffer(2)]], device float *out [[buffer(3)]],
                      constant Params &p [[buffer(4)]], device float2 *meta [[buffer(5)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float partial[SIMDS * DV];
    threadgroup float2 stats[SIMDS];
    threadgroup float factor[SIMDS], norm;
    const uint head = tg.x;
    const uint kv_head = head / p.ratio;
    const uint room = p.tokens;
    const uint begin = 0;
    const uint end = room;
    const ulong base = ulong(kv_head) * room;
    const device Q8 *vh = MLA ? k : v + base * (DV / LANES);
    tile<DK, DV, MLA>(q + head * DK, k + base * (DK / LANES), vh, begin, end,
                      p.scale, sg, lane, partial, stats);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m = -INFINITY;
        for (uint s = 0; s < SIMDS; ++s) if (stats[s].y > 0) m = max(m, stats[s].x);
        float l = 0;
        for (uint s = 0; s < SIMDS; ++s) {
            factor[s] = stats[s].y > 0 ? precise::exp(stats[s].x - m) : 0;
            l = fma(factor[s], stats[s].y, l);
        }
        norm = 1 / l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = tid; c < DV; c += SIMDS * LANES) {
        float value = 0;
        for (uint s = 0; s < SIMDS; ++s) value = fma(factor[s], partial[s * DV + c], value);
        out[head * DV + c] = value * norm;
    }
}

// Kept as separate host-visible entries so Xray can profile each control.
#define DECODE(NAME, DK, DV, MLA) \
    template [[host_name(NAME)]] kernel void decode_q8<DK, DV, MLA, false>( \
        const device float *, const device Q8 *, const device Q8 *, device float *, constant Params &, \
        device float2 *, uint2, uint, uint, uint);
DECODE("q8_gqa_serial", 128, 128, false)
DECODE("q8_mla_serial", 576, 512, true)
#undef DECODE
