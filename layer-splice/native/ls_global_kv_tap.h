#pragma once
// GlobalKVTap — committed global-KV tap for speculative draft heads (GQA mode).
//
// Ported from Apache-2.0 brandonmmusic-max/LocalSpark
//   training/global_kv_tap_reference.py — select_committed_global_kv (index-free
//   fallback branch) and the GlobalKVTapBridge contract.
// SPDX-License-Identifier: Apache-2.0
//
// Three pieces of the reference design live here, engine-agnostic and hardware-free:
//
//   1. The deterministic index-free selector: committed donor slots are
//      [0, committed_length // kv_compress_ratio). When the committed bound fits in
//      k_sel the selector takes every slot; otherwise it emits a bounded
//      sink + strided + recent subset — first `sink_tokens` slots, a linear
//      (FP32 torch.linspace/.long() CPU kernel, truncation) stride over the
//      middle, and the last `recent_tokens` committed slots. A provided
//      sparse-indexer index list is reused instead, masked to committed slots.
//   2. The FP32 per-head `attn_sink` logit appended to the tapped softmax as a
//      virtual zero-value token: it shares the denominator but contributes no
//      value, so it only renormalizes attention.
//   3. The zero-initialized low-rank `o_up` bridge: x_out = x + o_low @ o_up^T in
//      FP32. A zero delta skips the add, so exact zero-init gives 0-ULP step-0
//      parity (x_out == x bitwise), signed zeros included.

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace ls_gkv {

struct TapParams {
    int k_sel = 512;
    int sink_tokens = 16;
    int recent_tokens = 256;
    int kv_compress_ratio = 1;
};

// Committed donor slot bound for one request: the exclusive anchor, compressed by
// the donor KV temporal ratio and clamped to the cache extent.
inline int committed_bound(int64_t committed_length, int kv_compress_ratio, int n_slots) {
    const int64_t r = kv_compress_ratio >= 1 ? kv_compress_ratio : 1;
    int64_t bound = committed_length / r;
    if (bound < 0) bound = 0;
    if (bound > n_slots) bound = n_slots;
    return static_cast<int>(bound);
}

// Selected slot count for the index-free fallback: min(k_sel, n_slots).
inline int tap_width(int k_sel, int n_slots) {
    return k_sel < n_slots ? k_sel : n_slots;
}

// Index-free deterministic selection. `lim` is the committed bound for the
// request; `out` has room for `width` indices; returns the written count.
// Ordering matches the reference: [0..lim) when lim <= width, else
// [0..n_sink) + linspace(n_sink, lim-n_recent-1, n_mid) + [lim-n_recent..lim).
// The middle stride follows PyTorch's CPU linspace kernel for a float32
// tensor: a float32 step, the first half as start + step*i, the second half
// as end - step*(steps-i-1), then Tensor.long() truncates toward zero.
inline int select_committed_indices(int lim, int width, int sink_tokens,
                                    int recent_tokens, int32_t *out) {
    if (width <= 0 || lim <= 0) return 0;
    if (lim <= width) {
        for (int i = 0; i < lim; ++i) out[i] = i;
        return lim;
    }
    const int n_sink = sink_tokens > 0 ? (sink_tokens < width ? sink_tokens : width) : 0;
    const int n_recent = recent_tokens > 0 && width - n_sink > 0
                             ? (recent_tokens < width - n_sink ? recent_tokens : width - n_sink)
                             : 0;
    const int n_mid = width - n_sink - n_recent;
    int n = 0;
    for (int i = 0; i < n_sink; ++i) out[n++] = i;
    const int mid_start = n_sink;
    const int mid_end = lim - n_recent; // exclusive stride bound
    if (n_mid > 0 && mid_end > mid_start) {
        // torch.linspace(mid_start, mid_end - 1, n_mid).long() on CPU: the
        // step and both branches are float32, matching RangeFactoriesKernel.
        const float lo = static_cast<float>(mid_start);
        const float hi = static_cast<float>(mid_end - 1);
        if (n_mid == 1) {
            out[n++] = static_cast<int32_t>(lo);
        } else {
            const float step = (hi - lo) / static_cast<float>(n_mid - 1);
            const int halfway = n_mid / 2;
            for (int i = 0; i < n_mid; ++i) {
                // Round the FP32 product before addition: an ARM FMA can change the truncated slot.
                const int distance = i < halfway ? i : n_mid - i - 1;
                const volatile float delta = step * static_cast<float>(distance);
                const float t = i < halfway ? lo + delta : hi - delta;
                out[n++] = static_cast<int32_t>(t);
            }
        }
    }
    for (int i = 0; i < n_recent; ++i) out[n++] = lim - n_recent + i;
    return n;
}

// Sparse-indexer reuse mode: reuse `sparse` slot indices (n_sparse entries, -1
// marks padding), valid where 0 <= idx < lim and idx < n_slots. Returns the
// padded width (n_sparse); idx/valid are written for every entry.
inline int mask_sparse_indices(const int64_t *sparse, int n_sparse, int lim,
                               int n_slots, int32_t *idx, bool *valid) {
    for (int i = 0; i < n_sparse; ++i) {
        const int64_t s = sparse[i];
        valid[i] = s >= 0 && s < lim && s < n_slots;
        idx[i] = static_cast<int32_t>(s < 0 ? 0 : (s < n_slots ? s : (n_slots > 0 ? n_slots - 1 : 0)));
    }
    return n_sparse;
}

// Full index-free selection for one request. Returns the selected indices
// (0 <= idx < lim, all valid by construction — callers pad to k_sel with -1).
inline std::vector<int32_t> select_committed(int64_t committed_length,
                                             const TapParams &params, int n_slots) {
    const int lim = committed_bound(committed_length, params.kv_compress_ratio, n_slots);
    const int width = tap_width(params.k_sel, n_slots);
    if (width <= 0) return {};  // nonpositive k_sel/n_slots: nothing to select
    std::vector<int32_t> out(static_cast<size_t>(width));
    const int n = select_committed_indices(lim, width, params.sink_tokens,
                                           params.recent_tokens, out.data());
    out.resize(static_cast<size_t>(n));
    return out;
}

// Softmax over `n` tapped-slot scores plus one virtual FP32 sink logit that
// carries a zero value row. `scores` holds one row of q·k scores for a single
// head; `valid` marks gathered slots inside the committed bound. Returns the
// attention output over `v` (n x dv, row-major; may be null to fetch weights
// only) into `out` (dv floats). Writes the sink weight to *sink_w when non-null.
// All arithmetic is FP32 like the reference: the sink renormalizes but adds
// nothing to the weighted sum.
inline void attend_with_sink(const float *scores, const bool *valid, int n,
                             float sink_logit, const float *v, int dv,
                             float *out, float *sink_w) {
    float max_s = sink_logit;
    for (int i = 0; i < n; ++i)
        if (valid[i] && scores[i] > max_s) max_s = scores[i];
    double denom = std::exp(static_cast<double>(sink_logit - max_s));
    for (int i = 0; i < n; ++i)
        if (valid[i]) denom += std::exp(static_cast<double>(scores[i] - max_s));
    const float p_sink = static_cast<float>(
        std::exp(static_cast<double>(sink_logit - max_s)) / denom);
    for (int d = 0; d < dv; ++d) out[d] = 0.0f;
    for (int i = 0; i < n; ++i) {
        if (!valid[i]) continue;
        const float p = static_cast<float>(
            std::exp(static_cast<double>(scores[i] - max_s)) / denom);
        if (v)
            for (int d = 0; d < dv; ++d) out[d] += p * v[static_cast<size_t>(i) * dv + d];
    }
    if (sink_w) *sink_w = p_sink;
}

// Low-rank output bridge: x[i][:] += o_low[i][:] @ o_up^T, FP32 throughout.
// x is m x D row-major, o_low is m x r, o_up is D x r (the [D, r_o] weight).
// A zero delta skips the add, so zero-initialized o_up leaves x bitwise
// unchanged (0-ULP step-0 parity), including -0.0f inputs.
inline void apply_o_up(float *x, const float *o_low, const float *o_up,
                       int m, int r, int dim) {
    for (int i = 0; i < m; ++i) {
        float *row = x + static_cast<size_t>(i) * dim;
        const float *low = o_low + static_cast<size_t>(i) * r;
        for (int d = 0; d < dim; ++d) {
            const float *up = o_up + static_cast<size_t>(d) * r;
            float delta = 0.0f;
            for (int j = 0; j < r; ++j) delta += low[j] * up[j];
            if (delta != 0.0f) row[d] += delta;
        }
    }
}

} // namespace ls_gkv
