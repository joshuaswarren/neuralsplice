// ls_strata_worker.h: the LSP1 record loop for ls-worker-strata, pulled out
// of ls_worker_strata.cpp so a test can drive it over real channels with a
// fake engine (test_strata_worker.cpp, mirroring test_tqllm_worker).
//
// The loop is engine-free: Eng must provide
//     int64_t wire_d, n_vocab, n_layers;  int max_t;
//     float * hand_in, * hand_out;         // stage hand-off rows (mapped mem)
//     std::vector<int32_t> dummy_ids;
//     bool run(int T, const int32_t * toks, int64_t pos0, int32_t * out);
//     bool commit(int n_keep);
//     bool copy_logits(int t, float * host);
//     bool disp_failed();
//     bool reset();                        // drop every position: a new request
//     bool is_eog(int32_t tok);            // the token ends a generation
// and, under -DHAVE_STRATA_LS, `ver` for the strata_ls_* calls.
//
// Optionally the engine's own NextN (MTP) head, which drafts for LSP1_MANAGED
// rounds in process. `next[t]` is the token that follows row t of a window that
// started at pos0; rows 0..a are committed:
//     bool mtp_prefill(int T, const int32_t * next, int64_t pos0);
//     int mtp_propose(int T, const int32_t * next, int64_t pos0, int a,
//                     uint32_t K, uint32_t * out);   // proposals after row a
// The head reads the window's final residuals, so the loop calls one of them
// before the next window overwrites those rows.
//
// LS_STRATA_DIE(msg) handles every refusal. The default prints and exits;
// a test defines it to throw before including this header.

#ifndef LS_STRATA_WORKER_H
#define LS_STRATA_WORKER_H

#include "lsp1.h"
#include "ls_managed.h"
#include "spec_tree.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

[[noreturn]] static inline void ls_strata_die(const char * msg) {
    fprintf(stderr, "ls-worker-strata: %s\n", msg);
    exit(1);
}

#ifndef LS_STRATA_DIE
#define LS_STRATA_DIE(msg) ls_strata_die(msg)
#endif

// Does Eng carry the NextN head? Without it a MANAGED round offers nothing and
// verifies the anchor alone: a plain decode step with honest zero counters.
template <typename T, typename = void>
struct ls_has_mtp : std::false_type {};
template <typename T>
struct ls_has_mtp<T, std::void_t<decltype(std::declval<T &>().mtp_propose(
                         0, std::declval<const int32_t *>(), (int64_t) 0, 0,
                         (uint32_t) 0, std::declval<uint32_t *>()))>> : std::true_type {};

// Does Eng carry the tree-verify seam (spec_tree.h proposals -> one
// run_tree/commit_tree round)? path[] entries are proposal node indices
// with -1 = the anchor; n_keep counts path entries including the anchor.
// tree_sync gathers the accepted path's final residuals for the NextN
// head between tree_run and the next window run.
template <typename T, typename = void>
struct ls_has_tree : std::false_type {};
template <typename T>
struct ls_has_tree<T, std::void_t<
    decltype(std::declval<T &>().tree_cap((int64_t) 0, 0)),
    decltype(std::declval<T &>().tree_run(
        std::declval<const SpecTreeProposal &>(), (int32_t) 0, (int64_t) 0,
        std::declval<int32_t *>())),
    decltype(std::declval<T &>().tree_sync(std::declval<const int32_t *>(), 0)),
    decltype(std::declval<T &>().tree_commit(std::declval<const int32_t *>(), 0))>>
    : std::true_type {};

// Greedy accept walk over a spec_tree.h proposal, the proposal-index twin
// of strata::spec::walk_tree_greedy. argmax[0] is the target token after
// the anchor, argmax[i+1] the token after proposal node i. Fills
// path[0..a] (-1 = anchor, then accepted node indices) and
// emitted[0..a] (the target token following each committed row). Returns
// a: accepted proposal nodes; the round emits a + 1 tokens.
static int ls_tree_walk(const SpecTreeProposal & t, const int32_t * argmax,
                        int32_t * path, int32_t * emitted) {
    path[0] = -1;
    emitted[0] = argmax[0];
    int u = -1, a = 0;
    for (;;) {
        const int32_t target = argmax[u + 1];
        int m = -1;
        for (uint32_t v = 0; v < t.n; ++v)
            if ((int32_t) t.nodes[v].parent == u &&
                (int32_t) t.nodes[v].token == target) { m = (int) v; break; }
        if (m < 0) break;
        ++a;
        path[a] = m;
        emitted[a] = argmax[m + 1];
        u = m;
    }
    return a;
}

// spec_tree.h context for a managed tree round: the last cap-1 committed
// tokens, then the anchor — appended only when the history does not already
// end with it. Every round after the first anchors on the last emitted
// token, which observe_tok already recorded; appending unconditionally
// doubled the tail and made SuffixDraft's order >= 2 lookups miss (review
// on ns#182).
static int ls_tree_ctx(const std::vector<uint32_t> & hist, uint32_t anchor,
                       uint32_t * out, int cap) {
    const int hn = (int) std::min<size_t>(hist.size(), (size_t) cap - 1);
    int n = 0;
    for (int i = 0; i < hn; ++i)
        out[n++] = hist[hist.size() - hn + i];
    if (n == 0 || out[n - 1] != anchor)
        out[n++] = anchor;
    return n;
}

// Tree proposer for managed rounds: the NextN head's draft chain as the
// spine (its j-th draft is the depth-(j+1) candidate, valid only along the
// chain) plus SuffixDraft continuations off the committed tail. spec_tree_
// build calls propose() with path = ctx + the node's speculative ancestry
// (including the node's own token), so path_len - ctx_len - 1 is the
// node's depth below the anchor; the root call sees path = ctx.
struct LsTreeProposer : TreeProposer {
    const uint32_t * spine = nullptr;
    int spine_len = 0;
    SuffixDraft * suffix = nullptr;
    int ctx_len = 0;
    float floor = 0.02f;
    float spine_fallback = 0.72f;   // no per-draft probs: the measured top-1 rate

    int propose(const uint32_t * path, int path_len, SpecCand * out,
                int k) override {
        const int depth = path_len - ctx_len;
        float sp = 0.0f;
        uint32_t stok = 0;
        if (depth >= 0 && depth < spine_len) {
            bool on_spine = true;
            for (int i = 0; i < depth; ++i)
                if (path[ctx_len + i] != (uint32_t) spine[i]) {
                    on_spine = false;
                    break;
                }
            if (on_spine) {
                stok = spine[depth];
                sp = spine_fallback;
            }
        }
        SpecCand sb[8];
        const int ns = suffix != nullptr
                           ? suffix->propose(path, path_len, sb, 8) : 0;
        int m = 0;
        if (sp >= floor && m < k) { out[m].token = stok; out[m].prior = sp; ++m; }
        for (int i = 0; i < ns && m < k; ++i) {
            if (sb[i].prior < floor) continue;
            bool dup = false;
            for (int j = 0; j < m; ++j)
                if (out[j].token == sb[i].token) {
                    out[j].prior = std::max(out[j].prior, sb[i].prior);
                    dup = true;
                }
            if (!dup) out[m++] = sb[i];
        }
        std::sort(out, out + m,
                  [](const SpecCand & x, const SpecCand & y) {
                      return x.prior > y.prior;
                  });
        return m;
    }
};

// Tree proposals on unless LS_STRATA_TREE=0. Engine capability is still
// required (ls_has_tree) — this only gates the experiment.
static bool ls_strata_tree_enabled() {
    const char * v = getenv("LS_STRATA_TREE");
    return v == nullptr || v[0] != '0';
}

// argmax over a fp32 logits row: strictly-greater compare, so ties keep
// the lowest index — identical to the scalar loop this replaces. The
// branchy scan tops out ~6-12ms on a 248K vocab; NEON runs it ~10x down.
// Kept verbatim from ls_worker_llamacpp.cpp: Strata's windows return the
// argmax themselves, but the patched parts paths compute it host-side.
[[maybe_unused]]
static int32_t argmax_f32(const float * x, int32_t n) {
#if defined(__ARM_NEON)
    int32_t i = 0;
    if (n >= 4) {
    float32x4_t vmax = vld1q_f32(x);
    int32x4_t  vidx = {0, 1, 2, 3};
    int32x4_t  cur = {4, 5, 6, 7};
    const int32x4_t step = vdupq_n_s32(4);
    for (i = 4; i + 4 <= n; i += 4) {
        float32x4_t xv = vld1q_f32(x + i);
        uint32x4_t  m = vcgtq_f32(xv, vmax);      // NaN-safe: false on NaN
        vmax = vbslq_f32(m, xv, vmax);
        vidx = vbslq_s32(m, cur, vidx);
        cur = vaddq_s32(cur, step);
    }
    // reduce 4 lanes: best value, lowest index on ties
    float bv[4]; int32_t bi[4];
    vst1q_f32(bv, vmax); vst1q_s32(bi, vidx);
    int32_t best = bi[0]; float bvf = bv[0];
    for (int j = 1; j < 4; j++)
        if (bv[j] > bvf || (bv[j] == bvf && bi[j] < best)) {
            bvf = bv[j]; best = bi[j];
    }
    for (; i < n; i++)
        if (x[i] > bvf) { bvf = x[i]; best = i; }
    return best;
    }
    int32_t best = 0;
    for (int32_t v = 1; v < n; v++)
        if (x[v] > x[best]) best = v;
    return best;
#else
    int32_t best = 0;
    for (int32_t v = 1; v < n; v++)
        if (x[v] > x[best]) best = v;
    return best;
#endif
}

// fp32 -> fp16 (round-to-nearest-even, flush denorms); SEND_LOGITS payloads
static uint16_t f32_to_f16(float x) {
    uint32_t b;
    memcpy(&b, &x, 4);
    uint32_t sign = (b >> 16) & 0x8000u;
    int e = (int) ((b >> 23) & 0xff) - 112;
    uint32_t m = b & 0x7fffffu;
    if (e <= 0)   return (uint16_t) sign;
    // NaN and Inf stay so: the door refuses such a row, but a large finite logit wins the sample.
    if (e == 255 - 112) return (uint16_t) (sign | (m ? 0x7e00u : 0x7c00u));
    if (e >= 31)  return (uint16_t) (sign | 0x7bffu);
    return (uint16_t) (sign | ((e << 10) +
            ((m + 0xfffu + (m >> 13 & 1)) >> 13)));
}

// fp32 -> bf16 (round-to-nearest-even); wire KV records carry bf16 bits
[[maybe_unused]]
static uint16_t f32_to_bf16(float x) {
    uint32_t b;
    memcpy(&b, &x, 4);
    return (uint16_t) ((b + 0x7fffu + ((b >> 16) & 1)) >> 16);
}

[[maybe_unused]]
static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

struct LsStrataServeOpts {
    bool first = false;
    bool last = false;
    int lo = 0;
    int hi = -1;
    std::string report;             // optional --report path
    std::string loaded_file;        // optional --loaded-file: written after kv import
};

// The record loop. Owns `pos` and the pending-window bookkeeping; emits one
// reply per input record (control ops emit nothing). Returns 0 on EOS.
template <class Eng>
static int ls_strata_serve(Eng & eng,
                           lsp1_channel * in, lsp1_channel * out,
                           lsp1_channel * kv_out, lsp1_channel * kv_in,
                           const LsStrataServeOpts & o) {
    const bool first = o.first, last = o.last;
    (void) kv_out; (void) kv_in;   // used under HAVE_STRATA_LS only

    // Window commit bookkeeping: run() leaves the last window tentative; it
    // is committed (Verifier::commit) lazily — before the next window, at a
    // COMMIT record (which may shrink it), or on exit. A MANAGED round keeps
    // only its emitted rows; `pos` already stands past them.
    int64_t pos = 0;
    int pending_t = 0;              // rows of the last, still tentative window
    int pending_keep = 0;           // the rows of it that the commit keeps
    bool pending_tree = false;      // the tentative window is a tree round
    std::vector<int32_t> pending_path;  // tree: accepted path, -1 = anchor
    const bool dbg = getenv("LS_DEBUG") != nullptr;
    // Tree proposals (LS_STRATA_TREE=0 disables): the committed token tail
    // feeds SuffixDraft, and each managed round offers the NextN spine plus
    // suffix continuations as one verified tree window.
    const bool tree_on = ls_strata_tree_enabled();
    SuffixDraft tree_suffix;
    LsTreeProposer tree_prop;
    tree_prop.suffix = &tree_suffix;
    std::vector<uint32_t> tok_hist;   // committed token ids (first stage)
    auto observe_tok = [&](uint32_t t) {
        tree_suffix.observe(t);
        tok_hist.push_back(t);
        if (tok_hist.size() > 16384)
            tok_hist.erase(tok_hist.begin(), tok_hist.begin() + 8192);
    };

    // The last whole-model window, for the NextN head: where it started, the
    // token after each row, and the last committed row. Live until the head
    // has read the window's residuals or the next window overwrites them.
    struct HeadTail {
        bool live = false;
        int64_t pos0 = 0;
        int a = 0;
        std::vector<int32_t> next;
    } tail;
    auto head_catch_up = [&]() {
        if constexpr (ls_has_mtp<Eng>::value) {
            if (tail.live && !eng.mtp_prefill((int) tail.next.size(), tail.next.data(), tail.pos0))
                LS_STRATA_DIE("mtp prefill failed");
        }
        tail.live = false;
    };

#ifdef HAVE_STRATA_LS
    // kv-in: decode side of the phase split — consume 2 records per QSA layer
    // ([n_kv,n_pos,hd] bf16 K then V), import into the cache, then resume
    // decode at pos = n_pos. Mirrors the llamacpp worker's import loop.
    if (kv_in) {
        if (!o.loaded_file.empty()) {
            FILE * f = fopen(o.loaded_file.c_str(), "w");
            if (f) { fputc('1', f); fclose(f); }
        }
        std::vector<uint16_t> kbuf, vbuf;
        std::vector<float> kf, vf;
        uint32_t shape[3], flags;
        std::vector<uint8_t> kvb(lsp1_channel_capacity(kv_in));
        for (int64_t il = 0; il < eng.n_layers; il++) {
            int32_t n_kv = 0, n_pos = 0, hd = 0;
            // BINDING: strata-ls-porting.txt — returns >0 only for the
            // stage's QSA layers; other layer kinds carry no KV records.
            if (strata_ls_kv_shape(eng.ver, (int32_t) il, &n_kv, &n_pos, &hd) <= 0)
                continue;
            uint32_t kdims[3] = { 0, 0, 0 };
            for (int kv = 0; kv < 2; kv++) {
                int rc = lsp1_consume(kv_in, kvb.data(), kvb.size(), shape, &flags, 600.0);
                if (rc <= 0) LS_STRATA_DIE("kv-in consume timeout");
                uint32_t dims[3] = { 0, 0, 0 };
                int nd = 0;
                for (int d = 0; d < 3; d++) if (shape[d]) dims[nd++] = shape[d];
                if (nd < 2) LS_STRATA_DIE("kv-in record rank < 2");
                if (dims[0] != (uint32_t) n_kv) LS_STRATA_DIE("kv head count mismatch");
                const int np   = (int) dims[1];
                const int hd_r = nd > 2 ? (int) dims[2] : 1;
                const size_t n = (size_t) n_kv * np * hd_r;
                const size_t wire_n = (size_t) dims[0] * dims[1] * dims[2];
                if (wire_n != n) LS_STRATA_DIE("kv-in record size mismatch");
                if (kv == 0) {
                    kdims[0] = dims[0]; kdims[1] = dims[1]; kdims[2] = dims[2];
                    kbuf.resize(n); kf.resize(n);
                    memcpy(kbuf.data(), kvb.data(), n * 2);
                    pos = np;
                } else {
                    if (dims[0] != kdims[0] || dims[1] != kdims[1] ||
                        dims[2] != kdims[2]) LS_STRATA_DIE("kv-in V shape != K shape");
                    vbuf.resize(n); vf.resize(n);
                    memcpy(vbuf.data(), kvb.data(), n * 2);
                }
            }
            for (size_t i = 0; i < kf.size(); i++) kf[i] = bf16_to_f32(kbuf[i]);
            for (size_t i = 0; i < vf.size(); i++) vf[i] = bf16_to_f32(vbuf[i]);
            if (strata_ls_kv_write(eng.ver, (int32_t) il, kf.data(), vf.data(),
                                   (int32_t) pos) != 0)
                LS_STRATA_DIE("kv write failed");
        }
        lsp1_consume(kv_in, kvb.data(), kvb.size(), shape, &flags, 60.0);
        fprintf(stderr, "ls-worker-strata: imported kv, pos=%lld\n", (long long) pos);
    }
#endif

    auto flush_pending = [&]() {
        if (pending_t > 0) {
            bool ok;
            if (pending_tree) {
                if constexpr (ls_has_tree<Eng>::value)
                    ok = eng.tree_commit(pending_path.data(), pending_keep);
                else
                    ok = false;  // unreachable: only a tree round sets it
            } else {
                ok = eng.commit(pending_keep);
            }
            if (!ok) LS_STRATA_DIE("commit failed");
            pending_t = pending_keep = 0;
            pending_tree = false;
            pending_path.clear();
        }
    };
    auto eog_at = [&](const int32_t * toks, int n) -> uint32_t {
        for (int i = 0; i < n; i++)
            if (eng.is_eog(toks[i])) return (uint32_t) (i + 1) << LSP1_EOG_SHIFT;
        return 0;
    };

    std::vector<uint8_t> buf;
    std::vector<float> h_out;
    std::vector<int32_t> toks((size_t) (eng.max_t > 0 ? eng.max_t : 1)), vtoks;
    std::vector<float> logits;
    for (;;) {
        uint32_t shape[3], flags;
        if (buf.size() < lsp1_channel_capacity(in))
            buf.resize(lsp1_channel_capacity(in));
        int rc = lsp1_consume(in, buf.data(), buf.size(), shape, &flags, 600.0);
        if (rc <= 0) LS_STRATA_DIE("consume timeout");
        bool pending_end = !!(flags & LSP1_END_OF_SESSION);

        if (flags & LSP1_COMMIT) {
            // spec-decode trim: drop the last n_trim ingested positions.
            // Expressible only inside the still-tentative last window —
            // Verifier::commit keeps a prefix of it. A deeper trim needs
            // strata_ls_seq_rm over the committed tail (patch).
            uint64_t nb = 1;
            for (int i = 0; i < 3; i++)
                if (shape[i]) nb *= shape[i];
            nb *= lsp1_channel_dtype_size(in);
            if (nb < 4) LS_STRATA_DIE("commit payload < 4 bytes");
            const uint32_t n_trim = *(const uint32_t *) buf.data();
            if ((flags & LSP1_RESET) || n_trim == UINT32_MAX) {
                // request boundary (COMMIT 0xFFFFFFFF): every position goes
                flush_pending();
                if (!eng.reset()) LS_STRATA_DIE("reset failed");
                pos = 0;
                tail.live = false;
            } else if (n_trim == 0) {
                flush_pending();
            } else {
                if (n_trim > (uint32_t) pending_keep)
                    LS_STRATA_DIE("commit trim crosses a committed window (needs strata_ls_seq_rm)");
                const int n_keep = pending_keep - (int) n_trim;
                if (n_keep < 1) LS_STRATA_DIE("commit trims the whole last window");
                bool ok;
                if (pending_tree) {
                    if constexpr (ls_has_tree<Eng>::value)
                        ok = eng.tree_commit(pending_path.data(), n_keep);
                    else
                        ok = false;  // unreachable: only a tree round sets it
                } else {
                    ok = eng.commit(n_keep);
                }
                if (!ok) LS_STRATA_DIE("commit failed");
                pending_t = pending_keep = 0;
                pending_tree = false;
                pending_path.clear();
                pos -= (int64_t) n_trim;
                tail.live = false;  // its rows past the trim never happened
                // The trimmed tokens never happened either: drop them from
                // the observed history so the next tree round's suffix
                // context does not see the rolled-back tail. (SuffixDraft's
                // n-gram counts are not rolled back — a trim is rare and
                // the counts only bias proposal order, never correctness.)
                const size_t hist_drop = std::min<size_t>(tok_hist.size(), n_trim);
                tok_hist.resize(tok_hist.size() - hist_drop);
            }
            if (dbg) fprintf(stderr, "COMMIT trim=%u pos=%lld\n",
                             n_trim, (long long) pos);
            if (pending_end) break;
            continue; /* control op: emit nothing */
        }

        if (flags & (LSP1_ROOT_SNAP | LSP1_ROOT_RESTORE | LSP1_ROOT_DROP)) {
            // No parked root image on this engine: every op answers status 9
            // (unsupported), so the door reseeds instead of restoring.
            const uint32_t reply[2] = { 9, (uint32_t) pos };
            const uint32_t rshape[3] = { 1, 2, 1 };
            lsp1_produce(out, reply, sizeof reply, rshape, 0, pending_end);
            if (pending_end) break;
            continue;
        }

        if (flags & LSP1_MANAGED) {
            // One managed round: payload u32 {anchor, K}. The NextN head
            // proposes up to K tokens after anchor, one window verifies
            // [anchor, proposals], and the window keeps the rows up to the
            // first rejection. Every emitted token is a target argmax.
            if (!(first && last))
                LS_STRATA_DIE("managed op requires --first --last");
            uint64_t nb = 1;
            for (int i = 0; i < 3; i++)
                if (shape[i]) nb *= shape[i];
            nb *= lsp1_channel_dtype_size(in);
            if (nb < 8) LS_STRATA_DIE("managed payload < 8 bytes");
            const int32_t anchor = ((const int32_t *) buf.data())[0];
            const uint32_t K = std::min(((const uint32_t *) buf.data())[1],
                                        (uint32_t) (eng.max_t - 1));
            const auto t0 = std::chrono::steady_clock::now();
            flush_pending();
            std::vector<uint32_t> drafts(K + 1);
            uint32_t n = 0;
            if constexpr (ls_has_mtp<Eng>::value) {
                // The head drafts from the last window's rows only when that
                // window's last committed row is what produced the anchor.
                if (tail.live && K > 0 && tail.next[(size_t) tail.a] == anchor) {
                    const int got = eng.mtp_propose((int) tail.next.size(), tail.next.data(),
                                                    tail.pos0, tail.a, K, drafts.data());
                    if (got < 0) LS_STRATA_DIE("mtp propose failed");
                    n = std::min((uint32_t) got, K);
                    tail.live = false;
                }
            }
            head_catch_up();
            const auto t1 = std::chrono::steady_clock::now();
            const auto us = [](auto d) {
                return (uint32_t) std::chrono::duration_cast<std::chrono::microseconds>(d).count();
            };

            // One spec_tree.h tree round first: the NextN spine plus suffix
            // continuations verified as a single branched window (W = the
            // engine's tree cap). Emits exactly the target argmax chain, so
            // the round is lossless like the linear path below; falls
            // through to it when the engine lacks the seam, the cap is < 2,
            // or the proposal comes back empty.
            bool tree_done = false;
            if (tree_on) {
                if constexpr (ls_has_tree<Eng>::value) {
                    const int cap = eng.tree_cap(pos, (int) SpecTreeProposal::MAX_W + 1);
                    if (cap >= 2) {
                        uint32_t ctx_buf[SuffixDraft::ORDER];
                        const int ctx_len = ls_tree_ctx(tok_hist, (uint32_t) anchor,
                                                        ctx_buf, SuffixDraft::ORDER);
                        tree_prop.spine = drafts.data();
                        tree_prop.spine_len = (int) n;
                        tree_prop.ctx_len = ctx_len;
                        SpecTreeParams tp;
                        tp.budget = (uint32_t) (cap - 1);
                        tp.depth = 5;
                        tp.branch = 2;
                        SpecTreeProposal prop;
                        spec_tree_build(tree_prop, ctx_buf, ctx_len, tp, prop);
                        if (prop.n >= 1) {
                            int32_t argmax[SpecTreeProposal::MAX_W + 1];
                            int32_t tpath[SpecTreeProposal::MAX_W + 1];
                            int32_t temit[SpecTreeProposal::MAX_W + 1];
                            bool ok = eng.tree_run(prop, anchor, pos, argmax);
                            // Same retry as generate.cpp: a too-large first
                            // capture can fail on VRAM; halve the tree once.
                            while (!ok && prop.n > 1 &&
                                   eng.err.find("out of memory") != std::string::npos) {
                                prop.n = std::max<uint32_t>(1, prop.n / 2);
                                ok = eng.tree_run(prop, anchor, pos, argmax);
                            }
                            if (!ok) LS_STRATA_DIE("tree window run failed");
                            if (eng.disp_failed()) LS_STRATA_DIE("expert dispatch failed");
                            const int a = ls_tree_walk(prop, argmax, tpath, temit);
                            const int emit = a + 1;
                            const auto t2 = std::chrono::steady_clock::now();
                            const int64_t pos0 = pos;
                            pending_t = (int) prop.n + 1;
                            pending_keep = emit;
                            pending_tree = true;
                            pending_path.assign(tpath, tpath + emit);
                            pos += emit;
                            // Gather the accepted path's residuals before the
                            // next window overwrites final_R_all().
                            if (!eng.tree_sync(tpath, emit))
                                LS_STRATA_DIE("tree residual sync failed");
                            if constexpr (ls_has_mtp<Eng>::value) {
                                tail.live = true;
                                tail.pos0 = pos0;
                                tail.a = a;
                                tail.next.assign(temit, temit + emit);
                            }
                            for (int i = 0; i < emit; ++i)
                                observe_tok((uint32_t) temit[i]);
                            const uint32_t eog = eog_at(temit, emit);
                            const uint32_t oshape[3] = { 1, (uint32_t) emit, 1 };
                            lsp1_produce(out, temit, (uint64_t) emit * 4, oshape,
                                         eog | LSP1_MANAGED_DONE, false);
                            const uint32_t stats[LSP1_MANAGED_STATS] = {
                                prop.n, (uint32_t) a, (uint32_t) prop.n + 1,
                                us(t1 - t0), us(t2 - t1), 0 };
                            const uint32_t sshape[3] = { 1, LSP1_MANAGED_STATS, 1 };
                            lsp1_produce(out, stats, sizeof stats, sshape, 0, pending_end);
                            if (dbg)
                                fprintf(stderr, "MANAGED-TREE anchor=%d nodes=%u accepted=%d pos=%lld\n",
                                        anchor, prop.n, a, (long long) pos);
                            if (pending_end) break;
                            tree_done = true;
                        }
                    }
                }
            }
            if (tree_done) continue;

            const int T = (int) n + 1;
            std::vector<int32_t> window((size_t) T), rows((size_t) T);
            window[0] = anchor;
            for (uint32_t i = 0; i < n; i++) window[i + 1] = (int32_t) drafts[i];
            if (!eng.run(T, window.data(), pos, rows.data())) LS_STRATA_DIE("managed window run failed");
            if (eng.disp_failed()) LS_STRATA_DIE("expert dispatch failed");
            const ManagedRound r = managed_resolve(drafts.data(), n, (const uint32_t *) rows.data(), (uint32_t) T, 0);
            if (!r.ok) LS_STRATA_DIE("managed verify left no correction row");
            const int64_t pos0 = pos;
            pending_t = T;
            pending_keep = (int) r.emit;
            pending_tree = false;
            pending_path.clear();
            pos += r.emit;
            const auto t2 = std::chrono::steady_clock::now();
            if constexpr (ls_has_mtp<Eng>::value) {
                tail.live = true;
                tail.pos0 = pos0;
                tail.a = (int) r.accepted;
                tail.next.assign(rows.begin(), rows.end());
            }
            for (int i = 0; i < (int) r.emit; ++i)
                observe_tok((uint32_t) rows[i]);
            const uint32_t eog = eog_at(rows.data(), (int) r.emit);
            const uint32_t oshape[3] = { 1, r.emit, 1 };
            lsp1_produce(out, rows.data(), (uint64_t) r.emit * 4, oshape,
                         eog | LSP1_MANAGED_DONE, false);
            // draft_us, verify_us, commit_us: the commit runs before the next window
            const uint32_t stats[LSP1_MANAGED_STATS] = { n, r.accepted, (uint32_t) T, us(t1 - t0), us(t2 - t1), 0 };
            const uint32_t sshape[3] = { 1, LSP1_MANAGED_STATS, 1 };
            lsp1_produce(out, stats, sizeof stats, sshape, 0, pending_end);
            if (dbg)
                fprintf(stderr, "MANAGED anchor=%d offered=%u accepted=%u pos=%lld\n",
                        anchor, n, r.accepted, (long long) pos);
            if (pending_end) break;
            continue;
        }

        if (flags & LSP1_DRAFT) {
            // spec-decode drafting: payload u32 {anchor, K}; run K greedy
            // single-token windows and emit the K proposed ids. Whole-model
            // workers only, mirroring the llamacpp draft arm.
            if (!(first && last))
                LS_STRATA_DIE("draft op requires --first --last");
            uint64_t nb = 1;
            for (int i = 0; i < 3; i++)
                if (shape[i]) nb *= shape[i];
            nb *= lsp1_channel_dtype_size(in);
            if (nb < 8) LS_STRATA_DIE("draft payload < 8 bytes");
            const uint32_t anchor = ((const uint32_t *) buf.data())[0];
            const uint32_t K = ((const uint32_t *) buf.data())[1];
            if (K == 0 || K > 512) LS_STRATA_DIE("bad draft K");
            std::vector<uint32_t> out_toks(K);
            head_catch_up();
            int32_t cur = (int32_t) anchor;
            for (uint32_t i = 0; i < K; i++) {
                flush_pending();
                int32_t one = -1;
                auto _d0 = std::chrono::steady_clock::now();
                if (!eng.run(1, &cur, pos, &one)) LS_STRATA_DIE("draft run failed");
                // a one-token window self-commits; no pending entry
                pos += 1;
                out_toks[i] = (uint32_t) one;
                cur = one;
                if (dbg)
                    fprintf(stderr, "draft %u/%u %.2fms pos=%lld\n", i + 1, K,
                            std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - _d0).count(),
                            (long long) pos);
            }
            uint32_t dshape[3] = { 1, K, 1 };
            lsp1_produce(out, out_toks.data(), (uint64_t) K * 4, dshape,
                         flags & ~(LSP1_END_OF_SESSION | LSP1_DRAFT),
                         pending_end);
            if (pending_end) break;
            continue;
        }

        const int S = (int) (shape[1] ? shape[1] : shape[0]);
        if (dbg)
            fprintf(stderr, "IN shape=[%u,%u,%u]\n", shape[0], shape[1], shape[2]);

        // Chunk the record into verify windows of at most max_t rows.
        if (!first) {
            if (shape[2] != (uint32_t) eng.wire_d)
                LS_STRATA_DIE("hidden record width is not the stage hand-off size "
                              "(hc*n_embd + n_embd + hc per token)");
        }
        if (!last)
            h_out.resize((size_t) S * (size_t) eng.wire_d);
        if (last) vtoks.resize((size_t) S);
        const bool verify_rows = last && (flags & LSP1_VERIFY);

        for (int off = 0; off < S; off += eng.max_t) {
            const int T = std::min((int64_t) eng.max_t, (int64_t) S - off);
            flush_pending();
            int32_t * ids = nullptr;
            if (first) {
                ids = (int32_t *) (buf.data() + (size_t) off * 4);
            } else {
                // stage the hand-off rows [R|bo|inj] per token, then run
                memcpy(eng.hand_in, buf.data() + (size_t) off * (size_t) eng.wire_d * 4,
                       (size_t) T * (size_t) eng.wire_d * 4);
                ids = eng.dummy_ids.data();
            }
            head_catch_up();
            auto _t0 = std::chrono::steady_clock::now();
            if (!eng.run(T, ids, pos, toks.data())) LS_STRATA_DIE("window run failed");
            if (eng.disp_failed()) LS_STRATA_DIE("expert dispatch failed");
            if constexpr (ls_has_mtp<Eng>::value) {
                if (first && last) {
                    // row t is followed by the record's next id, or the argmax past its end
                    tail.live = true;
                    tail.pos0 = pos;
                    tail.a = T - 1;
                    tail.next.assign(ids + 1, ids + T);
                    tail.next.push_back(off + T < S ? ((const int32_t *) buf.data())[off + T] : toks[T - 1]);
                }
            }
            pos += T;
            pending_t = pending_keep = T;
            pending_tree = false;
            pending_path.clear();
            if (first)
                for (int t = 0; t < T; ++t) observe_tok((uint32_t) ids[t]);
            if (dbg)
                fprintf(stderr, "COMPUTE T=%d %.2fms pos=%lld\n", T,
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - _t0).count(),
                        (long long) pos);

            if (last) {
                for (int t = 0; t < T; t++) vtoks[(size_t) off + t] = toks[t];
            } else {
                memcpy(h_out.data() + (size_t) off * (size_t) eng.wire_d,
                       eng.hand_out, (size_t) T * (size_t) eng.wire_d * 4);
            }
        }

        if (last) {
            if (verify_rows) {
                // specsplit verify: one argmax per position, (1,S,1) u32.
                std::vector<uint32_t> rows((size_t) S);
                for (int i = 0; i < S; i++) rows[i] = (uint32_t) vtoks[i];
                uint32_t vshape[3] = { 1, (uint32_t) S, 1 };
                lsp1_produce(out, rows.data(), (uint64_t) S * 4, vshape,
                             (flags & ~LSP1_END_OF_SESSION) | eog_at(vtoks.data(), S), pending_end);
            } else {
                uint32_t tok = (uint32_t) vtoks[S - 1];
                uint32_t oshape[3] = { 1, 1, 1 };
                lsp1_produce(out, &tok, sizeof tok, oshape,
                             (flags & ~LSP1_END_OF_SESSION) | eog_at(&vtoks[S - 1], 1), pending_end);
            }
            if (flags & LSP1_SEND_LOGITS) {
                static std::vector<uint16_t> hbuf;
                if (verify_rows) {
                    // worker_mlx parity: per-position top1-top2 gap, fp16 —
                    // for the last window's rows (the only logits readable).
                    hbuf.resize((size_t) pending_t);
                    logits.resize((size_t) eng.n_vocab);
                    for (int t = 0; t < pending_t; t++) {
                        if (!eng.copy_logits(t, logits.data()))
                            LS_STRATA_DIE("copy_logits failed");
                        const int32_t best = vtoks[(size_t) S - pending_t + t];
                        const float top1 = logits[best];
                        float top2 = -1e30f;
                        for (int64_t v = 0; v < eng.n_vocab; v++)
                            if (v != (int64_t) best && logits[v] > top2)
                                top2 = logits[v];
                        hbuf[t] = f32_to_f16(top1 - top2);
                    }
                    uint32_t gshape[3] = { 1, (uint32_t) pending_t, 1 };
                    lsp1_produce(out, hbuf.data(), (uint64_t) pending_t * 2,
                                 gshape, 0, false);
                } else {
                    logits.resize((size_t) eng.n_vocab);
                    if (!eng.copy_logits(pending_t - 1, logits.data()))
                        LS_STRATA_DIE("copy_logits failed");
                    hbuf.resize((size_t) eng.n_vocab);
                    for (int64_t i = 0; i < eng.n_vocab; i++)
                        hbuf[i] = f32_to_f16(logits[i]);
                    uint32_t lshape[3] = { 1, 1, (uint32_t) eng.n_vocab };
                    lsp1_produce(out, hbuf.data(), (uint64_t) eng.n_vocab * 2,
                                 lshape, 0, false);
                }
            }
        } else {
            uint32_t oshape[3] = { 1, (uint32_t) S, (uint32_t) eng.wire_d };
            lsp1_produce(out, h_out.data(), h_out.size() * 4, oshape,
                         flags & ~LSP1_END_OF_SESSION, pending_end);
        }
        if (flags & LSP1_EXPORT_KV) {
#ifdef HAVE_STRATA_LS
            // BINDING: strata-ls-porting.txt — QSA layers' K/V stream as
            // [n_kv,n_pos,hd] bf16 records (K then V per layer, layer order),
            // then an EOS sentinel. Mirrors worker_mlx's --chan-kv export.
            if (!kv_out) LS_STRATA_DIE("EXPORT_KV without --chan-kv");
            std::vector<float> kvf, vvf;
            std::vector<uint16_t> kvb;
            int n_exported = 0;
            for (int64_t il = o.lo; il < o.hi; il++) {
                int32_t n_kv = 0, n_pos = 0, hd = 0;
                if (strata_ls_kv_shape(eng.ver, (int32_t) il, &n_kv, &n_pos, &hd) <= 0)
                    continue;   // GDN layers carry no KV records
                kvf.resize((size_t) n_kv * n_pos * hd);
                vvf.resize((size_t) n_kv * n_pos * hd);
                kvb.resize((size_t) n_kv * n_pos * hd);
                if (strata_ls_kv_read(eng.ver, (int32_t) il, kvf.data(), vvf.data()) <= 0)
                    LS_STRATA_DIE("kv read failed");
                uint32_t kshape[3] = { (uint32_t) n_kv, (uint32_t) n_pos,
                                       (uint32_t) hd };
                for (size_t e = 0; e < kvb.size(); e++)
                    kvb[e] = f32_to_bf16(kvf[e]);
                lsp1_produce(kv_out, kvb.data(), (uint64_t) kvb.size() * 2,
                             kshape, 0, false);
                for (size_t e = 0; e < kvb.size(); e++)
                    kvb[e] = f32_to_bf16(vvf[e]);
                lsp1_produce(kv_out, kvb.data(), (uint64_t) kvb.size() * 2,
                             kshape, 0, false);
                n_exported++;
            }
            uint16_t eos = 0;
            uint32_t eshape[3] = { 1, 0, 0 };
            lsp1_produce(kv_out, &eos, 2, eshape, LSP1_END_OF_SESSION, true);
            fprintf(stderr, "ls-worker-strata: kv exported %d layers\n", n_exported);
            if (last)
                break; // consumer role hands off to the decode stage
#else
            LS_STRATA_DIE("EXPORT_KV requires strata_ls_kv_* (strata_ls patch)");
#endif
        }
        if (pending_end) break;
    }

    flush_pending();
    if (!o.report.empty()) {
        FILE * f = fopen(o.report.c_str(), "w");
        if (f) {
            fprintf(f, "{\"engine\":\"strata\",\"layers\":[%d,%d],\"pos\":%lld}\n",
                    o.lo, o.hi, (long long) pos);
            fclose(f);
        }
    }
    return 0;
}

#endif // LS_STRATA_WORKER_H
