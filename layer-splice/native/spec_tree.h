#pragma once
// spec_tree.h - tree-draft proposal machinery for the W=16..24 tree verifier
// (3090 breakthrough plan, phase 2B/2C).
//
// What this header owns:
//   * SpecTreeProposal: the wire contract a W-row tree verifier consumes.
//     `n` nodes, topologically sorted so every parent index precedes its
//     children; parent == -1 anchors a node on the committed stream. The
//     verifier evaluates each node exactly once, keeps the longest fully
//     accepted path, and emits that path plus the rejection token — output
//     stays lossless for ANY tree this header produces.
//   * TreeProposer: per-node candidate source. Two implementations ship:
//     - MtpView: adapts an MTP/EAGLE-style "top-k tokens + priors at this
//       position" callback (the native NextN head, 0.766 top-1 accept on
//       Qwen4-35B-A3B, or an EAGLE-3 head when it lands).
//     - SuffixDraft: a bounded-order (<= 8) prompt-cache suffix table that
//       replays observed continuations at zero model cost. It only observes
//       committed/emitted tokens, never speculative ones.
//   * HybridProposer: merges MTP top-k with suffix candidates, deduped,
//     capped at B children per node.
//   * SpecTreeBuilder: Sequoia-style greedy tree grower — repeatedly attaches
//     the candidate with the highest cumulative path prior under a node
//     budget W and a depth cap.
//   * AcceptMoePruner: lossless tree-branch pruner. Drops low-survival leaves
//     whose removal frees the most unique routed experts until the tree's
//     unique-expert count stays under `ratio` (default 2.0x) of its pinned
//     best chain. Pruning only chooses WHICH branches get verified — every
//     emitted token still passes the exact verifier, so output losslessness
//     is structural, not approximate.
//   * expected_accepted(): the regime model E[tok] for a tree given
//     per-candidate-rank accept probabilities (matches the plan's DP table
//     conventions: p1/p2/p3 conditional per rank, no depth decay by default).
//
// Wire record (for a shared-memory or socket payload): 3 x u32 per node —
//   { token, parent (0xFFFFFFFF = anchor), prior as f32 bits }.
//
// This is a proposal-side artifact only: it never runs a model forward, so
// its own cost must stay well under the 0.5 ms per-round draft budget —
// spec_tree_sim measures it on every run.

#include <stdint.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

// ---------------------------------------------------------------- proposal
struct SpecTreeNode {
    int32_t  parent; // index into nodes[]; -1 = anchored on committed stream
    uint32_t token;
    float    prior;  // proposer's conditional accept estimate, (0,1]
};

struct SpecTreeProposal {
    static constexpr uint32_t MAX_W = 64;
    SpecTreeNode nodes[MAX_W];
    uint32_t     n = 0;
};

// 3 x u32 per node, for a shared-memory record or socket payload.
inline uint32_t spec_tree_pack(const SpecTreeProposal & t, uint32_t * out,
                               uint32_t cap) {
    if (cap < t.n * 3u) return 0;
    for (uint32_t i = 0; i < t.n; ++i) {
        out[i * 3 + 0] = t.nodes[i].token;
        out[i * 3 + 1] = t.nodes[i].parent < 0 ? 0xFFFFFFFFu
                                               : (uint32_t) t.nodes[i].parent;
        uint32_t bits;
        const float p = t.nodes[i].prior;
        __builtin_memcpy(&bits, &p, 4);
        out[i * 3 + 2] = bits;
    }
    return t.n;
}

inline uint32_t spec_tree_unpack(const uint32_t * rec, uint32_t n,
                                 SpecTreeProposal & t) {
    if (n > SpecTreeProposal::MAX_W) return 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t par = rec[i * 3 + 1];
        // parent is the anchor sentinel or a node index strictly below i
        // (topo-sorted). The u32 compare also rejects values >= 2^31 that a
        // signed cast would wrap into a negative, out-of-range index.
        if (par != 0xFFFFFFFFu && par >= i) return 0;
        t.nodes[i].parent = par == 0xFFFFFFFFu ? -1 : (int32_t) par;
        t.nodes[i].token = rec[i * 3 + 0];
        __builtin_memcpy(&t.nodes[i].prior, &rec[i * 3 + 2], 4);
    }
    t.n = n;
    return n;
}

// -------------------------------------------------------------- proposers
struct SpecCand {
    uint32_t token;
    float    prior; // conditional P(this candidate is the target's next token)
};

// A per-node candidate source. `path` holds the speculative token ids from
// the anchor down to and including the node being expanded; path_len >= 1.
struct TreeProposer {
    virtual ~TreeProposer() = default;
    virtual int propose(const uint32_t * path, int path_len,
                        SpecCand * out, int k) = 0;
};

// Adapts an MTP/EAGLE-style source that already knows top-k at a position:
// the caller supplies a callback that fills (token, prior) pairs. The same
// shape covers Strata's NextN head, an EAGLE-3 head, or a test oracle.
struct MtpView : TreeProposer {
    // fill(path, path_len, out, k) -> n candidates, priors as accept probs
    int (*fill)(const uint32_t * path, int path_len, SpecCand * out, int k,
                void * ctx) = nullptr;
    void * ctx = nullptr;

    int propose(const uint32_t * path, int path_len, SpecCand * out,
                int k) override {
        return fill ? fill(path, path_len, out, k, ctx) : 0;
    }
};

// Bounded-order prompt-cache suffix table ("zero-cost" overlay). For every
// order k = 1..ORDER it maps a rolling hash of the last k tokens to the
// most frequent continuations seen after that suffix. propose() walks the
// orders longest-first and returns the deepest hit with enough evidence.
//
// Cost: observe() is ORDER inserts of tiny records; propose() is ORDER hash
// probes. No allocation past build time; microsecond-range on a few
// thousand observed tokens.
class SuffixDraft : public TreeProposer {
public:
    static constexpr int ORDER = 8;   // max suffix length (DFlash2's ngram-8)
    static constexpr int TOP_M = 4;   // continuations kept per suffix

    struct Cont { uint32_t token = 0, count = 0; };
    struct Cell {
        uint64_t key = 0;         // hash of the k-suffix + order tag
        uint32_t total = 0;       // total observations at this suffix
        bool     used = false;    // keep key/total/used in first 13B (never splits a 64B line)
        Cont     cont[TOP_M];
    };

    explicit SuffixDraft(uint32_t n_cells = 1 << 16)
        : cells(n_cells),
          mask_((n_cells && (n_cells & (n_cells - 1u)) == 0)
                    ? (uint64_t)(n_cells - 1u)
                    : 0ull) {}

    // Feed the next committed/emitted token. Cheap enough to run inline.
    void observe(uint32_t tok) {
        const int max_k = hist_len_ < ORDER ? hist_len_ : ORDER;
        if (max_k == ORDER) {
            uint64_t keys[ORDER];
            size_t idxs[ORDER];
            hash_all_8(tail_, keys);
            for (int k = 0; k < ORDER; ++k) {
                const size_t idx = index_of(keys[k]);
                idxs[k] = idx;
                __builtin_prefetch(&cells[idx], 1, 1);
            }
            for (int k = 0; k < ORDER; ++k) {
                Cell & c = cells[idxs[k]];
                const uint64_t key = keys[k];
                if (!c.used) {
                    c.used = true;
                    c.key = key;
                    ++used_count_;
                }
                if (c.key != key) continue; // lost the hash race; table is lossy
                c.total++;
                bump(c, tok);
            }
        } else if (max_k > 0) {
            uint64_t keys[ORDER];
            size_t idxs[ORDER];
            for (int k = 1; k <= max_k; ++k) {
                const uint64_t key =
                    mix(hash_span(tail_ + (ORDER - k), k), (uint64_t) k);
                const size_t idx = index_of(key);
                keys[k - 1] = key;
                idxs[k - 1] = idx;
                __builtin_prefetch(&cells[idx], 1, 1);
            }
            for (int k = 0; k < max_k; ++k) {
                Cell & c = cells[idxs[k]];
                const uint64_t key = keys[k];
                if (!c.used) {
                    c.used = true;
                    c.key = key;
                    ++used_count_;
                }
                if (c.key != key) continue; // lost the hash race; table is lossy
                c.total++;
                bump(c, tok);
            }
        }
        for (int i = 0; i < ORDER - 1; ++i) tail_[i] = tail_[i + 1];
        tail_[ORDER - 1] = tok;
        ++hist_len_;
        if (hist_len_ > keep) hist_len_ -= keep / 2;
    }

    int propose(const uint32_t * path, int path_len, SpecCand * out,
                int k) override {
        const int max_order = path_len < ORDER ? path_len : ORDER;
        if (max_order <= 0) return 0;
        auto emit_cell = [&](const Cell & c) -> int {
            int m = 0;
            for (const Cont & x : c.cont) {
                if (x.token == 0 || x.count == 0 || m >= k) continue;
                out[m].token = x.token;
                // relative frequency at this suffix — the empirical accept
                // estimate for a replay candidate.
                out[m].prior = (float) x.count / (float) c.total;
                ++m;
            }
            return m;
        };
        if (max_order == ORDER) {
            // Fast path for longest-order hits: probe order 8 before computing
            // orders 7..1; on a miss, compute orders 7..1 in parallel and
            // prefetch all 7 slots to overlap L3 misses.
            const uint64_t h8 =
                mix(hash_span(path + path_len - ORDER, ORDER), (uint64_t) ORDER);
            const Cell & c8 = cells[index_of(h8)];
            if (c8.used && c8.key == h8 && c8.total >= min_evidence) {
                if (const int m = emit_cell(c8)) return m;
            }
            uint64_t keys[ORDER - 1];
            size_t idxs[ORDER - 1];
            hash_orders_1_to_7(path + path_len - (ORDER - 1), keys);
            for (int o = ORDER - 2; o >= 0; --o) {
                const size_t idx = index_of(keys[o]);
                idxs[o] = idx;
                __builtin_prefetch(&cells[idx], 0, 1);
            }
            for (int o = ORDER - 2; o >= 0; --o) {
                const Cell & c = cells[idxs[o]];
                if (!c.used || c.key != keys[o] || c.total < min_evidence)
                    continue;
                if (const int m = emit_cell(c)) return m;
            }
            return 0;
        }
        for (int order = max_order; order >= 1; --order) {
            const uint64_t h = mix(hash_span(path + path_len - order, order),
                                   (uint64_t) order);
            const Cell & c = cells[index_of(h)];
            if (!c.used || c.key != h || c.total < min_evidence)
                continue;
            if (const int m = emit_cell(c)) return m;
        }
        return 0;
    }

    // Minimum observations before a suffix may propose (spurious one-shot
    // matches are noise at tree width).
    uint32_t min_evidence = 2;
    int      keep = 1 << 16;        // observation window

    uint32_t cells_used() const { return used_count_; }

private:
    std::vector<Cell> cells;
    uint64_t mask_ = 0;
    uint32_t used_count_ = 0;
    uint32_t tail_[ORDER] = {};
    int      hist_len_ = 0;

    static inline uint64_t mix(uint64_t a, uint64_t b) {
        a ^= b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2);
        return a;
    }
    static inline uint64_t hash_span(const uint32_t * p, int n) {
        uint64_t h = 0xcbf29ce484222325ull;
        for (int i = 0; i < n; ++i) { h ^= p[i]; h *= 0x100000001b3ull; }
        return h;
    }
    // Step-major 8-lane FNV-1a: computes keys[k-1] = mix(hash_span(t+(8-k), k), k)
    // for k=1..8 bit-identically with full superscalar ILP across all 8 orders.
    static inline void hash_all_8(const uint32_t * t, uint64_t (&keys)[ORDER]) {
        constexpr uint64_t OFF = 0xcbf29ce484222325ull;
        constexpr uint64_t PRI = 0x100000001b3ull;
        const uint64_t t0 = t[0], t1 = t[1], t2 = t[2], t3 = t[3];
        const uint64_t t4 = t[4], t5 = t[5], t6 = t[6], t7 = t[7];
        uint64_t h8 = (OFF ^ t0) * PRI;
        uint64_t h7 = (OFF ^ t1) * PRI; h8 = (h8 ^ t1) * PRI;
        uint64_t h6 = (OFF ^ t2) * PRI; h7 = (h7 ^ t2) * PRI; h8 = (h8 ^ t2) * PRI;
        uint64_t h5 = (OFF ^ t3) * PRI; h6 = (h6 ^ t3) * PRI; h7 = (h7 ^ t3) * PRI; h8 = (h8 ^ t3) * PRI;
        uint64_t h4 = (OFF ^ t4) * PRI; h5 = (h5 ^ t4) * PRI; h6 = (h6 ^ t4) * PRI; h7 = (h7 ^ t4) * PRI; h8 = (h8 ^ t4) * PRI;
        uint64_t h3 = (OFF ^ t5) * PRI; h4 = (h4 ^ t5) * PRI; h5 = (h5 ^ t5) * PRI; h6 = (h6 ^ t5) * PRI; h7 = (h7 ^ t5) * PRI; h8 = (h8 ^ t5) * PRI;
        uint64_t h2 = (OFF ^ t6) * PRI; h3 = (h3 ^ t6) * PRI; h4 = (h4 ^ t6) * PRI; h5 = (h5 ^ t6) * PRI; h6 = (h6 ^ t6) * PRI; h7 = (h7 ^ t6) * PRI; h8 = (h8 ^ t6) * PRI;
        uint64_t h1 = (OFF ^ t7) * PRI; h2 = (h2 ^ t7) * PRI; h3 = (h3 ^ t7) * PRI; h4 = (h4 ^ t7) * PRI; h5 = (h5 ^ t7) * PRI; h6 = (h6 ^ t7) * PRI; h7 = (h7 ^ t7) * PRI; h8 = (h8 ^ t7) * PRI;
        keys[0] = mix(h1, 1ull);
        keys[1] = mix(h2, 2ull);
        keys[2] = mix(h3, 3ull);
        keys[3] = mix(h4, 4ull);
        keys[4] = mix(h5, 5ull);
        keys[5] = mix(h6, 6ull);
        keys[6] = mix(h7, 7ull);
        keys[7] = mix(h8, 8ull);
    }
    static inline void hash_orders_1_to_7(const uint32_t * t,
                                          uint64_t (&keys)[ORDER - 1]) {
        constexpr uint64_t OFF = 0xcbf29ce484222325ull;
        constexpr uint64_t PRI = 0x100000001b3ull;
        const uint64_t t0 = t[0], t1 = t[1], t2 = t[2], t3 = t[3];
        const uint64_t t4 = t[4], t5 = t[5], t6 = t[6];
        uint64_t h7 = (OFF ^ t0) * PRI;
        uint64_t h6 = (OFF ^ t1) * PRI; h7 = (h7 ^ t1) * PRI;
        uint64_t h5 = (OFF ^ t2) * PRI; h6 = (h6 ^ t2) * PRI; h7 = (h7 ^ t2) * PRI;
        uint64_t h4 = (OFF ^ t3) * PRI; h5 = (h5 ^ t3) * PRI; h6 = (h6 ^ t3) * PRI; h7 = (h7 ^ t3) * PRI;
        uint64_t h3 = (OFF ^ t4) * PRI; h4 = (h4 ^ t4) * PRI; h5 = (h5 ^ t4) * PRI; h6 = (h6 ^ t4) * PRI; h7 = (h7 ^ t4) * PRI;
        uint64_t h2 = (OFF ^ t5) * PRI; h3 = (h3 ^ t5) * PRI; h4 = (h4 ^ t5) * PRI; h5 = (h5 ^ t5) * PRI; h6 = (h6 ^ t5) * PRI; h7 = (h7 ^ t5) * PRI;
        uint64_t h1 = (OFF ^ t6) * PRI; h2 = (h2 ^ t6) * PRI; h3 = (h3 ^ t6) * PRI; h4 = (h4 ^ t6) * PRI; h5 = (h5 ^ t6) * PRI; h6 = (h6 ^ t6) * PRI; h7 = (h7 ^ t6) * PRI;
        keys[0] = mix(h1, 1ull);
        keys[1] = mix(h2, 2ull);
        keys[2] = mix(h3, 3ull);
        keys[3] = mix(h4, 4ull);
        keys[4] = mix(h5, 5ull);
        keys[5] = mix(h6, 6ull);
        keys[6] = mix(h7, 7ull);
    }
    inline size_t index_of(uint64_t key) const {
        return mask_ ? (size_t) (key & mask_) : (size_t) (key % cells.size());
    }
    static inline void bump(Cell & c, uint32_t tok) {
        for (int i = 0; i < TOP_M; ++i)
            if (c.cont[i].token == tok) { c.cont[i].count++; return; }
        int j = 0;
        for (int i = 1; i < TOP_M; ++i)
            if (c.cont[i].count < c.cont[j].count) j = i;
        c.cont[j] = {tok, 1}; // lossy top-M: evict the rarest continuation
    }
};

// MTP top-k + suffix candidates merged into up to `k` ranked children.
// Equal tokens take the max prior; suffix priors get the `trust` haircut
// since empirical replay rates overestimate on unseen contexts.
struct HybridProposer : TreeProposer {
    TreeProposer * mtp = nullptr;
    TreeProposer * suffix = nullptr;
    float   trust = 0.85f;
    int     k_per_node = 2; // plan: top-2 branching at W=16, depth <= 5
    float   floor = 0.02f;  // candidates below this prior are dead weight

    int propose(const uint32_t * path, int path_len, SpecCand * out,
                int k) override {
        SpecCand a[8], b[8];
        const int want = std::min<int>(k, 8);
        const int na = mtp ? mtp->propose(path, path_len, a, want) : 0;
        const int nb = suffix ? suffix->propose(path, path_len, b, want) : 0;
        for (int i = 0; i < nb; ++i) b[i].prior *= trust;
        int m = 0;
        for (int i = 0; i < na && m < k; ++i)
            if (a[i].prior >= floor) out[m++] = a[i];
        for (int j = 0; j < nb && m < k; ++j) {
            if (b[j].prior < floor) continue;
            bool dup = false;
            for (int i = 0; i < m; ++i)
                if (out[i].token == b[j].token) {
                    out[i].prior = std::max(out[i].prior, b[j].prior);
                    dup = true;
                }
            if (!dup) out[m++] = b[j];
        }
        for (int i = 1; i < m; ++i) {
            const SpecCand key = out[i];
            int j = i - 1;
            while (j >= 0 && key.prior > out[j].prior) {
                out[j + 1] = out[j];
                --j;
            }
            out[j + 1] = key;
        }
        return m;
    }
};

// ------------------------------------------------------------- tree builder
// Grows the proposal by repeatedly attaching the frontier candidate with the
// highest cumulative path prior — the greedy Sequoia schedule. The root's
// children anchor on the committed stream.
struct SpecTreeParams {
    uint32_t budget = 16;   // max nodes (the verifier's W)
    int      depth = 5;     // longest path below the anchor
    int      branch = 2;    // children offered per node
    float    floor = 0.02f; // path-score cutoff
};

inline void spec_tree_build(TreeProposer & prop, const uint32_t * ctx,
                            int ctx_len, const SpecTreeParams & p,
                            SpecTreeProposal & t) {
    struct Front {
        int32_t  parent;
        uint32_t token;
        float    prior;      // conditional
        float    score;      // path_score * prior (cached; exact f32 product)
        int      depth;
        // heap is a max-heap on path_score * prior
        bool operator<(const Front & o) const { return score < o.score; }
    };
    constexpr size_t MAX_HEAP = (size_t) SpecTreeProposal::MAX_W * 8u + 8u;
    Front heap[MAX_HEAP];
    size_t heap_n = 0;
    SpecCand cands[8];

    // p.budget is caller input; nodes[] is fixed at MAX_W. Clamp so an
    // over-large budget cannot write past the array (and so remap[] in
    // AcceptMoePruner keeps its size assumption).
    const uint32_t budget =
        std::min<uint32_t>(p.budget, SpecTreeProposal::MAX_W);
    const int branch = std::min<int>(p.branch, 8);

    t.n = 0;
    // Root expansion conditions on the committed tail; child expansions on
    // tail + speculative chain (proposers only read the tail they need).
    const int nc0 = std::min(prop.propose(ctx, ctx_len, cands, branch), branch);
    for (int i = 0; i < nc0; ++i) {
        if (cands[i].prior < p.floor) continue;
        heap[heap_n++] = {-1, cands[i].token, cands[i].prior, cands[i].prior, 0};
        std::push_heap(heap, heap + heap_n);
    }

    // Reusable conditioning buffer: copy ctx once, fill only the depth+1
    // speculative suffix directly in forward order per expanded node.
    constexpr size_t SUB_STACK = 256;
    uint32_t sub_stack[SUB_STACK];
    std::vector<uint32_t> sub_heap;
    uint32_t * sub_buf = nullptr;
    const size_t need_sub =
        (size_t) (ctx_len > 0 ? ctx_len : 0) +
        (size_t) (p.depth > 0 ? p.depth : 0) + 2u;

    while (heap_n > 0 && t.n < budget) {
        std::pop_heap(heap, heap + heap_n);
        const Front f = heap[--heap_n];
        const uint32_t idx = t.n;
        t.nodes[idx] = {f.parent, f.token, f.prior};
        t.n++;
        const float score = f.score;
        if (f.depth + 1 > p.depth || score < p.floor) continue;

        if (!sub_buf) {
            if (need_sub <= SUB_STACK) {
                sub_buf = sub_stack;
            } else {
                sub_heap.resize(need_sub);
                sub_buf = sub_heap.data();
            }
            if (ctx_len > 0)
                std::memcpy(sub_buf, ctx, (size_t) ctx_len * sizeof(uint32_t));
        }
        int pos = ctx_len + f.depth;
        sub_buf[pos] = f.token;
        for (int32_t up = f.parent; up >= 0; up = t.nodes[up].parent)
            sub_buf[--pos] = t.nodes[up].token;
        const int sub_len = ctx_len + f.depth + 1;
        const int nc =
            std::min(prop.propose(sub_buf, sub_len, cands, branch), branch);
        for (int i = 0; i < nc; ++i) {
            if (cands[i].prior < p.floor) continue;
            heap[heap_n++] = {(int32_t) idx, cands[i].token, cands[i].prior,
                              score * cands[i].prior, f.depth + 1};
            std::push_heap(heap, heap + heap_n);
        }
    }
}

// ------------------------------------------------------------- AcceptMoE
// Lossless branch pruning for expert-shared verify. Each node predicts the
// routed experts it will pull (key = layer * n_experts + expert); the pruner
// drops the leaves whose survival-per-unique-expert is worst until the
// tree's unique key count is under `ratio` times the pinned chain's. The
// pinned chain = the highest path-score leaf's ancestry — the chain a
// linear drafter would have offered anyway.
struct ExpertPredictor {
    virtual ~ExpertPredictor() = default;
    // Fill up to `k` predicted expert keys for `token` at `layer`.
    virtual int predict(uint32_t token, uint32_t layer, uint32_t * out,
                        int k) = 0;
};

struct AcceptMoeResult {
    uint32_t nodes_before = 0, nodes_after = 0;
    uint32_t unique_before = 0, unique_after = 0;
    uint32_t chain_unique = 0;
};

class AcceptMoePruner {
public:
    ExpertPredictor * src = nullptr;
    uint32_t n_layers = 40, n_experts = 256;
    int      k_per_layer = 8;   // predicted routed experts per layer
    float    ratio = 2.0f;      // unique-expert cap vs pinned chain

    // Prune `t` in place. Returns stats; `keys` (optional) receives each
    // kept node's predicted expert keys if non-null (sized W * L * k).
    AcceptMoeResult prune(SpecTreeProposal & t,
                          uint32_t * keys_out = nullptr) const {
        AcceptMoeResult r;
        r.nodes_before = t.n;
        r.nodes_after = t.n;
        if (t.n == 0 || t.n > SpecTreeProposal::MAX_W) return r;

        uint8_t keep[SpecTreeProposal::MAX_W];
        uint8_t kids[SpecTreeProposal::MAX_W] = {};
        uint8_t pinned[SpecTreeProposal::MAX_W] = {};
        float   pscore[SpecTreeProposal::MAX_W];
        for (uint32_t i = 0; i < t.n; ++i) {
            keep[i] = 1;
            if (t.nodes[i].parent >= 0) kids[t.nodes[i].parent]++;
            pscore[i] = t.nodes[i].prior *
                        (t.nodes[i].parent >= 0 ? pscore[t.nodes[i].parent]
                                                : 1.0f);
        }
        // Pinned chain: ancestry of the highest path-score leaf.
        uint32_t best = 0;
        for (uint32_t i = 0; i < t.n; ++i)
            if (kids[i] == 0 && pscore[i] > pscore[best]) best = i;
        for (int32_t u = (int32_t) best; u >= 0; u = t.nodes[u].parent)
            pinned[u] = 1;

        const size_t n_keys = (size_t) n_layers * (size_t) n_experts;
        const int k_cap = std::min<int>(k_per_layer, 16);
        const size_t per_node =
            (size_t) n_layers * (size_t) (k_cap > 0 ? k_cap : 0);
        // Flat contiguous key storage: compact u16 when n_keys <= 65536 (covers
        // W<=64, L=40, k=8 in 40 KiB on stack with zero heap allocations); u32
        // fallback for larger key spaces or out-of-range predictors.
        const size_t max_total_keys = (size_t) t.n * per_node;
        const bool use_u16 = (n_keys <= 65536u);
        constexpr size_t FLAT16_STACK = 20480; // 40 KiB: covers W=64, L=40, k=8
        uint16_t flat16_stack[FLAT16_STACK];
        std::vector<uint16_t> flat16_heap;
        uint16_t * flat16 = flat16_stack;
        std::vector<uint32_t> flat32_heap;
        uint32_t * flat32 = nullptr;
        if (use_u16) {
            if (max_total_keys > FLAT16_STACK) {
                flat16_heap.resize(max_total_keys);
                flat16 = flat16_heap.data();
            }
        } else {
            flat32_heap.resize(max_total_keys);
            flat32 = flat32_heap.data();
        }

        // Packed per-key state:
        //   bits 8..15: refcount (0..MAX_W <= 64)
        //   bit  6:     seen in pinned chain
        //   bits 0..5:  XOR of active node indices owning this key (< 64)
        // Gives unique_before, chain_unique, and O(1) sole-owner recovery on
        // refcount 2->1 transitions in a single L1-friendly array.
        constexpr size_t STATE_STACK = 16384; // covers 64*256 on stack (32 KiB)
        uint16_t state_stack[STATE_STACK];
        std::vector<uint16_t> state_heap;
        uint16_t * state = state_stack;
        if (n_keys > STATE_STACK) {
            state_heap.assign(n_keys, 0);
            state = state_heap.data();
        } else if (n_keys > 0) {
            std::memset(state, 0, n_keys * sizeof(uint16_t));
        }

        uint32_t key_start[SpecTreeProposal::MAX_W];
        uint32_t key_end[SpecTreeProposal::MAX_W];
        // Memoize (token -> first node index) within this prune() call:
        // ExpertPredictor::predict(token, layer) is a pure function of token
        // and layer, so repeated tokens across branches share one key slice.
        uint32_t seen_tok[SpecTreeProposal::MAX_W];
        uint8_t  seen_node[SpecTreeProposal::MAX_W];
        uint32_t n_seen_tok = 0;

        uint32_t write_pos = 0;
        uint32_t unique_before = 0;
        uint32_t chain_unique = 0;
        uint32_t excl[SpecTreeProposal::MAX_W] = {};
        const bool need_sorted = (keys_out != nullptr);

        // Update packed state[k], unique_before, chain_unique, and exact
        // incremental excl[] in a single pass per node (eliminating any
        // separate excl scan pass).
        auto accumulate_key = [&](uint32_t i, uint32_t k, bool is_pinned,
                                  uint32_t & excl_i) {
            const uint16_t s = state[k];
            const uint32_t rc = s >> 8;
            unique_before += (rc == 0);
            excl_i += (rc == 0);
            if (__builtin_expect(rc == 1, 0)) --excl[s & 0x3Fu];
            if (is_pinned) {
                chain_unique += ((s & 0x0040u) == 0);
                state[k] = (uint16_t) (((s | 0x0040u) + 0x0100u) ^ i);
            } else {
                state[k] = (uint16_t) ((s + 0x0100u) ^ i);
            }
        };

        auto accumulate_slice = [&](uint32_t i, uint32_t start, uint32_t end) {
            uint32_t excl_i = 0;
            if (use_u16) {
                if (pinned[i]) {
                    for (uint32_t p = start; p < end; ++p)
                        accumulate_key(i, flat16[p], true, excl_i);
                } else {
                    for (uint32_t p = start; p < end; ++p)
                        accumulate_key(i, flat16[p], false, excl_i);
                }
            } else {
                if (pinned[i]) {
                    for (uint32_t p = start; p < end; ++p)
                        accumulate_key(i, flat32[p], true, excl_i);
                } else {
                    for (uint32_t p = start; p < end; ++p)
                        accumulate_key(i, flat32[p], false, excl_i);
                }
            }
            excl[i] = excl_i;
        };

        for (uint32_t i = 0; i < t.n; ++i) {
            const uint32_t tok = t.nodes[i].token;
            int prev_node = -1;
            for (uint32_t s = 0; s < n_seen_tok; ++s) {
                if (seen_tok[s] == tok) { prev_node = seen_node[s]; break; }
            }
            if (prev_node >= 0) {
                key_start[i] = key_start[prev_node];
                key_end[i] = key_end[prev_node];
                accumulate_slice(i, key_start[i], key_end[i]);
                continue;
            }
            seen_tok[n_seen_tok] = tok;
            seen_node[n_seen_tok] = (uint8_t) i;
            ++n_seen_tok;

            const uint32_t node_start = write_pos;
            bool layer_ordered = true;
            for (uint32_t l = 0; l < n_layers; ++l) {
                uint32_t tmp[16];
                const int nk = src->predict(tok, l, tmp, k_cap);
                if (nk <= 0) continue;
                const uint32_t base = l * n_experts;

                // Fast check: already strictly ascending and in [0, n_experts)?
                bool strict_asc = (tmp[0] < n_experts);
                for (int a = 1; a < nk; ++a)
                    strict_asc &= (tmp[a - 1] < tmp[a]) & (tmp[a] < n_experts);

                if (__builtin_expect(strict_asc, 1)) {
                    if (use_u16) {
                        for (int a = 0; a < nk; ++a)
                            flat16[write_pos++] = (uint16_t) (base + tmp[a]);
                    } else {
                        for (int a = 0; a < nk; ++a)
                            flat32[write_pos++] = base + tmp[a];
                    }
                } else if (!need_sorted) {
                    // Register-only per-layer dedup (nk <= 16, no sort needed).
                    for (int a = 0; a < nk; ++a) {
                        const uint32_t v = tmp[a];
                        if (__builtin_expect(v >= n_experts, 0)) layer_ordered = false;
                        bool dup = false;
                        for (int b = 0; b < a; ++b) dup |= (tmp[b] == v);
                        if (!dup) {
                            if (use_u16) flat16[write_pos++] = (uint16_t) (base + v);
                            else flat32[write_pos++] = base + v;
                        }
                    }
                } else {
                    for (int a = 1; a < nk; ++a) {
                        const uint32_t v = tmp[a];
                        int b = a - 1;
                        while (b >= 0 && tmp[b] > v) {
                            tmp[b + 1] = tmp[b];
                            --b;
                        }
                        tmp[b + 1] = v;
                    }
                    if (tmp[nk - 1] >= n_experts) layer_ordered = false;
                    uint32_t prev = tmp[0];
                    if (use_u16) flat16[write_pos++] = (uint16_t) (base + prev);
                    else flat32[write_pos++] = base + prev;
                    for (int a = 1; a < nk; ++a) {
                        if (tmp[a] != prev) {
                            prev = tmp[a];
                            if (use_u16) flat16[write_pos++] = (uint16_t) (base + prev);
                            else flat32[write_pos++] = base + prev;
                        }
                    }
                }
            }
            if (__builtin_expect(!layer_ordered, 0)) {
                if (use_u16) {
                    uint16_t * beg = flat16 + node_start;
                    uint16_t * end = flat16 + write_pos;
                    std::sort(beg, end);
                    write_pos = node_start + (uint32_t) (std::unique(beg, end) - beg);
                } else {
                    uint32_t * beg = flat32 + node_start;
                    uint32_t * end = flat32 + write_pos;
                    std::sort(beg, end);
                    write_pos = node_start + (uint32_t) (std::unique(beg, end) - beg);
                }
            }
            key_start[i] = node_start;
            key_end[i] = write_pos;
            accumulate_slice(i, node_start, write_pos);
        }

        r.chain_unique = chain_unique;
        r.unique_before = unique_before;
        const uint32_t allowed =
            (uint32_t) std::ceil((double) chain_unique * (double) ratio);

        auto copy_node_keys = [&](uint32_t i, uint32_t & ko) {
            const uint32_t s = key_start[i], e = key_end[i];
            if (use_u16) {
                for (uint32_t p = s; p < e; ++p) keys_out[ko++] = flat16[p];
            } else if (e > s) {
                std::memcpy(keys_out + ko, flat32 + s,
                            (size_t) (e - s) * sizeof(uint32_t));
                ko += e - s;
            }
        };

        if (unique_before <= allowed) {
            r.unique_after = unique_before;
            if (keys_out) {
                uint32_t ko = 0;
                for (uint32_t i = 0; i < t.n; ++i) copy_node_keys(i, ko);
            }
            return r;
        }

        uint32_t unique = unique_before;
        // Greedy leaf deletion: O(W) scan per dropped leaf; dropping leaf
        // updates refcounts and promotes newly-unique keys' sole owner via
        // owner_xor in O(1) per key.
        while (unique > allowed) {
            int pick = -1;
            float pick_cost = INFINITY;
            for (uint32_t i = 0; i < t.n; ++i) {
                if (!keep[i] || pinned[i] || kids[i] > 0) continue;
                const float cost = pscore[i] / (float) (excl[i] + 1);
                if (cost < pick_cost) { pick_cost = cost; pick = (int) i; }
            }
            if (pick < 0) break; // nothing left but the pinned chain
            keep[pick] = 0;
            if (t.nodes[pick].parent >= 0) kids[t.nodes[pick].parent]--;
            const uint32_t pick_u = (uint32_t) pick;
            const uint32_t s = key_start[pick_u], e = key_end[pick_u];
            if (use_u16) {
                for (uint32_t p = s; p < e; ++p) {
                    const uint32_t k = flat16[p];
                    const uint16_t st = (uint16_t) ((state[k] - 0x0100u) ^ pick_u);
                    state[k] = st;
                    const uint32_t rc = st >> 8;
                    unique -= (rc == 0);
                    if (__builtin_expect(rc == 1, 0)) ++excl[st & 0x3Fu];
                }
            } else {
                for (uint32_t p = s; p < e; ++p) {
                    const uint32_t k = flat32[p];
                    const uint16_t st = (uint16_t) ((state[k] - 0x0100u) ^ pick_u);
                    state[k] = st;
                    const uint32_t rc = st >> 8;
                    unique -= (rc == 0);
                    if (__builtin_expect(rc == 1, 0)) ++excl[st & 0x3Fu];
                }
            }
        }
        r.unique_after = unique;

        // Compact kept nodes, remapping parents.
        SpecTreeProposal out;
        int32_t remap[SpecTreeProposal::MAX_W];
        uint32_t ko = 0;
        for (uint32_t i = 0; i < t.n; ++i) {
            if (!keep[i]) { remap[i] = -2; continue; }
            remap[i] = (int32_t) out.n;
            out.nodes[out.n++] = t.nodes[i];
            if (keys_out) copy_node_keys(i, ko);
        }
        for (uint32_t i = 0; i < out.n; ++i)
            if (out.nodes[i].parent >= 0)
                out.nodes[i].parent = remap[out.nodes[i].parent];
        t = out;
        r.nodes_after = out.n;
        return r;
    }
};

// ------------------------------------------------------- one-call pipeline
// The hand the worker lanes hold: observe() feeds committed/emitted tokens
// into the suffix table; propose() builds + prunes one SpecTreeProposal per
// managed round. `mtp` plugs in via MtpView (or any TreeProposer); leave it
// null for a suffix-only draft. `experts` plugs in via ExpertPredictor;
// leave it null to skip pruning (unique-expert accounting unbounded).
struct SpecTreeEngine {
    SuffixDraft    suffix;
    HybridProposer hybrid;
    AcceptMoePruner pruner;
    SpecTreeParams params;

    SpecTreeEngine() {
        hybrid.suffix = &suffix;
        hybrid.k_per_node = params.branch;
    }

    void observe(uint32_t tok) { suffix.observe(tok); }

    uint32_t propose(const uint32_t * ctx, int ctx_len,
                     SpecTreeProposal & out) {
        spec_tree_build(hybrid, ctx, ctx_len, params, out);
        if (pruner.src) pruner.prune(out);
        return out.n;
    }
};

// ------------------------------------------------------------ yield model
// Expected accepted tokens for a tree under per-rank accept probabilities:
// at each node the target's next token matches candidate rank j with
// probability acc[j], independent of depth (the plan's DP convention).
// E = sum over nodes of P(path to node fully accepted); the anchor row is
// not part of the tree, so this is the tree's own expected yield and the
// round emits E + 1 (bonus/rejection token) at most.
inline float spec_tree_expected(const SpecTreeProposal & t,
                                const float * acc, int n_acc) {
    if (t.n == 0) return 0.0f;
    const uint32_t n = std::min<uint32_t>(t.n, SpecTreeProposal::MAX_W);
    int8_t head[SpecTreeProposal::MAX_W];
    int8_t tail[SpecTreeProposal::MAX_W];
    int8_t next[SpecTreeProposal::MAX_W];
    int8_t root_head = -1, root_tail = -1;
    for (uint32_t i = 0; i < n; ++i) {
        head[i] = -1;
        tail[i] = -1;
        next[i] = -1;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const int32_t p = t.nodes[i].parent;
        if (p >= 0 && (uint32_t) p < n) {
            if (head[p] < 0) head[p] = (int8_t) i;
            else next[tail[p]] = (int8_t) i;
            tail[p] = (int8_t) i;
        } else {
            if (root_head < 0) root_head = (int8_t) i;
            else next[root_tail] = (int8_t) i;
            root_tail = (int8_t) i;
        }
    }
    // Candidate rank = position by descending prior under its parent (and
    // among the anchor's children); acc[rank] is its conditional hit prob.
    auto by_prior = [&](uint32_t a, uint32_t b) {
        return t.nodes[a].prior > t.nodes[b].prior;
    };
    auto sort_children = [&](uint32_t * ch, uint32_t m) {
        if (m <= 16) {
            for (uint32_t a = 1; a < m; ++a) {
                const uint32_t key = ch[a];
                const float kp = t.nodes[key].prior;
                uint32_t b = a;
                while (b > 0 && kp > t.nodes[ch[b - 1]].prior) {
                    ch[b] = ch[b - 1];
                    --b;
                }
                ch[b] = key;
            }
        } else {
            std::sort(ch, ch + m, by_prior);
        }
    };
    const uint32_t max_rank = n_acc > 0 ? (uint32_t) n_acc : 0u;
    float e[SpecTreeProposal::MAX_W]; // E[subtree rooted at i] incl. node i
    uint32_t ch[SpecTreeProposal::MAX_W];
    for (int32_t i = (int32_t) n - 1; i >= 0; --i) {
        if (head[i] < 0) {
            e[i] = 1.0f;
            continue;
        }
        uint32_t m = 0;
        for (int8_t c = head[i]; c >= 0; c = next[c]) ch[m++] = (uint32_t) c;
        if (m > 1) sort_children(ch, m);
        float sum = 0.0f;
        const uint32_t lim = m < max_rank ? m : max_rank;
        for (uint32_t j = 0; j < lim; ++j)
            sum += acc[j] * e[ch[j]];
        e[i] = 1.0f + sum;
    }
    uint32_t m = 0;
    for (int8_t c = root_head; c >= 0; c = next[c]) ch[m++] = (uint32_t) c;
    if (m > 1) sort_children(ch, m);
    float total = 0.0f;
    const uint32_t lim = m < max_rank ? m : max_rank;
    for (uint32_t j = 0; j < lim; ++j)
        total += acc[j] * e[ch[j]];
    return total;
}
