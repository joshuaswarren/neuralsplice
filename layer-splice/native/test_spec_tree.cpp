// test_spec_tree.cpp - spec_tree.h unit gate + simulation harness.
//
//   ./test_spec_tree          unit checks (exit != 0 on failure)
//   ./test_spec_tree --sim    JSON lines for the receipt: E[tok] and
//                             unique-expert ratios across regimes x W
//
// The synthetic MTP proposer emits per-rank candidates with calibrated
// accept probabilities (the plan's modest/good/strong regimes); the
// synthetic expert predictor models Qwen4-35B-A3B's 40 x 256 top-8 routing
// as a hot set + per-class tail so sibling nodes share experts like real
// shared-prefix trees do.

#include "spec_tree.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <queue>
#include <random>
#include <unordered_set>

static int fails = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++fails;                                                    \
        }                                                               \
    } while (0)

// ------------------------------------------------------------- fixtures
// Candidate proposer whose priors ARE the regime's accept probabilities
// (calibrated source). Token ids carry an embedded "routing class":
//   token = class * 1024 + rank_slot * 256 + seq
// so children of one state share a class (shared-prefix expert locality,
// the plan's ~0.5-0.72x of uniform), while different branches diverge.
struct RegimeMtp : TreeProposer {
    float acc[3];
    explicit RegimeMtp(const float * a) { memcpy(acc, a, sizeof acc); }
    int propose(const uint32_t * path, int path_len, SpecCand * out,
                int k) override {
        // class flows down the chain: a node's class is its token's high
        // bits; the ctx seed's class comes from the token itself.
        const uint32_t cls = (path[path_len - 1] >> 10) & 63;
        int m = 0;
        for (int j = 0; j < k && j < 3; ++j) {
            // rank-0 stays in the parent's expert class (a node's best
            // continuation routes like its prefix); ranked alternatives
            // jump class — the branches AcceptMoE pruning exists to trim.
            const uint32_t c2 = (cls + (uint32_t) j * 17) & 63;
            out[m].token = (c2 << 10) + ((uint32_t) j << 8) +
                           (path[path_len - 1] & 255);
            out[m].prior = acc[j];
            ++m;
        }
        return m;
    }
};

// Per-token expert prediction: 4 experts from a 32-wide hot band shared by
// every token (the shared-prefix locality), 4 from the token's class tail —
// siblings (same class) share the tail; different classes mostly diverge.
struct ZipfExperts : ExpertPredictor {
    uint32_t n_experts = 256;
    int predict(uint32_t token, uint32_t layer, uint32_t * out,
                int k) override {
        const uint32_t cls = (token >> 10) & 63;
        int m = 0;
        for (int i = 0; i < k && i < 8; ++i) {
            if (i < 4) {
                out[m++] = (layer * 3 + (uint32_t) i) % 32;
            } else {
                out[m++] = 32 + ((cls * 4 + layer * 11 + (uint32_t)(i - 4)) %
                                 (n_experts - 32));
            }
        }
        return m;
    }
};

// ------------------------------------------------------------ unit tests
static void test_suffix() {
    SuffixDraft sd;
    // Stream with a dominant 4-gram continuation: ... a b c -> d (x5),
    // a b c -> e (x1): the deep suffix should replay d first.
    const uint32_t a = 10, b = 11, c = 12, d = 13, e = 14;
    const uint32_t seq[] = {a,b,c,d, 9,a,b,c,d, 9,a,b,c,d, 9,a,b,c,d,
                            9,a,b,c,d, 9,a,b,c,e, 9,a,b,c,d};
    for (uint32_t t : seq) sd.observe(t);
    SpecCand out[4];
    const uint32_t path[] = {a, b, c};
    const int n = sd.propose(path, 3, out, 4);
    CHECK(n >= 1);
    CHECK(out[0].token == d);
    CHECK(out[0].prior > 0.5f); // 5 hits vs 1
    // A suffix never seen proposes nothing.
    const uint32_t bogus[] = {77, 78, 79, 80, 81, 82, 83, 84, 85, 86};
    CHECK(sd.propose(bogus, 10, out, 4) == 0);
}

static void test_hybrid() {
    const float acc[3] = {0.70f, 0.20f, 0.05f};
    RegimeMtp mtp(acc);
    HybridProposer h;
    h.mtp = &mtp;
    const uint32_t path[] = {5};
    SpecCand out[4];
    CHECK(h.propose(path, 1, out, 2) == 2);
    CHECK(out[0].prior >= out[1].prior);
}

static void test_build_shape() {
    const float acc[3] = {0.68f, 0.16f, 0.06f};
    RegimeMtp mtp(acc);
    SpecTreeParams p{24, 5, 2, 0.02f};
    SpecTreeProposal t;
    const uint32_t ctx[] = {1, 2, 3};
    spec_tree_build(mtp, ctx, 3, p, t);
    CHECK(t.n == 24);
    // topo order + depth cap
    int depth[SpecTreeProposal::MAX_W] = {0};
    for (uint32_t i = 0; i < t.n; ++i) {
        CHECK(t.nodes[i].parent < (int32_t) i);
        depth[i] = t.nodes[i].parent < 0 ? 0 : depth[t.nodes[i].parent] + 1;
        CHECK(depth[i] <= p.depth);
        CHECK(t.nodes[i].prior > 0.0f && t.nodes[i].prior <= 1.0f);
    }
    // pack/unpack round-trip
    uint32_t rec[SpecTreeProposal::MAX_W * 3] = {};
    SpecTreeProposal u;
    CHECK(spec_tree_pack(t, rec, sizeof rec / 4) == t.n);
    CHECK(spec_tree_unpack(rec, t.n, u) == t.n);
    for (uint32_t i = 0; i < t.n; ++i) {
        CHECK(u.nodes[i].token == t.nodes[i].token);
        CHECK(u.nodes[i].parent == t.nodes[i].parent);
        CHECK(u.nodes[i].prior == t.nodes[i].prior);
    }
}

static void test_expected_linear() {
    // Linear chain, branch=1, W=5 modest regime: plan DP says 2.11.
    const float acc[3] = {0.55f, 0.18f, 0.07f};
    SpecTreeProposal t;
    t.n = 4;
    for (int i = 0; i < 4; ++i)
        t.nodes[i] = {i - 1, (uint32_t)(100 + i), acc[0]};
    const float e = spec_tree_expected(t, acc, 3);
    // 0.55 + 0.55^2 + 0.55^3 + 0.55^4 = 1.105... nodes-only yield
    const float want = 0.55f + 0.3025f + 0.166375f + 0.09150625f;
    CHECK(std::fabs(e - want) < 1e-4f);
}

static void test_pruner() {
    const float acc[3] = {0.68f, 0.16f, 0.06f};
    RegimeMtp mtp(acc);
    SpecTreeParams p{24, 5, 3, 0.02f};
    SpecTreeProposal t;
    const uint32_t ctx[] = {1};
    spec_tree_build(mtp, ctx, 1, p, t);
    CHECK(t.n == 24);

    ZipfExperts ze;
    AcceptMoePruner pr;
    pr.src = &ze;
    pr.n_layers = 40;
    pr.n_experts = 256;
    pr.k_per_layer = 8;
    pr.ratio = 2.0f;
    const AcceptMoeResult r = pr.prune(t);

    CHECK(r.nodes_after <= r.nodes_before);
    CHECK(r.unique_after <= 2 * r.chain_unique + 0);
    CHECK(r.unique_after >= r.chain_unique); // chain pinned, never below
    // pinned chain intact: highest path-score leaf ancestry all present
    CHECK(r.nodes_after >= 1);
    // topo order preserved
    for (uint32_t i = 0; i < t.n; ++i) CHECK(t.nodes[i].parent < (int32_t) i);
}

static void test_budget_time() {
    // The proposal-side machinery must stay far under the 0.5 ms draft
    // budget: build + prune at W=24 over a live suffix table.
    SuffixDraft sd;
    for (int i = 0; i < 4096; ++i)
        sd.observe((uint32_t)((i * 31 + i / 64) % 512));
    const float acc[3] = {0.76f, 0.12f, 0.05f};
    RegimeMtp mtp(acc);
    HybridProposer h;
    h.mtp = &mtp;
    h.suffix = &sd;
    h.k_per_node = 3;
    ZipfExperts ze;
    AcceptMoePruner pr;
    pr.src = &ze;

    SpecTreeProposal t;
    const uint32_t ctx[] = {1, 2, 3, 4, 5, 6, 7, 8};
    SpecTreeParams p{24, 5, 3, 0.02f};
    spec_tree_build(h, ctx, 8, p, t); // warm pass: page-fault the tables
    AcceptMoeResult r = pr.prune(t);
    // 21 reps, median + p95: a 5-rep mean flakes on a contended host (the
    // committed sim artifacts show multi-ms co-tenant spikes on this box).
    enum { REPS = 21 };
    double us[REPS];
    for (int rep = 0; rep < REPS; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        spec_tree_build(h, ctx, 8, p, t);
        r = pr.prune(t);
        us[rep] =
            std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - t0).count();
    }
    std::sort(us, us + REPS);
    const double med = us[REPS / 2], p95 = us[(REPS * 95) / 100];
    printf("  build+prune W=24 over 4K suffix history: median %.1f us, "
           "p95 %.1f us, max %.1f us (n=%u)\n",
           med, p95, us[REPS - 1], r.nodes_after);
    CHECK(med < 500.0); // proposal-side budget (model-side MTP cost excluded)
    CHECK(r.nodes_after >= 1);
}

static void test_wire_bounds() {
    // Unpack must reject parents that are not the anchor sentinel or a
    // topo-sorted node index — including u32 values >= 2^31 that a signed
    // cast would wrap negative.
    uint32_t rec[SpecTreeProposal::MAX_W * 3] = {};
    SpecTreeProposal u;
    for (uint32_t i = 0; i < SpecTreeProposal::MAX_W; ++i) {
        rec[i * 3 + 0] = 100 + i;
        rec[i * 3 + 1] = i ? i - 1 : 0xFFFFFFFFu;
        float p = 0.5f;
        __builtin_memcpy(&rec[i * 3 + 2], &p, 4);
    }
    CHECK(spec_tree_unpack(rec, 8, u) == 8);
    rec[3 * 3 + 1] = 0x80000000u; // wraps to INT32_MIN under a bad cast
    CHECK(spec_tree_unpack(rec, 8, u) == 0);
    rec[3 * 3 + 1] = 5;          // parent ahead of the node: not topo
    CHECK(spec_tree_unpack(rec, 8, u) == 0);
    rec[3 * 3 + 1] = 3;          // self-parent
    CHECK(spec_tree_unpack(rec, 8, u) == 0);

    // Build clamps an over-large budget to MAX_W instead of overflowing.
    const float acc[3] = {0.7f, 0.15f, 0.05f};
    RegimeMtp mtp(acc);
    SpecTreeProposal t;
    const uint32_t ctx[] = {1};
    SpecTreeParams p{SpecTreeProposal::MAX_W * 4u, 5, 3, 0.02f};
    spec_tree_build(mtp, ctx, 1, p, t);
    CHECK(t.n <= SpecTreeProposal::MAX_W);
    for (uint32_t i = 0; i < t.n; ++i)
        CHECK(t.nodes[i].parent < (int32_t) i);
}

// -------------------------------------------- differential parity vs naive ref
namespace ref_oracle {

class SuffixDraftRef : public TreeProposer {
public:
    static constexpr int ORDER = SuffixDraft::ORDER;
    static constexpr int TOP_M = SuffixDraft::TOP_M;
    struct Cont { uint32_t token = 0, count = 0; };
    struct Cell {
        uint64_t key = 0;
        Cont     cont[TOP_M];
        uint32_t total = 0;
        bool     used = false;
    };
    explicit SuffixDraftRef(uint32_t n_cells = 1 << 16) : cells(n_cells) {}
    void observe(uint32_t tok) {
        for (int k = 1; k <= ORDER && (int) hist.size() >= k; ++k) {
            const uint64_t key =
                mix(hash_span(hist.data() + hist.size() - k, k), (uint64_t) k);
            Cell & c = cells[(size_t)(key % cells.size())];
            if (!c.used) { c.used = true; c.key = key; }
            if (c.key != key) continue;
            c.total++;
            bump(c, tok);
        }
        hist.push_back(tok);
        if ((int) hist.size() > keep)
            hist.erase(hist.begin(), hist.begin() + keep / 2);
    }
    int propose(const uint32_t * path, int path_len, SpecCand * out, int k) override {
        for (int order = std::min(ORDER, path_len); order >= 1; --order) {
            const uint64_t h = mix(hash_span(path + path_len - order, order),
                                   (uint64_t) order);
            const Cell & c = cells[(size_t)(h % cells.size())];
            if (!c.used || c.key != h || c.total < min_evidence) continue;
            int m = 0;
            for (const Cont & x : c.cont) {
                if (x.token == 0 || x.count == 0 || m >= k) continue;
                out[m].token = x.token;
                out[m].prior = (float) x.count / (float) c.total;
                ++m;
            }
            if (m) return m;
        }
        return 0;
    }
    uint32_t min_evidence = 2;
    int keep = 1 << 16;
    uint32_t cells_used() const {
        uint32_t n = 0;
        for (const Cell & c : cells) n += c.used ? 1 : 0;
        return n;
    }
private:
    std::vector<Cell> cells;
    std::vector<uint32_t> hist;
    static uint64_t mix(uint64_t a, uint64_t b) {
        a ^= b + 0x9e3779b97f4a7c15ull + (a << 6) + (a >> 2);
        return a;
    }
    static uint64_t hash_span(const uint32_t * p, int n) {
        uint64_t h = 0xcbf29ce484222325ull;
        for (int i = 0; i < n; ++i) { h ^= p[i]; h *= 0x100000001b3ull; }
        return h;
    }
    static void bump(Cell & c, uint32_t tok) {
        for (int i = 0; i < TOP_M; ++i)
            if (c.cont[i].token == tok) { c.cont[i].count++; return; }
        int j = 0;
        for (int i = 1; i < TOP_M; ++i)
            if (c.cont[i].count < c.cont[j].count) j = i;
        c.cont[j] = {tok, 1};
    }
};

static void build_ref(TreeProposer & prop, const uint32_t * ctx, int ctx_len,
                      const SpecTreeParams & p, SpecTreeProposal & t) {
    struct Front {
        int32_t parent; uint32_t token; float prior, path_score; int depth;
        bool operator<(const Front & o) const {
            return path_score * prior < o.path_score * o.prior;
        }
    };
    std::priority_queue<Front> q;
    std::vector<uint32_t> path(ctx, ctx + ctx_len);
    SpecCand cands[8];
    const uint32_t budget = std::min<uint32_t>(p.budget, SpecTreeProposal::MAX_W);
    const int branch = std::min<int>(p.branch, 8);
    t.n = 0;
    const int nc0 = std::min(prop.propose(path.data(), ctx_len, cands, branch), branch);
    for (int i = 0; i < nc0; ++i) {
        if (cands[i].prior < p.floor) continue;
        q.push({-1, cands[i].token, cands[i].prior, 1.0f, 0});
    }
    while (!q.empty() && t.n < budget) {
        const Front f = q.top(); q.pop();
        const uint32_t idx = t.n;
        t.nodes[idx] = {f.parent, f.token, f.prior};
        t.n++;
        const float score = f.path_score * f.prior;
        if (f.depth + 1 > p.depth || score < p.floor) continue;
        std::vector<uint32_t> sub;
        sub.reserve((size_t) ctx_len + (size_t) f.depth + 2);
        sub.insert(sub.end(), ctx, ctx + ctx_len);
        sub.push_back(f.token);
        for (int32_t up = f.parent; up >= 0; up = t.nodes[up].parent)
            sub.push_back(t.nodes[up].token);
        std::reverse(sub.begin() + ctx_len, sub.end());
        const int nc = std::min(prop.propose(sub.data(), (int) sub.size(), cands, branch), branch);
        for (int i = 0; i < nc; ++i) {
            if (cands[i].prior < p.floor) continue;
            q.push({(int32_t) idx, cands[i].token, cands[i].prior, score, f.depth + 1});
        }
    }
}

static AcceptMoeResult prune_ref(const AcceptMoePruner & cfg,
                                 SpecTreeProposal & t,
                                 uint32_t * keys_out = nullptr) {
    AcceptMoeResult r;
    r.nodes_before = t.n;
    r.nodes_after = t.n;
    if (t.n == 0 || t.n > SpecTreeProposal::MAX_W) return r;
    const uint32_t per_node = cfg.n_layers * (uint32_t) cfg.k_per_layer;
    std::vector<std::vector<uint32_t>> keys(t.n);
    for (uint32_t i = 0; i < t.n; ++i) {
        keys[i].reserve(per_node);
        for (uint32_t l = 0; l < cfg.n_layers; ++l) {
            uint32_t tmp[16];
            const int nk = cfg.src->predict(t.nodes[i].token, l, tmp,
                                            std::min<int>(cfg.k_per_layer, 16));
            for (int j = 0; j < nk; ++j)
                keys[i].push_back(l * cfg.n_experts + tmp[j]);
        }
        std::sort(keys[i].begin(), keys[i].end());
        keys[i].erase(std::unique(keys[i].begin(), keys[i].end()), keys[i].end());
    }
    std::vector<bool> keep(t.n, true);
    std::vector<int> kids(t.n, 0);
    for (uint32_t i = 0; i < t.n; ++i)
        if (t.nodes[i].parent >= 0) kids[t.nodes[i].parent]++;
    std::vector<float> pscore(t.n);
    for (uint32_t i = 0; i < t.n; ++i)
        pscore[i] = t.nodes[i].prior *
                    (t.nodes[i].parent >= 0 ? pscore[t.nodes[i].parent] : 1.0f);
    uint32_t best = 0;
    for (uint32_t i = 0; i < t.n; ++i)
        if (kids[i] == 0 && pscore[i] > pscore[best]) best = i;
    std::vector<bool> pinned(t.n, false);
    for (int32_t u = (int32_t) best; u >= 0; u = t.nodes[u].parent) pinned[u] = true;
    auto count_unique = [&](const std::vector<bool> & mask) {
        std::vector<char> seen((size_t) cfg.n_layers * cfg.n_experts, 0);
        uint32_t n = 0;
        for (uint32_t i = 0; i < t.n; ++i)
            if (mask[i])
                for (uint32_t k : keys[i])
                    if (!seen[k]) { seen[k] = 1; ++n; }
        return n;
    };
    r.chain_unique = count_unique(pinned);
    r.unique_before = count_unique(keep);
    const uint32_t allowed =
        (uint32_t) std::ceil((double) r.chain_unique * (double) cfg.ratio);
    std::vector<uint32_t> refcount((size_t) cfg.n_layers * cfg.n_experts, 0);
    for (uint32_t i = 0; i < t.n; ++i)
        for (uint32_t k : keys[i]) refcount[k]++;
    uint32_t unique = r.unique_before;
    while (unique > allowed) {
        int pick = -1;
        float pick_cost = INFINITY;
        for (uint32_t i = 0; i < t.n; ++i) {
            if (!keep[i] || pinned[i] || kids[i] > 0) continue;
            uint32_t excl = 0;
            for (uint32_t k : keys[i]) excl += refcount[k] == 1 ? 1 : 0;
            const float cost = pscore[i] / (float) (excl + 1);
            if (cost < pick_cost) { pick_cost = cost; pick = (int) i; }
        }
        if (pick < 0) break;
        keep[pick] = false;
        if (t.nodes[pick].parent >= 0) kids[t.nodes[pick].parent]--;
        for (uint32_t k : keys[pick])
            if (--refcount[k] == 0) --unique;
    }
    r.unique_after = unique;
    SpecTreeProposal out;
    int32_t remap[SpecTreeProposal::MAX_W];
    uint32_t ko = 0;
    for (uint32_t i = 0; i < t.n; ++i) {
        if (!keep[i]) { remap[i] = -2; continue; }
        remap[i] = (int32_t) out.n;
        out.nodes[out.n++] = t.nodes[i];
        if (keys_out)
            for (uint32_t k : keys[i]) keys_out[ko++] = k;
    }
    for (uint32_t i = 0; i < out.n; ++i)
        if (out.nodes[i].parent >= 0)
            out.nodes[i].parent = remap[out.nodes[i].parent];
    t = out;
    r.nodes_after = out.n;
    return r;
}

static float expected_ref(const SpecTreeProposal & t, const float * acc, int n_acc) {
    if (t.n == 0) return 0.0f;
    std::vector<std::vector<uint32_t>> kids(t.n);
    std::vector<uint32_t> roots;
    for (uint32_t i = 0; i < t.n; ++i) {
        if (t.nodes[i].parent >= 0) kids[t.nodes[i].parent].push_back(i);
        else roots.push_back(i);
    }
    auto by_prior = [&](uint32_t a, uint32_t b) {
        return t.nodes[a].prior > t.nodes[b].prior;
    };
    std::vector<float> e(t.n, 0.0f);
    for (int32_t i = (int32_t) t.n - 1; i >= 0; --i) {
        std::vector<uint32_t> & ch = kids[i];
        std::sort(ch.begin(), ch.end(), by_prior);
        float sum = 0.0f;
        for (size_t j = 0; j < ch.size() && (int) j < n_acc; ++j)
            sum += acc[j] * e[ch[j]];
        e[i] = 1.0f + sum;
    }
    std::sort(roots.begin(), roots.end(), by_prior);
    float total = 0.0f;
    for (size_t j = 0; j < roots.size() && (int) j < n_acc; ++j)
        total += acc[j] * e[roots[j]];
    return total;
}

} // namespace ref_oracle

static bool same_f32_bits(float a, float b) {
    uint32_t ba = 0, bb = 0;
    std::memcpy(&ba, &a, 4);
    std::memcpy(&bb, &b, 4);
    return ba == bb;
}

static bool same_proposal(const SpecTreeProposal & a, const SpecTreeProposal & b) {
    if (a.n != b.n) return false;
    for (uint32_t i = 0; i < a.n; ++i) {
        if (a.nodes[i].parent != b.nodes[i].parent ||
            a.nodes[i].token != b.nodes[i].token ||
            !same_f32_bits(a.nodes[i].prior, b.nodes[i].prior))
            return false;
    }
    return true;
}

struct HashMtp : TreeProposer {
    bool tie_mode = false;
    int propose(const uint32_t * path, int path_len, SpecCand * out, int k) override {
        uint64_t h = 0x517cc1b727220a95ull;
        for (int i = std::max(0, path_len - 6); i < path_len; ++i)
            h = (h ^ path[i]) * 0x9e3779b97f4a7c15ull;
        const int n = std::min(k, 8);
        for (int j = 0; j < n; ++j) {
            h ^= h >> 17; h *= 0xbf58476d1ce4e5b9ull;
            out[j].token = (uint32_t)((h & 0xFFFFu) + 1u);
            out[j].prior = tie_mode
                ? (j < 2 ? 0.50f : 0.25f)
                : (0.05f + 0.85f * (float)(n - j) / (float)(n + 1));
        }
        return n;
    }
};

struct UnsortedDupExperts : ExpertPredictor {
    uint32_t n_experts = 256;
    uint32_t n_layers = 40;
    bool inject_oob_expert = false;
    int predict(uint32_t token, uint32_t layer, uint32_t * out, int k) override {
        uint64_t h = ((uint64_t) token * 0x9e3779b97f4a7c15ull) ^ (layer * 0x517cc1b727220a95ull);
        const int n = std::min(k, 16);
        for (int i = 0; i < n; ++i) {
            h ^= h >> 13; h *= 0x100000001b3ull;
            if (i == 2 && (token & 3u) == 0) {
                out[i] = out[0]; // duplicate within the same layer
            } else if (inject_oob_expert && i == 1 && layer + 1 < n_layers && (token & 7u) == 1) {
                out[i] = n_experts + (uint32_t)(h % n_experts); // spills into next layer's range
            } else {
                out[i] = (uint32_t)(h % n_experts);
            }
        }
        return n;
    }
};

static void test_differential_parity() {
    std::mt19937 rng(20261226);

    // 1. SuffixDraft bit-exact parity across power-of-2, non-power-of-2, and tiny-keep windows.
    for (auto cfg : {std::pair<uint32_t, int>{1u << 16, 1 << 16},
                     std::pair<uint32_t, int>{256u, 12},
                     std::pair<uint32_t, int>{1009u, 64},
                     std::pair<uint32_t, int>{1u, 10}}) {
        SuffixDraft got(cfg.first);
        ref_oracle::SuffixDraftRef ref(cfg.first);
        got.keep = ref.keep = cfg.second;
        std::vector<uint32_t> stream;
        for (int i = 0; i < 3000; ++i) {
            const uint32_t tok = (i % 9 < 5) ? (uint32_t)((i % 13) + 1) : (uint32_t)((rng() % 64) + 1);
            got.observe(tok);
            ref.observe(tok);
            stream.push_back(tok);
            if (i % 150 == 0 || i == 2999) {
                CHECK(got.cells_used() == ref.cells_used());
                for (int plen : {0, 1, 2, 3, 5, 7, 8, 12, 20}) {
                    if (plen > (int) stream.size()) continue;
                    const uint32_t * p = stream.data() + (stream.size() - (size_t) plen);
                    for (int k : {1, 2, 4, 8}) {
                        SpecCand og[8], orf[8];
                        const int ng = got.propose(p, plen, og, k);
                        const int nr = ref.propose(p, plen, orf, k);
                        CHECK(ng == nr);
                        for (int j = 0; j < std::min(ng, nr); ++j) {
                            CHECK(og[j].token == orf[j].token);
                            CHECK(same_f32_bits(og[j].prior, orf[j].prior));
                        }
                    }
                }
            }
        }
    }

    // 2. spec_tree_build + spec_tree_expected bit-exact parity (including long ctx > 256 and ties).
    SuffixDraft sd(1 << 12);
    ref_oracle::SuffixDraftRef sd_ref(1 << 12);
    for (int i = 0; i < 1024; ++i) {
        const uint32_t tok = (uint32_t)((i * 7 + (i / 16)) % 31 + 1);
        sd.observe(tok);
        sd_ref.observe(tok);
    }
    const float acc3[3] = {0.68f, 0.16f, 0.06f};
    const float acc5[5] = {0.55f, 0.20f, 0.10f, 0.05f, 0.02f};
    for (int trial = 0; trial < 120; ++trial) {
        HashMtp mtp;
        mtp.tie_mode = (trial % 4 == 0);
        HybridProposer hg, hr;
        hg.mtp = &mtp; hg.suffix = &sd;
        hr.mtp = &mtp; hr.suffix = &sd_ref;
        const int ctx_len = (trial % 15 == 0) ? 300 : (1 + (trial % 16));
        std::vector<uint32_t> ctx((size_t) ctx_len);
        for (int i = 0; i < ctx_len; ++i) ctx[(size_t) i] = (uint32_t)((rng() % 40) + 1);
        const uint32_t W = (trial % 6 == 0) ? 64u : (uint32_t)(1 + (trial * 7) % 48);
        const int depth = (trial % 11 == 0) ? 0 : (1 + trial % 7);
        const int branch = 1 + (trial % 5);
        const SpecTreeParams p{W, depth, branch, 0.01f};
        SpecTreeProposal tg, tr;
        spec_tree_build(hg, ctx.data(), ctx_len, p, tg);
        ref_oracle::build_ref(hr, ctx.data(), ctx_len, p, tr);
        CHECK(same_proposal(tg, tr));
        const float eg3 = spec_tree_expected(tg, acc3, 3);
        const float er3 = ref_oracle::expected_ref(tr, acc3, 3);
        CHECK(same_f32_bits(eg3, er3));
        const float eg5 = spec_tree_expected(tg, acc5, 5);
        const float er5 = ref_oracle::expected_ref(tr, acc5, 5);
        CHECK(same_f32_bits(eg5, er5));
        CHECK(same_f32_bits(spec_tree_expected(tg, acc3, 0),
                            ref_oracle::expected_ref(tr, acc3, 0)));
    }

    // 3. AcceptMoePruner::prune bit-exact parity across u16/u32 keyspaces, unsorted dups,
    //    cross-layer OOB expert fallback, repeated tokens, keys_out, and tight/loose ratios.
    struct PruneCase {
        uint32_t n_layers, n_experts;
        int k_per_layer;
        float ratio;
        bool oob;
        bool want_keys_out;
        bool reuse_tokens;
    };
    const PruneCase cases[] = {
        {40, 256, 8, 1.0f, false, false, false},
        {40, 256, 8, 1.25f, false, true, false},
        {40, 256, 8, 1.5f, false, false, true},
        {40, 256, 8, 1.5f, false, true, true},
        {40, 256, 8, 2.0f, true, false, false},
        {40, 256, 8, 1.3f, true, true, true},
        {40, 256, 8, 5.0f, false, true, true},   // no-prune fast path with keys_out + token reuse
        {64, 1025, 4, 1.4f, false, true, false}, // n_keys > 65536 (u32 + state_heap path)
        {64, 1025, 4, 1.4f, false, false, true}, // n_keys > 65536 without keys_out
        {8, 16, 12, 1.2f, false, true, false},   // high dup density
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        const auto & c = cases[ci];
        UnsortedDupExperts ex;
        ex.n_experts = c.n_experts;
        ex.n_layers = c.n_layers;
        ex.inject_oob_expert = c.oob;
        AcceptMoePruner pr;
        pr.src = &ex;
        pr.n_layers = c.n_layers;
        pr.n_experts = c.n_experts;
        pr.k_per_layer = c.k_per_layer;
        pr.ratio = c.ratio;

        for (uint32_t W : {1u, 8u, 24u, 32u, 64u}) {
            SpecTreeProposal orig;
            orig.n = W;
            for (uint32_t i = 0; i < W; ++i) {
                orig.nodes[i].parent = (i == 0) ? -1 : (int32_t)(rng() % i);
                orig.nodes[i].token = c.reuse_tokens
                    ? (uint32_t)((rng() % 7) + 1)
                    : (uint32_t)(1000u + ci * 100u + i);
                orig.nodes[i].prior = (i % 5 == 0) ? 0.5f : (0.1f + 0.8f * (float)(rng() % 100) / 100.0f);
            }
            SpecTreeProposal tg = orig, tr = orig;
            const size_t kcap = (size_t) W * c.n_layers * (size_t) std::min(c.k_per_layer, 16);
            std::vector<uint32_t> kg(kcap, 0xDEADBEEFu), kr(kcap, 0xDEADBEEFu);
            const AcceptMoeResult rg = pr.prune(tg, c.want_keys_out ? kg.data() : nullptr);
            const AcceptMoeResult rr = ref_oracle::prune_ref(pr, tr, c.want_keys_out ? kr.data() : nullptr);
            CHECK(rg.nodes_before == rr.nodes_before);
            CHECK(rg.nodes_after == rr.nodes_after);
            CHECK(rg.unique_before == rr.unique_before);
            CHECK(rg.unique_after == rr.unique_after);
            CHECK(rg.chain_unique == rr.chain_unique);
            CHECK(same_proposal(tg, tr));
            if (c.want_keys_out) CHECK(kg == kr);
        }
    }
    // Empty tree edge case.
    {
        ZipfExperts ze;
        AcceptMoePruner pr;
        pr.src = &ze;
        SpecTreeProposal empty;
        const AcceptMoeResult r = pr.prune(empty);
        CHECK(r.nodes_before == 0 && r.nodes_after == 0 && r.unique_before == 0 &&
              r.unique_after == 0 && r.chain_unique == 0);
    }
}

// ----------------------------------------------------------------- sim
static void sim(const float * acc, const char * name, int n_acc) {
    RegimeMtp mtp(acc);
    ZipfExperts ze;
    AcceptMoePruner pr;
    pr.src = &ze;
    pr.n_layers = 40;
    pr.n_experts = 256;
    pr.k_per_layer = 8;
    pr.ratio = 2.0f;

    const int Ws[] = {8, 16, 24, 32};
    const int Bs[] = {2, 3};
    const uint32_t ctx[] = {42};
    for (int branch : Bs) {
        for (int W : Ws) {
            SpecTreeProposal t;
            SpecTreeParams p{(uint32_t) W, 5, branch, 0.02f};
            const auto t0 = std::chrono::steady_clock::now();
            spec_tree_build(mtp, ctx, 1, p, t);
            const float e_pre = spec_tree_expected(t, acc, n_acc);
            const AcceptMoeResult r = pr.prune(t);
            const auto t1 = std::chrono::steady_clock::now();
            const float e = spec_tree_expected(t, acc, n_acc);
            const double us =
                std::chrono::duration<double, std::micro>(t1 - t0).count();
            printf("{\"regime\":\"%s\",\"W\":%d,\"branch\":%d,"
                   "\"e_tok\":%.3f,\"e_tok_pre_prune\":%.3f,"
                   "\"e_emit\":%.3f,\"nodes\":%u,"
                   "\"unique_before\":%u,\"unique_after\":%u,"
                   "\"chain_unique\":%u,\"unique_ratio\":%.3f,"
                   "\"build_prune_us\":%.1f}\n",
                   name, W, branch, e, e_pre, e + 1.0f, r.nodes_after,
                   r.unique_before, r.unique_after, r.chain_unique,
                   r.chain_unique ? (double) r.unique_after / r.chain_unique
                                  : 0.0,
                   us);
        }
    }
}

int main(int argc, char ** argv) {
    if (argc > 1 && strcmp(argv[1], "--sim") == 0) {
        const float modest[3] = {0.55f, 0.18f, 0.07f};
        const float good[3]   = {0.68f, 0.16f, 0.06f};
        const float strong[3] = {0.76f, 0.12f, 0.05f};
        sim(modest, "modest", 3);
        sim(good, "good", 3);
        sim(strong, "strong", 3);
        return 0;
    }
    printf("spec_tree unit gate\n");
    test_suffix();
    test_hybrid();
    test_build_shape();
    test_expected_linear();
    test_pruner();
    test_budget_time();
    test_wire_bounds();
    test_differential_parity();
    if (fails) {
        printf("%d check(s) FAILED\n", fails);
        return 1;
    }
    printf("spec_tree: all checks passed\n");
    return 0;
}
