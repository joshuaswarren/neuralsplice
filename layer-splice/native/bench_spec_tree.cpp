// Build against each checkout's spec_tree.h with identical compiler flags,
// then interleave A-B-B-A / B-A-A-B runs to compare wall/CPU time and verify
// identical 64-bit output digests before reporting speedups.
#include "spec_tree.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

namespace {

struct BenchMtp : TreeProposer {
    float acc[3];
    explicit BenchMtp(const float * a) { std::memcpy(acc, a, sizeof acc); }
    int propose(const uint32_t * path, int path_len, SpecCand * out, int k) override {
        const uint32_t cls = (path[path_len - 1] >> 10) & 63u;
        int m = 0;
        for (int j = 0; j < k && j < 3; ++j) {
            const uint32_t c2 = (cls + (uint32_t) j * 17u) & 63u;
            out[m].token = (c2 << 10) + ((uint32_t) j << 8) + (path[path_len - 1] & 255u);
            out[m].prior = acc[j];
            ++m;
        }
        return m;
    }
};

// All-distinct token proposer (0% token reuse across tree nodes).
struct UniqueMtp : TreeProposer {
    float acc[3];
    uint32_t seq = 1;
    explicit UniqueMtp(const float * a) { std::memcpy(acc, a, sizeof acc); }
    int propose(const uint32_t * path, int path_len, SpecCand * out, int k) override {
        const uint32_t cls = (path[path_len - 1] >> 10) & 63u;
        int m = 0;
        for (int j = 0; j < k && j < 3; ++j) {
            const uint32_t c2 = (cls + (uint32_t) j * 17u + (seq & 7u)) & 63u;
            out[m].token = (c2 << 10) + ((seq++) & 1023u);
            out[m].prior = acc[j];
            ++m;
        }
        return m;
    }
};

struct BenchExperts : ExpertPredictor {
    uint32_t n_experts = 256;
    int predict(uint32_t token, uint32_t layer, uint32_t * out, int k) override {
        const uint32_t cls = (token >> 10) & 63u;
        int m = 0;
        for (int i = 0; i < k && i < 8; ++i) {
            if (i < 4) out[m++] = (layer * 3u + (uint32_t) i) % 32u;
            else out[m++] = 32u + ((cls * 4u + layer * 11u + (uint32_t) (i - 4)) % (n_experts - 32u));
        }
        return m;
    }
};

static inline uint64_t mix64(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

static uint64_t hash_prop(uint64_t h, const SpecTreeProposal & t) {
    h = mix64(h, t.n);
    for (uint32_t i = 0; i < t.n; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &t.nodes[i].prior, 4);
        h = mix64(h, (uint64_t) (uint32_t) t.nodes[i].parent);
        h = mix64(h, t.nodes[i].token);
        h = mix64(h, bits);
    }
    return h;
}

#if defined(__GNUC__) || defined(__clang__)
#define BENCH_NOINLINE __attribute__((noinline))
#else
#define BENCH_NOINLINE
#endif

BENCH_NOINLINE void do_build(TreeProposer & h, const uint32_t * ctx, int ctx_len,
                             const SpecTreeParams & p, SpecTreeProposal & t) {
    spec_tree_build(h, ctx, ctx_len, p, t);
}

BENCH_NOINLINE AcceptMoeResult do_prune(const AcceptMoePruner & pr, SpecTreeProposal & t) {
    return pr.prune(t);
}

BENCH_NOINLINE float do_expected(const SpecTreeProposal & t, const float * acc, int n_acc) {
    return spec_tree_expected(t, acc, n_acc);
}

static void emit(const char * label, double wall_ns, double cpu_ns, uint64_t digest) {
    std::printf("%s %.3f %.3f %016llx\n", label, wall_ns, cpu_ns,
                (unsigned long long) digest);
}

} // namespace

int main(int argc, char ** argv) {
    const int scale = (argc > 1) ? std::max(1, std::atoi(argv[1])) : 1;
    using clk = std::chrono::steady_clock;
    auto ns_of = [](auto a, auto b) {
        return std::chrono::duration<double, std::nano>(b - a).count();
    };
    auto cpu_ns_of = [](std::clock_t a, std::clock_t b) {
        return double(b - a) * (1e9 / double(CLOCKS_PER_SEC));
    };

    // 1. SuffixDraft::observe (65,536 tokens across repeating + varied streams)
    {
        const uint32_t N = 65536u * (uint32_t) scale;
        SuffixDraft sd;
        const auto w0 = clk::now();
        const auto c0 = std::clock();
        for (uint32_t i = 0; i < N; ++i) {
            const uint32_t tok = (i & 31u) < 20u
                ? (((i >> 5) * 13u + (i & 31u)) & 511u) + 1u
                : ((i * 31u + (i >> 6)) & 4095u) + 1u;
            sd.observe(tok);
        }
        const auto c1 = std::clock();
        const auto w1 = clk::now();
        uint64_t dig = mix64(0x101u, sd.cells_used());
        SpecCand out[8];
        const uint32_t probe[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        const int n = sd.propose(probe, 8, out, 4);
        dig = mix64(dig, (uint64_t) n);
        for (int i = 0; i < n; ++i) dig = mix64(dig, out[i].token);
        emit("observe_per_tok", ns_of(w0, w1) / N, cpu_ns_of(c0, c1) / N, dig);
    }

    // Shared fixture for propose, build, prune, and expected.
    SuffixDraft sd;
    for (uint32_t i = 0; i < 65536u; ++i)
        sd.observe(((i * 31u + (i >> 6)) & 4095u) + 1u);
    const uint32_t hot_seq[12] = {10, 20, 30, 40, 50, 60, 70, 80, 90, 91, 92, 93};
    for (int r = 0; r < 6; ++r)
        for (uint32_t tok : hot_seq) sd.observe(tok);

    // 2. SuffixDraft::propose (hit and varied-context miss on 8-token tails)
    {
        const int iters = 100000 * scale;
        const uint32_t hit_path[8] = {10, 20, 30, 40, 50, 60, 70, 80};
        uint32_t miss_ring[4096 + 8];
        for (uint32_t i = 0; i < 4096 + 8; ++i) miss_ring[i] = 90001u + i;
        SpecCand out[8];
        for (int i = 0; i < 1000; ++i) sd.propose(hit_path, 8, out, 4);
        uint64_t dig = 0x201u;
        auto w0 = clk::now(); auto c0 = std::clock();
        for (int i = 0; i < iters; ++i) {
            const int n = sd.propose(hit_path, 8, out, 4);
            dig = mix64(dig, n ? out[0].token : 0u);
        }
        auto c1 = std::clock(); auto w1 = clk::now();
        emit("propose_hit", ns_of(w0, w1) / iters, cpu_ns_of(c0, c1) / iters, dig);

        for (int i = 0; i < 1000; ++i) sd.propose(miss_ring + (i & 4095), 8, out, 4);
        dig = 0x202u;
        w0 = clk::now(); c0 = std::clock();
        for (int i = 0; i < iters; ++i) {
            const int n = sd.propose(miss_ring + (i & 4095), 8, out, 4);
            dig = mix64(dig, (uint64_t) n);
        }
        c1 = std::clock(); w1 = clk::now();
        emit("propose_miss", ns_of(w0, w1) / iters, cpu_ns_of(c0, c1) / iters, dig);
    }

    const float acc[3] = {0.76f, 0.12f, 0.05f};
    BenchMtp mtp(acc);
    HybridProposer h;
    h.mtp = &mtp;
    h.suffix = &sd;
    h.k_per_node = 3;
    BenchExperts ze;
    AcceptMoePruner pr;
    pr.src = &ze;

    const uint32_t ctx[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const SpecTreeParams p24{24, 5, 3, 0.02f};
    const SpecTreeParams p32{32, 5, 3, 0.02f};
    const SpecTreeParams p64{64, 6, 3, 0.02f};
    SpecTreeProposal t24, t32, t64;
    do_build(h, ctx, 8, p24, t24);
    do_build(h, ctx, 8, p32, t32);
    do_build(h, ctx, 8, p64, t64);

    UniqueMtp umtp(acc);
    SpecTreeProposal u32, u64;
    umtp.seq = 1; do_build(umtp, ctx, 8, p32, u32);
    umtp.seq = 1; do_build(umtp, ctx, 8, p64, u64);

    // 3. spec_tree_build W=24 & W=64
    {
        const int iters = 4000 * scale;
        SpecTreeProposal t;
        for (int i = 0; i < 64; ++i) do_build(h, ctx, 8, p24, t);
        uint64_t dig = 0x301u;
        auto w0 = clk::now(); auto c0 = std::clock();
        for (int i = 0; i < iters; ++i) {
            do_build(h, ctx, 8, p24, t);
            dig = mix64(dig, t.nodes[t.n - 1].token);
        }
        auto c1 = std::clock(); auto w1 = clk::now();
        dig = hash_prop(dig, t);
        emit("build_w24", ns_of(w0, w1) / iters, cpu_ns_of(c0, c1) / iters, dig);

        for (int i = 0; i < 64; ++i) do_build(h, ctx, 8, p64, t);
        dig = 0x302u;
        w0 = clk::now(); c0 = std::clock();
        for (int i = 0; i < iters; ++i) {
            do_build(h, ctx, 8, p64, t);
            dig = mix64(dig, t.nodes[t.n - 1].token);
        }
        c1 = std::clock(); w1 = clk::now();
        dig = hash_prop(dig, t);
        emit("build_w64", ns_of(w0, w1) / iters, cpu_ns_of(c0, c1) / iters, dig);
    }

    // 4. AcceptMoePruner::prune across shared-token and 0%-reuse distinct-token trees
    auto bench_prune = [&](const char * label, const SpecTreeProposal & base_t,
                           float ratio, int iters, uint64_t seed) {
        pr.ratio = ratio;
        for (int i = 0; i < 16; ++i) { SpecTreeProposal w = base_t; (void) do_prune(pr, w); }
        uint64_t dig = seed;
        auto w0 = clk::now(); auto c0 = std::clock();
        for (int i = 0; i < iters; ++i) {
            SpecTreeProposal tc = base_t;
            const AcceptMoeResult res = do_prune(pr, tc);
            dig = mix64(dig, res.unique_after);
            if (i == 0) dig = hash_prop(dig, tc);
        }
        auto c1 = std::clock(); auto w1 = clk::now();
        emit(label, ns_of(w0, w1) / iters, cpu_ns_of(c0, c1) / iters, dig);
    };

    const int piters = 400 * scale;
    bench_prune("prune_w24_r20", t24, 2.0f, piters, 0x401u);
    bench_prune("prune_w32_r15", t32, 1.5f, piters, 0x402u);
    bench_prune("prune_w32_uniq", u32, 1.5f, piters, 0x403u);
    bench_prune("prune_w64_uniq", u64, 1.5f, piters, 0x404u);

    // 5. End-to-end build+prune round (W=24, ratio=1.5)
    {
        pr.ratio = 1.5f;
        uint64_t dig = 0x501u;
        auto w0 = clk::now(); auto c0 = std::clock();
        for (int i = 0; i < piters; ++i) {
            SpecTreeProposal tc;
            do_build(h, ctx, 8, p24, tc);
            const AcceptMoeResult res = do_prune(pr, tc);
            dig = mix64(dig, res.unique_after);
            if (i == 0) dig = hash_prop(dig, tc);
        }
        auto c1 = std::clock(); auto w1 = clk::now();
        emit("build_prune_w24", ns_of(w0, w1) / piters, cpu_ns_of(c0, c1) / piters, dig);
    }

    // 6. spec_tree_expected W=32
    {
        const int eiters = 20000 * scale;
        uint64_t dig = 0x601u;
        for (int i = 0; i < 200; ++i) (void) do_expected(t32, acc, 3);
        auto w0 = clk::now(); auto c0 = std::clock();
        for (int i = 0; i < eiters; ++i) {
            const float e = do_expected(t32, acc, 3);
            uint32_t bits = 0;
            std::memcpy(&bits, &e, 4);
            dig = mix64(dig, bits);
        }
        auto c1 = std::clock(); auto w1 = clk::now();
        emit("expected_w32", ns_of(w0, w1) / eiters, cpu_ns_of(c0, c1) / eiters, dig);
    }

    return 0;
}
