// Host model around the SDK's own greedy managed round (Q4Dflash2Runner::begin_greedy,
// prepare_initial_async, step_greedy). test_strata_q4_greedy_rounds.py extracts those functions
// from the tracked Strata patches into Q4_GREEDY_ROUNDS_INC; nothing here re-implements them.
//
// The target token is a hash of every token in the KV, so one wrong row changes the output.
// Usage: q4_greedy_rounds sweep | window | resident | K,K,K... [CONTEXT]
// CONTEXT limits the hash to the last tokens, as a language model mostly follows recent text.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

using cudaStream_t = int;
enum { cudaSuccess = 0, cudaMemcpyDeviceToHost = 2 };

// A stream copy reads its source in stream order and is visible to the host only after a sync.
struct PendingCopy { void* dst; std::vector<char> bytes; };
static std::vector<PendingCopy> g_copies;
static int cudaMemcpyAsync(void* dst, const void* src, size_t n, int, cudaStream_t) {
    const char* p = static_cast<const char*>(src);
    g_copies.push_back({dst, std::vector<char>(p, p + n)});
    return cudaSuccess;
}
static int cudaStreamSynchronize(cudaStream_t) {
    for (auto& c : g_copies) std::memcpy(c.dst, c.bytes.data(), c.bytes.size());
    g_copies.clear();
    return cudaSuccess;
}

static int g_max_ctx = 4096;  // rows the KV holds
static int g_block = 0;       // a drafted round may not cross a multiple of this many rows; 0 = no such limit
static size_t g_context = SIZE_MAX;
static int target(const std::vector<int32_t>& kv) {
    uint32_t h = 2166136261u;
    for (size_t i = kv.size() - std::min(kv.size(), g_context); i < kv.size(); ++i)
        h = (h ^ static_cast<uint32_t>(kv[i])) * 16777619u;
    return static_cast<int>((h >> 7) % 1000u);
}

namespace bw { static bool adapt_tree_on(int) { return false; } }

namespace gpu {
struct BwTree16Dev {
    mutable int32_t d_tokens[16], d_parent[16], d_next_n[1], d_keep[1], d_next_anchor[1], d_accepted_toks[16];
};
struct BwGpuSuffixIndex {
    static constexpr int kMaxDraft = 16;
    int32_t d_out_toks[16] = {}, d_out_len[1] = {}, d_out_ctx_len[1] = {};
    void ingest_host_dyn(const int32_t*, int, cudaStream_t) {}
    void ingest_dev_keep(const int32_t*, const int32_t*, int, cudaStream_t) {}
    void propose_dev_dyn(int, cudaStream_t) {}
};
static void bw_tree16_build_df2_dev(const BwTree16Dev& tr, int N, const int32_t* d_anchor, const int32_t* d_tok,
                                    const float*, const int32_t*, const float*, const int32_t*, const int32_t*,
                                    const int32_t*, const int32_t*, const int32_t*, cudaStream_t, bool, float,
                                    const int32_t*) {
    for (int i = 0; i < N; ++i) {
        tr.d_tokens[i] = i ? d_tok[i - 1] : *d_anchor;
        tr.d_parent[i] = i - 1;
    }
    tr.d_next_n[0] = N;
}
}  // namespace gpu

static void k_q4_df2_pack_rb(const int32_t* keep, const int32_t* next_anchor, const int32_t* accepted,
                             const int32_t* tokens, const int32_t* parent, const int32_t* next_n,
                             const int32_t* suf_len, const int32_t* suf_ctx, int32_t* rb) {
    rb[0] = *keep;
    rb[1] = *next_anchor;
    std::copy(accepted, accepted + 16, rb + 2);
    std::copy(tokens, tokens + 16, rb + 18);
    std::copy(parent, parent + 16, rb + 34);
    rb[50] = *next_n;
    rb[51] = *suf_len;
    rb[52] = *suf_ctx;
}

struct Q4Engine {
    struct { int device = 0, max_ctx = g_max_ctx; } opt;
    struct SpecDev { const int* p0; };
    std::vector<int32_t> kv;   // what the device decoded
    std::vector<int32_t> fed;  // what the host believes it decoded
    int p0 = 0;

    int pos() const { return static_cast<int>(fed.size()); }
    cudaStream_t stream() const { return 0; }
    bool window_ok(int n) const { return !g_block || pos() % g_block + n <= g_block; }
    // A real round writes every row it launches, rejected ones too.
    void claim(int n, bool drafted) const {
        if (pos() + n <= opt.max_ctx && (!drafted || window_ok(n))) return;
        std::fprintf(stderr, "a round of %d rows at %d does not fit\n", n, pos());
        std::abort();
    }
    const float* taps_dev() const { return nullptr; }
    float* taps_win_dev() const { return nullptr; }
    SpecDev spec_dev() const { return {&p0}; }

    bool forward(const int* ids, int n, int, std::vector<float>*, std::string&, int* next) {
        claim(n, false);
        kv.insert(kv.end(), ids, ids + n);
        fed.insert(fed.end(), ids, ids + n);
        *next = target(kv);
        return true;
    }
    template <class Post>
    bool spec_launch_tree(const gpu::BwTree16Dev& tr, int N, const int*, const int*, const Post& post,
                          std::string& err, int) {
        claim(N, true);
        p0 = pos();
        int keep = 0;
        do {
            kv.push_back(tr.d_tokens[keep]);
            tr.d_accepted_toks[keep] = target(kv);
            ++keep;
        } while (keep < N && tr.d_tokens[keep] == tr.d_accepted_toks[keep - 1]);
        tr.d_keep[0] = keep;
        tr.d_next_anchor[0] = tr.d_accepted_toks[keep - 1];
        return post(0, err);
    }
    void spec_tree_finish(int keep, const int* accepted) { fed.insert(fed.end(), accepted, accepted + keep); }
};

struct Q4Dflash2 {
    const Q4Engine& eng;
    int32_t anchor = 0, b1[7] = {};
    explicit Q4Dflash2(const Q4Engine& e) : eng(e) {}

    // The target's own continuation, wrong from a position-dependent row on.
    void propose(int32_t from) {
        std::vector<int32_t> kv = eng.kv;
        const size_t good = kv.size() * 5 % 8;
        anchor = from;
        for (size_t i = 0; i < 7; ++i) {
            kv.push_back(i ? b1[i - 1] : from);
            b1[i] = target(kv) + (i < good ? 0 : 1);
        }
    }
    bool draft_initial(int from, int, cudaStream_t, std::string&) { propose(from); return true; }
    bool record_round_dev(const float*, const int32_t*, const int*, const int32_t* next, int, cudaStream_t,
                          std::string&) { propose(*next); return true; }
    bool ingest_taps(const float*, int, int, cudaStream_t, std::string&) { return true; }
    bool chain_enabled() const { return false; }
    const int32_t* d_anchor1_tok() const { return &anchor; }
    const int32_t* d_b1_tok() const { return b1; }
    const float* d_b1_prob() const { return nullptr; }
    const int32_t* d_b1_alt() const { return nullptr; }
    const float* d_b1_alt_prob() const { return nullptr; }
    const int32_t* d_b1_alt2_0() const { return nullptr; }
    const int32_t* d_b2_tok() const { return nullptr; }
    const int32_t* d_chain_active() const { return nullptr; }
};

struct Q4Dflash2Runner {
    bool ready_ = true;
    gpu::BwTree16Dev tree_{};
    gpu::BwGpuSuffixIndex suffix_;
    int32_t h_rb_[64] = {}, d_rb_[64] = {};
    void reset_greedy();
    void begin_greedy(Q4Engine& eng, int first_tok, int tree_n, float draft_conf);
    bool prepare_initial_async(Q4Engine& eng, Q4Dflash2& df2, std::string& err);
    bool step_greedy(Q4Engine& eng, Q4Dflash2& df2, int anchor, int k, int* out_toks, int& out_n, int& out_offered,
                     int& out_rows, uint32_t& out_draft_us, uint32_t& out_verify_us, std::string& err);
#define Q4_GREEDY_STATE
#include Q4_GREEDY_ROUNDS_INC
#undef Q4_GREEDY_STATE
};
#include Q4_GREEDY_ROUNDS_INC

static constexpr int kDecode = 40;

struct Run { std::vector<int32_t> toks; bool synced; };

// What a resident worker keeps from one request to the next.
struct Worker {
    Q4Engine eng;
    Q4Dflash2 df2{eng};
    Q4Dflash2Runner run;
};

// One request as the worker and runManagedPipeline drive it: prefill, the draft prepared behind
// the prefill reply, then one round per K. Past the end of `ks` every round asks for the ceiling.
// `capped`: the door never asks for more rows than the request has tokens left. Without that, only
// the runner's own checks keep a round inside the window.
static Run decode(Worker& w, const std::vector<int>& ks, bool prepared, int first = 11, size_t want = kDecode,
                  bool capped = true) {
    auto& [eng, df2, run] = w;
    eng.kv.clear();
    eng.fed.clear();
    std::string err;
    const int prompt[4] = {first, 22, 33, 44};
    int tok = 0;
    eng.forward(prompt, 4, 1, nullptr, err, &tok);
    run.begin_greedy(eng, tok, 8, -1.0f);
    if (prepared && !run.prepare_initial_async(eng, df2, err)) std::abort();
    std::vector<int32_t> out{tok};
    for (size_t round = 0; out.size() < want; ++round) {
        const int ceiling = capped ? std::min<int>(7, static_cast<int>(want - out.size()) - 1) : 7;
        const int k = round < ks.size() ? std::min(ks[round], ceiling) : ceiling;
        int got[16], n = 0, offered = 0, rows = 0;
        uint32_t draft_us = 0, verify_us = 0;
        if (!run.step_greedy(eng, df2, out.back(), k, got, n, offered, rows, draft_us, verify_us, err)) std::abort();
        out.insert(out.end(), got, got + n);
    }
    out.resize(want);
    return {out, eng.kv == eng.fed};
}

static Run decode(const std::vector<int>& ks, bool prepared, int first = 11, bool capped = true) {
    Worker w;
    return decode(w, ks, prepared, first, kDecode, capped);
}

// Two requests on one worker. The first ends right after its prompt, or some rounds later, and leaves a
// prepared draft, a tree or a copy in flight behind. The second must decode as on a new worker.
static int resident() {
    const int widths[4] = {0, 1, 3, 7};
    const auto schedule = [&](int code) {
        return std::vector<int>{widths[code % 4], widths[code / 4 % 4], widths[code / 16]};
    };
    const std::vector<int32_t> plain = decode(std::vector<int>(kDecode, 0), false, 12).toks;
    int runs = 0, diverged = 0, desynced = 0;
    for (size_t want : {1, 2, 5, 9})
        for (int before = 0; before < 64; ++before)
            for (int code = 0; code < 64; ++code)
                for (bool prepared : {false, true}) {
                    Worker w;
                    decode(w, schedule(before), true, 11, want);
                    const Run got = decode(w, schedule(code), prepared, 12);
                    ++runs;
                    diverged += got.toks != plain;
                    desynced += !got.synced;
                }
    std::printf("%d %d %d\n", runs, diverged, desynced);
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) return 2;
    if (argc == 3) g_context = std::strtoul(argv[2], nullptr, 10);
    const std::string mode = argv[1];
    if (mode == "resident") return resident();
    const bool window = mode == "window";
    if (window) {
        g_max_ctx = 4 + kDecode;  // the smallest context the door admits this request to
        g_block = 16;
    }
    const std::vector<int> plain_ks(kDecode, 0);
    const std::vector<int32_t> plain = decode(plain_ks, false).toks;
    if (mode != "sweep" && !window) {
        std::vector<int> ks;
        for (char* p = argv[1]; *p;) {
            ks.push_back(static_cast<int>(std::strtol(p, &p, 10)));
            if (*p == ',') ++p;
        }
        for (const auto& toks : {plain, decode(ks, true).toks}) {
            for (int32_t t : toks) std::printf("%d ", t);
            std::printf("\n");
        }
        return 0;
    }
    // Every schedule of five rounds over these widths, with and without a prepared draft.
    const int widths[4] = {0, 1, 3, 7};
    int runs = 0, diverged = 0, desynced = 0;
    for (int prepared = 0; prepared < 2; ++prepared) {
        for (int code = 0; code < 1024; ++code) {
            std::vector<int> ks;
            for (int r = 0, c = code; r < 5; ++r, c /= 4) ks.push_back(widths[c % 4]);
            const Run got = decode(ks, prepared != 0, 11, !window);
            ++runs;
            diverged += got.toks != plain;
            desynced += !got.synced;
        }
    }
    std::printf("%d %d %d\n", runs, diverged, desynced);
    return 0;
}
