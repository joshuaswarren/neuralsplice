// test_strata_worker: unit coverage for the ls-worker-strata record loop
// (ls_strata_worker.h) over real LSP1 channels with a deterministic fake
// engine — the strata analogue of test_tqllm_worker. No CUDA, no Strata
// SDK, no model: every run path the loop owns (chunking, COMMIT trims,
// DRAFT autoregression, VERIFY rows, SEND_LOGITS packing, hidden-width and
// control-op refusals, EOS) is exercised here.
//
// LS_STRATA_DIE throws LsWorkerRefusal so a refusal is assertable in-process
// instead of exiting.

#include <exception>
#include <string>

struct LsWorkerRefusal : std::exception {
    std::string msg;
    explicit LsWorkerRefusal(const char * m) : msg(m) {}
    const char * what() const noexcept override { return msg.c_str(); }
};

#define LS_STRATA_DIE(msg) throw LsWorkerRefusal(msg)
#include "ls_strata_worker.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

static int failures = 0;
#define CHECK(cond, ...)                                                  \
    do {                                                                  \
        if (!(cond)) {                                                    \
            failures++;                                                   \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);          \
            fprintf(stderr, __VA_ARGS__);                                 \
            fprintf(stderr, "\n");                                        \
        }                                                                 \
    } while (0)

// Deterministic pseudo-engine. A non-last stage maps each input row r to
// r + shift elementwise (so full = A-then-B compositions stay exact). A
// last stage emits the argmax index of the transformed row mod n_vocab —
// a pure function of the row, so split and whole-model arms agree.
struct FakeStrata {
    float * hand_in = nullptr;
    float * hand_out = nullptr;
    std::vector<int32_t> dummy_ids;
    int64_t wire_d = 8;
    int64_t n_vocab = 16;
    int64_t n_layers = 4;
    int max_t = 4;
    bool first = false, last = false;
    float shift = 0.0f;
    std::vector<std::pair<int, int64_t>> runs;
    std::vector<int> commits;
    int resets = 0;
    int32_t eog = -1;
    bool chain = false;   // whole-model decode by next(), for the managed cases
    std::vector<std::pair<int, float>> poke;   // logits to overwrite in every row
    bool ok = true;
    std::string err;

    FakeStrata(bool f, bool l, float s) : first(f), last(l), shift(s) {
        hand_in = new float[(size_t) max_t * wire_d];
        hand_out = new float[(size_t) max_t * wire_d];
        dummy_ids.assign((size_t) max_t, 0);
    }
    ~FakeStrata() { delete[] hand_in; delete[] hand_out; }

    static float embed(int32_t tok, int64_t j) {
        return (float) ((tok * 31 + (int32_t) j * 7) % 97);
    }

    bool run(int T, const int32_t * toks, int64_t pos0, int32_t * out) {
        runs.emplace_back(T, pos0);
        if (chain) {
            for (int t = 0; t < T; t++) out[t] = next(toks[t]);
            return true;
        }
        for (int t = 0; t < T; t++) {
            int best = 0;
            float bv = -1e30f;
            for (int64_t j = 0; j < wire_d; j++) {
                float v = first ? embed(toks[t], j) : hand_in[t * wire_d + j];
                v += shift;
                if (!last) hand_out[t * wire_d + j] = v;
                if (v > bv) { bv = v; best = (int) j; }
            }
            out[t] = best % (int) n_vocab;
            (void) pos0;
        }
        return true;
    }
    bool commit(int n_keep) { commits.push_back(n_keep); return true; }
    bool copy_logits(int t, float * host) {
        for (int64_t v = 0; v < n_vocab; v++) host[v] = (float) v * 0.5f + (float) t;
        for (const auto & p : poke) host[p.first] = p.second;
        return true;
    }
    bool disp_failed() { return false; }
    bool reset() { resets++; return true; }
    bool is_eog(int32_t tok) const { return tok == eog; }

    // With `chain` the next token is a function of the current one alone,
    // and it walks all 16 ids before it repeats.
    static int32_t next(int32_t tok) { return (tok * 5 + 3) % 16; }
};

// A live channel pair on disk under a per-case session.
struct Pipe {
    std::string sess;
    lsp1_channel * w_in = nullptr;   // test produces records here
    lsp1_channel * r_in = nullptr;   // serve consumes here
    lsp1_channel * w_out = nullptr;  // serve produces replies here
    lsp1_channel * r_out = nullptr;  // test reads replies here

    Pipe(const char * tag, uint32_t in_dtype, uint32_t out_dtype) {
        sess = std::string("tw-") + tag + "-" +
               std::to_string((long long) std::chrono::steady_clock::now()
                              .time_since_epoch().count());
        char p[LSP1_PATH_MAX];
        lsp1_channel_path(p, sess.c_str(), "in");
        lsp1_channel * c_in = lsp1_channel_create(p, "in", 1u << 20, in_dtype, 3);
        lsp1_channel_path(p, sess.c_str(), "out");
        lsp1_channel * c_out = lsp1_channel_create(p, "out", 1u << 20, out_dtype, 3);
        lsp1_channel_close(c_in);
        lsp1_channel_close(c_out);
        lsp1_channel_path(p, sess.c_str(), "in");
        w_in = lsp1_channel_open(p, false, 5.0);
        r_in = lsp1_channel_open(p, false, 5.0);
        lsp1_channel_path(p, sess.c_str(), "out");
        w_out = lsp1_channel_open(p, false, 5.0);
        r_out = lsp1_channel_open(p, false, 5.0);
    }
    ~Pipe() {
        lsp1_channel_close(w_in); lsp1_channel_close(r_in);
        lsp1_channel_close(w_out); lsp1_channel_close(r_out);
        char p[LSP1_PATH_MAX];
        lsp1_channel_path(p, sess.c_str(), "in"); unlink(p);
        lsp1_channel_path(p, sess.c_str(), "out"); unlink(p);
    }
};

// Serve harness: runs the loop on a thread; a thrown LsWorkerRefusal lands
// in `died` (empty = clean EOS or still running).
struct Serve {
    FakeStrata * eng;
    Pipe * pipe;
    LsStrataServeOpts opts;
    std::thread th;
    std::string died;
    int rc = -1;

    Serve(FakeStrata * e, Pipe * p, const LsStrataServeOpts & o)
        : eng(e), pipe(p), opts(o) {
        th = std::thread([this] {
            try {
                rc = ls_strata_serve(*eng, pipe->r_in, pipe->w_out,
                                     nullptr, nullptr, opts);
            } catch (const LsWorkerRefusal & r) {
                died = r.msg;
            }
        });
    }
    void join() { if (th.joinable()) th.join(); }
};

static void send(lsp1_channel * ch, const void * data, uint64_t nbytes,
                 const uint32_t shape[3], uint32_t flags, bool end) {
    uint32_t wr = lsp1_produce(ch, data, nbytes, shape, flags, end);
    CHECK(wr > 0, "produce returned %u", wr);
}

static bool recv(lsp1_channel * ch, std::vector<uint8_t> & dst,
                 uint32_t shape[3], uint32_t * flags, double timeout_s = 5.0) {
    dst.resize(lsp1_channel_capacity(ch));
    return lsp1_consume(ch, dst.data(), dst.size(), shape, flags, timeout_s) == 1;
}

// ------------------------------------------------------------------ cases

static void t_hidden_to_hidden() { // mid stage: rows pass through + shift
    Pipe p("h2h", LSP1_DTYPE_FP32, LSP1_DTYPE_FP32);
    FakeStrata eng(false, false, 10.0f);
    LsStrataServeOpts o; o.lo = 1; o.hi = 3;
    Serve s(&eng, &p, o);
    // S=6 rows, max_t=4 -> windows 4+2
    std::vector<float> rows(6 * 8);
    for (size_t i = 0; i < rows.size(); i++) rows[i] = (float) (i % 13);
    uint32_t shp[3] = { 1, 6, 8 };
    send(p.w_in, rows.data(), rows.size() * 4, shp, 0, false);
    std::vector<uint8_t> got; uint32_t rshp[3], rflags;
    CHECK(recv(p.r_out, got, rshp, &rflags), "no reply on h2h");
    CHECK(rshp[0] == 1 && rshp[1] == 6 && rshp[2] == 8,
          "h2h shape [%u,%u,%u]", rshp[0], rshp[1], rshp[2]);
    const float * out = (const float *) got.data();
    bool okf = true;
    for (size_t i = 0; i < rows.size(); i++)
        if (out[i] != rows[i] + 10.0f) okf = false;
    CHECK(okf, "h2h payload not row+shift");
    CHECK(eng.runs.size() == 2 && eng.runs[0].first == 4 &&
          eng.runs[1].first == 2 && eng.runs[1].second == 4,
          "chunking runs=%zu", eng.runs.size());
    // EOS arrives as end=true on a valid record; flush commits both windows
    std::vector<float> tail(8, 2.0f);
    uint32_t esh[3] = { 1, 1, 8 };
    send(p.w_in, tail.data(), tail.size() * 4, esh, 0, true);
    std::vector<uint8_t> got2; uint32_t rs2[3], rf2;
    CHECK(recv(p.r_out, got2, rs2, &rf2), "no EOS reply");
    s.join();
    CHECK(s.died.empty(), "h2h died: %s", s.died.c_str());
    CHECK(s.rc == 0, "h2h rc=%d", s.rc);
    // each new window commits the previous one, EOS commits the last
    CHECK(eng.commits == std::vector<int>({ 4, 2, 1 }),
          "commits=%zu", eng.commits.size());
}

static void t_tokens_to_argmax() { // whole model: u32 ids -> u32 argmax
    Pipe p("t2a", LSP1_DTYPE_U32, LSP1_DTYPE_U32);
    FakeStrata eng(true, true, 0.0f);
    LsStrataServeOpts o; o.first = true; o.last = true; o.lo = 0; o.hi = 4;
    Serve s(&eng, &p, o);
    std::vector<uint32_t> ids = { 5, 6, 7 };
    uint32_t shp[3] = { 1, 3, 0 };
    send(p.w_in, ids.data(), ids.size() * 4, shp, 0, false);
    std::vector<uint8_t> got; uint32_t rshp[3], rflags;
    CHECK(recv(p.r_out, got, rshp, &rflags), "no reply on t2a");
    CHECK(rshp[0] == 1 && rshp[1] == 1 && rshp[2] == 1,
          "t2a reply shape [%u,%u,%u]", rshp[0], rshp[1], rshp[2]);
    // expected: argmax of embed(7) row (last row of the window)
    int want = 0; float bv = -1e30f;
    for (int64_t j = 0; j < 8; j++)
        if (FakeStrata::embed(7, j) > bv) { bv = FakeStrata::embed(7, j); want = (int) j; }
    CHECK(*(const uint32_t *) got.data() == (uint32_t) want,
          "t2a argmax %u != %d", *(const uint32_t *) got.data(), want);
    uint32_t tail = 11;
    uint32_t esh[3] = { 1, 1, 0 };
    send(p.w_in, &tail, 4, esh, 0, true);
    std::vector<uint8_t> got2; uint32_t rs2[3], rf2;
    CHECK(recv(p.r_out, got2, rs2, &rf2), "no EOS reply");
    s.join();
    CHECK(s.died.empty() && s.rc == 0, "t2a died: %s rc=%d",
          s.died.c_str(), s.rc);
}

static void t_hidden_width_refusal() {
    Pipe p("wid", LSP1_DTYPE_FP32, LSP1_DTYPE_U32);
    FakeStrata eng(false, true, 0.0f);
    LsStrataServeOpts o; o.last = true; o.lo = 2; o.hi = 4;
    Serve s(&eng, &p, o);
    std::vector<float> rows(2 * 7, 1.0f);      // width 7 != wire_d 8
    uint32_t shp[3] = { 1, 2, 7 };
    send(p.w_in, rows.data(), rows.size() * 4, shp, 0, false);
    s.join();
    CHECK(s.died.find("hand-off size") != std::string::npos,
          "width refusal msg: %s", s.died.c_str());
}

static void t_commit_paths() {
    // trim inside the tentative window -> commit(n_keep), pos rewound
    {
        Pipe p("ci", LSP1_DTYPE_FP32, LSP1_DTYPE_FP32);
        FakeStrata eng(false, false, 0.0f);
        LsStrataServeOpts o; o.lo = 1; o.hi = 2;
        Serve s(&eng, &p, o);
        std::vector<float> rows(4 * 8, 1.0f);
        uint32_t shp[3] = { 1, 4, 8 };
        send(p.w_in, rows.data(), rows.size() * 4, shp, 0, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        recv(p.r_out, got, rs, &rf);
        uint32_t trim = 2;
        uint32_t csh[3] = { 1, 1, 0 };
        send(p.w_in, &trim, 4, csh, LSP1_COMMIT, false);
        std::vector<float> tail(8, 1.0f);
        uint32_t esh[3] = { 1, 1, 8 };
        send(p.w_in, tail.data(), tail.size() * 4, esh, 0, true);
        recv(p.r_out, got, rs, &rf);
        s.join();
        CHECK(s.died.empty(), "commit-inside died: %s", s.died.c_str());
        CHECK(eng.commits == std::vector<int>({ 2, 1 }),
              "commit-inside commits=%zu", eng.commits.size());
        // pos rewound by the trim: the EOS window ran at pos = 4 - 2 = 2
        CHECK(eng.runs.back().second == 2, "post-trim pos0=%lld",
              (long long) eng.runs.back().second);
    }
    // trim past the tentative window -> refusal
    {
        Pipe p("cx", LSP1_DTYPE_FP32, LSP1_DTYPE_FP32);
        FakeStrata eng(false, false, 0.0f);
        LsStrataServeOpts o; o.lo = 1; o.hi = 2;
        Serve s(&eng, &p, o);
        std::vector<float> rows(4 * 8, 1.0f);
        uint32_t shp[3] = { 1, 4, 8 };
        send(p.w_in, rows.data(), rows.size() * 4, shp, 0, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        recv(p.r_out, got, rs, &rf);
        uint32_t trim = 5;
        uint32_t csh[3] = { 1, 1, 0 };
        send(p.w_in, &trim, 4, csh, LSP1_COMMIT, false);
        s.join();
        CHECK(s.died.find("crosses a committed window") != std::string::npos,
              "cross-window msg: %s", s.died.c_str());
    }
    // trim == pending_t (whole window) -> refusal
    {
        Pipe p("cw", LSP1_DTYPE_FP32, LSP1_DTYPE_FP32);
        FakeStrata eng(false, false, 0.0f);
        LsStrataServeOpts o; o.lo = 1; o.hi = 2;
        Serve s(&eng, &p, o);
        std::vector<float> rows(4 * 8, 1.0f);
        uint32_t shp[3] = { 1, 4, 8 };
        send(p.w_in, rows.data(), rows.size() * 4, shp, 0, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        recv(p.r_out, got, rs, &rf);
        uint32_t trim = 4;
        uint32_t csh[3] = { 1, 1, 0 };
        send(p.w_in, &trim, 4, csh, LSP1_COMMIT, false);
        s.join();
        CHECK(s.died.find("whole last window") != std::string::npos,
              "whole-window msg: %s", s.died.c_str());
    }
    // commit payload < 4 -> refusal (reachable on a 2-byte-dtype channel)
    {
        Pipe p("cp", LSP1_DTYPE_FP16, LSP1_DTYPE_FP32);
        FakeStrata eng(false, false, 0.0f);
        LsStrataServeOpts o; o.lo = 1; o.hi = 2;
        Serve s(&eng, &p, o);
        uint16_t tiny = 0;
        uint32_t csh[3] = { 1, 1, 0 };   // 1 elem * 2B = 2 < 4
        send(p.w_in, &tiny, 2, csh, LSP1_COMMIT, false);
        s.join();
        CHECK(s.died.find("commit payload < 4 bytes") != std::string::npos,
              "short-commit msg: %s", s.died.c_str());
    }
    // n_trim = 0 flushes the pending window, emits nothing
    {
        Pipe p("c0", LSP1_DTYPE_FP32, LSP1_DTYPE_FP32);
        FakeStrata eng(false, false, 0.0f);
        LsStrataServeOpts o; o.lo = 1; o.hi = 2;
        Serve s(&eng, &p, o);
        std::vector<float> rows(4 * 8, 1.0f);
        uint32_t shp[3] = { 1, 4, 8 };
        send(p.w_in, rows.data(), rows.size() * 4, shp, 0, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        recv(p.r_out, got, rs, &rf);
        uint32_t trim = 0;
        uint32_t csh[3] = { 1, 1, 0 };
        send(p.w_in, &trim, 4, csh, LSP1_COMMIT, false);
        std::vector<float> tail(8, 1.0f);
        uint32_t esh[3] = { 1, 1, 8 };
        send(p.w_in, tail.data(), tail.size() * 4, esh, 0, true);
        recv(p.r_out, got, rs, &rf);
        s.join();
        CHECK(s.died.empty(), "commit-0 died: %s", s.died.c_str());
        CHECK(eng.commits == std::vector<int>({ 4, 1 }),
              "commit-0 commits=%zu", eng.commits.size());
    }
}

static void t_draft() {
    // {anchor,K} -> K autoregressive ids
    {
        Pipe p("dr", LSP1_DTYPE_U32, LSP1_DTYPE_U32);
        FakeStrata eng(true, true, 0.0f);
        LsStrataServeOpts o; o.first = true; o.last = true; o.lo = 0; o.hi = 4;
        Serve s(&eng, &p, o);
        uint32_t pl[2] = { 9, 3 };
        uint32_t dsh[3] = { 1, 2, 0 };
        send(p.w_in, pl, 8, dsh, LSP1_DRAFT, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        CHECK(recv(p.r_out, got, rs, &rf), "no draft reply");
        CHECK(rs[0] == 1 && rs[1] == 3 && rs[2] == 1,
              "draft shape [%u,%u,%u]", rs[0], rs[1], rs[2]);
        const uint32_t * toks = (const uint32_t *) got.data();
        int32_t cur = 9;
        for (int i = 0; i < 3; i++) {
            int want = 0; float bv = -1e30f;
            for (int64_t j = 0; j < 8; j++)
                if (FakeStrata::embed(cur, j) > bv) { bv = FakeStrata::embed(cur, j); want = (int) j; }
            CHECK(toks[i] == (uint32_t) want, "draft[%d] %u != %d", i, toks[i], want);
            cur = (int32_t) toks[i];
        }
        CHECK(eng.runs.size() == 3, "draft runs=%zu", eng.runs.size());
        uint32_t tail = 4;
        uint32_t esh[3] = { 1, 1, 0 };
        send(p.w_in, &tail, 4, esh, 0, true);
        std::vector<uint8_t> got2; uint32_t rs2[3], rf2;
        recv(p.r_out, got2, rs2, &rf2);
        s.join();
        CHECK(s.died.empty(), "draft died: %s", s.died.c_str());
    }
    // draft on a non-whole-model worker refuses
    {
        Pipe p("drx", LSP1_DTYPE_FP32, LSP1_DTYPE_FP32);
        FakeStrata eng(false, false, 0.0f);
        LsStrataServeOpts o; o.lo = 1; o.hi = 2;
        Serve s(&eng, &p, o);
        uint32_t pl[2] = { 1, 3 };
        uint32_t dsh[3] = { 1, 2, 0 };
        send(p.w_in, pl, 8, dsh, LSP1_DRAFT, false);
        s.join();
        CHECK(s.died.find("requires --first --last") != std::string::npos,
              "draft-scope msg: %s", s.died.c_str());
    }
    // draft payload < 8 / K out of range -> refusals
    for (const char * which : { "short", "k0", "kmax" }) {
        Pipe p(which, LSP1_DTYPE_U32, LSP1_DTYPE_U32);
        FakeStrata eng(true, true, 0.0f);
        LsStrataServeOpts o; o.first = true; o.last = true;
        Serve s(&eng, &p, o);
        uint32_t pl[2] = { 1, 0 };
        if (std::string(which) == "kmax") pl[1] = 513;
        uint32_t dsh[3] = { 1, std::string(which) == "short" ? 0u : 2u, 0 };
        send(p.w_in, pl, std::string(which) == "short" ? 4 : 8, dsh,
             LSP1_DRAFT, false);
        s.join();
        const char * want = std::string(which) == "short"
            ? "draft payload < 8 bytes" : "bad draft K";
        CHECK(s.died.find(want) != std::string::npos,
              "%s msg: %s", which, s.died.c_str());
    }
}

// A whole-model fake with a NextN head that knows the model but misses on
// purpose: in every round listed in `miss` its second proposal is wrong.
struct FakeStrataMtp {
    FakeStrata inner = FakeStrata(true, true, 0.0f);
    std::vector<int> miss;
    FakeStrataMtp() { inner.chain = true; }
    struct Call { int T; int64_t pos0; int a; std::vector<int32_t> next; uint32_t K; };
    std::vector<Call> proposed, prefilled;

    int64_t & wire_d = inner.wire_d;
    int64_t & n_vocab = inner.n_vocab;
    int64_t & n_layers = inner.n_layers;
    int & max_t = inner.max_t;
    float * & hand_in = inner.hand_in;
    float * & hand_out = inner.hand_out;
    std::vector<int32_t> & dummy_ids = inner.dummy_ids;
    std::string & err = inner.err;

    bool run(int T, const int32_t * toks, int64_t pos0, int32_t * out) { return inner.run(T, toks, pos0, out); }
    bool commit(int n_keep) { return inner.commit(n_keep); }
    bool copy_logits(int t, float * host) { return inner.copy_logits(t, host); }
    bool disp_failed() { return inner.disp_failed(); }
    bool reset() { return inner.reset(); }
    bool is_eog(int32_t tok) const { return inner.is_eog(tok); }

    bool mtp_prefill(int T, const int32_t * next, int64_t pos0) {
        prefilled.push_back({ T, pos0, T - 1, std::vector<int32_t>(next, next + T), 0 });
        return true;
    }
    int mtp_propose(int T, const int32_t * next, int64_t pos0, int a, uint32_t K, uint32_t * out) {
        const bool wrong = std::find(miss.begin(), miss.end(), (int) proposed.size()) != miss.end();
        proposed.push_back({ T, pos0, a, std::vector<int32_t>(next, next + T), K });
        int32_t cur = next[a];
        for (uint32_t i = 0; i < K; i++) {
            cur = FakeStrata::next(cur);
            out[i] = (uint32_t) ((wrong && i == 1) ? (cur + 1) % 16 : cur);
        }
        return (int) K;
    }

    // Tree-verify seam (ls_has_tree). tree_cap_v = 0 keeps every existing
    // case on the linear path; >0 lets managed rounds build spec_tree.h
    // proposals. The fake's "model" is memoryless (next(token)), so the
    // tree argmax of a node is a function of its token alone — emitted ids
    // still must equal the plain greedy chain exactly.
    int tree_cap_v = 0;
    std::vector<std::pair<int, int64_t>> tree_runs;
    std::vector<int> tree_syncs;
    std::vector<std::pair<int, int32_t>> tree_commits;  // (n_keep, path[0])

    int tree_cap(int64_t, int want) const { return std::min(want, tree_cap_v); }
    bool tree_run(const SpecTreeProposal & prop, int32_t anchor, int64_t pos0, int32_t * argmax) {
        tree_runs.emplace_back((int) prop.n, pos0);
        argmax[0] = FakeStrata::next(anchor);
        for (uint32_t i = 0; i < prop.n; ++i)
            argmax[i + 1] = FakeStrata::next((int32_t) prop.nodes[i].token);
        return true;
    }
    bool tree_sync(const int32_t * path, int n_keep) {
        (void) path;
        tree_syncs.push_back(n_keep);
        return true;
    }
    bool tree_commit(const int32_t * path, int n_keep) {
        tree_commits.emplace_back(n_keep, path[0]);
        return true;
    }
};

// Serve harness for any Eng type.
struct ServeAny {
    Pipe * pipe;
    LsStrataServeOpts opts;
    std::thread th;
    std::string died;
    int rc = -1;
    template <typename Eng>
    ServeAny(Eng * e, Pipe * p, const LsStrataServeOpts & o)
        : pipe(p), opts(o) {
        th = std::thread([this, e] {
            try {
                rc = ls_strata_serve(*e, pipe->r_in, pipe->w_out,
                                     nullptr, nullptr, opts);
            } catch (const LsWorkerRefusal & r) {
                died = r.msg;
            }
        });
    }
    void join() { if (th.joinable()) th.join(); }
};

struct Round { std::vector<uint32_t> toks; uint32_t flags; uint32_t stats[LSP1_MANAGED_STATS]; };

static Round managed(Pipe & p, uint32_t anchor, uint32_t K) {
    Round r{};
    uint32_t pl[2] = { anchor, K };
    uint32_t sh[3] = { 1, 2, 0 };
    send(p.w_in, pl, 8, sh, LSP1_MANAGED, false);
    std::vector<uint8_t> got; uint32_t rs[3];
    CHECK(recv(p.r_out, got, rs, &r.flags), "no managed reply");
    const uint32_t * t = (const uint32_t *) got.data();
    r.toks.assign(t, t + rs[1]);
    uint32_t sf;
    CHECK(recv(p.r_out, got, rs, &sf) && rs[1] == LSP1_MANAGED_STATS, "no stats record");
    memcpy(r.stats, got.data(), sizeof r.stats);
    return r;
}

static void end_session(Pipe & p) {
    uint32_t zero = 0; uint32_t sh[3] = { 1, 1, 0 };
    send(p.w_in, &zero, 4, sh, LSP1_COMMIT, true);
}

static void t_managed() {
    // The plain greedy chain the managed arm must reproduce token for token.
    const std::vector<int32_t> prompt = { 5, 6, 7 };
    std::vector<uint32_t> plain;
    for (int32_t cur = FakeStrata::next(7); plain.size() < 12; cur = FakeStrata::next(cur)) plain.push_back((uint32_t) cur);

    Pipe p("mg", LSP1_DTYPE_U32, LSP1_DTYPE_U32);
    FakeStrataMtp eng;
    eng.miss = { 1 };
    LsStrataServeOpts o; o.first = true; o.last = true; o.lo = 0; o.hi = 4;
    ServeAny s(&eng, &p, o);
    uint32_t sh[3] = { 1, 3, 0 };
    send(p.w_in, prompt.data(), 12, sh, 0, false);
    std::vector<uint8_t> got; uint32_t rs[3], rf;
    CHECK(recv(p.r_out, got, rs, &rf), "no prefill reply");
    std::vector<uint32_t> out = { *(const uint32_t *) got.data() };
    uint32_t offered = 0, accepted = 0;
    int rounds = 0;
    while (out.size() < plain.size()) {
        const Round r = managed(p, out.back(), 3);
        CHECK(r.flags & LSP1_MANAGED_DONE, "round %d: no MANAGED_DONE", rounds);
        CHECK(r.stats[0] == 3 && r.stats[1] <= r.stats[0] && r.toks.size() == r.stats[1] + 1 &&
              r.stats[2] == r.stats[0] + 1, "round %d stats %u/%u rows %u emit %zu",
              rounds, r.stats[1], r.stats[0], r.stats[2], r.toks.size());
        offered += r.stats[0];
        accepted += r.stats[1];
        out.insert(out.end(), r.toks.begin(), r.toks.end());
        rounds++;
    }
    out.resize(plain.size());
    CHECK(out == plain, "managed ids differ from the plain chain");
    // round 1's second proposal was wrong: one accepted there, all three elsewhere
    CHECK(rounds == 4 && offered == 12 && accepted == 3 + 1 + 3 + 3, "rounds %d accepted %u/%u",
          rounds, accepted, offered);
    // the head drafted from the prompt window first (rows 0..2 at 0, last row = the first argmax) ...
    CHECK(eng.proposed.size() == 4 && eng.proposed[0].T == 3 && eng.proposed[0].pos0 == 0 &&
          eng.proposed[0].a == 2 && eng.proposed[0].next == std::vector<int32_t>({ 6, 7, (int32_t) plain[0] }),
          "first proposal window");
    // ... then from each verify window: round 1 kept two rows of four, at the position past round 0
    CHECK(eng.proposed[2].pos0 == 3 + 1 + 3 && eng.proposed[2].a == 1 && eng.proposed[2].T == 4,
          "proposal after the miss: pos0 %lld a %d", (long long) eng.proposed[2].pos0, eng.proposed[2].a);
    CHECK(eng.prefilled.empty(), "nothing to catch up when every round drafts");
    // every verify window is committed to its emitted rows before the next one runs
    CHECK(eng.inner.commits == std::vector<int>({ 3, 4, 2, 4 }), "commits");
    CHECK(eng.tree_runs.empty(), "tree seam present but capped at 0: no tree rounds");
    end_session(p);
    s.join();
    CHECK(s.died.empty(), "managed died: %s", s.died.c_str());
}

static void t_managed_tree() {
    // spec_tree.h tree rounds over the NextN spine + suffix table: the
    // emitted ids must equal the plain greedy chain exactly (lossless),
    // with tree_run/tree_sync/tree_commit bookkeeping per round.
    const std::vector<int32_t> prompt = { 5, 6, 7 };
    std::vector<uint32_t> plain;
    for (int32_t cur = FakeStrata::next(7); plain.size() < 12; cur = FakeStrata::next(cur)) plain.push_back((uint32_t) cur);

    Pipe p("mt", LSP1_DTYPE_U32, LSP1_DTYPE_U32);
    FakeStrataMtp eng;
    eng.miss = { 1 };
    eng.tree_cap_v = 8;
    LsStrataServeOpts o; o.first = true; o.last = true; o.lo = 0; o.hi = 4;
    ServeAny s(&eng, &p, o);
    uint32_t sh[3] = { 1, 3, 0 };
    send(p.w_in, prompt.data(), 12, sh, 0, false);
    std::vector<uint8_t> got; uint32_t rs[3], rf;
    CHECK(recv(p.r_out, got, rs, &rf), "no prefill reply");
    std::vector<uint32_t> out = { *(const uint32_t *) got.data() };
    uint32_t cur_anchor = out.back();
    int rounds = 0;
    int trimmed_emit = -1;
    while (out.size() < plain.size()) {
        const Round r = managed(p, cur_anchor, 3);
        CHECK(r.flags & LSP1_MANAGED_DONE, "tree round %d: no MANAGED_DONE", rounds);
        CHECK(r.stats[2] == r.stats[0] + 1 && r.toks.size() == r.stats[1] + 1 &&
              r.stats[1] <= r.stats[0], "tree round %d stats %u/%u rows %u emit %zu",
              rounds, r.stats[1], r.stats[0], r.stats[2], r.toks.size());
        out.insert(out.end(), r.toks.begin(), r.toks.end());
        // after the first round, roll back its last emitted token: the tree
        // commit must keep one fewer path entry and the next anchor is the
        // last kept emission.
        if (rounds == 0) {
            trimmed_emit = (int) r.toks.size();
            uint32_t trim = 1; uint32_t csh[3] = { 1, 1, 0 };
            send(p.w_in, &trim, 4, csh, LSP1_COMMIT, false);
            cur_anchor = r.toks[trimmed_emit - 2];
            out.resize(out.size() - 1);
        } else {
            cur_anchor = out.back();
        }
        rounds++;
    }
    out.resize(plain.size());
    CHECK(out == plain, "tree-managed ids differ from the plain chain");
    CHECK(rounds >= 2, "rounds %d", rounds);
    CHECK(!eng.tree_runs.empty(), "no tree rounds ran");
    for (const auto & tr : eng.tree_runs)
        CHECK(tr.first >= 1 && tr.first + 1 <= eng.tree_cap_v, "tree_run nodes %d", tr.first);
    CHECK(eng.tree_syncs.size() == eng.tree_runs.size(), "one residual sync per tree round");
    end_session(p);
    s.join();
    CHECK(s.died.empty(), "managed tree died: %s", s.died.c_str());
    // every tree round committed exactly its emitted path length, except the
    // trimmed one which kept emit - 1 (the last commit lands at session end)
    CHECK(eng.tree_commits.size() == eng.tree_runs.size(), "one tree commit per tree round");
    CHECK(trimmed_emit > 1 && eng.tree_commits[0].first == trimmed_emit - 1 &&
          eng.tree_commits[0].second == -1, "trimmed tree commit %d",
          eng.tree_commits.empty() ? -99 : eng.tree_commits[0].first);
}

static void t_tree_ctx() {
    // Review on ns#182: the proposer context must end with the anchor
    // exactly once — every round after the first anchors on the last
    // emitted token, which observe_tok already recorded.
    uint32_t ctx[SuffixDraft::ORDER];
    std::vector<uint32_t> h;
    CHECK(ls_tree_ctx(h, 7, ctx, SuffixDraft::ORDER) == 1 && ctx[0] == 7,
          "empty history");
    h = { 1, 8, 11, 10 };
    CHECK(ls_tree_ctx(h, 12, ctx, SuffixDraft::ORDER) == 5 &&
          ctx[3] == 10 && ctx[4] == 12, "anchor appended once");
    h = { 1, 8, 11, 10, 12 };
    CHECK(ls_tree_ctx(h, 12, ctx, SuffixDraft::ORDER) == 5 &&
          ctx[3] == 10 && ctx[4] == 12, "anchor already observed, not doubled");
    // long history: only the last ORDER-1 tokens are kept
    h.clear();
    for (uint32_t i = 0; i < 40; ++i) h.push_back(i);
    h.push_back(99);
    const int n = ls_tree_ctx(h, 99, ctx, SuffixDraft::ORDER);
    CHECK(n == SuffixDraft::ORDER - 1 && ctx[n - 1] == 99 && ctx[n - 2] == 39,
          "tail window n=%d", n);
}

static void t_managed_without_head_and_resets() {
    // No NextN head: every round offers nothing and emits the target's next token.
    Pipe p("mn", LSP1_DTYPE_U32, LSP1_DTYPE_U32);
    FakeStrata eng(true, true, 0.0f);
    eng.chain = true;
    LsStrataServeOpts o; o.first = true; o.last = true; o.lo = 0; o.hi = 4;
    Serve s(&eng, &p, o);
    const uint32_t prompt[3] = { 5, 6, 7 };
    uint32_t sh[3] = { 1, 3, 0 };
    std::vector<std::vector<uint32_t>> answers;
    for (int req = 0; req < 2; req++) {
        uint32_t rst = UINT32_MAX; uint32_t csh[3] = { 1, 1, 0 };
        send(p.w_in, &rst, 4, csh, LSP1_RESET | LSP1_COMMIT, false);
        send(p.w_in, prompt, 12, sh, 0, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        CHECK(recv(p.r_out, got, rs, &rf), "no prefill reply");
        std::vector<uint32_t> ids = { *(const uint32_t *) got.data() };
        for (int i = 0; i < 4; i++) {
            const Round r = managed(p, ids.back(), 3);
            CHECK(r.stats[0] == 0 && r.stats[1] == 0 && r.stats[2] == 1 && r.toks.size() == 1,
                  "headless round: offered %u rows %u", r.stats[0], r.stats[2]);
            CHECK(r.toks[0] == (uint32_t) FakeStrata::next((int32_t) ids.back()), "headless token");
            ids.push_back(r.toks[0]);
        }
        answers.push_back(ids);
    }
    // the second request starts at position 0 again and answers the same
    CHECK(eng.resets == 2 && answers[0] == answers[1], "resets %d", eng.resets);
    CHECK(eng.runs[5].second == 0 && eng.runs[5].first == 3, "second prompt at pos %lld",
          (long long) eng.runs[5].second);
    // a root op is answered "unsupported", so the door reseeds instead of restoring
    uint32_t zero = 0; uint32_t csh[3] = { 1, 1, 0 };
    send(p.w_in, &zero, 4, csh, LSP1_ROOT_SNAP, false);
    std::vector<uint8_t> got; uint32_t rs[3], rf;
    CHECK(recv(p.r_out, got, rs, &rf), "no root reply");
    CHECK(rs[1] == 2 && ((const uint32_t *) got.data())[0] == 9, "root status");
    end_session(p);
    s.join();
    CHECK(s.died.empty(), "headless died: %s", s.died.c_str());
}

static void t_managed_eog_and_trim() {
    // The first emitted end-of-generation token is marked by its 1-based row.
    Pipe p("me", LSP1_DTYPE_U32, LSP1_DTYPE_U32);
    FakeStrataMtp eng;
    const int32_t t0 = FakeStrata::next(7);
    eng.inner.eog = FakeStrata::next(FakeStrata::next(t0));
    LsStrataServeOpts o; o.first = true; o.last = true; o.lo = 0; o.hi = 4;
    ServeAny s(&eng, &p, o);
    const uint32_t prompt[3] = { 5, 6, 7 };
    uint32_t sh[3] = { 1, 3, 0 };
    send(p.w_in, prompt, 12, sh, 0, false);
    std::vector<uint8_t> got; uint32_t rs[3], rf;
    CHECK(recv(p.r_out, got, rs, &rf), "no prefill reply");
    CHECK((rf >> LSP1_EOG_SHIFT) == 0, "the first token is not an end");
    const Round r = managed(p, (uint32_t) t0, 3);
    CHECK(r.toks.size() == 4 && ((r.flags & ~LSP1_MANAGED_DONE) >> LSP1_EOG_SHIFT) == 2,
          "eog row %u", (r.flags & ~LSP1_MANAGED_DONE) >> LSP1_EOG_SHIFT);
    // a rollback inside the round's kept rows shrinks the commit and the position
    uint32_t trim = 1; uint32_t csh[3] = { 1, 1, 0 };
    send(p.w_in, &trim, 4, csh, LSP1_COMMIT, false);
    const Round next = managed(p, r.toks[2], 2);
    CHECK(eng.inner.commits.size() >= 2 && eng.inner.commits[1] == 3, "trimmed commit");
    CHECK(eng.inner.runs.back().second == 3 + 3, "pos after the trim %lld", (long long) eng.inner.runs.back().second);
    // the trim dropped the head's rows: this round drafted nothing
    CHECK(next.stats[0] == 0, "drafted from trimmed rows");
    end_session(p);
    s.join();
    CHECK(s.died.empty(), "eog died: %s", s.died.c_str());

    // a managed round needs the whole model
    Pipe q("mx", LSP1_DTYPE_FP32, LSP1_DTYPE_FP32);
    FakeStrata mid(false, false, 0.0f);
    LsStrataServeOpts mo; mo.lo = 1; mo.hi = 2;
    Serve ms(&mid, &q, mo);
    uint32_t pl[2] = { 1, 3 };
    uint32_t psh[3] = { 1, 2, 0 };
    send(q.w_in, pl, 8, psh, LSP1_MANAGED, false);
    ms.join();
    CHECK(ms.died.find("requires --first --last") != std::string::npos, "managed scope: %s", ms.died.c_str());
}

static void t_verify_and_logits() {
    // VERIFY on last: per-row argmax (1,S,1) u32
    {
        Pipe p("vr", LSP1_DTYPE_FP32, LSP1_DTYPE_U32);
        FakeStrata eng(false, true, 0.0f);
        LsStrataServeOpts o; o.last = true; o.lo = 2; o.hi = 4;
        Serve s(&eng, &p, o);
        std::vector<float> rows(3 * 8);
        for (size_t i = 0; i < rows.size(); i++) rows[i] = (float) (i % 5);
        uint32_t shp[3] = { 1, 3, 8 };
        send(p.w_in, rows.data(), rows.size() * 4, shp, LSP1_VERIFY, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        CHECK(recv(p.r_out, got, rs, &rf), "no verify reply");
        CHECK(rs[0] == 1 && rs[1] == 3 && rs[2] == 1,
              "verify shape [%u,%u,%u]", rs[0], rs[1], rs[2]);
        const uint32_t * r = (const uint32_t *) got.data();
        for (int t = 0; t < 3; t++) {
            int want = 0; float bv = -1e30f;
            for (int64_t j = 0; j < 8; j++)
                if (rows[t * 8 + j] > bv) { bv = rows[t * 8 + j]; want = (int) j; }
            CHECK(r[t] == (uint32_t) want, "verify row %d: %u != %d", t, r[t], want);
        }
        std::vector<float> tail(8, 1.0f);
        uint32_t esh[3] = { 1, 1, 8 };
        send(p.w_in, tail.data(), tail.size() * 4, esh, 0, true);
        recv(p.r_out, got, rs, &rf);
        s.join();
        CHECK(s.died.empty(), "verify died: %s", s.died.c_str());
    }
    // SEND_LOGITS on last (no verify): trailing [1,1,V] f16 record
    {
        Pipe p("lg", LSP1_DTYPE_FP32, LSP1_DTYPE_U32);
        FakeStrata eng(false, true, 0.0f);
        LsStrataServeOpts o; o.last = true; o.lo = 2; o.hi = 4;
        Serve s(&eng, &p, o);
        std::vector<float> rows(2 * 8, 1.0f);
        uint32_t shp[3] = { 1, 2, 8 };
        send(p.w_in, rows.data(), rows.size() * 4, shp, LSP1_SEND_LOGITS, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        CHECK(recv(p.r_out, got, rs, &rf), "no argmax reply");
        std::vector<uint8_t> got2; uint32_t rs2[3], rf2;
        CHECK(recv(p.r_out, got2, rs2, &rf2), "no logits record");
        CHECK(rs2[0] == 1 && rs2[1] == 1 && rs2[2] == 16,
              "logits shape [%u,%u,%u]", rs2[0], rs2[1], rs2[2]);
        const uint16_t * h = (const uint16_t *) got2.data();
        // copy_logits fills host[v] = v*0.5 + t; row t=1 -> v*0.5+1
        CHECK(h[15] == f32_to_f16(8.5f), "logits[15] %04x != %04x",
              h[15], f32_to_f16(8.5f));
        CHECK(h[0] == f32_to_f16(1.0f), "logits[0] %04x != %04x",
              h[0], f32_to_f16(1.0f));
        std::vector<float> tail(8, 1.0f);
        uint32_t esh[3] = { 1, 1, 8 };
        send(p.w_in, tail.data(), tail.size() * 4, esh, 0, true);
        recv(p.r_out, got, rs, &rf);
        s.join();
        CHECK(s.died.empty(), "logits died: %s", s.died.c_str());
    }
    // A broken logit must reach the door as one. The door refuses NaN and Inf; sent as the
    // largest finite number instead, the token would win the sample.
    {
        Pipe p("nf", LSP1_DTYPE_FP32, LSP1_DTYPE_U32);
        FakeStrata eng(false, true, 0.0f);
        eng.poke = { { 0, NAN }, { 4, INFINITY }, { 5, -INFINITY }, { 6, 1e30f } };
        LsStrataServeOpts o; o.last = true; o.lo = 2; o.hi = 4;
        Serve s(&eng, &p, o);
        std::vector<float> rows(2 * 8, 1.0f);
        uint32_t shp[3] = { 1, 2, 8 };
        std::vector<uint8_t> got, got2; uint32_t rs[3], rf;
        send(p.w_in, rows.data(), rows.size() * 4, shp, LSP1_SEND_LOGITS, false);
        CHECK(recv(p.r_out, got, rs, &rf), "no argmax reply");
        CHECK(recv(p.r_out, got2, rs, &rf), "no logits record");
        const uint16_t * h = (const uint16_t *) got2.data();
        CHECK((h[0] & 0x7fff) == 0x7e00, "NaN logit sent as %04x", h[0]);
        CHECK(h[4] == 0x7c00 && h[5] == 0xfc00, "Inf logits sent as %04x %04x", h[4], h[5]);
        CHECK(h[6] == 0x7bff, "a finite overflow still saturates: %04x", h[6]);
        CHECK(h[15] == 0x4840, "8.5 sent as %04x", h[15]);
        // The winner is token 0, so its margin is NaN. The door counts that as an anomaly.
        send(p.w_in, rows.data(), rows.size() * 4, shp, LSP1_VERIFY | LSP1_SEND_LOGITS, false);
        CHECK(recv(p.r_out, got, rs, &rf), "no verify rows");
        CHECK(recv(p.r_out, got2, rs, &rf), "no gap record");
        const uint16_t * g = (const uint16_t *) got2.data();
        CHECK((g[0] & 0x7fff) == 0x7e00, "NaN margin sent as %04x", g[0]);
        std::vector<float> tail(8, 1.0f);
        uint32_t esh[3] = { 1, 1, 8 };
        send(p.w_in, tail.data(), tail.size() * 4, esh, 0, true);
        recv(p.r_out, got, rs, &rf);
        s.join();
        CHECK(s.died.empty(), "non-finite logits died: %s", s.died.c_str());
    }
    // VERIFY + SEND_LOGITS: gap record (1,pending_t,1) f16 after rows
    {
        Pipe p("vg", LSP1_DTYPE_FP32, LSP1_DTYPE_U32);
        FakeStrata eng(false, true, 0.0f);
        LsStrataServeOpts o; o.last = true; o.lo = 2; o.hi = 4;
        Serve s(&eng, &p, o);
        std::vector<float> rows(2 * 8, 1.0f);
        uint32_t shp[3] = { 1, 2, 8 };
        send(p.w_in, rows.data(), rows.size() * 4, shp,
             LSP1_VERIFY | LSP1_SEND_LOGITS, false);
        std::vector<uint8_t> got; uint32_t rs[3], rf;
        CHECK(recv(p.r_out, got, rs, &rf), "no verify rows");
        std::vector<uint8_t> got2; uint32_t rs2[3], rf2;
        CHECK(recv(p.r_out, got2, rs2, &rf2), "no gap record");
        CHECK(rs2[0] == 1 && rs2[1] == 2 && rs2[2] == 1,
              "gap shape [%u,%u,%u]", rs2[0], rs2[1], rs2[2]);
        // input row all 1.0 -> fake's argmax = index 0 (ties keep lowest);
        // gap = logits[0] - max(other) = (0.5*0 + t) - (0.5*15 + t) = -7.5
        const uint16_t * g = (const uint16_t *) got2.data();
        for (int t = 0; t < 2; t++) {
            float want = 0.5f * 0 - 0.5f * 15;
            CHECK(g[t] == f32_to_f16(want), "gap[%d] %04x != %04x",
                  t, g[t], f32_to_f16(want));
        }
        std::vector<float> tail(8, 1.0f);
        uint32_t esh[3] = { 1, 1, 8 };
        send(p.w_in, tail.data(), tail.size() * 4, esh, 0, true);
        recv(p.r_out, got, rs, &rf);
        s.join();
        CHECK(s.died.empty(), "verify+gap died: %s", s.died.c_str());
    }
}

static void t_export_kv_refusal() {
    Pipe p("kv", LSP1_DTYPE_FP32, LSP1_DTYPE_U32);
    FakeStrata eng(false, true, 0.0f);
    LsStrataServeOpts o; o.last = true; o.lo = 2; o.hi = 4;
    Serve s(&eng, &p, o);
    std::vector<float> rows(8, 1.0f);
    uint32_t shp[3] = { 1, 1, 8 };
    send(p.w_in, rows.data(), rows.size() * 4, shp, LSP1_EXPORT_KV, false);
    s.join();
    CHECK(s.died.find("requires strata_ls_kv_") != std::string::npos,
          "export-kv msg: %s", s.died.c_str());
}

// `test_strata_worker --serve SESSION IN OUT EOG`: the record loop with the
// NextN fake on a door's named channels, for test_strata_managed_door.py.
// Its head misses the second proposal of every third round.
static int serve_door(char ** argv) {
    char p_in[LSP1_PATH_MAX], p_out[LSP1_PATH_MAX];
    lsp1_channel_path(p_in, argv[2], argv[3]);
    lsp1_channel_path(p_out, argv[2], argv[4]);
    lsp1_channel * in = lsp1_channel_open(p_in, false, 30.0);
    lsp1_channel * out = lsp1_channel_open(p_out, false, 30.0);
    if (!in || !out) { fprintf(stderr, "test_strata_worker: channel open failed\n"); return 2; }
    FakeStrataMtp eng;
    eng.inner.eog = atoi(argv[5]);
    for (int r = 2; r < 4096; r += 3) eng.miss.push_back(r);
    LsStrataServeOpts o; o.first = true; o.last = true; o.lo = 0; o.hi = 4;
    try {
        return ls_strata_serve(eng, in, out, nullptr, nullptr, o);
    } catch (const LsWorkerRefusal & r) {
        fprintf(stderr, "test_strata_worker: %s\n", r.what());
        return 1;
    }
}

int main(int argc, char ** argv) {
    if (argc == 6 && std::string(argv[1]) == "--serve") return serve_door(argv);
    char tmpl[] = "/tmp/lstw-XXXXXX";
    const char * dir = mkdtemp(tmpl);
    if (!dir) { perror("mkdtemp"); return 2; }
    setenv("LSP1_SHM_DIR", dir, 1);

    t_hidden_to_hidden();
    t_tokens_to_argmax();
    t_hidden_width_refusal();
    t_commit_paths();
    t_draft();
    t_managed();
    t_managed_tree();
    t_tree_ctx();
    t_managed_without_head_and_resets();
    t_managed_eog_and_trim();
    t_verify_and_logits();
    t_export_kv_refusal();

    if (failures == 0) {
        printf("test_strata_worker: all checks passed\n");
        return 0;
    }
    fprintf(stderr, "test_strata_worker: %d failure(s)\n", failures);
    return 1;
}
