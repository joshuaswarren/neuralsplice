// test_strata_q4_worker: unit + --serve harness for ls_strata_q4_loop.h
// (the exact LSP1 managed-decode + SEND_LOGITS record loop used by
// ls-worker-strata-q4). Runs offline without CUDA or the Strata Q4Lite SDK.
//
// Exercises:
//   1. Greedy managed rounds (LSP1_MANAGED -> LSP1_MANAGED_DONE + inline pieces
//      + LSP1_MANAGED_STATS) matching the target's deterministic chain.
//   2. Positive-temperature SEND_LOGITS on plain prefill + decode steps:
//      emits [1,1,1] u32 argmax (with SEND_LOGITS flag, no pieces) followed by
//      [1,1,V_emit] fp16 logits truncated to tokenizer vocab (e.g. 24 < padded 32).
//   3. Clean RESET between sampled (SEND_LOGITS) and greedy (LSP1_MANAGED)
//      requests without redundant double resets.
//   4. Explicit refusal of unsupported LSP1_VERIFY and LSP1_MANAGED|SEND_LOGITS.
//   5. --serve <session> <in> <out> <eog> [tokenizer.json] mode for live
//      end-to-end HTTP tests behind splice-core --managed-decode --engine strata.

#include <exception>
#include <string>

struct LsQ4Refusal : std::exception {
    std::string msg;
    explicit LsQ4Refusal(const char * m) : msg(m) {}
    const char * what() const noexcept override { return msg.c_str(); }
};

#define LS_STRATA_Q4_DIE(msg) throw LsQ4Refusal(msg)
#include "ls_q4_kv.h"
#include "ls_q4_slots.h"
#include "ls_q4_tiered_images.h"
#include "ls_strata_q4_loop.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>
#include <unistd.h>
#include <vector>

static int failures = 0;
#define CHECK(cond, ...)                                         \
    do {                                                         \
        if (!(cond)) {                                           \
            failures++;                                          \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
        }                                                        \
    } while (0)

// Deterministic fake Q4Lite engine with padded lm_head vocab (32) > tokenizer
// vocab (24), mirroring Qwen4's 248320 vs 248077 padding.
struct FakeQ4Engine {
    int padded_vocab = 32;
    int active_vocab = 16;  // tokens produced by deterministic transition
    int cur_pos = 0;
    int resets = 0;
    int round_idx = 0;
    bool df2_enabled = true;
    int saved_pos = 0;
    int restored = 0;
    std::atomic<int> processed{0};
    std::vector<int32_t> history;
    using Tier = LsQ4Tier;
    using Image = std::vector<int32_t>;
    LsQ4TieredImages<Image> images;

    static bool transfer(Image& dst, Tier, const Image& src, Tier, size_t) {
        dst = src;
        return true;
    }
    FakeQ4Engine() {
        images.set_limit(Tier::hot, 256u << 20, transfer);
        images.set_limit(Tier::ram, 256u << 20, transfer);
    }
    int chunk_size() const { return 4; }
    void snapshots_set_owner(const std::array<uint8_t, 32>& id, uint64_t e) {
        images.select(id, e, transfer);
    }
    void snapshots_clear_owner() { images.pause(transfer); }
    bool snapshot_has_exact(const int32_t* ids, int n) const { return images.has_exact(ids, n); }
    template<class Apply>
    bool snapshot_restore(const int32_t* ids, int n, int ch, int& reused, int& next,
                          Apply&& apply, bool* attempted) {
        return images.restore(ids, n, ch, reused, next, [&](const Image& image, Tier, int len, size_t) {
            return apply(image, len);
        }, transfer, attempted) != Tier::miss;
    }
    bool save_prefix(const int32_t* ids, int n, int first, bool boundary) {
        saved_pos = n;
        return images.save(ids, n, first, boundary, history.size() * sizeof(int32_t),
            [&](Image& image, Tier, size_t) {
                if (history.size() != static_cast<size_t>(n) ||
                    !std::equal(history.begin(), history.end(), ids)) return false;
                image = history;
                return true;
            }, transfer) != Tier::miss;
    }
    bool restore_prefix(const int32_t* ids, int n, const Image& image) {
        if (image.size() != static_cast<size_t>(n) || !std::equal(image.begin(), image.end(), ids)) return false;
        history = image;
        cur_pos = n;
        ++restored;
        return true;
    }
    bool restore_prefix_exact(const int32_t* ids, int n, int& first) {
        int reused = 0;
        return snapshot_restore(ids, n, 0, reused, first, [&](const Image& image, int count) {
            return restore_prefix(ids, count, image);
        }, nullptr);
    }
    void start_greedy(int) { round_idx = 0; }
    void reset_suffix(const int32_t *, int) {}

    int pos() const { return cur_pos; }
    int vocab() const { return padded_vocab; }
    bool has_df2() const { return df2_enabled; }

    static int next_tok(int tok, int mod = 16) {
        return (tok * 5 + 3) % mod;
    }

    // Build a peaked but non-degenerate logits row so argmax == next_tok(tok)
    // and positive-temperature sampling draws diverse tokens inside [0, active_vocab).
    void fill_logits(int tok, std::vector<float> & out, int & argmax) const {
        argmax = next_tok(tok, active_vocab);
        out.assign(static_cast<size_t>(padded_vocab), -20.0f);
        for (int v = 0; v < active_vocab; ++v) {
            const int dist = (v - argmax + active_vocab) % active_vocab;
            if (dist == 0) out[static_cast<size_t>(v)] = 4.0f;
            else if (dist == 1) out[static_cast<size_t>(v)] = 3.5f;
            else if (dist == 2) out[static_cast<size_t>(v)] = 3.0f;
            else if (dist == 3) out[static_cast<size_t>(v)] = 2.5f;
            else out[static_cast<size_t>(v)] = -4.0f;
        }
        // Padded rows >= active_vocab have huge sentinel logits if not truncated
        for (int v = active_vocab; v < padded_vocab; ++v)
            out[static_cast<size_t>(v)] = -10.0f;
    }

    void reset() {
        resets += 1;
        cur_pos = 0;
        history.clear();
        round_idx = 0;
    }

    void after_prefill_reply() {}

    bool prefill(const int32_t * ids, int S, std::vector<float> * logits, int & out_tok, std::string &) {
        processed += S;
        history.insert(history.end(), ids, ids + S);
        cur_pos += S;
        if (logits) fill_logits(ids[S - 1], *logits, out_tok);
        else out_tok = next_tok(ids[S - 1], active_vocab);
        return true;
    }

    bool decode_plain(const int32_t * ids, int S,
                      std::vector<float> * logits, int & out_tok, std::string &) {
        history.insert(history.end(), ids, ids + S);
        cur_pos += S;
        if (logits) fill_logits(ids[S - 1], *logits, out_tok);
        else out_tok = next_tok(ids[S - 1], active_vocab);
        return true;
    }

    bool step_sampled(int anchor, int k, const LsQ4Sampling & params, int * out, int & n, int & offered,
                      int & rows, uint32_t &, uint32_t &, std::string &) {
        std::mt19937_64 rng(params.seed);
        std::vector<float> logits;
        std::vector<uint16_t> bits(params.vocab);
        ls_q4::Distribution target;
        offered = k;
        rows = k + 1;
        int proposals[7];
        for (int j = 0; j < k; ++j)
            proposals[j] = next_tok(j ? proposals[j - 1] : anchor, active_vocab);
        n = ls_q4::sample_rows(proposals, k, out, rng, target, [&](int j) {
            int argmax;
            fill_logits(j ? proposals[j - 1] : anchor, logits, argmax);
            ls_q4_f16_row(logits.data(), bits.data(), params.vocab);
            return ls_q4::distribution(bits.data(), params, target);
        });
        cur_pos += n;
        return n > 0;
    }

    bool step_managed(int32_t anchor, int K, int * out_toks, int & out_n, int & out_off,
                      int & out_rows, uint32_t & draft_us, uint32_t & verify_us, std::string &) {
        const int k = std::max(0, std::min(K, 7));
        const int miss = (round_idx % 3 == 1);
        const int acc = (df2_enabled && k > 0) ? (miss ? std::min(1, k) : k) : 0;
        int cur = anchor;
        out_n = acc + 1;
        for (int i = 0; i < out_n; ++i) {
            cur = next_tok(cur, active_vocab);
            out_toks[i] = cur;
        }
        history.insert(history.end(), out_toks, out_toks + out_n);
        cur_pos += out_n;
        out_off = df2_enabled ? k : 0;
        out_rows = out_off + 1;
        draft_us = 10;
        verify_us = 50;
        round_idx += 1;
        return true;
    }
};

struct Pipe {
    std::string sess;
    lsp1_channel * w_in = nullptr;
    lsp1_channel * r_in = nullptr;
    lsp1_channel * w_out = nullptr;
    lsp1_channel * r_out = nullptr;

    explicit Pipe(const char * tag) {
        sess = std::string("tq4-") + tag + "-" +
               std::to_string(static_cast<long long>(
                   std::chrono::steady_clock::now().time_since_epoch().count()));
        char p[LSP1_PATH_MAX];
        lsp1_channel_path(p, sess.c_str(), "in");
        lsp1_channel * c_in = lsp1_channel_create(p, "in", 1u << 16, LSP1_DTYPE_U32, 3);
        lsp1_channel_path(p, sess.c_str(), "out");
        lsp1_channel * c_out = lsp1_channel_create(p, "out", 1u << 16, LSP1_DTYPE_U32, 3);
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

static bool recv_rec(lsp1_channel * ch, std::vector<uint8_t> & dst,
                     uint32_t shape[3], uint32_t * flags) {
    dst.resize(lsp1_channel_capacity(ch));
    return lsp1_consume(ch, dst.data(), dst.size(), shape, flags, 5.0) == 1;
}

static void t_managed_and_send_logits() {
    Pipe pipe("ml");
    FakeQ4Engine eng;
    PieceTable pt;
    pt.loaded = true;
    pt.pieces.resize(24);  // unpadded tokenizer vocab (24) < padded lm_head (32)
    for (size_t i = 0; i < pt.pieces.size(); ++i)
        pt.pieces[i] = std::string(1, static_cast<char>('a' + (i % 24)));
    std::vector<int32_t> eogs = { 19, 21 };

    std::string died;
    LsStrataQ4Stats st{};
    std::thread th([&] {
        try {
            st = ls_strata_q4_serve(eng, pipe.r_in, pipe.w_out, pt, eogs);
        } catch (const LsQ4Refusal & r) {
            died = r.msg;
        }
    });

    // 1. Greedy managed request with inline pieces
    const uint32_t prompt[3] = { 5, 6, 7 };
    uint32_t psh[3] = { 1, 3, 0 };
    CHECK(lsp1_produce(pipe.w_in, prompt, sizeof(prompt), psh, LSP1_WANT_PIECES, false) > 0, "prefill produce");
    std::vector<uint8_t> got;
    uint32_t rs[3] = {}, rf = 0;
    CHECK(recv_rec(pipe.r_out, got, rs, &rf), "prefill reply");
    CHECK((rf & LSP1_HAS_PIECES) != 0, "prefill inline piece flag");
    const uint32_t first_tok = *reinterpret_cast<const uint32_t *>(got.data());
    CHECK(first_tok == static_cast<uint32_t>(FakeQ4Engine::next_tok(7)), "first tok %u", first_tok);

    const uint32_t mreq[2] = { first_tok, 3 };
    uint32_t msh[3] = { 1, 2, 0 };
    CHECK(lsp1_produce(pipe.w_in, mreq, sizeof(mreq), msh, LSP1_MANAGED | LSP1_WANT_PIECES, false) > 0, "managed produce");
    CHECK(recv_rec(pipe.r_out, got, rs, &rf), "managed tokens reply");
    CHECK((rf & LSP1_MANAGED_DONE) != 0 && (rf & LSP1_HAS_PIECES) != 0, "managed flags 0x%x", rf);
    CHECK(rs[1] == 4, "managed emit %u", rs[1]);
    CHECK(recv_rec(pipe.r_out, got, rs, &rf), "managed stats reply");
    CHECK(rs[1] == LSP1_MANAGED_STATS, "stats len %u", rs[1]);

    // 2. RESET -> sampled request (SEND_LOGITS on prefill and decode step)
    const uint32_t rst = UINT32_MAX;
    uint32_t csh[3] = { 1, 1, 0 };
    CHECK(lsp1_produce(pipe.w_in, &rst, 4, csh, LSP1_COMMIT | LSP1_RESET, false) > 0, "reset produce");

    CHECK(lsp1_produce(pipe.w_in, prompt, sizeof(prompt), psh, LSP1_SEND_LOGITS, false) > 0, "sampled prefill");
    CHECK(recv_rec(pipe.r_out, got, rs, &rf), "sampled prefill argmax");
    CHECK((rf & LSP1_SEND_LOGITS) != 0 && (rf & LSP1_HAS_PIECES) == 0, "sampled argmax flags 0x%x", rf);
    CHECK(rs[0] == 1 && rs[1] == 1 && rs[2] == 1, "sampled argmax shape [%u,%u,%u]", rs[0], rs[1], rs[2]);
    const uint32_t am0 = *reinterpret_cast<const uint32_t *>(got.data());
    CHECK(am0 == first_tok, "sampled argmax %u != %u", am0, first_tok);

    CHECK(recv_rec(pipe.r_out, got, rs, &rf), "sampled prefill logits");
    CHECK(rs[0] == 1 && rs[1] == 1 && rs[2] == 24, "logits shape [%u,%u,%u] expected [1,1,24]", rs[0], rs[1], rs[2]);
    const uint16_t * lg = reinterpret_cast<const uint16_t *>(got.data());
    CHECK(lg[am0] == ls_q4_f32_to_f16(4.0f), "logits[argmax]=0x%04x != 0x%04x", lg[am0], ls_q4_f32_to_f16(4.0f));
    const uint32_t alt = (am0 + 1) % 16;
    CHECK(lg[alt] == ls_q4_f32_to_f16(3.5f), "logits[alt]=0x%04x != 0x%04x", lg[alt], ls_q4_f32_to_f16(3.5f));

    // Single-token sampled decode step choosing non-argmax `alt`
    uint32_t dsh[3] = { 1, 1, 0 };
    CHECK(lsp1_produce(pipe.w_in, &alt, 4, dsh, LSP1_SEND_LOGITS, false) > 0, "sampled step");
    CHECK(recv_rec(pipe.r_out, got, rs, &rf), "sampled step argmax");
    CHECK((rf & LSP1_SEND_LOGITS) != 0, "sampled step flags 0x%x", rf);
    const uint32_t am1 = *reinterpret_cast<const uint32_t *>(got.data());
    CHECK(am1 == static_cast<uint32_t>(FakeQ4Engine::next_tok(static_cast<int>(alt))), "step argmax %u", am1);
    CHECK(recv_rec(pipe.r_out, got, rs, &rf), "sampled step logits");
    CHECK(rs[0] == 1 && rs[1] == 1 && rs[2] == 24, "step logits shape [%u,%u,%u]", rs[0], rs[1], rs[2]);

    // 3. RESET -> back to greedy managed request cleanly (and no double reset!)
    CHECK(lsp1_produce(pipe.w_in, &rst, 4, csh, LSP1_COMMIT | LSP1_RESET, false) > 0, "reset2 produce");
    CHECK(lsp1_produce(pipe.w_in, prompt, sizeof(prompt), psh, 0, false) > 0, "greedy2 prefill");
    CHECK(recv_rec(pipe.r_out, got, rs, &rf), "greedy2 prefill reply");
    const uint32_t mreq2[2] = { *reinterpret_cast<const uint32_t *>(got.data()), 2 };
    CHECK(lsp1_produce(pipe.w_in, mreq2, sizeof(mreq2), msh, LSP1_MANAGED, true) > 0, "greedy2 managed end");
    CHECK(recv_rec(pipe.r_out, got, rs, &rf), "greedy2 managed tokens");
    CHECK(recv_rec(pipe.r_out, got, rs, &rf), "greedy2 managed stats");

    th.join();
    CHECK(died.empty(), "worker died: %s", died.c_str());
    CHECK(st.total_reqs == 3 && st.total_rounds == 2, "reqs=%llu rounds=%llu",
          (unsigned long long) st.total_reqs, (unsigned long long) st.total_rounds);
    // Cached prompt replay avoids the second cold engine reset.
    CHECK(eng.resets == 1, "expected one cold reset, got %d", eng.resets);
}

static void t_prefix() {
    Pipe pipe("prefix");
    FakeQ4Engine eng;
    PieceTable pt;
    std::thread worker([&] { ls_strata_q4_serve(eng, pipe.r_in, pipe.w_out, pt, {}); });
    std::vector<uint8_t> got;
    auto send = [&](std::vector<uint32_t> ids, uint32_t flags, bool end = false) -> uint32_t {
        uint32_t shape[3] = {1, static_cast<uint32_t>(ids.size()), 0}, rf = 0;
        CHECK(lsp1_produce(pipe.w_in, ids.data(), 4 * ids.size(), shape, flags, end), "send");
        if (flags & LSP1_COMMIT) return 0;
        CHECK(recv_rec(pipe.r_out, got, shape, &rf), "receive");
        uint32_t reply = *reinterpret_cast<uint32_t *>(got.data());
        if (flags & LSP1_MANAGED) CHECK(recv_rec(pipe.r_out, got, shape, &rf), "stats");
        return reply;
    };
    auto reset = [&] { send({UINT32_MAX}, LSP1_COMMIT | LSP1_RESET); };
    const auto first = send({1,2,3,4,5}, 0);
    send({first, 3}, LSP1_MANAGED);
    reset();
    CHECK(send({1,2,3,4,5}, 0) == first, "repeat after speculative decode");
    reset();
    CHECK(send({1,2,3,4,6,7}, 0) == 6, "branch from aligned prefix");
    reset();
    send({1,9,3,4}, 0);
    CHECK(send({0}, LSP1_ROOT_SNAP) == 0, "snapshot");
    const auto branch = send({8,9,10}, 0);
    send({branch, 2}, LSP1_MANAGED);
    CHECK(send({0}, LSP1_ROOT_RESTORE) == 0, "restore after decode");
    CHECK(reinterpret_cast<uint32_t *>(got.data())[1] == 4, "root position");
    CHECK(send({8,9,10}, 0) == branch, "repeat branch");
    CHECK(send({0}, LSP1_ROOT_DROP) == 0, "drop");
    CHECK(send({0}, LSP1_ROOT_RESTORE, true) == 1, "no image after drop");
    worker.join();
    CHECK(eng.processed == 5 + 1 + 2 + 4 + 3 + 3, "prefilled %d tokens", eng.processed.load());
    CHECK(eng.restored == 3 && eng.resets == 1, "restores=%d resets=%d", eng.restored, eng.resets);
}

static void t_refusals() {
    // LSP1_VERIFY must fail explicitly rather than silently emitting a 1-row argmax
    {
        Pipe pipe("ver");
        FakeQ4Engine eng;
        PieceTable pt;
        std::string died;
        std::thread th([&] {
            try { ls_strata_q4_serve(eng, pipe.r_in, pipe.w_out, pt, {}); }
            catch (const LsQ4Refusal & r) { died = r.msg; }
        });
        uint32_t ids[2] = { 1, 2 };
        uint32_t sh[3] = { 1, 2, 0 };
        lsp1_produce(pipe.w_in, ids, sizeof(ids), sh, LSP1_VERIFY, false);
        th.join();
        CHECK(died.find("LSP1_VERIFY unsupported") != std::string::npos, "verify refusal: %s", died.c_str());
    }
    // LSP1_MANAGED | LSP1_SEND_LOGITS must fail explicitly
    {
        Pipe pipe("mlg");
        FakeQ4Engine eng;
        PieceTable pt;
        std::string died;
        std::thread th([&] {
            try { ls_strata_q4_serve(eng, pipe.r_in, pipe.w_out, pt, {}); }
            catch (const LsQ4Refusal & r) { died = r.msg; }
        });
        uint32_t req[2] = { 1, 3 };
        uint32_t sh[3] = { 1, 2, 0 };
        lsp1_produce(pipe.w_in, req, sizeof(req), sh, LSP1_MANAGED | LSP1_SEND_LOGITS, false);
        th.join();
        CHECK(died.find("does not support SEND_LOGITS") != std::string::npos, "managed+logits refusal: %s", died.c_str());
    }
    // A positive COMMIT trim asks for a mid-sequence KV rewind the engine
    // cannot honor (managed rounds commit in-round). It must refuse loudly:
    // silently dropping it was the managed-vs-plain divergence behind the
    // 1.0 launch blocker — door output rewound, worker KV stayed committed.
    {
        Pipe pipe("trim");
        FakeQ4Engine eng;
        PieceTable pt;
        std::string died;
        std::thread th([&] {
            try { ls_strata_q4_serve(eng, pipe.r_in, pipe.w_out, pt, {}); }
            catch (const LsQ4Refusal & r) { died = r.msg; }
        });
        uint32_t trim[1] = { 3 };
        uint32_t csh[3] = { 1, 1, 0 };
        lsp1_produce(pipe.w_in, trim, sizeof(trim), csh, LSP1_COMMIT, true);
        th.join();
        CHECK(died.find("cannot rewind committed KV") != std::string::npos, "commit trim refusal: %s", died.c_str());
    }
}

static int serve_mode(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: test_strata_q4_worker --serve SESSION IN OUT EOG [TOKENIZER.json]\n");
        return 2;
    }
    const char * sess = argv[2];
    const char * cin = argv[3];
    const char * cout = argv[4];
    const int32_t eog = std::atoi(argv[5]);
    PieceTable pt;
    if (argc >= 7 && argv[6][0]) {
        if (!pt.load_tokenizer_json(argv[6])) {
            fprintf(stderr, "failed to load tokenizer %s\n", argv[6]);
            return 2;
        }
    }
    char pin[LSP1_PATH_MAX], pout[LSP1_PATH_MAX];
    lsp1_channel_path(pin, sess, cin);
    lsp1_channel_path(pout, sess, cout);
    lsp1_channel * in = lsp1_channel_open(pin, false, 30.0);
    lsp1_channel * out = lsp1_channel_open(pout, false, 30.0);
    if (!in || !out) {
        fprintf(stderr, "cannot open lsp1 channels\n");
        return 1;
    }
    FakeQ4Engine eng;
    std::vector<int32_t> eogs;
    if (eog >= 0) eogs.push_back(eog);
    try {
        ls_strata_q4_serve(eng, in, out, pt, eogs);
    } catch (const LsQ4Refusal & r) {
        fprintf(stderr, "serve refusal: %s\n", r.what());
        lsp1_channel_close(in);
        lsp1_channel_close(out);
        return 1;
    }
    lsp1_channel_close(in);
    lsp1_channel_close(out);
    return 0;
}

// IEEE-754 fp32 -> fp16 wire bits for SEND_LOGITS. Expected values are
// literals, not outputs of the helper under test.
static void t_f16_wire_bits() {
    CHECK(ls_q4_f32_to_f16(0.0f) == 0x0000u, "f16(+0) %04x", ls_q4_f32_to_f16(0.0f));
    CHECK(ls_q4_f32_to_f16(-0.0f) == 0x8000u, "f16(-0) %04x", ls_q4_f32_to_f16(-0.0f));
    CHECK(ls_q4_f32_to_f16(1.0f) == 0x3c00u, "f16(1) %04x", ls_q4_f32_to_f16(1.0f));
    CHECK(ls_q4_f32_to_f16(-2.5f) == 0xc100u, "f16(-2.5) %04x", ls_q4_f32_to_f16(-2.5f));
    CHECK(ls_q4_f32_to_f16(0x1p-14f) == 0x0400u, "f16(2^-14) %04x", ls_q4_f32_to_f16(0x1p-14f));
    CHECK(ls_q4_f32_to_f16(0x1p-15f) == 0x0200u, "f16(2^-15) %04x", ls_q4_f32_to_f16(0x1p-15f));
    CHECK(ls_q4_f32_to_f16(0x1p-24f) == 0x0001u, "f16(2^-24) %04x", ls_q4_f32_to_f16(0x1p-24f));
    CHECK(ls_q4_f32_to_f16(0x1p-25f) == 0x0000u, "f16(2^-25) %04x", ls_q4_f32_to_f16(0x1p-25f));
    CHECK(ls_q4_f32_to_f16(65504.0f) == 0x7bffu, "f16(65504) %04x", ls_q4_f32_to_f16(65504.0f));
    CHECK(ls_q4_f32_to_f16(65520.0f) == 0x7c00u, "f16(65520) %04x", ls_q4_f32_to_f16(65520.0f));
    CHECK(ls_q4_f32_to_f16(65536.0f) == 0x7c00u, "f16(65536) %04x", ls_q4_f32_to_f16(65536.0f));
    CHECK(ls_q4_f32_to_f16(-65520.0f) == 0xfc00u, "f16(-65520) %04x", ls_q4_f32_to_f16(-65520.0f));
    CHECK(ls_q4_f32_to_f16(std::numeric_limits<float>::infinity()) == 0x7c00u,
          "f16(+inf) %04x", ls_q4_f32_to_f16(std::numeric_limits<float>::infinity()));
    CHECK(ls_q4_f32_to_f16(-std::numeric_limits<float>::infinity()) == 0xfc00u,
          "f16(-inf) %04x", ls_q4_f32_to_f16(-std::numeric_limits<float>::infinity()));
    CHECK(ls_q4_f32_to_f16(std::numeric_limits<float>::quiet_NaN()) == 0x7e00u,
          "f16(NaN) %04x", ls_q4_f32_to_f16(std::numeric_limits<float>::quiet_NaN()));
}

static void t_f16_underflow() {
    // Full blocks keep every case out of the scalar tail on AVX2 hosts.
    auto check = [](const uint32_t (&bits)[8], const uint16_t (&expected)[8]) {
        float src[8];
        uint16_t dst[8];
        std::memcpy(src, bits, sizeof(src));
        ls_q4_f16_row(src, dst, 8);
        for (size_t i = 0; i < 8; ++i) {
            const auto scalar = ls_q4_f32_to_f16(src[i]);
            CHECK(dst[i] == expected[i] && scalar == expected[i],
                  "f32=%08x row=%04x scalar=%04x expected=%04x", bits[i], dst[i], scalar, expected[i]);
        }
    };

    // Reported inputs, the tie at 2^-25 and its neighbors, carry to min normal, Inf and NaN.
    check({0x03000001u, 0xa6cecc1bu, 0x32ffffffu, 0x33000000u,
           0x33000001u, 0x387fe000u, 0xff800000u, 0x7f800001u},
          {0x0000, 0x8000, 0x0000, 0x0000, 0x0001, 0x0400, 0xfc00, 0x7e00});

    // Exponents 0..94 would require shifts >= 32; 95..101 also round to signed zero.
    for (uint32_t exp = 0; exp <= 101; ++exp) {
        const uint32_t p = exp << 23, n = p | 0x80000000u;
        check({p, p | 1u, p | 0x400000u, p | 0x7fffffu,
               n, n | 1u, n | 0x400000u, n | 0x7fffffu},
              {0, 0, 0, 0, 0x8000, 0x8000, 0x8000, 0x8000});
    }
}

static void t_f16_rows() {
    std::vector<float> logits;
    auto add = [&](uint32_t bits) {
        logits.emplace_back();
        std::memcpy(&logits.back(), &bits, sizeof(bits));
    };
    for (const uint32_t sign : {0u, 0x80000000u})
        for (uint32_t exp = 0; exp < 256; ++exp)
            for (const uint32_t mant : {0u, 1u, 0xfffu, 0x1000u, 0x1001u, 0x3000u,
                                        0x3fffffu, 0x400000u, 0x400001u, 0x7fffffu})
                add(sign | (exp << 23) | mant);
    uint32_t bits = 0x4358769a;
    for (int i = 0; i < 32768; ++i) {
        bits ^= bits << 13;
        bits ^= bits >> 17;
        bits ^= bits << 5;
        add(bits);
    }

    auto compare = [&](size_t n, size_t offset) {
        constexpr uint16_t sentinel = 0xa55a;
        std::vector<uint16_t> out(n + 2, sentinel);
        ls_q4_f16_row(logits.data() + offset, out.data() + 1, n);
        CHECK(out.front() == sentinel && out.back() == sentinel, "conversion wrote beyond %zu logits", n);
        for (size_t i = 0; i < n; ++i) {
            const auto expected = ls_q4_f32_to_f16(logits[i + offset]);
            CHECK(out[i + 1] == expected, "row length=%zu lane=%zu got %04x expected %04x",
                  n, i, out[i + 1], expected);
        }
    };
    for (size_t n = 0; n <= 17; ++n) compare(n, 1);
    compare(logits.size(), 0);
    compare(logits.size() - 1, 1);
}

static void t_stop_interrupts_output_wait_without_ack() {
    Pipe pipe("stop-output");
    FakeQ4Engine eng;
    PieceTable pt;
    std::vector<int32_t> eogs = { 19, 21 };
    const uint32_t occupied = 99, shape[3] = { 1, 1, 1 };
    CHECK(lsp1_produce(pipe.w_out, &occupied, sizeof(occupied), shape, 0, false) > 0,
          "occupy output slot");
    const uint32_t prompt = 7, in_shape[3] = { 1, 1, 0 };
    CHECK(lsp1_produce(pipe.w_in, &prompt, sizeof(prompt), in_shape, 0, false) > 0,
          "queue prompt");
    std::atomic_bool stop{false};
    LsStrataQ4Stats st{};
    std::thread th([&] { st = ls_strata_q4_serve(eng, pipe.r_in, pipe.w_out, pt, eogs, &stop); });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (eng.processed == 0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    CHECK(eng.processed == 1, "prompt dispatched before output wait");
    const auto t0 = std::chrono::steady_clock::now();
    stop = 1;
    th.join();
    CHECK(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 2.0,
          "stop did not interrupt missing output ack");
}

static void t_pending_input_not_dispatched_on_stop() {
    Pipe pipe("stop-queued");
    FakeQ4Engine eng;
    PieceTable pt;
    std::vector<int32_t> eogs = { 19, 21 };
    const uint32_t prompt = 7, shape[3] = { 1, 1, 0 };
    CHECK(lsp1_produce(pipe.w_in, &prompt, sizeof(prompt), shape, 0, false) > 0,
          "queue prompt before stop");
    std::atomic_bool stop{true};
    LsStrataQ4Stats st{};
    st = ls_strata_q4_serve(eng, pipe.r_in, pipe.w_out, pt, eogs, &stop);
    CHECK(eng.processed == 0 && st.total_reqs == 0, "queued prompt dispatched after stop");
}

static void t_stop_flag_unwinds_the_idle_loop() {
    // A SIGTERM order must unwind the idle serve loop between 1 s poll ticks —
    // the old code parked in one 3600 s lsp1_consume and hung until a frame.
    Pipe pipe("stop");
    FakeQ4Engine eng;
    PieceTable pt;
    pt.loaded = true;
    std::vector<int32_t> eogs = { 19, 21 };
    std::atomic_bool stop{false};
    LsStrataQ4Stats st{};
    std::thread th([&] { st = ls_strata_q4_serve(eng, pipe.r_in, pipe.w_out, pt, eogs, &stop); });
    std::this_thread::sleep_for(std::chrono::milliseconds(1300));
    const auto t0 = std::chrono::steady_clock::now();
    stop = 1;
    th.join();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    CHECK(s < 2.0, "stop unwind took %.2fs", s);
    CHECK(st.total_reqs == 0, "no frames consumed on stop");
}

// Deterministic stateful multi-slot Q4Lite engine model for offline CI testing
// of ls_q4_slots.h (per-slot KV/GDN state + batched decode + cross-slot fault
// injection). Every slot owns an independent KV state vector, position, and
// rolling PLE context; each decode step computes the next token as a function
// of (current token, slot position, and full slot KV state).
struct FakeMultiSlotEngine {
    struct SlotState {
        int pos = 0;
        uint64_t kv_hash = 0;
        int32_t ple_ctx[2] = {0, 0};
        std::vector<int32_t> kv_tokens;
        int resets = 0;
    };

    int n_slots = 1;
    int cur_slot = 0;
    int padded_vocab = 32;
    int active_vocab = 16;
    double last_step_ms_ = 0.25;
    std::vector<SlotState> st;
    int single_steps = 0;
    int batch_steps = 0;
    std::vector<int> last_batch_widths;

    explicit FakeMultiSlotEngine(int slots_in = 1)
        : n_slots(std::max(1, slots_in)), st(static_cast<size_t>(std::max(1, slots_in))) {}

    int slots() const { return n_slots; }
    int slot() const { return cur_slot; }
    int slot_pos(int k) const {
        return (k >= 0 && k < n_slots) ? st[static_cast<size_t>(k)].pos : 0;
    }
    size_t state_bytes() const {
        return static_cast<size_t>(n_slots) * 1024u * 1024u;
    }
    double step_ms() const { return last_step_ms_; }
    LsQ4GpuMem gpu_mem() const {
        LsQ4GpuMem m;
        m.valid = true;
        m.total_bytes = 128ull * 1024ull * 1024ull * 1024ull;
        const uint64_t base_bytes = 18ull * 1024ull * 1024ull * 1024ull;
        const uint64_t slot_kv_bytes = static_cast<uint64_t>(n_slots) * 512ull * 1024ull * 1024ull;
        size_t kv_toks = 0;
        for (const SlotState & s : st) kv_toks += s.kv_tokens.size();
        const uint64_t live_kv_bytes = static_cast<uint64_t>(kv_toks) * 65536ull;
        m.used_bytes = base_bytes + slot_kv_bytes + live_kv_bytes;
        m.free_bytes = m.total_bytes > m.used_bytes ? (m.total_bytes - m.used_bytes) : 0;
        m.integrated = true;
        return m;
    }
    bool select_slot(int k) {
        if (k < 0 || k >= n_slots) return false;
        cur_slot = k;
        return true;
    }
    void reset() {
        SlotState & s = st[static_cast<size_t>(cur_slot)];
        s.pos = 0;
        s.kv_hash = 0;
        s.ple_ctx[0] = 0;
        s.ple_ctx[1] = 0;
        s.kv_tokens.clear();
        s.resets += 1;
    }

    static int32_t step_token(const SlotState & s, int32_t tok) {
        uint64_t h = static_cast<uint64_t>(s.kv_hash);
        const uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(tok)) + 1u;
        h = (h * 11400714819323198485ull) ^ (x * 0x9e3779b97f4a7c15ull);
        const uint64_t pos_mix = static_cast<uint64_t>(s.pos + 1) * 0xbf58476d1ce4e5b9ull;
        h ^= (h >> 27) ^ pos_mix;
        h *= 0x94d049bb133111ebull;
        h ^= (h >> 31);
        return static_cast<int32_t>((h + static_cast<uint64_t>(tok) * 7u +
                                     static_cast<uint64_t>(s.ple_ctx[1]) * 3u) %
                                    static_cast<uint64_t>(s.pos >= 0 ? 16 : 16));
    }

    void ingest(SlotState & s, const int32_t * ids, int n) {
        for (int i = 0; i < n; ++i) {
            s.kv_tokens.push_back(ids[i]);
            s.kv_hash = (s.kv_hash * 1315423911ull) ^
                        (static_cast<uint64_t>(static_cast<uint32_t>(ids[i])) + 17u) ^
                        (static_cast<uint64_t>(s.pos + i + 1) << 7);
        }
        s.pos += n;
    }

    bool forward(const int32_t * ids, int N, int n_logits, std::vector<float> * logits,
                 std::string & err, int * argmax_out) {
        if (!ids || N <= 0 || n_logits < 0 || n_logits > N) { err = "invalid forward args"; return false; }
        ++single_steps;
        SlotState & s = st[static_cast<size_t>(cur_slot)];
        if (logits) logits->resize(static_cast<size_t>(n_logits) * padded_vocab);
        int last_am = 0;
        for (int i = 0; i < N; ++i) {
            ingest(s, ids + i, 1);
            const int32_t am = step_token(s, ids[i]);
            s.ple_ctx[0] = s.ple_ctx[1];
            s.ple_ctx[1] = ids[i];
            last_am = am;
            const int row_idx = i - (N - n_logits);
            if (row_idx >= 0 && row_idx < n_logits) {
                if (argmax_out) argmax_out[row_idx] = am;
                if (logits) {
                    float * row = logits->data() + static_cast<size_t>(row_idx) * padded_vocab;
                    std::fill(row, row + padded_vocab, -4.0f);
                    row[static_cast<size_t>(am)] = 4.0f;
                }
            }
        }
        (void)last_am;
        last_step_ms_ = (N > 1) ? 0.5 : 0.25;
        return true;
    }

    bool forward_batch(const int * slots_arr, const int * ids, int B,
                       std::vector<float> * logits, std::string & err, int * argmax_out) {
        if (n_slots < 2) { err = "forward_batch requires slots > 1"; return false; }
        if (!slots_arr || !ids || B < 1 || B > n_slots) { err = "invalid B"; return false; }
        for (int i = 0; i < B; ++i) {
            if (slots_arr[i] < 0 || slots_arr[i] >= n_slots) { err = "slot out of range"; return false; }
            for (int j = 0; j < i; ++j) if (slots_arr[i] == slots_arr[j]) { err = "duplicate slot"; return false; }
        }
        ++batch_steps;
        last_batch_widths.push_back(B);
        if (logits) logits->resize(static_cast<size_t>(B) * padded_vocab);
        for (int r = 0; r < B; ++r) {
            const int k = slots_arr[r];
            SlotState & s = st[static_cast<size_t>(k)];
            const int32_t tok = ids[r];
            ingest(s, &tok, 1);
            const int32_t am = step_token(s, tok);
            s.ple_ctx[0] = s.ple_ctx[1];
            s.ple_ctx[1] = tok;
            if (argmax_out) argmax_out[r] = am;
            if (logits) {
                float * row = logits->data() + static_cast<size_t>(r) * padded_vocab;
                std::fill(row, row + padded_vocab, -4.0f);
                row[static_cast<size_t>(am)] = 4.0f;
            }
        }
        last_step_ms_ = 0.30 + 0.02 * static_cast<double>(B);
        return true;
    }
};

static std::vector<std::vector<int32_t>> make_varied_prompts() {
    // 8 distinct prompts of different lengths (6, 19, 37, 51, 74, 93, 118, 145)
    const int lens[8] = {6, 19, 37, 51, 74, 93, 118, 145};
    std::vector<std::vector<int32_t>> prompts;
    prompts.reserve(8);
    for (int p = 0; p < 8; ++p) {
        std::vector<int32_t> row;
        row.reserve(static_cast<size_t>(lens[p]));
        for (int i = 0; i < lens[p]; ++i) {
            row.push_back(static_cast<int32_t>((p * 37 + i * 13 + 5) % 1000 + 1));
        }
        prompts.push_back(std::move(row));
    }
    return prompts;
}

static void t_slots_helpers_and_multi_slot_parity() {
    // 1. Option parsing and config helpers
    {
        int s = 0;
        CHECK(ls_q4_parse_slots("1", s) && s == 1, "parse slots=1");
        CHECK(ls_q4_parse_slots("8", s) && s == 8, "parse slots=8");
        CHECK(ls_q4_parse_slots("64", s) && s == 64, "parse slots=64");
        CHECK(!ls_q4_parse_slots("0", s), "reject slots=0");
        CHECK(!ls_q4_parse_slots("-2", s), "reject slots=-2");
        CHECK(!ls_q4_parse_slots("65", s), "reject slots=65");
        CHECK(!ls_q4_parse_slots("abc", s), "reject slots=abc");
        CHECK(!ls_q4_parse_slots("8x", s), "reject slots=8x");

        CHECK(ls_q4_effective_max_ctx(-1, 1, LS_Q4_KV_FP16) == 262144, "default max_ctx slots=1");
        CHECK(ls_q4_effective_max_ctx(-1, 8, LS_Q4_KV_FP16) == 16384, "default max_ctx slots=8 fp16");
        CHECK(ls_q4_effective_max_ctx(-1, 8, LS_Q4_KV_INT8) == 262144, "default max_ctx slots=8 int8");
        CHECK(ls_q4_effective_max_ctx(8192, 8, LS_Q4_KV_FP16) == 8192, "explicit max_ctx preserved");
        CHECK(ls_q4_effective_logits_rows(16, 1) == 16, "logits_rows slots=1 unchanged");
        CHECK(ls_q4_effective_logits_rows(16, 8) == 16, "logits_rows slots=8");
        CHECK(ls_q4_effective_logits_rows(8, 32) == 32, "logits_rows slots=32 raised");
        CHECK(ls_q4_kv_multi_slot_pool_bytes(10, 2, 256, 16384, 8, LS_Q4_KV_FP16) ==
              8u * ls_q4_kv_pool_bytes(10, 2, 256, 16384, LS_Q4_KV_FP16),
              "multi-slot kv bytes scales by slots");

        LsQ4SlotFault f = LsQ4SlotFault::None;
        CHECK(ls_q4_parse_slot_fault("none", f) && f == LsQ4SlotFault::None, "fault none");
        CHECK(ls_q4_parse_slot_fault("swap-slots", f) && f == LsQ4SlotFault::SwapKvSlots, "fault swap");
        CHECK(ls_q4_parse_slot_fault("alias-slot0", f) && f == LsQ4SlotFault::AliasKvSlots, "fault alias");
        CHECK(ls_q4_parse_slot_fault("corrupt-neighbor-pos", f) && f == LsQ4SlotFault::CorruptNeighborPos, "fault pos");
        CHECK(!ls_q4_parse_slot_fault("bogus", f), "reject bogus fault");

        // Consistent GPU memory delta vs model-resident fallback accounting
        LsQ4GpuMem sample;
        sample.valid = true;
        sample.total_bytes = 128ull << 30;
        sample.used_bytes = 54ull << 30;
        sample.free_bytes = 74ull << 30;
        sample.integrated = true;
        const LsQ4GpuMem delta = ls_q4_gpu_mem_delta(sample, 44ull << 30, 20ull << 30);
        CHECK(delta.valid && !delta.estimated && delta.used_bytes == (10ull << 30),
              "cuda-delta accounting uses same-source baseline");
        CHECK(std::strcmp(ls_q4_gpu_mem_source(delta), "cuda-delta") == 0, "cuda-delta source");
        const LsQ4GpuMem est = ls_q4_gpu_mem_delta(sample, 60ull << 30, 20ull << 30);
        CHECK(est.valid && est.estimated && est.used_bytes == (20ull << 30),
              "model-resident fallback marked estimated");
        CHECK(std::strcmp(ls_q4_gpu_mem_source(est), "model-resident-estimate") == 0, "estimate source");
    }

    // 2. slots=1 path stays unchanged (single-slot prefill + decode_plain, zero forward_batch calls)
    {
        const auto prompts = make_varied_prompts();
        FakeMultiSlotEngine eng1(1);
        const int rc = ls_q4_run_slots_parity_selftest(eng1, prompts, 32, LS_Q4_KV_FP16);
        CHECK(rc == 0, "slots=1 parity rc=%d", rc);
        CHECK(eng1.batch_steps == 0 && eng1.single_steps > 0,
              "slots=1 uses single-slot path only (batch=%d single=%d)",
              eng1.batch_steps, eng1.single_steps);
    }

    // 3. slots=8 with varied-length prompts (1, 2, 4, 8 tested): 100% greedy token parity
    //    and real batched decode (forward_batch called with B=2, 4, 8)
    {
        const auto prompts = make_varied_prompts();
        FakeMultiSlotEngine eng8(8);
        const std::string report_path = "/tmp/test_strata_q4_slots_parity_clean.json";
        const int rc = ls_q4_run_slots_parity_selftest(eng8, prompts, 32, LS_Q4_KV_FP16,
                                                       LsQ4SlotFault::None, report_path.c_str());
        CHECK(rc == 0, "slots=8 parity rc=%d", rc);
        // B=1 uses single-slot path; B=2, 4, 8 use batched decode -> 3 * 31 = 93 batch_steps
        CHECK(eng8.batch_steps == 3 * 31, "slots=8 batch_steps=%d expected %d",
              eng8.batch_steps, 3 * 31);
        CHECK(!eng8.last_batch_widths.empty() && eng8.last_batch_widths.back() == 8,
              "last batch width=%d expected 8",
              eng8.last_batch_widths.empty() ? -1 : eng8.last_batch_widths.back());
        // Verify report JSON reports pass:true and identical == total == 1+2+4+8 = 15
        std::ifstream rf(report_path);
        std::string body((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
        unlink(report_path.c_str());
        CHECK(body.find("\"identical\":15,\"total\":15,\"pass\":true") != std::string::npos,
              "clean report mismatch: %s", body.c_str());
    }

    // 4. Planted cross-slot KV mix-up #1 (swap-slots): MUST FAIL parity!
    {
        const auto prompts = make_varied_prompts();
        FakeMultiSlotEngine eng8(8);
        const std::string report_path = "/tmp/test_strata_q4_slots_parity_swap.json";
        const int rc = ls_q4_run_slots_parity_selftest(eng8, prompts, 32, LS_Q4_KV_FP16,
                                                       LsQ4SlotFault::SwapKvSlots, report_path.c_str());
        CHECK(rc == 3, "planted swap-slots mix-up MUST fail parity with rc=3, got rc=%d", rc);
        std::ifstream rf(report_path);
        std::string body((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
        unlink(report_path.c_str());
        CHECK(body.find("\"fault\":\"swap-slots\"") != std::string::npos &&
              body.find("\"pass\":false") != std::string::npos,
              "swap-slots report must record pass:false: %s", body.c_str());
    }

    // 5. Planted cross-slot KV mix-up #2 (alias-slot0): MUST FAIL parity!
    {
        const auto prompts = make_varied_prompts();
        FakeMultiSlotEngine eng8(8);
        const std::string report_path = "/tmp/test_strata_q4_slots_parity_alias.json";
        const int rc = ls_q4_run_slots_parity_selftest(eng8, prompts, 32, LS_Q4_KV_FP16,
                                                       LsQ4SlotFault::AliasKvSlots, report_path.c_str());
        CHECK(rc == 3, "planted alias-slot0 mix-up MUST fail parity with rc=3, got rc=%d", rc);
        std::ifstream rf(report_path);
        std::string body((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
        unlink(report_path.c_str());
        CHECK(body.find("\"fault\":\"alias-slot0\"") != std::string::npos &&
              body.find("\"pass\":false") != std::string::npos,
              "alias-slot0 report must record pass:false: %s", body.c_str());
    }

    // 6. Planted position corruption (corrupt-neighbor-pos): MUST FAIL parity!
    {
        const auto prompts = make_varied_prompts();
        FakeMultiSlotEngine eng8(8);
        const int rc = ls_q4_run_slots_parity_selftest(eng8, prompts, 32, LS_Q4_KV_FP16,
                                                       LsQ4SlotFault::CorruptNeighborPos);
        CHECK(rc == 3, "planted corrupt-neighbor-pos MUST fail parity with rc=3, got rc=%d", rc);
    }

    // 7. Matched single-level concurrency gate with lockstep TTFT and GPU GiB probe
    {
        std::vector<int> parsed_c;
        CHECK(ls_q4_parse_concurrencies("1,2,4,8", parsed_c) && parsed_c.size() == 4 &&
              parsed_c[0] == 1 && parsed_c[3] == 8, "parse concurrencies 1,2,4,8");
        CHECK(!ls_q4_parse_concurrencies("1,1,2", parsed_c), "reject duplicate concurrency");
        CHECK(!ls_q4_parse_concurrencies("0,1", parsed_c), "reject zero concurrency");

        const auto prompts = make_varied_prompts();
        for (int c : {1, 2, 4, 8}) {
            FakeMultiSlotEngine eng_c(c);
            const std::string rp = "/tmp/test_strata_q4_gate_c" + std::to_string(c) + ".json";
            LsQ4SelftestOpts opts;
            opts.fault = LsQ4SlotFault::None;
            opts.report_json = rp.c_str();
            opts.active_concurrencies = {c};
            opts.lockstep_ttft = true;
            const int rc = ls_q4_run_slots_parity_selftest_ex(eng_c, prompts, 16, LS_Q4_KV_FP16, opts, nullptr);
            CHECK(rc == 0, "matched gate c=%d rc=%d", c, rc);
            std::ifstream rf(rp);
            std::string body((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
            unlink(rp.c_str());
            CHECK(body.find("\"eo_slots\":" + std::to_string(c)) != std::string::npos, "eo.slots=%d in %s", c, body.c_str());
            CHECK(body.find("\"mode\":\"concurrency-gate\"") != std::string::npos, "mode in %s", body.c_str());
            CHECK(body.find("\"ttft_s\":{") != std::string::npos, "ttft_s in %s", body.c_str());
            CHECK(body.find("\"gpu_gib\":") != std::string::npos && body.find("\"gpu_gib\":null") == std::string::npos,
                  "gpu_gib in %s", body.c_str());
        }
    }
}

static int matched_concurrency_gate_mode(int argc, char ** argv) {
    int gen_tokens = 32;
    int kv_format = LS_Q4_KV_FP16;
    LsQ4SlotFault fault = LsQ4SlotFault::None;
    bool lockstep_ttft = true;
    std::vector<int> levels = {1, 2, 4, 8};
    std::string prompts_path;
    std::string report_path;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * k) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", k);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--concurrency" || a == "--concurrencies") {
            if (!ls_q4_parse_concurrencies(need(a.c_str()), levels)) {
                fprintf(stderr, "invalid %s\n", a.c_str());
                return 2;
            }
        } else if (a == "--gen") {
            gen_tokens = std::atoi(need("--gen"));
        } else if (a == "--prompts-file") {
            prompts_path = need("--prompts-file");
        } else if (a == "--report") {
            report_path = need("--report");
        } else if (a == "--kv") {
            if (!ls_q4_parse_kv_format(need("--kv"), kv_format)) {
                fprintf(stderr, "invalid --kv\n");
                return 2;
            }
        } else if (a == "--fault-inject") {
            if (!ls_q4_parse_slot_fault(need("--fault-inject"), fault)) {
                fprintf(stderr, "invalid --fault-inject\n");
                return 2;
            }
        } else if (a == "--no-lockstep-ttft") {
            lockstep_ttft = false;
        }
    }
    if (prompts_path.empty() || report_path.empty() || gen_tokens < 2) {
        fprintf(stderr, "usage: test_strata_q4_worker --matched-concurrency-gate --concurrency 1,2,4,8 --prompts-file F --gen G --report R.json [--kv fp16|int8] [--fault-inject ...]\n");
        return 2;
    }
    std::ifstream pf(prompts_path);
    if (!pf) {
        fprintf(stderr, "cannot open --prompts-file %s\n", prompts_path.c_str());
        return 2;
    }
    std::vector<std::vector<int32_t>> prompts;
    std::string line;
    while (std::getline(pf, line)) {
        std::vector<int32_t> row;
        const char * p = line.c_str();
        while (*p) {
            while (*p == ' ' || *p == '\t' || *p == ',' || *p == '\r') ++p;
            if (!*p) break;
            char * end = nullptr;
            const long id = std::strtol(p, &end, 10);
            if (end == p) break;
            row.push_back(static_cast<int32_t>(id));
            p = end;
        }
        if (!row.empty()) prompts.push_back(std::move(row));
    }

    int total_same = 0;
    int total_all = 0;
    bool multi_slot_mismatch = false;
    std::ostringstream groups_os;
    groups_os.imbue(std::locale::classic());
    groups_os << "[" << std::fixed;
    bool first_json = true;

    for (size_t ci = 0; ci < levels.size(); ++ci) {
        const int c = levels[ci];
        FakeMultiSlotEngine eng(c);
        LsQ4SelftestOpts opts;
        opts.fault = fault;
        opts.report_json = nullptr;
        opts.active_concurrencies = {c};
        opts.lockstep_ttft = lockstep_ttft;
        std::string tmp_rep = report_path + ".c" + std::to_string(c) + ".tmp";
        opts.report_json = tmp_rep.c_str();
        const int rc = ls_q4_run_slots_parity_selftest_ex(eng, prompts, gen_tokens, kv_format, opts, nullptr);
        const bool ok_fault = (fault != LsQ4SlotFault::None) ? (rc == 3 && c >= 2) : (rc == 0);
        if (!ok_fault && !(fault != LsQ4SlotFault::None && c == 1)) {
            std::remove(tmp_rep.c_str());
            return rc == 0 ? 3 : rc;
        }
        std::ifstream rf(tmp_rep);
        if (!rf) {
            fprintf(stderr, "matched-concurrency-gate: missing temp report %s\n", tmp_rep.c_str());
            return 1;
        }
        std::string body((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
        rf.close();
        std::remove(tmp_rep.c_str());
        const size_t gpos = body.find("\"groups\":");
        if (gpos == std::string::npos) return 1;
        size_t start = body.find('[', gpos);
        size_t end = body.rfind(']');
        if (start == std::string::npos || end == std::string::npos || end <= start) return 1;
        std::string inner = body.substr(start + 1, end - start - 1);
        const size_t ident_pos = body.find("\"identical\":");
        const size_t tot_pos = body.find("\"total\":");
        if (ident_pos != std::string::npos && tot_pos != std::string::npos) {
            total_same += std::atoi(body.c_str() + ident_pos + 12);
            total_all += std::atoi(body.c_str() + tot_pos + 8);
        }
        if (!inner.empty()) {
            if (!first_json) groups_os << ",";
            first_json = false;
            groups_os << inner;
            if (c >= 2 && body.find("\"pass\":false") != std::string::npos) {
                multi_slot_mismatch = true;
            }
        }
    }
    groups_os << "]";

    const std::string out_tmp = report_path + ".tmp";
    FILE * rf = std::fopen(out_tmp.c_str(), "w");
    if (!rf) {
        fprintf(stderr, "matched-concurrency-gate: cannot write %s\n", out_tmp.c_str());
        return 1;
    }
    std::fprintf(
        rf,
        "{\"slots_max\":%d,\"eo_slots\":%d,\"mode\":\"matched-concurrency-gate\",\"gen\":%d,"
        "\"kv_format\":\"%s\",\"fault\":\"%s\",\"identical\":%d,\"total\":%d,\"pass\":%s,"
        "\"groups\":%s}\n",
        levels.back(), levels.back(), gen_tokens, ls_q4_kv_format_name(kv_format),
        ls_q4_slot_fault_name(fault), total_same, total_all,
        (!multi_slot_mismatch && fault == LsQ4SlotFault::None) ? "true" : "false",
        groups_os.str().c_str());
    std::fclose(rf);
    if (std::rename(out_tmp.c_str(), report_path.c_str()) != 0) {
        std::remove(out_tmp.c_str());
        return 1;
    }
    if (fault != LsQ4SlotFault::None) {
        return multi_slot_mismatch ? 3 : 0;
    }
    return multi_slot_mismatch ? 3 : 0;
}

static int concurrency_gate_mode(int argc, char ** argv) {
    int eo_slots = 1;
    int gen_tokens = 32;
    int kv_format = LS_Q4_KV_FP16;
    LsQ4SlotFault fault = LsQ4SlotFault::None;
    bool lockstep_ttft = true;
    std::vector<int> active_c = {1};
    std::string prompts_path;
    std::string report_path;
    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * k) -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "missing value for %s\n", k);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--slots" || a == "--parallel") {
            if (!ls_q4_parse_slots(need("--slots"), eo_slots)) {
                fprintf(stderr, "invalid --slots\n");
                return 2;
            }
        } else if (a == "--concurrency") {
            if (!ls_q4_parse_concurrencies(need("--concurrency"), active_c)) {
                fprintf(stderr, "invalid --concurrency\n");
                return 2;
            }
        } else if (a == "--gen") {
            gen_tokens = std::atoi(need("--gen"));
        } else if (a == "--prompts-file") {
            prompts_path = need("--prompts-file");
        } else if (a == "--report") {
            report_path = need("--report");
        } else if (a == "--kv") {
            if (!ls_q4_parse_kv_format(need("--kv"), kv_format)) {
                fprintf(stderr, "invalid --kv\n");
                return 2;
            }
        } else if (a == "--fault-inject") {
            if (!ls_q4_parse_slot_fault(need("--fault-inject"), fault)) {
                fprintf(stderr, "invalid --fault-inject\n");
                return 2;
            }
        } else if (a == "--no-lockstep-ttft") {
            lockstep_ttft = false;
        }
    }
    if (prompts_path.empty() || report_path.empty() || gen_tokens < 2) {
        fprintf(stderr, "usage: test_strata_q4_worker --concurrency-gate --slots N --concurrency C --prompts-file F --gen G --report R.json [--kv fp16|int8] [--fault-inject none|swap-slots|alias-slot0|corrupt-neighbor-pos]\n");
        return 2;
    }
    std::ifstream pf(prompts_path);
    if (!pf) {
        fprintf(stderr, "cannot open --prompts-file %s\n", prompts_path.c_str());
        return 2;
    }
    std::vector<std::vector<int32_t>> prompts;
    std::string line;
    while (std::getline(pf, line)) {
        std::vector<int32_t> row;
        const char * p = line.c_str();
        while (*p) {
            while (*p == ' ' || *p == '\t' || *p == ',' || *p == '\r') ++p;
            if (!*p) break;
            char * end = nullptr;
            const long id = std::strtol(p, &end, 10);
            if (end == p) break;
            row.push_back(static_cast<int32_t>(id));
            p = end;
        }
        if (!row.empty()) prompts.push_back(std::move(row));
    }
    FakeMultiSlotEngine eng(eo_slots);
    LsQ4SelftestOpts opts;
    opts.fault = fault;
    opts.report_json = report_path.c_str();
    opts.active_concurrencies = active_c;
    opts.lockstep_ttft = lockstep_ttft;
    return ls_q4_run_slots_parity_selftest_ex(eng, prompts, gen_tokens, kv_format, opts, nullptr);
}

int main(int argc, char ** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--serve") == 0)
        return serve_mode(argc, argv);
    if (argc >= 2 && std::strcmp(argv[1], "--matched-concurrency-gate") == 0)
        return matched_concurrency_gate_mode(argc, argv);
    if (argc >= 2 && std::strcmp(argv[1], "--concurrency-gate") == 0)
        return concurrency_gate_mode(argc, argv);
    t_f16_wire_bits();
    t_f16_underflow();
    t_f16_rows();
    t_managed_and_send_logits();
    t_prefix();
    t_refusals();
    {
        int fmt = -1;
        CHECK(ls_q4_parse_kv_format("fp16", fmt) && fmt == LS_Q4_KV_FP16, "parse fp16");
        CHECK(ls_q4_parse_kv_format("int8", fmt) && fmt == LS_Q4_KV_INT8, "parse int8");
        CHECK(ls_q4_parse_kv_format("q8_0", fmt) && fmt == LS_Q4_KV_INT8, "parse q8_0");
        CHECK(!ls_q4_parse_kv_format("invalid", fmt), "reject invalid kv format");
        CHECK(std::strcmp(ls_q4_kv_format_name(LS_Q4_KV_INT8), "int8") == 0, "int8 name");
        CHECK(ls_q4_kv_per_cell_bytes(2, 256, LS_Q4_KV_INT8) == 1056, "int8 per-cell bytes");
        CHECK(ls_q4_kv_per_cell_bytes(2, 256, LS_Q4_KV_FP16) == 2048, "fp16 per-cell bytes");
    }
    t_stop_flag_unwinds_the_idle_loop();
    t_stop_interrupts_output_wait_without_ack();
    t_pending_input_not_dispatched_on_stop();
    t_slots_helpers_and_multi_slot_parity();
    if (failures) {
        fprintf(stderr, "test_strata_q4_worker: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_strata_q4_worker: all tests passed\n");
    return 0;
}
