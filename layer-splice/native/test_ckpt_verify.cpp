#undef NDEBUG
#include "ckpt_verify.h"

#include <cassert>
#include <cstdint>
#include <cstdio>

// A deterministic hybrid model. The recurrent state is one word that every row rewrites, so it can
// only be saved and restored. The attention rows are a list that can be trimmed. The next logits
// depend on both. Each fault is one way a real backend or a wrong restore goes bad.
struct Hybrid {
    static constexpr int vocab = 5;
    enum Fault {
        None,
        RoundsWide,      // passes wider than 2 rows round differently, visibly
        DriftsWide,      // they return the right rows and leave a slightly different state
        KeepsRows,       // restore brings the state back and leaves the rejected attention rows
        KeepsState,      // restore trims the attention rows and leaves the rejected state
        BlockEdge,       // a pass that crosses a 256-row block rounds differently
        SaveFails, RestoreFails, SubmitFails, NotFinite,
    } fault = None;

    uint32_t state = 7;
    std::vector<uint32_t> rows;
    std::vector<std::vector<float>> out;
    uint32_t saved_state = 0;
    size_t saved_rows = 0;
    int passes = 0, prompts = 0, widest = 0;

    void reset() { state = 7; rows.clear(); }

    bool submit(int pos, int n, bool logits) {
        assert(pos == (int) rows.size() || fault == KeepsRows);
        if (logits) {
            ++passes;
            widest = std::max(widest, n);
            if (fault == SubmitFails && n > 1) return false;
        } else {
            ++prompts;
        }
        out.clear();
        const bool wide = logits && n > 2;
        for (int i = 0; i < n; ++i) {
            rows.push_back(uint32_t(pos + i) * 2654435761u);
            state = state * 1664525u + rows.back();
            uint32_t mix = state ^ uint32_t(rows.size() * 40503u);
            if ((fault == RoundsWide && wide) || (fault == BlockEdge && logits && pos / 256 != (pos + n - 1) / 256))
                mix ^= 1;
            std::vector<float> row(vocab);
            for (int k = 0; k < vocab; ++k) row[k] = float((mix >> k) & 0xffff) / 65536.0f;
            if (fault == NotFinite && wide) row[2] = INFINITY;
            out.push_back(row);
        }
        if (fault == DriftsWide && wide) state ^= 1;
        return true;
    }
    const float * logits(int i) const { return i < (int) out.size() ? out[i].data() : nullptr; }
    bool save() {
        saved_state = state;
        saved_rows = rows.size();
        return fault != SaveFails;
    }
    bool restore() {
        if (fault != KeepsState) state = saved_state;
        if (fault != KeepsRows) rows.resize(saved_rows);
        return fault != RestoreFails;
    }
};

static int check(Hybrid & m, std::initializer_list<int> prefixes, int width) {
    return ckpt_verify_failures(Hybrid::vocab, prefixes, width, [&] { m.reset(); },
                                [&](int pos, int n, bool logits) { return m.submit(pos, n, logits); },
                                [&](int i) { return m.logits(i); }, [&] { return m.save(); },
                                [&] { return m.restore(); });
}

static int check(Hybrid::Fault fault, int width) {
    Hybrid m;
    m.fault = fault;
    return check(m, {48, 256 - width, 511}, width);
}

static void startup_check() {
    for (int width = 2; width <= 8; ++width) assert(check(Hybrid::None, width) == 0);

    // Each fault is refused, and a fault that needs three rows does not refuse a width of two.
    assert(check(Hybrid::RoundsWide, 4) == 1);
    assert(check(Hybrid::RoundsWide, 2) == 0);
    assert(check(Hybrid::DriftsWide, 4) == 1);   // only the row after the batch shows it
    assert(check(Hybrid::DriftsWide, 2) == 0);
    assert(check(Hybrid::KeepsRows, 4) == 1);
    assert(check(Hybrid::KeepsState, 4) == 1);
    for (auto fault : {Hybrid::SaveFails, Hybrid::RestoreFails, Hybrid::SubmitFails, Hybrid::NotFinite})
        assert(check(fault, 4) == -1);
    // The worker never sends a pass across a KV pad block, so the check does not either.
    assert(check(Hybrid::BlockEdge, 8) == 0);

    assert(check(Hybrid::None, 1) == -1);   // nothing to check
    Hybrid m;
    assert(ckpt_verify_failures(0, {48}, 4, [&] { m.reset(); }, [](int, int, bool) { return true; },
                                [&](int i) { return m.logits(i); }, [] { return true; }, [] { return true; }) == -1);

    // A deep prompt is the expensive part: decoded once per prefix, whatever the width.
    Hybrid once;
    assert(check(once, {48, 16383}, 8) == 0);
    assert(once.prompts == 2 && once.widest == 8);
}

static void replay_rows() {
    // Kept rows go back in one pass up to the checked width.
    assert(ckpt_replay_rows(100, 106, 8) == 6);
    assert(ckpt_replay_rows(100, 120, 8) == 8);
    // Not checked: one row at a time, as before.
    assert(ckpt_replay_rows(100, 106, 1) == 1);
    assert(ckpt_replay_rows(100, 106, 0) == 1);
    // A pass ends at a KV pad block.
    assert(ckpt_replay_rows(254, 260, 8) == 2);
    assert(ckpt_replay_rows(256, 260, 8) == 4);
    // The passes add up to exactly the kept rows from every start.
    for (int width = 0; width <= 8; ++width)
        for (int pos = 240; pos < 270; ++pos)
            for (int goal = pos; goal < pos + 12; ++goal) {
                int at = pos;
                while (at < goal) {
                    const int n = ckpt_replay_rows(at, goal, width);
                    assert(n >= 1 && n <= std::max(width, 1) && at / 256 == (at + n - 1) / 256);
                    at += n;
                }
                assert(at == goal);
            }
}

// A managed session on the model above: every proposal but the first `right` is wrong. Returns the
// target passes it took, and checks the state against plain decode after every round.
static int session_passes(int right, int draft, int rounds, int width) {
    Hybrid m, plain;
    m.submit(0, 48, false);
    plain.submit(0, 48, false);
    int pos = 48;
    for (int r = 0; r < rounds; ++r) {
        const int offered = ckpt_replay_rows(pos, pos + draft + 1, draft + 1) - 1;   // as the worker cuts a draft
        const int kept = std::min(right, offered) + 1;
        m.save();
        m.submit(pos, offered + 1, true);
        if (kept <= offered) {
            m.restore();
            for (int at = pos; at < pos + kept;) {
                const int n = ckpt_replay_rows(at, pos + kept, width);
                m.submit(at, n, true);
                at += n;
            }
        }
        for (int i = 0; i < kept; ++i) plain.submit(pos + i, 1, true);
        pos += kept;
        assert(m.state == plain.state && m.rows == plain.rows);
    }
    return m.passes;
}

static void pass_counts() {
    // Seven proposals, five right: six tokens a round. Batched replay takes two passes a round;
    // one-row replay takes seven, more than the six of plain decode.
    assert(session_passes(5, 7, 20, 8) == 2 * 20);
    assert(session_passes(5, 7, 20, 1) == 7 * 20);
    // A fully accepted round replays nothing either way (6 rounds stay inside the first pad block).
    assert(session_passes(7, 7, 6, 8) == 6);
    assert(session_passes(7, 7, 6, 1) == 6);
}

static void admission() {
    CkptVerifyGate ok = {};
    ok.recurrent = ok.whole_model = ok.drafter = ok.cuda_exact = true;
    ok.n_ctx = 4096;
    ok.draft_max = 7;
    assert(ckpt_verify_width(ok, 8) == 8);
    auto with = [&](auto change) {
        CkptVerifyGate g = ok;
        change(g);
        return ckpt_verify_width(g, 8);
    };
    assert(with([](auto & g) { g.draft_max = 3; }) == 4);
    assert(with([](auto & g) { g.draft_max = 64; }) == 8);
    assert(with([](auto & g) { g.draft_max = 0; }) == 1);
    assert(with([](auto & g) { g.cpu_only = true; g.cuda_exact = false; }) == 3);
    // Everything else keeps one row per pass.
    assert(with([](auto & g) { g.recurrent = false; }) == 1);
    assert(with([](auto & g) { g.whole_model = false; }) == 1);
    assert(with([](auto & g) { g.drafter = false; }) == 1);
    assert(with([](auto & g) { g.moe = true; }) == 1);
    assert(with([](auto & g) { g.cuda_exact = false; }) == 1);
    assert(with([](auto & g) { g.n_ctx = 258; }) == 1);
    assert(with([](auto & g) { g.flag = "0"; }) == 1);
    assert(with([](auto & g) { g.flag = "1"; }) == 8);
}

int main() {
    startup_check();
    replay_rows();
    pass_counts();
    admission();
    puts("PASS checkpoint verify");
}
