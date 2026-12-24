#pragma once
// Batched VERIFY for a recurrent or hybrid target, over one state checkpoint per round.
//
// Recurrent state cannot drop its last rows. A round saves the state, decodes [anchor, draft...]
// in one pass, and after a rejection restores the state and decodes the rows that stay again. That
// second pass is batched too: replayed one row at a time it costs as many passes as it kept rows,
// and at the usual acceptance the round is slower than plain decode.
//
// Both passes are allowed only after ckpt_verify_failures() found no differing logit bit.
#include "verify_rows.h"

struct CkptVerifyGate {
    bool recurrent;     // rows cannot be trimmed: recurrent or hybrid state, no rollback ring
    bool whole_model;   // one --first --last worker that owns every layer and its own prefix
    bool drafter;       // an in-worker drafter; without one the check would only cost startup time
    bool moe;           // expert grouping depends on the tokens, so a few probes prove nothing
    bool cpu_only;
    bool cuda_exact;    // ggml_cuda_splice_verify_v1 is present and on (LS_CUDA_VERIFY=0 turns it off)
    int  n_ctx;
    int  draft_max;
    const char * flag;  // LS_HYBRID_VERIFY: "0" keeps one row per pass
};

// The width to check at startup, 1 for none. A GPU needs the exact row kernels: a stock backend
// changes its reduction order at two rows, and could still pass a check of a few prefixes.
inline int ckpt_verify_width(const CkptVerifyGate & g, int gpu_rows) {
    if (g.flag && g.flag[0] == '0' && !g.flag[1]) return 1;
    if (!g.recurrent || !g.whole_model || !g.drafter || g.moe || g.n_ctx < 259) return 1;
    if (!g.cpu_only && !g.cuda_exact) return 1;
    // CPU repack switches GEMV to GEMM at 4 rows (ls_start_verify_limit).
    return std::max(1, std::min(g.draft_max + 1, g.cpu_only ? 3 : gpu_rows));
}

// Rows of the next replay pass from pos towards goal: never wider than the checked width, never
// across a KV pad block. Width 0 or 1 replays one row at a time.
inline int ckpt_replay_rows(int pos, int goal, int width) {
    return kv_block_rows(pos, std::min(goal - pos, std::max(width, 1)));
}

// 0 when batched VERIFY, restore and batched replay all reproduce one-row decode bit for bit; 1 at
// the first difference; -1 when a pass or a checkpoint fails. The caller owns an empty context.
//
// For each prefix and each number of rows kept: VERIFY the full width, restore, replay the kept
// rows, then decode one more. That last row is the point: a batch can match on every row it
// returns and still leave a state that changes the next token.
//
// submit(pos, n, logits) decodes n rows; logits(i) is row i of the last submit. save() and
// restore() are the worker's own checkpoint, so the check covers the restore the worker does.
template<class Reset, class Submit, class Logits, class Save, class Restore>
static int ckpt_verify_failures(int vocab, std::initializer_list<int> prefixes, int width, Reset reset,
                                Submit submit, Logits logits, Save save, Restore restore) {
    if (width < 2 || vocab <= 0) return -1;
    std::vector<float> ref(size_t(width + 1) * vocab);
    for (int prefix : prefixes) {
        // Rows [from, to) after the prefix, at most `rows` per pass. Fills or compares ref.
        auto decode = [&](int from, int to, int rows, bool fill, int keep) {
            for (int base = from; base < to;) {
                const int n = ckpt_replay_rows(prefix + base, prefix + to, rows);
                if (!submit(prefix + base, n, true)) return -1;
                for (int i = 0; i < n; ++i) {
                    const float * row = logits(i);
                    if (!row) return -1;
                    float * want = ref.data() + size_t(base + i) * vocab;
                    for (int k = 0; k < vocab; ++k) {
                        if (!std::isfinite(row[k])) return -1;
                        if (fill) want[k] = row[k];
                        else if (std::memcmp(row + k, want + k, sizeof(float))) {
                            std::fprintf(stderr, "FAIL checkpoint prefix=%d width=%d keep=%d row=%d logit=%d %a vs %a\n",
                                         prefix, width, keep, base + i, k, row[k], want[k]);
                            return 1;
                        }
                    }
                }
                base += n;
            }
            return 0;
        };
        reset();
        if (!submit(0, prefix, false) || !save()) return -1;
        // Plain decode, straight after the prompt: no restore has touched this state.
        if (const int r = decode(0, width + 1, 1, true, 0)) return r;
        for (int keep = width; keep > 0; --keep) {
            if (!restore()) return -1;
            if (const int r = decode(0, width, width, false, keep)) return r;
            if (keep < width) {
                if (!restore()) return -1;
                if (const int r = decode(0, keep, width, false, keep)) return r;
            }
            if (const int r = decode(keep, keep + 1, 1, false, keep)) return r;
        }
    }
    return 0;
}
