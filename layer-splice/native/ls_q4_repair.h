// A linear DFlash window, with at most one retry on a corrected prefix.
#pragma once

#include <algorithm>
#include <cstdint>

namespace ls_q4 {
enum class RepairMode { legacy, linear, single };

struct RepairRound {
    int emitted = 0;
    int rows = 0;
    uint32_t repaired_at = 0; // one-based output index; zero for ordinary rounds
};

// win is [anchor, draft...] and has at most eight rows. Picking a row
// emits the actual target draw (or argmax), whether or not it matched.
// keep() commits precisely the input rows preceding that pass's final
// output; that output is the next unconsumed anchor. Never reuse logits
// computed with a rejected input or condition acceptance on nucleus membership.
template<class Launch, class Pick, class Keep, class Fits, class Stop>
bool verify_linear(const int *win, int count, int *out, bool repair, RepairRound &r,
                   Launch launch, Pick pick, Keep keep, Fits fits, Stop stop) {
    r = {};
    const auto pass = [&](const int *inputs, int size, int *tokens, int &n) {
        if (!launch(inputs, size)) return false;
        r.rows += size;
        for (int i = 0; i < size; ++i) {
            if (!pick(i, tokens[i])) return false;
            if (i + 1 == size || tokens[i] != inputs[i + 1] || stop(tokens[i])) {
                n = i + 1;
                return keep(n, tokens[i]);
            }
        }
        return false;
    };
    if (!pass(win, count, out, r.emitted)) return false;
    const int first = r.emitted;
    // Skip first-position, terminal, and last-proposal mismatches. The
    // second pass starts on the committed replacement, not the rejected ID.
    if (!repair || first <= 1 || first >= count - 1 || stop(out[first - 1]) || !fits(count - first))
        return true;
    int tail[8];
    std::copy(win + first, win + count, tail);
    tail[0] = out[first - 1];
    int extra = 0;
    if (!pass(tail, count - first, out + first, extra)) return false;
    r.repaired_at = static_cast<uint32_t>(first);
    r.emitted += extra;
    return true;
}
} // namespace ls_q4
