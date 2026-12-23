#pragma once
#include <algorithm>

// Rows in the next batch of a recurrent model's prompt. These are llama-server's checkpoint cuts:
// changing batch shape changes greedy IDs. `frame` is what is left of the record being read, `prompt`
// what is left of the whole prompt. A root seed's record ends before its prompt does.
static inline int prompt_batch_rows(int frame, int prompt, int n_batch, int n_ubatch) {
    const int cap = std::min(2048, n_batch);
    for (int tail : {4 + n_ubatch, 4}) {
        const int offset = std::min(cap, tail);
        if (prompt > offset) return std::min(frame, std::min(cap, prompt - offset));
    }
    return std::min(frame, prompt);
}
