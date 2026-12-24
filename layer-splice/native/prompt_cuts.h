#pragma once
#include "lsp1.h"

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

// Rows in the whole prompt, announced by the reset before a root seed (ABI.md), or 0. Only its exact two
// words count: in an owner reset the word after the first is a digest, and a plain reset has no second word.
static inline uint32_t announced_prompt_rows(uint32_t flags, const uint32_t shape[3], const uint32_t * words) {
    const bool seed = (flags & LSP1_RESET) && !(flags & LSP1_RESET_OWNER) &&
                      shape[0] == 1 && shape[1] == 2 && shape[2] == 0;
    return seed ? words[1] : 0;
}
