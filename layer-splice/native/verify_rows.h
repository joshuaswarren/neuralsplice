#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <vector>

// Rows on opposite sides of a 256-cell attention pad can use different reductions.
static constexpr int kv_block_rows(int pos, int n) { return std::min(n, 256 - pos % 256); }
static_assert(kv_block_rows(1023, 4) == 1 && kv_block_rows(1021, 4) == 3 && kv_block_rows(1024, 4) == 4 &&
              kv_block_rows(0, 2) == 2, "a physical VERIFY ends with the row that fills a pad block");

// llama.cpp never splits the last `ring` rows of a batch across ubatches when a context can roll back: it shortens the
// ubatch before them. A plain context has no such rule, and another batch shape can change greedy IDs. End the submit
// on the ubatch boundary instead, so the short rest runs as its own ubatch, as it does without a ring.
static constexpr int ring_prefill_rows(int rows, int ubatch, int ring) {
    const int rest = rows % ubatch;
    return rows > ubatch && rest && rest < ring ? rows - rest : rows;
}

// The deep probe prefix for a batched-VERIFY admission check: just under a 256-cell KV pad
// boundary far inside the cache (deep = min(n_ctx/2, 16K, n_ctx-8), rounded down to
// boundary-1). Batched rows decode against the full KV prefix, so admission at large contexts
// must show the same row-wise logits identity with the pad boundary inside the probed rows,
// not only at the shallow prefixes. -1 when the context is too shallow to have one.
inline int verify_deep_prefix(int n_ctx) {
    const int deep = std::min<int>({n_ctx / 2, 16384, n_ctx - 8});
    const int prefix = (deep / 256) * 256 - 1;
    return prefix > 255 ? prefix : -1;
}

// End VERIFY at or before the requested pad boundary. Starting one cell before the
// boundary leads to a 1+(width-1) submit: it checks neither a batch in the first
// block nor a full-width submit in the second. Keep every VERIFY width in one
// block, with a separate scalar continuation whenever the context has room.
inline int verify_block_prefix(int n_ctx, int block_end, int width) {
    int end = std::min(n_ctx, block_end);
    if (end <= 256) return -1;
    if (end % 256 == 1) --end;  // a one-cell final block can only decode serially
    const int start = (end - 1) / 256 * 256;
    if (end == n_ctx && end - start > width) --end; // keep the continuation if it costs no coverage
    return start >= 256 ? std::max(start, end - width) : -1;
}

// Probe the first padded KV block of each new CUDA attention kernel and the deepest
// block up to 16K. The kernel switches at padded lengths of 4096 and (on some Ada+
// heads) 8192, inclusive. Omit duplicates and single-row terminal blocks.
inline std::array<int, 3> verify_hybrid_prefixes(int n_ctx, int width) {
    const int deepest = verify_block_prefix(n_ctx, 16384, width);
    const auto at_switch = [&](int block_end) {
        const int p = verify_block_prefix(n_ctx, block_end, width);
        return p >= block_end - 256 && p < deepest ? p : -1;
    };
    return {at_switch(4096), at_switch(8192), deepest};
}

// A recurrent batch can match every current row but leave a different state for the next token.
template<class Reset, class Submit, class Logits>
static int verify_rows(int vocab, std::initializer_list<int> prefixes, int max_rows, bool kv_blocks,
                       bool continuation, Reset reset, Submit submit, Logits logits, int n_ctx = 0) {
    if (max_rows < 2 || max_rows > 9 || vocab <= 0) return -1;
    std::vector<float> ref(size_t(max_rows + continuation) * vocab);
    int failures = 0;
    for (int prefix : prefixes) {
        const int available = n_ctx > 0 ? n_ctx - prefix : max_rows + continuation;
        const int limit = std::min(max_rows, available);
        if (limit < 2) return -1;
        for (int width = 1; width <= limit; ++width) {
            reset();
            if (!submit(0, prefix, false)) return -1;
            const int verify = width == 1 ? limit : width;
            const bool next = continuation && verify < available;
            for (int base = 0; base < verify + next;) {
                // The next token is a separate submit even if a KV boundary
                // cut the tried VERIFY into smaller batches.
                const int remaining = base < verify ? std::min(width, verify - base) : 1;
                const int n = kv_blocks ? kv_block_rows(prefix + base, remaining) : remaining;
                if (!submit(prefix + base, n, true)) return -1;
                for (int i = 0; i < n; ++i) {
                    const float * row = logits(i);
                    if (!row) return -1;
                    float * expected = ref.data() + size_t(base + i) * vocab;
                    for (int k = 0; k < vocab; ++k) {
                        if (!std::isfinite(row[k])) return -1;
                        if (width == 1) expected[k] = row[k];
                        else if (std::memcmp(row + k, expected + k, sizeof(float))) {
                            std::fprintf(stderr, "FAIL prefix=%d width=%d row=%d logit=%d %a vs %a\n",
                                         prefix, width, base + i, k, row[k], expected[k]);
                            ++failures;
                            break;
                        }
                    }
                }
                base += n;
            }
        }
    }
    return failures;
}
