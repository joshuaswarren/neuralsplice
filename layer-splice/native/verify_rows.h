#pragma once
#include <algorithm>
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

// The deepest such prefix that leaves room for the probe's nine rows. verify_deep_prefix stops at half the context, so
// the kernels that only the second half reaches go unchecked: CUDA attention changes at 4096 KV cells, and on Ada or
// newer with 128-wide heads and more than four of them per KV head again at 8192 (ggml-cuda/fattn.cu, fb8774a7).
// Only a last pad block of eight cells or fewer stays unchecked, as in a 3841 to 3848-token context.
inline int verify_last_prefix(int n_ctx) {
    const int prefix = std::min(16384, n_ctx - 8) / 256 * 256 - 1;
    return prefix > 255 ? prefix : -1;
}

// A recurrent batch can match every current row but leave a different state for the next token.
template<class Reset, class Submit, class Logits>
static int verify_rows(int vocab, std::initializer_list<int> prefixes, int max_rows, bool kv_blocks,
                       bool continuation, Reset reset, Submit submit, Logits logits) {
    if (max_rows < 2 || max_rows > 9 || vocab <= 0) return -1;
    std::vector<float> ref(size_t(max_rows + continuation) * vocab);
    int failures = 0;
    for (int prefix : prefixes) {
        for (int width = 1; width <= max_rows; ++width) {
            reset();
            if (!submit(0, prefix, false)) return -1;
            const int verify = width == 1 ? max_rows : width;
            for (int base = 0; base < verify + continuation;) {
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
