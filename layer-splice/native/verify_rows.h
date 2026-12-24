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
            const int rows = verify + continuation;
            for (int base = 0; base < rows;) {
                // Stop the VERIFY at its logical width before submitting the scalar
                // continuation, even if the VERIFY itself needed several KV blocks.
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
