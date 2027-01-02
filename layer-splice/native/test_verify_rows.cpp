#undef NDEBUG
#include "verify_rows.h"

#include <cassert>
#include <cstdio>
#include <utility>
#include <vector>

// The ubatch sizes of one prompt: the worker's submits (prefill_rows: all but 516 rows, then 512, then 4), each split
// as llama_batch_allocr::split_equal() does. keep: a context with a rollback ring never splits the last `keep` rows.
static std::vector<int> prompt_ubatches(int prompt, int keep, bool ring_cut) {
    const int ubatch = 512, batch = 2048;
    std::vector<int> cuts;
    while (prompt) {
        int rows = prompt > 516 ? std::min(batch, prompt - 516) : prompt > 4 ? prompt - 4 : prompt;
        if (ring_cut) rows = ring_prefill_rows(rows, ubatch, keep);
        assert(rows > 0);
        prompt -= rows;
        while (rows) {
            int n = std::min(rows, ubatch);
            const int rest = rows - n;
            if (rest && rest < keep) n = rows - keep;
            cuts.push_back(n);
            rows -= n;
        }
    }
    return cuts;
}

static void test_ring_prefill() {
    // 1029 rows are submitted as 513, 512, 4. Plain decode runs the 513 as 512 + 1; an 8-row ring makes it 505 + 8.
    assert((prompt_ubatches(1029, 0, false) == std::vector<int>{512, 1, 512, 4}));
    assert((prompt_ubatches(1029, 8, false) == std::vector<int>{505, 8, 512, 4}));
    // With the cut, every prompt length runs in the ubatches of a context without a ring.
    for (int prompt = 1; prompt <= 20000; ++prompt)
        assert(prompt_ubatches(prompt, 8, true) == prompt_ubatches(prompt, 0, false));
}

static void test_split_continuation(int prefix, int max_width) {
    for (bool stale_state : {false, true}) {
        int width = 0;  // the first reset is the one-row reference
        std::vector<float> values(max_width);
        std::vector<std::pair<int, int>> last_submits;
        const int failures = verify_rows(1, {prefix}, max_width, true, true,
            [&] { ++width; },
            [&](int pos, int n, bool output) {
                if (!output) return pos == 0 && n == prefix;
                if (width == max_width) last_submits.emplace_back(pos, n);
                for (int i = 0; i < n; ++i) values[i] = float(pos + i);
                // Teacher-forced batch logits match. Only a separate decode after
                // the full logical batch exposes the bad recurrent state.
                if (stale_state && width == max_width && pos == prefix + max_width && n == 1)
                    values[0] += 1.0f;
                return true;
            },
            [&](int i) { return &values[i]; });
        assert(failures == (stale_state ? 1 : 0));
        const std::vector<std::pair<int, int>> expected = {
            {prefix, 1}, {prefix + 1, max_width - 1}, {prefix + max_width, 1}};
        assert(last_submits == expected);
    }
}

int main() {
    test_ring_prefill();
    // Too shallow for a pad boundary deep in the cache.
    assert(verify_deep_prefix(256) == -1);
    assert(verify_deep_prefix(511) == -1);
    assert(verify_deep_prefix(512) == -1);        // deep = 256 -> boundary-1 = 255, still not > 255
    assert(verify_deep_prefix(1023) == -1);
    // deep = min(n_ctx/2, 16K, n_ctx-8): the probe rides the first pad boundary past 256.
    assert(verify_deep_prefix(1024) == 511);
    assert(verify_deep_prefix(8192) == 4095);
    assert(verify_deep_prefix(32768) == 16383);    // capped at 16K
    assert(verify_deep_prefix(1 << 20) == 16383);
    // The returned prefix always sits one cell under a 256-cell boundary.
    for (int n_ctx = 257; n_ctx < 40000; n_ctx += 977) {
        const int p = verify_deep_prefix(n_ctx);
        if (p > 0) assert(p % 256 == 255);
    }
    using Prefixes = std::array<int, 3>;
    assert((verify_hybrid_prefixes(257, 8) == Prefixes{-1, -1, -1}));
    assert((verify_hybrid_prefixes(258, 8) == Prefixes{-1, -1, 256}));
    assert((verify_hybrid_prefixes(264, 8) == Prefixes{-1, -1, 256}));
    assert((verify_hybrid_prefixes(265, 8) == Prefixes{-1, -1, 256}));
    assert((verify_hybrid_prefixes(3849, 8) == Prefixes{-1, -1, 3840}));
    assert((verify_hybrid_prefixes(4096, 8) == Prefixes{-1, -1, 4087}));
    assert((verify_hybrid_prefixes(8200, 8) == Prefixes{4088, 8184, 8192}));
    assert((verify_hybrid_prefixes(8400, 8) == Prefixes{4088, 8184, 8391}));
    assert((verify_hybrid_prefixes(1 << 20, 8) == Prefixes{4088, 8184, 16376}));
    for (int n_ctx = 258; n_ctx < 40000; ++n_ctx) {
        const auto probes = verify_hybrid_prefixes(n_ctx, 8);
        int previous = 255;
        for (int p : probes) {
            if (p < 0) continue;
            const int width = std::min(8, n_ctx - p);
            assert(p > previous && width >= 2 && kv_block_rows(p, width) == width);
            previous = p;
        }
        for (int change : {4096, 8192}) {
            bool checked = false;
            for (int p : probes)
                checked |= p >= change - 256 && p + std::min(8, n_ctx - p) <= change;
            assert(checked == (n_ctx >= change - 256 + 2));
        }
    }
    // A recurrent state can be poisoned by a batch while all that batch's
    // logits remain exact. Starting at 255 makes a width-3 VERIFY submit 1+2.
    // Its next scalar row must read that state, not join the two-row tail.
    bool poisoned = false;
    float logits[5] = {};
    auto probe = [&](bool continuation) {
        return verify_rows(1, {255}, 4, true, continuation,
                           [&] { poisoned = false; },
                           [&](int pos, int n, bool output) {
                               if (output) {
                                   for (int i = 0; i < n; ++i)
                                       logits[i] = float(pos + i + poisoned);
                                   poisoned = n == 2;
                               }
                               return true;
                           },
                           [&](int i) { return logits + i; });
    };
    assert(probe(false) == 0);
    assert(probe(true) > 0);
    for (int prefix : {255, 4095})
        for (int width : {2, 4, 8}) test_split_continuation(prefix, width);
    puts("PASS verify rows");
}
