#undef NDEBUG
#include "verify_rows.h"

#include <cassert>
#include <cstdio>
#include <utility>
#include <vector>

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
