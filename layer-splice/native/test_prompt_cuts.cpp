#undef NDEBUG
#include "prompt_cuts.h"

#include <cassert>
#include <cstdio>
#include <vector>

// Batch ends for a prompt of `total` rows that arrives in records ending at each of `records`.
static std::vector<int> cuts(int total, const std::vector<int> & records) {
    std::vector<int> ends;
    int pos = 0;
    for (int record : records)
        while (pos < record) {
            pos += prompt_batch_rows(record - pos, total - pos, 262144, 512);
            ends.push_back(pos);
        }
    return ends;
}

int main() {
    // The RTX 3090 report's shapes: 8K with a 4096-row root, its follow-up, and 240K with a 241664-row root.
    assert((cuts(8192, {8192}) == std::vector<int>{2048, 4096, 6144, 7676, 8188, 8192}));
    assert(cuts(8192, {4096, 8192}) == cuts(8192, {8192}));
    assert(cuts(8335, {4096, 8335}) == cuts(8335, {8335}));
    assert(cuts(245760, {241664, 245760}) == cuts(245760, {245760}));

    // Every root on a batch boundary outside the prompt's tail leaves the cuts alone.
    for (int total = 517; total < 9000; total += 37)
        for (int root = 2048; root < total - 516; root += 2048)
            assert(cuts(total, {root, total}) == cuts(total, {total}));

    // Any other root adds a cut at the root. No row is lost or read twice, and no batch is empty.
    for (int root : {1, 511, 2047, 2049, 4095, 7680, 8191}) {
        const auto ends = cuts(8192, {root, 8192});
        assert(std::find(ends.begin(), ends.end(), root) != ends.end() && ends.back() == 8192);
        for (size_t i = 1; i < ends.size(); i++) assert(ends[i] > ends[i - 1]);
    }
    puts("PASS prompt cuts");
}
