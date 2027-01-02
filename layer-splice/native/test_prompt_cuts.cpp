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
    // G24 LFM3: a full 2048-token lease split the stateless server's 512-row tail.
    assert(cuts(2304, {2048, 2304}) != cuts(2304, {2304}));
    // Reuse 80% of 2560 shared tokens, then evaluate 512 shared + 256 private.
    assert((cuts(2816, {2816}) == std::vector<int>{2048, 2300, 2812, 2816}));
    assert(cuts(2816, {2048, 2816}) == cuts(2816, {2816}));

    // The RTX 3090 report's shapes: 8K with a 4096-row root, its follow-up, and 240K with a 241664-row root.
    assert((cuts(8192, {8192}) == std::vector<int>{2048, 4096, 6144, 7676, 8188, 8192}));
    assert(cuts(8192, {4096, 8192}) == cuts(8192, {8192}));
    assert(cuts(8335, {4096, 8335}) == cuts(8335, {8335}));
    assert(cuts(245760, {241664, 245760}) == cuts(245760, {245760}));

    // A 240K turn and a longer turn 2 can share every old token, but not the
    // terminal batch shapes. Drop back to the last compatible regular cut.
    const auto first = cuts(245760, {245760});
    const std::vector<size_t> old_ends(first.begin(), first.end());
    assert(last_matching_prompt_cut(old_ends, 245760, 245909, 262144, 512) == 243712);
    assert(last_matching_prompt_cut(old_ends, 245759, 245760, 262144, 512) == 245756);
    assert(last_matching_prompt_cut(old_ends, 4095, 245909, 262144, 512) == 2048);
    assert(last_matching_prompt_cut(old_ends, 2047, 245909, 262144, 512) == 0);
    // A nonstandard explicit root can force a cut at a different position.
    const std::vector<size_t> root_ends{2048, 4095, 6143, 8191};
    assert(last_matching_prompt_cut(root_ends, 8191, 9000, 262144, 512) == 2048);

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
    // The length comes from the reset before a root seed and from no other record.
    const uint32_t reset = LSP1_COMMIT | LSP1_RESET, seed[3] = { 1, 2, 0 }, plain[3] = { 1, 1, 0 }, owner[3] = { 1, 11, 0 };
    const uint32_t words[11] = { UINT32_MAX, 8192, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    assert(announced_prompt_rows(reset, seed, words) == 8192);
    assert(announced_prompt_rows(reset, plain, words) == 0);
    assert(announced_prompt_rows(reset | LSP1_RESET_OWNER, owner, words) == 0);
    assert(announced_prompt_rows(reset | LSP1_RESET_OWNER, seed, words) == 0);
    assert(announced_prompt_rows(reset, owner, words) == 0);
    assert(announced_prompt_rows(LSP1_COMMIT, seed, words) == 0);
    puts("PASS prompt cuts");
}
