// Build against each checkout's draft_pick.h with the same compiler flags.
#include "draft_pick.h"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <random>
#include <vector>

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static DraftPick select_row(const float *row, int vocab) {
    return draft_pick(row, vocab);
}

int main(int argc, char **argv) {
    if (argc != 5) return 2; // vocab verify_rows repeats ranked|rising
    const int vocab = std::atoi(argv[1]), rows = std::atoi(argv[2]), repeats = std::atoi(argv[3]);
    const bool rising = std::strcmp(argv[4], "rising") == 0;
    if (vocab < 1 || rows < 1 || repeats < 1 || (!rising && std::strcmp(argv[4], "ranked"))) return 2;
    std::mt19937 rng(42);
    std::vector<float> logits(static_cast<size_t>(vocab) * rows);
    for (int r = 0; r < rows; ++r) {
        float *row = logits.data() + static_cast<size_t>(r) * vocab;
        for (int i = 0; i < vocab; ++i) {
            row[i] = rising ? float(i) : (float(rng() % 16384) - 8192.0f) / 512;
        }
        if (!rising) {
            const auto pos = rng() % vocab;
            row[pos] = 18.0f + float(r % 5) / 8;
            if (r % 3 == 2) row[(pos + 1) % vocab] = row[pos];
        }
    }
    uint64_t digest = 0;
    auto batch = [&] {
        for (int r = 0; r < rows; ++r) {
            const auto pick = select_row(logits.data() + static_cast<size_t>(r) * vocab, vocab);
            uint32_t gap;
            std::memcpy(&gap, &pick.gap, sizeof gap);
            digest = digest * 0x9e3779b9u + (uint64_t(pick.id) << 32) + gap;
        }
    };
    for (int i = 0; i < 20; ++i) batch();
    digest = 0;
    const auto start = std::chrono::steady_clock::now();
    const auto cpu_start = std::clock();
    for (int i = 0; i < repeats; ++i) batch();
    const auto cpu_end = std::clock();
    const auto elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start);
    const double cpu_us = double(cpu_end - cpu_start) * (1e6 / CLOCKS_PER_SEC);
    std::printf("%d %d %s %.3f %.3f %016llx\n", vocab, rows, argv[4],
                elapsed.count() / repeats, cpu_us / repeats, static_cast<unsigned long long>(digest));
}
