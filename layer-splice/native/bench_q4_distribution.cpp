// From the checkout root (Linux, using thread CPU time):
//   src=layer-splice/native; base=$(mktemp -d)
//   git show <base>:$src/ls_q4_rejection.h > "$base/ls_q4_rejection.h"
//   c++ -O2 -std=c++17 -I"$base" "$src/bench_q4_distribution.cpp" -o "$base/a"
//   c++ -O2 -std=c++17 -I"$src" "$src/bench_q4_distribution.cpp" -o "$base/b"
//   for i in $(seq 7); do for v in a b b a; do "$base/$v"; done; done
#include <ls_q4_rejection.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <time.h>

static uint64_t cpu_ns() {
    timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) std::abort();
    return uint64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

static void hash_double(uint64_t &digest, double v) {
    uint64_t bits;
    std::memcpy(&bits, &v, sizeof(bits));
    digest = digest * 31 + bits;
}

int main() {
    constexpr uint32_t vocab = 151936;
    std::mt19937 fixture(2026);
    std::vector<std::vector<uint16_t>> rows(8, std::vector<uint16_t>(vocab));
    for (auto &row : rows) {
        // A mostly negative background and a small positive head, with ties
        // from fp16 rounding. Include the occasional masked or tiny logit.
        for (size_t i = 0; i < row.size(); ++i) {
            const uint32_t r = fixture();
            row[i] = uint16_t(0xb400 + r % 4096);
            if (i % 997 == 0) row[i] = uint16_t(0x4000 + r % 2304);
            else if (i % 199 == 0) row[i] = 0xfc00;
            else if (i % 193 == 0) row[i] = uint16_t(r & 0x83ff);
        }
    }
    for (double top_p : {1.0, 0.9}) {
        const LsQ4Sampling s{0.8, top_p, 83, vocab};
        ls_q4::Distribution d;
        std::mt19937_64 rng(s.seed);
        uint64_t digest = 0;
        for (const auto &row : rows) {
            if (!ls_q4::distribution(row.data(), s, d)) return 1;
            hash_double(digest, d.sum);
            for (double w : d.p) hash_double(digest, w);
            for (uint32_t i : d.order) digest = digest * 31 + i;
            for (int i = 0; i < 32; ++i) digest = digest * 31 + ls_q4::draw(d, rng);
        }
        constexpr size_t repeats = 24;
        const auto start = cpu_ns();
        for (size_t rep = 0; rep < repeats; ++rep) {
            for (const auto &row : rows) {
                if (!ls_q4::distribution(row.data(), s, d)) return 1;
                hash_double(digest, d.sum);
            }
        }
        const double us = double(cpu_ns() - start) / (1000 * repeats * rows.size());
        std::printf("top_p=%.1f %.2f us/row digest=%016llx\n", top_p, us,
                    static_cast<unsigned long long>(digest));
    }
}
