#include "ls_q4_repair.h"
#include "ls_q4_rejection.h"

#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>

// A causal oracle: every input's successor differs, so using even one
// stale row after the repaired token is observable. Save the inputs and
// committed frontier independently of the repair policy.
struct Target {
    static constexpr int vocab = 8;
    static constexpr uint16_t high = 0x4000, low = 0xbc00; // 2 and -1
    static constexpr int greedy(int x) { return (x + 1) % vocab; }
    static std::array<uint16_t, vocab> logits(int x) {
        std::array<uint16_t, vocab> r;
        r.fill(low);
        r[greedy(x)] = high;
        r[(x + 2) % vocab] = 0x3e00; // 1.5, often in the nucleus
        r[(x + 3) % vocab] = 0x3c00; // 1.0
        return r;
    }
    std::array<int, 8> input{};
    std::array<int, 8> committed{};
    int pos = 0, launches = 0;
    int expected_anchor = 0;
    int eos = -1;
    bool capacity = true;
    ls_q4::Distribution dist;

    ls_q4::RepairRound verify(const int *win, int size, int *out, bool repair,
                              const LsQ4Sampling *sampling = nullptr) {
        ls_q4::RepairRound r;
        std::mt19937_64 rng(sampling ? sampling->seed : 0);
        assert(ls_q4::verify_linear(win, size, out, repair, r,
            [&](const int *ids, int rows) {
                assert(ids[0] == expected_anchor);
                std::copy_n(ids, rows, input.begin());
                ++launches;
                return true;
            },
            [&](int row, int &tok) {
                if (!sampling) tok = greedy(input[row]);
                else {
                    const auto lg = logits(input[row]);
                    assert(ls_q4::distribution(lg.data(), *sampling, dist));
                    tok = static_cast<int>(ls_q4::draw(dist, rng));
                }
                return true;
            },
            [&](int n, int next) {
                std::copy_n(input.begin(), n, committed.begin() + pos);
                pos += n;
                expected_anchor = next;
                return true;
            },
            [&](int) { return capacity; }, [&](int id) { return id == eos; }));
        assert(pos == r.emitted);
        assert(committed[0] == win[0]);
        assert(std::equal(committed.begin() + 1, committed.begin() + pos, out));
        assert(expected_anchor == out[r.emitted - 1]);
        return r;
    }
};

static void greedy_paths() {
    const int win[]{0, 1, 0, 3, 4, 7, 6};
    int out[8];
    Target off, on;
    const auto base = off.verify(win, 7, out, false);
    assert(base.emitted == 2 && base.rows == 7 && base.repaired_at == 0);
    const auto repaired = on.verify(win, 7, out, true);
    assert(repaired.emitted == 5 && repaired.repaired_at == 2 && repaired.rows == 12 && on.launches == 2);
    assert((std::array<int, 5>{1, 2, 3, 4, 5} == std::array<int, 5>{out[0], out[1], out[2], out[3], out[4]}));

    const int full_after[]{0, 1, 0, 3, 4};
    Target full;
    const auto done = full.verify(full_after, 5, out, true);
    assert(done.emitted == 5 && done.repaired_at == 2 && out[4] == 5);
    const int first_miss[]{0, 7, 2, 3};
    const int last_miss[]{0, 1, 0};
    const int all_match[]{0, 1, 2, 3};
    for (const auto *ids : {first_miss, last_miss, all_match}) {
        Target skip;
        const auto r = skip.verify(ids, ids == last_miss ? 3 : 4, out, true);
        assert(!r.repaired_at && skip.launches == 1);
    }
    Target blocked, eos, early_eos;
    blocked.capacity = false;
    eos.eos = 2; // correction is terminal
    early_eos.eos = 1; // matched proposal is terminal
    assert(!blocked.verify(win, 7, out, true).repaired_at && blocked.launches == 1);
    assert(!eos.verify(win, 7, out, true).repaired_at && eos.launches == 1);
    assert(early_eos.verify(win, 7, out, true).emitted == 1 && early_eos.launches == 1);
}

static void exact_top_p() {
    const int win[]{0, 1, 0, 3, 4, 5, 6, 7};
    for (const double p : {.60, .95, 1.0}) {
        int retried = 0, recovered = 0, retried_miss = 0;
        for (uint64_t seed = 0; seed < 4096; ++seed) {
            const LsQ4Sampling params{1, p, seed, Target::vocab};
            Target target;
            int out[8];
            const auto r = target.verify(win, 8, out, true, &params);
            // Stronger than frequency checks: every committed token must
            // equal the serial top-p sampler at the same RNG draw, with
            // logits conditioned on the repaired history.
            std::mt19937_64 rng(seed);
            ls_q4::Distribution d;
            int last = win[0];
            for (int i = 0; i < r.emitted; ++i) {
                const auto lg = Target::logits(last);
                assert(ls_q4::distribution(lg.data(), params, d));
                last = static_cast<int>(ls_q4::draw(d, rng));
                assert(out[i] == last);
            }
            if (r.repaired_at) {
                assert(target.launches == 2);
                ++retried;
                recovered += r.emitted - static_cast<int>(r.repaired_at) - 1;
                retried_miss += r.emitted == static_cast<int>(r.repaired_at) + 1;
            }
        }
        assert(retried > 0 && recovered > 0 && retried_miss > 0);
    }
}

struct Measurement {
    double elapsed;
    int accepted, emitted, rows, repairs;
};

static Measurement measure(bool on, bool sampled) {
    constexpr int rounds = 10000;
    const int wins[][8]{{0, 1, 0, 3, 4, 5, 6, 7}, {0, 1, 2, 3, 4, 5, 6, 7}, {0, 7, 2, 3, 4, 5, 6, 7}};
    Measurement m{};
    Target target;
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < rounds; ++i) {
        target.pos = target.launches = target.expected_anchor = 0;
        const LsQ4Sampling params{1, .6, static_cast<uint64_t>(i), Target::vocab};
        int out[8];
        const auto r = target.verify(wins[i % 3], 8, out, on, sampled ? &params : nullptr);
        m.repairs += r.repaired_at != 0;
        m.accepted += r.emitted - 1 - (r.repaired_at != 0);
        m.emitted += r.emitted;
        m.rows += r.rows;
    }
    m.elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return m;
}

int main(int argc, char **argv) {
    greedy_paths();
    exact_top_p();
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
        std::puts("Synthetic causal fixture; 10,000 rounds/arm, each line in ABBA order. No GPU/model claim.");
        for (const bool sampled : {false, true}) {
            for (int block = 0; block < 5; ++block) {
                for (const bool on : {false, true, true, false}) {
                    const auto m = measure(on, sampled);
                    std::printf("%s block=%d repair=%d AL=%.4f verify_us/round=%.3f tok/s=%.0f rows=%d repairs=%d\n",
                                sampled ? "top-p" : "greedy", block + 1, on, m.accepted / 10000.0,
                                m.elapsed * 100.0, m.emitted / m.elapsed, m.rows, m.repairs);
                }
            }
        }
    }
    std::puts("Exact DFlash internal-repair oracles passed");
}
