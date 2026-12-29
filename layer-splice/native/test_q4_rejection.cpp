#include "ls_q4_rejection.h"
#include <cassert>
#include <cmath>
#include <cstdio>

static void exhaustive_half_decode() {
    for (uint32_t bits = 0; bits < 65536; ++bits) {
        const unsigned exponent = (bits >> 10) & 31, fraction = bits & 1023;
        const double got = ls_q4::half_logit(static_cast<uint16_t>(bits));
        if (exponent == 31 && fraction != 0) {
            assert(std::isnan(got));
            continue;
        }
        double want = exponent == 31 ? INFINITY :
            std::ldexp(fraction + (exponent ? 1024.0 : 0.0), exponent ? int(exponent) - 25 : -24);
        if (bits & 0x8000) want = -want;
        assert(got == want && std::signbit(got) == std::signbit(want));
    }
}

static void frequencies_and_repeatability() {
    const uint16_t logits[] = {0x0000, 0x0000};
    LsQ4Sampling s{1.0, 1.0, 71, 2};
    ls_q4::Distribution d;
    assert(ls_q4::distribution(logits, s, d));
    std::mt19937_64 a(s.seed), b(s.seed);
    int count = 0;
    for (int i = 0; i < 50000; ++i) {
        const uint32_t x = ls_q4::draw(d, a);
        assert(x == ls_q4::draw(d, b));
        count += x == 0;
    }
    assert(std::abs(count / 50000.0 - .5) < .012);
}

static void residual_and_point_mass() {
    const uint16_t logits[] = {0x3c00, 0x0000, 0xbc00};
    LsQ4Sampling s{1.0, 1.0, 7, 3};
    ls_q4::Distribution d;
    assert(ls_q4::distribution(logits, s, d));
    std::mt19937_64 rng(2);
    int accepted = 0, residual1 = 0, residual2 = 0;
    for (int i = 0; i < 40000; ++i) {
        uint32_t tok = 99;
        if (ls_q4::accept_point_mass(d, 0, rng, tok)) ++accepted;
        else { assert(tok != 0); (tok == 1 ? residual1 : residual2)++; }
    }
    const double p0 = d.p[0] / d.sum;
    assert(std::abs(accepted / 40000.0 - p0) < .012);
    assert(residual1 > 0 && residual2 > 0);
    const uint16_t certain[] = {0x3c00};
    LsQ4Sampling one{1.0, 1.0, 1, 1};
    assert(ls_q4::distribution(certain, one, d));
    uint32_t tok;
    assert(ls_q4::accept_point_mass(d, 0, rng, tok) && tok == 0);
}

static void nucleus_validation_and_padded_vocab() {
    const uint16_t logits[] = {0x4000, 0x0000, 0xc000, 0x7c00}; // padded +Inf ignored
    LsQ4Sampling s{1.0, .7, 1, 3};
    ls_q4::Distribution d;
    assert(ls_q4::distribution(logits, s, d));
    assert(d.p[0] > 0 && d.p[1] == 0 && d.p[2] == 0);
    s.top_p = 1.1;
    assert(!ls_q4::distribution(logits, s, d));
    const uint16_t nan[] = {0x7e00};
    s = {1, 1, 1, 1};
    assert(!ls_q4::distribution(nan, s, d));
    const uint16_t neg_inf[] = {0x3c00, 0xfc00};
    const uint16_t all_neg_inf[] = {0xfc00, 0xfc00};
    const uint16_t pos_inf[] = {0x3c00, 0x7c00};
    s = {1, 1, 1, 2};
    assert(ls_q4::distribution(neg_inf, s, d) && d.p[0] == d.sum && d.p[1] == 0);
    assert(!ls_q4::distribution(all_neg_inf, s, d));
    assert(!ls_q4::distribution(pos_inf, s, d));
}

static void conditional_rounds_reject_suffix() {
    const uint16_t first[] = {0x0000, 0x0000};
    const uint16_t second[] = {0x3c00, 0x0000};
    LsQ4Sampling s{1, 1, 2, 2};
    ls_q4::Distribution d0, d1;
    assert(ls_q4::distribution(first, s, d0) && ls_q4::distribution(second, s, d1));
    std::mt19937_64 rng(s.seed);
    uint32_t replacement = 0;
    assert(!ls_q4::accept_point_mass(d0, 0, rng, replacement));
    assert(replacement == 1); // rejected proposal is replaced, never emitted
    const uint32_t follow = ls_q4::draw(d1, rng);
    std::mt19937_64 repeat(s.seed);
    uint32_t replaced = 0;
    assert(!ls_q4::accept_point_mass(d0, 0, repeat, replaced) && replaced == replacement);
    assert(ls_q4::draw(d1, repeat) == follow); // subsequent conditional target row
}

static void joint_distribution() {
    const uint16_t logits[][3] = {{0x3c00, 0, 0xbc00}, {0, 0x3c00, 0xbc00}, {0xbc00, 0, 0x3c00}};
    const double e = std::exp(1.0), z = e + 1 + 1 / e;
    const double p[][3] = {{e / z, 1 / z, 1 / e / z}, {1 / z, e / z, 1 / e / z}, {1 / e / z, 1 / z, e / z}};
    const LsQ4Sampling s{1, 1, 91, 3};
    std::mt19937_64 rng(s.seed), serial(s.seed);
    ls_q4::Distribution target, reference;
    constexpr int trials = 100000;
    for (int draft = 0; draft < 3; ++draft) {
        int counts[3][3] = {};
        for (int i = 0; i < trials; ++i) {
            int out[2];
            const int n = ls_q4::sample_rows(&draft, 1, out, rng, target, [&](int row) {
                return ls_q4::distribution(logits[row ? draft : 0], s, target);
            });
            assert(n == (out[0] == draft ? 2 : 1));
            if (n == 1) {
                assert(ls_q4::distribution(logits[out[0]], s, target));
                out[1] = static_cast<int>(ls_q4::draw(target, rng));
            }
            assert(ls_q4::distribution(logits[0], s, reference));
            assert(out[0] == static_cast<int>(ls_q4::draw(reference, serial)));
            assert(ls_q4::distribution(logits[out[0]], s, reference));
            assert(out[1] == static_cast<int>(ls_q4::draw(reference, serial)));
            counts[out[0]][out[1]]++;
        }
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                assert(std::abs(double(counts[i][j]) / trials - p[0][i] * p[i][j]) < .006);
    }
}

int main() {
    exhaustive_half_decode();
    joint_distribution();
    frequencies_and_repeatability();
    residual_and_point_mass();
    nucleus_validation_and_padded_vocab();
    conditional_rounds_reject_suffix();
    std::puts("q4 rejection sampling tests passed");
}
