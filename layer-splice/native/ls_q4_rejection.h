// SDK-independent exact categorical sampling and DFlash2 point-mass rejection.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

struct LsQ4Sampling {
    double temperature;
    double top_p;
    uint64_t seed;
    uint32_t vocab;
};

namespace ls_q4 {
struct Distribution {
    std::vector<double> p;
    std::vector<uint32_t> order;
    double sum = 0;
};

inline bool valid(const LsQ4Sampling &s) {
    return s.vocab > 0 && std::isfinite(s.temperature) && s.temperature > 0 && s.temperature <= 2 &&
           std::isfinite(s.top_p) && s.top_p > 0 && s.top_p <= 1;
}

inline double half_logit(uint16_t bits) {
    // The fp16 significand is at most 11 bits, so this power-of-two
    // multiply is exact in double for all finite inputs, even subnormals.
    static constexpr double scale[] = {
        0x1p-24, 0x1p-24, 0x1p-23, 0x1p-22, 0x1p-21, 0x1p-20, 0x1p-19, 0x1p-18,
        0x1p-17, 0x1p-16, 0x1p-15, 0x1p-14, 0x1p-13, 0x1p-12, 0x1p-11, 0x1p-10,
        0x1p-9,  0x1p-8,  0x1p-7,  0x1p-6,  0x1p-5,  0x1p-4,  0x1p-3,  0x1p-2,
        0x1p-1,  0x1p0,   0x1p1,   0x1p2,   0x1p3,   0x1p4,   0x1p5,
    };
    const uint32_t e = (bits >> 10) & 31, m = bits & 1023;
    const double x = e == 31 ? (m ? NAN : INFINITY) : (m + (e ? 1024 : 0)) * scale[e];
    return bits & 0x8000 ? -x : x;
}

// Input logits are IEEE fp16 bit patterns already rounded by the worker. `p`
// and `order` are retained scratch across rows; only the unpadded vocab counts.
inline bool distribution(const uint16_t *bits, const LsQ4Sampling &s, Distribution &d) {
    if (!bits || !valid(s)) return false;
    d.p.resize(s.vocab);
    double max = -INFINITY;
    for (uint32_t i = 0; i < s.vocab; ++i) {
        const double x = half_logit(bits[i]);
        d.p[i] = x;
        if (std::isnan(x)) return false;
        max = std::max(max, x);
    }
    if (!std::isfinite(max)) return false;
    d.sum = 0;
    for (double &w : d.p) d.sum += w = std::exp((w - max) / s.temperature);
    if (!(d.sum > 0) || !std::isfinite(d.sum)) return false;
    if (s.top_p < 1) {
        const double floor = (1 - s.top_p) * d.sum / static_cast<double>(s.vocab);
        d.order.clear();
        for (uint32_t i = 0; i < s.vocab; ++i) {
            if (d.p[i] >= floor) d.order.push_back(i);
            else d.p[i] = 0;
        }
        std::sort(d.order.begin(), d.order.end(), [&](uint32_t a, uint32_t b) {
            return d.p[a] > d.p[b] || (d.p[a] == d.p[b] && a < b);
        });
        double mass = 0;
        size_t keep = 0;
        do { mass += d.p[d.order[keep++]]; } while (keep < d.order.size() && mass < s.top_p * d.sum);
        for (size_t i = keep; i < d.order.size(); ++i) d.p[d.order[i]] = 0;
        d.sum = mass;
    }
    return true;
}

inline uint32_t draw(const Distribution &d, std::mt19937_64 &rng) {
    const double r = std::generate_canonical<double, 53>(rng) * d.sum;
    double acc = 0;
    uint32_t last = 0;
    for (uint32_t i = 0; i < d.p.size(); ++i) {
        if (d.p[i] == 0) continue;
        last = i;
        acc += d.p[i];
        if (r < acc) return i;
    }
    return last;
}

// For q = delta(draft), the draft's CDF interval has length p(draft).
// Outside it, U selects i != draft with conditional probability p(i)/(1-p(draft)).
// One uniform per row keeps the same seed valid when a draft row becomes the bonus.
inline bool accept_point_mass(const Distribution &d, uint32_t draft, std::mt19937_64 &rng, uint32_t &sample) {
    sample = draw(d, rng);
    return sample == draft;
}

// The first rejection invalidates all later conditionals, including the bonus.
template<class Row>
int sample_rows(const int *draft, int count, int *out, std::mt19937_64 &rng, Distribution &target, Row row) {
    for (int j = 0; j <= count; ++j) {
        if (!row(j)) return 0;
        if (j == count) {
            out[j] = static_cast<int>(draw(target, rng));
            return j + 1;
        }
        if (static_cast<uint32_t>(draft[j]) >= target.p.size()) return 0;
        uint32_t sample;
        const bool accepted = accept_point_mass(target, draft[j], rng, sample);
        out[j] = static_cast<int>(sample);
        if (!accepted) return j + 1;
    }
    return 0;
}
} // namespace ls_q4
