#pragma once

#include "plan.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ls::rms_qkv::test {

inline void check(bool ok, const char *why) { if (!ok) throw std::runtime_error(why); }

// These fixtures are finite, including signed zero and subnormals. Use
// arithmetic FP16 conversion independent of either device implementation.
inline std::uint16_t half_bits(float x) {
    const float a = std::abs(x);
    const unsigned sign = std::signbit(x) ? 0x8000u : 0u;
    if (a < 0x1p-14f) return std::uint16_t(sign + unsigned(std::nearbyint(std::ldexp(a, 24))));
    int exp;
    float frac = std::frexp(a, &exp);
    return std::uint16_t(sign + unsigned(exp + 13) * 1024u + unsigned(std::nearbyint(std::ldexp(frac, 11))));
}

inline float half_value(std::uint16_t b) {
    const int exp = (b >> 10) & 31, mant = b & 1023;
    const float x = exp ? std::ldexp(float(1024 + mant), exp - 25) : std::ldexp(float(mant), -24);
    return b & 0x8000 ? -x : x;
}

inline int weight_at(std::size_t column, unsigned i) {
    return int(((column * 29 + i * 17 + (i / 7) * (column % 11 + 1)) % 31)) - 15;
}

struct Fixture {
    Plan p;
    std::vector<std::uint16_t> x, gamma;
    std::vector<QkvWord> weights;
    std::vector<float> weight_scales;

    explicit Fixture(Plan p, bool ties = false) : p(p), x(p.elements()), gamma(p.shape.p.dim),
        weights(p.columns() * p.groups() * 8), weight_scales(p.columns() * p.groups()) {
        const auto dim = p.shape.p.dim;
        if (ties) {
            std::fill(x.begin(), x.end(), half_bits(1.f));
            const std::array<float, 5> g{127.f, 0.5f, -0.5f, 1.5f, -1.5f};
            std::transform(g.begin(), g.end(), gamma.begin(), half_bits);
        } else {
            QkvWord state = 0x617876u;
            for (auto &a : x) {
                state = state * 1664525u + 1013904223u;
                a = half_bits(float(int((state >> 16) % 65) - 32) / 32.f);
            }
            for (unsigned i = 0; i < dim; ++i) gamma[i] = half_bits(float(int(i % 29) - 10) / 16.f);
            // Include subnormal inputs without relying on them to set the scale.
            x[1] = 1;
        }
        for (std::size_t col = 0; col < p.columns(); ++col) {
            for (unsigned g = 0; g < p.groups(); ++g) {
                weight_scales[col * p.groups() + g] = float(1 + (col + g * 2) % 7) / 256.f;
                for (unsigned j = 0; j < 8; ++j) {
                    QkvWord word = 0;
                    for (unsigned k = 0; k < 4; ++k)
                        word |= QkvWord(std::uint8_t(weight_at(col, g * 32 + j * 4 + k))) << (k * 8);
                    weights[(col * 8 + j) * p.groups() + g] = word;
                }
            }
        }
    }
};

struct Result {
    std::vector<QkvWord> words;
    std::vector<float> scales, projection;
    explicit Result(Plan p) : words(p.elements() / 4), scales(p.shape.rows * p.groups()),
        projection(p.shape.rows * p.columns()) {}
};

template<class T>
inline void same_bits(const std::vector<T> &a, const std::vector<T> &b, const char *field) {
    check(a.size() == b.size(), "incorrect result length");
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(T)))
            throw std::runtime_error(std::string("staged and fused ") + field + " differ at " + std::to_string(i));
}

inline int unpack_activation(const Result &r, Plan p, unsigned row, unsigned i) {
    const auto g = i / 32, j = (i % 32) / 4;
    auto magnitude = (r.words[(row * 8 + j) * p.groups() + g] >> ((i % 4) * 8)) % 256;
    return magnitude < 128 ? int(magnitude) : int(magnitude) - 256;
}

inline void verify_cpu(const Fixture &f, const Result &actual, bool exact_ties) {
    const Plan p = f.p;
    const auto dim = p.shape.p.dim;
    std::vector<float> norm(dim);
    for (unsigned row = 0; row < p.shape.rows; ++row) {
        const auto base = std::size_t(row) * dim;
        double squared = 0;
        for (unsigned i = 0; i < dim; ++i) {
            const float x = half_value(f.x[base + i]);
            squared += double(x) * x;
        }
        const float rms = 1.f / std::sqrt(float(squared / dim) + p.shape.p.eps);
        for (unsigned i = 0; i < dim; ++i)
            norm[i] = half_value(half_bits((half_value(f.x[base + i]) * rms) * half_value(f.gamma[i])));
        for (unsigned g = 0; g < p.groups(); ++g) {
            float amax = 0;
            for (unsigned i = g * 32; i < (g + 1) * 32; ++i) amax = std::max(amax, std::abs(norm[i]));
            const float scale = amax / 127.f;
            const float got_scale = actual.scales[row * p.groups() + g];
            const float tolerance = exact_ties ? 0.f : 0.001f * scale;
            check(std::abs(got_scale - scale) <= tolerance, "CPU RMS/activation-scale parity");
            const float inv = scale ? 1.f / scale : 0.f;
            for (unsigned i = g * 32; i < (g + 1) * 32; ++i) {
                const auto code = int(std::round(norm[i] * inv));
                check(std::abs(unpack_activation(actual, p, row, i) - code) <= (exact_ties ? 0 : 1),
                      "CPU RMS/quantization parity");
            }
        }
        for (std::size_t col = 0; col < p.columns(); ++col) {
            // Reconstruct the dot independently from signed weights and the
            // checked activation, not from the shader's packed int-dot code.
            double expected = 0, magnitude = 0;
            for (unsigned g = 0; g < p.groups(); ++g) {
                int dot = 0;
                for (unsigned i = g * 32; i < (g + 1) * 32; ++i)
                    dot += unpack_activation(actual, p, row, i) * weight_at(col, i);
                const double contribution = dot * double(actual.scales[row * p.groups() + g]) *
                    f.weight_scales[col * p.groups() + g];
                expected += contribution;
                magnitude += std::abs(contribution);
            }
            const float output = actual.projection[row * p.columns() + col];
            check(std::abs(double(output) - expected) <= 2e-6 * magnitude, "CPU Q/K/V projection parity");
        }
    }
}

} // namespace ls::rms_qkv::test
