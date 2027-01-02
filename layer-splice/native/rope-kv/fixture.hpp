#pragma once

#include "plan.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace ls::rope_kv::test {

inline void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

inline KvU32 f32_bits(float x) {
    KvU32 bits;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

inline float from_half(KvU16 x) {
    int exp = (x >> 10) & 31, mant = x & 1023;
    float value = exp ? std::ldexp(float(1024 + mant), exp - 25) : std::ldexp(float(mant), -24);
    return x & 0x8000 ? -value : value;
}

inline KvU16 to_half(float x) {
    // The fixtures and their rotations are finite and in range. Round via
    // frexp/ldexp rather than using either device's conversion or bit packing.
    float mag = std::abs(x);
    unsigned sign = std::signbit(x) ? 0x8000u : 0u;
    if (mag < std::ldexp(1.f, -14)) return KvU16(sign + unsigned(std::nearbyint(std::ldexp(mag, 24))));
    int exp;
    float frac = std::frexp(mag, &exp);
    unsigned sig = unsigned(std::nearbyint(std::ldexp(frac, 11)));
    return KvU16(sign + unsigned(exp + 13) * 1024u + sig);
}

inline float fp8_value(unsigned code) {
    unsigned exp = code >> 3, mant = code & 7;
    return exp ? std::ldexp(1.f + mant / 8.f, int(exp) - 7) : std::ldexp(float(mant), -9);
}

inline unsigned oracle_fp8(float x) {
    static const auto values = [] {
        std::array<float, 127> a{};
        for (unsigned i = 0; i < a.size(); ++i) a[i] = fp8_value(i);
        return a;
    }();
    const unsigned sign = std::signbit(x) ? 128u : 0u;
    float mag = std::abs(x);
    auto it = std::lower_bound(values.begin(), values.end(), mag);
    if (it == values.end()) return sign | 126u;
    unsigned hi = unsigned(it - values.begin());
    if (!hi) return sign;
    float above = values[hi] - mag, below = mag - values[hi - 1];
    return sign | ((below < above || (below == above && (hi & 1))) ? hi - 1 : hi);
}

struct Fixture {
    Shape s;
    std::vector<KvU16> k, v;
    std::vector<KvAngle> angles;
    std::vector<KvU32> slots;
    std::vector<KvScale> scales;
    static constexpr std::uint8_t untouched = 0xa5;

    explicit Fixture(Shape shape) : s(shape), k(std::size_t(s.tokens) * s.heads * s.dim), v(k.size()),
        angles(std::size_t(s.tokens) * (s.rotary / 2)), slots(s.tokens), scales(s.heads) {
        KvU32 seed = 0x2fa18u;
        const auto next = [&] {
            seed = 1664525u * seed + 1013904223u;
            return to_half(float(int((seed >> 8) % 2049) - 1024) / 128.f);
        };
        for (auto &u : k) u = next();
        for (auto &u : v) u = next();
        for (KvU32 t = 0; t < s.tokens; ++t) {
            slots[t] = (s.tokens - 1 - t) * 2 + 1; // reverse scatter; leave every even slot untouched
            for (KvU32 j = 0; j < s.rotary / 2; ++j) {
                float theta = float(((t * 37u) % 3907u + 1u) * ((j * 5u) % 13u + 1u)) * 0.0097f;
                angles[std::size_t(t) * (s.rotary / 2) + j] = {std::cos(theta), std::sin(theta)};
            }
        }
        for (KvU32 h = 0; h < s.heads; ++h) {
            scales[h] = {std::ldexp(1.f, int(h % 3) - 1), std::ldexp(1.f, -int(h % 3))};
        }
        // Exact quantization ties, a zero block and a value that must survive
        // untouched (V never sees RoPE). Other rows exercise arbitrary angles.
        std::fill_n(k.begin(), s.dim, KvU16(0));
        std::fill_n(v.begin(), 32, KvU16(0));
        const std::array<float, 6> q8{127.f, -127.f, 0.5f, -0.5f, 1.5f, -1.5f};
        const std::array<float, 6> fp8{512.f, -448.f, 1.0625f, 1.1875f, 0x1p-10f, -0.f};
        const auto &edge = s.format == Format::q8_0 ? q8 : fp8;
        std::transform(edge.begin(), edge.end(), v.begin(), to_half);
    }
};

struct Planes {
    std::vector<std::uint8_t> k, v;
};

inline Planes oracle(const Fixture &f, Plan p) {
    const auto [tokens, heads, dim, rotary, cache_tokens, format, order] = f.s;
    Planes result{std::vector<std::uint8_t>(p.cache_rows() * p.row_bytes(), Fixture::untouched), {}};
    result.v = result.k;
    std::vector<float> key(dim), value(dim);
    for (KvU32 t = 0; t < tokens; ++t) {
        for (KvU32 h = 0; h < heads; ++h) {
            const std::size_t begin = (std::size_t(t) * heads + h) * dim;
            const std::size_t target = (std::size_t(f.slots[t]) * heads + h) * p.row_bytes();
            for (KvU32 i = 0; i < dim; ++i) {
                key[i] = from_half(f.k[begin + i]);
                value[i] = from_half(f.v[begin + i]);
            }
            for (KvU32 j = 0; j < rotary / 2; ++j) {
                const auto i0 = order == Order::split_half ? j : j * 2;
                const auto i1 = order == Order::split_half ? j + rotary / 2 : j * 2 + 1;
                const float a = key[i0], b = key[i1];
                const KvAngle w = f.angles[std::size_t(t) * (rotary / 2) + j];
                key[i0] = from_half(to_half(std::fma(-b, w.sin, a * w.cos)));
                key[i1] = from_half(to_half(std::fma(a, w.sin, b * w.cos)));
            }
            const auto write = [&](const auto &xs, std::uint8_t *dst, float mul) {
                if (format == Format::fp8_e4m3fn) {
                    for (KvU32 i = 0; i < dim; ++i) dst[i] = std::uint8_t(oracle_fp8(xs[i] * mul));
                    return;
                }
                for (KvU32 start = 0; start < dim; start += 32, dst += 34) {
                    float amax = 0;
                    for (KvU32 i = 0; i < 32; ++i) amax = std::max(amax, std::abs(xs[start + i]));
                    const float scale = amax / 127.f, inv = scale ? 1.f / scale : 0.f;
                    const auto bits = to_half(scale);
                    dst[0] = std::uint8_t(bits);
                    dst[1] = std::uint8_t(bits >> 8);
                    for (KvU32 i = 0; i < 32; ++i) dst[2 + i] = std::uint8_t(int(std::round(xs[start + i] * inv)));
                }
            };
            write(key, result.k.data() + target, f.scales[h].k_inv);
            write(value, result.v.data() + target, f.scales[h].v_inv);
        }
    }
    return result;
}

inline void equal_planes(const Planes &actual, const Planes &expected, const char *arm) {
    const auto check = [arm](const auto &a, const auto &b, const char *plane) {
        require(a.size() == b.size(), "wrong cache size");
        auto mismatch = std::mismatch(a.begin(), a.end(), b.begin());
        if (mismatch.first != a.end())
            throw std::runtime_error(std::string(arm) + " " + plane + " byte " +
                std::to_string(mismatch.first - a.begin()) + ": " +
                std::to_string(*mismatch.first) + " != " + std::to_string(*mismatch.second));
    };
    check(actual.k, expected.k, "K");
    check(actual.v, expected.v, "V");
}

} // namespace ls::rope_kv::test
