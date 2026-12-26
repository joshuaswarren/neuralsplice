#pragma once

#include "fixture.hpp"
#include <iomanip>
#include <iostream>
#include <string_view>

namespace ls::rms_qkv::test {

inline double percentile(std::vector<double> x, bool p95 = false) {
    std::sort(x.begin(), x.end());
    if (p95) return x[std::size_t(std::ceil(x.size() * 0.95)) - 1];
    const auto mid = x.size() / 2;
    return x.size() % 2 ? x[mid] : (x[mid - 1] + x[mid]) / 2;
}

inline constexpr std::array<Shape, 8> parity_shapes{{
    {1, {64, 13, 5, 3, 0.f}},
    {3, {96, 21, 7, 5, 1e-5f}},
    {4, {96, 21, 7, 5, 1e-5f}},
    {5, {128, 17, 9, 7, 1e-5f}},
    {2, {1536, 33, 7, 13, 1e-5f}},
    {8, {1536, 33, 7, 13, 1e-5f}},
    {9, {4096, 25, 9, 7, 1e-5f}},
    {2, {8192, 9, 5, 3, 1e-5f}},
}};
inline constexpr std::array<Shape, 4> timing_shapes{{
    {1, {1536, 1536, 256, 256, 1e-5f}},
    {1, {4096, 4096, 512, 512, 1e-5f}},
    {8, {4096, 4096, 512, 512, 1e-5f}},
    {32, {4096, 4096, 512, 512, 1e-5f}},
}};

// The candidate gets a distinct fill pattern and no normalized scratch. A
// missed write cannot inherit reference bytes or a zero-init convenience.
template<class MakeSession>
int run(std::string_view backend, std::string_view mode, Caps caps, MakeSession make) {
    const bool timing = mode != "--test", control_only = mode == "--baseline";
    if (timing)
        std::cout << "backend,rows,hidden,q,k,v,staged_ns,staged_p95_ns,fused_ns,fused_p95_ns,"
                     "norm_scratch_bytes_eliminated,staged_launches,fused_launches\n";
    const Shape *shapes_begin = timing ? timing_shapes.data() : parity_shapes.data();
    const Shape *shapes_end = shapes_begin + (timing ? timing_shapes.size() : parity_shapes.size());
    for (const Shape *it = shapes_begin; it != shapes_end; ++it) {
        const auto shape = *it;
        const auto staged = plan(shape, caps, Request::control);
        const auto fused = plan(shape, caps, Request::trial);
        check(staged.path == Path::staged && fused.path == Path::fused, "shape is not eligible for the device");
        const bool ties = shape.p.eps == 0.f;
        Fixture fixture(staged, ties);
        auto session = make(fixture, staged);
        const auto a = session.read(staged, 0xa5);
        if (!control_only) {
            const auto b = session.read(fused, 0x5a);
            same_bits(a.words, b.words, "activation codes");
            same_bits(a.scales, b.scales, "activation scales");
            same_bits(a.projection, b.projection, "Q/K/V projection");
        }
        if (!timing) {
            verify_cpu(fixture, a, ties);
            continue;
        }
        constexpr unsigned repetitions = 12;
        (void)session.time_ns(staged, repetitions);
        if (!control_only) (void)session.time_ns(fused, repetitions);
        std::vector<double> control, candidate;
        for (int pair = 0; pair < 5; ++pair) {
            control.push_back(session.time_ns(staged, repetitions));
            if (!control_only) {
                candidate.push_back(session.time_ns(fused, repetitions));
                candidate.push_back(session.time_ns(fused, repetitions));
            }
            control.push_back(session.time_ns(staged, repetitions));
        }
        std::cout << backend << ',' << shape.rows << ',' << shape.p.dim << ',' << shape.p.q << ',' << shape.p.k << ','
                  << shape.p.v << ',' << std::fixed << std::setprecision(2)
                  << percentile(control) << ',' << percentile(control, true) << ',';
        if (!control_only) std::cout << percentile(candidate) << ',' << percentile(candidate, true);
        else std::cout << ',';
        std::cout << ',' << (control_only ? 0 : fused.removed_norm_bytes()) << ',' << staged.launches() << ','
                  << (control_only ? 0 : fused.launches()) << '\n';
    }
    if (!timing) std::cout << backend << " activation scales, packed codes, and Q/K/V output were bit-identical\n";
    return 0;
}

} // namespace ls::rms_qkv::test
