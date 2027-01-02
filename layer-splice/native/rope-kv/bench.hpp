#pragma once

#include "fixture.hpp"
#include <iomanip>
#include <iostream>
#include <string_view>

namespace ls::rope_kv::test {

inline double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    const auto mid = samples.size() / 2;
    return samples.size() % 2 ? samples[mid] : (samples[mid - 1] + samples[mid]) / 2.0;
}

// A backend session owns resident buffers. submit_read resets both outputs,
// submits the actual planner path and returns raw bytes; time_ns measures
// only queued device work (not allocation, CPU oracle or readback).
template<class MakeSession>
int run(std::string_view backend, bool bench, bool baseline_only, Caps caps, MakeSession make) {
    for (auto format : {Format::q8_0, Format::fp8_e4m3fn}) {
        for (auto order : {Order::interleaved, Order::split_half}) {
            for (KvU32 n : (bench ? std::array<KvU32, 4>{1, 32, 256, 2048} : std::array<KvU32, 4>{1, 3, 17, 65})) {
                const KvU32 dim = n == 3 ? 64 : n == 17 ? 96 : n == 65 ? 256 : 128;
                const KvU32 rotary = n <= 1 ? dim : dim / 2;
                Shape shape{n, n <= 3 ? 3u : 8u, dim, rotary, n * 2, format, order};
                const auto staged = plan(shape, caps, Intent::measure_staged);
                const auto fused = plan(shape, caps, Intent::measure_fused);
                require(staged.path == Path::staged && fused.path == Path::fused, "candidate geometry not supported");
                Fixture fixture(shape);
                auto session = make(fixture, staged);
                const auto reference = oracle(fixture, staged);
                equal_planes(session.submit_read(staged), reference, "staged vs CPU");
                if (!baseline_only) equal_planes(session.submit_read(fused), reference, "fused vs CPU");

                if (!bench) continue;
                constexpr int iterations = 16;
                (void)session.time_ns(staged, iterations);
                if (!baseline_only) (void)session.time_ns(fused, iterations);
                std::vector<double> baseline, candidate;
                for (int q = 0; q < 5; ++q) {
                    baseline.push_back(session.time_ns(staged, iterations));
                    if (!baseline_only) {
                        candidate.push_back(session.time_ns(fused, iterations));
                        candidate.push_back(session.time_ns(fused, iterations));
                    }
                    baseline.push_back(session.time_ns(staged, iterations));
                }
                auto fmt = format == Format::q8_0 ? "q8_0" : "e4m3fn";
                auto layout = order == Order::interleaved ? "interleaved" : "split_half";
                std::cout << backend << ',' << fmt << ',' << layout << ',' << n << ',' << shape.heads << ','
                          << dim << ',' << rotary << ',' << std::fixed << std::setprecision(2) << median(baseline);
                if (baseline_only) std::cout << ",,0,";
                else std::cout << ',' << median(candidate) << ',' << fused.avoided_scratch_traffic() << ',';
                std::cout << staged.fused_payload_bytes() + staged.avoided_scratch_traffic() << ','
                          << (baseline_only ? 0 : fused.fused_payload_bytes()) << '\n';
            }
        }
    }
    if (!bench) std::cout << backend << " raw K/V bytes match independent CPU reference\n";
    return 0;
}

inline void csv_header() {
    std::cout << "backend,format,order,tokens,heads,head_dim,rotary_dim,staged_ns,fused_ns,"
                 "eliminated_scratch_bytes,staged_payload_bytes,fused_payload_bytes\n";
}

} // namespace ls::rope_kv::test
