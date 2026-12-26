#include "fixture.hpp"
#include <iostream>
#include <limits>

using namespace ls::rope_kv;
using namespace ls::rope_kv::test;

static void mapping_and_dispatch() {
    Shape s{2, 3, 96, 48, 8, Format::q8_0, Order::split_half};
    Caps caps{32, 256, true, false};
    auto staged = plan(s, caps);
    auto fused = plan(s, caps, Intent::measure_fused);
    require(staged.path == Path::staged && fused.path == Path::fused, "uncalibrated path selection");
    require(staged.rows() == 6 && staged.cache_rows() == 24 && staged.row_bytes() == 102, "Q8 cache strides");
    require(staged.scratch_bytes() == 1152 && !fused.scratch_bytes(), "global scratch accounting");
    require(fused.avoided_scratch_traffic() == 2304 && fused.fused_payload_bytes() == 3528, "payload accounting");
    require(kv_pair_first(fused.params(), 23) == 23 && kv_pair_second(fused.params(), 23) == 47, "partial split half");
    caps.fused_qualified = true;
    require(plan(s, caps).path == Path::fused, "qualified path selection");
    require(plan(s, caps, Intent::measure_staged).path == Path::staged, "explicit reference path");
    s.order = Order::interleaved;
    s.format = Format::fp8_e4m3fn;
    fused = plan(s, caps);
    require(fused.row_bytes() == 96 && fused.params().fp8 == 1 && fused.fused_payload_bytes() == 3456,
            "FP8 cache strides");
    require(kv_pair_first(fused.params(), 23) == 46 && kv_pair_second(fused.params(), 46) == 47, "interleaved pair");
    require(plan(s, {64, 256, true, true}).path == Path::engine, "SIMD width compatibility");
    require(plan(s, {32, 64, true, true}).path == Path::engine, "threadgroup compatibility");
    require(plan(s, {32, 256, false, true}).path == Path::engine, "overlapping writes cannot fuse");
    s.rotary = 47;
    require(plan(s, caps, Intent::measure_fused).path == Path::engine, "odd rotary tail cannot fuse");
}

static void exhaustive_fp8_boundaries() {
    const auto compare = [](float x) { require(kv_e4m3(f32_bits(x)) == oracle_fp8(x), "FP8 bit rounding"); };
    for (unsigned code = 0; code < 126; ++code) {
        const float v = fp8_value(code), next = fp8_value(code + 1);
        const float mid = (v + next) * 0.5f;
        for (float x : {v, std::nextafter(mid, v), mid, std::nextafter(mid, next), next}) {
            compare(x);
            compare(-x);
        }
    }
    for (unsigned bits = 0; bits < 0x7c00; ++bits) {
        const float x = from_half(KvU16(bits));
        compare(x);
        compare(-x);
    }
    compare(65000.f);
    compare(-std::numeric_limits<float>::infinity());
    require(kv_e4m3(f32_bits(-0.f)) == 0x80u, "FP8 negative zero");
}

static void q8_bytes_and_scatter() {
    Fixture f({2, 2, 64, 32, 4, Format::q8_0, Order::interleaved});
    auto p = plan(f.s, {32, 256, true, true});
    const auto result = oracle(f, p);
    const auto first = std::size_t(f.slots[0]) * f.s.heads * p.row_bytes();
    const std::vector<std::uint8_t> bytes{0x00, 0x3c, 127, 129, 1, 255, 2, 254};
    require(std::equal(bytes.begin(), bytes.end(), result.v.begin() + first), "Q8 scale or half-away codes");
    require(std::all_of(result.k.begin() + first, result.k.begin() + first + p.row_bytes(),
                       [](auto byte) { return byte == 0; }), "zero Q8 block");
    require(std::all_of(result.v.begin(), result.v.begin() + f.s.heads * p.row_bytes(),
                       [](auto byte) { return byte == Fixture::untouched; }), "untouched destination slots");
}

int main() try {
    mapping_and_dispatch();
    exhaustive_fp8_boundaries();
    q8_bytes_and_scatter();
    std::cout << "planner, FP8 conversion and Q8 oracle checks passed\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
