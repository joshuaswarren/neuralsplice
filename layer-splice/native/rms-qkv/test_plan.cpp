#include "fixture.hpp"
#include <iostream>

using namespace ls::rms_qkv;
using namespace ls::rms_qkv::test;

static void dispatch_and_traffic() {
    Shape s{3, {96, 13, 5, 3, 1e-5f}};
    Caps caps{32, 256, norm_shared_bytes};
    const Plan normal = plan(s, caps), trial = plan(s, caps, Request::trial);
    check(normal.path == Path::staged && trial.path == Path::fused, "uncalibrated dispatch policy");
    check(trial.groups() == 3 && trial.columns() == 21 && trial.tiles() == 3, "quantized Q/K/V tile geometry");
    check(normal.norm_scratch_bytes() == 576 && trial.norm_scratch_bytes() == 0 && trial.removed_norm_bytes() == 1152,
          "FP16 scratch accounting");
    check(normal.launches() == 3 && trial.launches() == 2, "work submission accounting");
    caps.fused_qualified = true;
    check(plan(s, caps).path == Path::fused && plan(s, caps, Request::control).path == Path::staged,
          "qualified dispatch and explicit reference");
    check(plan(s, {64, 256, norm_shared_bytes, true}).path == Path::engine, "incompatible SIMD width");
    check(plan(s, {32, 128, norm_shared_bytes, true}).path == Path::engine, "incompatible threadgroup limit");
    check(plan(s, {32, 256, norm_shared_bytes - 1, true}).path == Path::engine, "insufficient shared memory");
    s.p.dim = 8192;
    check(plan(s, caps).path == Path::fused, "supported maximum hidden size");
    s.p.dim += 32;
    check(plan(s, caps).path == Path::engine, "unsupported larger hidden size");
}

static void packed_ties_and_cpu_reference() {
    const auto p = plan({1, {64, 13, 5, 3, 0.f}}, {32, 256, norm_shared_bytes});
    Fixture f(p, true);
    const auto word = qkv_pack(127, 1, QkvWord(-1), 2);
    check(word == 0x02ff017fu, "signed low-byte-first word");
    check(qkv_dot4(word, 0xfe01ff01u) == 121, "signed four-lane dot");
    // Extreme int8 corners: (-128)*(-128)*4 = 65536 (exceeds int16 max 32767
    // in sum, but each individual lane product 16384 fits in int16).
    check(qkv_dot4(0x80808080u, 0x80808080u) == 65536, "max positive int8x4 dot");
    check(qkv_dot4(0x80808080u, 0x7f7f7f7fu) == -65024, "max negative int8x4 dot");
    check(qkv_dot4(0x7f7f7f7fu, 0x7f7f7f7fu) == 64516, "max 127*127 int8x4 dot");
    Result result(p);
    result.words[0] = word;
    result.words[2] = 0xfeu;  // second word of block zero, not block one
    result.scales[0] = 1;
    for (std::size_t col = 0; col < p.columns(); ++col) {
        const int sum = 127 * weight_at(col, 0) + weight_at(col, 1) - weight_at(col, 2) +
                        2 * weight_at(col, 3) - 2 * weight_at(col, 4);
        result.projection[col] = float(sum) * f.weight_scales[col * 2];
    }
    verify_cpu(f, result, true);
    auto bad = result;
    bad.words[2] = 0x02u; // flip the -1.5 tie in one lane
    bool rejected = false;
    try { verify_cpu(f, bad, true); }
    catch (const std::runtime_error &) { rejected = true; }
    check(rejected, "the CPU oracle must reject changed activation bytes");
    bad = result;
    bad.scales[1] = -0.f;
    rejected = false;
    try { same_bits(result.scales, bad.scales, "zero scale"); }
    catch (const std::runtime_error &) { rejected = true; }
    check(rejected, "bit-parity must not treat signed zeros as identical");
}

int main() try {
    dispatch_and_traffic();
    packed_ties_and_cpu_reference();
    std::cout << "RMS/QKV dispatcher and packing oracle passed\n";
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
