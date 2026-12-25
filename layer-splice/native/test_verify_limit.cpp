#undef NDEBUG
#include "verify_limit.h"

#include <cassert>
#include <cstdio>
#include <initializer_list>

int main() {
    assert(ls_start_verify_limit(true, false, false) == 3);
    assert(ls_start_verify_limit(true, true, true) == 3);   // no layers offloaded: the devices do not matter
    assert(ls_start_verify_limit(false, true, false) == 1);
    assert(ls_start_verify_limit(false, true, true) == 1);  // CUDA beside Vulkan decodes on CUDA0
    assert(ls_start_verify_limit(false, false, true) == 0);
    assert(ls_start_verify_limit(false, false, false) == 1);  // Metal (MTL0), and any GPU without a calibration

    // Which hybrid trunk may try the replay ring: (arch, patched CUDA, patched Vulkan, F16 KV).
    assert(ls_ring_kind("qwen4exp", true, false, true) == LsRing::qwen4);
    assert(ls_ring_kind("qwen4exp", false, true, false) == LsRing::qwen4);
    assert(ls_ring_kind("qwen4exp", false, false, true) == LsRing::none);
    for (const char * gdn : {"qwen35", "qwen35moe"}) {
        assert(ls_ring_kind(gdn, true, false, true) == LsRing::gdn);
        assert(ls_ring_kind(gdn, true, false, false) == LsRing::none);   // int8 KV: rows share one attention launch
        assert(ls_ring_kind(gdn, false, true, true) == LsRing::none);    // Vulkan: not checked for these trunks
        assert(ls_ring_kind(gdn, false, false, true) == LsRing::none);   // a stock backend
    }
    for (const char * other : {"", "qwen3", "qwen3next", "qwen350", "nemotron_h"})
        assert(ls_ring_kind(other, true, true, true) == LsRing::none);

    int tried = 0;
    assert(ls_check_q4_rollback_widths(8, true, [&](int width, int prefix) {
        assert(width == 2 + tried++ && prefix + width == 256);
        return 0;
    }) == 0);
    assert(tried == 7);
    tried = 0;
    // The longest submit can pass while a shorter one corrupts recurrent state.
    assert(ls_check_q4_rollback_widths(8, false, [&](int width, int prefix) {
        assert(width == 2 + tried++ && prefix == 255);
        return width == 4 ? 1 : 0;
    }) == 1);
    assert(tried == 3);
    puts("PASS verify limit");
}
