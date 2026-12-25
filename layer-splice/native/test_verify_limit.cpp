#undef NDEBUG
#include "verify_limit.h"

#include <cassert>
#include <cstdio>

int main() {
    assert(ls_start_verify_limit(true, false, false) == 3);
    assert(ls_start_verify_limit(true, true, true) == 3);   // no layers offloaded: the devices do not matter
    assert(ls_start_verify_limit(false, true, false) == 1);
    assert(ls_start_verify_limit(false, true, true) == 1);  // CUDA beside Vulkan decodes on CUDA0
    assert(ls_start_verify_limit(false, false, true) == 0);
    assert(ls_start_verify_limit(false, false, false) == 1);  // Metal (MTL0), and any GPU without a calibration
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
