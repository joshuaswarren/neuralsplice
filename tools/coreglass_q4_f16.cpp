// Measure the SEND_LOGITS conversion from this checkout. Report the actual fp32
// inputs exactly; the pinned Coreglass runner, not this probe, judges rounding.
#include "ls_strata_q4_loop.h"

#include <cstdio>
#include <iterator>

int main() {
    // Two eight-lane blocks on AVX2, then a scalar tail. Exercise both tie
    // directions, signed zero, gradual underflow and the overflow boundary.
    constexpr float inputs[] = {
        0.0f, -0.0f, 1.0f, -2.5f, 0x1.002p0f, 0x1.006p0f, -0x1.002p0f, -0x1.006p0f,
        0x1p-25f, -0x1p-25f, 0x1.8p-24f, 0x1p-14f, 65504.f, 65519.f, 65520.f, -65520.f,
        0x1.002p0f, 0x1.006p0f, -0x1p-25f, 0x1.8p-24f, 65520.f, -0.0f, 1.0f,
    };
    uint16_t bits[std::size(inputs)] = {};
    ls_q4_f16_row(inputs, bits, std::size(inputs));
    for (size_t i = 0; i < std::size(inputs); ++i) {
        std::printf("%a 0x%04x\n", inputs[i], static_cast<unsigned>(bits[i]));
    }
}
