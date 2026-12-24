#include "qualia_q4_layout.h"

#include <cassert>
#include <cstdio>
#include <initializer_list>

using namespace ls_qualia_q4;

int main() {
    alignas(16) unsigned char weights[16]{};
    alignas(16) float x[8]{}, y[8]{};
    assert(valid_buffers(weights, x, y, 256, 16));
    assert(!valid_buffers(weights + 1, x, y, 256, 16));
    assert(!valid_buffers(weights, x + 1, y, 256, 16));
    assert(!valid_buffers(weights, x, nullptr, 256, 16));
    assert(!valid_buffers(weights, nullptr, y, 256, 16));
    assert(!valid_buffers(nullptr, x, y, 256, 16));
    assert(!valid_buffers(weights, x, y, 0, 16));
    assert(!valid_buffers(weights, x, y, -256, 16));
    assert(!valid_buffers(weights, x, y, 257, 16));
    assert(!valid_buffers(weights, x, y, 256, 0));
    assert(!valid_buffers(weights, x, y, 256, 17));
    assert(supported_arch(8, 0));
    assert(!supported_arch(8, 6));
    assert(!supported_arch(7, 5));
    assert(!supported_arch(9, 0));

    for (Format format : {Format::q4_k, Format::compact_q4, Format::iq4_xs}) {
        for (int m = 0; m <= 17; ++m) {
            int calls = 0;
            const int result = dispatch(format, m, [&](auto fmt, auto width) {
                ++calls;
                assert(fmt.value == format);
                assert(width.value == m);
                constexpr Format f = decltype(fmt)::value;
                constexpr int cols = decltype(width)::value;
                static_assert(block_bytes<f> == (f == Format::iq4_xs ? 136 : 144));
                static_assert(nibble_offset<f> + 128 == block_bytes<f>);
                bool seen[256]{};
                for (int slot = 0; slot < 16; ++slot) {
                    for (int j = 0; j < 16; ++j) {
                        const int byte = 8 * slot + j / 2;
                        const int k = slot_index<f>(slot, j);
                        const int expected = f == Format::q4_k
                            ? 64 * (byte / 32) + byte % 32 + 32 * (j % 2)
                            : 32 * (byte / 16) + byte % 16 + 16 * (j % 2);
                        assert(k == expected && !seen[k]);
                        seen[k] = true;
                        for (int v = 0; v < cols / 4; ++v) {
                            const int shared_index = (j * (cols / 4) + v) * 16 + slot;
                            assert((activation_offset<f, cols>(shared_index) == expected * cols + 4 * v));
                        }
                    }
                }
                return 7;
            }, -1);
            const bool supported = m == 4 || m == 8 || m == 16;
            assert(calls == int(supported));
            assert(result == (supported ? 7 : -1));
        }
    }
    assert(dispatch(static_cast<Format>(99), 4, [](auto, auto) { return 7; }, -1) == -1);

    const unsigned char scales[12] = {0x41, 0x82, 0xc3, 0x04, 0xc5, 0x86, 0x47, 0x08, 0x91, 0x82, 0x73, 0x64};
    const int expected_scale[8] = {1, 2, 3, 4, 17, 34, 51, 4};
    const int expected_min[8] = {5, 6, 7, 8, 57, 40, 23, 6};
    for (int group = 0; group < 8; ++group) {
        const auto [scale, min] = q4_k_scale(scales, group);
        assert(scale == expected_scale[group] && min == expected_min[group]);
    }
    const int levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (unsigned i = 0; i < 16; ++i) assert(iq4_nl(i) == levels[i]);
    std::puts("PASS Qualia Q4 dispatch and layout");
}
