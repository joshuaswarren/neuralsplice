#pragma once

#include "quant_verify.hpp"

#include <array>
#include <algorithm>
#include <span>

namespace ls::quant_verify::test {

struct Pick { unsigned col; float weight; };

// Deliberately hand-packed, independent of the shader's bit arithmetic. A
// one-hot activation selects an exact half-representable weight from each row.
inline std::span<const Pick> golden(Format f, std::uint8_t *p, std::size_t bytes) {
    std::fill_n(p, bytes, 0);
    switch (f) {
    case Format::q4_k: {
        // d = .5, dmin = .25. Include g>=4 scale and min upper bits.
        p[1] = 0x38;
        p[3] = 0x34;
        p[4] = 0x83; // group 0 scale 3; upper bits of g4's scale are 2
        p[5] = 2;
        p[8] = 0x45; // group 0 min 5; upper bits of g4's min are 1
        p[9] = 1;
        p[12] = 0x72; // g4 scale 34, min 23
        p[16] = 0xc7;
        p[16 + 64 + 3] = 9;
        static constexpr std::array picks{Pick{0, 9.25f}, Pick{32, 11.75f}, Pick{131, 147.25f}};
        return picks;
    }
    case Format::q6_k: {
        // d = .125; distinct high crumbs and signed scales in the quarters.
        p[209] = 0x30;
        p[0] = 0xe2;
        p[32] = 0x41;
        p[128] = 0x6c;
        p[192] = 253;
        p[194] = 2;
        p[196] = 252;
        p[198] = 3;
        p[127] = 0xf0;
        p[191] = 0xc0;
        p[207] = 254;
        static constexpr std::array picks{Pick{0, 11.25f}, Pick{32, 4.25f}, Pick{64, -7.0f},
                                          Pick{96, -4.5f}, Pick{255, -7.75f}};
        return picks;
    }
    case Format::mxfp4: {
        p[0] = 127;
        p[1] = 0xfa;
        p[16] = 0x37;
        p[17] = 128;
        p[18] = 5;
        static constexpr std::array picks{Pick{0, -1.0f}, Pick{16, -6.0f}, Pick{15, 6.0f},
                                          Pick{31, 1.5f}, Pick{32, 6.0f}};
        return picks;
    }
    }
    return {};
}

}  // namespace ls::quant_verify::test
