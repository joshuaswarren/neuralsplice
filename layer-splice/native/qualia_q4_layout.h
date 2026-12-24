#pragma once

#include "qualia_q4_verify.h"

#include <cstdint>
#include <type_traits>

#ifdef __CUDACC__
#define LS_QUALIA_HD __host__ __device__
#else
#define LS_QUALIA_HD
#endif

namespace ls_qualia_q4 {

constexpr int rows_per_block = 16;
constexpr int slots_per_row = 16;
constexpr int block_k = 256;
static_assert(rows_per_block * slots_per_row == block_k);

template<Format F> constexpr int block_bytes = F == Format::iq4_xs ? 136 : 144;
template<Format F> constexpr int nibble_offset = block_bytes<F> - 128;

template<Format F>
LS_QUALIA_HD constexpr int slot_index(int s, int j) {
    const int i = j >> 1, hi = j & 1;
    if constexpr (F == Format::q4_k) return 64 * (s >> 2) + 8 * (s & 3) + i + 32 * hi;
    return 32 * (s >> 1) + 8 * (s & 1) + i + 16 * hi;
}

template<Format F, int M>
LS_QUALIA_HD constexpr int activation_offset(int vector) {
    constexpr int mv = M / 4;
    const int slot = vector % slots_per_row, jm = vector / slots_per_row;
    return slot_index<F>(slot, jm / mv) * M + 4 * (jm % mv);
}

struct ScaleMin { int scale, min; };

LS_QUALIA_HD constexpr ScaleMin q4_k_scale(const unsigned char * sc, int group) {
    if (group < 4) return {sc[group] & 63, sc[group + 4] & 63};
    return {(sc[group + 4] & 15) | ((sc[group - 4] >> 6) << 4),
            (sc[group + 4] >> 4) | ((sc[group] >> 6) << 4)};
}

LS_QUALIA_HD constexpr int iq4_nl(unsigned q) {
    const auto packed = q & 8 ? 0x7159453526190D01ull : 0xF6EADDCFBFAD9881ull;
    const int byte = (packed >> (8 * (q & 7))) & 255;
    return byte >= 128 ? byte - 256 : byte;
}

constexpr bool supported_arch(int major, int minor) { return major == 8 && minor == 0; }

inline bool valid_buffers(const void * w, const float * x, const float * y, int k, int n) {
    return k > 0 && k % block_k == 0 && n > 0 && n % rows_per_block == 0 && w && x && y &&
           reinterpret_cast<std::uintptr_t>(w) % 8 == 0 && reinterpret_cast<std::uintptr_t>(x) % 16 == 0 &&
           reinterpret_cast<std::uintptr_t>(y) % 4 == 0;
}

template<Format F, typename Run>
int dispatch_width(int m, const Run & run, int unsupported) {
    constexpr std::integral_constant<Format, F> fmt{};
    switch (m) {
        case 4:  return run(fmt, std::integral_constant<int, 4>{});
        case 8:  return run(fmt, std::integral_constant<int, 8>{});
        case 16: return run(fmt, std::integral_constant<int, 16>{});
        default: return unsupported;
    }
}

template<typename Run>
int dispatch(Format fmt, int m, const Run & run, int unsupported) {
    switch (fmt) {
        case Format::q4_k:       return dispatch_width<Format::q4_k>(m, run, unsupported);
        case Format::compact_q4: return dispatch_width<Format::compact_q4>(m, run, unsupported);
        case Format::iq4_xs:     return dispatch_width<Format::iq4_xs>(m, run, unsupported);
        default: return unsupported;
    }
}

// Keep the host admission and the argument forwarding shared by the CUDA
// launcher and the CPU mock. The preflight must not enqueue any work.
template<typename Preflight, typename Enqueue>
int dispatch_launch(Format format, int m, int n, int k, const unsigned char * w, const float * x, float * y,
                    CUstream_st * stream, int invalid, const Preflight & preflight, const Enqueue & enqueue) {
    if (!valid_buffers(w, x, y, k, n)) return invalid;
    return dispatch(format, m, [&](auto fmt, auto width) -> int {
        const int status = preflight();
        if (status != 0) return status;
        return enqueue(fmt, width, n / rows_per_block, n, k / block_k, w, x, y, stream);
    }, invalid);
}

} // namespace ls_qualia_q4

#undef LS_QUALIA_HD
