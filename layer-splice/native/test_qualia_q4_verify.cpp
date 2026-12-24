#include "qualia_q4_verify.h"
#include "qualia_q4_layout.h"
#include "qualia_q4_verify.h"
#include "qualia_q4_layout.h"

#include <array>
#include <cassert>
#include <cstdio>
#include <initializer_list>

using namespace ls_qualia_q4;

struct CUstream_st {};

static void test_launch_dispatch() {
    alignas(16) unsigned char weights[16]{};
    alignas(16) float x[8]{}, y[8]{};
    CUstream_st stream;
    int checks = 0, launches = 0, fault = 0;
    constexpr int invalid = 1, unavailable = 2, previous_error = 3, launch_error = 4;
    auto preflight = [&] { ++checks; return fault; };
    auto enqueue = [&](auto fmt, auto width, int grid, int n, int blocks_k, const unsigned char * w,
                       const float * input, float * output, CUstream_st * sent_stream) {
        ++launches;
        assert(fmt.value == Format::iq4_xs && width.value == 16);
        assert(grid == 3 && n == 48 && blocks_k == 2);
        assert(w == weights && input == x && output == y && sent_stream == &stream);
        return launch_error;
    };
    auto route = [&](Format format, int m, int n, int k, const float * input) {
        return dispatch_launch(format, m, n, k, weights, input, y, &stream, invalid, preflight, enqueue);
    };
    assert(route(Format::iq4_xs, 16, 48, 0, x) == invalid);
    assert(route(Format::iq4_xs, 16, 47, 512, x) == invalid);
    assert(route(Format::iq4_xs, 3, 48, 512, x) == invalid);
    assert(route(static_cast<Format>(99), 16, 48, 512, x) == invalid);
    assert(route(Format::iq4_xs, 16, 48, 512, x + 1) == invalid);
    assert(checks == 0 && launches == 0);
    for (int status : {unavailable, previous_error}) {
        fault = status;
        assert(route(Format::iq4_xs, 16, 48, 512, x) == status);
    }
    assert(checks == 2 && launches == 0);
    fault = 0;
    assert(route(Format::iq4_xs, 16, 48, 512, x) == launch_error);
    assert(checks == 3 && launches == 1);
}

template<Format F, int M>
static void compare_staging_with_dense_cpu() {
    // Dyadic samples: the reduction order cannot mask a dropped or transposed lane.
    constexpr int vectors = block_k * M / 4;
    std::array<float, M> dense{};
    std::array<std::array<float, M>, slots_per_row> lanes{};
    for (int block = 0; block < 2; ++block) {
        std::array<unsigned char, 128> packed{};
        std::array<float, block_k * M> x{}, staged{};
        for (int byte = 0; byte < 128; ++byte)
            packed[byte] = static_cast<unsigned char>(byte * 17 + block * 29);
        for (int k = 0; k < block_k; ++k) {
            for (int m = 0; m < M; ++m)
                x[k * M + m] = float((k * 3 + m * 7 + block * 11) % 19 - 9) / 8;
        }
        auto decode = [](unsigned q) { return F == Format::iq4_xs ? iq4_nl(q) : static_cast<int>(q) - 8; };
        constexpr int stride = F == Format::q4_k ? 32 : 16;
        for (int k = 0; k < block_k; ++k) {
            const auto byte = packed[(k / (2 * stride)) * stride + k % stride];
            const int w = decode((byte >> (4 * ((k / stride) % 2))) & 15);
            for (int m = 0; m < M; ++m)
                dense[m] += w * x[k * M + m];
        }
        for (int v = 0; v < vectors; ++v)
            for (int f = 0; f < 4; ++f)
                staged[4 * v + f] = x[activation_offset<F, M>(v) + f];
        for (int slot = 0; slot < slots_per_row; ++slot) {
            for (int j = 0; j < 16; ++j) {
                const int w = decode((packed[8 * slot + j / 2] >> (4 * (j % 2))) & 15);
                for (int m = 0; m < M; ++m)
                    lanes[slot][m] += w * staged[4 * ((j * (M / 4) + m / 4) * slots_per_row + slot) + m % 4];
            }
        }
    }
    for (int m = 0; m < M; ++m) {
        float staged = 0;
        for (const auto &lane : lanes) staged += lane[m];
        assert(dense[m] == staged);
    }
}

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
                compare_staging_with_dense_cpu<f, cols>();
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
    test_launch_dispatch();
    std::puts("PASS Qualia Q4 dispatch and layout");
}
