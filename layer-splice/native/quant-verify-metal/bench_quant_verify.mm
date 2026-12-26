#include "quant_verify.hpp"
#include "test_vectors.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <vector>

using namespace ls::quant_verify;

namespace {
constexpr Format formats[] = {Format::q4_k, Format::q6_k, Format::mxfp4};
const char *name(Format f) {
    switch (f) {
    case Format::q4_k: return "Q4_K";
    case Format::q6_k: return "Q6_K";
    case Format::mxfp4: return "MXFP4";
    }
    return "?";
}

id<MTLBuffer> buffer(id<MTLDevice> dev, std::size_t bytes, MTLResourceOptions opts = MTLResourceStorageModeShared) {
    id<MTLBuffer> p = [dev newBufferWithLength:bytes options:opts];
    if (!p) throw std::runtime_error("Metal buffer allocation failed");
    return p;
}

struct Fixture {
    id<MTLBuffer> packed, scratch, x, y;

    Fixture(id<MTLDevice> dev, Format f, Shape s)
        : packed(buffer(dev, packed_bytes(f, s))),
          scratch(buffer(dev, scratch_bytes(s), MTLResourceStorageModePrivate)),
          x(buffer(dev, std::size_t(s.batch) * s.cols * 4)),
          y(buffer(dev, (std::size_t(s.batch) * s.rows + 1) * 4)) {
        std::uint32_t state = 0xbad5eed;
        auto rng = [&] { return state = state * 1664525u + 1013904223u; };
        auto *p = static_cast<std::uint8_t *>(packed.contents);
        for (std::size_t i = 0; i < packed.length; ++i) p[i] = rng() >> 24;
        for (std::size_t i = 0; i < packed.length; i += block_bytes(f)) {
            // Finite realistic block scales; vary payload, high-bit scales,
            // and signed values to exercise actual dequant arithmetic.
            if (f == Format::q4_k) {
                p[i] = p[i + 2] = 0;
                p[i + 1] = 0x21 + (rng() >> 30);
                p[i + 3] = 0x1c + (rng() >> 30);
            } else if (f == Format::q6_k) {
                p[i + 208] = 0;
                p[i + 209] = 0x18 + (rng() >> 30);
            } else {
                p[i] = 121 + (rng() >> 29);
            }
        }
        auto *xp = static_cast<float *>(x.contents);
        for (std::size_t i = 0; i < std::size_t(s.batch) * s.cols; ++i)
            xp[i] = float(int(rng() >> 16) - 32768) * 0x1p-15f;
    }
};

void complete(id<MTLCommandBuffer> cmd) {
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted)
        throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
    if (!(cmd.GPUStartTime > 0 && cmd.GPUEndTime > cmd.GPUStartTime))
        throw std::runtime_error("GPU timestamps unavailable");
}

void profile(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLCommandQueue> q) {
    // Profile only: separate submissions isolate GPU service time for the two
    // stages. Timed A/B comparisons should encode both in one command buffer.
    std::puts("{\"traceEvents\":[");
    bool first = true;
    for (const auto fmt : formats) {
        const Materialized baseline(dev, lib, fmt);
        for (unsigned b : {1u, 8u}) {
            const Shape s{4096, 4096, b};
            const Fixture f(dev, fmt, s);
            for (unsigned sample = 0; sample < 5; ++sample) @autoreleasepool {
                for (unsigned phase = 0; phase < 2; ++phase) {
                    id<MTLCommandBuffer> cmd = [q commandBuffer];
                    if (!phase) baseline.expand(cmd, s, f.packed, f.scratch);
                    else baseline.dot(cmd, s, f.scratch, f.x, f.y);
                    complete(cmd);
                    if (!sample) continue; // exclude cold allocation / first dispatch
                    std::printf("%s{\"name\":\"%s B%u %s\",\"cat\":\"Metal GPU\",\"ph\":\"X\","
                                "\"pid\":1,\"tid\":1,\"ts\":%.3f,\"dur\":%.3f}",
                                first ? "" : ",\n", name(fmt), b, phase ? "FP16 dot" : "expand to FP16",
                                cmd.GPUStartTime * 1e6, (cmd.GPUEndTime - cmd.GPUStartTime) * 1e6);
                    first = false;
                }
            }
        }
    }
    std::puts("\n]}");
}

template <typename Encode>
double timed(id<MTLCommandQueue> q, Encode encode) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        encode(cmd);
        complete(cmd);
        return (cmd.GPUEndTime - cmd.GPUStartTime) * 1e3;
    }
}

double run_baseline(id<MTLCommandQueue> q, const Materialized &base, Shape s, const Fixture &f) {
    return timed(q, [&](id<MTLCommandBuffer> cmd) {
        base.expand(cmd, s, f.packed, f.scratch);
        base.dot(cmd, s, f.scratch, f.x, f.y);
    });
}

template <typename Kernel>
double run_fused(id<MTLCommandQueue> q, const Kernel &fused, Shape s, const Fixture &f) {
    return timed(q, [&](id<MTLCommandBuffer> cmd) {
        if (!fused.encode(cmd, s, f.packed, f.x, f.y))
            throw std::runtime_error("benchmark shape did not select a fused kernel");
    });
}

std::vector<float> snapshot(const Fixture &f, Shape s) {
    const auto *data = static_cast<const float *>(f.y.contents);
    return {data, data + std::size_t(s.batch) * s.rows};
}

void check(const Fixture &f, const std::vector<float> &ref) {
    const auto *got = static_cast<const float *>(f.y.contents);
    if (std::memcmp(got, ref.data(), ref.size() * sizeof(float))) {
        for (std::size_t i = 0; i < ref.size(); ++i) {
            if (std::bit_cast<std::uint32_t>(got[i]) == std::bit_cast<std::uint32_t>(ref[i])) continue;
            std::fprintf(stderr, "output %zu: fused %a, materialized %a\n", i, double(got[i]), double(ref[i]));
            break;
        }
        throw std::runtime_error("projection bit parity failed");
    }
    if (std::bit_cast<std::uint32_t>(got[ref.size()]) != 0x7fc0abcd)
        throw std::runtime_error("dispatch wrote a row outside active batch");
}

void poison_output(const Fixture &f) {
    auto *out = static_cast<float *>(f.y.contents);
    std::fill_n(out, f.y.length / sizeof(float), std::bit_cast<float>(0x7fc0abcdu));
}

void test_selector() {
    for (const auto f : formats) {
        constexpr unsigned expected[] = {1, 2, 4, 4, 8, 8, 8, 8};
        constexpr unsigned indices[] = {0, 1, 2, 2, 3, 3, 3, 3};
        for (unsigned b = 1; b <= 8; ++b) {
            const auto pick = select(f, {13, 768, b});
            if (!pick || pick->width != expected[b - 1] || pick->index != indices[b - 1])
                throw std::runtime_error("wrong projection width bucket");
        }
        if (select(f, {13, block_elements(f) + 1, 1}) || select(f, {13, 768, 9}))
            throw std::runtime_error("selector accepted an unsupported blocking or width");
    }
}

template <typename Kernel>
void parity(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLCommandQueue> q) {
    test_selector();
    for (const auto fmt : formats) {
        const Materialized base(dev, lib, fmt);
        const Kernel fused(dev, lib, fmt);
        // Use an odd row count to cover unused SIMD groups at the end, and
        // several packed blocks per row. Exercise every active batch width.
        for (unsigned b = 1; b <= 8; ++b) {
            const Shape s{13, 768, b};
            const Fixture f(dev, fmt, s);
            poison_output(f);
            run_baseline(q, base, s, f);
            const auto ref = snapshot(f, s);
            check(f, ref);
            poison_output(f);
            run_fused(q, fused, s, f);
            check(f, ref);
        }

        const Shape s{1, 256, 8};
        const Fixture f(dev, fmt, s);
        const auto picks = ls::quant_verify::test::golden(fmt, static_cast<std::uint8_t *>(f.packed.contents),
                                                       f.packed.length);
        auto *x = static_cast<float *>(f.x.contents);
        std::fill_n(x, std::size_t(s.batch) * s.cols, 0.0f);
        std::vector<float> expected(s.batch, 0.0f);
        for (std::size_t b = 0; b < picks.size(); ++b) {
            x[b * s.cols + picks[b].col] = 1.0f;
            expected[b] = picks[b].weight;
        }
        poison_output(f);
        run_baseline(q, base, s, f);
        check(f, expected);
        poison_output(f);
        run_fused(q, fused, s, f);
        check(f, expected);
        std::printf("%s: B=1..8 bit-exact vs materialized FP16; independent packed golden exact\n", name(fmt));
    }
}

void parity_mxfp4_pairs(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLCommandQueue> q) {
    constexpr auto fmt = Format::mxfp4;
    const Fused fused(dev, lib, fmt);
    const Materialized base(dev, lib, fmt);
    const Shape s{257, 32, 2};
    const Fixture f(dev, fmt, s);
    auto *p = static_cast<std::uint8_t *>(f.packed.contents);
    auto *x = static_cast<float *>(f.x.contents);
    for (const unsigned scale : {0u, 1u, 103u, 104u, 127u, 140u}) {
        for (unsigned row = 0; row < s.rows; ++row) {
            p[row * 17] = scale;
            for (unsigned lane = 0; lane < 16; ++lane)
                p[row * 17 + 1 + lane] = (row + 17 * lane) & 255;
        }
        // One-hot inputs check both nibbles in every byte position without
        // cancellations hiding swapped or missing products.
        for (unsigned col = 0; col < s.cols; col += s.batch) {
            std::fill_n(x, s.batch * s.cols, 0.0f);
            for (unsigned b = 0; b < s.batch; ++b) x[b * s.cols + col + b] = 1.0f;
            poison_output(f);
            run_baseline(q, base, s, f);
            const auto ref = snapshot(f, s);
            check(f, ref);
            poison_output(f);
            run_fused(q, fused, s, f);
            check(f, ref);
        }
    }
    std::puts("MXFP4: all 256 packed bytes in all 16 byte positions, both nibbles, six scales: bit-exact");
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return (values[(values.size() - 1) / 2] + values[values.size() / 2]) * 0.5;
}

template <typename Kernel>
void benchmark(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLCommandQueue> q) {
    std::puts("format,batch,rows,cols,materialized_ms,fused_ms,paired_speedup,avoided_scratch_bytes,repetitions");
    for (const auto fmt : formats) {
        const Materialized base(dev, lib, fmt);
        const Kernel fused(dev, lib, fmt);
        for (unsigned b : {1u, 2u, 4u, 8u}) {
            const Shape s{4096, 4096, b};
            const Fixture f(dev, fmt, s);
            for (unsigned warm = 0; warm < 2; ++warm) {
                run_baseline(q, base, s, f);
                run_fused(q, fused, s, f);
            }
            poison_output(f);
            run_baseline(q, base, s, f);
            const auto ref = snapshot(f, s);
            poison_output(f);
            run_fused(q, fused, s, f);
            check(f, ref);
            constexpr unsigned reps = 12;
            std::vector<double> a, b_ms, ratio;
            for (unsigned i = 0; i < reps; ++i) {
                // ABBA ordering; both arms use the same inputs, output,
                // submission count, resident packed weights and dot order.
                if (i % 2 == 0) {
                    a.push_back(run_baseline(q, base, s, f));
                    b_ms.push_back(run_fused(q, fused, s, f));
                } else {
                    b_ms.push_back(run_fused(q, fused, s, f));
                    a.push_back(run_baseline(q, base, s, f));
                }
                ratio.push_back(a.back() / b_ms.back());
            }
            std::printf("%s,%u,%u,%u,%.5f,%.5f,%.4f,%zu,%u\n", name(fmt), s.batch, s.rows, s.cols,
                        median(a), median(b_ms), median(ratio), scratch_bytes(s), reps);
        }
    }
}

void compare_mxfp4(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLLibrary> control, id<MTLCommandQueue> q) {
    const Fused a(dev, control, Format::mxfp4);
    const Fused b(dev, lib, Format::mxfp4);
    constexpr unsigned reps = 24;
    std::puts("batch,rows,cols,control_ms,candidate_ms,paired_speedup,repetitions_per_arm");
    for (const Shape dims : {Shape{4096, 4096, 1}, Shape{2304, 5120, 1}, Shape{5120, 2304, 1}}) {
        for (unsigned batch : {1u, 2u, 4u, 8u}) {
            const Shape s{dims.rows, dims.cols, batch};
            const Fixture f(dev, Format::mxfp4, s);
            for (unsigned i = 0; i < 4; ++i) {
                run_fused(q, a, s, f);
                run_fused(q, b, s, f);
            }
            poison_output(f);
            run_fused(q, a, s, f);
            const auto ref = snapshot(f, s);
            check(f, ref);
            poison_output(f);
            run_fused(q, b, s, f);
            check(f, ref);

            std::vector<double> control_ms, candidate_ms, ratio;
            for (unsigned i = 0; i < reps; ++i) {
                double ta, tb;
                if (i % 2 == 0) {
                    ta = run_fused(q, a, s, f);
                    tb = run_fused(q, b, s, f);
                } else {
                    tb = run_fused(q, b, s, f);
                    ta = run_fused(q, a, s, f);
                }
                control_ms.push_back(ta);
                candidate_ms.push_back(tb);
                ratio.push_back(ta / tb);
                std::fprintf(stderr, "sample,%u,%u,%u,%u,%s,%.6f,%.6f\n",
                             s.batch, s.rows, s.cols, i, i % 2 ? "BA" : "AB", ta, tb);
            }
            std::printf("%u,%u,%u,%.6f,%.6f,%.4f,%u\n", s.batch, s.rows, s.cols,
                        median(control_ms), median(candidate_ms), median(ratio), reps);
        }
    }
}

void profile_mxfp4(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLCommandQueue> q) {
    const Fused fused(dev, lib, Format::mxfp4);
    std::puts("{\"traceEvents\":[");
    const char *sep = "";
    for (unsigned batch : {1u, 2u, 4u, 8u}) {
        const Shape s{4096, 4096, batch};
        const Fixture f(dev, Format::mxfp4, s);
        for (unsigned sample = 0; sample < 13; ++sample) @autoreleasepool {
            id<MTLCommandBuffer> cmd = [q commandBuffer];
            if (!fused.encode(cmd, s, f.packed, f.x, f.y))
                throw std::runtime_error("cannot profile the MXFP4 projection");
            complete(cmd);
            if (!sample) continue;
            std::printf("%s{\"name\":\"fused MXFP4 B%u\",\"cat\":\"Metal GPU\",\"ph\":\"X\","
                        "\"pid\":1,\"tid\":1,\"ts\":%.3f,\"dur\":%.3f}",
                        sep, batch, cmd.GPUStartTime * 1e6, (cmd.GPUEndTime - cmd.GPUStartTime) * 1e6);
            sep = ",\n";
        }
    }
    std::puts("\n]}");
}

}  // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        const bool compare = argc == 4 && !std::strcmp(argv[2], "--compare-mxfp4");
        if (!compare && (argc != 3 || (std::strcmp(argv[2], "--profile") && std::strcmp(argv[2], "--test") &&
                                      std::strcmp(argv[2], "--benchmark") && std::strcmp(argv[2], "--profile-mxfp4")))) {
            std::fprintf(stderr, "usage: %s candidate.metallib --profile|--profile-mxfp4|--test|--benchmark|"
                                 "--compare-mxfp4 control.metallib\n", argv[0]);
            return 2;
        }
        try {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) dev = MTLCopyAllDevices().firstObject;
            if (!dev) throw std::runtime_error("Metal GPU unavailable");
            std::fprintf(stderr, "Metal device: %s\n", dev.name.UTF8String);
            NSError *err = nil;
            auto lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]]
                                      error:&err];
            if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String);
            id<MTLCommandQueue> queue = [dev newCommandQueue];
            if (!queue) throw std::runtime_error("Metal command queue unavailable");
            if (compare) {
                auto control = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[3]]]
                                                error:&err];
                if (!control) throw std::runtime_error(err.localizedDescription.UTF8String);
                compare_mxfp4(dev, lib, control, queue);
            } else if (!std::strcmp(argv[2], "--profile")) profile(dev, lib, queue);
            else if (!std::strcmp(argv[2], "--profile-mxfp4")) profile_mxfp4(dev, lib, queue);
            else if (!std::strcmp(argv[2], "--test")) {
                parity<Fused>(dev, lib, queue);
                parity_mxfp4_pairs(dev, lib, queue);
            } else benchmark<Fused>(dev, lib, queue);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
}
