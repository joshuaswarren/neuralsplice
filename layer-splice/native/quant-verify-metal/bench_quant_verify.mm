#include "quant_verify.hpp"
#include "test_vectors.hpp"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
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
        // Exercise boundary row counts (single row, partial 2-row/SG pair,
        // unused trailing SIMD groups) and every active batch width 1..8.
        for (unsigned rows : {1u, 7u, 13u, 17u}) {
            for (unsigned b = 1; b <= 8; ++b) {
                const Shape s{rows, 768, b};
                const Fixture f(dev, fmt, s);
                poison_output(f);
                run_baseline(q, base, s, f);
                const auto ref = snapshot(f, s);
                check(f, ref);
                poison_output(f);
                run_fused(q, fused, s, f);
                check(f, ref);
            }
        }
        // Exercise minimal and non-4-multiple block counts per format.
        const std::vector<unsigned> col_cases = (fmt == Format::mxfp4)
            ? std::vector<unsigned>{32u, 64u, 96u, 160u}
            : std::vector<unsigned>{256u, 512u};
        for (unsigned cols : col_cases) {
            for (unsigned b : {1u, 3u, 4u, 5u, 8u}) {
                const Shape s{9, cols, b};
                const Fixture f(dev, fmt, s);
                if (fmt == Format::mxfp4) {
                    // Cover subnormal e=0,1, minimal normal e=2, unit e=127, and q=8 (-0 nibble).
                    auto *p = static_cast<std::uint8_t *>(f.packed.contents);
                    const unsigned nb = cols / 32u;
                    const std::uint8_t exps[] = {0, 1, 2, 127, 130};
                    for (unsigned r = 0; r < s.rows; ++r) {
                        for (unsigned blk = 0; blk < nb; ++blk) {
                            std::uint8_t *bp = p + (std::size_t(r) * nb + blk) * 17u;
                            bp[0] = exps[(r + blk) % 5];
                            if ((r + blk) % 3 == 0) bp[1] = 0x88;
                        }
                    }
                }
                poison_output(f);
                run_baseline(q, base, s, f);
                const auto ref = snapshot(f, s);
                poison_output(f);
                run_fused(q, fused, s, f);
                check(f, ref);
            }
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
        std::printf("%s: B=1..8 bit-exact vs materialized FP16 across row/block boundaries; independent packed golden exact\n", name(fmt));
    }
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return (values[(values.size() - 1) / 2] + values[values.size() / 2]) * 0.5;
}

double percentile95(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const std::size_t idx = (values.size() * 95 + 99) / 100 - 1;
    return values[std::min(idx, values.size() - 1)];
}

NSString *format_suffix(Format f) {
    switch (f) {
    case Format::q4_k: return @"q4k";
    case Format::q6_k: return @"q6k";
    case Format::mxfp4: return @"mxfp4";
    }
    throw std::invalid_argument("unsupported format");
}

void abba_fused(id<MTLDevice> dev, id<MTLLibrary> lib_base, id<MTLLibrary> lib_cand, id<MTLCommandQueue> q) {
    constexpr unsigned widths[] = {1, 2, 4, 8};
    auto load_pso = [&](id<MTLLibrary> lib, Format fmt, unsigned idx) {
        NSString *fn_name = [NSString stringWithFormat:@"fused_%@_w%u", format_suffix(fmt), widths[idx]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (!fn) throw std::runtime_error(std::string("missing shader: ") + fn_name.UTF8String);
        NSError *error = nil;
        auto p = [dev newComputePipelineStateWithFunction:fn error:&error];
        if (!p) throw std::runtime_error(error.localizedDescription.UTF8String);
        return p;
    };
    auto run_arm = [&](id<MTLComputePipelineState> pso, unsigned rows_per_group, Shape s, const Fixture &f) {
        return timed(q, [&](id<MTLCommandBuffer> cmd) {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:f.packed offset:0 atIndex:0];
            [enc setBuffer:f.x offset:0 atIndex:1];
            [enc setBuffer:f.y offset:0 atIndex:2];
            [enc setBytes:&s length:sizeof(s) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((s.rows + rows_per_group - 1) / rows_per_group, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        });
    };

    struct Case { Format fmt; Shape s; };
    std::vector<Case> cases;
    for (Format fmt : formats) {
        for (unsigned b : {1u, 2u, 4u, 8u}) cases.push_back({fmt, {4096, 4096, b}});
    }
    // Non-power-of-two verify widths and non-square LLM projection shapes.
    for (Format fmt : formats) {
        for (unsigned b : {3u, 5u, 7u}) cases.push_back({fmt, {4096, 4096, b}});
        cases.push_back({fmt, {1024, 4096, 8}});
        cases.push_back({fmt, {11008, 4096, 4}});
        cases.push_back({fmt, {4096, 11008, 4}});
    }

    std::puts("format,rows,cols,batch,before_med_ms,after_med_ms,before_p95_ms,after_p95_ms,paired_speedup,abba_wins,blocks");
    for (const auto &c : cases) {
        const auto d = select(c.fmt, c.s).value();
        auto p_base = load_pso(lib_base, c.fmt, d.index);
        auto p_cand = load_pso(lib_cand, c.fmt, d.index);
        const Fixture f(dev, c.fmt, c.s);

        // Bit-exact parity between origin/main fused (A) and candidate fused (B).
        poison_output(f);
        run_arm(p_base, 4, c.s, f);
        const auto ref = snapshot(f, c.s);
        poison_output(f);
        run_arm(p_cand, 8, c.s, f);
        check(f, ref);

        for (unsigned w = 0; w < 4; ++w) {
            run_arm(p_base, 4, c.s, f);
            run_arm(p_cand, 8, c.s, f);
        }
        constexpr unsigned blocks = 10;
        std::vector<double> a_samples, b_samples, a_block, b_block, ratios;
        unsigned wins = 0;
        for (unsigned i = 0; i < blocks; ++i) {
            const double a1 = run_arm(p_base, 4, c.s, f);
            const double b1 = run_arm(p_cand, 8, c.s, f);
            const double b2 = run_arm(p_cand, 8, c.s, f);
            const double a2 = run_arm(p_base, 4, c.s, f);
            a_samples.push_back(a1); a_samples.push_back(a2);
            b_samples.push_back(b1); b_samples.push_back(b2);
            const double am = 0.5 * (a1 + a2);
            const double bm = 0.5 * (b1 + b2);
            a_block.push_back(am);
            b_block.push_back(bm);
            ratios.push_back(am / bm);
            if (bm < am) ++wins;
        }
        std::printf("%s,%u,%u,%u,%.5f,%.5f,%.5f,%.5f,%.4f,%u/%u,%u\n",
                    name(c.fmt), c.s.rows, c.s.cols, c.s.batch,
                    median(a_block), median(b_block),
                    percentile95(a_samples), percentile95(b_samples),
                    median(ratios), wins, blocks, blocks);
    }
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

}  // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        const bool is_abba = (argc == 4 && !std::strcmp(argv[2], "--abba"));
        const bool is_std = (argc == 3 && (!std::strcmp(argv[2], "--profile") ||
                                           !std::strcmp(argv[2], "--test") ||
                                           !std::strcmp(argv[2], "--benchmark")));
        if (!is_std && !is_abba) {
            std::fprintf(stderr, "usage: %s quant_verify.metallib --profile|--test|--benchmark|--abba <baseline.metallib>\n", argv[0]);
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
            if (is_abba) {
                auto base_lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[3]]]
                                                 error:&err];
                if (!base_lib) throw std::runtime_error(err.localizedDescription.UTF8String);
                abba_fused(dev, base_lib, lib, queue);
            } else if (!std::strcmp(argv[2], "--profile")) {
                profile(dev, lib, queue);
            } else if (!std::strcmp(argv[2], "--test")) {
                parity<Fused>(dev, lib, queue);
            } else {
                benchmark<Fused>(dev, lib, queue);
            }
        } catch (const std::exception &e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
}
