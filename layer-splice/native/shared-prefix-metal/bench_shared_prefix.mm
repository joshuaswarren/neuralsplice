#include "shared_prefix.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace ls::shared_prefix;
using Half = _Float16;
static_assert(sizeof(Half) == 2);

namespace {

struct Fixture {
    Shape s;
    Buffers b;

    Fixture(id<MTLDevice> device, Shape shape) : s(shape) {
        auto alloc = [&](std::size_t bytes) -> id<MTLBuffer> {
            // Metal requires positive allocation sizes even for the unused empty prefix.
            id<MTLBuffer> buffer = [device newBufferWithLength:std::max<std::size_t>(bytes, 2)
                                                      options:MTLResourceStorageModeShared];
            if (!buffer) throw std::runtime_error("Metal buffer allocation failed");
            std::memset(buffer.contents, 0, buffer.length);
            return buffer;
        };
        const auto d = s.head_dim, stride = prefix_stride(s.prefix_len);
        const auto prefix_elems = std::size_t(s.kv_heads) * stride * d;
        const auto tail_elems = std::size_t(s.agents) * s.kv_heads * s.tail_stride * d;
        b = {alloc(s.rows() * d * sizeof(float)), alloc(prefix_elems * sizeof(Half)),
             alloc(prefix_elems * sizeof(Half)), alloc(tail_elems * sizeof(Half)),
             alloc(tail_elems * sizeof(Half)), alloc(s.agents * sizeof(std::uint32_t)),
             alloc(s.part_rows() * d * sizeof(float)), alloc(s.part_rows() * 2 * sizeof(float)),
             alloc(s.rows() * d * sizeof(float))};
        auto *q = static_cast<float *>(b.q.contents);
        auto *pk = static_cast<Half *>(b.prefix_k.contents);
        auto *pv = static_cast<Half *>(b.prefix_v.contents);
        auto *tk = static_cast<Half *>(b.tail_k.contents);
        auto *tv = static_cast<Half *>(b.tail_v.contents);
        auto *lengths = static_cast<std::uint32_t *>(b.tail_lengths.contents);
        std::uint32_t state = 101;
        auto sample = [&] {
            state = 1664525u * state + 1013904223u;
            return float(int(state >> 22) - 512) / 512.0f;
        };
        for (std::size_t i = 0; i < s.rows() * d; ++i) q[i] = sample();
        for (unsigned g = 0; g < s.kv_heads; ++g) {
            for (unsigned t = 0; t < s.prefix_len; ++t) {
                const auto at = (std::size_t(g) * stride + t) * d;
                for (unsigned c = 0; c < d; ++c) {
                    pk[at + c] = Half(sample());
                    pv[at + c] = Half(sample());
                }
                // One large logit later in the stream exercises rescaling.
                if (t == s.prefix_len - 1) pk[at] = Half(64.0f);
            }
        }
        for (unsigned a = 0; a < s.agents; ++a) {
            // Include empty tails and tails that cross the 32-token boundary.
            lengths[a] = a % 4 == 0 && s.prefix_len ? 0u : 1u + (a * 13 + 31) % s.tail_stride;
            for (unsigned g = 0; g < s.kv_heads; ++g) {
                const auto base = (std::size_t(a) * s.kv_heads + g) * s.tail_stride * d;
                for (std::size_t i = 0; i < std::size_t(lengths[a]) * d; ++i) {
                    tk[base + i] = Half(sample());
                    tv[base + i] = Half(sample() + float(a) * 0.125f);
                }
            }
        }
    }

    std::vector<float> reference() const {
        const auto *q = static_cast<const float *>(b.q.contents);
        const auto *pk = static_cast<const Half *>(b.prefix_k.contents);
        const auto *pv = static_cast<const Half *>(b.prefix_v.contents);
        const auto *tk = static_cast<const Half *>(b.tail_k.contents);
        const auto *tv = static_cast<const Half *>(b.tail_v.contents);
        const auto *lengths = static_cast<const std::uint32_t *>(b.tail_lengths.contents);
        const auto d = s.head_dim, heads = s.kv_heads * s.ratio;
        const double scale = 1.0 / std::sqrt(double(d));
        std::vector<float> out(s.rows() * d);
        for (unsigned a = 0; a < s.agents; ++a) for (unsigned h = 0; h < heads; ++h) {
            const auto at = (std::size_t(a) * heads + h) * d;
            const unsigned g = h / s.ratio;
            const auto pbase = std::size_t(g) * prefix_stride(s.prefix_len) * d;
            const auto tbase = (std::size_t(a) * s.kv_heads + g) * s.tail_stride * d;
            const auto n = s.prefix_len + lengths[a];
            auto kv = [&](const Half *pre, const Half *tail, unsigned t) {
                return t < s.prefix_len ? pre + pbase + std::size_t(t) * d
                    : tail + tbase + std::size_t(t - s.prefix_len) * d;
            };
            std::vector<double> scores(n), sum(d);
            for (unsigned t = 0; t < n; ++t) {
                const Half *k = kv(pk, tk, t);
                double dot = 0;
                for (unsigned c = 0; c < d; ++c) dot += double(q[at + c]) * double(k[c]);
                scores[t] = dot * scale;
            }
            const double top = *std::max_element(scores.begin(), scores.end());
            double denom = 0;
            for (unsigned t = 0; t < n; ++t) {
                const double w = std::exp(scores[t] - top);
                const Half *v = kv(pv, tv, t);
                denom += w;
                for (unsigned c = 0; c < d; ++c) sum[c] += w * double(v[c]);
            }
            for (unsigned c = 0; c < d; ++c) out[at + c] = float(sum[c] / denom);
        }
        return out;
    }

    std::span<const float> output() const {
        return {static_cast<const float *>(b.out.contents), s.rows() * s.head_dim};
    }
};

struct Timing { double gpu_ms, wall_ms; };
Timing run(id<MTLCommandQueue> queue, const Attention &kernel, const Fixture &f, bool shared) {
    @autoreleasepool {
        const auto start = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        kernel.encode(cmd, f.s, f.b, shared);
        [cmd commit];
        [cmd waitUntilCompleted];
        const auto end = std::chrono::steady_clock::now();
        if (cmd.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
        const double gpu_ms = cmd.GPUStartTime > 0 ? 1000 * (cmd.GPUEndTime - cmd.GPUStartTime) : 0;
        return {gpu_ms, std::chrono::duration<double, std::milli>(end - start).count()};
    }
}

double check(std::span<const float> got, std::span<const float> want) {
    double max_error = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        const double error = std::abs(double(got[i]) - want[i]);
        if (!(error <= 5e-5 + 2e-4 * std::abs(want[i]))) {
            std::fprintf(stderr, "parity mismatch at %zu: got %.8g want %.8g\n", i, got[i], want[i]);
            throw std::runtime_error("shared-prefix parity failed");
        }
        max_error = std::max(max_error, error);
    }
    return max_error;
}

void poison_output(const Fixture &f) {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    std::fill_n(static_cast<float *>(f.b.part_o.contents), f.s.part_rows() * f.s.head_dim, nan);
    std::fill_n(static_cast<float *>(f.b.part_ms.contents), f.s.part_rows() * 2, nan);
    std::fill_n(static_cast<float *>(f.b.out.contents), f.output().size(), nan);
}

void parity(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLCommandQueue> queue) {
    const Shape cases[] = {{1, 2, 3, 64, 0, 40},     {7, 1, 4, 64, 1, 40},
                           {8, 2, 3, 128, 7, 40},    {8, 2, 4, 64, 64, 40},
                           {8, 2, 3, 128, 128, 40},  {8, 2, 4, 128, 129, 40},
                           {8, 2, 3, 64, 511, 40},   {9, 2, 4, 128, 513, 40},
                           {15, 2, 3, 128, 517, 40}, {8, 2, 3, 128, 640, 40},
                           {16, 2, 4, 128, 1025, 40},
                           // Exact attn_merge partition boundaries: 32, 33, and >64 fallback.
                           {8, 1, 4, 64, 15872, 40}, {8, 1, 3, 64, 16384, 40},
                           {1, 1, 4, 64, 33000, 40}};
    for (const auto s : cases) {
        const Attention kernel(dev, lib, s.ratio, s.head_dim);
        const Fixture f(dev, s);
        const auto reference = f.reference();
        poison_output(f);
        run(queue, kernel, f, false);
        const double scalar_error = check(f.output(), reference);
        poison_output(f);
        run(queue, kernel, f, true);
        const double tiled_error = check(f.output(), reference);
        std::printf("parity B=%u G=%u R=%u D=%u T=%u: scalar abs %.3g, tiled abs %.3g\n",
                    s.agents, s.kv_heads, s.ratio, s.head_dim, s.prefix_len, scalar_error, tiled_error);
    }

    // Non-dyadic float32 Q, flat K without logit spikes, and short/empty tails (0..3 < ATTN_TAIL_SG).
    for (unsigned d : {64u, 128u}) for (unsigned r : {3u, 4u}) {
        const Shape s{8, 2, r, d, 641, 8};
        const Attention kernel(dev, lib, s.ratio, s.head_dim);
        Fixture f(dev, s);
        auto *q = static_cast<float *>(f.b.q.contents);
        for (std::size_t i = 0; i < s.rows() * d; ++i)
            q[i] = std::sin(float(i) * 0.3712345f) * 0.75f;
        // Remove the synthetic 64.0 logit spike and exercise 0/1/2/3-token tails.
        auto *pk = static_cast<Half *>(f.b.prefix_k.contents);
        const auto stride = prefix_stride(s.prefix_len);
        for (unsigned g = 0; g < s.kv_heads; ++g)
            pk[(std::size_t(g) * stride + (s.prefix_len - 1)) * d] = Half(0.125f);
        auto *lengths = static_cast<std::uint32_t *>(f.b.tail_lengths.contents);
        for (unsigned a = 0; a < s.agents; ++a) lengths[a] = a % 4;
        const auto reference = f.reference();
        poison_output(f);
        run(queue, kernel, f, false);
        const double scalar_error = check(f.output(), reference);
        poison_output(f);
        run(queue, kernel, f, true);
        const double tiled_error = check(f.output(), reference);
        std::printf("parity-edge B=%u G=%u R=%u D=%u T=%u: scalar abs %.3g, tiled abs %.3g\n",
                    s.agents, s.kv_heads, s.ratio, s.head_dim, s.prefix_len, scalar_error, tiled_error);
    }
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) * 0.5;
}

void benchmark(id<MTLDevice> dev, id<MTLLibrary> lib, id<MTLCommandQueue> queue) {
    const Attention kernel(dev, lib, 4, 128);
    std::printf("agents,prefix_tokens,kv_heads,head_dim,scalar_tiles,shared_tiles,clock,"
                "scalar_ms,shared_ms,paired_speedup,max_abs,repetitions\n");
    for (unsigned len : {3072u, 16384u}) for (unsigned b : {8u, 16u}) {
        const Fixture f(dev, {b, 8, 4, 128, len, 40});
        run(queue, kernel, f, false);
        const std::vector<float> reference(f.output().begin(), f.output().end());
        poison_output(f);
        run(queue, kernel, f, true);
        const double max_abs = check(f.output(), reference);
        for (int i = 0; i < 2; ++i) {
            run(queue, kernel, f, false);
            run(queue, kernel, f, true);
        }
        constexpr unsigned reps = 12;
        Timing timings[2][reps];
        bool gpu_clock = true;
        for (unsigned i = 0; i < reps; ++i) {
            // ABBA: interleave identical buffers, ownership and workload.
            const bool first = i % 2 != 0;
            timings[first][i] = run(queue, kernel, f, first);
            timings[!first][i] = run(queue, kernel, f, !first);
            gpu_clock &= timings[0][i].gpu_ms > 0 && timings[1][i].gpu_ms > 0;
        }
        std::vector<double> baseline, tiled, ratios;
        auto ms = [&](Timing t) { return gpu_clock ? t.gpu_ms : t.wall_ms; };
        for (unsigned i = 0; i < reps; ++i) {
            baseline.push_back(ms(timings[0][i]));
            tiled.push_back(ms(timings[1][i]));
            ratios.push_back(baseline.back() / tiled.back());
        }
        std::printf("%u,%u,8,128,%u,%u,%s,%.6f,%.6f,%.4f,%.3g,%u\n", b, len, b, b / 8,
                    gpu_clock ? "gpu" : "wall", median(baseline), median(tiled), median(ratios), max_abs, reps);
    }
}

}  // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3 || (std::strcmp(argv[2], "--test") && std::strcmp(argv[2], "--benchmark"))) {
            std::fprintf(stderr, "usage: %s shared_prefix.metallib --test|--benchmark\n", argv[0]);
            return 2;
        }
        try {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) dev = MTLCopyAllDevices().firstObject;
            if (!dev) {
                std::fprintf(stderr, "Metal GPU unavailable\n");
                return 77;
            }
            std::fprintf(stderr, "Metal device: %s\n", dev.name.UTF8String);
            NSString *path = [NSString stringWithUTF8String:argv[1]];
            NSError *err = nil;
            auto lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:&err];
            if (!lib) throw std::runtime_error(err.localizedDescription.UTF8String);
            id<MTLCommandQueue> queue = [dev newCommandQueue];
            if (!queue) throw std::runtime_error("Metal command queue creation failed");
            if (std::strcmp(argv[2], "--test") == 0) parity(dev, lib, queue);
            else benchmark(dev, lib, queue);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
}
