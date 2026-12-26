#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
struct Q8 { _Float16 scale; std::int8_t q[32]; };
struct Params { unsigned tokens, heads, ratio, parts; float scale; };
static_assert(sizeof(Q8) == 34 && sizeof(Params) == 20);

struct Shape {
    bool mla;
    unsigned tokens, heads, ratio;
    unsigned dk() const { return mla ? 576 : 128; }
    unsigned dv() const { return mla ? 512 : 128; }
};

id<MTLBuffer> buffer(id<MTLDevice> dev, std::size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
    if (!b) throw std::runtime_error("Metal buffer allocation failed");
    return b;
}

struct Fixture {
    Shape s;
    id<MTLBuffer> q, k, v, out, dummy;

    Fixture(id<MTLDevice> dev, Shape shape) : s(shape) {
        const auto rows = std::size_t(s.tokens) * (s.heads / s.ratio);
        q = buffer(dev, s.heads * s.dk() * sizeof(float));
        k = buffer(dev, rows * (s.dk() / 32) * sizeof(Q8));
        v = s.mla ? k : buffer(dev, rows * (s.dv() / 32) * sizeof(Q8));
        out = buffer(dev, s.heads * s.dv() * sizeof(float));
        dummy = buffer(dev, 8);
        std::uint32_t seed = 0x35735u;
        auto sample = [&] { seed = seed * 1664525u + 1013904223u; return seed >> 16; };
        auto *qs = static_cast<float *>(q.contents);
        for (unsigned i = 0; i < s.heads * s.dk(); ++i) qs[i] = float(int(sample() % 257) - 128) / 128.0f;
        auto fill = [&](id<MTLBuffer> b) {
            auto *bs = static_cast<Q8 *>(b.contents);
            for (std::size_t i = 0; i < b.length / sizeof(Q8); ++i) {
                bs[i].scale = _Float16(0.00390625f * float(1u + sample() % 4));
                for (auto &x : bs[i].q) x = std::int8_t(int(sample() & 255) - 128);
            }
        };
        fill(k);
        if (!s.mla) fill(v);
        // A late high-scoring key (in group 0) forces a large change of the
        // running maximum. Other heads retain different logits and states.
        auto *ks = static_cast<Q8 *>(k.contents) + std::size_t(s.tokens - 1) * (s.dk() / 32);
        for (unsigned i = 0; i < s.dk(); ++i) {
            ks[i / 32].scale = _Float16(0.125f);
            ks[i / 32].q[i % 32] = qs[i] >= 0 ? 100 : -100;
        }
    }

    std::vector<double> reference() const {
        const auto *qs = static_cast<const float *>(q.contents);
        const auto *ks = static_cast<const Q8 *>(k.contents);
        const auto *vs = static_cast<const Q8 *>(v.contents);
        const unsigned db = s.dk() / 32, vb = s.dv() / 32;
        const float scale = 1.0f / std::sqrt(float(s.dk()));
        std::vector<double> y(s.heads * s.dv()), scores(s.tokens);
        for (unsigned h = 0; h < s.heads; ++h) {
            const auto first = std::size_t(h / s.ratio) * s.tokens;
            const auto *qr = qs + h * s.dk();
            for (unsigned t = 0; t < s.tokens; ++t) {
                double dot = 0;
                for (unsigned c = 0; c < s.dk(); ++c) {
                    const auto &block = ks[(first + t) * db + c / 32];
                    dot += double(qr[c]) * double(block.scale) * block.q[c % 32];
                }
                scores[t] = dot * scale;
            }
            const double peak = *std::max_element(scores.begin(), scores.end());
            double mass = 0;
            auto *dst = y.data() + h * s.dv();
            for (unsigned t = 0; t < s.tokens; ++t) {
                const auto *vr = vs + (first + t) * (s.mla ? db : vb);
                const double w = std::exp(scores[t] - peak);
                mass += w;
                for (unsigned c = 0; c < s.dv(); ++c)
                    dst[c] += w * double(vr[c / 32].scale) * vr[c / 32].q[c % 32];
            }
            for (unsigned c = 0; c < s.dv(); ++c) dst[c] /= mass;
        }
        return y;
    }
};

id<MTLComputePipelineState> pipe(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) throw std::runtime_error(name.UTF8String);
    NSError *error = nil;
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&error];
    if (!p) throw std::runtime_error(error.localizedDescription.UTF8String);
    if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128)
        throw std::runtime_error("unsupported Metal simdgroup width or threadgroup size");
    return p;
}

double run(id<MTLCommandQueue> queue, id<MTLComputePipelineState> pso, const Fixture &f) {
    @autoreleasepool {
        Params p{f.s.tokens, f.s.heads, f.s.ratio, 1, 1.0f / std::sqrt(float(f.s.dk()))};
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        enc.label = @"q8_serial";
        [enc setComputePipelineState:pso];
        [enc setBuffer:f.q offset:0 atIndex:0];
        [enc setBuffer:f.k offset:0 atIndex:1];
        [enc setBuffer:f.v offset:0 atIndex:2];
        [enc setBuffer:f.out offset:0 atIndex:3];
        [enc setBytes:&p length:sizeof(p) atIndex:4];
        [enc setBuffer:f.dummy offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(f.s.heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
        if (cmd.GPUStartTime <= 0 || cmd.GPUEndTime <= cmd.GPUStartTime)
            throw std::runtime_error("device timestamp unavailable");
        return 1e3 * (cmd.GPUEndTime - cmd.GPUStartTime);
    }
}

double parity(const Fixture &f, const std::vector<double> &ref) {
    const auto *out = static_cast<const float *>(f.out.contents);
    double worst = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double error = std::abs(out[i] - ref[i]);
        if (!(error <= 4e-5 + 2e-4 * std::abs(ref[i]))) {
            std::fprintf(stderr, "parity mismatch t=%u i=%zu got=%.9g expected=%.9g\n", f.s.tokens, i, out[i], ref[i]);
            throw std::runtime_error("quantized decode parity");
        }
        worst = std::max(error, worst);
    }
    return worst;
}
}  // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 2) return 2;
        try {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) dev = MTLCopyAllDevices().firstObject;
            if (!dev) throw std::runtime_error("Metal GPU unavailable");
            std::fprintf(stderr, "device=%s\n", dev.name.UTF8String);
            auto queue = [dev newCommandQueue];
            NSError *error = nil;
            auto path = [NSString stringWithUTF8String:argv[1]];
            auto lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
            if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String);
            std::puts("kind,tokens,heads,kv_heads,baseline_gpu_ms,max_abs");
            for (bool mla : {false, true}) {
                auto kernel = pipe(dev, lib, mla ? @"q8_mla_serial" : @"q8_gqa_serial");
                const unsigned ratio = mla ? 8 : 4;
                Fixture check(dev, {mla, 4097, 8, ratio});
                run(queue, kernel, check);
                const double err = parity(check, check.reference());
                for (unsigned tokens : {65536u, 131072u, 245760u}) {
                    Fixture f(dev, {mla, tokens, 8, ratio});
                    run(queue, kernel, f);
                    const auto ms = run(queue, kernel, f);
                    std::printf("%s,%u,8,%u,%.6f,%.9g\n", mla ? "mla" : "gqa", tokens, 8u / ratio, ms, err);
                }
            }
        } catch (const std::exception &e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
}
