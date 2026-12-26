#include "quant_verify.hpp"

#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <stdexcept>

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
          y(buffer(dev, std::size_t(s.batch) * s.rows * 4)) {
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

}  // namespace

int main(int argc, char **argv) {
    @autoreleasepool {
        if (argc != 3 || std::strcmp(argv[2], "--profile")) {
            std::fprintf(stderr, "usage: %s quant_verify.metallib --profile\n", argv[0]);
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
            profile(dev, lib, queue);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
}
