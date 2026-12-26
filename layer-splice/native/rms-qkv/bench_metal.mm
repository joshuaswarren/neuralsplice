#import <Foundation/Foundation.h>
#include "rms_qkv_metal.hpp"
#include "bench.hpp"

using namespace ls::rms_qkv;
using namespace ls::rms_qkv::test;

static id<MTLBuffer> allocate(id<MTLDevice> device, std::size_t n) {
    id<MTLBuffer> b = [device newBufferWithLength:n options:MTLResourceStorageModeShared];
    check(b != nil, "Metal buffer allocation failed");
    return b;
}

template<class T>
static id<MTLBuffer> upload(id<MTLDevice> dev, const std::vector<T> &data) {
    id<MTLBuffer> b = allocate(dev, data.size() * sizeof(T));
    std::memcpy(b.contents, data.data(), data.size() * sizeof(T));
    return b;
}

class Session {
    id<MTLCommandQueue> queue;
    MetalKernels kernels;
    MetalBuffers b;

    double submit(Plan p, unsigned n, bool timed) {
        @autoreleasepool {
            auto buffers = b;
            if (p.path == Path::fused) buffers.norm = nil;
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            check(cmd != nil, "no Metal command buffer");
            for (unsigned i = 0; i < n; ++i) check(dispatch_metal(cmd, kernels, p, buffers), "Metal encode failed");
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) {
                NSLog(@"QKV command: %@", cmd.error);
                throw std::runtime_error("Metal command failed");
            }
            if (!timed) return 0;
            const auto ns = (cmd.GPUEndTime - cmd.GPUStartTime) * 1e9;
            check(ns > 0 && cmd.GPUStartTime > 0, "Metal GPU timestamps unavailable");
            return ns / n;
        }
    }
public:
    Session(id<MTLDevice> device, id<MTLCommandQueue> q, MetalKernels ps, const Fixture &f, Plan p) : queue(q),
        kernels(ps), b{upload(device, f.x), upload(device, f.gamma), upload(device, f.weights),
            upload(device, f.weight_scales), allocate(device, p.elements()),
            allocate(device, p.shape.rows * p.groups() * sizeof(float)),
            allocate(device, p.shape.rows * p.columns() * sizeof(float)), allocate(device, p.norm_scratch_bytes())} {}

    Result read(Plan p, int byte) {
        std::memset(b.activation.contents, byte, b.activation.length);
        std::memset(b.activation_scales.contents, byte, b.activation_scales.length);
        std::memset(b.projection.contents, byte, b.projection.length);
        if (p.path == Path::staged) std::memset(b.norm.contents, byte, b.norm.length);
        submit(p, 1, false);
        Result out(p);
        std::memcpy(out.words.data(), b.activation.contents, b.activation.length);
        std::memcpy(out.scales.data(), b.activation_scales.contents, b.activation_scales.length);
        std::memcpy(out.projection.data(), b.projection.contents, b.projection.length);
        return out;
    }

    double time_ns(Plan p, unsigned n) { return submit(p, n, true); }
};

int main(int argc, char **argv) try {
    if (argc < 2) return 2;
    const std::string_view mode = argc > 2 ? argv[2] : "--test";
    if (mode != "--test" && mode != "--benchmark" && mode != "--baseline") return 2;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::cerr << "No Metal device; device parity and timing unmeasured\n";
            return 77;
        }
        std::cerr << device.name.UTF8String << '\n';
        NSError *error = nil;
        id<MTLLibrary> lib = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
        if (!lib) {
            NSLog(@"QKV library: %@", error);
            return 1;
        }
        const auto ps = MetalKernels::load(device, lib, &error);
        if (!ps.project) {
            NSLog(@"QKV pipeline: %@", error);
            return 1;
        }
        const Caps caps = ps.capabilities(device);
        if (plan(parity_shapes[0], caps).path == Path::engine) {
            std::cerr << "Metal device does not admit this SIMD/workgroup tile; parity and timing unmeasured\n";
            return 77;
        }
        id<MTLCommandQueue> q = [device newCommandQueue];
        check(q != nil, "no Metal queue");
        return run("metal", mode, caps, [&](const Fixture &f, Plan p) { return Session(device, q, ps, f, p); });
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
