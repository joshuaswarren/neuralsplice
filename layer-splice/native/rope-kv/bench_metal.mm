#import <Foundation/Foundation.h>
#include "rope_kv_metal.hpp"
#include "bench.hpp"

using namespace ls::rope_kv;
using namespace ls::rope_kv::test;

static id<MTLBuffer> allocate(id<MTLDevice> device, std::size_t size) {
    id<MTLBuffer> b = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    require(b != nil, "Metal buffer allocation failed");
    return b;
}

template<class T>
static id<MTLBuffer> upload(id<MTLDevice> device, const std::vector<T> &data) {
    auto b = allocate(device, data.size() * sizeof(T));
    std::memcpy(b.contents, data.data(), data.size() * sizeof(T));
    return b;
}

class Session {
    id<MTLCommandQueue> queue;
    MetalKernels kernels;
    std::size_t size;
    MetalBuffers b;

    double submit(Plan p, int repeats, bool timed) {
        @autoreleasepool {
            auto current = b;
            if (!p.scratch_bytes()) current.scratch = nil;
            id<MTLCommandBuffer> command = [queue commandBuffer];
            require(command != nil, "Metal command buffer creation failed");
            for (int i = 0; i < repeats; ++i)
                require(dispatch_metal(command, kernels, p, current), "Metal encode failed");
            [command commit];
            [command waitUntilCompleted];
            if (command.status != MTLCommandBufferStatusCompleted) {
                NSLog(@"Rotary KV dispatch: %@", command.error);
                throw std::runtime_error("Metal command failed");
            }
            if (!timed) return 0;
            double duration = command.GPUEndTime - command.GPUStartTime;
            require(duration > 0 && command.GPUStartTime > 0, "Metal GPU timestamps unavailable");
            return duration * 1e9 / repeats;
        }
    }
public:
    Session(id<MTLDevice> device, id<MTLCommandQueue> q, MetalKernels ps, const Fixture &f, Plan p)
        : queue(q), kernels(ps), size(p.cache_rows() * p.row_bytes()),
          b{upload(device, f.k), upload(device, f.v), upload(device, f.angles), upload(device, f.slots),
            upload(device, f.scales), allocate(device, size), allocate(device, size),
            allocate(device, p.scratch_bytes())} {}

    Planes submit_read(Plan p) {
        std::memset(b.cache_k.contents, Fixture::untouched, size);
        std::memset(b.cache_v.contents, Fixture::untouched, size);
        submit(p, 1, false);
        const auto *k = static_cast<const std::uint8_t *>(b.cache_k.contents);
        const auto *v = static_cast<const std::uint8_t *>(b.cache_v.contents);
        return {{k, k + size}, {v, v + size}};
    }

    double time_ns(Plan p, int repeats) { return submit(p, repeats, true); }
};

int main(int argc, char **argv) try {
    if (argc < 2) return 2;
    const std::string_view arg = argc > 2 ? argv[2] : "--test";
    if (arg != "--test" && arg != "--benchmark" && arg != "--baseline") return 2;
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::cerr << "No Metal device available; device parity and timing unmeasured\n";
            return 77;
        }
        std::cerr << device.name.UTF8String << '\n';
        NSError *error = nil;
        NSURL *url = [NSURL fileURLWithPath:@(argv[1])];
        id<MTLLibrary> lib = [device newLibraryWithURL:url error:&error];
        if (!lib) {
            NSLog(@"Metal library: %@", error);
            return 1;
        }
        const auto kernels = MetalKernels::load(device, lib, &error);
        if (!kernels.fused) {
            NSLog(@"Metal compute pipelines: %@", error);
            return 1;
        }
        const auto caps = kernels.capabilities(true);
        if (caps.simd_width != 32) {
            std::cerr << "No compatible Metal SIMD width; device parity and timing unmeasured\n";
            return 77;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        require(queue != nil, "Metal command queue creation failed");
        if (arg != "--test") csv_header();
        return run("metal", arg != "--test", arg == "--baseline", caps,
                   [&](const Fixture &fixture, Plan p) { return Session(device, queue, kernels, fixture, p); });
    }
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
