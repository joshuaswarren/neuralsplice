#pragma once

// Objective-C++ client; compile with ARC and link Metal.
#import <Metal/Metal.h>
#include "plan.hpp"
#include <algorithm>

namespace ls::rope_kv {

struct MetalBuffers {
    id<MTLBuffer> k, v, angles, slots, scales, cache_k, cache_v, scratch;
};

struct MetalKernels {
    id<MTLComputePipelineState> rotate, quant, fused;

    static MetalKernels load(id<MTLDevice> device, id<MTLLibrary> lib, NSError **error) {
        id<MTLComputePipelineState> rotate = [device newComputePipelineStateWithFunction:
            [lib newFunctionWithName:@"rope_stage"] error:error];
        if (!rotate) return {};
        id<MTLComputePipelineState> quant = [device newComputePipelineStateWithFunction:
            [lib newFunctionWithName:@"rope_quant"] error:error];
        if (!quant) return {};
        id<MTLComputePipelineState> fused = [device newComputePipelineStateWithFunction:
            [lib newFunctionWithName:@"rope_fused"] error:error];
        return fused ? MetalKernels{rotate, quant, fused} : MetalKernels{};
    }

    Caps capabilities(bool distinct_slots, bool qualified = false) const {
        if (!fused || rotate.threadExecutionWidth != 32 || quant.threadExecutionWidth != 32 ||
            fused.threadExecutionWidth != 32) return {};
        return {32, static_cast<unsigned>(std::min({rotate.maxTotalThreadsPerThreadgroup,
                    quant.maxTotalThreadsPerThreadgroup, fused.maxTotalThreadsPerThreadgroup})),
                distinct_slots, qualified};
    }
};

// Encode on the caller's command buffer. Separate encoders preserve the
// staged dependency for normal hazard-tracked buffers. The fused path has no
// global scratch or cross-encoder dependency. The engine owns buffer lifetime.
inline bool dispatch_metal(id<MTLCommandBuffer> command, const MetalKernels &kernels,
                           Plan plan, const MetalBuffers &buffers) {
    if (plan.path == Path::engine) return false;
    const auto p = plan.params();
    const auto encode = [&](id<MTLComputePipelineState> pipeline, bool stage, bool read_scratch) {
        if (!pipeline) return false;
        id<MTLComputeCommandEncoder> enc = [command computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&p length:sizeof(p) atIndex:7];
        if (!read_scratch) {
            [enc setBuffer:buffers.k offset:0 atIndex:0];
            [enc setBuffer:buffers.angles offset:0 atIndex:2];
        }
        if (!stage) {
            [enc setBuffer:buffers.v offset:0 atIndex:1];
            [enc setBuffer:buffers.slots offset:0 atIndex:3];
            [enc setBuffer:buffers.scales offset:0 atIndex:4]; // Metal requires a binding for either format
            [enc setBuffer:buffers.cache_k offset:0 atIndex:5];
            [enc setBuffer:buffers.cache_v offset:0 atIndex:6];
        }
        if (stage || read_scratch) [enc setBuffer:buffers.scratch offset:0 atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(plan.rows(), 1, 1) threadsPerThreadgroup:MTLSizeMake(p.dim, 1, 1)];
        [enc endEncoding];
        return true;
    };
    if (plan.path == Path::fused) return encode(kernels.fused, false, false);
    return encode(kernels.rotate, true, false) && encode(kernels.quant, false, true);
}

} // namespace ls::rope_kv
