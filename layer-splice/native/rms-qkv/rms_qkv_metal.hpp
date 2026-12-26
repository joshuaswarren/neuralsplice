#pragma once

#import <Metal/Metal.h>
#include "plan.hpp"
#include <algorithm>

namespace ls::rms_qkv {

struct MetalBuffers {
    id<MTLBuffer> input, gamma, weights, weight_scales, activation, activation_scales, projection, norm;
};

struct MetalKernels {
    id<MTLComputePipelineState> norm, quant, fused, project;

    static MetalKernels load(id<MTLDevice> device, id<MTLLibrary> lib, NSError **err) {
        const auto pipeline = [&](NSString *name) {
            id<MTLFunction> fn = [lib newFunctionWithName:name];
            return fn ? [device newComputePipelineStateWithFunction:fn error:err] : nil;
        };
        MetalKernels p{};
        if (!(p.norm = pipeline(@"qkv_norm"))) return {};
        if (!(p.quant = pipeline(@"qkv_quant"))) return {};
        if (!(p.fused = pipeline(@"qkv_fused_prepass"))) return {};
        if (!(p.project = pipeline(@"qkv_project"))) return {};
        return p;
    }

    Caps capabilities(id<MTLDevice> device, bool qualified = false) const {
        if (!project || norm.threadExecutionWidth != 32 || quant.threadExecutionWidth != 32 ||
            fused.threadExecutionWidth != 32 || project.threadExecutionWidth != 32) return {};
        return {32, unsigned(std::min({norm.maxTotalThreadsPerThreadgroup, quant.maxTotalThreadsPerThreadgroup,
                        fused.maxTotalThreadsPerThreadgroup, project.maxTotalThreadsPerThreadgroup})),
                unsigned(device.maxThreadgroupMemoryLength), qualified};
    }
};

inline bool dispatch_metal(id<MTLCommandBuffer> cmd, const MetalKernels &ps, Plan plan, const MetalBuffers &b) {
    if (plan.path == Path::engine) return false;
    const auto p = plan.shape.p;
    const auto rows = plan.shape.rows;
    const auto pass = [&](id<MTLComputePipelineState> pipeline, MTLSize grid) {
        if (!pipeline) return false;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return false;
        [enc setComputePipelineState:pipeline];
        if (pipeline == ps.norm || pipeline == ps.fused) {
            [enc setBuffer:b.input offset:0 atIndex:0];
            [enc setBuffer:b.gamma offset:0 atIndex:1];
        }
        if (pipeline == ps.project) {
            [enc setBuffer:b.weights offset:0 atIndex:2];
            [enc setBuffer:b.weight_scales offset:0 atIndex:3];
            [enc setBuffer:b.projection offset:0 atIndex:6];
        }
        if (pipeline != ps.norm) {
            [enc setBuffer:b.activation offset:0 atIndex:4];
            [enc setBuffer:b.activation_scales offset:0 atIndex:5];
        }
        if (pipeline == ps.norm || pipeline == ps.quant) [enc setBuffer:b.norm offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:MTLSizeMake(qkv_threads, 1, 1)];
        [enc endEncoding];
        return true;
    };
    // Tracked buffers and one command buffer enforce producer/consumer ordering.
    const MTLSize pre = MTLSizeMake(rows, 1, 1);
    const bool prepared = plan.path == Path::fused ? pass(ps.fused, pre) : pass(ps.norm, pre) && pass(ps.quant, pre);
    return prepared && pass(ps.project, MTLSizeMake(plan.tiles(), rows, 1));
}

} // namespace ls::rms_qkv
