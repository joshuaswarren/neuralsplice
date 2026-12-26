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
    id<MTLComputePipelineState> project_r4_full, project_r4_tail, project_r8_full, project_r8_tail;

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
        if (!(p.project_r4_full = pipeline(@"qkv_project_r4_full"))) return {};
        if (!(p.project_r4_tail = pipeline(@"qkv_project_r4_tail"))) return {};
        if (!(p.project_r8_full = pipeline(@"qkv_project_r8_full"))) return {};
        if (!(p.project_r8_tail = pipeline(@"qkv_project_r8_tail"))) return {};
        return p;
    }

    Caps capabilities(id<MTLDevice> device, bool qualified = false) const {
        if (!project || !project_r4_full || !project_r4_tail || !project_r8_full || !project_r8_tail ||
            norm.threadExecutionWidth != 32 || quant.threadExecutionWidth != 32 ||
            fused.threadExecutionWidth != 32 || project.threadExecutionWidth != 32 ||
            project_r4_full.threadExecutionWidth != 32 || project_r4_tail.threadExecutionWidth != 32 ||
            project_r8_full.threadExecutionWidth != 32 || project_r8_tail.threadExecutionWidth != 32) return {};
        return {32, unsigned(std::min({norm.maxTotalThreadsPerThreadgroup, quant.maxTotalThreadsPerThreadgroup,
                        fused.maxTotalThreadsPerThreadgroup, project.maxTotalThreadsPerThreadgroup,
                        project_r4_full.maxTotalThreadsPerThreadgroup, project_r4_tail.maxTotalThreadsPerThreadgroup,
                        project_r8_full.maxTotalThreadsPerThreadgroup, project_r8_tail.maxTotalThreadsPerThreadgroup})),
                unsigned(device.maxThreadgroupMemoryLength), qualified};
    }
};

inline bool dispatch_metal(id<MTLCommandBuffer> cmd, const MetalKernels &ps, Plan plan, const MetalBuffers &b) {
    if (plan.path == Path::engine) return false;
    const auto p = plan.shape.p;
    const auto rows = plan.shape.rows;
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    if (!enc) return false;
    const auto tg = MTLSizeMake(qkv_threads, 1, 1);
    const MTLSize pre = MTLSizeMake(rows, 1, 1);
    if (plan.path == Path::fused) {
        if (!ps.fused) { [enc endEncoding]; return false; }
        [enc setComputePipelineState:ps.fused];
        [enc setBuffer:b.input offset:0 atIndex:0];
        [enc setBuffer:b.gamma offset:0 atIndex:1];
        [enc setBuffer:b.activation offset:0 atIndex:4];
        [enc setBuffer:b.activation_scales offset:0 atIndex:5];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:pre threadsPerThreadgroup:tg];
    } else {
        if (!ps.norm || !ps.quant) { [enc endEncoding]; return false; }
        [enc setComputePipelineState:ps.norm];
        [enc setBuffer:b.input offset:0 atIndex:0];
        [enc setBuffer:b.gamma offset:0 atIndex:1];
        [enc setBuffer:b.norm offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:pre threadsPerThreadgroup:tg];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        [enc setComputePipelineState:ps.quant];
        [enc setBuffer:b.activation offset:0 atIndex:4];
        [enc setBuffer:b.activation_scales offset:0 atIndex:5];
        [enc setBuffer:b.norm offset:0 atIndex:7];
        [enc setBytes:&p length:sizeof(p) atIndex:8];
        [enc dispatchThreadgroups:pre threadsPerThreadgroup:tg];
    }
    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    id<MTLComputePipelineState> proj = ps.project;
    MTLSize proj_grid = MTLSizeMake(plan.tiles(), 1, 1);
    bool pass_rows = false;
    if (rows > 1u && rows <= 4u) {
        proj = (rows % 4u == 0u) ? ps.project_r4_full : ps.project_r4_tail;
        proj_grid = MTLSizeMake((rows + 3u) / 4u, plan.tiles(), 1);
        pass_rows = true;
    } else if (rows > 4u) {
        proj = (rows % 8u == 0u) ? ps.project_r8_full : ps.project_r8_tail;
        proj_grid = MTLSizeMake((rows + 7u) / 8u, plan.tiles(), 1);
        pass_rows = true;
    }
    if (!proj) { [enc endEncoding]; return false; }
    [enc setComputePipelineState:proj];
    [enc setBuffer:b.weights offset:0 atIndex:2];
    [enc setBuffer:b.weight_scales offset:0 atIndex:3];
    [enc setBuffer:b.activation offset:0 atIndex:4];
    [enc setBuffer:b.activation_scales offset:0 atIndex:5];
    [enc setBuffer:b.projection offset:0 atIndex:6];
    [enc setBytes:&p length:sizeof(p) atIndex:8];
    if (pass_rows) [enc setBytes:&rows length:sizeof(rows) atIndex:9];
    [enc dispatchThreadgroups:proj_grid threadsPerThreadgroup:tg];
    [enc endEncoding];
    return true;
}

} // namespace ls::rms_qkv
