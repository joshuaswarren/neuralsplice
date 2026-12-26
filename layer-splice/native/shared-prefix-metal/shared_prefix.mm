#include "shared_prefix.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace ls::shared_prefix {
namespace {

// Identical scalar layout in shared_prefix.metal.
struct Params {
    std::uint32_t prefix_len, prefix_stride, tail_stride, agents, kv_heads;
    std::uint32_t heads, head_dim, prefix_parts, agent_base;
    float scale;
};
static_assert(sizeof(Params) == 40);

id<MTLComputePipelineState> pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) throw std::runtime_error(std::string("Missing Metal function ") + name.UTF8String);
    NSError *err = nil;
    auto pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) throw std::runtime_error(std::string(name.UTF8String) + ": " + err.localizedDescription.UTF8String);
    return pso;
}

}  // namespace

Attention::Attention(id<MTLDevice> dev, id<MTLLibrary> lib, unsigned ratio, unsigned d)
    : scalar_(pipeline(dev, lib, [NSString stringWithFormat:@"attn_prefix_b1_r%u_d%u", ratio, d])),
      tiled_(pipeline(dev, lib, [NSString stringWithFormat:@"attn_prefix_b8_r%u_d%u", ratio, d])),
      tail_(pipeline(dev, lib, [NSString stringWithFormat:@"attn_tail_r%u_d%u", ratio, d])),
      merge_(pipeline(dev, lib, @"attn_merge")) {}

void Attention::encode(id<MTLCommandBuffer> cmd, Shape shape, const Buffers &b, bool shared) const {
    Params p{shape.prefix_len, prefix_stride(shape.prefix_len), shape.tail_stride, shape.agents,
             shape.kv_heads, shape.kv_heads * shape.ratio, shape.head_dim, prefix_parts(shape.prefix_len),
             0, 1.0f / std::sqrt(float(shape.head_dim))};

    // Single concurrent encoder: prefix partitions [0..prefix_parts-1] and private
    // tails [prefix_parts] write disjoint slices of part_o/part_ms and can overlap
    // on the GPU before one buffer barrier into attn_merge.
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    enc.label = shared ? @"Shared prefix attention" : @"Independent prefix attention";

    if (p.prefix_parts) {
        const auto plan = dispatch(shape.agents, shared);
        [enc setBuffer:b.q offset:0 atIndex:0];
        [enc setBuffer:b.prefix_k offset:0 atIndex:1];
        [enc setBuffer:b.prefix_v offset:0 atIndex:2];
        [enc setBuffer:b.part_o offset:0 atIndex:3];
        [enc setBuffer:b.part_ms offset:0 atIndex:4];
        if (plan.tiled_groups) {
            p.agent_base = 0;
            [enc setComputePipelineState:tiled_];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            // Two threadgroups per KV head (up to 2 query heads each) keep
            // threadgroup SRAM under 10 KiB (3 TG/core) and double grid width.
            [enc dispatchThreadgroups:MTLSizeMake(plan.tiled_groups, p.kv_heads * 2u, p.prefix_parts)
                threadsPerThreadgroup:MTLSizeMake(p.head_dim, 1, 1)];
        }
        if (plan.scalar_groups) {
            p.agent_base = plan.scalar_base;
            [enc setComputePipelineState:scalar_];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(plan.scalar_groups, p.kv_heads, p.prefix_parts)
                threadsPerThreadgroup:MTLSizeMake(p.head_dim, 1, 1)];
        }
    }

    p.agent_base = 0;
    [enc setComputePipelineState:tail_];
    [enc setBuffer:b.q offset:0 atIndex:0];
    [enc setBuffer:b.tail_k offset:0 atIndex:1];
    [enc setBuffer:b.tail_v offset:0 atIndex:2];
    [enc setBuffer:b.part_o offset:0 atIndex:3];
    [enc setBuffer:b.part_ms offset:0 atIndex:4];
    [enc setBytes:&p length:sizeof(p) atIndex:5];
    [enc setBuffer:b.tail_lengths offset:0 atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(p.kv_heads, p.agents, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

    [enc setComputePipelineState:merge_];
    [enc setBuffer:b.part_o offset:0 atIndex:0];
    [enc setBuffer:b.part_ms offset:0 atIndex:1];
    [enc setBuffer:b.out offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((shape.rows() + 3u) / 4u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
}

}  // namespace ls::shared_prefix
