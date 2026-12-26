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
    if (p.prefix_parts) {
        const auto plan = dispatch(shape.agents, shared);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        enc.label = shared ? @"Shared prefix" : @"Independent prefix";
        [enc setBuffer:b.q offset:0 atIndex:0];
        [enc setBuffer:b.prefix_k offset:0 atIndex:1];
        [enc setBuffer:b.prefix_v offset:0 atIndex:2];
        [enc setBuffer:b.part_o offset:0 atIndex:3];
        [enc setBuffer:b.part_ms offset:0 atIndex:4];
        auto encode_prefix = [&](id<MTLComputePipelineState> pso, unsigned groups, unsigned base) {
            if (!groups) return;
            p.agent_base = base;
            [enc setComputePipelineState:pso];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            // Both slices of a 16-row batch are neighbors on x, reading the
            // same 512-token partition. L2 sharing is opportunistic, not a
            // promise that two threadgroups issue a single physical DRAM read.
            [enc dispatchThreadgroups:MTLSizeMake(groups, p.kv_heads, p.prefix_parts)
                threadsPerThreadgroup:MTLSizeMake(p.head_dim, 1, 1)];
        };
        encode_prefix(tiled_, plan.tiled_groups, 0);
        encode_prefix(scalar_, plan.scalar_groups, plan.scalar_base);
        [enc endEncoding];
    }

    // Separate passes let Metal track the producer/consumer dependencies on
    // the scratch buffers. Each tail is private to its packed agent row.
    id<MTLComputeCommandEncoder> tail = [cmd computeCommandEncoder];
    tail.label = @"Private tails";
    [tail setComputePipelineState:tail_];
    [tail setBuffer:b.q offset:0 atIndex:0];
    [tail setBuffer:b.tail_k offset:0 atIndex:1];
    [tail setBuffer:b.tail_v offset:0 atIndex:2];
    [tail setBuffer:b.part_o offset:0 atIndex:3];
    [tail setBuffer:b.part_ms offset:0 atIndex:4];
    [tail setBytes:&p length:sizeof(p) atIndex:5];
    [tail setBuffer:b.tail_lengths offset:0 atIndex:6];
    [tail dispatchThreadgroups:MTLSizeMake(p.kv_heads, p.agents, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [tail endEncoding];

    id<MTLComputeCommandEncoder> merge = [cmd computeCommandEncoder];
    merge.label = @"Merge softmax partitions";
    [merge setComputePipelineState:merge_];
    [merge setBuffer:b.part_o offset:0 atIndex:0];
    [merge setBuffer:b.part_ms offset:0 atIndex:1];
    [merge setBuffer:b.out offset:0 atIndex:2];
    [merge setBytes:&p length:sizeof(p) atIndex:3];
    [merge dispatchThreadgroups:MTLSizeMake(shape.rows(), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(p.head_dim / 4, 1, 1)];
    [merge endEncoding];
}

}  // namespace ls::shared_prefix
