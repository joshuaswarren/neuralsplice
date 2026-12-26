#pragma once

#import <Metal/Metal.h>

#include "schedule.hpp"

namespace ls::shared_prefix {

struct Shape {
    unsigned agents, kv_heads, ratio, head_dim, prefix_len, tail_stride;
    constexpr std::size_t rows() const { return std::size_t(agents) * kv_heads * ratio; }
    constexpr std::size_t part_rows() const { return rows() * (prefix_parts(prefix_len) + 1); }
};

// Q and output: float32 [agent][query_head][D].
// Prefix K/V: float16 [kv_head][prefix_stride(prefix_len)][D], zero-padded.
// Tail K/V: float16 [agent][kv_head][tail_stride][D], lengths: uint32 [agent].
// The caller packs agents using Batch::input_rows and can reuse one resident
// prefix K/V pair across calls. Scratch is exclusive until the command completes:
// part_o has part_rows()*D floats, part_ms has part_rows()*2 floats.
struct Buffers {
    id<MTLBuffer> q, prefix_k, prefix_v, tail_k, tail_v, tail_lengths;
    id<MTLBuffer> part_o, part_ms, out;
};

// One pipeline set per (query/KV head ratio, head dimension): ratios 3 or 4,
// dimensions 64 or 128. Uses a single command buffer supplied by the caller,
// without host staging, waits, or allocations in encode().
class Attention {
public:
    Attention(id<MTLDevice> device, id<MTLLibrary> library, unsigned ratio, unsigned head_dim);
    void encode(id<MTLCommandBuffer> cmd, Shape shape, const Buffers &buffers, bool shared = true) const;

private:
    id<MTLComputePipelineState> scalar_, tiled_, tail_, merge_;
};

}  // namespace ls::shared_prefix
