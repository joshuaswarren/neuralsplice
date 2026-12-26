#pragma once

#import <Metal/Metal.h>

#include <cstddef>
#include <cstdint>
#include <optional>

namespace ls::quant_verify {

enum class Format : std::uint32_t { q4_k, q6_k, mxfp4 };

struct Shape {
    std::uint32_t rows, cols, batch;
};
static_assert(sizeof(Shape) == 12);  // Metal shader ABI

constexpr unsigned block_elements(Format f) { return f == Format::mxfp4 ? 32 : 256; }
constexpr unsigned block_bytes(Format f) {
    switch (f) {
    case Format::q4_k: return 144;
    case Format::q6_k: return 210;
    case Format::mxfp4: return 17;
    }
    return 0;
}
constexpr std::size_t packed_bytes(Format f, Shape s) {
    return std::size_t(s.rows) * (s.cols / block_elements(f)) * block_bytes(f);
}
constexpr std::size_t scratch_bytes(Shape s) { return std::size_t(s.rows) * s.cols * 2; }

// Width buckets limit register pressure in the per-output-channel dot.
// Ineligible shapes should use the caller's existing projection path.
struct Dispatch { unsigned width, index; };
constexpr std::optional<Dispatch> select(Format f, Shape s) {
    if (!block_bytes(f) || !s.rows || !s.cols || s.cols % block_elements(f) ||
        s.batch < 1 || s.batch > 8) return std::nullopt;
    if (s.batch <= 1) return Dispatch{1, 0};
    if (s.batch <= 2) return Dispatch{2, 1};
    if (s.batch <= 4) return Dispatch{4, 2};
    return Dispatch{8, 3};
}

// The benchmark's separate packed -> half -> projection path. Scratch has
// scratch_bytes(shape) bytes. Public projection tensors are row-major
// weights [N,K] (packed independently per N), FP32 x[B,K], and FP32 y[B,N].
// This reference encoder assumes its fixture has already passed select().
class Materialized {
public:
    Materialized(id<MTLDevice>, id<MTLLibrary>, Format);
    void expand(id<MTLCommandBuffer>, Shape, id<MTLBuffer> packed, id<MTLBuffer> scratch) const;
    void dot(id<MTLCommandBuffer>, Shape, id<MTLBuffer> scratch, id<MTLBuffer> x, id<MTLBuffer> y) const;
private:
    Format format_;
    id<MTLComputePipelineState> expand_, dot_[4];
};

// Opt-in projection; the caller owns the command buffer, packed row-major
// weights and float32 activations/output. Encode neither allocates scratch
// nor waits. Returns false without encoding if the shape is ineligible.
class Fused {
public:
    Fused(id<MTLDevice>, id<MTLLibrary>, Format);
    bool encode(id<MTLCommandBuffer>, Shape, id<MTLBuffer> packed, id<MTLBuffer> x, id<MTLBuffer> y) const;
private:
    Format format_;
    unsigned rows_per_group_ = 4;
    id<MTLComputePipelineState> dot_[4];
};

}  // namespace ls::quant_verify
