#include "quant_verify.hpp"

#include <stdexcept>
#include <string>

namespace ls::quant_verify {
namespace {

constexpr unsigned widths[] = {1, 2, 4, 8};
NSString *suffix(Format f) {
    switch (f) {
    case Format::q4_k: return @"q4k";
    case Format::q6_k: return @"q6k";
    case Format::mxfp4: return @"mxfp4";
    }
    throw std::invalid_argument("unsupported packed weight format");
}

id<MTLComputePipelineState> pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) throw std::runtime_error(std::string("missing shader: ") + name.UTF8String);
    NSError *error = nil;
    auto p = [dev newComputePipelineStateWithFunction:fn error:&error];
    if (!p) throw std::runtime_error(std::string(name.UTF8String) + ": " + error.localizedDescription.UTF8String);
    if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 128)
        throw std::runtime_error("projection needs SIMD32 and 128-thread groups");
    return p;
}

void dispatch_dot(id<MTLCommandBuffer> cmd, id<MTLComputePipelineState> p, NSString *label,
                  Shape s, id<MTLBuffer> w, id<MTLBuffer> x, id<MTLBuffer> y, unsigned rows_per_group = 4) {
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    enc.label = label;
    [enc setComputePipelineState:p];
    [enc setBuffer:w offset:0 atIndex:0];
    [enc setBuffer:x offset:0 atIndex:1];
    [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&s length:sizeof(s) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((s.rows - 1) / rows_per_group + 1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
}

}  // namespace

Materialized::Materialized(id<MTLDevice> dev, id<MTLLibrary> lib, Format f) : format_(f) {
    expand_ = pipeline(dev, lib, [@"expand_" stringByAppendingString:suffix(f)]);
    for (unsigned i = 0; i < 4; ++i)
        dot_[i] = pipeline(dev, lib, [NSString stringWithFormat:@"fp16_dot_w%u", widths[i]]);
}

void Materialized::expand(id<MTLCommandBuffer> cmd, Shape s, id<MTLBuffer> packed, id<MTLBuffer> scratch) const {
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    enc.label = @"Expand packed weights to FP16";
    [enc setComputePipelineState:expand_];
    [enc setBuffer:packed offset:0 atIndex:0];
    [enc setBuffer:scratch offset:0 atIndex:1];
    [enc setBytes:&s length:sizeof(s) atIndex:2];
    [enc dispatchThreads:MTLSizeMake(s.cols, s.rows, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
}

void Materialized::dot(id<MTLCommandBuffer> cmd, Shape s, id<MTLBuffer> scratch,
                       id<MTLBuffer> x, id<MTLBuffer> y) const {
    dispatch_dot(cmd, dot_[select(format_, s).value().index], @"Batched FP16 dot", s, scratch, x, y);
}

Fused::Fused(id<MTLDevice> dev, id<MTLLibrary> lib, Format f) : format_(f) {
    // A prior metallib remains usable as the scalar control for ABBA.
    mxfp4_pairs_ = f == Format::mxfp4 && [lib.functionNames containsObject:@"fused_mxfp4_pair_w1"];
    for (unsigned i = 0; i < 4; ++i) {
        NSString *layout = mxfp4_pairs_ && widths[i] <= 2 ? @"mxfp4_pair" : suffix(f);
        dot_[i] = pipeline(dev, lib, [NSString stringWithFormat:@"fused_%@_w%u", layout, widths[i]]);
    }
}

bool Fused::encode(id<MTLCommandBuffer> cmd, Shape s, id<MTLBuffer> packed,
                   id<MTLBuffer> x, id<MTLBuffer> y) const {
    const auto dispatch = select(format_, s);
    if (!dispatch) return false;
    const unsigned rows_per_group = mxfp4_pairs_ && dispatch->width <= 2 ? 8 : 4;
    dispatch_dot(cmd, dot_[dispatch->index], @"Fused packed weight dot", s, packed, x, y, rows_per_group);
    return true;
}

}  // namespace ls::quant_verify
