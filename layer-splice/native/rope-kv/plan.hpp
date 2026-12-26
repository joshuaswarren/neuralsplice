#pragma once

#include "kernel_layout.h"
#include <cstddef>
#include <cstdint>
#include <limits>

namespace ls::rope_kv {

enum class Format { q8_0, fp8_e4m3fn };
enum class Order { interleaved, split_half };
enum class Path { engine, staged, fused };
enum class Intent { automatic, measure_staged, measure_fused };

struct Shape {
    KvU32 tokens, heads, dim, rotary, cache_tokens;
    Format format;
    Order order;
};

struct Caps {
    unsigned simd_width;
    unsigned max_threads;
    bool distinct_cache_slots; // scheduler owns one unique in-range slot per token
    bool fused_qualified = false; // same device, format and geometry passed parity and timing
};

struct Plan {
    Shape shape;
    Path path;
    std::size_t rows() const { return std::size_t(shape.tokens) * shape.heads; }
    std::size_t cache_rows() const { return std::size_t(shape.cache_tokens) * shape.heads; }
    std::size_t row_bytes() const {
        return shape.format == Format::q8_0 ? (shape.dim / 32) * sizeof(KvQ8) : shape.dim;
    }
    std::size_t scratch_bytes() const {
        return path == Path::staged ? rows() * shape.dim * sizeof(KvU16) : 0;
    }
    std::size_t avoided_scratch_traffic() const { return rows() * shape.dim * 2 * sizeof(KvU16); }
    // Logical dense tensor traffic, not measured DRAM bytes (metadata and cache effects excluded).
    std::size_t fused_payload_bytes() const {
        return rows() * (2 * shape.dim * sizeof(KvU16) + 2 * row_bytes());
    }
    KvParams params() const {
        return {shape.heads, shape.dim, shape.rotary, shape.order == Order::split_half,
                shape.format == Format::fp8_e4m3fn};
    }
};

inline Plan plan(Shape shape, Caps caps, Intent intent = Intent::automatic) {
    auto [tokens, heads, dim, rotary, cache_tokens, format, order] = shape;
    const auto rows = std::uint64_t(tokens) * heads;
    const bool supported =
        tokens && heads && tokens <= cache_tokens && rows <= std::numeric_limits<std::int32_t>::max() &&
        dim && dim <= 256 && dim % 32 == 0 && rotary && rotary <= dim && rotary % 2 == 0 &&
        caps.simd_width == 32 && caps.max_threads >= dim && caps.distinct_cache_slots &&
        (format == Format::q8_0 || format == Format::fp8_e4m3fn) &&
        (order == Order::split_half || order == Order::interleaved);
    if (!supported) return {shape, Path::engine};
    const bool fused = intent == Intent::measure_fused || (intent == Intent::automatic && caps.fused_qualified);
    return {shape, fused ? Path::fused : Path::staged};
}

} // namespace ls::rope_kv
