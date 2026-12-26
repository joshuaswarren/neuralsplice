#pragma once

#include "layout.h"
#include <cstddef>

namespace ls::rms_qkv {

enum class Path { engine, staged, fused };
enum class Request { automatic, control, trial };

struct Shape {
    QkvWord rows;
    QkvParams p;
};

struct Caps {
    unsigned simd_width, threads, shared_bytes;
    bool fused_qualified = false;
};

// Fixed shared tile: 16 KiB of source FP16 plus eight SIMD partials and inverse RMS.
constexpr unsigned norm_shared_bytes = qkv_max_dim * 2 + (qkv_tile_columns + 1) * sizeof(float);

struct Plan {
    Shape shape;
    Path path;
    std::size_t elements() const { return std::size_t(shape.rows) * shape.p.dim; }
    std::size_t groups() const { return shape.p.dim / qkv_simd; }
    std::size_t columns() const { return std::size_t(shape.p.q) + shape.p.k + shape.p.v; }
    std::size_t tiles() const { return (columns() + qkv_tile_columns - 1) / qkv_tile_columns; }
    std::size_t norm_scratch_bytes() const { return path == Path::staged ? elements() * 2 : 0; }
    std::size_t removed_norm_bytes() const { return path == Path::fused ? elements() * 4 : 0; }
    unsigned launches() const { return path == Path::staged ? 3 : path == Path::fused ? 2 : 0; }
};

inline Plan plan(Shape s, Caps caps, Request req = Request::automatic) {
    Plan out{s, Path::engine};
    if (!s.rows || s.rows > 65535 || !s.p.q || !s.p.k || !s.p.v || out.columns() > 65535 ||
        !s.p.dim || s.p.dim > qkv_max_dim || s.p.dim % qkv_simd ||
        caps.simd_width != qkv_simd || caps.threads < qkv_threads || caps.shared_bytes < norm_shared_bytes)
        return out;
    out.path = req == Request::trial || (req == Request::automatic && caps.fused_qualified) ? Path::fused : Path::staged;
    return out;
}

} // namespace ls::rms_qkv
