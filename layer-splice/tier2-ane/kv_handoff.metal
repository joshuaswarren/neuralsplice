#include <metal_stdlib>
using namespace metal;

struct KVLayout { uint layers, heads, tokens, dim, width, height; };

inline float kv_at(texture2d<half, access::read> kv, uint index, uint width) {
    return float(kv.read(uint2(index % width, index / width)).r);
}

// Reference single-query decode attention, one thread per (layer, KV head).
// Both benchmark arms use this exact kernel. It reads the attached texture
// directly; there is no layout-conversion pass or staging GPU buffer.
kernel void kv_attention(texture2d<half, access::read> kv [[texture(0)]],
    device const float *query [[buffer(0)]], device float *result [[buffer(1)]],
    constant KVLayout &l [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    if (id >= l.layers * l.heads) return;
    uint layer = id / l.heads, head = id % l.heads;
    uint row = l.tokens * l.dim, plane = l.heads * row;
    uint k = layer * 2 * plane + head * row, v = k + plane;
    uint q = id * l.dim;
    float acc[128] = {};
    float maximum = 0.0f, norm = 0.0f;
    float scale = rsqrt(float(l.dim));
    for (uint t = 0; t < l.tokens; ++t) {
        float dot = 0.0f;
        uint token = t * l.dim;
        for (uint d = 0; d < l.dim; ++d)
            dot += query[q + d] * kv_at(kv, k + token + d, l.width);
        dot *= scale;
        float next = t ? max(maximum, dot) : dot;
        float keep = t ? exp(maximum - next) : 0.0f;
        float weight = exp(dot - next);
        for (uint d = 0; d < l.dim; ++d)
            acc[d] = acc[d] * keep + weight * kv_at(kv, v + token + d, l.width);
        norm = norm * keep + weight;
        maximum = next;
    }
    for (uint d = 0; d < l.dim; ++d) result[q + d] = acc[d] / norm;
}
