#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "plan.hpp"

namespace ls::rope_kv {

struct CudaBuffers {
    const __half *k, *v;
    const KvAngle *angles; // [tokens, rotary / 2]
    const KvU32 *slots;    // [tokens], into destination [cache_tokens, heads, ...]
    const KvScale *scales; // [heads]; needed only for FP8
    std::uint8_t *cache_k, *cache_v;
    __half *scratch; // needed only for staged
};

namespace cuda_detail {

__device__ inline void rotate_lane(const __half *src, const KvAngle *angles, __half *dst, KvParams p, unsigned lane) {
    if (lane < p.rotary / 2) {
        const auto i = kv_pair_first(p, lane), j = kv_pair_second(p, i);
        const float a = __half2float(src[i]), b = __half2float(src[j]);
        const KvAngle w = angles[lane];
        dst[i] = __float2half_rn(fmaf(-b, w.sin, a * w.cos));
        dst[j] = __float2half_rn(fmaf(a, w.sin, b * w.cos));
    } else if (lane >= p.rotary) {
        dst[lane] = src[lane];
    }
}

static __global__ void rotate(CudaBuffers b, KvParams p) {
    const unsigned row = blockIdx.x, token = row / p.heads;
    const std::size_t begin = std::size_t(row) * p.dim;
    rotate_lane(b.k + begin, b.angles + std::size_t(token) * (p.rotary / 2), b.scratch + begin, p, threadIdx.x);
}

__device__ inline void q8_write(float x, KvQ8 *out, unsigned lane) {
    float amax = fabsf(x);
    for (unsigned offset = 16; offset != 0; offset >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    const float d = __fdiv_rn(amax, 127.f);
    const float inv = d ? __fdiv_rn(1.f, d) : 0.f;
    if (lane == 0) out->scale = __half_as_ushort(__float2half_rn(d));
    out->code[lane] = static_cast<KvI8>(roundf(x * inv));
}

template<bool Fused, bool Fp8>
__global__ void write(CudaBuffers b, KvParams p) {
    const unsigned row = blockIdx.x, d = threadIdx.x, token = row / p.heads, head = row % p.heads;
    const std::size_t begin = std::size_t(row) * p.dim;
    float key;
    if constexpr (Fused) {
        __shared__ __half k_row[256];
        rotate_lane(b.k + begin, b.angles + std::size_t(token) * (p.rotary / 2), k_row, p, d);
        __syncthreads();
        key = __half2float(k_row[d]);
    } else {
        key = __half2float(b.scratch[begin + d]);
    }
    const float value = __half2float(b.v[begin + d]);
    const std::size_t target = std::size_t(b.slots[token]) * p.heads + head;
    if constexpr (Fp8) {
        const KvScale s = b.scales[head];
        const auto offset = target * p.dim + d;
        b.cache_k[offset] = kv_e4m3(__float_as_uint(key * s.k_inv));
        b.cache_v[offset] = kv_e4m3(__float_as_uint(value * s.v_inv));
    } else {
        const auto block = target * (p.dim / 32) + d / 32;
        q8_write(key, reinterpret_cast<KvQ8 *>(b.cache_k) + block, d % 32);
        q8_write(value, reinterpret_cast<KvQ8 *>(b.cache_v) + block, d % 32);
    }
}

} // namespace cuda_detail

// Enqueue on the caller's stream, except for Path::engine which is untouched.
// Input, output and scratch ranges must not overlap. Slot IDs are lease-owned.
inline cudaError_t dispatch_cuda(Plan plan, CudaBuffers buffers, cudaStream_t stream) {
    using namespace cuda_detail;
    const auto p = plan.params();
    const auto rows = static_cast<unsigned>(plan.rows());
    if (plan.path == Path::staged) {
        rotate<<<rows, p.dim, 0, stream>>>(buffers, p);
        if (auto err = cudaGetLastError(); err != cudaSuccess) return err;
        if (p.fp8) write<false, true><<<rows, p.dim, 0, stream>>>(buffers, p);
        else write<false, false><<<rows, p.dim, 0, stream>>>(buffers, p);
    } else if (plan.path == Path::fused) {
        if (p.fp8) write<true, true><<<rows, p.dim, 0, stream>>>(buffers, p);
        else write<true, false><<<rows, p.dim, 0, stream>>>(buffers, p);
    } else {
        return cudaErrorNotSupported;
    }
    return cudaGetLastError();
}

} // namespace ls::rope_kv
