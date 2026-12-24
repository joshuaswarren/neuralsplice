// Qualia Pro A100 Round 2, Family B: kernel_b2_q4_gemm_vec.cu and its
// kernel_b_q4_gemm.cu helpers (archive SHA-256 5006e2c927f6a83912f8fb09a34a2867d4335332898866bd2a7825961f76341a).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "qualia_q4_layout.h"

namespace ls_qualia_q4 {
namespace {

constexpr int threads = rows_per_block * slots_per_row;

template<int Bytes>
__device__ __forceinline__ void stage_copy(void * shared, const void * global) {
    const auto address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2;" :: "r"(address), "l"(global), "n"(Bytes));
}

__device__ __forceinline__ unsigned short read_u16(const unsigned char * p) {
    return p[0] | (p[1] << 8);
}

__device__ __forceinline__ float read_half(const unsigned char * p) {
    return __half2float(__ushort_as_half(read_u16(p)));
}

struct SlotHeader { float sl, sh, ml, mh; };

template<Format F>
__device__ __forceinline__ SlotHeader slot_header(const unsigned char * block, int slot) {
    if constexpr (F == Format::q4_k) {
        const int group = 2 * (slot >> 2);
        const auto lo = q4_k_scale(block + 4, group);
        const auto hi = q4_k_scale(block + 4, group + 1);
        const float d = read_half(block), dmin = read_half(block + 2);
        return {__fmul_rn(d, lo.scale), __fmul_rn(d, hi.scale), __fmul_rn(dmin, lo.min), __fmul_rn(dmin, hi.min)};
    } else if constexpr (F == Format::compact_q4) {
        const float d = read_half(block + 2 * (slot >> 1));
        return {d, d, 0.0f, 0.0f};
    } else {
        const int group = slot >> 1;
        const int lo = (block[4 + (group >> 1)] >> (4 * (group & 1))) & 15;
        const int hi = (read_u16(block + 2) >> (2 * group)) & 3;
        const float d = __fmul_rn(read_half(block), (lo | (hi << 4)) - 32);
        return {d, d, 0.0f, 0.0f};
    }
}

template<Format F>
__device__ __forceinline__ float weight(float scale, float min, unsigned q) {
    if constexpr (F == Format::q4_k) return __fsub_rn(__fmul_rn(scale, q), min);
    if constexpr (F == Format::compact_q4) return __fmul_rn(scale, static_cast<int>(q) - 8);
    return __fmul_rn(scale, iq4_nl(q));
}

template<int MV>
__device__ __forceinline__ void accumulate(float (&acc)[4 * MV], float w, const float4 * x) {
    for (int v = 0; v < MV; ++v) {
        const float4 a = x[v * slots_per_row];
        acc[4 * v + 0] = fmaf(w, a.x, acc[4 * v + 0]);
        acc[4 * v + 1] = fmaf(w, a.y, acc[4 * v + 1]);
        acc[4 * v + 2] = fmaf(w, a.z, acc[4 * v + 2]);
        acc[4 * v + 3] = fmaf(w, a.w, acc[4 * v + 3]);
    }
}

template<Format F, int M>
__global__ void q4_gemm(const unsigned char * __restrict__ w, const float * __restrict__ x,
                        float * __restrict__ y, int n, int blocks_k) {
    constexpr int bs = block_bytes<F>;
    constexpr int mv = M / 4;
    const int tid = threadIdx.x, row = tid / slots_per_row, slot = tid % slots_per_row;
    const auto * w_tile = w + static_cast<size_t>(blockIdx.x) * rows_per_block * blocks_k * bs;
    float acc[M]{};
    __shared__ unsigned long long staged_w[2][rows_per_block * block_bytes<Format::q4_k> / 8];
    __shared__ float4 staged_x[2][block_k * mv];
    auto issue = [&](int stage, int sb) {
        for (int u = tid; u < rows_per_block * bs / 8; u += threads) {
            const int r = u / (bs / 8), word = u % (bs / 8);
            stage_copy<8>(&staged_w[stage][u], w_tile + (static_cast<size_t>(r) * blocks_k + sb) * bs + 8 * word);
        }
        const auto * x_tile = x + static_cast<size_t>(sb) * block_k * M;
        for (int u = tid; u < block_k * mv; u += threads) {
            stage_copy<16>(&staged_x[stage][u], x_tile + activation_offset<F, M>(u));
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    issue(0, 0);
    for (int sb = 0; sb < blocks_k; ++sb) {
        const int stage = sb & 1;
        if (sb + 1 < blocks_k) {
            issue(stage ^ 1, sb + 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
        const auto * block = reinterpret_cast<const unsigned char *>(staged_w[stage]) + row * bs;
        const auto bits = staged_w[stage][(row * bs + nibble_offset<F>) / 8 + slot];
        const auto [sl, sh, ml, mh] = slot_header<F>(block, slot);
        const float4 * tile = &staged_x[stage][slot];
        for (int i = 0; i < 8; ++i) {
            const float wl = weight<F>(sl, ml, static_cast<unsigned>(bits >> (8 * i)) & 15u);
            const float wh = weight<F>(sh, mh, static_cast<unsigned>(bits >> (8 * i + 4)) & 15u);
            accumulate<mv>(acc, wl, tile + (2 * i) * mv * slots_per_row);
            accumulate<mv>(acc, wh, tile + (2 * i + 1) * mv * slots_per_row);
        }
        __syncthreads();
    }
    for (int m = 0; m < M; ++m) {
        for (int off = slots_per_row / 2; off > 0; off >>= 1) {
            acc[m] = __fadd_rn(acc[m], __shfl_xor_sync(0xffffffffu, acc[m], off));
        }
    }
    if (slot == 0) {
        for (int m = 0; m < M; ++m) {
            y[static_cast<size_t>(m) * n + blockIdx.x * rows_per_block + row] = acc[m];
        }
    }
}

} // namespace

int launch(Format format, int m, int n, int k, const unsigned char * w, const float * x, float * y,
           cudaStream_t stream) {
    return dispatch_launch(format, m, n, k, w, x, y, stream, cudaErrorInvalidValue, []() -> int {
        // Do not enqueue a kernel and then report an error left by the caller.
        auto err = cudaPeekAtLastError();
        if (err != cudaSuccess) return err;
        int device;
        err = cudaGetDevice(&device);
        if (err != cudaSuccess) return err;
        cudaDeviceProp props;
        err = cudaGetDeviceProperties(&props, device);
        if (err != cudaSuccess) return err;
        return supported_arch(props.major, props.minor) ? cudaSuccess : cudaErrorNotSupported;
    }, [](auto fmt, auto width, int grid, int columns, int blocks_k, const unsigned char * weights,
          const float * input, float * output, cudaStream_t caller_stream) -> int {
        q4_gemm<decltype(fmt)::value, decltype(width)::value><<<grid, threads, 0, caller_stream>>>(
            weights, input, output, columns, blocks_k);
        return cudaGetLastError();
    });
}

} // namespace ls_qualia_q4
