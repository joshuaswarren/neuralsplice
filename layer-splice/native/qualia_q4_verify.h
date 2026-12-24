#pragma once

struct CUstream_st;

namespace ls_qualia_q4 {

enum class Format { q4_k, compact_q4, iq4_xs };

// On the caller's current SM80 device and stream, enqueue Y[m,n] = W[n,k] * X[k,m].
// Dense packed weights have 256 values per block (144 B for Q4_K or Compact-Q4,
// 136 B for IQ4_XS). X is K-major FP32, not ggml Q8_1 or row-major [M,K].
// M is 4, 8, or 16; K and N are positive multiples of 256 and 16, respectively.
// Caller owns non-overlapping device buffers with W/X/Y aligned to 8/16/4 bytes.
// Returns a cudaError_t value as an int; zero means enqueued, not synchronized.
// Rejected arguments/architecture and pending CUDA errors do not enqueue work.
// A runtime error does not attest that a different operation on the stream succeeded.
int launch(Format format, int m, int n, int k, const unsigned char * weights,
           const float * x, float * y, CUstream_st * stream);

} // namespace ls_qualia_q4
