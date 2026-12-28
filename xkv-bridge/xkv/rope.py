"""Head-dimension orders of cached post-RoPE K.

XKV's canonical K order is the HuggingFace checkpoint order: the order of
the rows of k_proj in the original model. An engine that rotates with the
checkpoint's own RoPE convention caches K in that order already (MLX,
vLLM). llama.cpp's converter permutes the Q/K rows of Llama-family
checkpoints from split-half (NeoX) to interleaved pairs, and its graph then
rotates adjacent pairs (rope type NORM). The cached K is therefore the
canonical K under one fixed permutation per head:

    k_ggml[2 j + h] = k_hf[h * D/2 + j],   j < D/2, h in {0, 1}

Because the permutation is the same for every token and for Q, attention
scores are unchanged; translating K between the two orders is lossless for
any element encoding that is applied per element.
"""

from __future__ import annotations

import numpy as np

HF = "hf"
GGML_LLAMA_PERMUTED = "ggml_llama_permuted"


def ggml_llama_permutation(head_dim: int) -> np.ndarray:
    """Index array p with k_ggml = k_hf[..., p] (convert_hf_to_gguf LlamaModel.permute)."""
    assert head_dim % 2 == 0
    half = head_dim // 2
    return np.arange(head_dim).reshape(2, half).T.reshape(head_dim)


def to_hf_order(k: np.ndarray, dim_order: str) -> np.ndarray:
    if dim_order == HF:
        return k
    if dim_order == GGML_LLAMA_PERMUTED:
        # GGML interleaves the two halves of each head.  Viewing pairs and
        # transposing them back is the same inverse permutation, but the copy
        # uses contiguous two-element rows instead of a scalar fancy-index
        # scatter through ggml_llama_permutation().
        assert k.shape[-1] % 2 == 0
        half = k.shape[-1] // 2
        if k.flags.c_contiguous:
            pairs = k.reshape(*k.shape[:-1], half, 2)
            return pairs.swapaxes(-1, -2).reshape(k.shape)
        # A transposed reshape of a non-contiguous input first materializes a
        # badly strided intermediate.  Two bulk copies are much cheaper there.
        out = np.empty_like(k)
        out[..., :half] = k[..., 0::2]
        out[..., half:] = k[..., 1::2]
        return out
    raise ValueError(f"unknown dim order {dim_order!r}")


def from_hf_order(k: np.ndarray, dim_order: str) -> np.ndarray:
    if dim_order == HF:
        return k
    if dim_order == GGML_LLAMA_PERMUTED:
        # k_ggml[2j] = k_hf[j] and k_ggml[2j+1] = k_hf[half+j].  Two
        # strided bulk copies avoid the per-element gather performed by
        # k[..., ggml_llama_permutation(d)] while preserving exact values.
        assert k.shape[-1] % 2 == 0
        half = k.shape[-1] // 2
        out = np.empty_like(k)
        out[..., 0::2] = k[..., :half]
        out[..., 1::2] = k[..., half:]
        return out
    raise ValueError(f"unknown dim order {dim_order!r}")
