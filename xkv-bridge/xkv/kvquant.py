"""Quantized-KV format metadata and the lossless verifier bridge.

One place that names every quantized-KV format the bridge supports (the
KVarN/Allotrope-style variable-precision KV idea: per-block scale, exact
bit-parity where the arithmetic allows it) and verifies each one's two
invariants on real arrays:

- bit parity: encode -> decode is bit-exact for every finite input pattern
  the format claims lossless (bf16, e4m3 codes);
- slab alignment: the packed slab's byte length equals block bytes * block
  count, so a receiver can mmap it without a copy.

Scale-quantized formats need not preserve arbitrary f32 inputs. This
verifies numerical parity, separately from transporting packed bytes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from . import codecs
from .desc import INT4_PER_TOKEN_HEAD, INT8_PER_TOKEN_HEAD, PER_TOKEN_HEAD, token_head_bytes


@dataclass(frozen=True)
class QuantKvFormat:
    """One quantized-KV format's contract."""

    name: str
    lossless: bool           # bit-parity roundtrip on every finite pattern?
    block: int | None        # elements per scale block; None means the entire row
    scale_dtype: str         # f16 | f32 | "" for none
    bits: int = 0            # code width for integer-code formats

    def asdict(self) -> dict:
        return asdict(self)


FORMATS: dict[str, QuantKvFormat] = {
    f.name: f
    for f in (
        QuantKvFormat("bf16", True, 1, "f16", 16),
        QuantKvFormat("e4m3", True, 1, "", 8),
        QuantKvFormat("q8_0", False, 32, "f16", 8),
        QuantKvFormat("mlx_affine8", False, 32, "f32", 8),
        QuantKvFormat(INT8_PER_TOKEN_HEAD, False, None, "f32", 8),
        QuantKvFormat(INT4_PER_TOKEN_HEAD, False, None, "f32", 4),
    )
}


@dataclass(frozen=True)
class VerifyResult:
    format: str
    bit_parity: bool
    slab_aligned: bool
    n_blocks: int
    slab_bytes: int

    def ok(self) -> bool:
        return self.bit_parity and self.slab_aligned


def verify(x: np.ndarray, name: str) -> VerifyResult:
    """Check one format's invariants on x (last axis is the head dim)."""
    fmt = FORMATS[name]
    x = np.asarray(x, dtype=np.float32)
    if fmt.name == "bf16":
        bits = codecs.f32_to_bf16_bits(x)
        back = codecs.bf16_bits_to_f32(bits)
        parity = np.array_equal(back.view(np.uint32), x.view(np.uint32))
        slab = bits.nbytes
        aligned = slab == x.size * 2
    elif fmt.name == "e4m3":
        codes = codecs.f8e4m3_encode(x)
        back = codecs.f8e4m3_decode(codes)
        parity = np.array_equal(back, x)
        slab = codes.nbytes
        aligned = slab == x.size
    elif fmt.name in PER_TOKEN_HEAD:
        d = x.shape[-1]
        rows = codecs.token_head_quantize(x.reshape(1, -1, d), name)
        back = codecs.token_head_dequantize(rows, name).reshape(x.shape)
        parity = np.array_equal(back.view(np.uint32), x.view(np.uint32))
        slab = rows.nbytes
        aligned = slab == rows.shape[1] * token_head_bytes(name, d)
    elif fmt.name in ("q8_0", "mlx_affine8"):
        d, qs = codecs.q8_0_quantize(x)
        back = codecs.q8_0_dequantize(d, qs)
        parity = np.array_equal(back, x)
        slab = codecs.q8_0_pack(d, qs).__len__()
        n_blocks = int(np.prod(d.shape))
        aligned = slab == n_blocks * codecs.Q8_0_BLOCK_BYTES
    else:
        raise KeyError(name)
    block = fmt.block or x.shape[-1]
    return VerifyResult(fmt.name, bool(parity), aligned, int(np.prod(x.shape[:-1]) * (x.shape[-1] // block)), slab)