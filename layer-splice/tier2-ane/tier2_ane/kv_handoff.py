"""Dense FP16 KV surface and synchronous in-process producer/consumer binding."""

from __future__ import annotations

import ctypes as ct
import math
import os
import platform
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_LAYOUT_ID = "iosurface-kv-fp16-lphtd-v1"
_TEXTURE_LIMIT = 16384
_ROW_ALIGN_TEXELS = 256  # 512 byte row alignment for R16Float


class _Layout(ct.Structure):
    _fields_ = [(name, ct.c_uint32) for name in ("layers", "heads", "tokens", "dim", "width", "height")]


class _Timing(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in ("prefill_ns", "attach_ns", "decode_ns")]


@dataclass(frozen=True)
class Layout:
    """Post-position-encoding keys and values in [layer, K/V, head, token, dim] order.

    The final texture row alone may have padding. A cache with per-layer widths,
    quantization, paged offsets, or a different K/V order needs a different ABI.
    """

    layers: int
    heads: int
    tokens: int
    dim: int

    def __post_init__(self):
        if any(type(n) is not int or n < 1 for n in self.shape) or self.dim > 128:
            raise ValueError("layout requires positive dimensions and head width at most 128")
        if self.texels > _TEXTURE_LIMIT ** 2:
            raise ValueError("KV does not fit one Metal 2D texture")

    @property
    def shape(self) -> tuple[int, int, int, int, int]:
        return (self.layers, 2, self.heads, self.tokens, self.dim)

    @property
    def query_shape(self) -> tuple[int, int, int]:
        return (self.layers, self.heads, self.dim)

    @property
    def texels(self) -> int:
        return self.layers * 2 * self.heads * self.tokens * self.dim

    @property
    def nbytes(self) -> int:
        return self.texels * 2

    @property
    def texture_shape(self) -> tuple[int, int]:
        rows = _TEXTURE_LIMIT * _ROW_ALIGN_TEXELS
        width = _ROW_ALIGN_TEXELS * ((self.texels + rows - 1) // rows)
        return width, (self.texels + width - 1) // width

    def descriptor(self) -> dict:
        width, height = self.texture_shape
        return {"abi": _LAYOUT_ID, "shape": self.shape, "width": width, "height": height,
                "row_bytes": 2 * width, "payload_bytes": self.nbytes}

    def native(self) -> _Layout:
        return _Layout(self.layers, self.heads, self.tokens, self.dim, *self.texture_shape)


@dataclass(frozen=True)
class Sample:
    values: np.ndarray
    prefill_ns: int
    attach_ns: int
    decode_ns: int
    copied_kv_bytes: int


class _Session:
    def __init__(self, lib, handle, layout: Layout, input_shape: tuple[int, ...]):
        self._lib, self._handle, self._layout = lib, handle, layout
        self._input_shape = input_shape

    def sample(self, activations: np.ndarray, query: np.ndarray, *, copied: bool) -> Sample:
        """Run one prompt and one query. Neither input is a received KV buffer."""
        if self._handle is None:
            raise RuntimeError("KV session has closed")
        if (activations.shape != self._input_shape or activations.dtype != np.dtype("<f2")
                or not activations.flags.c_contiguous):
            raise ValueError("activation tensor must already match the producer's dense fp16 layout")
        if query.shape != self._layout.query_shape or query.dtype != np.dtype("<f4") or not query.flags.c_contiguous:
            raise ValueError("query tensor must already match the dense float32 query layout")
        result = np.empty(self._layout.query_shape, dtype=np.float32)
        timing = _Timing()
        rc = self._lib.kv_sample(self._handle, copied, activations.ctypes.data, query.ctypes.data,
                                 result.ctypes.data, ct.byref(timing))
        if rc:
            stage = {-1: "prefill", -2: "surface attach", -3: "Metal decode"}.get(rc, "unknown stage")
            raise RuntimeError(f"KV handoff failed during {stage}")
        return Sample(result, timing.prefill_ns, timing.attach_ns, timing.decode_ns,
                      self._layout.nbytes if copied else 0)


@contextmanager
def mac_session(dylib: Path, mil: Path, weights: Path, shader: Path, layout: Layout,
                *, input_shape: tuple[int, ...] | None = None):
    """Open a single-owner session. The supplied MIL must write v1 output directly."""
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("IOSurface KV handoff needs arm64 macOS")
    input_shape = layout.shape if input_shape is None else input_shape
    if not input_shape or any(type(n) is not int or n < 1 for n in input_shape):
        raise ValueError("the producer's fp16 input shape must be positive")
    lib = ct.CDLL(os.fspath(dylib.resolve()))
    lib.kv_open.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_char_p, ct.POINTER(_Layout), ct.c_size_t]
    lib.kv_open.restype = ct.c_void_p
    lib.kv_sample.argtypes = [ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.POINTER(_Timing)]
    lib.kv_sample.restype = ct.c_int
    lib.kv_close.argtypes = [ct.c_void_p]
    lib.kv_close.restype = None
    native = layout.native()
    handle = lib.kv_open(os.fsencode(mil), os.fsencode(weights), os.fsencode(shader),
                         ct.byref(native), 2 * math.prod(input_shape))
    if not handle:
        raise RuntimeError("could not initialize the retained prefill program and Metal consumer")
    session = _Session(lib, handle, layout, input_shape)
    try:
        yield session
    finally:
        session._handle = None
        lib.kv_close(handle)
