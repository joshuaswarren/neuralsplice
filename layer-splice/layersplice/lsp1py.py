"""ctypes shim over liblsp1 — the frozen LSP1 SHM mailbox (ABI v1, ABI.md).

Binds the C99 implementation in native/lsp1.c verbatim; there is one mailbox
implementation in the repo and this module only marshals arguments to it.
Ordering, bounded-spin-then-futex, and EOS semantics all live in C.

Build the library once per checkout:

    make -C native liblsp1.so

or point ``LSP1_LIB`` at a built .so (engine containers carry their own copy).

Surface, mirroring worker_mlx.py's needs:

    ch = Channel.create("/dev/shm/layersplice-s1/a2b.shm", "a2b",
                        capacity=cap, dtype=LSP1_DTYPE_FP32, ndim=3)
    ch.produce(arr.tobytes(), shape=arr.shape, flags=0, end=False)

    in_ch = Channel.open(path, skip_existing=False, timeout_s=120)
    if in_ch.wait(5.0):
        payload, shape, flags = in_ch.peek()   # memoryview; valid till ack()
        in_ch.ack()
    # or one shot: payload, shape, flags, ok = in_ch.consume(timeout_s)
"""

from __future__ import annotations

import ctypes
import os
from ctypes import (CDLL, POINTER, c_bool, c_char_p, c_double, c_int,
                    c_uint32, c_uint64, c_void_p)

from .checkout import LS_ROOT

LSP1_MAGIC = 0x4C535031
LSP1_ABI_VERSION = 1
LSP1_HEADER_SIZE = 4096

LSP1_DTYPE_FP16 = 1
LSP1_DTYPE_BF16 = 2
LSP1_DTYPE_FP32 = 3
LSP1_DTYPE_U32 = 4
LSP1_DTYPE_SIZE = {LSP1_DTYPE_FP16: 2, LSP1_DTYPE_BF16: 2,
                   LSP1_DTYPE_FP32: 4, LSP1_DTYPE_U32: 4}

LSP1_END_OF_SESSION = 1
LSP1_SEND_LOGITS = 2
LSP1_EXPORT_KV = 4
LSP1_VERIFY = 8
LSP1_COMMIT = 16
LSP1_RESET = 128
LSP1_DRAFT = 32

LSP1_PATH_MAX = 256

_DEFAULT_LIB = str(LS_ROOT / "native" / "liblsp1.so")


def _load() -> CDLL:
    path = os.environ.get("LSP1_LIB") or _DEFAULT_LIB
    lib = CDLL(path)

    lib.lsp1_channel_create.restype = c_void_p
    lib.lsp1_channel_create.argtypes = [c_char_p, c_char_p, c_uint64,
                                        c_uint32, c_uint32]
    lib.lsp1_channel_open.restype = c_void_p
    lib.lsp1_channel_open.argtypes = [c_char_p, c_bool, c_double]
    lib.lsp1_channel_close.argtypes = [c_void_p]
    lib.lsp1_channel_capacity.restype = c_uint64
    lib.lsp1_channel_capacity.argtypes = [c_void_p]
    lib.lsp1_channel_dtype.restype = c_uint32
    lib.lsp1_channel_dtype.argtypes = [c_void_p]
    lib.lsp1_channel_dtype_size.restype = ctypes.c_size_t
    lib.lsp1_channel_dtype_size.argtypes = [c_void_p]
    lib.lsp1_produce.restype = c_uint32
    lib.lsp1_produce.argtypes = [c_void_p, c_void_p, c_uint64,
                                 POINTER(c_uint32), c_uint32, c_bool]
    lib.lsp1_wait.restype = c_int
    lib.lsp1_wait.argtypes = [c_void_p, c_double]
    lib.lsp1_peek.restype = c_void_p
    lib.lsp1_peek.argtypes = [c_void_p, POINTER(c_uint32),
                              POINTER(c_uint32), POINTER(c_uint64)]
    lib.lsp1_consume.restype = c_int
    lib.lsp1_consume.argtypes = [c_void_p, c_void_p, c_uint64,
                                 POINTER(c_uint32), POINTER(c_uint32),
                                 c_double]
    lib.lsp1_ack.argtypes = [c_void_p]
    lib.lsp1_session_dir.restype = c_char_p
    lib.lsp1_session_dir.argtypes = [ctypes.c_char * LSP1_PATH_MAX, c_char_p]
    lib.lsp1_channel_path.restype = c_char_p
    lib.lsp1_channel_path.argtypes = [ctypes.c_char * LSP1_PATH_MAX,
                                      c_char_p, c_char_p]
    return lib


_LIB = None


def lib() -> CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load()
    return _LIB


class Lsp1Error(OSError):
    """A liblsp1 call returned NULL / -1; errno is attached."""


def session_dir(session_id: str) -> bytes:
    buf = ctypes.create_string_buffer(LSP1_PATH_MAX)
    out = lib().lsp1_session_dir(buf, session_id.encode())
    if not out:
        raise Lsp1Error(f"lsp1_session_dir failed for {session_id!r}")
    return out


def channel_path(session_id: str, name: str) -> bytes:
    buf = ctypes.create_string_buffer(LSP1_PATH_MAX)
    out = lib().lsp1_channel_path(buf, session_id.encode(), name.encode())
    if not out:
        raise Lsp1Error(
            f"lsp1_channel_path failed for {session_id!r}/{name!r}")
    return out


def _err(syscall: str) -> Lsp1Error:
    return Lsp1Error(f"{syscall} failed")


class Channel:
    """One lsp1_channel handle; producer via create(), consumer via open()."""

    def __init__(self, handle: int):
        self._h = handle
        self.capacity = lib().lsp1_channel_capacity(handle)
        self.dtype = lib().lsp1_channel_dtype(handle)

    @classmethod
    def create(cls, path: bytes | str, name: str, capacity: int,
               dtype: int, ndim: int) -> "Channel":
        p = path.encode() if isinstance(path, str) else path
        h = lib().lsp1_channel_create(p, name.encode(), capacity,
                                      dtype, ndim)
        if not h:
            raise _err(f"lsp1_channel_create({p!r})")
        return cls(h)

    @classmethod
    def attach(cls, session_id: str, name: str, timeout_s: float = 120.0,
               skip_existing: bool = False) -> "Channel":
        """Open a channel by session+name (consumer side)."""
        return cls.open(channel_path(session_id, name), skip_existing,
                        timeout_s)

    @classmethod
    def open(cls, path: bytes | str, skip_existing: bool = False,
             timeout_s: float = 60.0) -> "Channel":
        p = path.encode() if isinstance(path, str) else path
        h = lib().lsp1_channel_open(p, skip_existing, float(timeout_s))
        if not h:
            raise _err(f"lsp1_channel_open({p!r})")
        return cls(h)

    def close(self) -> None:
        if self._h:
            lib().lsp1_channel_close(self._h)
            self._h = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ---- producer side -------------------------------------------------

    def produce(self, payload: bytes | memoryview | bytearray,
                shape, flags: int = 0, end: bool = False) -> int:
        """Publish one record; blocks until the consumer acked the last."""
        buf = (bytes(payload) if not isinstance(payload, (bytes, bytearray))
               else payload)
        dims = list(shape)
        if len(dims) > 3 or any(d < 0 for d in dims):
            # The record header carries three u32 dims: a longer shape is
            # silently truncated (the consumer's prod(shape) then under-reads
            # the payload) and a negative one wraps to ~4 billion.
            raise ValueError("record shape must be at most 3 non-negative dims (got %r)"
                             % (tuple(shape),))
        shp = (c_uint32 * 3)()
        for i in range(3):
            shp[i] = dims[i] if i < len(dims) else 0
        seq = lib().lsp1_produce(self._h, buf, len(buf), shp, flags, end)
        if seq == 0:
            raise _err("lsp1_produce")
        return seq

    # ---- consumer side -------------------------------------------------

    def wait(self, timeout_s: float = 5.0) -> bool:
        rc = lib().lsp1_wait(self._h, float(timeout_s))
        if rc < 0:
            raise _err("lsp1_wait")
        return rc == 1

    def peek(self):
        """Zero-copy view of the live record: (memoryview, shape, flags).

        The view is valid until ack(); sized by prod(shape)*dtype_size per
        ABI §2, never by capacity."""
        shp = (c_uint32 * 3)()
        flags = c_uint32(0)
        nbytes = c_uint64(0)
        ptr = lib().lsp1_peek(self._h, shp, ctypes.byref(flags),
                              ctypes.byref(nbytes))
        if not ptr:
            raise _err("lsp1_peek")
        view = memoryview(
            (ctypes.c_char * nbytes.value).from_address(ptr))
        return view, tuple(shp), flags.value

    def consume(self, timeout_s: float = 5.0):
        """Copy-out + ack in one call: (bytes, shape, flags) or None on timeout."""
        if not self.wait(timeout_s):
            return None
        view, shape, flags = self.peek()
        data = bytes(view)
        self.ack()
        return data, shape, flags

    def ack(self) -> None:
        lib().lsp1_ack(self._h)

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
