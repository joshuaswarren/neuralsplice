"""LayerSplice SPSC shared-memory activation mailbox (ABI v1, see layer-splice/ABI.md).

File-backed channel: 4096-byte header + contiguous payload. Producer and consumer
sync through two doorbell words (write_seq / read_seq) on separate cache lines.

Cross-process wait/wake:
- Linux:   FUTEX_WAIT / FUTEX_WAKE without FUTEX_PRIVATE_FLAG.
- macOS:   xnu __ulock_wait / __ulock_wake with UL_COMPARE_AND_WAIT_SHARED.
- Windows: CreateFileW(FILE_SHARE_READ|WRITE|DELETE) + CreateFileMappingW +
           MapViewOfFile + Named Auto-Reset Events
           (Local\\lsp1-<hash16>-w / Local\\lsp1-<hash16>-r) gated by Dekker
           .seq_cst parked-waiter words at ABI offsets 48/52. Never uses
           WaitOnAddress / WakeByAddressSingle (intra-process only).
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import mmap
import os
import platform
import struct
import sys
import tempfile
import time
from dataclasses import dataclass

MAGIC = 0x4C535031  # "LSP1"
ABI_VERSION = 1

DTYPE_FP16 = 1
DTYPE_BF16 = 2
DTYPE_FP32 = 3
DTYPE_U32 = 4
DTYPE_SIZE = {DTYPE_FP16: 2, DTYPE_BF16: 2, DTYPE_FP32: 4, DTYPE_U32: 4}
DTYPE_CODE = {"fp16": DTYPE_FP16, "bf16": DTYPE_BF16, "fp32": DTYPE_FP32,
              "u32": DTYPE_U32}
DTYPE_NAME = {v: k for k, v in DTYPE_CODE.items()}

HEADER_SIZE = 4096
_OFF_MAGIC = 0
_OFF_ABI = 4
_OFF_DTYPE = 8
_OFF_NDIM = 12
_OFF_CAPACITY = 16
_OFF_NAME = 24
_OFF_W_WAITERS = 48
_OFF_R_WAITERS = 52
_OFF_WRITE_SEQ = 64
_OFF_READ_SEQ = 128
_OFF_SHAPE = 192
_OFF_FLAGS = 204

FLAG_END_OF_SESSION = 1
FLAG_SEND_LOGITS = 2
FLAG_EXPORT_KV = 4
FLAG_VERIFY = 8
FLAG_COMMIT = 16
FLAG_RESET = 128
FLAG_DRAFT = 32
FLAG_DRAFT_PAIR = 1 << 15
FLAG_MANAGED = 1 << 20  # request {anchor, K}: the worker drafts, verifies and commits
FLAG_MANAGED_DONE = FLAG_DRAFT | FLAG_VERIFY | FLAG_COMMIT  # reply ack; a u32 stats record follows
FLAG_SLOTS = 1 << 23  # strata-q4 --slots N: rows of {slot, token IDs}
FLAG_VERIFY_PREFIX = 1 << 29
FLAG_VERIFY_STABLE = 1 << 30
FLAG_DRAFT_ADAPTIVE = 1 << 31

_DARWIN = sys.platform == "darwin"
_WINDOWS = sys.platform == "win32"

# Bounded spin before kernel park on each doorbell: steady-state producer/consumer
# handoffs complete inside the window and never take a syscall.
_SPIN_NS = 150_000 if _WINDOWS else 20_000

def _trim_trailing_sep(path: str) -> str:
    s = path
    while len(s) > 1 and s[-1] in ("/", "\\"):
        if len(s) == 3 and s[1] == ":":
            break
        s = s[:-1]
    return s


def _resolve_shm_dir(
    env: dict[str, str] | os._Environ[str] | None = None,
    *,
    is_windows: bool | None = None,
    is_darwin: bool | None = None,
) -> str:
    """Resolve the shared-memory root directory with identical precedence across
    Python, C (`lsp1.c`), and Zig (`os_compat.zig`):
      1. Nonempty `LSP1_SHM_DIR` on every OS.
      2. On Windows: nonempty `TEMP`, then nonempty `TMP`, then `tempfile.gettempdir()`.
         (Does NOT let POSIX `TMPDIR` override `TEMP`/`TMP` on Windows.)
      3. On macOS: `/tmp`.
      4. On Linux: `/dev/shm`.
    """
    src = os.environ if env is None else env
    win = _WINDOWS if is_windows is None else is_windows
    mac = _DARWIN if is_darwin is None else is_darwin
    override = src.get("LSP1_SHM_DIR", "")
    if override:
        return _trim_trailing_sep(override)
    if win:
        for key in ("TEMP", "TMP"):
            val = src.get(key, "")
            if val:
                return _trim_trailing_sep(val)
        return _trim_trailing_sep(tempfile.gettempdir())
    return "/tmp" if mac else "/dev/shm"


_SHM_DIR = _resolve_shm_dir()
FUTEX_WAIT = 0
FUTEX_WAKE = 1
FUTEX_PRIVATE = 128
_SYS_FUTEX = (
    -1
    if _DARWIN or _WINDOWS
    else {"x86_64": 202, "aarch64": 98, "arm64": 98}.get(platform.machine(), -1)
)

_libc = None if _WINDOWS else ctypes.CDLL(None, use_errno=True)

# Win32 constants for cross-process shared memory + Named Auto-Reset Events.
_WIN_GENERIC_READ = 0x80000000
_WIN_GENERIC_WRITE = 0x40000000
_WIN_FILE_SHARE_READ = 0x00000001
_WIN_FILE_SHARE_WRITE = 0x00000002
_WIN_FILE_SHARE_DELETE = 0x00000004
_WIN_FILE_SHARE_ALL = _WIN_FILE_SHARE_READ | _WIN_FILE_SHARE_WRITE | _WIN_FILE_SHARE_DELETE
_WIN_CREATE_ALWAYS = 2
_WIN_OPEN_EXISTING = 3
_WIN_FILE_ATTRIBUTE_NORMAL = 0x80
_WIN_FILE_BEGIN = 0
_WIN_PAGE_READWRITE = 0x04
_WIN_PAGE_EXECUTE_READ = 0x20
_WIN_MEM_COMMIT_RESERVE = 0x3000
_WIN_FILE_MAP_ALL_ACCESS = 0xF001F
_WIN_INFINITE = 0xFFFFFFFF
_WIN_INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value
_WIN_ERROR_FILE_NOT_FOUND = 2
_WIN_ERROR_PATH_NOT_FOUND = 3
_WIN_ERROR_SHARING_VIOLATION = 32


def _hash_normalized_path64(path: str) -> int:
    """Deterministic FNV-1a 64-bit hash over a normalized channel path.

    Matches `os_compat.zig` and `lsp1.c` byte-for-byte:
      - strip leading `\\\\?\\`
      - convert `/` to `\\`
      - strip trailing `\\` (except drive root `x:\\`)
      - ASCII-lowercase `A`..`Z`
    """
    s = path
    if s.startswith("\\\\?\\"):
        s = s[4:]
    while len(s) > 1 and s[-1] in ("/", "\\"):
        if len(s) == 3 and s[1] == ":":
            break
        s = s[:-1]
    h = 0xCBF29CE484222325
    for raw_b in s.encode("utf-8"):
        if raw_b == 0x2F:
            raw_b = 0x5C
        elif 0x41 <= raw_b <= 0x5A:
            raw_b += 32
        h ^= raw_b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _event_names(path: str) -> tuple[str, str]:
    """Cross-process Win32 Named Auto-Reset Event names for `path`."""
    canonical = os.path.abspath(path) if os.name == "nt" else path
    h = _hash_normalized_path64(canonical)
    return (f"Local\\lsp1-{h:016x}-w", f"Local\\lsp1-{h:016x}-r")


def _win_wait_ms(remaining_ns: int | None) -> int:
    if remaining_ns is None:
        return _WIN_INFINITE
    if remaining_ns <= 0:
        return 0
    ms = (remaining_ns + 999_999) // 1_000_000
    return max(1, min(ms, _WIN_INFINITE - 1))


def _load_kernel32():
    if not _WINDOWS or not hasattr(ctypes, "WinDLL"):
        return None
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)

    k32.CreateFileW.argtypes = [
        ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]
    k32.CreateFileW.restype = ctypes.c_void_p

    k32.SetFilePointerEx.argtypes = [
        ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint32,
    ]
    k32.SetFilePointerEx.restype = ctypes.c_int

    k32.SetEndOfFile.argtypes = [ctypes.c_void_p]
    k32.SetEndOfFile.restype = ctypes.c_int

    k32.GetFileSizeEx.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64)]
    k32.GetFileSizeEx.restype = ctypes.c_int

    k32.CreateFileMappingW.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_wchar_p,
    ]
    k32.CreateFileMappingW.restype = ctypes.c_void_p

    k32.MapViewOfFile.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_size_t,
    ]
    k32.MapViewOfFile.restype = ctypes.c_void_p

    k32.UnmapViewOfFile.argtypes = [ctypes.c_void_p]
    k32.UnmapViewOfFile.restype = ctypes.c_int

    k32.FlushViewOfFile.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k32.FlushViewOfFile.restype = ctypes.c_int

    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    k32.CloseHandle.restype = ctypes.c_int

    k32.CreateEventW.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p,
    ]
    k32.CreateEventW.restype = ctypes.c_void_p

    k32.SetEvent.argtypes = [ctypes.c_void_p]
    k32.SetEvent.restype = ctypes.c_int

    k32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    k32.WaitForSingleObject.restype = ctypes.c_uint32

    k32.VirtualAlloc.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32,
    ]
    k32.VirtualAlloc.restype = ctypes.c_void_p

    k32.VirtualProtect.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32),
    ]
    k32.VirtualProtect.restype = ctypes.c_int

    return k32


_kernel32 = _load_kernel32()


def _build_win_atomics(k32):
    """Native acquire/release/seq_cst ops for Windows x64/ARM64 via VirtualAlloc."""
    if k32 is None:
        return None
    mach = platform.machine().lower()
    if mach in ("amd64", "x86_64"):
        # Microsoft x64 ABI (rcx=arg1, edx=arg2, eax=ret):
        #   0x00: mov eax,[rcx]; ret                     (load_acq)
        #   0x03: mov [rcx],edx; ret                     (store_rel)
        #   0x06: xchg [rcx],edx; ret                    (store_seq_cst)
        #   0x09: mfence; mov eax,[rcx]; ret             (load_seq_cst)
        #   0x0f: mov eax,edx; lock xadd [rcx],eax; ret  (fetch_add_seq_cst)
        code = bytes.fromhex(
            "8b01c3"
            "8911c3"
            "8711c3"
            "0faef08b01c3"
            "89d0f00fc101c3"
        )
        offs = (0, 3, 6, 9, 15)
    elif mach in ("arm64", "aarch64"):
        code = bytes.fromhex(
            "00fcdf88c0035fd6"                    # load_acq: ldar w0,[x0]; ret
            "01fc9f88c0035fd6"                    # store_rel: stlr w1,[x0]; ret
            "01fc9f88bf3b03d5c0035fd6"            # store_seq_cst: stlr; dmb ish; ret
            "bf3b03d500fcdf88c0035fd6"            # load_seq_cst: dmb ish; ldar; ret
            "02fc5f884300010b03fc0488a4ffff35e003022ac0035fd6"  # fetch_add_seq_cst
        )
        offs = (0, 8, 16, 28, 40)
    else:
        return None
    try:
        page = k32.VirtualAlloc(None, 4096, _WIN_MEM_COMMIT_RESERVE, _WIN_PAGE_READWRITE)
        if not page:
            return None
        ctypes.memmove(ctypes.c_void_p(page), code, len(code))
        old_prot = ctypes.c_uint32(0)
        if not k32.VirtualProtect(ctypes.c_void_p(page), 4096, _WIN_PAGE_EXECUTE_READ, ctypes.byref(old_prot)):
            return None
        fn_factory = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)
        load_acq = fn_factory(ctypes.c_uint32, ctypes.c_void_p)(page + offs[0])
        store_rel = fn_factory(None, ctypes.c_void_p, ctypes.c_uint32)(page + offs[1])
        store_sc = fn_factory(None, ctypes.c_void_p, ctypes.c_uint32)(page + offs[2])
        load_sc = fn_factory(ctypes.c_uint32, ctypes.c_void_p)(page + offs[3])
        fetch_add_sc = fn_factory(ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32)(page + offs[4])
        return load_acq, store_rel, store_sc, load_sc, fetch_add_sc, page
    except (OSError, ValueError, TypeError):
        return None


def _build_atomics():
    """Native acquire/release ops on the 32-bit seq words.

    The userspace spin path never enters the kernel, so it cannot rely on the
    futex syscall for ordering: on ARM64's weak memory model a plain seq-word
    load can be satisfied before the producer's payload stores are globally
    visible (torn reads) and plain stores can be reordered past it. These
    thunks emit the real instructions — ldar/stlr on aarch64, plain mov on
    x86_64 (already acquire/release under TSO) — in a W^X-flipped thunk page,
    so no toolchain is needed. Returns (load_fn, store_fn) or None.
    """
    if _libc is None:
        return None
    mach = platform.machine()
    if mach in ("aarch64", "arm64"):
        code = (
            bytes.fromhex("00fcdf88") + bytes.fromhex("c0035fd6")  # ldar w0,[x0]; ret
            + bytes.fromhex("01fc9f88") + bytes.fromhex("c0035fd6")  # stlr w1,[x0]; ret
        )
        load_off, store_off = 0, 8
    elif mach == "x86_64":
        code = b"\x8b\x07\xc3\x89\x37\xc3"  # mov eax,[rdi];ret ; mov [rdi],esi;ret
        load_off, store_off = 0, 3
    else:
        return None
    try:
        mm = mmap.mmap(-1, mmap.PAGESIZE, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        mm[: len(code)] = code
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
        if _libc.mprotect(
            ctypes.c_void_p(addr),
            ctypes.c_size_t(mmap.PAGESIZE),
            ctypes.c_int(mmap.PROT_READ | mmap.PROT_EXEC),
        ) != 0:
            return None
        load = ctypes.CFUNCTYPE(ctypes.c_uint32, ctypes.c_void_p)(addr + load_off)
        store = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32)(addr + store_off)
        return load, store, mm  # mm kept alive by the caller binding this tuple
    except (OSError, ValueError, BufferError):
        return None


_WIN_ATOM = _build_win_atomics(_kernel32) if _WINDOWS else None
_ATOM = None if _WINDOWS else _build_atomics()
if _WIN_ATOM is not None:
    _LOAD_ACQ, _STORE_REL, _STORE_SC, _LOAD_SC, _FETCH_ADD_SC, _WIN_ATOM_PAGE = _WIN_ATOM
elif _ATOM is not None:
    _LOAD_ACQ, _STORE_REL, _ATOM_MM = _ATOM
    _STORE_SC = None
    _LOAD_SC = None
    _FETCH_ADD_SC = None
else:
    if not _WINDOWS:
        # No native POSIX atomics: ordering must come from the futex syscall boundary.
        _SPIN_NS = 0
    _LOAD_ACQ = None
    _STORE_REL = None
    _STORE_SC = None
    _LOAD_SC = None
    _FETCH_ADD_SC = None


class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


_UL_WAIT_SHARED = 3  # UL_COMPARE_AND_WAIT_SHARED: keys on the shared page
_UL_WAKE_ALL = 0x100  # ULF_WAKE_ALL
if _DARWIN:
    # xnu __ulock_wait/wake with the SHARED opcode is the macOS futex
    # equivalent — it works across processes on MAP_SHARED pages (the private
    # opcode 1 keys on the calling task and cannot wake a waiter in another
    # process; verified on M1 Ultra/Darwin 25.6). Same extern function
    # lsp1.c uses.
    _libsys = ctypes.CDLL("libSystem.B.dylib", use_errno=True)
    _ulock_wait = _libsys.__ulock_wait
    _ulock_wait.restype = ctypes.c_int
    _ulock_wait.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint32,
    ]
    _ulock_wake = _libsys.__ulock_wake
    _ulock_wake.restype = ctypes.c_int
    _ulock_wake.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint64]


def _ulock_timeout_us(timeout_ns: int | None) -> int:
    """Map a nanosecond timeout to __ulock_wait microseconds. 0 means
    wait-forever, so a timed wait clamps to [1, 0xFFFFFFFF] us."""
    if timeout_ns is None:
        return 0
    return max(min(timeout_ns // 1000, 0xFFFFFFFF), 1)


def _futex(uaddr: int, op: int, val: int, timeout_ns: int | None = None) -> int:
    if _libc is None:
        raise OSError(errno.ENOSYS, "POSIX futex is unavailable on Windows; use Named Auto-Reset Events")
    if _DARWIN:
        if op == FUTEX_WAKE:
            rc = _ulock_wake(_UL_WAIT_SHARED | _UL_WAKE_ALL, uaddr, 0)
        else:
            # us=0 means wait-forever: a timed wait clamps to >=1us
            rc = _ulock_wait(_UL_WAIT_SHARED, uaddr, val, _ulock_timeout_us(timeout_ns))
        if rc < 0:
            err = ctypes.get_errno()
            if op == FUTEX_WAKE and err == errno.ENOENT:
                return 0  # no waiters parked on the word
            if err in (errno.EAGAIN, errno.ETIMEDOUT, errno.EINTR):
                return -err
            raise OSError(err, os.strerror(err))
        return rc
    ts = None
    if timeout_ns is not None:
        ts = _Timespec(*divmod(timeout_ns, 1_000_000_000))
    rc = _libc.syscall(
        ctypes.c_long(_SYS_FUTEX),
        ctypes.c_void_p(uaddr),
        ctypes.c_int(op),  # no FUTEX_PRIVATE: keys must match across processes
        ctypes.c_int(val),
        ctypes.byref(ts) if ts is not None else None,
        None,
        ctypes.c_long(0),
    )
    if rc < 0:
        err = ctypes.get_errno()
        if err in (errno.EAGAIN, errno.ETIMEDOUT, errno.EINTR):
            return -err
        raise OSError(err, os.strerror(err))
    return rc


def _require_win_atomics() -> None:
    """Fail closed if native seq_cst atomic thunks are unavailable on Windows.

    The Dekker cross-process wait/wake protocol requires real atomic
    acquire/release/seq_cst/fetch_add barriers; falling back to plain struct
    reads/writes and split read-modify-writes can lose wakes and deadlock.
    """
    if (
        _LOAD_ACQ is None
        or _STORE_REL is None
        or _STORE_SC is None
        or _LOAD_SC is None
        or _FETCH_ADD_SC is None
    ):
        raise OSError(
            errno.ENOSYS,
            "Windows LSP1 mailbox requires native seq_cst atomic thunks "
            "(VirtualAlloc/VirtualProtect unavailable)",
        )


class _ShmView:
    """mmap / Win32 MapViewOfFile + typed accessors for the ABI header/payload."""

    def __init__(
        self,
        mm: mmap.mmap | None,
        *,
        win_base: int | None = None,
        win_size: int = 0,
        win_map_handle: int | None = None,
        win_w_event: int | None = None,
        win_r_event: int | None = None,
        win_k32=None,
    ):
        self.mm = mm
        self._win_k32 = win_k32
        self._win_map_handle = win_map_handle
        self._win_w_event = win_w_event
        self._win_r_event = win_r_event
        self._win_base = win_base
        self._closed = False
        if mm is not None:
            self.base = ctypes.addressof(ctypes.c_char.from_buffer(mm))
            self.mv = memoryview(mm)
        else:
            assert win_base is not None
            self.base = win_base
            self._win_arr = (ctypes.c_ubyte * win_size).from_address(win_base)
            self.mv = memoryview(self._win_arr).cast("B")

    def u32(self, off: int) -> int:
        return struct.unpack_from("<I", self.mv, off)[0]

    def put_u32(self, off: int, val: int) -> None:
        struct.pack_into("<I", self.mv, off, val & 0xFFFFFFFF)

    def load_acq(self, off: int) -> int:
        """Acquire load: subsequent payload loads cannot be satisfied before
        this seq-word observation is globally complete."""
        if _LOAD_ACQ is not None:
            return _LOAD_ACQ(ctypes.c_void_p(self.seq_ptr(off)))
        if self._win_k32 is not None:
            _require_win_atomics()
        val = self.u32(off)
        # no native atomics: an instant-failing futex op is a syscall boundary
        # that orders this load against the payload reads that follow
        _futex(self.seq_ptr(off), FUTEX_WAIT, (val + 1) & 0xFFFFFFFF, 0)
        return val

    def store_rel(self, off: int, val: int) -> None:
        """Release store: prior payload stores are globally visible before
        this seq-word update can be observed."""
        if _STORE_REL is not None:
            _STORE_REL(ctypes.c_void_p(self.seq_ptr(off)), ctypes.c_uint32(val & 0xFFFFFFFF))
            return
        if self._win_k32 is not None:
            _require_win_atomics()
        _futex(self.seq_ptr(off), FUTEX_WAIT, (self.u32(off) + 1) & 0xFFFFFFFF, 0)
        self.put_u32(off, val)

    def load_seq_cst(self, off: int) -> int:
        if _LOAD_SC is not None:
            return _LOAD_SC(ctypes.c_void_p(self.seq_ptr(off)))
        if self._win_k32 is not None:
            _require_win_atomics()
        return self.load_acq(off)

    def store_seq_cst(self, off: int, val: int) -> None:
        if _STORE_SC is not None:
            _STORE_SC(ctypes.c_void_p(self.seq_ptr(off)), ctypes.c_uint32(val & 0xFFFFFFFF))
            return
        if self._win_k32 is not None:
            _require_win_atomics()
        self.store_rel(off, val)

    def fetch_add_seq_cst(self, off: int, delta: int) -> int:
        if _FETCH_ADD_SC is not None:
            return _FETCH_ADD_SC(ctypes.c_void_p(self.seq_ptr(off)), ctypes.c_uint32(delta & 0xFFFFFFFF))
        if self._win_k32 is not None:
            _require_win_atomics()
        prev = self.u32(off)
        self.put_u32(off, (prev + delta) & 0xFFFFFFFF)
        return prev

    def seq_ptr(self, off: int) -> int:
        return self.base + off

    def publish_and_wake(self, off: int, new_seq: int) -> None:
        """Publish `new_seq` and wake a parked peer across processes."""
        if self._win_k32 is not None:
            waiters_off = _OFF_W_WAITERS if off == _OFF_WRITE_SEQ else _OFF_R_WAITERS
            ev = self._win_w_event if off == _OFF_WRITE_SEQ else self._win_r_event
            self.store_seq_cst(off, new_seq)
            if self.load_seq_cst(waiters_off) != 0 and ev:
                self._win_k32.SetEvent(ctypes.c_void_p(ev))
            return
        self.store_rel(off, new_seq)
        _futex(self.seq_ptr(off), FUTEX_WAKE, 1)

    def wait_park(self, off: int, still_eq: int, remaining_ns: int | None) -> int:
        """Park until `seq != still_eq` or `remaining_ns` expires.
        Returns 0 on wake/progress, -ETIMEDOUT on timeout."""
        if self._win_k32 is not None:
            waiters_off = _OFF_W_WAITERS if off == _OFF_WRITE_SEQ else _OFF_R_WAITERS
            ev = self._win_w_event if off == _OFF_WRITE_SEQ else self._win_r_event
            wait_ms = _win_wait_ms(remaining_ns)
            # Dekker step A: announce parked waiter (.seq_cst)
            self.fetch_add_seq_cst(waiters_off, 1)
            # Dekker step B: re-check seq word (.seq_cst)
            if self.load_seq_cst(off) != still_eq:
                self.fetch_add_seq_cst(waiters_off, 0xFFFFFFFF)
                return 0
            rc = self._win_k32.WaitForSingleObject(ctypes.c_void_p(ev), ctypes.c_uint32(wait_ms))
            self.fetch_add_seq_cst(waiters_off, 0xFFFFFFFF)
            if self.load_acq(off) != still_eq:
                return 0
            if rc == 0x102:  # WAIT_TIMEOUT
                return -errno.ETIMEDOUT
            return 0
        return _futex(self.seq_ptr(off), FUTEX_WAIT, still_eq, remaining_ns)

    @property
    def payload(self) -> memoryview:
        return self.mv[HEADER_SIZE:]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        import gc

        self.mv.release()
        gc.collect()  # drop any lingering slice views (payload/echo) before close
        if self.mm is not None:
            self.mm.close()
        elif self._win_k32 is not None:
            k32 = self._win_k32
            if self._win_w_event:
                k32.CloseHandle(ctypes.c_void_p(self._win_w_event))
            if self._win_r_event:
                k32.CloseHandle(ctypes.c_void_p(self._win_r_event))
            if self._win_base:
                k32.UnmapViewOfFile(ctypes.c_void_p(self._win_base))
            if self._win_map_handle:
                k32.CloseHandle(ctypes.c_void_p(self._win_map_handle))


@dataclass(frozen=True)
class ChannelInfo:
    name: str
    shape: tuple[int, ...]
    dtype: int
    capacity: int


def channel_path(session: str, name: str) -> str:
    return os.path.join(_SHM_DIR, f"layersplice-{session}", f"{name}.shm")


def session_dir(session: str) -> str:
    return os.path.join(_SHM_DIR, f"layersplice-{session}")


def _capacity(shape: tuple[int, ...], dtype: int) -> int:
    n = DTYPE_SIZE[dtype]
    for d in shape:
        n *= d
    return n


def _win_open_events(k32, path: str) -> tuple[int, int]:
    w_name, r_name = _event_names(path)
    w_ev = k32.CreateEventW(None, 0, 0, w_name)
    if not w_ev:
        raise OSError(ctypes.get_last_error(), f"CreateEventW({w_name}) failed")
    r_ev = k32.CreateEventW(None, 0, 0, r_name)
    if not r_ev:
        k32.CloseHandle(ctypes.c_void_p(w_ev))
        raise OSError(ctypes.get_last_error(), f"CreateEventW({r_name}) failed")
    return int(w_ev), int(r_ev)


def _win_map_file(path: str, size: int | None, *, create: bool) -> _ShmView:
    k32 = _kernel32
    if k32 is None:
        raise OSError(errno.ENOSYS, "kernel32 is unavailable")
    _require_win_atomics()
    fh = k32.CreateFileW(
        path,
        _WIN_GENERIC_READ | _WIN_GENERIC_WRITE,
        _WIN_FILE_SHARE_ALL,
        None,
        _WIN_CREATE_ALWAYS if create else _WIN_OPEN_EXISTING,
        _WIN_FILE_ATTRIBUTE_NORMAL,
        None,
    )
    if not fh or fh == _WIN_INVALID_HANDLE_VALUE:
        err = ctypes.get_last_error()
        if not create and err in (_WIN_ERROR_FILE_NOT_FOUND, _WIN_ERROR_PATH_NOT_FOUND):
            raise FileNotFoundError(errno.ENOENT, "channel file not found", path)
        if not create and err == _WIN_ERROR_SHARING_VIOLATION:
            raise BlockingIOError(errno.EAGAIN, "channel file busy", path)
        raise OSError(err, f"CreateFileW({path}) failed")
    try:
        if create:
            assert size is not None
            total = size
            if not k32.SetFilePointerEx(ctypes.c_void_p(fh), total, None, _WIN_FILE_BEGIN):
                raise OSError(ctypes.get_last_error(), "SetFilePointerEx failed")
            if not k32.SetEndOfFile(ctypes.c_void_p(fh)):
                raise OSError(ctypes.get_last_error(), "SetEndOfFile failed")
        else:
            fsz = ctypes.c_int64(0)
            if not k32.GetFileSizeEx(ctypes.c_void_p(fh), ctypes.byref(fsz)):
                raise OSError(ctypes.get_last_error(), "GetFileSizeEx failed")
            total = int(fsz.value)
            if total < HEADER_SIZE:
                raise BlockingIOError(errno.EAGAIN, "channel header incomplete", path)
        mh = k32.CreateFileMappingW(
            ctypes.c_void_p(fh),
            None,
            _WIN_PAGE_READWRITE,
            (total >> 32) & 0xFFFFFFFF,
            total & 0xFFFFFFFF,
            None,
        )
        if not mh:
            raise OSError(ctypes.get_last_error(), "CreateFileMappingW failed")
    finally:
        k32.CloseHandle(ctypes.c_void_p(fh))

    base = k32.MapViewOfFile(ctypes.c_void_p(mh), _WIN_FILE_MAP_ALL_ACCESS, 0, 0, total)
    if not base:
        k32.CloseHandle(ctypes.c_void_p(mh))
        raise OSError(ctypes.get_last_error(), "MapViewOfFile failed")
    try:
        w_ev, r_ev = _win_open_events(k32, path)
    except Exception:
        k32.UnmapViewOfFile(ctypes.c_void_p(base))
        k32.CloseHandle(ctypes.c_void_p(mh))
        raise
    return _ShmView(
        None,
        win_base=int(base),
        win_size=total,
        win_map_handle=int(mh),
        win_w_event=w_ev,
        win_r_event=r_ev,
        win_k32=k32,
    )


def _open_view(session, name, timeout_s):
    path = channel_path(session, name)
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            if _WINDOWS:
                view = _win_map_file(path, None, create=False)
                if view.load_acq(_OFF_MAGIC) == MAGIC and view.u32(_OFF_ABI) == ABI_VERSION:
                    shape = struct.unpack_from("<III", view.mv, _OFF_SHAPE)[:view.u32(_OFF_NDIM)]
                    cap = struct.unpack_from("<Q", view.mv, _OFF_CAPACITY)[0]
                    if cap <= len(view.mv) - HEADER_SIZE:
                        return view, shape, cap
                view.close()
            else:
                with open(path, 'r+b') as channel:
                    if os.fstat(channel.fileno()).st_size >= HEADER_SIZE:
                        view = _ShmView(mmap.mmap(channel.fileno(), 0))
                        if view.load_acq(_OFF_MAGIC) == MAGIC and view.u32(_OFF_ABI) == ABI_VERSION:
                            shape = struct.unpack_from("<III", view.mv, _OFF_SHAPE)[:view.u32(_OFF_NDIM)]
                            cap = struct.unpack_from("<Q", view.mv, _OFF_CAPACITY)[0]
                            if cap <= len(view.mv) - HEADER_SIZE:
                                return view, shape, cap
                        view.close()
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise
        except BlockingIOError:
            pass
        if time.monotonic() >= deadline:
            raise ValueError(f"{path}: mailbox magic/abi not initialised")
        time.sleep(0.001)


class ChannelWriter:
    """Producer end. Owns magic/header/payload writes and the write_seq doorbell."""

    def __init__(self, view: _ShmView, info: ChannelInfo):
        self._v = view
        self.info = info
        self._seq = view.load_acq(_OFF_WRITE_SEQ)

    @classmethod
    def attach(cls, session: str, name: str, timeout_s: float = 30.0) -> ChannelWriter:
        """Open an existing channel as the producer (the channel file was
        created by the planner/driver)."""
        view, shape, cap = _open_view(session, name, timeout_s)
        return cls(view, ChannelInfo(name, tuple(shape), view.u32(_OFF_DTYPE), cap))

    @classmethod
    def create(cls, session: str, name: str, shape: tuple[int, ...], dtype: str) -> ChannelWriter:
        if not (1 <= len(shape) <= 3) or any(d <= 0 for d in shape):
            # The header stores ndim but only three dims; a longer shape would
            # lie in the header, and a non-positive dim makes _capacity <= 0
            # and ftruncate shrinks the file below HEADER_SIZE.
            raise ValueError(f"channel shape must be 1-3 positive dims (got {tuple(shape)})")
        dt = DTYPE_CODE[dtype]
        cap = _capacity(shape, dt)
        os.makedirs(session_dir(session), mode=0o700, exist_ok=True)
        path = channel_path(session, name)
        if _WINDOWS:
            view = _win_map_file(path, HEADER_SIZE + max(cap, 1), create=True)
        else:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
            try:
                os.ftruncate(fd, HEADER_SIZE + cap)
                view = _ShmView(mmap.mmap(fd, HEADER_SIZE + cap))
            finally:
                os.close(fd)
        view.put_u32(_OFF_ABI, ABI_VERSION)
        view.put_u32(_OFF_DTYPE, dt)
        view.put_u32(_OFF_NDIM, len(shape))
        struct.pack_into("<Q", view.mv, _OFF_CAPACITY, cap)
        nb = name.encode()[:23]
        view.mv[_OFF_NAME : _OFF_NAME + 24] = nb + b"\0" * (24 - len(nb))
        view.put_u32(_OFF_W_WAITERS, 0)
        view.put_u32(_OFF_R_WAITERS, 0)
        sh = list(shape) + [0] * (3 - len(shape))
        struct.pack_into("<III", view.mv, _OFF_SHAPE, *sh[:3])
        view.put_u32(_OFF_WRITE_SEQ, 0)
        view.put_u32(_OFF_READ_SEQ, 0)
        view.put_u32(_OFF_FLAGS, 0)
        view.store_rel(_OFF_MAGIC, MAGIC)
        if _WINDOWS and view._win_k32 is not None:
            view._win_k32.FlushViewOfFile(ctypes.c_void_p(view.base), HEADER_SIZE)
        return cls(view, ChannelInfo(name, shape, dt, cap))

    def _wait_slot_free(self, deadline_ns: int | None) -> None:
        """Single-slot backpressure: do not overwrite until consumer acked.

        Slot-free is read_seq == write_seq (consumer caught up), not
        read_seq == this writer's last seq — other producers (e.g. the Zig
        drive process) may have advanced write_seq between our sends."""
        end_ns = (time.monotonic_ns() + deadline_ns
                  if deadline_ns is not None else None)
        while True:
            wsq = self._v.load_acq(_OFF_WRITE_SEQ)
            obs = self._v.load_acq(_OFF_READ_SEQ)
            if obs == wsq:
                return
            spin_end = time.monotonic_ns() + _SPIN_NS
            while obs != wsq and time.monotonic_ns() < spin_end:
                wsq = self._v.load_acq(_OFF_WRITE_SEQ)
                obs = self._v.load_acq(_OFF_READ_SEQ)
            if obs == wsq:
                return
            rem = (end_ns - time.monotonic_ns()) if end_ns is not None else None
            if rem is not None and rem <= 0:
                raise TimeoutError(f"consumer has not acked seq {wsq}")
            # Sleep while read_seq still holds the un-acked value we observed.
            # Passing a fresh load here would sleep until it changes AGAIN —
            # the lost-wake that parked producer and consumer on each other.
            rc = self._v.wait_park(_OFF_READ_SEQ, obs, rem)
            if rc == -errno.ETIMEDOUT:
                raise TimeoutError(f"consumer has not acked seq {wsq}")

    def send(
        self, buf: bytes | memoryview, deadline_ns: int | None = None, *, last: bool = False
    ) -> int:
        if len(buf) != self.info.capacity:
            raise ValueError(f"payload {len(buf)}B != channel capacity {self.info.capacity}B")
        return self.send_frame(buf, self.info.shape,
                               FLAG_END_OF_SESSION if last else 0, deadline_ns)

    def send_frame(
        self,
        buf: bytes | memoryview,
        shape: tuple[int, ...],
        flags: int = 0,
        deadline_ns: int | None = None,
    ) -> int:
        """Variable-length record: per-record shape + flags are released to the
        consumer with the seq bump, so a record may be smaller than capacity.
        """
        if len(buf) > self.info.capacity:
            raise ValueError(f"payload {len(buf)}B > channel capacity {self.info.capacity}B")
        if len(shape) > 3 or any(d < 0 for d in shape):
            # Only three shape words exist on the wire; truncating a longer
            # shape makes the reader size and reshape a shorter record.
            raise ValueError(f"record shape must be at most 3 non-negative dims (got {tuple(shape)})")
        self._wait_slot_free(deadline_ns)
        self._v.payload[: len(buf)] = buf
        sh = list(shape) + [0] * (3 - len(shape))
        struct.pack_into("<III", self._v.mv, _OFF_SHAPE, *sh[:3])
        self._v.put_u32(_OFF_NDIM, min(len(shape), 3))
        self._v.put_u32(_OFF_FLAGS, flags)
        self._seq = (self._v.load_acq(_OFF_WRITE_SEQ) + 1) & 0xFFFFFFFF
        self._v.publish_and_wake(_OFF_WRITE_SEQ, self._seq)
        return self._seq

    def finish(self) -> None:
        """Publish EOS as a sentinel write_seq bump: guaranteed to wake a
        consumer parked in wait_park, no lost-wake race. Prefer send(last=True)
        on the final real payload; finish() is for empty tails."""
        self._v.put_u32(_OFF_FLAGS, FLAG_END_OF_SESSION)
        self._seq = (self._v.load_acq(_OFF_WRITE_SEQ) + 1) & 0xFFFFFFFF
        self._v.publish_and_wake(_OFF_WRITE_SEQ, self._seq)

    def close(self) -> None:
        self._v.close()


class ChannelReader:
    """Consumer end. Owns read_seq ack."""

    def __init__(self, view: _ShmView, info: ChannelInfo):
        self._v = view
        self.info = info
        self._seen = 0

    @classmethod
    def open(cls, session: str, name: str, timeout_s: float = 30.0,
             *, skip_existing: bool = False) -> ChannelReader:
        """Open an existing channel as the consumer. With skip_existing the
        consumer cursor starts at the live write_seq — records produced before
        this open are never delivered (used by a stage that takes over a
        channel's consumer role mid-session)."""
        view, shape, cap = _open_view(session, name, timeout_s)
        reader = cls(view, ChannelInfo(name, tuple(shape), view.u32(_OFF_DTYPE), cap))
        reader._seen = view.load_acq(_OFF_WRITE_SEQ if skip_existing else _OFF_READ_SEQ)
        if skip_existing:
            # release the pending slot: without this ack a skipped record
            # keeps the single-slot channel full and the producer wedges
            # in _wait_slot_free forever
            view.publish_and_wake(_OFF_READ_SEQ, reader._seen)
        return reader

    def peek(self, deadline_ns: int | None = None) -> tuple[memoryview, bool]:
        """Wait for the next write_seq; return (payload view, end_of_session).

        The view aliases the channel's payload region and stays valid until
        ack(): the producer may not overwrite the slot before the read_seq ack.
        You MUST call ack() once the data has been consumed.
        """
        end_ns = (time.monotonic_ns() + deadline_ns
                  if deadline_ns is not None else None)
        while True:
            seq = self._v.load_acq(_OFF_WRITE_SEQ)
            if seq != self._seen:
                break
            spin_end = time.monotonic_ns() + _SPIN_NS
            while self._v.load_acq(_OFF_WRITE_SEQ) == seq and time.monotonic_ns() < spin_end:
                pass
            if self._v.load_acq(_OFF_WRITE_SEQ) != seq:
                continue
            rem = (end_ns - time.monotonic_ns()) if end_ns is not None else None
            if rem is not None and rem <= 0:
                raise TimeoutError("no produce within deadline")
            rc = self._v.wait_park(_OFF_WRITE_SEQ, seq, rem)
            if rc == -errno.ETIMEDOUT:
                raise TimeoutError("no produce within deadline")
        end = bool(self._v.u32(_OFF_FLAGS) & FLAG_END_OF_SESSION)
        self._seen = seq
        return self._v.payload[: self.info.capacity], end

    def peek_frame(self, deadline_ns: int | None = None) -> tuple[memoryview, tuple[int, ...], int, bool]:
        """Like peek() but returns a variable-length record: (payload view sized
        by the per-record shape, shape, flags, end_of_session). Shape and flags
        are released with the seq bump, so reading them after the acquire load
        of write_seq is safe. The view stays valid until ack()."""
        self.peek(deadline_ns)
        ndim = self._v.u32(_OFF_NDIM)
        shape = struct.unpack_from("<III", self._v.mv, _OFF_SHAPE)[:ndim]
        flags = self._v.u32(_OFF_FLAGS)
        n = DTYPE_SIZE[self.info.dtype]
        for d in shape:
            n *= d
        if n == 0:
            # lsp1 producers may encode rank-1 records with trailing zero
            # dims ({1,1,0}); the C consumer ignores zero dims — match that.
            shape = tuple(d for d in shape if d) or (1,)
            n = DTYPE_SIZE[self.info.dtype]
            for d in shape:
                n *= d
        end = bool(flags & FLAG_END_OF_SESSION)
        return self._v.payload[:n], tuple(shape), flags, end

    def recv_frame(self, deadline_ns: int | None = None) -> tuple[bytes, tuple[int, ...], int, bool]:
        """Copy-out variant of peek_frame: (payload bytes, shape, flags, eos)."""
        view, shape, flags, end = self.peek_frame(deadline_ns)
        out = bytes(view)
        self.ack()
        return out, shape, flags, end

    def ack(self) -> None:
        """Publish read_seq = last seen write_seq, releasing the slot."""
        self._v.publish_and_wake(_OFF_READ_SEQ, self._seen)

    def recv(self, deadline_ns: int | None = None, *, copy: bool = True) -> tuple[memoryview, bool]:
        """Wait, copy the payload out, ack, return (bytes view, end_of_session).

        Safe default: the copy happens before the ack, so the producer can never
        overwrite data the caller holds. For in-place zero-copy reads use
        peek()/ack() instead.
        """
        view, end = self.peek(deadline_ns)
        out = memoryview(bytes(view))
        self.ack()
        return out, end

    def close(self) -> None:
        self._v.close()


def destroy(session: str, name: str | None = None) -> None:
    """Remove channel files (and the session dir if empty/name is None)."""
    d = session_dir(session)
    if name is not None:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(channel_path(session, name))
        return
    try:
        os.rmdir(d)
        return
    except (FileNotFoundError, NotADirectoryError):
        return
    except OSError as exc:
        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            raise
    for f in os.listdir(d):
        os.unlink(os.path.join(d, f))
    os.rmdir(d)
