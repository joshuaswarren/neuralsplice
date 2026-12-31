"""Portable Hailo-10H USB Tier-2 Neural Conductor backend (Linux aarch64 & x86_64).

No vendor imports or device allocation at package load. Supports:
1. Python `hailo_platform` wheel when installed.
2. Dynamic `libhailort.so` (`ctypes.CDLL`) + lazily compiled C++17 `InferModel` shim
   when `hailo_platform` is absent (e.g. non-Ubuntu ARM64/x86_64 Linux).
3. In-memory `FakeHailoRuntime` for deterministic CPU-only CI and unit tests.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
import ctypes
import ctypes.util
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import stat
import struct
import subprocess
import sys
from threading import Lock
import time
from typing import Any, Literal

import numpy as np

from .backend import ProjectFn, _check_query, _check_weights
from .conductor import Policy
from .horizon import WIDTH

SUPPORTED_HAILORT_MINORS = (['5', '3'], ['5', '5'])
HAILO_USB_IDS = frozenset({'0b05:1d6f'})
DEFAULT_HAILO_TIMEOUT_MS = 1000
DEFAULT_VERIFY_BUDGET_MS = 15.0
DEFAULT_MIN_ANE_CMA_BYTES = 0
DEFAULT_HAILO_HUB_SOCK = '/tmp/hailo-hub.sock'
HAILO_HUB_SOCK_ENV = 'HAILO_HUB_SOCK'
DEFAULT_HAILO_HUB_SLOT = 'tier2_tile'
HAILO_HUB_SLOT_ENV = 'HAILO_HUB_SLOT'
CMD_LIST = 0
CMD_INFER = 1
CMD_WHISPER = 2
CMD_LOAD = 3
_HUB_REQ_HDR = struct.Struct('<BHI')
_HUB_RESP_HDR = struct.Struct('<BII')
_HAILO_MAX_DEVICE_ID_LENGTH = 32
_HAILO_SCAN_MAX_DEVICES = 32
_SHIM_SOURCE = Path(__file__).with_name('hailo_shim.cpp')

_LIBHAILORT_NAMES = (
    'libhailort.so.5.5.0',
    'libhailort.so.5.3.0',
    'libhailort.so',
)
_LIBHAILORT_SEARCH_DIRS = (
    Path('/usr/lib'),
    Path('/usr/lib64'),
    Path('/usr/lib/aarch64-linux-gnu'),
    Path('/usr/lib/x86_64-linux-gnu'),
    Path('/usr/local/lib'),
    Path('/usr/local/lib64'),
    Path('/lib64'),
    Path('/lib'),
)
_HAILORT_INCLUDE_DIRS = (
    Path('/usr/include'),
    Path('/usr/local/include'),
)
_VALID_BACKENDS = ('auto', 'ane', 'hailo-usb', 'cpu')


class HailoUnavailable(RuntimeError):
    """The optional runtime or the requested device is unavailable."""


@dataclass(frozen=True)
class HailoUsbDevice:
    """One Hailo-10H USB accelerator discovered via Linux sysfs."""

    device_id: str
    sysfs_port: str
    vid_pid: str
    product: str
    arch: str
    speed_mbps: int
    speed_label: str
    state: Literal['operational', 'loader']
    machine: str
    accessible: bool


@dataclass(frozen=True)
class BackendSelection:
    """Resolved Tier-2 Neural Conductor backend choice and rationale."""

    requested: str
    selected: Literal['ane', 'hailo-usb', 'cpu']
    reason: str
    device_id: str | None = None


class _HailoVersion(ctypes.Structure):
    _fields_ = [
        ('major', ctypes.c_uint32),
        ('minor', ctypes.c_uint32),
        ('revision', ctypes.c_uint32),
    ]


class _HailoDeviceId(ctypes.Structure):
    _fields_ = [('id', ctypes.c_char * _HAILO_MAX_DEVICE_ID_LENGTH)]


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding='utf-8', errors='replace').strip()
    except OSError:
        return None


def _check_version_str(version: str) -> str:
    if version.split('.')[:2] not in SUPPORTED_HAILORT_MINORS:
        raise HailoUnavailable(f'expected HailoRT 5.3.x or 5.5.x, got {version}')
    return version


def discover_hailo_usb(root: Path = Path('/'), *, machine: str | None = None) -> list[HailoUsbDevice]:
    """Scan Linux sysfs for Hailo-10H USB devices (aarch64 and x86_64). Zero USB I/O."""
    arch_machine = machine or platform.machine()
    devices_root = root / 'sys/bus/usb/devices'
    if not devices_root.is_dir():
        return []
    found: list[HailoUsbDevice] = []
    for node in sorted(devices_root.glob('*')):
        if node.name.startswith('usb') or ':' in node.name:
            continue
        vid = (_read_text(node / 'idVendor') or '').lower()
        pid = (_read_text(node / 'idProduct') or '').lower()
        if not (vid and pid):
            continue
        vid_pid = f'{vid}:{pid}'
        product = _read_text(node / 'product') or ''
        manufacturer = _read_text(node / 'manufacturer') or ''
        label = f'{manufacturer} {product}'.lower()
        if vid_pid not in HAILO_USB_IDS and 'hailo' not in label and 'ugen300' not in label:
            continue
        bus_raw = _read_text(node / 'busnum')
        dev_raw = _read_text(node / 'devnum')
        if not (bus_raw and bus_raw.isdigit() and dev_raw and dev_raw.isdigit()):
            continue
        bus, dev = int(bus_raw), int(dev_raw)
        device_id = f'usb/{bus:03d}:{dev:03d}'
        speed_raw = _read_text(node / 'speed') or '0'
        try:
            speed_mbps = int(round(float(speed_raw)))
        except ValueError:
            speed_mbps = 0
        speed_label = f'{speed_mbps}M' if speed_mbps > 0 else 'unknown'
        state: Literal['operational', 'loader'] = 'loader' if 'loader' in product.lower() else 'operational'
        devnode = root / f'dev/bus/usb/{bus:03d}/{dev:03d}'
        accessible = devnode.exists() and os.access(devnode, os.R_OK | os.W_OK)
        found.append(
            HailoUsbDevice(
                device_id=device_id,
                sysfs_port=node.name,
                vid_pid=vid_pid,
                product=product or ('UGen300' if vid_pid == '0b05:1d6f' else 'Hailo-10H USB'),
                arch='HAILO10H',
                speed_mbps=speed_mbps,
                speed_label=speed_label,
                state=state,
                machine=arch_machine,
                accessible=accessible,
            )
        )
    return found


def find_libhailort() -> Path | None:
    """Locate libhailort.so dynamically on Linux aarch64 or x86_64 without failing if absent."""
    env = os.environ.get('HAILORT_LIBRARY', '').strip()
    if env:
        p = Path(env)
        return p if p.is_file() else None
    for directory in _LIBHAILORT_SEARCH_DIRS:
        for name in _LIBHAILORT_NAMES:
            cand = directory / name
            if cand.is_file():
                return cand
    found = ctypes.util.find_library('hailort')
    if found:
        p = Path(found)
        if p.is_absolute() and p.is_file():
            return p
        for directory in _LIBHAILORT_SEARCH_DIRS:
            cand = directory / found
            if cand.is_file():
                return cand
    return None


def libhailort_version(lib_path: Path | None = None) -> str:
    """Read libhailort version via C API (zero USB/device I/O)."""
    resolved = lib_path or find_libhailort()
    if resolved is None:
        raise HailoUnavailable('libhailort.so not found')
    os.environ.setdefault('HAILORT_LOGGER_PATH', 'NONE')
    try:
        lib = ctypes.CDLL(os.fspath(resolved))
    except OSError as exc:
        raise HailoUnavailable(f'cannot load {resolved}: {exc}') from exc
    fn = getattr(lib, 'hailo_get_library_version', None)
    if fn is None:
        raise HailoUnavailable(f'{resolved} missing hailo_get_library_version')
    ver = _HailoVersion()
    status = int(fn(ctypes.byref(ver)))
    if status != 0:
        raise HailoUnavailable(f'hailo_get_library_version failed: status={status}')
    return _check_version_str(f'{ver.major}.{ver.minor}.{ver.revision}')


def scan_usb_devices_c(lib_path: Path | None = None) -> list[str]:
    """Enumerate Hailo USB device IDs via libhailort.so C API."""
    resolved = lib_path or find_libhailort()
    if resolved is None:
        raise HailoUnavailable('libhailort.so not found')
    libhailort_version(resolved)
    try:
        lib = ctypes.CDLL(os.fspath(resolved))
        fn = lib.hailo_scan_devices
    except (OSError, AttributeError) as exc:
        raise HailoUnavailable(f'cannot resolve hailo_scan_devices: {exc}') from exc
    ids = (_HailoDeviceId * _HAILO_SCAN_MAX_DEVICES)()
    count = ctypes.c_size_t(_HAILO_SCAN_MAX_DEVICES)
    status = int(fn(None, ids, ctypes.byref(count)))
    if status != 0:
        raise HailoUnavailable(f'hailo_scan_devices failed: status={status}')
    out: list[str] = []
    for i in range(min(count.value, _HAILO_SCAN_MAX_DEVICES)):
        raw = bytes(ids[i].id).split(b'\x00', 1)[0].decode('ascii', errors='replace')
        if raw.startswith('usb/'):
            out.append(raw)
    return out


def _shim_cache_dir() -> Path:
    xdg = os.environ.get('XDG_CACHE_HOME')
    if xdg:
        return Path(xdg) / 'neuralsplice' / 'hailo-shim'
    return Path.home() / '.cache' / 'neuralsplice' / 'hailo-shim'


def compile_hailo_shim(*, lib_path: Path | None = None, cache_dir: Path | None = None) -> Path:
    """Compile hailo_shim.cpp against local libhailort.so once per (source, arch, lib)."""
    override = os.environ.get('SPLICE_HAILO_SHIM_SO', '').strip()
    if override:
        p = Path(override)
        if not p.is_file():
            raise HailoUnavailable(f'SPLICE_HAILO_SHIM_SO does not exist: {p}')
        return p
    resolved_lib = lib_path or find_libhailort()
    if resolved_lib is None:
        raise HailoUnavailable('libhailort.so not found')
    include_dir = next((d for d in _HAILORT_INCLUDE_DIRS if (d / 'hailo/infer_model.hpp').is_file()), None)
    if include_dir is None:
        raise HailoUnavailable('HailoRT C++ headers (<hailo/infer_model.hpp>) not found')
    cxx = os.environ.get('CXX') or shutil.which('c++') or shutil.which('g++') or shutil.which('clang++')
    if not cxx:
        raise HailoUnavailable('no C++ compiler found to build hailo_shim.cpp')
    real_lib = resolved_lib.resolve()
    key = sha256(
        _SHIM_SOURCE.read_bytes()
        + f'|{platform.machine()}|{real_lib}|{include_dir}'.encode()
    ).hexdigest()[:16]
    dest_dir = cache_dir or _shim_cache_dir()
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_so = dest_dir / f'libns_hailo_shim_{platform.machine()}_{key}.so'
    if out_so.is_file():
        return out_so
    tmp_so = out_so.with_name(f'{out_so.name}.tmp.{os.getpid()}')
    cmd = [
        cxx, '-O2', '-std=c++17', '-shared', '-fPIC', '-Wall', '-Wextra',
        f'-I{include_dir}', os.fspath(_SHIM_SOURCE),
        f'-L{real_lib.parent}', f'-Wl,-rpath,{real_lib.parent}', os.fspath(real_lib),
        '-o', os.fspath(tmp_so),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
        os.replace(tmp_so, out_so)
    except (OSError, subprocess.SubprocessError) as exc:
        if tmp_so.exists():
            tmp_so.unlink(missing_ok=True)
        detail = getattr(exc, 'stderr', '') or str(exc)
        raise HailoUnavailable(f'failed to compile hailo_shim.cpp: {detail.strip()}') from exc
    return out_so


class _NativeFormatType:
    FLOAT32 = 3


class _NativeStream:
    def __init__(self, name: str, shape: tuple[int, ...]) -> None:
        self.name = name
        self.shape = shape
        self.format_type: int | None = None

    def set_format_type(self, fmt: int) -> None:
        self.format_type = fmt


class _NativeConfiguredInferModel:
    def __init__(self, model: _NativeInferModel, in_name: str, out_name: str) -> None:
        self._model = model
        self._in_name = in_name
        self._out_name = out_name

    def __enter__(self) -> _NativeConfiguredInferModel:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def create_bindings(self, inputs: dict[str, np.ndarray], outputs: dict[str, np.ndarray]):
        return inputs[self._in_name], outputs[self._out_name]

    def run(self, bindings: list[tuple[np.ndarray, np.ndarray]], timeout: int = DEFAULT_HAILO_TIMEOUT_MS) -> None:
        handle = self._model._handle
        if not handle:
            raise RuntimeError('infer model closed')
        x, y = bindings[0]
        x_c = np.ascontiguousarray(x, dtype=np.float32)
        y_c = y if (y.dtype == np.float32 and y.flags.c_contiguous) else np.ascontiguousarray(y, dtype=np.float32)
        err = ctypes.create_string_buffer(256)
        rc = int(self._model._shim.ns_hailo_run(
            handle,
            x_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_size_t(x_c.size),
            y_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_size_t(y_c.size),
            ctypes.c_uint32(max(1, int(timeout))),
            err,
            ctypes.c_size_t(len(err)),
        ))
        if rc == -2:
            raise TimeoutError(err.value.decode('utf-8', errors='replace') or 'HailoRT timeout')
        if rc != 0:
            raise RuntimeError(err.value.decode('utf-8', errors='replace') or f'HailoRT run failed (rc={rc})')
        if y_c is not y:
            y[...] = y_c.reshape(y.shape)


class _NativeInferModel:
    def __init__(self, shim: ctypes.CDLL, device_id: str, hef: bytes) -> None:
        self._shim = shim
        self._device_id = device_id
        self._hef = hef
        self._handle: ctypes.c_void_p | None = None
        err = ctypes.create_string_buffer(256)
        hef_buf = (ctypes.c_ubyte * len(hef)).from_buffer_copy(hef)
        raw = shim.ns_hailo_open(
            device_id.encode('utf-8'),
            ctypes.cast(hef_buf, ctypes.c_void_p),
            ctypes.c_size_t(len(hef)),
            ctypes.c_uint32(WIDTH),
            err,
            ctypes.c_size_t(len(err)),
        )
        if not raw:
            msg = err.value.decode('utf-8', errors='replace') or 'ns_hailo_open failed'
            if msg.startswith((
                'invalid tile stream shape',
                'expected exactly one input',
                'unexpected float32 frame bytes',
            )):
                raise ValueError(msg)
            raise HailoUnavailable(msg)
        self._handle = ctypes.c_void_p(raw)
        in_hwc = (ctypes.c_uint32 * 3)()
        out_hwc = (ctypes.c_uint32 * 3)()
        shim.ns_hailo_get_shapes(self._handle, in_hwc, out_hwc)
        self._in = _NativeStream('query', (int(in_hwc[0]), int(in_hwc[1]), int(in_hwc[2])))
        self._out = _NativeStream('scores', (int(out_hwc[0]), int(out_hwc[1]), int(out_hwc[2])))
        self.inputs = [self._in]
        self.outputs = [self._out]

    def set_batch_size(self, batch_size: int) -> None:
        if batch_size != 1:
            raise ValueError('native Hailo shim supports batch_size=1 only')

    def input(self) -> _NativeStream:
        return self._in

    def output(self) -> _NativeStream:
        return self._out

    def configure(self) -> _NativeConfiguredInferModel:
        if not self._handle:
            raise RuntimeError('infer model closed')
        return _NativeConfiguredInferModel(self, self._in.name, self._out.name)

    def close(self) -> None:
        if self._handle:
            self._shim.ns_hailo_close(self._handle)
            self._handle = None


class _NativeVDevice:
    def __init__(self, rt: NativeHailoRuntime, device_ids: list[str]) -> None:
        if len(device_ids) != 1:
            raise ValueError('expected exactly one Hailo USB device_id')
        self._rt = rt
        self._device_id = device_ids[0]
        self._models: list[_NativeInferModel] = []

    def __enter__(self) -> _NativeVDevice:
        return self

    def __exit__(self, *_exc: object) -> None:
        for model in self._models:
            model.close()
        self._models.clear()

    def create_infer_model(self, hef: bytes) -> _NativeInferModel:
        shim = self._rt._load_shim()
        model = _NativeInferModel(shim, self._device_id, hef)
        self._models.append(model)
        return model


class NativeHailoRuntime:
    """Duck-typed HailoRT runtime backed directly by libhailort.so + hailo_shim.cpp."""

    FormatType = _NativeFormatType

    def __init__(self, lib_path: Path | None = None) -> None:
        self.lib_path = lib_path or find_libhailort()
        if self.lib_path is None:
            raise HailoUnavailable('libhailort.so not found')
        self.__version__ = libhailort_version(self.lib_path)
        self._shim: ctypes.CDLL | None = None
        self.Device = self._DeviceProxy(self)

    class _DeviceProxy:
        def __init__(self, owner: NativeHailoRuntime) -> None:
            self._owner = owner

        def scan(self) -> list[str]:
            return scan_usb_devices_c(self._owner.lib_path)

    def _load_shim(self) -> ctypes.CDLL:
        if self._shim is None:
            os.environ.setdefault('HAILORT_LOGGER_PATH', 'NONE')
            so = compile_hailo_shim(lib_path=self.lib_path)
            lib = ctypes.CDLL(os.fspath(so))
            lib.ns_hailo_open.argtypes = [
                ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t,
                ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t,
            ]
            lib.ns_hailo_open.restype = ctypes.c_void_p
            lib.ns_hailo_get_shapes.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ]
            lib.ns_hailo_get_shapes.restype = ctypes.c_int
            lib.ns_hailo_run.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
                ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t,
            ]
            lib.ns_hailo_run.restype = ctypes.c_int
            lib.ns_hailo_close.argtypes = [ctypes.c_void_p]
            lib.ns_hailo_close.restype = None
            self._shim = lib
        return self._shim

    def VDevice(self, *, device_ids: list[str]) -> _NativeVDevice:
        return _NativeVDevice(self, device_ids)


class FakeHailoRuntime:
    """Deterministic in-memory HailoRT mock for CPU-only CI, unit tests, and dry-run benchmarks."""

    FormatType = _NativeFormatType
    __version__ = '5.3.0'

    def __init__(
        self,
        weights: np.ndarray,
        *,
        device_ids: list[str] | None = None,
        latency_s: float = 0.0,
        timeout_after: int | None = None,
        unplug_after: int | None = None,
        stream_shape: tuple[int, ...] = (1, 1, WIDTH),
    ) -> None:
        _check_weights(weights)
        self._weights_f32 = weights.astype(np.float32)
        self.device_ids = list(device_ids) if device_ids is not None else ['usb/002:005']
        self.latency_s = latency_s
        self.timeout_after = timeout_after
        self.unplug_after = unplug_after
        self.stream_shape = stream_shape
        self.calls = 0
        self.Device = self._DeviceProxy(self)

    class _DeviceProxy:
        def __init__(self, owner: FakeHailoRuntime) -> None:
            self._owner = owner

        def scan(self) -> list[str]:
            return list(self._owner.device_ids)

    def VDevice(self, *, device_ids: list[str]):
        owner = self

        class _FakeConfigured:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return None

            def create_bindings(self, inputs: dict[str, np.ndarray], outputs: dict[str, np.ndarray]):
                return inputs['query'], outputs['scores']

            def run(self, bindings, timeout: int = DEFAULT_HAILO_TIMEOUT_MS):
                if timeout <= 0:
                    raise ValueError('timeout must be positive')
                owner.calls += 1
                if owner.timeout_after is not None and owner.calls >= owner.timeout_after:
                    raise TimeoutError('simulated Hailo USB timeout')
                if owner.unplug_after is not None and owner.calls >= owner.unplug_after:
                    raise OSError('simulated Hailo USB hot-unplug (ENODEV)')
                if owner.latency_s > 0:
                    time.sleep(owner.latency_s)
                x, y = bindings[0]
                y.reshape(WIDTH)[:] = x.reshape(WIDTH) @ owner._weights_f32

        class _FakeModel:
            def __init__(self):
                self._in = _NativeStream('query', owner.stream_shape)
                self._out = _NativeStream('scores', owner.stream_shape)
                self.inputs = [self._in]
                self.outputs = [self._out]

            def set_batch_size(self, batch_size: int):
                if batch_size != 1:
                    raise ValueError('expected batch_size=1')

            def input(self):
                return self._in

            def output(self):
                return self._out

            def configure(self):
                return _FakeConfigured()

        class _FakeVDev:
            def __enter__(self):
                return self

            def __exit__(self, *_exc):
                return None

            def create_infer_model(self, hef: bytes):
                if not hef:
                    raise ValueError('empty HEF')
                return _FakeModel()

        if len(device_ids) != 1 or device_ids[0] not in owner.device_ids:
            raise HailoUnavailable(f'unknown fake Hailo device: {device_ids}')
        return _FakeVDev()


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    if n == 0:
        return b''
    chunks: list[bytes] = []
    remaining = n
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise RuntimeError(f'hailo-hub connection closed with {remaining} bytes remaining (truncated)')
        chunks.append(chunk)
        remaining -= len(chunk)
    return b''.join(chunks)


def resolve_hailo_hub_sock(sock_path: str | Path | None = None) -> Path:
    """Resolve hailo-hub Unix domain socket path from explicit arg, HAILO_HUB_SOCK, or default."""
    if sock_path is not None:
        return Path(sock_path)
    env = os.environ.get(HAILO_HUB_SOCK_ENV, '').strip()
    if env:
        return Path(env)
    return Path(DEFAULT_HAILO_HUB_SOCK)


def hailo_hub_available(sock_path: str | Path | None = None) -> bool:
    """Return True when the resolved hailo-hub Unix domain socket exists."""
    target = resolve_hailo_hub_sock(sock_path)
    try:
        return stat.S_ISSOCK(target.stat().st_mode)
    except OSError:
        return False


def _parse_hub_slots(status_doc: dict[str, Any]) -> set[str]:
    raw_slots = status_doc.get('slots', ())
    if isinstance(raw_slots, dict):
        return {str(k) for k in raw_slots}
    out: set[str] = set()
    if isinstance(raw_slots, (list, tuple)):
        for item in raw_slots:
            if isinstance(item, str):
                out.add(item)
            elif isinstance(item, dict):
                name = item.get('slot') or item.get('name')
                if name:
                    out.add(str(name))
    return out


def _hub_slot_sha(status_doc: dict[str, Any], slot: str) -> str | None:
    raw_slots = status_doc.get('slots', ())
    if isinstance(raw_slots, dict):
        meta = raw_slots.get(slot)
        if isinstance(meta, dict):
            val = meta.get('hef_sha256')
            return str(val) if val else None
    elif isinstance(raw_slots, (list, tuple)):
        for item in raw_slots:
            if isinstance(item, dict) and (item.get('slot') or item.get('name')) == slot:
                val = item.get('hef_sha256')
                return str(val) if val else None
    return None


class HailoHubClient:
    """Binary Unix-socket client for hailo-hub shared VDevice multiplexing.

    Wire framing (little-endian):
      Request:  struct.pack('<BHI', cmd, len(slot_bytes), len(payload_bytes)) + slot_bytes + payload_bytes
      Response: struct.pack('<BII', status, out_len, infer_us) + out_bytes  (status == 0 is OK)
    """

    def __init__(
        self,
        sock_path: str | Path | None = None,
        *,
        timeout_ms: int = DEFAULT_HAILO_TIMEOUT_MS,
    ) -> None:
        if timeout_ms <= 0:
            raise ValueError('timeout_ms must be positive')
        self.sock_path = resolve_hailo_hub_sock(sock_path)
        self.timeout_ms = int(timeout_ms)

    def request(
        self,
        cmd: int,
        slot: str | bytes = b'',
        payload: bytes = b'',
        *,
        timeout_ms: int | None = None,
    ) -> tuple[bytes, int]:
        slot_bytes = slot.encode('utf-8') if isinstance(slot, str) else bytes(slot)
        payload_bytes = bytes(payload)
        if not (0 <= cmd <= 0xFF):
            raise ValueError(f'invalid hailo-hub cmd: {cmd}')
        if len(slot_bytes) > 0xFFFF:
            raise ValueError(f'slot name too long: {len(slot_bytes)}')
        if len(payload_bytes) > 0xFFFFFFFF:
            raise ValueError(f'payload too large: {len(payload_bytes)}')
        t_ms = self.timeout_ms if timeout_ms is None else int(timeout_ms)
        if t_ms <= 0:
            raise ValueError('timeout_ms must be positive')

        frame = _HUB_REQ_HDR.pack(cmd, len(slot_bytes), len(payload_bytes)) + slot_bytes + payload_bytes
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(t_ms / 1000.0)
            try:
                sock.connect(os.fspath(self.sock_path))
            except (FileNotFoundError, ConnectionRefusedError, PermissionError) as exc:
                raise HailoUnavailable(f'cannot connect to hailo-hub at {self.sock_path}: {exc}') from exc
            sock.sendall(frame)
            resp_hdr = _recv_exact(sock, _HUB_RESP_HDR.size)
            status, out_len, infer_us = _HUB_RESP_HDR.unpack(resp_hdr)
            out_bytes = _recv_exact(sock, out_len)
        except socket.timeout as exc:
            raise TimeoutError(f'hailo-hub timeout ({t_ms}ms) on cmd={cmd} slot={slot!r}') from exc
        finally:
            sock.close()

        if status != 0:
            detail = out_bytes.decode('utf-8', errors='replace').strip()
            raise RuntimeError(
                f'hailo-hub cmd={cmd} slot={slot!r} failed (status={status}): {detail or "no detail"}'
            )
        return out_bytes, int(infer_us)

    def hub_status(self, *, timeout_ms: int | None = None) -> dict[str, Any]:
        out_bytes, infer_us = self.request(CMD_LIST, b'', b'', timeout_ms=timeout_ms)
        if not out_bytes:
            return {'slots': [], 'infer_us': infer_us}
        text = out_bytes.decode('utf-8', errors='replace').strip()
        try:
            parsed = json.loads(text)
        except ValueError:
            slots = [line.strip() for line in text.splitlines() if line.strip()]
            return {'slots': slots, 'raw': text, 'infer_us': infer_us}
        if isinstance(parsed, dict):
            parsed.setdefault('infer_us', infer_us)
            parsed.setdefault('slots', [])
            return parsed
        if isinstance(parsed, list):
            return {'slots': parsed, 'infer_us': infer_us}
        return {'slots': [], 'value': parsed, 'infer_us': infer_us}

    def hub_infer(
        self,
        slot: str,
        payload: bytes | np.ndarray,
        *,
        timeout_ms: int | None = None,
    ) -> tuple[bytes, int]:
        if isinstance(payload, np.ndarray):
            raw = np.ascontiguousarray(payload, dtype='<f4').tobytes()
        else:
            raw = bytes(payload)
        return self.request(CMD_INFER, slot, raw, timeout_ms=timeout_ms)

    def hub_load(
        self,
        slot: str,
        hef_or_path: bytes | str | Path,
        *,
        timeout_ms: int | None = None,
    ) -> tuple[bytes, int]:
        if isinstance(hef_or_path, (str, Path)):
            payload = os.fspath(hef_or_path).encode('utf-8')
        else:
            payload = bytes(hef_or_path)
        return self.request(CMD_LOAD, slot, payload, timeout_ms=timeout_ms)


class _HubConfiguredInferModel:
    def __init__(self, model: _HubInferModel, in_name: str, out_name: str) -> None:
        self._model = model
        self._in_name = in_name
        self._out_name = out_name
        self.last_infer_us = 0

    def __enter__(self) -> _HubConfiguredInferModel:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def create_bindings(self, inputs: dict[str, np.ndarray], outputs: dict[str, np.ndarray]):
        return inputs[self._in_name], outputs[self._out_name]

    def run(self, bindings: list[tuple[np.ndarray, np.ndarray]], timeout: int = DEFAULT_HAILO_TIMEOUT_MS) -> None:
        if self._model._closed:
            raise RuntimeError('infer model closed')
        x, y = bindings[0]
        x_bytes = np.ascontiguousarray(x, dtype='<f4').tobytes()
        out_bytes, infer_us = self._model._client.hub_infer(
            self._model._slot, x_bytes, timeout_ms=max(1, int(timeout)),
        )
        expected = y.size * 4
        if len(out_bytes) != expected:
            raise ValueError(
                f'unexpected hailo-hub output bytes for slot={self._model._slot!r}: '
                f'got {len(out_bytes)}, expected {expected}'
            )
        y[...] = np.frombuffer(out_bytes, dtype='<f4').reshape(y.shape)
        self.last_infer_us = infer_us


class _HubInferModel:
    def __init__(
        self,
        client: HailoHubClient,
        slot: str,
        *,
        in_shape: tuple[int, ...] = (1, 1, WIDTH),
        out_shape: tuple[int, ...] = (1, 1, WIDTH),
    ) -> None:
        self._client = client
        self._slot = slot
        self._closed = False
        self._in = _NativeStream('query', in_shape)
        self._out = _NativeStream('scores', out_shape)
        self.inputs = [self._in]
        self.outputs = [self._out]

    def set_batch_size(self, batch_size: int) -> None:
        if batch_size != 1:
            raise ValueError('hailo-hub runtime supports batch_size=1 only')

    def input(self) -> _NativeStream:
        return self._in

    def output(self) -> _NativeStream:
        return self._out

    def configure(self) -> _HubConfiguredInferModel:
        if self._closed:
            raise RuntimeError('infer model closed')
        return _HubConfiguredInferModel(self, self._in.name, self._out.name)

    def close(self) -> None:
        self._closed = True


class _HubVDevice:
    def __init__(self, rt: HailoHubRuntime, device_ids: list[str]) -> None:
        if len(device_ids) != 1:
            raise ValueError('expected exactly one Hailo USB device_id')
        self._rt = rt
        self._device_id = device_ids[0]
        self._models: list[_HubInferModel] = []

    def __enter__(self) -> _HubVDevice:
        return self

    def __exit__(self, *_exc: object) -> None:
        for model in self._models:
            model.close()
        self._models.clear()

    def create_infer_model(self, hef: bytes) -> _HubInferModel:
        if not hef:
            raise ValueError('empty HEF')
        slot = self._rt.slot
        hef_sha = sha256(hef).hexdigest()
        status = self._rt.hub_status()
        slot_present = slot in _parse_hub_slots(status)
        hub_sha = _hub_slot_sha(status, slot)
        cached_sha = self._rt._loaded_hef_sha.get(slot)
        same_hef = slot_present and (hub_sha == hef_sha or (hub_sha is None and cached_sha == hef_sha))
        if not same_hef:
            self._rt.hub_load(slot, hef)
            self._rt._loaded_hef_sha[slot] = hef_sha
        model = _HubInferModel(self._rt.client, slot)
        self._models.append(model)
        return model


class HailoHubRuntime:
    """Duck-typed HailoRT runtime sharing one UGen300 VDevice through hailo-hub."""

    FormatType = _NativeFormatType
    __version__ = '5.3.0'

    def __init__(
        self,
        sock_path: str | Path | None = None,
        *,
        slot: str | None = None,
        timeout_ms: int = DEFAULT_HAILO_TIMEOUT_MS,
    ) -> None:
        self.client = HailoHubClient(sock_path, timeout_ms=timeout_ms)
        self.sock_path = self.client.sock_path
        self.slot = slot or os.environ.get(HAILO_HUB_SLOT_ENV, '').strip() or DEFAULT_HAILO_HUB_SLOT
        self._loaded_hef_sha: dict[str, str] = {}
        self.Device = self._DeviceProxy(self)

    class _DeviceProxy:
        def __init__(self, owner: HailoHubRuntime) -> None:
            self._owner = owner

        def scan(self) -> list[str]:
            status = self._owner.hub_status()
            dev = status.get('device_id')
            if isinstance(dev, str) and dev.startswith('usb/'):
                return [dev]
            devs = status.get('devices')
            if isinstance(devs, list):
                usb = [str(d) for d in devs if isinstance(d, str) and d.startswith('usb/')]
                if usb:
                    return usb
            return ['usb/hailo-hub']

    def VDevice(self, *, device_ids: list[str]) -> _HubVDevice:
        return _HubVDevice(self, device_ids)

    def hub_status(self, *, timeout_ms: int | None = None) -> dict[str, Any]:
        return self.client.hub_status(timeout_ms=timeout_ms)

    def hub_infer(
        self,
        slot: str,
        payload: bytes | np.ndarray,
        *,
        timeout_ms: int | None = None,
    ) -> tuple[bytes, int]:
        return self.client.hub_infer(slot, payload, timeout_ms=timeout_ms)

    def hub_load(
        self,
        slot: str,
        hef_or_path: bytes | str | Path,
        *,
        timeout_ms: int | None = None,
    ) -> tuple[bytes, int]:
        return self.client.hub_load(slot, hef_or_path, timeout_ms=timeout_ms)


def runtime():
    """Return `HailoHubRuntime` when hailo-hub socket is present, else `hailo_platform` or `NativeHailoRuntime`."""
    env_sock = os.environ.get(HAILO_HUB_SOCK_ENV, '').strip()
    if env_sock:
        if hailo_hub_available(env_sock):
            return HailoHubRuntime(env_sock)
    elif 'hailo_platform' not in sys.modules and hailo_hub_available(DEFAULT_HAILO_HUB_SOCK):
        return HailoHubRuntime(DEFAULT_HAILO_HUB_SOCK)
    # Respect explicit test masking (`sys.modules['hailo_platform'] = None`).
    if 'hailo_platform' in sys.modules and sys.modules['hailo_platform'] is None:
        raise HailoUnavailable('cannot load HailoRT: hailo_platform disabled')
    try:
        import hailo_platform as rt
        version = getattr(rt, '__version__', 'unknown')
        _check_version_str(version)
        return rt
    except HailoUnavailable:
        raise
    except ModuleNotFoundError as exc:
        if os.environ.get('SPLICE_HAILO_DISABLE_NATIVE', '').strip().lower() in ('1', 'true', 'yes'):
            raise HailoUnavailable(f'cannot load HailoRT: {exc}') from exc
        lib_path = find_libhailort()
        if lib_path is not None:
            return NativeHailoRuntime(lib_path)
        raise HailoUnavailable(f'cannot load HailoRT: {exc}') from exc
    except Exception as exc:  # Includes missing native library and wheel/ABI mismatches.
        raise HailoUnavailable(f'cannot load HailoRT: {exc}') from exc


def usb_devices(*, rt: Any = None) -> list[str]:
    mod = rt if rt is not None else runtime()
    try:
        return [d for d in mod.Device.scan() if d.startswith('usb/')]
    except Exception as exc:
        raise HailoUnavailable(f'HailoRT scan failed: {exc}') from exc


def hailo_usb_available(
    root: Path = Path('/'),
    *,
    check_runtime: bool = True,
    rt: Any = None,
) -> bool:
    """Return True when an operational, accessible Hailo-10H USB device or hailo-hub socket is present.

    Uses sysfs/stat only (zero USB ioctls/opens); when `check_runtime` is True, checks
    that `hailo-hub`, `hailo_platform`, or `libhailort.so` 5.3/5.5 is loadable.
    """
    if rt is None and root == Path('/') and hailo_hub_available():
        return True
    devices = discover_hailo_usb(root)
    if not any(d.state == 'operational' and d.accessible for d in devices):
        return False
    if not check_runtime:
        return True
    if rt is not None:
        return True
    try:
        runtime()
        return True
    except HailoUnavailable:
        return False


def tile_manifest(weights: np.ndarray, hef: bytes) -> dict:
    _check_weights(weights)
    if not hef:
        raise ValueError('empty HEF')
    return {'target': 'hailo10h', 'layout': 'query@weights-v1',
            'weights_sha256': sha256(weights.astype('<f2', copy=False).tobytes()).hexdigest(),
            'hef_sha256': sha256(hef).hexdigest()}


class HailoConductorBackend:
    """One worker, one precompiled tile. Drain Conductor before releasing the device."""

    engines = 1

    def __init__(
        self,
        pack: Path,
        *,
        device_id: str | None = None,
        timeout_ms: int = DEFAULT_HAILO_TIMEOUT_MS,
        rt: Any = None,
    ):
        if timeout_ms <= 0:
            raise ValueError('timeout_ms must be positive')
        self.pack = Path(pack)
        self.device_id = device_id
        self.timeout_ms = int(timeout_ms)
        self._rt = rt
        self._active = Lock()

    @contextmanager
    def resident(self, weights: np.ndarray, engine: int, slot: int) -> Iterator[ProjectFn]:
        if engine != 0 or slot != 0:
            raise ValueError('engine or slot out of range')
        _check_weights(weights)
        if not self._active.acquire(blocking=False):
            raise RuntimeError('tile is already resident')
        try:
            devices = usb_devices(rt=self._rt) if self._rt is not None else usb_devices()
            if not devices:
                raise HailoUnavailable('no Hailo USB device detected')
            device_id = self.device_id
            if device_id is None and len(devices) == 1:
                device_id = devices[0]
            if device_id not in devices:
                raise HailoUnavailable(f'select one USB device by device_id: {devices}')
            hef = (self.pack / 'tile.hef').read_bytes()
            if json.loads((self.pack / 'tile.json').read_text()) != tile_manifest(weights, hef):
                raise ValueError('weights or HEF do not match Hailo-10H pack')
            rt = self._rt if self._rt is not None else runtime()
            with rt.VDevice(device_ids=[device_id]) as device:
                model = device.create_infer_model(hef)
                model.set_batch_size(1)
                if len(model.inputs) != 1 or len(model.outputs) != 1:
                    raise ValueError('expected exactly one input and one output')
                inp, out = model.input(), model.output()
                for stream in (inp, out):
                    if tuple(stream.shape) not in ((WIDTH,), (1, 1, WIDTH)):
                        raise ValueError(f'invalid tile stream shape: {stream.shape}')
                    # HailoRT applies the HEF's quantization parameters, not the CPU estimator's.
                    stream.set_format_type(rt.FormatType.FLOAT32)
                x = np.empty(inp.shape, dtype=np.float32)
                y = np.empty(out.shape, dtype=np.float32)
                timeout_ms = self.timeout_ms
                with model.configure() as configured:
                    binding = configured.create_bindings({inp.name: x}, {out.name: y})
                    alive = True

                    def project(query):
                        nonlocal alive
                        if not alive:
                            raise RuntimeError('projection used after close or failed inference')
                        _check_query(query)
                        x.reshape(WIDTH)[:] = query
                        y.fill(np.nan)  # Never accept a stale or partially written score row.
                        # A timeout may leave work in flight. Never reuse its buffers.
                        alive = False
                        configured.run([binding], timeout=timeout_ms)
                        with np.errstate(over='ignore'):
                            scores = y.reshape(WIDTH).astype(np.float16)
                        if not np.isfinite(scores).all():
                            raise ValueError('invalid Hailo scores')
                        alive = True
                        return scores

                    try:
                        yield project
                    finally:
                        alive = False
        finally:
            self._active.release()


def read_linux_cma_bytes(root: Path = Path('/')) -> tuple[int | None, int | None]:
    """Return (cma_total_bytes, cma_free_bytes) from /proc/meminfo, or (None, None)."""
    text = _read_text(root / 'proc/meminfo')
    if not text:
        return None, None
    total = free = None
    for line in text.splitlines():
        if line.startswith('CmaTotal:'):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                total = int(parts[1]) * 1024
        elif line.startswith('CmaFree:'):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                free = int(parts[1]) * 1024
    return total, free


def select_conductor_backend(
    requested: str = 'auto',
    *,
    pack: Path | None = None,
    device_id: str | None = None,
    ane_available: bool | None = None,
    hailo_available: bool | None = None,
    ane_cma_free_bytes: int | None = None,
    min_ane_cma_bytes: int = DEFAULT_MIN_ANE_CMA_BYTES,
    root: Path = Path('/'),
) -> BackendSelection:
    """Choose the Tier-2 Neural Conductor backend (`auto | ane | hailo-usb | cpu`).

    In `auto` mode:
    1. Prefer on-die Apple ANE when healthy and within CMA headroom.
    2. Otherwise select `hailo-usb` when an operational Hailo-10H USB device
       and policy pack are available on Linux aarch64/x86_64.
    3. Otherwise fall back cleanly to CPU.
    """
    if requested not in _VALID_BACKENDS:
        raise ValueError(f'unsupported conductor backend {requested!r}; expected one of {_VALID_BACKENDS}')
    if requested == 'cpu':
        return BackendSelection('cpu', 'cpu', 'explicit cpu backend')
    if requested == 'ane':
        return BackendSelection('ane', 'ane', 'explicit ane backend')
    if requested == 'hailo-usb':
        return BackendSelection('hailo-usb', 'hailo-usb', 'explicit hailo-usb backend', device_id=device_id)

    if ane_available is None:
        from .ane_runtime import ane_device_available
        ane_available = ane_device_available()
    if ane_cma_free_bytes is None and ane_available and min_ane_cma_bytes > 0:
        _, ane_cma_free_bytes = read_linux_cma_bytes(root)

    ane_cma_ok = (
        min_ane_cma_bytes <= 0
        or ane_cma_free_bytes is None
        or ane_cma_free_bytes >= min_ane_cma_bytes
    )
    if ane_available and ane_cma_ok:
        return BackendSelection('auto', 'ane', 'on-die Apple ANE available')

    if hailo_available is None:
        hailo_available = hailo_usb_available(root)
    if hailo_available and pack is not None:
        reason = ('Apple ANE CMA headroom exhausted; using hailo-usb'
                  if ane_available and not ane_cma_ok
                  else 'operational Hailo-10H USB device detected')
        return BackendSelection('auto', 'hailo-usb', reason, device_id=device_id)

    if ane_available and not ane_cma_ok:
        return BackendSelection('auto', 'cpu', 'Apple ANE CMA headroom exhausted and no hailo-usb pack; cpu fallback')
    return BackendSelection('auto', 'cpu', 'no hardware NPU conductor available; cpu fallback')


class ResilientProjector:
    """Fail-open Policy projector: guards verify budget and degrades to CPU on USB fault."""

    def __init__(
        self,
        policy: Policy,
        inner: ProjectFn,
        *,
        budget_ms: float = DEFAULT_VERIFY_BUDGET_MS,
        max_overruns: int = 3,
        backend_name: str = 'hailo-usb',
    ) -> None:
        if budget_ms <= 0:
            raise ValueError('budget_ms must be positive')
        if max_overruns < 1:
            raise ValueError('max_overruns must be >= 1')
        self.policy = policy
        self._inner = inner
        self.budget_ms = float(budget_ms)
        self.max_overruns = int(max_overruns)
        self.backend_name = backend_name
        self.degraded = False
        self.fallback_reason: str | None = None
        self.device_calls = 0
        self.cpu_fallback_calls = 0
        self._overrun_streak = 0

    def _cpu(self, query: np.ndarray) -> np.ndarray:
        self.cpu_fallback_calls += 1
        return self.policy.cpu(query).astype(np.float16)

    def _trip(self, reason: str) -> None:
        if not self.degraded:
            self.degraded = True
            self.fallback_reason = reason

    def __call__(self, query: np.ndarray) -> np.ndarray:
        _check_query(query)
        if self.degraded:
            return self._cpu(query)
        t0 = time.perf_counter_ns()
        try:
            scores = self._inner(query)
        except (TimeoutError, OSError, RuntimeError, HailoUnavailable, ValueError) as exc:
            self._trip(f'{self.backend_name} fault: {exc}')
            return self._cpu(query)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
        self.device_calls += 1
        if elapsed_ms > self.budget_ms:
            self._overrun_streak += 1
            if self._overrun_streak >= self.max_overruns:
                self._trip(
                    f'{self.backend_name} exceeded {self.budget_ms:.2f}ms verify budget '
                    f'({elapsed_ms:.2f}ms, {self._overrun_streak} consecutive)'
                )
        else:
            self._overrun_streak = 0
        return scores


@contextmanager
def open_conductor_project(
    policy: Policy,
    *,
    backend: str = 'auto',
    pack: Path | None = None,
    device_id: str | None = None,
    timeout_ms: int = 50,
    budget_ms: float = DEFAULT_VERIFY_BUDGET_MS,
    max_overruns: int = 3,
    fail_open: bool = True,
    rt: Any = None,
    ane_available: bool | None = None,
    hailo_available: bool | None = None,
    apple_backend_factory: Callable[[], Any] | None = None,
    root: Path = Path('/'),
) -> Iterator[tuple[ProjectFn, BackendSelection]]:
    """Open the selected Tier-2 Conductor projector (`auto | ane | hailo-usb | cpu`).

    When `fail_open=True`, any Hailo USB timeout, hot-unplug, or sustained budget
    overrun degrades cleanly to CPU without stalling the verifier or altering the
    committed token stream (0-ULP parity preserved).
    """
    hailo_ready = hailo_available if hailo_available is not None else (rt is not None or None)
    selection = select_conductor_backend(
        backend,
        pack=pack,
        device_id=device_id,
        ane_available=ane_available,
        hailo_available=hailo_ready,
        root=root,
    )
    if selection.selected == 'cpu':
        yield (lambda q: policy.cpu(q).astype(np.float16)), selection
        return

    if selection.selected == 'ane':
        if apple_backend_factory is not None:
            apple_backend = apple_backend_factory()
            with apple_backend.resident(policy.weights, 0, 0) as project:
                yield project, selection
            return
        if not (fail_open and backend == 'auto'):
            raise RuntimeError('Apple ANE backend requested without apple_backend_factory')
        has_hailo = hailo_ready if hailo_ready is not None else hailo_usb_available(root)
        if not (has_hailo and pack is not None):
            fallback = BackendSelection(backend, 'cpu', 'no Apple ANE backend factory; cpu fallback')
            yield (lambda q: policy.cpu(q).astype(np.float16)), fallback
            return
        selection = BackendSelection(
            backend, 'hailo-usb', 'no Apple ANE backend factory; using hailo-usb', device_id=device_id,
        )

    # hailo-usb path
    if pack is None:
        if fail_open and backend == 'auto':
            fallback = BackendSelection(backend, 'cpu', 'hailo-usb requires a compiled policy pack; cpu fallback')
            yield (lambda q: policy.cpu(q).astype(np.float16)), fallback
            return
        raise HailoUnavailable('hailo-usb requires a compiled policy pack directory')

    with ExitStack() as stack:
        hailo = HailoConductorBackend(pack, device_id=device_id, timeout_ms=timeout_ms, rt=rt)
        try:
            raw_project = stack.enter_context(hailo.resident(policy.weights, 0, 0))
        except (HailoUnavailable, OSError, FileNotFoundError) as exc:
            if not fail_open:
                raise
            resolved = BackendSelection(backend, 'cpu', f'hailo-usb unavailable ({exc}); cpu fallback')
            project: ProjectFn = lambda q: policy.cpu(q).astype(np.float16)
        else:
            resolved = selection
            project = (
                ResilientProjector(
                    policy, raw_project, budget_ms=budget_ms, max_overruns=max_overruns,
                    backend_name='hailo-usb',
                )
                if fail_open else raw_project
            )
        yield project, resolved
