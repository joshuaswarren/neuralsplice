"""One resident Hailo-10H HEF. No vendor imports or device allocation at package load."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from threading import Lock

import numpy as np

from .backend import ProjectFn, _check_query, _check_weights
from .horizon import WIDTH


class HailoUnavailable(RuntimeError):
    """The optional runtime or the requested device is unavailable."""


def runtime():
    try:
        import hailo_platform as rt
    except Exception as exc:  # Includes missing native library and wheel/ABI mismatches.
        raise HailoUnavailable(f'cannot load HailoRT: {exc}') from exc
    version = getattr(rt, '__version__', 'unknown')
    if version.split('.')[:2] not in (['5', '3'], ['5', '5']):
        raise HailoUnavailable(f'expected HailoRT 5.3.x or 5.5.x, got {version}')
    return rt


def usb_devices() -> list[str]:
    rt = runtime()
    try:
        return [d for d in rt.Device.scan() if d.startswith('usb/')]
    except Exception as exc:
        raise HailoUnavailable(f'HailoRT scan failed: {exc}') from exc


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

    def __init__(self, pack: Path, *, device_id: str | None = None):
        self.pack = pack
        self.device_id = device_id
        self._active = Lock()

    @contextmanager
    def resident(self, weights: np.ndarray, engine: int, slot: int) -> Iterator[ProjectFn]:
        if engine != 0 or slot != 0:
            raise ValueError('engine or slot out of range')
        _check_weights(weights)
        if not self._active.acquire(blocking=False):
            raise RuntimeError('tile is already resident')
        try:
            devices = usb_devices()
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
            rt = runtime()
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
                        configured.run([binding], timeout=1000)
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
