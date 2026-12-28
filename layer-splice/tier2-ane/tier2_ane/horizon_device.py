"""One constant matvec per bank, with a dense fp16 row at the start of each surface."""

from __future__ import annotations

import ctypes as ct
import os
import struct
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .ane_compiler import make_blobfile
from .ane_runtime import _LibANEBinding, _PreparedStage, find_libane_python
from .backend import ProjectFn, _check_query, _check_weights
from .horizon import WIDTH

MIL = '''program(1.3)
[buildInfo = dict<string, string>({})]
{
  func main<ios18>(tensor<fp16, [1, 256]> x) {
    bool f = const()[name = string("f"), val = bool(false)];
    tensor<fp16, [256, 256]> w = const()[name = string("w"),
      val = tensor<fp16, [256, 256]>(BLOBFILE(path = string("@model_path/weights.bin"), offset = uint64(64)))];
    tensor<fp16, [1, 256]> y = matmul(transpose_x = f, transpose_y = f, x = x, y = w)[name = string("y")];
  } -> (y);
}
'''

_LINUX_SUFFIX = {'H17': 'hwx', 'H18G': 'anep'}


def emit(root: Path, weights: np.ndarray, target: str, compiler: Path) -> Path:
    """Emit only the two chip-native Linux formats or the source for Apple's compiler."""
    _check_weights(weights)
    if target not in ('macos', 'H17', 'H18G'):
        raise ValueError(f'unsupported emit target {target!r}')
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    mil = root / 'model.mil'
    mil.write_text(MIL)
    blob = bytearray(make_blobfile(weights))
    struct.pack_into('<II', blob, 0, 1, 2)
    (root / 'weights.bin').write_bytes(blob)
    if target == 'macos':
        return mil
    suffix = _LINUX_SUFFIX[target]
    out = root / 'compiled'
    args = [os.fspath(compiler), '--target', target, '--mil', mil, '--model-root', root, '--output', out]
    if target == 'H18G':
        # libane_h18res converts the compiler's embedded vector into a writable input at retain.
        seed = root / 'seed.fp16'
        seed.write_bytes(bytes(WIDTH * 2))
        args.extend(['--input', seed])
    subprocess.run(args, check=True, timeout=60)
    program = out / f'program-0.{suffix}'
    if not program.is_file():
        raise RuntimeError(f'compiler did not produce {program}')
    return program


class AppleConductorBackend:
    """H17, dual/single H18G, and macOS single-stream conductor backends."""

    def __init__(
        self,
        target: str,
        root: Path,
        compiler: Path,
        dylib: Path,
        *,
        dual: bool = False,
        pack: Path | None = None,
    ) -> None:
        if target not in ('macos', 'H17', 'H18G'):
            raise ValueError(f'unsupported apple target {target!r}')
        if target != 'H18G' and dual:
            raise ValueError('--dual applies only to H18G')
        if pack is not None and target == 'macos':
            raise ValueError('precompiled packs require a Linux backend')
        self.engines = 2 if dual else 1
        self.target = target
        self.root = root
        self.compiler = compiler
        self.dylib = dylib
        self.pack = pack
        self._active: set[tuple[int, int]] = set()

    @contextmanager
    def _program(self, weights, engine, slot):
        if self.pack is None:
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            with TemporaryDirectory(dir=self.root) as work:
                yield emit(Path(work) / 'tile', weights, self.target, self.compiler)
            return
        tile = self.pack / str(engine)
        if slot:
            tile /= str(slot)
        _check_weights(weights)
        packed = np.fromfile(tile / 'weights.bin', dtype='<f2', offset=128)
        if not np.array_equal(packed, weights.ravel()):
            raise ValueError(f'weights do not match pack at {tile}')
        program = tile / 'compiled' / f'program-0.{_LINUX_SUFFIX[self.target]}'
        if not program.is_file():
            raise FileNotFoundError(program)
        yield program

    @contextmanager
    def resident(self, weights: np.ndarray, engine: int, slot: int) -> Iterator[ProjectFn]:
        if not 0 <= engine < self.engines or slot < 0:
            raise ValueError('engine or slot out of range')
        key = (engine, slot)
        if key in self._active:
            raise RuntimeError(f'engine {engine} slot {slot} is already resident')
        self._active.add(key)
        try:
            with self._program(weights, engine, slot) as program:
                projection = (mac_projection(program, self.dylib) if self.target == 'macos'
                              else linux_projection(program, engine))
                with projection as inner:
                    alive = True

                    def project(x):
                        if not alive:
                            raise RuntimeError('projection used after close')
                        _check_query(x)
                        return inner(x)

                    yield project
        finally:
            alive = False
            self._active.remove(key)


@contextmanager
def linux_projection(program: Path, device: int):
    library = find_libane_python()
    if library is None:
        raise RuntimeError('set LIBANE_PYTHON_SO to the ABI-3/H18-resident build')
    binding = _LibANEBinding(library, device)
    # The H17 HWX __FVMLIB output reserves 128 KiB even for the 512-byte logical row.
    output_bytes = 0x20000 if program.suffix == '.hwx' else 0x4000
    stage = _PreparedStage(binding, program, 0x4000, output_bytes)

    def project(x):
        stage.in_view[:] = x
        stage.run()
        return stage.out_view.copy()  # The next submit reuses the DMA staging buffer.

    try:
        yield project
    finally:
        stage.close()


@contextmanager
def mac_projection(mil: Path, dylib: Path):
    lib = ct.CDLL(os.fspath(dylib.resolve()))
    lib.horizon_open.argtypes = [ct.c_char_p, ct.c_char_p]
    lib.horizon_open.restype = ct.c_void_p
    vector = np.ctypeslib.ndpointer(dtype=np.float16, shape=(WIDTH,), flags='C_CONTIGUOUS')
    lib.horizon_eval.argtypes = [ct.c_void_p, vector, vector]
    lib.horizon_eval.restype = ct.c_int
    lib.horizon_close.argtypes = [ct.c_void_p]
    lib.horizon_close.restype = None
    handle = lib.horizon_open(os.fsencode(mil), os.fsencode(mil.with_name('weights.bin')))
    if not handle:
        raise RuntimeError('Apple ANE compile/load failed')

    def project(x):
        scores = np.empty(WIDTH, dtype=np.float16)
        if lib.horizon_eval(handle, x, scores):
            raise RuntimeError('Apple ANE evaluation failed')
        return scores

    try:
        yield project
    finally:
        lib.horizon_close(handle)


@contextmanager
def mac_mlp(mil: Path, dylib: Path, net):
    """One retained request. Views are valid only while locked and before the next submit."""
    lib = ct.CDLL(os.fspath(dylib.resolve()))
    lib.horizon_open_sized.argtypes = [ct.c_char_p, ct.c_char_p, ct.c_size_t, ct.c_size_t]
    lib.horizon_open_sized.restype = ct.c_void_p
    lib.horizon_lock.argtypes = [ct.c_void_p, ct.c_int, ct.c_size_t]
    lib.horizon_lock.restype = ct.c_void_p
    lib.horizon_unlock.argtypes = [ct.c_void_p, ct.c_int]
    lib.horizon_run.argtypes = [ct.c_void_p]
    lib.horizon_close.argtypes = [ct.c_void_p]
    lib.horizon_close.restype = None
    shapes = (net.shape, (net.rows, net.weights[-1].shape[1]))
    sizes = [r * c * 2 for r, c in shapes]
    handle = lib.horizon_open_sized(os.fsencode(mil), os.fsencode(mil.with_name('weights.bin')), *sizes)
    if not handle:
        raise RuntimeError('Apple ANE MLP compile/load failed')

    @contextmanager
    def surface(output):
        size = sizes[output]
        ptr = lib.horizon_lock(handle, output, size)
        if not ptr:
            raise RuntimeError('IOSurface lock failed')
        try:
            array = np.frombuffer((ct.c_char * size).from_address(ptr), np.float16).reshape(shapes[output])
            array.flags.writeable = not output
            yield array
        finally:
            if lib.horizon_unlock(handle, output):
                raise RuntimeError('IOSurface unlock failed')

    def project(suffix):
        with surface(False) as x:
            net.inputs(suffix, out=x)
        if lib.horizon_run(handle):
            raise RuntimeError('Apple ANE MLP evaluation failed')
        return surface(True)

    try:
        yield project
    finally:
        lib.horizon_close(handle)
