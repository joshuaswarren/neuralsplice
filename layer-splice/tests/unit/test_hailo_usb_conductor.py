"""CPU-only unit tests for portable hailo-usb Tier-2 Neural Conductor support."""

from __future__ import annotations

import ctypes
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tier2-ane'))
from tier2_ane.conductor import Conductor, LiveStats, Policy  # noqa: E402
from tier2_ane.hailo import (  # noqa: E402
    DEFAULT_MIN_ANE_CMA_BYTES,
    FakeHailoRuntime,
    HailoConductorBackend,
    HailoUnavailable,
    ResilientProjector,
    _NativeInferModel,
    _NativeVDevice,
    compile_hailo_shim,
    discover_hailo_usb,
    find_libhailort,
    hailo_usb_available,
    libhailort_version,
    open_conductor_project,
    scan_usb_devices_c,
    select_conductor_backend,
    tile_manifest,
)
from tier2_ane.horizon import WIDTH  # noqa: E402

PROMPT = [3, 7, 8, 21, 4, 7, 8, 22, 3, 7, 8, 23, 4, 7, 8, 24, 3, 7, 8, 25, 9, 9, 9, 9]


def _write_usb_node(
    root: Path,
    port: str,
    *,
    vid: str,
    pid: str,
    bus: int = 2,
    dev: int = 5,
    speed: str = '10000',
    product: str = 'UGen300',
    manufacturer: str = 'ASUS',
    create_devnode: bool = True,
) -> Path:
    node = root / 'sys/bus/usb/devices' / port
    node.mkdir(parents=True, exist_ok=True)
    (node / 'idVendor').write_text(f'{vid}\n')
    (node / 'idProduct').write_text(f'{pid}\n')
    (node / 'busnum').write_text(f'{bus}\n')
    (node / 'devnum').write_text(f'{dev}\n')
    (node / 'speed').write_text(f'{speed}\n')
    (node / 'product').write_text(f'{product}\n')
    (node / 'manufacturer').write_text(f'{manufacturer}\n')
    if create_devnode:
        devnode = root / f'dev/bus/usb/{bus:03d}/{dev:03d}'
        devnode.parent.mkdir(parents=True, exist_ok=True)
        devnode.write_bytes(b'')
    return node


def _make_pack(pack: Path, policy: Policy, hef: bytes = b'fake-hef') -> Path:
    pack.mkdir(parents=True, exist_ok=True)
    (pack / 'tile.hef').write_bytes(hef)
    (pack / 'tile.json').write_text(json.dumps(tile_manifest(policy.weights, hef)))
    return pack


@pytest.mark.parametrize('arch', ['aarch64', 'x86_64'])
def test_discover_hailo_usb_on_arm_and_x86_linux(tmp_path: Path, arch: str):
    _write_usb_node(tmp_path, 'usb2', vid='1d6b', pid='0003', product='xHCI Host', create_devnode=False)
    _write_usb_node(tmp_path, '2-1', vid='046d', pid='c52b', product='Logitech Receiver', create_devnode=False)
    _write_usb_node(tmp_path, '2-3', vid='0b05', pid='1d6f', bus=2, dev=5, speed='10000', product='UGen300')
    (tmp_path / 'sys/bus/usb/devices/2-3:1.0').mkdir()

    found = discover_hailo_usb(tmp_path, machine=arch)
    assert len(found) == 1
    dev = found[0]
    assert dev.device_id == 'usb/002:005'
    assert dev.sysfs_port == '2-3'
    assert dev.vid_pid == '0b05:1d6f'
    assert dev.arch == 'HAILO10H'
    assert dev.speed_mbps == 10000
    assert dev.speed_label == '10000M'
    assert dev.state == 'operational'
    assert dev.machine == arch
    assert dev.accessible is True


def test_discover_hailo_usb_loader_state_and_5000m_link(tmp_path: Path):
    _write_usb_node(tmp_path, '2-4', vid='0b05', pid='1d6f', bus=2, dev=9, speed='5000',
                    product='UGen300 USB Loader')
    _write_usb_node(tmp_path, '3-1', vid='3401', pid='1000', bus=3, dev=2, speed='20000',
                    product='Hailo-10H USB Accelerator', manufacturer='Hailo', create_devnode=False)

    found = discover_hailo_usb(tmp_path, machine='x86_64')
    by_id = {d.device_id: d for d in found}
    assert by_id['usb/002:009'].state == 'loader'
    assert by_id['usb/002:009'].speed_label == '5000M'
    assert by_id['usb/003:002'].state == 'operational'
    assert by_id['usb/003:002'].speed_label == '20000M'
    assert by_id['usb/003:002'].accessible is False
    assert hailo_usb_available(tmp_path, check_runtime=False) is False


def test_libhailort_c_loader_version_and_scan_without_hardware(monkeypatch, tmp_path: Path):
    fake_so = tmp_path / 'libhailort.so.5.3.0'
    fake_so.write_bytes(b'')
    monkeypatch.setenv('HAILORT_LIBRARY', str(fake_so))
    assert find_libhailort() == fake_so

    class _FakeCLib:
        def hailo_get_library_version(self, ver_ptr):
            ver = ver_ptr._obj
            ver.major, ver.minor, ver.revision = 5, 3, 0
            return 0

        def hailo_scan_devices(self, params, ids_arr, length_ptr):
            assert params is None
            for i, dev_id in enumerate((b'0000:01:00.0', b'usb/002:005', b'usb/003:001')):
                ids_arr[i].id = dev_id
            length_ptr._obj.value = 3
            return 0

    fake_lib = _FakeCLib()
    monkeypatch.setattr(ctypes, 'CDLL', lambda path: fake_lib)
    assert libhailort_version(fake_so) == '5.3.0'
    assert scan_usb_devices_c(fake_so) == ['usb/002:005', 'usb/003:001']

    # Unsupported library version is rejected cleanly.
    fake_lib.hailo_get_library_version = lambda vp: (
        setattr(vp._obj, 'major', 4) or setattr(vp._obj, 'minor', 20) or 0
    )
    with pytest.raises(HailoUnavailable, match='5.3'):
        libhailort_version(fake_so)


def test_missing_libhailort_does_not_break_import_or_discovery(monkeypatch, tmp_path: Path):
    monkeypatch.setenv('HAILORT_LIBRARY', str(tmp_path / 'missing.so'))
    monkeypatch.setattr('tier2_ane.hailo._LIBHAILORT_SEARCH_DIRS', (tmp_path,))
    monkeypatch.setattr('tier2_ane.hailo.ctypes.util.find_library', lambda _name: None)
    assert find_libhailort() is None


def test_find_libhailort_ignores_relative_cwd_file(monkeypatch, tmp_path: Path):
    monkeypatch.delenv('HAILORT_LIBRARY', raising=False)
    monkeypatch.setattr('tier2_ane.hailo._LIBHAILORT_SEARCH_DIRS', ())
    (tmp_path / 'libhailort.so').write_bytes(b'not-a-real-lib')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr('tier2_ane.hailo.ctypes.util.find_library', lambda _name: 'libhailort.so')
    assert find_libhailort() is None


def test_backend_selection_auto_ane_hailo_cpu_and_cma_headroom(tmp_path: Path):
    policy = Policy(PROMPT)
    pack = _make_pack(tmp_path / 'pack', policy)

    # Default min_ane_cma_bytes == 0: DART-backed ANE (H17/H18) is NOT rejected on low CmaFree.
    assert DEFAULT_MIN_ANE_CMA_BYTES == 0
    sel = select_conductor_backend(
        'auto', pack=pack, ane_available=True, hailo_available=True,
        ane_cma_free_bytes=4 * 1024 * 1024,
    )
    assert sel.selected == 'ane'

    # Auto selects hailo-usb when ANE is absent.
    sel = select_conductor_backend('auto', pack=pack, ane_available=False, hailo_available=True)
    assert sel.selected == 'hailo-usb'

    # Explicit opt-in min_ane_cma_bytes > 0 still guards older CMA-backed ANE kernels.
    sel = select_conductor_backend(
        'auto', pack=pack, ane_available=True, hailo_available=True,
        ane_cma_free_bytes=4 * 1024 * 1024, min_ane_cma_bytes=16 * 1024 * 1024,
    )
    assert sel.selected == 'hailo-usb'
    assert 'cma' in sel.reason.lower()

    # Auto falls back to cpu when hailo pack is missing or hardware absent.
    assert select_conductor_backend('auto', pack=None, ane_available=False, hailo_available=True).selected == 'cpu'
    assert select_conductor_backend('auto', pack=pack, ane_available=False, hailo_available=False).selected == 'cpu'

    # Explicit modes.
    assert select_conductor_backend('cpu', pack=pack, ane_available=True, hailo_available=True).selected == 'cpu'
    assert select_conductor_backend('hailo-usb', pack=pack, ane_available=True, hailo_available=True).selected == 'hailo-usb'
    with pytest.raises(ValueError, match='backend'):
        select_conductor_backend('tpu')


def _simulate_exact_decode(policy: Policy, project, target_stream: list[int]) -> tuple[list[int], list[int]]:
    """Run Conductor with an exact greedy verifier; committed tokens must NEVER diverge."""
    class _FixedScorer:
        def start(self, history):
            return tuple(history[-3:])

        def finish(self, job, committed, limit):
            # Predict repeating motif regardless of exact match; verifier enforces 0-ULP parity.
            return tuple((committed[-1] + i + 1) % 32 for i in range(limit))

    committed_stream: list[int] = []
    widths: list[int] = []
    history = list(PROMPT)
    idx = 0
    draft: tuple[int, ...] = ()
    with Conductor(policy, project, {'bank': _FixedScorer()}) as c:
        while idx < len(target_stream):
            c.begin(history)
            if c.pending is not None:
                c.pending.result(timeout=2)
            # Exact verifier checks draft tokens against ground-truth target_stream.
            accepted = 0
            while accepted < len(draft) and idx + accepted < len(target_stream) and draft[accepted] == target_stream[idx + accepted]:
                accepted += 1
            if idx + accepted >= len(target_stream):
                step_committed = tuple(target_stream[idx:idx + accepted])
            else:
                step_committed = tuple(target_stream[idx:idx + accepted + 1])
            c.settle(step_committed, 0.2)
            committed_stream.extend(step_committed)
            history.extend(step_committed)
            idx += len(step_committed)
            if idx < len(target_stream):
                draft, decision = c.commit(step_committed, 0.2)
                widths.append(decision.width)
    return committed_stream, widths


def test_fake_hailo_runtime_matches_ane_policy_contract_and_zero_ulp_parity(tmp_path: Path):
    policy = Policy(PROMPT)
    pack = _make_pack(tmp_path / 'pack', policy)
    fake_rt = FakeHailoRuntime(policy.weights, device_ids=['usb/002:005'])

    x = policy.features(PROMPT, LiveStats())
    with open_conductor_project(
        policy, backend='hailo-usb', pack=pack, device_id='usb/002:005', rt=fake_rt,
    ) as (project, info):
        assert info.selected == 'hailo-usb'
        scores = project(x)
        assert scores.dtype == np.float16 and scores.shape == (WIDTH,)
        expected = policy.cpu(x).astype(np.float16)
        np.testing.assert_array_equal(scores, expected)
        assert policy.decide(scores) == policy.decide(expected)

        target_stream = [(i * 5 + 3) % 32 for i in range(48)]
        hailo_tokens, hailo_widths = _simulate_exact_decode(policy, project, target_stream)
        cpu_tokens, cpu_widths = _simulate_exact_decode(policy, policy.cpu, target_stream)
        assert hailo_tokens == cpu_tokens == target_stream
        assert hailo_widths == cpu_widths
        assert fake_rt.calls > 0


@pytest.mark.parametrize('fault_mode', ['timeout', 'unplug', 'overrun'])
def test_hailo_usb_fault_fails_open_to_cpu_with_zero_ulp_parity(tmp_path: Path, fault_mode: str):
    policy = Policy(PROMPT)
    pack = _make_pack(tmp_path / 'pack', policy)
    kwargs = {}
    budget_ms = 50.0
    if fault_mode == 'timeout':
        kwargs['timeout_after'] = 3
    elif fault_mode == 'unplug':
        kwargs['unplug_after'] = 3
    elif fault_mode == 'overrun':
        kwargs['latency_s'] = 0.004
        budget_ms = 0.5  # Strict verify budget: 4ms USB transfer trips overrun guard.

    fake_rt = FakeHailoRuntime(policy.weights, device_ids=['usb/002:005'], **kwargs)
    target_stream = [(i * 7 + 1) % 32 for i in range(32)]

    with open_conductor_project(
        policy, backend='hailo-usb', pack=pack, device_id='usb/002:005',
        budget_ms=budget_ms, max_overruns=2, fail_open=True, rt=fake_rt,
    ) as (project, info):
        assert info.selected == 'hailo-usb'
        assert isinstance(project, ResilientProjector)
        tokens, _ = _simulate_exact_decode(policy, project, target_stream)
        assert tokens == target_stream
        assert project.degraded is True
        assert project.fallback_reason is not None
        assert project.cpu_fallback_calls > 0


def test_hailo_shim_compiles_cleanly_when_sdk_headers_present(monkeypatch):
    """Compile-only + version ABI check (never touches USB devices or VDevice::create)."""
    lib_path = find_libhailort()
    if lib_path is None or not Path('/usr/include/hailo/infer_model.hpp').is_file():
        pytest.skip('HailoRT C++ headers or libhailort.so not installed')
    monkeypatch.setenv('HAILORT_LOGGER_PATH', 'NONE')
    shim_so = compile_hailo_shim(lib_path=lib_path)
    assert shim_so.is_file()
    lib = ctypes.CDLL(str(shim_so))
    major, minor, rev = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32()
    rc = lib.ns_hailo_version(ctypes.byref(major), ctypes.byref(minor), ctypes.byref(rev))
    assert rc == 0
    assert (major.value, minor.value) in ((5, 3), (5, 5))


@pytest.mark.parametrize('exc_cls', [OSError, FileNotFoundError])
def test_open_conductor_project_propagates_caller_exceptions_without_double_yield(tmp_path: Path, exc_cls):
    policy = Policy(PROMPT)
    pack = _make_pack(tmp_path / 'pack', policy)
    fake_rt = FakeHailoRuntime(policy.weights, device_ids=['usb/002:005'])

    with pytest.raises(exc_cls, match='caller boom'):
        with open_conductor_project(
            policy, backend='hailo-usb', pack=pack, device_id='usb/002:005',
            fail_open=True, rt=fake_rt,
        ) as (project, info):
            assert info.selected == 'hailo-usb'
            raise exc_cls('caller boom')


def test_open_conductor_project_auto_ane_without_factory_falls_through_to_hailo(tmp_path: Path):
    policy = Policy(PROMPT)
    pack = _make_pack(tmp_path / 'pack', policy)
    fake_rt = FakeHailoRuntime(policy.weights, device_ids=['usb/002:005'])

    with open_conductor_project(
        policy, backend='auto', pack=pack, device_id='usb/002:005',
        ane_available=True, hailo_available=True, apple_backend_factory=None,
        fail_open=True, rt=fake_rt,
    ) as (project, info):
        assert info.selected == 'hailo-usb'
        x = policy.features(PROMPT, LiveStats())
        np.testing.assert_array_equal(project(x), policy.cpu(x).astype(np.float16))
        assert fake_rt.calls == 1


def test_native_configured_infer_model_rejects_run_after_close_no_uaf():
    class _FakeShim:
        def __init__(self):
            self.run_calls = 0
            self.closed = 0

        def ns_hailo_open(self, *_args):
            return 0x1234

        def ns_hailo_get_shapes(self, _handle, in_hwc, out_hwc):
            in_hwc[0], in_hwc[1], in_hwc[2] = 1, 1, WIDTH
            out_hwc[0], out_hwc[1], out_hwc[2] = 1, 1, WIDTH
            return 0

        def ns_hailo_run(self, *_args):
            self.run_calls += 1
            return 0

        def ns_hailo_close(self, _handle):
            self.closed += 1

    shim = _FakeShim()
    fake_owner = type('_Owner', (), {'_load_shim': lambda self: shim})()
    with _NativeVDevice(fake_owner, ['usb/002:005']) as vdev:
        model = vdev.create_infer_model(b'fake-hef')
        configured = model.configure()
        x = np.zeros((1, 1, WIDTH), dtype=np.float32)
        y = np.zeros((1, 1, WIDTH), dtype=np.float32)
        binding = configured.create_bindings({'query': x}, {'scores': y})
        configured.run([binding], timeout=50)
        assert shim.run_calls == 1

    assert shim.closed == 1
    with pytest.raises(RuntimeError, match='infer model closed'):
        configured.run([binding], timeout=50)
    assert shim.run_calls == 1


@pytest.mark.parametrize(('err_msg', 'expected_exc'), [
    (b'invalid tile stream shape: in=(2,2,256) out=(1,1,256)', ValueError),
    (b'expected exactly one input and one output', ValueError),
    (b'unexpected float32 frame bytes: in=512 out=1024 expected=1024', ValueError),
    (b'input set_buffer: HAILO_INTERNAL_FAILURE (1)', HailoUnavailable),
    (b'VDevice::create: HAILO_DEVICE_IN_USE (8)', HailoUnavailable),
])
def test_native_infer_model_error_classification(err_msg: bytes, expected_exc):
    class _FailShim:
        def ns_hailo_open(self, _dev, _hef, _sz, _w, err_buf, err_len):
            err_buf.value = err_msg[:err_len.value - 1]
            return 0

    with pytest.raises(expected_exc):
        _NativeInferModel(_FailShim(), 'usb/002:005', b'fake-hef')
