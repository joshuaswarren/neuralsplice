"""Hardware-free HailoRT contract tests and held-out policy replay."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import socket
import struct
import sys
import threading
import time
from unittest.mock import MagicMock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tier2-ane'))
import hailo_policy as replay  # noqa: E402
import hailo_spark as spark  # noqa: E402
from tier2_ane.ane_runtime import Tier2NeuralEngine  # noqa: E402
from tier2_ane.coda import CODA_KV_FEAT_DIM, CODA_KV_PAGES, featurize_kv_pages, score_pages_via_hub  # noqa: E402
from tier2_ane.conductor import Conductor, LiveStats, Policy  # noqa: E402
from tier2_ane.hailo import (  # noqa: E402
    CMD_INFER,
    CMD_LIST,
    CMD_LOAD,
    CMD_WHISPER,
    HailoConductorBackend,
    HailoHubClient,
    HailoHubRuntime,
    HailoUnavailable,
    hailo_hub_available,
    runtime as hailo_runtime,
    tile_manifest,
    usb_devices,
)
from tier2_ane.horizon import WIDTH  # noqa: E402
from tier2_ane.model import TemporalNeuralController  # noqa: E402
from tier2_ane.shm_bridge import TIER2_BACKEND_HAILO_10H_USB  # noqa: E402

USB = 'usb/002:013'
PROMPT = [4, 8, 12, 9] * 4


@pytest.fixture
def rt(monkeypatch):
    sdk = MagicMock(__version__='5.5.0')
    sdk.Device.scan.return_value = ['0000:01:00.0', USB]
    monkeypatch.setitem(sys.modules, 'hailo_platform', sdk)
    return sdk


def test_detection_never_substitutes_cpu_or_pcie(rt, tmp_path, monkeypatch):
    rt.Device.scan.return_value = ['0000:01:00.0']
    backend = HailoConductorBackend(tmp_path)
    with pytest.raises(HailoUnavailable, match='no Hailo USB'), backend.resident(Policy(PROMPT).weights, 0, 0):
        pytest.fail('unexpected projection')
    rt.Device.scan.side_effect = OSError('driver')
    with pytest.raises(HailoUnavailable, match='driver'):
        usb_devices()
    rt.__version__ = '4.23.0'
    with pytest.raises(HailoUnavailable, match='5.3'):
        usb_devices()
    monkeypatch.setitem(sys.modules, 'hailo_platform', None)
    with pytest.raises(HailoUnavailable, match='cannot load'):
        usb_devices()
    rt.VDevice.assert_not_called()


@pytest.fixture
def tile(rt, tmp_path):
    policy = Policy(PROMPT)
    (tmp_path / 'tile.hef').write_bytes(b'test')
    (tmp_path / 'tile.json').write_text(json.dumps(tile_manifest(policy.weights, b'test')))
    device = rt.VDevice.return_value.__enter__.return_value
    model = device.create_infer_model.return_value
    inp, out = model.input.return_value, model.output.return_value
    inp.name, out.name = 'query', 'scores'
    inp.shape = out.shape = (1, 1, WIDTH)
    model.inputs, model.outputs = [inp], [out]
    configured = model.configure.return_value.__enter__.return_value
    configured.create_bindings.side_effect = lambda inputs, outputs: (inputs['query'], outputs['scores'])

    def run(bindings, timeout):
        assert len(bindings) == 1 and timeout > 0
        x, y = bindings[0]
        assert x.dtype == y.dtype == np.float32
        y[:] = x @ policy.weights.astype(np.float32)

    configured.run.side_effect = run
    return HailoConductorBackend(tmp_path), policy, model, configured


def test_resident_conductor_lifecycle(rt, tile):
    backend, policy, model, configured = tile
    x = policy.features(PROMPT, LiveStats())
    with backend.resident(policy.weights, 0, 0) as project:
        with pytest.raises(RuntimeError, match='already resident'), backend.resident(policy.weights, 0, 0):
            pytest.fail('double bind')
        for invalid in (x[:-1], x.astype(np.float32), np.full_like(x, np.nan)):
            with pytest.raises(ValueError, match='query'):
                project(invalid)
        scores = project(x)
        project(x * 0)
        assert scores.dtype == np.float16 and scores.flags.owndata
        np.testing.assert_array_equal(scores, policy.cpu(x).astype(np.float16))
        with Conductor(policy, project) as worker:
            worker.begin(PROMPT)
            worker.pending.result(timeout=2)
            assert worker.commit([1], 0.5)[1] == policy.decide(scores)
    rt.VDevice.assert_called_once_with(device_ids=[USB])
    model.set_batch_size.assert_called_once_with(1)
    configured.create_bindings.assert_called_once()
    for stream in model.inputs + model.outputs:
        stream.set_format_type.assert_called_once_with(rt.FormatType.FLOAT32)
    model.configure.return_value.__exit__.assert_called_once()
    rt.VDevice.return_value.__exit__.assert_called_once()
    with pytest.raises(RuntimeError, match='after close'):
        project(x)


def test_reject_stale_pack_bad_shapes_and_poison_timeout(rt, tile, tmp_path):
    backend, policy, model, configured = tile
    w = policy.weights
    for bad, engine, slot in ((-w, 0, 0), (w, 1, 0), (w, 0, 1), (w.astype('f'), 0, 0)):
        with pytest.raises(ValueError), backend.resident(bad, engine, slot):
            pytest.fail('invalid bind')
    (tmp_path / 'tile.hef').write_bytes(b'changed')
    with pytest.raises(ValueError, match='HEF'), backend.resident(w, 0, 0):
        pytest.fail('wrong HEF')
    rt.VDevice.assert_not_called()
    (tmp_path / 'tile.hef').write_bytes(b'test')
    model.outputs[0].shape = (16, 16)
    with pytest.raises(ValueError, match='shape'), backend.resident(w, 0, 0):
        pytest.fail('wrong layout')
    model.outputs[0].shape = (WIDTH,)
    configured.run.side_effect = TimeoutError
    with backend.resident(w, 0, 0) as project:
        with pytest.raises(TimeoutError):
            project(w[0])
        with pytest.raises(RuntimeError, match='failed inference'):
            project(w[0])
    configured.run.side_effect = None  # Returns without writing the output.
    with backend.resident(w, 0, 0) as project:
        with pytest.raises(ValueError, match='invalid Hailo scores'):
            project(w[0])


def test_int8_replay_decisions_and_negative_controls():
    policy, calibration, evaluation = replay.dataset()
    assert len(calibration) == 4263 and len(evaluation) == 2681
    project = replay.int8_projection(policy.weights, calibration)
    report = replay.compare(policy, evaluation, project)
    assert report['passed'], report
    assert 'projection_us' not in report
    bad = replay.compare(policy, evaluation[:10], lambda x: x * 0)
    assert not bad['passed'] and bad['decision_agreement'] < 1
    with pytest.raises(ValueError, match='invalid policy'):
        replay.compare(policy, evaluation[:1], lambda x: x * np.nan)


def test_compile_contract_and_onnx_orientation(tmp_path, monkeypatch):
    pytest.importorskip('onnx')
    from onnx.reference import ReferenceEvaluator

    sdk = MagicMock()
    monkeypatch.setitem(sys.modules, 'hailo_sdk_client', sdk)
    runner = sdk.ClientRunner.return_value
    runner.compile.return_value = b'compiled'
    policy = Policy(PROMPT)
    x = policy.features(PROMPT, LiveStats())
    pack = tmp_path / 'pack'
    replay.compile_pack(pack, policy.weights, x[None, :])
    sdk.ClientRunner.assert_called_once_with(hw_arch='hailo10h')
    assert 'precision_mode=a8_w8' in runner.load_model_script.call_args.args[0]
    np.testing.assert_array_equal(runner.optimize.call_args.args[0], x.reshape(1, 1, 1, WIDTH))
    model = ReferenceEvaluator(str(pack / 'tile.onnx'))
    scores, = model.run(None, {'query': x.astype('f').reshape(1, WIDTH, 1, 1)})
    np.testing.assert_allclose(scores.ravel(), policy.cpu(x), atol=1e-5)
    assert json.loads((pack / 'tile.json').read_text()) == tile_manifest(policy.weights, b'compiled')


def test_spark_checks_device_link_not_just_hub(rt, tmp_path, monkeypatch):
    monkeypatch.setattr(spark.platform, 'machine', lambda: 'aarch64')
    monkeypatch.setattr(spark.platform, 'system', lambda: 'Linux')
    monkeypatch.setattr(spark.platform, 'freedesktop_os_release', lambda: {'ID': 'ubuntu'})
    monkeypatch.setattr(spark.subprocess, 'check_output', lambda *a, **kw: 'HailoRT-CLI version 5.3.0')
    rt.__version__ = '5.3.0'

    def put(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
        return path

    rule = 'udev/rules.d/51-hailo-usb-udev.rules'
    put('usr/lib/' + rule, 'SUBSYSTEM=="usb", ATTR{idVendor}=="0b05"')
    put('usr/bin/hailo_usb_loader', '').chmod(0o755)
    put('lib/firmware/hailo/hailo10h_usb/core-image-hailo-hailo10-usb-dongle.ext4', '')
    put('dev/bus/usb/002/013', '')
    usb = 'sys/bus/usb/devices/'
    put(usb + 'usb2/idVendor', '1d6b')
    put(usb + 'usb2/speed', '20000')
    assert spark.check(tmp_path)['issues']
    for name, value in dict(idVendor='0b05', idProduct='1d6f', busnum='2', devnum='13', speed='5000').items():
        put(usb + '2-3/' + name, value)
    assert '10/20 Gbps' in spark.check(tmp_path)['issues'][0]
    put(usb + '2-3/speed', '10000')
    assert not spark.check(tmp_path)['issues']
    put('etc/' + rule, '# masked usb')
    assert 'masked' in spark.check(tmp_path)['issues'][0]
    rt.Device.scan.return_value = ['usb/002:014']
    assert 'not visible' in spark.check(tmp_path)['issues'][-1]


def test_spark_cli_never_times_absent_hardware(monkeypatch, capsys):
    monkeypatch.setattr(sys, 'argv', ['hailo_spark.py', '--benchmark', 'pack'])
    monkeypatch.setattr(spark, 'check', lambda: dict(issues=['absent']))
    bench = MagicMock()
    monkeypatch.setattr(replay, 'benchmark', bench)
    assert spark.main() == 2
    assert json.loads(capsys.readouterr().out)['status'] == 'not-ready'
    bench.assert_not_called()
    monkeypatch.setattr(spark, 'check', lambda: dict(issues=[], ugen300={USB: {}}))
    bench.return_value = dict(passed=False)
    assert spark.main() == 1
    bench.assert_called_once_with(Path('pack'), USB)
    assert not json.loads(capsys.readouterr().out)['benchmark']['passed']


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        data = conn.recv(remaining)
        if not data:
            raise EOFError('short read')
        chunks.append(data)
        remaining -= len(data)
    return b''.join(chunks)


class _MockHailoHubServer:
    """In-process Unix-socket hailo-hub test double implementing the binary wire protocol."""

    def __init__(self, sock_path: Path, handlers: dict[str, callable] | None = None):
        self.sock_path = sock_path
        self.handlers = dict(handlers or {})
        self.loaded: dict[str, bytes] = {}
        self.calls: list[tuple[int, str, int]] = []
        self.delay_s: float = 0.0
        self.truncate_next: bool = False
        self.device_id: str = USB
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if sock_path.exists():
            sock_path.unlink()
        self._sock.bind(str(sock_path))
        self._sock.listen(32)
        self._sock.settimeout(0.05)
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> '_MockHailoHubServer':
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._sock.close()
        self.sock_path.unlink(missing_ok=True)

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()

    def _handle_conn(self, conn: socket.socket) -> None:
        with conn:
            try:
                hdr = _recv_exact(conn, 7)
                cmd, slot_len, payload_len = struct.unpack('<BHI', hdr)
                slot = _recv_exact(conn, slot_len).decode('utf-8')
                payload = _recv_exact(conn, payload_len)
            except (EOFError, OSError):
                return
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            with self._lock:
                self.calls.append((cmd, slot, len(payload)))
                truncate = self.truncate_next
                self.truncate_next = False
                if cmd == CMD_LIST:
                    slot_names = sorted(set(self.handlers) | set(self.loaded))
                    slots_meta = {
                        name: (
                            {'hef_sha256': hashlib.sha256(self.loaded[name]).hexdigest()}
                            if name in self.loaded
                            else {}
                        )
                        for name in slot_names
                    }
                    body = json.dumps({
                        'device_id': self.device_id,
                        'slots': slots_meta,
                    }).encode('utf-8')
                    status, infer_us = 0, 12
                elif cmd == CMD_LOAD:
                    if not slot or not payload:
                        status, body, infer_us = 2, b'invalid slot or payload', 0
                    else:
                        self.loaded[slot] = payload
                        status, body, infer_us = 0, f'loaded:{slot}'.encode('utf-8'), 450
                elif cmd == CMD_INFER:
                    fn = self.handlers.get(slot)
                    if fn is None and '@' in slot:
                        fn = self.handlers.get(slot.split('@', 1)[0])
                    if fn is None:
                        status, body, infer_us = 1, f'unknown slot: {slot}'.encode('utf-8'), 0
                    else:
                        try:
                            body = fn(payload)
                            status, infer_us = 0, 320
                        except Exception as exc:
                            status, body, infer_us = 3, str(exc).encode('utf-8'), 0
                elif cmd == CMD_WHISPER:
                    status, body, infer_us = 0, b'whisper-ok', 900
                else:
                    status, body, infer_us = 4, f'unknown cmd {cmd}'.encode('utf-8'), 0
            resp = struct.pack('<BII', status, len(body), infer_us) + body
            if truncate:
                resp = resp[:5]
            try:
                conn.sendall(resp)
            except OSError:
                pass


def test_hailo_hub_client_protocol_concurrency_and_errors(tmp_path: Path):
    sock_path = tmp_path / 'hailo-hub.sock'
    policy = Policy(PROMPT)
    w_f32 = policy.weights.astype(np.float32)

    def infer_tile(payload: bytes) -> bytes:
        x = np.frombuffer(payload, dtype='<f4')
        return (x @ w_f32).astype('<f4').tobytes()

    with _MockHailoHubServer(sock_path, {'tier2_tile': infer_tile}) as srv:
        client = HailoHubClient(sock_path, timeout_ms=500)
        assert hailo_hub_available(sock_path)

        status = client.hub_status()
        assert status['device_id'] == USB
        assert 'tier2_tile' in status['slots']

        load_out, load_us = client.hub_load('coda_kv_scorer', b'HEF-mock-bytes')
        assert load_out == b'loaded:coda_kv_scorer' and load_us == 450
        assert srv.loaded['coda_kv_scorer'] == b'HEF-mock-bytes'
        assert 'coda_kv_scorer' in client.hub_status()['slots']

        # Concurrent callers over one shared hub socket never corrupt frames.
        xs = [policy.features(PROMPT[i:] + PROMPT[:i], LiveStats()).astype(np.float32) for i in range(12)]

        def run_one(vec: np.ndarray) -> np.ndarray:
            raw, infer_us = client.hub_infer('tier2_tile', vec)
            assert infer_us == 320
            return np.frombuffer(raw, dtype='<f4').copy()

        with ThreadPoolExecutor(max_workers=6) as pool:
            outs = list(pool.map(run_one, xs))
        for vec, got in zip(xs, outs, strict=True):
            np.testing.assert_allclose(got, vec @ w_f32, atol=1e-5)

        # Error status from hub raises RuntimeError.
        with pytest.raises(RuntimeError, match='unknown slot'):
            client.hub_infer('missing_slot', b'\x00' * 16)

        # Truncated response raises RuntimeError.
        srv.truncate_next = True
        with pytest.raises(RuntimeError, match='truncated|closed'):
            client.hub_status()

        # Timeout raises TimeoutError.
        srv.delay_s = 0.25
        with pytest.raises(TimeoutError, match='timeout'):
            client.hub_status(timeout_ms=30)
        srv.delay_s = 0.0

    # Missing socket raises HailoUnavailable cleanly.
    assert not hailo_hub_available(sock_path)
    with pytest.raises(HailoUnavailable, match='cannot connect'):
        HailoHubClient(sock_path).hub_status()


def test_hailo_hub_runtime_transparent_conductor_and_tier2_worker_fallback(tmp_path: Path, monkeypatch):
    sock_path = tmp_path / 'hailo-hub.sock'
    policy = Policy(PROMPT)
    w_f32 = policy.weights.astype(np.float32)

    pack = tmp_path / 'pack'
    pack.mkdir()
    (pack / 'tile.hef').write_bytes(b'HEF-tile')
    (pack / 'tile.json').write_text(json.dumps(tile_manifest(policy.weights, b'HEF-tile')))

    def infer_tile(payload: bytes) -> bytes:
        x = np.frombuffer(payload, dtype='<f4')
        return (x @ w_f32).astype('<f4').tobytes()

    with _MockHailoHubServer(sock_path, {'tier2_tile': infer_tile}) as srv:
        monkeypatch.setenv('HAILO_HUB_SOCK', str(sock_path))
        rt = hailo_runtime()
        assert isinstance(rt, HailoHubRuntime)
        assert usb_devices() == [USB]

        # HailoConductorBackend transparently runs through hailo-hub and reloads when HEF changes.
        backend = HailoConductorBackend(pack, rt=rt)
        x = policy.features(PROMPT, LiveStats())
        with backend.resident(policy.weights, 0, 0) as project:
            scores = project(x)
            np.testing.assert_array_equal(scores, policy.cpu(x).astype(np.float16))
        tile_slot = f'tier2_tile@{hashlib.sha256(b"HEF-tile").hexdigest()[:16]}'
        other_slot = f'tier2_tile@{hashlib.sha256(b"HEF-other-client").hexdigest()[:16]}'
        tier2_slot = f'tier2_tile@{hashlib.sha256(b"HEF-tier2").hexdigest()[:16]}'

        # First open loads into content-addressed immutable slot bound to exact HEF SHA-256.
        assert sum(1 for cmd, _, _ in srv.calls if cmd == CMD_LOAD) == 1
        assert srv.loaded[tile_slot] == b'HEF-tile'

        # Re-opening with identical HEF bytes when hub reports matching hef_sha256 skips CMD_LOAD.
        with backend.resident(policy.weights, 0, 0) as project:
            scores = project(x)
            np.testing.assert_array_equal(scores, policy.cpu(x).astype(np.float16))
        assert sum(1 for cmd, _, _ in srv.calls if cmd == CMD_LOAD) == 1

        # Concurrent two-client regression: while Client A stays open, Client B loads different weights B;
        # Client A continues hitting A's immutable slot and NEVER receives B's outputs.
        srv.handlers[tile_slot] = infer_tile
        srv.handlers[other_slot] = lambda p: np.full(WIDTH, -7.0, dtype='<f4').tobytes()
        with backend.resident(policy.weights, 0, 0) as project_a:
            rt_b = HailoHubRuntime(sock_path)
            with rt_b.VDevice(device_ids=[USB]) as vdev_b:
                m_b = vdev_b.create_infer_model(b'HEF-other-client')
                with m_b.configure() as cfg_b:
                    out_b = np.empty((1, 1, WIDTH), dtype=np.float32)
                    cfg_b.run([cfg_b.create_bindings({'query': x.astype(np.float32)}, {'scores': out_b})])
                    np.testing.assert_allclose(out_b.reshape(-1), -7.0)
            # Client A is still open and must still get A's exact weights!
            scores_a = project_a(x)
            np.testing.assert_array_equal(scores_a, policy.cpu(x).astype(np.float16))
        assert srv.loaded[tile_slot] == b'HEF-tile'
        assert srv.loaded[other_slot] == b'HEF-other-client'

        # Tier2NeuralEngine(--backend hailo-usb) with a different HEF gets its own immutable slot.
        pkg = tmp_path / 'tier2_pkg'
        pkg.mkdir()
        ctrl = TemporalNeuralController(
            W1=policy.weights.T.astype(np.float32),
            W2=np.eye(WIDTH, dtype=np.float32),
            W3=np.eye(WIDTH, dtype=np.float32),
            feat_mean=np.zeros(8, dtype=np.float32),
            feat_std=np.ones(8, dtype=np.float32),
        )
        ctrl.enforce_invariants()
        ctrl.save(pkg / 'weights.npz')
        # Refresh tile.json for ctrl.W1.T (which enforces invariant row 255).
        ctrl_w1_f16 = np.ascontiguousarray(ctrl.W1.T, dtype=np.float16)
        (pkg / 'tile.hef').write_bytes(b'HEF-tier2')
        (pkg / 'tile.json').write_text(json.dumps(tile_manifest(ctrl_w1_f16, b'HEF-tier2')))
        srv.handlers[tier2_slot] = lambda p: (np.frombuffer(p, dtype='<f4') @ ctrl.W1.T).astype('<f4').tobytes()

        with Tier2NeuralEngine(pkg, backend='hailo-usb') as eng:
            assert eng.backend_kind == TIER2_BACKEND_HAILO_10H_USB
            assert srv.loaded[tier2_slot] == b'HEF-tier2'
            logits, exec_us, jobs = eng.forward_vector(x.astype(np.float32))
            assert jobs == 1 and exec_us >= 0.0 and logits.shape == (8,)
            ref_logits, _ = ctrl.forward_raw(x.astype(np.float32)[None, :], quantize_fp16=False)
            np.testing.assert_allclose(logits, ref_logits[0], atol=1e-2)

    # When HAILO_HUB_SOCK points to a missing socket, runtime() falls back cleanly.
    monkeypatch.setenv('HAILO_HUB_SOCK', str(tmp_path / 'absent.sock'))
    sdk = MagicMock(__version__='5.3.0')
    monkeypatch.setitem(sys.modules, 'hailo_platform', sdk)
    assert hailo_runtime() is sdk


def test_coda_hub_sparse_kv_scoring_over_shared_hub(tmp_path: Path):
    sock_path = tmp_path / 'hailo-hub.sock'
    rng = np.random.default_rng(11)
    page_feats = featurize_kv_pages(
        rng.standard_normal((100, WIDTH), dtype=np.float32),
        rng.standard_normal((4, WIDTH), dtype=np.float32),
        context_tokens=65536,
    )
    assert page_feats.shape == (100, CODA_KV_FEAT_DIM)

    # Mock scorer sums the first 4 channels per page across each 64-page batch.
    def infer_coda(payload: bytes) -> bytes:
        arr = np.frombuffer(payload, dtype='<f4').reshape(1, CODA_KV_PAGES, 1, CODA_KV_FEAT_DIM)
        scores = arr[..., :4].sum(axis=-1, keepdims=True)
        return scores.astype('<f4').tobytes()

    with _MockHailoHubServer(sock_path, {'coda_kv_scorer': infer_coda}) as srv:
        client = HailoHubClient(sock_path)
        scores, total_us = score_pages_via_hub(client, page_feats)
        assert scores.shape == (100,)
        assert total_us == 640  # 2 batches of 64 pages (100 pages -> 2 USB calls)
        np.testing.assert_allclose(scores, page_feats[:, :4].sum(axis=1), atol=1e-5)
        assert sum(1 for cmd, slot, _ in srv.calls if cmd == CMD_INFER and slot == 'coda_kv_scorer') == 2


def test_export_all_onnx_and_compile_all_with_hub_load(tmp_path: Path, monkeypatch):
    pytest.importorskip('onnx')

    staging = tmp_path / 'staging'
    report = replay.export_all_onnx(staging)
    assert set(report['models']) == {'tier2_tile', 'coda_kv_scorer', 'tier2_temporal_arbiter'}

    expected_nhwc = {
        'tier2_tile': ((1, 1, 1, 256), (1, 1, 1, 256)),
        'coda_kv_scorer': ((1, 64, 1, 32), (1, 64, 1, 1)),
        'tier2_temporal_arbiter': ((1, 1, 8, 64), (1, 1, 1, 16)),
    }
    for name, (in_nhwc, out_nhwc) in expected_nhwc.items():
        info = report['models'][name]
        assert (staging / f'{name}.onnx').is_file()
        assert (staging / f'{name}_calib.npy').is_file()
        calib = np.load(staging / f'{name}_calib.npy')
        assert calib.dtype == np.float32
        assert calib.shape[1:] == in_nhwc[1:]
        assert calib.shape[0] >= 64
        assert np.isfinite(calib).all()
        assert tuple(info['nhwc_input_shape']) == in_nhwc
        assert tuple(info['nhwc_output_shape']) == out_nhwc
        assert info['validation']['passed'] is True
        assert info['validation']['max_abs_err'] <= 1e-4

    # Test --compile-all contract with mocked hailo_sdk_client + mock hailo-hub hot-load.
    sdk = MagicMock()
    monkeypatch.setitem(sys.modules, 'hailo_sdk_client', sdk)
    runner = sdk.ClientRunner.return_value
    runner.compile.side_effect = [b'HEF-tile-bin', b'HEF-coda-bin', b'HEF-arbiter-bin']

    sock_path = tmp_path / 'hailo-hub.sock'
    out_dir = tmp_path / 'hefs'
    with _MockHailoHubServer(sock_path) as srv:
        compiled = replay.compile_all_hefs(staging, out_dir, hub_sock=sock_path)
        assert sdk.ClientRunner.call_count == 3
        for call in sdk.ClientRunner.call_args_list:
            assert call.kwargs == {'hw_arch': 'hailo10h'}
        for name in expected_nhwc:
            assert (out_dir / f'{name}.hef').is_file()
            assert name in srv.loaded
            assert compiled['models'][name]['hub_loaded'] is True
        assert (out_dir / 'tile.hef').is_file()
        assert (out_dir / 'tile.json').is_file()
