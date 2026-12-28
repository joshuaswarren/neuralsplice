"""Hardware-free HailoRT contract tests and held-out policy replay."""

import json
from pathlib import Path
import sys
from unittest.mock import MagicMock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tier2-ane'))
import hailo_policy as replay  # noqa: E402
import hailo_spark as spark  # noqa: E402
from tier2_ane.conductor import Conductor, LiveStats, Policy  # noqa: E402
from tier2_ane.hailo import (  # noqa: E402
    HailoConductorBackend, HailoUnavailable, tile_manifest, usb_devices,
)
from tier2_ane.horizon import WIDTH  # noqa: E402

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
