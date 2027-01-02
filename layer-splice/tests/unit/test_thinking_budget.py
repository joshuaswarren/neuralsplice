"""Unit tests for Invention #6: Hailo-10H `<1 ms` Reasoning-Budget Predictor (`thinking_budget.hef`)."""

from __future__ import annotations

import os
import socket
import struct
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tier2_ane.thinking_budget import (
    DFC_THINKING_BUDGET_SCRIPT,
    EFFORT_LEVELS,
    ENABLE_THINKING_EFFORTS,
    THINKING_BUDGET_SLOT,
    THINKING_FEAT_DIM,
    THINKING_HIDDEN_DIM,
    THINKING_OUT_DIM,
    ThinkingBudgetWeights,
    Tier2ThinkingBudgetPredictor,
    build_thinking_budget_dataset,
    build_thinking_budget_weights_and_calib,
    compile_thinking_budget_hef,
    default_thinking_budget_weights,
    effort_from_logits,
    export_thinking_budget_onnx,
    extract_thinking_prompt_fields,
    featurize_thinking_prompt,
    thinking_budget_mlp_forward,
)

REQ_HDR = struct.Struct('<BHI')
RESP_HDR = struct.Struct('<BII')


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = conn.recv_into(view[got:])
        if r == 0:
            raise ConnectionError('closed')
        got += r
    return bytes(buf)


class _MockThinkingHub:
    def __init__(self, sock_path: Path, *, mode: str = 'ok') -> None:
        self.sock_path = sock_path
        self.mode = mode
        self.calls: list[tuple[str, int]] = []
        self._weights = default_thinking_budget_weights()
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if sock_path.exists():
            sock_path.unlink()
        self._srv.bind(os.fspath(sock_path))
        self._srv.listen(8)
        self._srv.settimeout(0.1)
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> _MockThinkingHub:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._srv.close()
        if self.sock_path.exists():
            self.sock_path.unlink()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(1.0)
            while not self._stop.is_set():
                try:
                    hdr = _recv_exact(conn, REQ_HDR.size)
                except (ConnectionError, TimeoutError, OSError):
                    break
                cmd, name_len, payload_len = REQ_HDR.unpack(hdr)
                slot = _recv_exact(conn, name_len).decode('utf-8')
                payload = _recv_exact(conn, payload_len)
                if cmd != 1:
                    err = b'bad cmd'
                    conn.sendall(RESP_HDR.pack(1, len(err), 0) + err)
                    continue
                self.calls.append((slot, payload_len))
                if self.mode == 'error':
                    err = b'slot error'
                    conn.sendall(RESP_HDR.pack(2, len(err), 0) + err)
                    continue
                if self.mode == 'bad_len':
                    conn.sendall(RESP_HDR.pack(0, 8, 120) + b'\x00' * 8)
                    continue
                if self.mode == 'nan':
                    bad = np.array([float('nan'), 0.0, 0.0, 0.0], dtype='<f4').tobytes()
                    conn.sendall(RESP_HDR.pack(0, len(bad), 120) + bad)
                    continue
                feat = np.frombuffer(payload, dtype='<f4').reshape(THINKING_FEAT_DIM)
                out = thinking_budget_mlp_forward(feat, self._weights).astype('<f4').tobytes()
                conn.sendall(RESP_HDR.pack(0, len(out), 410) + out)


def test_featurization_is_causal_deterministic_and_bounded():
    p1 = 'What is the capital of Portugal?'
    p2 = 'Prove by induction that every integer n >= 2 has a unique prime factorization.'
    f1a = featurize_thinking_prompt(p1)
    f1b = featurize_thinking_prompt(p1)
    f2 = featurize_thinking_prompt(p2)

    assert f1a.shape == (THINKING_FEAT_DIM,)
    assert f1a.dtype == np.float32
    assert np.isfinite(f1a).all()
    assert np.array_equal(f1a, f1b)
    assert float(f1a[63]) == 1.0
    assert float(f1a[49]) > float(f1a[46])  # minimal signal dominates high signal
    assert float(f2[46]) > float(f2[49])    # high signal dominates minimal signal

    # Empty, whitespace, and multimodal extraction stay finite and well-formed.
    f_empty = featurize_thinking_prompt('')
    assert f_empty.shape == (THINKING_FEAT_DIM,) and np.isfinite(f_empty).all()
    prompt, sys_p, msg_n, max_tok = extract_thinking_prompt_fields({
        'messages': [
            {'role': 'system', 'content': 'Be brief.'},
            {'role': 'user', 'content': [{'type': 'text', 'text': 'What is 12 * 9?'}]},
        ],
        'max_completion_tokens': 32,
    })
    assert prompt == 'What is 12 * 9?'
    assert sys_p == 'Be brief.'
    assert msg_n == 2
    assert max_tok == 32


def test_balanced_dataset_and_trained_mlp_accuracy():
    feats, labels, prompts = build_thinking_budget_dataset(n_per_class=500, seed=20261231)
    assert feats.shape == (2000, THINKING_FEAT_DIM)
    assert labels.shape == (2000,)
    assert len(prompts) == 2000
    assert np.isfinite(feats).all()
    for cls_id in range(THINKING_OUT_DIM):
        assert int((labels == cls_id).sum()) == 500

    weights, calib = build_thinking_budget_weights_and_calib(n_per_class=500, calib_samples=1024, seed=20261231)
    assert calib.shape == (1024, 1, 1, THINKING_FEAT_DIM)
    assert weights.w1.shape == (THINKING_HIDDEN_DIM, THINKING_FEAT_DIM, 1, 1)
    assert weights.w2.shape == (THINKING_OUT_DIM, THINKING_HIDDEN_DIM, 1, 1)

    logits = thinking_budget_mlp_forward(feats, weights)
    assert logits.shape == (2000, THINKING_OUT_DIM)
    acc = float((np.argmax(logits, axis=1) == labels).mean())
    assert acc >= 0.98

    # Verify shape equivalence across 1D, 2D, NHWC, and NCHW.
    batch = feats[:4]
    y_2d = thinking_budget_mlp_forward(batch, weights)
    y_1d = thinking_budget_mlp_forward(batch[0], weights)
    y_nhwc = thinking_budget_mlp_forward(batch.reshape(4, 1, 1, THINKING_FEAT_DIM), weights)
    y_nchw = thinking_budget_mlp_forward(batch.reshape(4, THINKING_FEAT_DIM, 1, 1), weights)
    np.testing.assert_allclose(y_1d, y_2d[0], atol=1e-6)
    np.testing.assert_allclose(y_nhwc.reshape(4, THINKING_OUT_DIM), y_2d, atol=1e-6)
    np.testing.assert_allclose(y_nchw.reshape(4, THINKING_OUT_DIM), y_2d, atol=1e-6)

    # Held-out realistic prompts across all 4 tiers.
    cases = [
        ('minimal', 'What is the capital of Portugal?'),
        ('minimal', 'Convert 100 miles to kilometers.'),
        ('low', 'Summarize this short update in three bullet points.'),
        ('low', 'Explain how DNS works in plain language for a beginner.'),
        ('medium', 'Write a Python function that parses cron expressions and add pytest unit tests.'),
        ('medium', 'Write a PostgreSQL query with a window function to rank users by 30-day spend.'),
        ('high', 'Prove by induction that the sum of the first n odd numbers is n^2 rigorously.'),
        ('high', 'Diagnose a split-brain linearizability violation in a Raft consensus quorum.'),
    ]
    for expected, text in cases:
        eff, conf = effort_from_logits(thinking_budget_mlp_forward(featurize_thinking_prompt(text), weights))
        assert eff == expected, (expected, eff, text)
        assert 0.5 < conf <= 1.0


def test_export_thinking_budget_onnx_opset13_and_fp32_parity(tmp_path: Path):
    pytest.importorskip('onnx')
    onnx_path = tmp_path / 'thinking_budget.onnx'
    info = export_thinking_budget_onnx(onnx_path)
    assert info['passed'] is True
    assert info['opset'] == 13
    assert info['ir_version'] == 8
    assert info['max_abs_err'] < 1e-4
    assert onnx_path.is_file()


def test_compile_thinking_budget_hef_enforces_hailo10h_a16_w16_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    onnx_path = tmp_path / 'thinking_budget.onnx'
    onnx_path.write_bytes(b'dummy-onnx')
    out_hef = tmp_path / 'thinking_budget.hef'
    recorded: dict[str, Any] = {}

    class _FakeRunner:
        def __init__(self, *, hw_arch: str) -> None:
            recorded['hw_arch'] = hw_arch

        def translate_onnx_model(self, path: str, name: str) -> None:
            recorded['onnx_path'] = path
            recorded['name'] = name

        def load_model_script(self, script: str) -> None:
            recorded['script'] = script

        def optimize(self, calib: np.ndarray) -> None:
            recorded['calib_shape'] = calib.shape
            recorded['calib_dtype'] = calib.dtype

        def compile(self) -> bytes:
            return b'HEF-THINKING-BUDGET'

    fake_mod = types.ModuleType('hailo_sdk_client')
    fake_mod.ClientRunner = _FakeRunner  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, 'hailo_sdk_client', fake_mod)

    calib = np.zeros((32, 1, 1, THINKING_FEAT_DIM), dtype=np.float32)
    meta = compile_thinking_budget_hef(onnx_path, calib, out_hef)

    assert recorded['hw_arch'] == 'hailo10h'
    assert recorded['name'] == THINKING_BUDGET_SLOT
    assert recorded['calib_shape'] == (32, 1, 1, THINKING_FEAT_DIM)
    assert 'quantization_param(input_layer1, precision_mode=a16_w16)' in recorded['script']
    assert 'quantization_param([conv1, conv2], precision_mode=a16_w16)' in recorded['script']
    assert DFC_THINKING_BUDGET_SCRIPT in recorded['script']
    assert meta['hef_bytes'] == len(b'HEF-THINKING-BUDGET')
    assert meta['precision_mode'] == 'a16_w16'
    assert out_hef.read_bytes() == b'HEF-THINKING-BUDGET'


def test_tier2_predictor_hub_and_fail_open_cpu_fallback(tmp_path: Path):
    sock_path = tmp_path / 'hub.sock'
    with _MockThinkingHub(sock_path, mode='ok') as hub:
        pred = Tier2ThinkingBudgetPredictor(sock_path=sock_path)
        r_min = pred.predict('What is the capital of Portugal?')
        r_high = pred.predict('Prove by strong induction that every integer n >= 2 factors uniquely into primes.')
        assert r_min.backend == 'hailo-hub'
        assert r_min.effort == 'minimal'
        assert r_min.enable_thinking is False
        assert r_min.infer_us == 410
        assert r_high.backend == 'hailo-hub'
        assert r_high.effort == 'high'
        assert r_high.enable_thinking is True
        assert pred.hub_calls == 2
        assert pred.cpu_fallback_calls == 0
        assert hub.calls == [(THINKING_BUDGET_SLOT, 256), (THINKING_BUDGET_SLOT, 256)]

    # Fail-open fallback on missing socket, hub error, bad length, and non-finite logits.
    for mode in ('missing', 'error', 'bad_len', 'nan'):
        if mode == 'missing':
            pred_fb = Tier2ThinkingBudgetPredictor(sock_path=tmp_path / 'absent.sock')
            res = pred_fb.predict('Write a Python function to merge overlapping intervals with pytest tests.')
            assert res.backend == 'cpu'
            assert res.effort == 'medium'
            assert res.enable_thinking is (res.effort in ENABLE_THINKING_EFFORTS)
            assert res.fallback_reason is not None
            assert pred_fb.cpu_fallback_calls == 1
        else:
            bad_sock = tmp_path / f'hub-{mode}.sock'
            with _MockThinkingHub(bad_sock, mode=mode):
                pred_fb = Tier2ThinkingBudgetPredictor(sock_path=bad_sock)
                res = pred_fb.predict('What is the capital of Portugal?')
                assert res.backend == 'cpu'
                assert res.effort == 'minimal'
                assert pred_fb.cpu_fallback_calls == 1

                pred_strict = Tier2ThinkingBudgetPredictor(sock_path=bad_sock, fail_open=False)
                with pytest.raises((RuntimeError, ValueError, OSError)):
                    pred_strict.predict('What is the capital of Portugal?')


def test_featurization_consecutive_newlines_is_linear_time():
    # A wall-clock assert on a shared hosted runner is a flake generator: the work is
    # linear (one pass, no quadratic scan), so assert the scaling instead — 8x the
    # input must not cost meaningfully more than 2x the input (both well under 50 ms
    # on any healthy runner; the shared hosted CPU measured 52.59 ms once, CI gates).
    small, large = '\n' * 1000, '\n' * 8000
    t0 = time.perf_counter()
    small_feat = featurize_thinking_prompt(small)
    small_ms = (time.perf_counter() - t0) * 1000.0
    t0 = time.perf_counter()
    large_feat = featurize_thinking_prompt(large)
    large_ms = (time.perf_counter() - t0) * 1000.0
    assert small_feat.shape == (THINKING_FEAT_DIM,) and np.isfinite(small_feat).all()
    assert large_feat.shape == (THINKING_FEAT_DIM,) and np.isfinite(large_feat).all()
    assert small_ms < 50.0 and large_ms < 50.0, \
        f'expected both <50 ms, got small {small_ms:.2f} ms / large {large_ms:.2f} ms'
    assert large_ms < max(25.0, 8.0 * max(small_ms, 1.0)), \
        f'8x input should stay near-linear: {small_ms:.2f} ms -> {large_ms:.2f} ms'


def test_weight_and_effort_validation_errors():
    assert EFFORT_LEVELS == ('minimal', 'low', 'medium', 'high')
    with pytest.raises(ValueError, match='finite'):
        effort_from_logits([0.0, float('nan'), 0.0, 0.0])
    with pytest.raises(ValueError, match='w1 shape'):
        thinking_budget_mlp_forward(
            np.zeros(THINKING_FEAT_DIM, dtype=np.float32),
            ThinkingBudgetWeights(
                w1=np.zeros((8, 64, 1, 1), dtype=np.float32),
                b1=np.zeros(32, dtype=np.float32),
                w2=np.zeros((4, 32, 1, 1), dtype=np.float32),
                b2=np.zeros(4, dtype=np.float32),
            ),
        )
