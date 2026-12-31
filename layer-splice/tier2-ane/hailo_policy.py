"""Calibrate a frozen Conductor tile, export/validate Tier-2 ONNX models, or build Hailo-10H HEFs."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import numpy as np

from tier2_ane.backend import ProjectFn
from tier2_ane.coda import CODA_KV_FEAT_DIM, CODA_KV_PAGES, featurize_kv_pages
from tier2_ane.conductor import ACTION_GROUPS, LiveStats, Policy
from tier2_ane.hailo import HailoConductorBackend, HailoHubClient, tile_manifest
from tier2_ane.horizon import WIDTH
from tier2_ane.trajectories import load_real_trace_trajectories

RECEIPTS = Path(__file__).resolve().parents[1] / 'receipts'
MAX_ERROR = 0.10
MIN_AGREEMENT = 0.99

ARBITER_FRAMES = 8
ARBITER_FEAT_DIM = 64
ARBITER_OUT_DIM = 16
ARBITER_OUTPUT_NAMES = (
    'draft_dflash2', 'draft_mtp', 'draft_ngram',
    'width_0', 'width_1', 'width_2', 'width_4', 'width_8',
    'hazard_h8', 'hazard_h16', 'hazard_loop', 'hazard_veto',
    'kv_keep', 'kv_coda_sparse', 'kv_xkv_offload', 'kv_dual_quant',
)
DFC_OPTIMIZATION_SCRIPT = (
    'model_optimization_flavor(compression_level=0)\n'
    'quantization_param({conv*}, precision_mode=a8_w8)'
)


def replay_rows(policy, traces):
    rows = []
    for trace in traces:
        live = LiveStats()
        for i, offset in enumerate(trace.offsets):
            # MetaFeatures.toTraceFeatures records pre-round fast acceptance and top-K entropy.
            # No original prompt IDs, confidence, deadline or in-flight counters were recorded.
            live.accept_ema = float(trace.features[i, 2])
            live.entropy = float(trace.features[i, 4])
            live.phase = (trace.prompt_tokens + offset - 1) % 128
            live.kv_pressure = float(trace.kv_occupancy[i])
            if i:
                live.last_commit = offset - trace.offsets[i - 1]
            rows.append(policy.features(trace.tokens[:offset], live))
    if not rows:
        raise ValueError('need nonempty calibration and evaluation captures')
    return np.stack(rows)


def dataset():
    calibration, evaluation = load_real_trace_trajectories(RECEIPTS)
    if not calibration or not evaluation:
        raise ValueError('missing recorded trajectories')
    # One reproducible tile per HEF. Use only calibration IDs as its prompt.
    policy = Policy(calibration[0].tokens.tolist())
    return policy, replay_rows(policy, calibration), replay_rows(policy, evaluation)


def int8_projection(weights, calibration) -> ProjectFn:
    """CPU sensitivity estimate, not a simulator for DFC's chosen quantization."""
    def quantize(values, step):
        return np.rint(values.astype(np.float32) / step).clip(-127, 127).astype(np.int8)

    x = calibration.astype(np.float32)
    x_step = np.abs(x).max() / np.float32(127) or np.float32(1)
    # Choose a symmetric step per output by minimizing calibration score MSE.
    # For weight residual d, ||X d||² = d.T (X.T X) d; skip unused columns.
    gram = x.T @ x
    w_step = np.ones(WIDTH, dtype=np.float32)
    levels = np.arange(127, 63.75, -0.25, dtype=np.float32)
    for col in np.flatnonzero(weights.any(axis=0)):
        column = weights[:, col, None].astype(np.float32)
        steps = np.abs(column).max() / levels
        delta = quantize(column, steps) * steps - column
        loss = ((gram @ delta) * delta).sum(axis=0)
        w_step[col] = steps[loss.argmin()]
    w = quantize(weights, w_step).astype(np.int32)

    def project(row):
        acc = quantize(row, x_step).astype(np.int32) @ w
        return (acc.astype(np.float32) * x_step * w_step).astype(np.float16)

    return project


def compare(policy: Policy, rows: np.ndarray, project: ProjectFn, *, timed=False) -> dict:
    if not len(rows):
        raise ValueError('empty evaluation')
    errors, elapsed = [], []
    mismatches = dict.fromkeys(ACTION_GROUPS, 0)
    matches = 0
    for row in rows:
        ref = policy.cpu(row).astype(np.float16)
        start = perf_counter_ns()
        scores = project(row)
        elapsed.append((perf_counter_ns() - start) / 1000)
        expected, actual = policy.decide(ref), policy.decide(scores)
        matches += expected == actual
        for key in mismatches:
            mismatches[key] += getattr(expected, key) != getattr(actual, key)
        errors.append(np.abs(ref.astype(np.float32) - scores))
    agreement = matches / len(rows)
    peak = float(np.max(errors))
    report = dict(rows=len(rows), decision_agreement=agreement, mismatches=mismatches,
                  max_abs_error=peak, mean_abs_error=float(np.mean(errors)),
                  passed=peak <= MAX_ERROR and agreement >= MIN_AGREEMENT)
    if timed:
        report['projection_us'] = dict(zip(('p50', 'p95', 'p99'),
                                            np.percentile(elapsed, [50, 95, 99]).tolist(), strict=True))
    return report


def export_onnx(path: Path, weights: np.ndarray):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    # ONNX Conv is OIHW; Hailo's host tensors are NHWC. No bias or activation.
    def edge(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, WIDTH, 1, 1])

    kernel = numpy_helper.from_array(weights.T.astype(np.float32)[:, :, None, None], 'weights')
    conv = helper.make_node('Conv', ['query', 'weights'], ['scores'], kernel_shape=[1, 1])
    graph = helper.make_graph([conv], 'conductor', [edge('query')], [edge('scores')], [kernel])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def _stratified_sample(arr: np.ndarray, limit: int) -> np.ndarray:
    if len(arr) <= limit:
        return np.ascontiguousarray(arr, dtype=np.float32)
    idx = np.linspace(0, len(arr) - 1, limit, dtype=int)
    return np.ascontiguousarray(arr[idx], dtype=np.float32)


def _build_coda_kv_weights_and_calib(traces, *, max_batches: int = 256) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Build deterministic Coda sparse-KV scorer weights + real-trace NHWC calibration batches."""
    rng = np.random.default_rng(20261231)
    batches: list[np.ndarray] = []
    contexts = (32768, 65536, 131072, 262144)

    for t_idx, tr in enumerate(traces):
        feats = tr.features.astype(np.float32)
        n_steps = len(feats)
        # Project real trajectory features + token hashes into 256-dim KV page summaries.
        page_keys = np.zeros((CODA_KV_PAGES, WIDTH), dtype=np.float32)
        for p in range(CODA_KV_PAGES):
            step_i = (p * max(1, n_steps)) // CODA_KV_PAGES
            f = feats[min(step_i, n_steps - 1)]
            page_keys[p, :8] = f
            tok = int(tr.tokens[min(tr.offsets[min(step_i, len(tr.offsets) - 1)] - 1, len(tr.tokens) - 1)])
            page_keys[p, 8 + (tok % 248)] = 1.0
            page_keys[p, 16:32] = np.sin(np.arange(16, dtype=np.float32) * 0.25 + float(p) * 0.1 + float(f[4]))
        q_step = feats[-1]
        query = np.zeros((4, WIDTH), dtype=np.float32)
        for h in range(4):
            query[h, :8] = q_step * (1.0 + 0.1 * h)
            query[h, 16:32] = np.cos(np.arange(16, dtype=np.float32) * 0.25 + float(h) * 0.3)
            query[h, 8 + ((int(tr.tokens[-1]) + h) % 248)] = 1.0
        streaks = np.clip((np.arange(CODA_KV_PAGES, dtype=np.float32) % 7) * (feats[:, 2].mean() + 0.5), 0.0, 16.0)
        for ctx in contexts:
            pf = featurize_kv_pages(page_keys, query, context_tokens=ctx, hit_streaks=streaks)
            batches.append(pf.reshape(CODA_KV_PAGES, 1, CODA_KV_FEAT_DIM))
            if len(batches) >= max_batches:
                break
        if len(batches) >= max_batches:
            break

    calib_nhwc = np.stack(batches).astype(np.float32)  # (N, 64, 1, 32)
    flat_x = calib_nhwc.reshape(-1, CODA_KV_FEAT_DIM)

    # Importance target: strong query-key similarity, attention sinks, recency, and hit streaks.
    target = (
        0.55 * flat_x[:, 16]
        + 0.35 * flat_x[:, 17]
        + 0.25 * flat_x[:, 19]
        + 0.60 * flat_x[:, 26]
        + 0.45 * flat_x[:, 27]
        + 0.30 * flat_x[:, 29]
        - 0.20 * flat_x[:, 25]
        + 0.10 * flat_x[:, 0:16].mean(axis=1)
    ).astype(np.float32)

    # 3-layer point-wise 1x1 Conv MLP: 32 -> 64 -> 32 -> 1 (Hailo-10H native NPU ops).
    w1 = (rng.normal(0.0, 0.22, (64, CODA_KV_FEAT_DIM))).astype(np.float32)
    b1 = np.full(64, 0.1, dtype=np.float32)
    w2 = (rng.normal(0.0, 0.18, (32, 64))).astype(np.float32)
    b2 = np.full(32, 0.05, dtype=np.float32)

    h1 = np.maximum(flat_x @ w1.T + b1, 0.0)
    h2 = np.maximum(h1 @ w2.T + b2, 0.0)
    # Closed-form ridge readout for exact, bounded INT8-friendly dynamic range.
    aug = np.concatenate([h2, np.ones((len(h2), 1), dtype=np.float32)], axis=1)
    gram = aug.T @ aug + 1.0 * np.eye(aug.shape[1], dtype=np.float32)
    sol = np.linalg.solve(gram, aug.T @ target).astype(np.float32)
    w3 = sol[:32].reshape(1, 32)
    b3 = sol[32:33].reshape(1)

    params = {
        'w1': w1[:, :, None, None], 'b1': b1,
        'w2': w2[:, :, None, None], 'b2': b2,
        'w3': w3[:, :, None, None], 'b3': b3,
    }
    return params, calib_nhwc


def coda_kv_scorer_reference(x_nchw: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:
    """Pure NumPy FP32 reference for coda_kv_scorer.onnx ([1, 32, 64, 1] -> [1, 1, 64, 1])."""
    x = np.asarray(x_nchw, dtype=np.float32)
    # x: (N, 32, 64, 1) -> (N, 64, 32)
    h = np.transpose(x[:, :, :, 0], (0, 2, 1))
    h = np.maximum(h @ params['w1'][:, :, 0, 0].T + params['b1'], 0.0)
    h = np.maximum(h @ params['w2'][:, :, 0, 0].T + params['b2'], 0.0)
    y = h @ params['w3'][:, :, 0, 0].T + params['b3']  # (N, 64, 1)
    return np.transpose(y, (0, 2, 1))[:, :, :, None].astype(np.float32)


def export_coda_kv_scorer_onnx(path: Path, params: dict[str, np.ndarray]) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    in_edge = helper.make_tensor_value_info('kv_pages', TensorProto.FLOAT, [1, CODA_KV_FEAT_DIM, CODA_KV_PAGES, 1])
    out_edge = helper.make_tensor_value_info('page_scores', TensorProto.FLOAT, [1, 1, CODA_KV_PAGES, 1])
    inits = [numpy_helper.from_array(arr.astype(np.float32), name) for name, arr in params.items()]
    nodes = [
        helper.make_node('Conv', ['kv_pages', 'w1', 'b1'], ['c1'], kernel_shape=[1, 1]),
        helper.make_node('Relu', ['c1'], ['r1']),
        helper.make_node('Conv', ['r1', 'w2', 'b2'], ['c2'], kernel_shape=[1, 1]),
        helper.make_node('Relu', ['c2'], ['r2']),
        helper.make_node('Conv', ['r2', 'w3', 'b3'], ['page_scores'], kernel_shape=[1, 1]),
    ]
    graph = helper.make_graph(nodes, 'coda_kv_scorer', [in_edge], [out_edge], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


def _featurize_arbiter_frames(trace) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal (T, 1, 8, 64) NHWC temporal frames and (T, 16) arbiter target logits."""
    feats = trace.features.astype(np.float32)  # (T, 8)
    n_steps = len(feats)
    pad = np.pad(feats, ((ARBITER_FRAMES - 1, 0), (0, 0)), mode='edge')
    frames_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []

    for t in range(n_steps):
        win = pad[t:t + ARBITER_FRAMES]  # strictly causal past+current window (8, 8)
        prefix = feats[:t + 1]
        mean_f = prefix.mean(axis=0)
        std_f = np.maximum(prefix.std(axis=0), 1e-3)
        norm_w = np.clip((win - mean_f) / std_f, -6.0, 6.0)
        diffs = np.zeros_like(norm_w)
        diffs[1:] = norm_w[1:] - norm_w[:-1]
        run_mean = np.cumsum(norm_w, axis=0) / np.arange(1, ARBITER_FRAMES + 1, dtype=np.float32)[:, None]
        run_abs = np.abs(norm_w - run_mean)

        frame = np.zeros((ARBITER_FRAMES, ARBITER_FEAT_DIM), dtype=np.float32)
        frame[:, 0:8] = norm_w
        frame[:, 8:16] = np.clip(diffs, -6.0, 6.0)
        frame[:, 16:24] = run_mean
        frame[:, 24:32] = np.clip(run_abs, 0.0, 6.0)

        offset = trace.offsets[t]
        misses, recurrence = trace.prefix[t]
        prev_loses = float(trace.step_loses[t - 1]) if (t > 0 and trace.step_loses is not None) else 0.0
        for k in range(ARBITER_FRAMES):
            if offset > 0 and len(trace.tokens) > 0:
                tok_pos = max(0, min(len(trace.tokens) - 1, offset - (ARBITER_FRAMES - k)))
                tok = int(trace.tokens[tok_pos])
                frame[k, 32 + (tok % 24)] = 1.0
            frame[k, 56] = min(1.0, misses / 8.0)
            frame[k, 57] = min(1.0, recurrence / 8.0)
            frame[k, 58] = float(trace.kv_occupancy[t])
            frame[k, 59] = float(k) / float(ARBITER_FRAMES - 1)
            frame[k, 60] = float(feats[t, 2])  # pre-round accept EMA
            frame[k, 61] = float(feats[t, 4])  # pre-round entropy
            frame[k, 62] = prev_loses          # strictly causal previous-step outcome
            frame[k, 63] = 1.0

        # 16 target logits: [0..2] drafter (DFlash2/MTP/ngram), [3..7] width (0/1/2/4/8),
        # [8..11] loop/spiral hazards, [12..15] KV/phase routing.
        acc = float(feats[t, 2])
        ent = float(feats[t, 4])
        kv_occ = float(trace.kv_occupancy[t])
        loses = float(trace.step_loses[t]) if trace.step_loses is not None else 0.0
        lead = (trace.reactive_step - t) if (trace.reactive_step is not None and t < trace.reactive_step) else 999

        y = np.zeros(ARBITER_OUT_DIM, dtype=np.float32)
        # Drafter selection: ngram on high recurrence, DFlash2 on high accept, MTP on mid entropy.
        y[0] = 2.0 * acc - 0.5 * ent
        y[1] = 1.0 - abs(acc - 0.5) + 0.3 * ent
        y[2] = 0.6 * (recurrence / 8.0) + 0.4 * (1.0 - ent / 6.0)
        # Draft width logits (0, 1, 2, 4, 8).
        y[3] = 1.5 * loses + 0.8 * (misses / 8.0) - acc
        y[4] = 0.8 * (1.0 - abs(acc - 0.25))
        y[5] = 0.9 * (1.0 - abs(acc - 0.50))
        y[6] = 1.2 * acc - 0.4 * loses
        y[7] = 1.6 * max(0.0, acc - 0.65) - 0.8 * loses
        # Loop-watcher / hazard logits.
        y[8] = 2.0 if lead <= 8 else -1.5
        y[9] = 1.5 if lead <= 16 else -1.5
        y[10] = 2.0 * (recurrence / 8.0) - 0.5
        y[11] = 2.0 * loses - 0.5
        # KV / phase routing logits.
        y[12] = 1.0 - kv_occ
        y[13] = 1.8 * kv_occ - 0.4
        y[14] = 1.2 * max(0.0, kv_occ - 0.5)
        y[15] = 0.8 * max(0.0, kv_occ - 0.3) + 0.4 * (1.0 - acc)

        frames_list.append(frame[None, :, :])  # (1, 8, 64)
        targets_list.append(y)
    return np.stack(frames_list).astype(np.float32), np.stack(targets_list).astype(np.float32)


def _build_temporal_arbiter_weights_and_calib(
    traces, *, max_calib: int = 512,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Fit 3-layer temporal/drafter/loop-watcher arbiter on real traces + export NHWC calibration."""
    rng = np.random.default_rng(20261232)
    xs, ys = [], []
    for tr in traces:
        x_tr, y_tr = _featurize_arbiter_frames(tr)
        xs.append(x_tr)
        ys.append(y_tr)
    x_all = np.concatenate(xs, axis=0)  # (N, 1, 8, 64) NHWC
    y_all = np.concatenate(ys, axis=0)  # (N, 16)
    calib_nhwc = _stratified_sample(x_all, max_calib)

    # Layer 1: Conv(kernel=[1, 8], 64 -> 128) + ReLU; Layer 2: Conv(1x1, 128 -> 64) + ReLU;
    # Layer 3: Conv(1x1, 64 -> 16) fitted by regularized least squares on real trajectories.
    w1 = rng.normal(0.0, 0.08, (128, ARBITER_FEAT_DIM, 1, ARBITER_FRAMES)).astype(np.float32)
    b1 = np.full(128, 0.1, dtype=np.float32)
    w2 = rng.normal(0.0, 0.12, (64, 128, 1, 1)).astype(np.float32)
    b2 = np.full(64, 0.05, dtype=np.float32)

    # x_nchw: (N, 64, 1, 8)
    x_nchw = np.transpose(x_all, (0, 3, 1, 2))
    x_flat = x_nchw.reshape(len(x_all), ARBITER_FEAT_DIM * ARBITER_FRAMES)
    w1_flat = w1.reshape(128, ARBITER_FEAT_DIM * ARBITER_FRAMES)
    h1 = np.maximum(x_flat @ w1_flat.T + b1, 0.0)
    h2 = np.maximum(h1 @ w2[:, :, 0, 0].T + b2, 0.0)

    aug = np.concatenate([h2, np.ones((len(h2), 1), dtype=np.float32)], axis=1)
    gram = aug.T @ aug + 2.0 * np.eye(aug.shape[1], dtype=np.float32)
    sol = np.linalg.solve(gram, aug.T @ y_all).astype(np.float32)  # (65, 16)
    w3 = sol[:64, :].T[:, :, None, None].copy()
    b3 = sol[64, :].copy()

    params = {'w1': w1, 'b1': b1, 'w2': w2, 'b2': b2, 'w3': w3, 'b3': b3}
    return params, calib_nhwc


def temporal_arbiter_reference(x_nchw: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:
    """Pure NumPy FP32 reference for tier2_temporal_arbiter.onnx ([1, 64, 1, 8] -> [1, 16, 1, 1])."""
    x = np.asarray(x_nchw, dtype=np.float32)
    n = x.shape[0]
    x_flat = x.reshape(n, ARBITER_FEAT_DIM * ARBITER_FRAMES)
    w1_flat = params['w1'].reshape(128, ARBITER_FEAT_DIM * ARBITER_FRAMES)
    h1 = np.maximum(x_flat @ w1_flat.T + params['b1'], 0.0)
    h2 = np.maximum(h1 @ params['w2'][:, :, 0, 0].T + params['b2'], 0.0)
    y = h2 @ params['w3'][:, :, 0, 0].T + params['b3']
    return y[:, :, None, None].astype(np.float32)


def export_temporal_arbiter_onnx(path: Path, params: dict[str, np.ndarray]) -> None:
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    in_edge = helper.make_tensor_value_info(
        'temporal_window', TensorProto.FLOAT, [1, ARBITER_FEAT_DIM, 1, ARBITER_FRAMES],
    )
    out_edge = helper.make_tensor_value_info(
        'arbiter_logits', TensorProto.FLOAT, [1, ARBITER_OUT_DIM, 1, 1],
    )
    inits = [numpy_helper.from_array(arr.astype(np.float32), name) for name, arr in params.items()]
    nodes = [
        helper.make_node('Conv', ['temporal_window', 'w1', 'b1'], ['c1'],
                         kernel_shape=[1, ARBITER_FRAMES], pads=[0, 0, 0, 0]),
        helper.make_node('Relu', ['c1'], ['r1']),
        helper.make_node('Conv', ['r1', 'w2', 'b2'], ['c2'], kernel_shape=[1, 1]),
        helper.make_node('Relu', ['c2'], ['r2']),
        helper.make_node('Conv', ['r2', 'w3', 'b3'], ['arbiter_logits'], kernel_shape=[1, 1]),
    ]
    graph = helper.make_graph(nodes, 'tier2_temporal_arbiter', [in_edge], [out_edge], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


def validate_onnx_model(
    onnx_path: Path,
    sample_nchw: np.ndarray,
    expected_nchw: np.ndarray,
    *,
    input_name: str,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Validate ONNX graph with onnx.checker and verify FP32 parity via ORT (or ReferenceEvaluator)."""
    import onnx

    model = onnx.load(os.fspath(onnx_path))
    onnx.checker.check_model(model, full_check=True)

    sample = np.ascontiguousarray(sample_nchw, dtype=np.float32)
    expected = np.ascontiguousarray(expected_nchw, dtype=np.float32)
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(os.fspath(onnx_path), providers=['CPUExecutionProvider'])
        actual = sess.run(None, {input_name: sample})[0]
        evaluator = f'onnxruntime-{ort.__version__}'
    except ImportError:
        from onnx.reference import ReferenceEvaluator

        ref_eval = ReferenceEvaluator(os.fspath(onnx_path))
        actual, = ref_eval.run(None, {input_name: sample})
        evaluator = 'onnx-reference'

    diff = np.abs(np.asarray(actual, dtype=np.float32) - expected)
    max_err = float(diff.max())
    mean_err = float(diff.mean())
    passed = bool(np.isfinite(actual).all() and actual.shape == expected.shape and max_err <= atol)
    if not passed:
        raise ValueError(
            f'ONNX parity failed for {onnx_path.name}: max_err={max_err:.6g} > {atol} '
            f'shape={actual.shape} vs {expected.shape}'
        )
    return {
        'evaluator': evaluator,
        'max_abs_err': max_err,
        'mean_abs_err': mean_err,
        'passed': passed,
    }


def export_all_onnx(out_dir: Path) -> dict[str, Any]:
    """Export and validate all 3 Tier-2 ONNX models + NHWC calibration .npy datasets."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    calibration_traces, _ = load_real_trace_trajectories(RECEIPTS)
    policy, tile_calib_rows, _ = dataset()

    # 1. tier2_tile.onnx: [1, 1, 1, 256] -> [1, 1, 1, 256] NHWC ([1, 256, 1, 1] NCHW).
    tile_onnx = out_dir / 'tier2_tile.onnx'
    export_onnx(tile_onnx, policy.weights)
    tile_calib = _stratified_sample(tile_calib_rows, 512).reshape(-1, 1, 1, WIDTH)
    tile_calib_path = out_dir / 'tier2_tile_calib.npy'
    np.save(tile_calib_path, tile_calib)
    np.save(out_dir / 'tier2_tile_weights.npy', policy.weights.astype(np.float16))
    tile_x_nchw = np.transpose(tile_calib[:1], (0, 3, 1, 2))
    tile_ref = policy.cpu(tile_calib[0, 0, 0]).astype(np.float32).reshape(1, WIDTH, 1, 1)
    tile_val = validate_onnx_model(tile_onnx, tile_x_nchw, tile_ref, input_name='query')

    # 2. coda_kv_scorer.onnx: [1, 64, 1, 32] -> [1, 64, 1, 1] NHWC ([1, 32, 64, 1] NCHW).
    coda_params, coda_calib = _build_coda_kv_weights_and_calib(calibration_traces)
    coda_onnx = out_dir / 'coda_kv_scorer.onnx'
    export_coda_kv_scorer_onnx(coda_onnx, coda_params)
    coda_calib_path = out_dir / 'coda_kv_scorer_calib.npy'
    np.save(coda_calib_path, coda_calib)
    coda_x_nchw = np.transpose(coda_calib[:1], (0, 3, 1, 2))
    coda_ref = coda_kv_scorer_reference(coda_x_nchw, coda_params)
    coda_val = validate_onnx_model(coda_onnx, coda_x_nchw, coda_ref, input_name='kv_pages')

    # 3. tier2_temporal_arbiter.onnx: [1, 1, 8, 64] -> [1, 1, 1, 16] NHWC ([1, 64, 1, 8] NCHW).
    arb_params, arb_calib = _build_temporal_arbiter_weights_and_calib(calibration_traces)
    arb_onnx = out_dir / 'tier2_temporal_arbiter.onnx'
    export_temporal_arbiter_onnx(arb_onnx, arb_params)
    arb_calib_path = out_dir / 'tier2_temporal_arbiter_calib.npy'
    np.save(arb_calib_path, arb_calib)
    arb_x_nchw = np.transpose(arb_calib[:1], (0, 3, 1, 2))
    arb_ref = temporal_arbiter_reference(arb_x_nchw, arb_params)
    arb_val = validate_onnx_model(arb_onnx, arb_x_nchw, arb_ref, input_name='temporal_window')

    manifest = {
        'target': 'hailo10h',
        'opset': 13,
        'models': {
            'tier2_tile': {
                'onnx': tile_onnx.name,
                'calib': tile_calib_path.name,
                'calib_samples': int(len(tile_calib)),
                'onnx_sha256': sha256(tile_onnx.read_bytes()).hexdigest(),
                'onnx_input_shape': [1, WIDTH, 1, 1],
                'onnx_output_shape': [1, WIDTH, 1, 1],
                'nhwc_input_shape': [1, 1, 1, WIDTH],
                'nhwc_output_shape': [1, 1, 1, WIDTH],
                'validation': tile_val,
            },
            'coda_kv_scorer': {
                'onnx': coda_onnx.name,
                'calib': coda_calib_path.name,
                'calib_samples': int(len(coda_calib)),
                'onnx_sha256': sha256(coda_onnx.read_bytes()).hexdigest(),
                'onnx_input_shape': [1, CODA_KV_FEAT_DIM, CODA_KV_PAGES, 1],
                'onnx_output_shape': [1, 1, CODA_KV_PAGES, 1],
                'nhwc_input_shape': [1, CODA_KV_PAGES, 1, CODA_KV_FEAT_DIM],
                'nhwc_output_shape': [1, CODA_KV_PAGES, 1, 1],
                'validation': coda_val,
            },
            'tier2_temporal_arbiter': {
                'onnx': arb_onnx.name,
                'calib': arb_calib_path.name,
                'calib_samples': int(len(arb_calib)),
                'onnx_sha256': sha256(arb_onnx.read_bytes()).hexdigest(),
                'onnx_input_shape': [1, ARBITER_FEAT_DIM, 1, ARBITER_FRAMES],
                'onnx_output_shape': [1, ARBITER_OUT_DIM, 1, 1],
                'nhwc_input_shape': [1, 1, ARBITER_FRAMES, ARBITER_FEAT_DIM],
                'nhwc_output_shape': [1, 1, 1, ARBITER_OUT_DIM],
                'output_names': list(ARBITER_OUTPUT_NAMES),
                'validation': arb_val,
            },
        },
    }
    (out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return manifest


def compile_pack(pack: Path, weights: np.ndarray, calibration: np.ndarray):
    from hailo_sdk_client import ClientRunner

    pack.mkdir(parents=True, exist_ok=False)
    path = pack / 'tile.onnx'
    export_onnx(path, weights)
    runner = ClientRunner(hw_arch='hailo10h')
    runner.translate_onnx_model(str(path), 'conductor')
    runner.load_model_script(DFC_OPTIMIZATION_SCRIPT)
    runner.optimize(calibration.astype(np.float32).reshape(-1, 1, 1, WIDTH))
    hef = runner.compile()
    manifest = tile_manifest(weights, hef)
    (pack / 'tile.hef').write_bytes(hef)
    (pack / 'tile.json').write_text(json.dumps(manifest, indent=2) + '\n')


def compile_all_hefs(
    staging_dir: Path,
    out_dir: Path,
    *,
    hub_sock: str | Path | None = None,
) -> dict[str, Any]:
    """Compile all 3 Tier-2 ONNX models to Hailo-10H .hef via DFC and optionally hot-load into hailo-hub."""
    from hailo_sdk_client import ClientRunner

    staging_dir = Path(staging_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not (staging_dir / 'manifest.json').is_file():
        export_all_onnx(staging_dir)
    staging_manifest = json.loads((staging_dir / 'manifest.json').read_text())

    client = HailoHubClient(hub_sock) if hub_sock is not None else None
    results: dict[str, Any] = {'target': 'hailo10h', 'models': {}}

    for name, meta in staging_manifest['models'].items():
        onnx_path = staging_dir / meta['onnx']
        calib_path = staging_dir / meta['calib']
        calib = np.load(calib_path).astype(np.float32)

        runner = ClientRunner(hw_arch='hailo10h')
        runner.translate_onnx_model(str(onnx_path), name)
        runner.load_model_script(DFC_OPTIMIZATION_SCRIPT)
        runner.optimize(calib)
        hef = runner.compile()

        hef_path = out_dir / f'{name}.hef'
        hef_path.write_bytes(hef)
        entry: dict[str, Any] = {
            'hef': hef_path.name,
            'hef_bytes': len(hef),
            'hef_sha256': sha256(hef).hexdigest(),
            'nhwc_input_shape': meta['nhwc_input_shape'],
            'nhwc_output_shape': meta['nhwc_output_shape'],
            'hub_loaded': False,
        }
        if name == 'tier2_tile':
            weights_path = staging_dir / 'tier2_tile_weights.npy'
            weights = np.load(weights_path) if weights_path.is_file() else dataset()[0].weights
            (out_dir / 'tile.hef').write_bytes(hef)
            (out_dir / 'tile.json').write_text(json.dumps(tile_manifest(weights, hef), indent=2) + '\n')
        if client is not None:
            _, load_us = client.hub_load(name, hef)
            entry['hub_loaded'] = True
            entry['hub_load_us'] = load_us
        results['models'][name] = entry

    (out_dir / 'hef_manifest.json').write_text(json.dumps(results, indent=2) + '\n')
    return results


def benchmark(pack: Path, device_id: str) -> dict:
    policy, calibration, evaluation = dataset()
    backend = HailoConductorBackend(pack, device_id=device_id)
    with backend.resident(policy.weights, 0, 0) as project:
        for row in calibration[:16]:
            project(row)
        return compare(policy, evaluation, project, timed=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compile', type=Path, metavar='NEW_PACK', help='requires Hailo DFC and ONNX')
    parser.add_argument('--export-onnx', type=Path, metavar='OUT_DIR',
                        help='export and validate all 3 Tier-2 ONNX models + .npy calibration datasets')
    parser.add_argument('--compile-all', type=Path, metavar='OUT_DIR',
                        help='compile all 3 Tier-2 ONNX models to Hailo-10H .hef (requires Hailo DFC)')
    parser.add_argument('--staging-dir', type=Path, default=None,
                        help='ONNX + calibration staging directory for --compile-all')
    parser.add_argument('--load-hub', type=Path, nargs='?', const=Path('/tmp/hailo-hub.sock'), default=None,
                        help='hot-load compiled HEFs into hailo-hub Unix socket via CMD_LOAD')
    args = parser.parse_args()

    if args.export_onnx:
        report = export_all_onnx(args.export_onnx)
        print(json.dumps(report, indent=2))
        return 0

    if args.compile_all:
        staging = args.staging_dir or (args.compile_all / 'staging')
        try:
            report = compile_all_hefs(staging, args.compile_all, hub_sock=args.load_hub)
        except ImportError as exc:
            parser.error(f'compile-all requires Hailo DFC (hailo_sdk_client): {exc}')
        print(json.dumps(report, indent=2))
        return 0

    policy, calibration, evaluation = dataset()
    project = int8_projection(policy.weights, calibration)
    report = compare(policy, evaluation, project)
    print(json.dumps(dict(backend='cpu-int8-estimate', calibration_rows=len(calibration), **report)))
    if not report['passed']:
        return 1
    if args.compile:
        try:
            compile_pack(args.compile, policy.weights, calibration)
        except ImportError as exc:
            parser.error(f'compile on a host with Hailo DFC and ONNX: {exc}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
