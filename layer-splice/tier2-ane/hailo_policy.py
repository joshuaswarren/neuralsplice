"""Calibrate a frozen Conductor tile, check INT8 decision drift, or build its Hailo-10H pack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from tier2_ane.backend import ProjectFn
from tier2_ane.conductor import ACTION_GROUPS, LiveStats, Policy
from tier2_ane.hailo import HailoConductorBackend, tile_manifest
from tier2_ane.horizon import WIDTH
from tier2_ane.trajectories import load_real_trace_trajectories

RECEIPTS = Path(__file__).resolve().parents[1] / 'receipts'
MAX_ERROR = 0.10
MIN_AGREEMENT = 0.99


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


def compile_pack(pack: Path, weights: np.ndarray, calibration: np.ndarray):
    from hailo_sdk_client import ClientRunner

    pack.mkdir(parents=True, exist_ok=False)
    path = pack / 'tile.onnx'
    export_onnx(path, weights)
    runner = ClientRunner(hw_arch='hailo10h')
    runner.translate_onnx_model(str(path), 'conductor')
    runner.load_model_script('model_optimization_flavor(compression_level=0)\n'
                             'quantization_param({conv*}, precision_mode=a8_w8)')
    runner.optimize(calibration.astype(np.float32).reshape(-1, 1, 1, WIDTH))
    hef = runner.compile()
    manifest = tile_manifest(weights, hef)
    (pack / 'tile.hef').write_bytes(hef)
    (pack / 'tile.json').write_text(json.dumps(manifest, indent=2) + '\n')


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
    args = parser.parse_args()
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
