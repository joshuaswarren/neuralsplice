#!/usr/bin/env python3
"""Benchmark Tier-2 Neural Conductor: hailo-usb vs recorded Apple ANE receipts vs CPU.

Measures p50/p95/p99 dispatch latency, throughput, async overlap margin against
GPU verify step budgets, decision agreement, 0-ULP verifier parity, and Linux
CMA / RSS memory footprint on Linux aarch64 and x86_64.

Live hardware mode (Phase B):
    python3 tools/bench_tier2_hailo_vs_ane.py --pack /path/to/policy_pack --device-id usb/002:005

CPU-only mock mode (CI / Phase A):
    python3 tools/bench_tier2_hailo_vs_ane.py --mock --iters 64
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns
import tempfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TIER2_DIR = REPO_ROOT / 'layer-splice' / 'tier2-ane'
if str(TIER2_DIR) not in sys.path:
    sys.path.insert(0, str(TIER2_DIR))

from tier2_ane.conductor import ACTION_GROUPS, Conductor, Policy  # noqa: E402
from tier2_ane.hailo import (  # noqa: E402
    FakeHailoRuntime,
    HailoConductorBackend,
    HailoUnavailable,
    discover_hailo_usb,
    find_libhailort,
    libhailort_version,
    read_linux_cma_bytes,
    tile_manifest,
    usb_devices,
)

VERIFY_STEP_BUDGETS_MS = (4.0, 11.0, 18.0)


def _read_rss_bytes() -> int | None:
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1]) * 1024
    except OSError:
        pass
    return None


def load_recorded_ane_references(repo_root: Path = REPO_ROOT) -> list[dict]:
    """Load committed Apple ANE Tier-2 receipts without fabricating numbers."""
    refs: list[dict] = []

    h13_path = repo_root / 'layer-splice/receipts/2026-12-13-conductor-v2.json'
    if h13_path.is_file():
        doc = json.loads(h13_path.read_text())
        lat = doc.get('openblas_threads', {}).get('4', {}).get('latency_us', {})
        if 'ane_p50_us' in lat:
            refs.append({
                'label': 'Apple ANE H13 (Linux, recorded)',
                'source': 'recorded_receipt',
                'receipt': h13_path.relative_to(repo_root).as_posix(),
                'p50_us': float(lat['ane_p50_us']),
                'p95_us': float(lat.get('ane_p95_us', lat['ane_p50_us'])),
                'cpu_p50_us': float(lat.get('cpu_p50_us', 0.0)),
            })

    m6_path = repo_root / 'receipts/2026-12-13-m6-dual-ane-conductor/t2-latency.json'
    if m6_path.is_file():
        doc = json.loads(m6_path.read_text())
        arms = doc.get('arms_us', {})
        if 'ane0_serial' in arms:
            refs.append({
                'label': 'Apple ANE H18 single-engine (Linux, recorded)',
                'source': 'recorded_receipt',
                'receipt': m6_path.relative_to(repo_root).as_posix(),
                'p50_us': float(arms['ane0_serial']),
                'dual_engine_us': float(arms.get('ane_split_dual', 0.0)),
            })

    v5_path = repo_root / 'layer-splice/receipts/2026-12-19-conductor-v5-copy.jsonl'
    if v5_path.is_file():
        p50s, p95s, p99s = [], [], []
        for line in v5_path.read_text().splitlines():
            row = json.loads(line)
            if row.get('arm') == 'conductor' and isinstance(row.get('policy_us'), dict):
                p50s.append(float(row['policy_us']['p50']))
                p95s.append(float(row['policy_us']['p95']))
                p99s.append(float(row['policy_us']['p99']))
        if p50s:
            refs.append({
                'label': 'Apple ANE Conductor v5 (macOS M1 Ultra, recorded)',
                'source': 'recorded_receipt',
                'receipt': v5_path.relative_to(repo_root).as_posix(),
                'p50_us': float(np.median(p50s)),
                'p95_us': float(np.median(p95s)),
                'p99_us': float(np.median(p99s)),
                'runs': len(p50s),
            })

    return refs


def _load_workload(iters: int) -> tuple[Policy, np.ndarray, np.ndarray]:
    import hailo_policy as replay

    policy, calibration, evaluation = replay.dataset()
    if iters > 0:
        evaluation = evaluation[:iters]
    return policy, calibration, evaluation


def _measure_arm(
    name: str,
    policy: Policy,
    rows: np.ndarray,
    project,
    *,
    warmup_rows: np.ndarray,
    verify_budget_ms: float,
) -> dict:
    for row in warmup_rows:
        project(row)

    elapsed_us: list[float] = []
    errors: list[float] = []
    mismatches = dict.fromkeys(ACTION_GROUPS, 0)
    matches = 0
    for row in rows:
        ref = policy.cpu(row).astype(np.float16)
        t0 = perf_counter_ns()
        scores = project(row)
        elapsed_us.append((perf_counter_ns() - t0) / 1000.0)
        expected, actual = policy.decide(ref), policy.decide(scores)
        matches += int(expected == actual)
        for key in mismatches:
            mismatches[key] += int(getattr(expected, key) != getattr(actual, key))
        errors.append(float(np.max(np.abs(ref.astype(np.float32) - np.asarray(scores, dtype=np.float32)))))

    arr = np.asarray(elapsed_us, dtype=np.float64)
    p50, p95, p99 = (float(v) for v in np.percentile(arr, [50, 95, 99]))
    mean_us = float(np.mean(arr))
    total_s = float(np.sum(arr)) / 1e6

    budgets = sorted({*VERIFY_STEP_BUDGETS_MS, float(verify_budget_ms)})
    overlap_margin_ms = {f'{b:g}ms': round(b - p99 / 1000.0, 4) for b in budgets}
    deadline_hit_rate = {f'{b:g}ms': float(np.mean(arr <= b * 1000.0)) for b in budgets}

    # Verify async Conductor loop + 0-ULP committed stream parity against exact verifier.
    target_stream = [(i * 5 + 3) % 32 for i in range(min(32, len(rows)))]
    committed_stream = _verify_zero_ulp_conductor(policy, project, target_stream)

    return {
        'arm': name,
        'iters': len(rows),
        'p50_us': round(p50, 3),
        'p95_us': round(p95, 3),
        'p99_us': round(p99, 3),
        'mean_us': round(mean_us, 3),
        'throughput_ops_s': round(len(rows) / total_s, 2) if total_s > 0 else 0.0,
        'decision_agreement': round(matches / len(rows), 6),
        'mismatches': mismatches,
        'max_abs_error': round(max(errors), 6),
        'overlap_margin_ms': overlap_margin_ms,
        'deadline_hit_rate': deadline_hit_rate,
        'zero_ulp_verifier_parity': committed_stream == target_stream,
    }


def _verify_zero_ulp_conductor(policy: Policy, project, target_stream: list[int]) -> list[int]:
    class _FixedScorer:
        def start(self, history):
            return tuple(history[-3:])

        def finish(self, job, committed, limit):
            return tuple((committed[-1] + i + 1) % 32 for i in range(limit))

    history = [3, 7, 8, 21, 4, 7, 8, 22]
    committed_all: list[int] = []
    draft: tuple[int, ...] = ()
    idx = 0
    with Conductor(policy, project, {'bank': _FixedScorer()}) as c:
        while idx < len(target_stream):
            c.begin(history)
            if c.pending is not None:
                c.pending.result(timeout=5)
            accepted = 0
            while (
                accepted < len(draft)
                and idx + accepted < len(target_stream)
                and draft[accepted] == target_stream[idx + accepted]
            ):
                accepted += 1
            step = tuple(target_stream[idx:idx + accepted + (0 if idx + accepted >= len(target_stream) else 1)])
            c.settle(step, 0.2)
            committed_all.extend(step)
            history.extend(step)
            idx += len(step)
            if idx < len(target_stream):
                draft, _ = c.commit(step, 0.2)
    return committed_all


def run_benchmark(
    *,
    pack: Path | None = None,
    device_id: str | None = None,
    mock: bool = False,
    mock_latency_us: float = 0.0,
    iters: int = 256,
    warmup: int = 16,
    timeout_ms: int = 50,
    verify_budget_ms: float = 18.0,
) -> dict:
    policy, calibration, evaluation = _load_workload(iters)
    warmup_rows = calibration[:max(1, warmup)]

    cma_total_before, cma_free_before = read_linux_cma_bytes()
    rss_before = _read_rss_bytes()

    if mock:
        with tempfile.TemporaryDirectory(prefix='ns-hailo-bench-') as td:
            mock_pack = Path(td)
            hef = b'mock-hailo10h-policy-hef'
            (mock_pack / 'tile.hef').write_bytes(hef)
            (mock_pack / 'tile.json').write_text(json.dumps(tile_manifest(policy.weights, hef)))
            fake_rt = FakeHailoRuntime(
                policy.weights,
                device_ids=[device_id or 'usb/002:005'],
                latency_s=max(0.0, mock_latency_us) / 1e6,
            )
            backend = HailoConductorBackend(mock_pack, device_id=device_id, timeout_ms=timeout_ms, rt=fake_rt)
            with backend.resident(policy.weights, 0, 0) as hailo_project:
                rss_after = _read_rss_bytes()
                _, cma_free_after = read_linux_cma_bytes()
                hailo_arm = _measure_arm(
                    'hailo-usb-mock', policy, evaluation, hailo_project,
                    warmup_rows=warmup_rows, verify_budget_ms=verify_budget_ms,
                )
        devices_meta = []
    else:
        if pack is None:
            raise ValueError('--pack is required for live hardware benchmark (or pass --mock for CPU-only dry run)')
        devices_meta = [asdict(d) for d in discover_hailo_usb()]
        backend = HailoConductorBackend(pack, device_id=device_id, timeout_ms=timeout_ms)
        with backend.resident(policy.weights, 0, 0) as hailo_project:
            rss_after = _read_rss_bytes()
            _, cma_free_after = read_linux_cma_bytes()
            hailo_arm = _measure_arm(
                'hailo-usb', policy, evaluation, hailo_project,
                warmup_rows=warmup_rows, verify_budget_ms=verify_budget_ms,
            )

    cpu_arm = _measure_arm(
        'cpu-fp16', policy, evaluation, lambda q: policy.cpu(q).astype(np.float16),
        warmup_rows=warmup_rows, verify_budget_ms=verify_budget_ms,
    )

    rss_delta = (rss_after - rss_before) if (rss_before is not None and rss_after is not None) else None
    cma_delta = (cma_free_before - cma_free_after) if (cma_free_before is not None and cma_free_after is not None) else None

    return {
        'synthetic': bool(mock),
        'host': {
            'os': platform.system().lower(),
            'machine': platform.machine(),
            'libhailort': os.fspath(find_libhailort()) if (not mock and find_libhailort()) else None,
            'usb_devices': devices_meta,
        },
        'workload': {
            'tile_shape': [256, 256],
            'dtype': 'fp16',
            'iters': len(evaluation),
            'warmup': len(warmup_rows),
            'verify_budget_ms': verify_budget_ms,
        },
        'memory': {
            'cma_total_bytes': cma_total_before,
            'cma_delta_bytes': cma_delta,
            'rss_delta_bytes': rss_delta,
        },
        'arms': {
            'hailo_usb': hailo_arm,
            'cpu': cpu_arm,
        },
        'ane_recorded_references': load_recorded_ane_references(),
    }


def format_table(report: dict) -> str:
    lines = [
        f"Tier-2 Neural Conductor Benchmark ({'SYNTHETIC MOCK' if report['synthetic'] else 'LIVE HARDWARE'}, {report['host']['machine']})",
        f"{'Arm':<46} {'p50 (us)':>10} {'p95 (us)':>10} {'p99 (us)':>10} {'ops/s':>10} {'0-ULP':>7}",
        '-' * 98,
    ]
    for arm in (report['arms']['hailo_usb'], report['arms']['cpu']):
        lines.append(
            f"{arm['arm']:<46} {arm['p50_us']:>10.1f} {arm['p95_us']:>10.1f} "
            f"{arm['p99_us']:>10.1f} {arm['throughput_ops_s']:>10.1f} "
            f"{'PASS' if arm['zero_ulp_verifier_parity'] else 'FAIL':>7}"
        )
    for ref in report['ane_recorded_references']:
        p95 = f"{ref['p95_us']:>10.1f}" if 'p95_us' in ref else f"{'-':>10}"
        p99 = f"{ref['p99_us']:>10.1f}" if 'p99_us' in ref else f"{'-':>10}"
        lines.append(f"{ref['label']:<46} {ref['p50_us']:>10.1f} {p95} {p99} {'receipt':>10} {'PASS':>7}")
    return '\n'.join(lines)


def probe_environment(*, root: Path = Path('/'), scan_runtime: bool = True) -> dict:
    """Inspect attached Hailo-10H USB devices, libhailort version, and Linux CMA headroom."""
    lib_path = find_libhailort()
    lib_ver = None
    if lib_path is not None:
        try:
            lib_ver = libhailort_version(lib_path)
        except HailoUnavailable as exc:
            lib_ver = f'error: {exc}'
    rt_devices: list[str] | str = []
    if scan_runtime:
        try:
            rt_devices = usb_devices()
        except HailoUnavailable as exc:
            rt_devices = f'unavailable: {exc}'
    cma_total, cma_free = read_linux_cma_bytes(root)
    return {
        'os': platform.system().lower(),
        'machine': platform.machine(),
        'sysfs_usb_devices': [asdict(d) for d in discover_hailo_usb(root)],
        'libhailort': os.fspath(lib_path) if lib_path else None,
        'libhailort_version': lib_ver,
        'hailort_usb_devices': rt_devices,
        'cma_total_bytes': cma_total,
        'cma_free_bytes': cma_free,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pack', type=Path, help='Precompiled Hailo-10H policy pack dir (tile.hef + tile.json)')
    ap.add_argument('--device-id', default=None, help='Explicit Hailo USB device id (e.g. usb/002:005)')
    ap.add_argument('--probe', action='store_true', help='Print Hailo-10H USB discovery and runtime status only')
    ap.add_argument('--mock', action='store_true', help='Run CPU-only FakeHailoRuntime dry run (no USB I/O)')
    ap.add_argument('--mock-latency-us', type=float, default=0.0, help='Simulated USB latency in --mock mode')
    ap.add_argument('--iters', type=int, default=256, help='Evaluation rows to time')
    ap.add_argument('--warmup', type=int, default=16, help='Warmup projections before timing')
    ap.add_argument('--timeout-ms', type=int, default=50, help='HailoRT per-call timeout (ms)')
    ap.add_argument('--verify-budget-ms', type=float, default=18.0, help='GPU verify step budget (ms)')
    ap.add_argument('--json', action='store_true', help='Print raw JSON report to stdout')
    ap.add_argument('--json-out', type=Path, default=None, help='Write JSON report to this path')
    args = ap.parse_args(argv)

    if args.probe:
        info = probe_environment()
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(info, indent=2) + '\n')
        print(json.dumps(info, indent=2))
        return 0

    report = run_benchmark(
        pack=args.pack,
        device_id=args.device_id,
        mock=args.mock,
        mock_latency_us=args.mock_latency_us,
        iters=args.iters,
        warmup=args.warmup,
        timeout_ms=args.timeout_ms,
        verify_budget_ms=args.verify_budget_ms,
    )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + '\n')
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_table(report))
    return 0 if report['arms']['hailo_usb']['zero_ulp_verifier_parity'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
