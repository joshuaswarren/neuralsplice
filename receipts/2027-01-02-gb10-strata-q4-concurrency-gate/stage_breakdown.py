"""Split the c=8 decode-step time into attention/KV, MLP/expert, sampling and
scheduler/host for the G67 DGX Spark Strata Q4 concurrency gate.

Inputs (captured by g67_orchestrate.sh on the Spark):
  --trace      nsys `cuda_gpu_trace` CSV (per-kernel start/duration/name)
  --memsum     nsys `cuda_gpu_mem_time_sum` CSV (memcpy/memset totals)
  --stage-json stage-c8-worker.json (the parity worker report of the nsys run)
  --gate-json  g67-dgx-spark-strata-q4-gate.json (the un-instrumented gate receipt)
  --conditions conditions.txt (quiet | loaded)
  --commit     tested commit SHA
  --out        stage-breakdown.json

Method:
  - The decode window is the last `steps` (gen - 1) step periods of the trace,
    ending at the last kernel. Step period = decode_s / steps from the stage
    worker's own report.
  - Kernel names are bucketed into attention_kv | mlp_expert | sampling |
    other_gpu; memcpy/memset rows come from the memsum report.
  - Shares of GPU busy per step come from the trace window; absolute
    milliseconds per step are scaled by the UN-INSTRUMENTED gate's c=8
    gpu_ms_per_step (1000 / per_request_gpu_tok_s), because nsys inflates the
    scheduler/host side but not kernel durations.
  - scheduler_host = un-instrumented wall ms/step - un-instrumented GPU ms/step.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


def bucket(name: str) -> str:
    n = name.lower()
    if "memcpy" in n or "memset" in n:
        return "memops"
    if any(k in n for k in ("argmax", "sampler", "topk", "topp", "softmax_sampling")):
        return "sampling"
    if any(k in n for k in ("attn", "attention", "kv", "rope", "paged", "flash",
                            "gqa", "mha", "gdn", "deltanet", "delta_net",
                            "recurrent", "ssm", "wkv", "linalg_attn")):
        return "attention_kv"
    if any(k in n for k in ("gemv", "gemm", "moe", "expert", "swiglu", "mlp",
                            "ffn", "shared", "fwht", "router", "matmul", "cutlass")):
        return "mlp_expert"
    return "other_gpu"


def read_trace(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        try:
            out.append({
                "start": float(r["Start (ns)"]),
                "dur": float(r["Duration (ns)"]),
                "name": (r.get("Name") or "").strip(),
            })
        except (KeyError, ValueError, TypeError):
            continue
    return [r for r in out if r["name"]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True, type=Path)
    ap.add_argument("--memsum", required=False, default=None, type=Path,
                    help="optional nsys cuda_gpu_mem_time_sum CSV; memops inside the trace window are already counted from --trace")
    ap.add_argument("--stage-json", required=True, type=Path)
    ap.add_argument("--gate-json", required=True, type=Path)
    ap.add_argument("--conditions", required=True, type=Path)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    stage = json.loads(args.stage_json.read_text())
    gate = json.loads(args.gate_json.read_text())
    group = stage["groups"][0]
    gen = int(stage["gen"])
    steps = gen - 1
    decode_s = float(group["decode_s"])
    wall_ms_step = decode_s * 1000.0 / steps

    c8 = gate["levels"]["8"]
    gpu_tps = c8.get("per_request_gpu_tok_s")
    if not gpu_tps:
        print("gate c=8 per_request_gpu_tok_s missing", file=sys.stderr)
        return 2
    gpu_ms_step = 1000.0 / float(gpu_tps)

    rows = read_trace(args.trace)
    if not rows:
        print("empty trace", file=sys.stderr)
        return 2
    t_end = max(r["start"] + r["dur"] for r in rows)
    window_ns = (steps - 1) * (wall_ms_step * 1e6)
    w0 = t_end - window_ns
    in_window = [r for r in rows if r["start"] + r["dur"] > w0]

    bucket_ns: dict[str, float] = {}
    bucket_names: dict[str, set] = {}
    for r in in_window:
        b = bucket(r["name"])
        bucket_ns[b] = bucket_ns.get(b, 0.0) + r["dur"]
        bucket_names.setdefault(b, set()).add(r["name"])

    if args.memsum is not None and args.memsum.is_file():
        # memops totals (whole capture) scaled by the window's share of capture busy time.
        mem_total_ns = 0.0
        capture_busy_ns = sum(r["dur"] for r in rows)
        with args.memsum.open(newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                for col in ("Total (ns)", "Time (ns)", "Total Time (ns)"):
                    if r.get(col):
                        try:
                            mem_total_ns += float(r[col])
                        except ValueError:
                            pass
                        break
        mem_in_window = mem_total_ns * (sum(r["dur"] for r in in_window) / capture_busy_ns if capture_busy_ns else 0.0)
        bucket_ns["memops"] = bucket_ns.get("memops", 0.0) + mem_in_window

    gpu_busy_ms_step = sum(v for k, v in bucket_ns.items()) / steps / 1e6
    scale = gpu_ms_step / gpu_busy_ms_step if gpu_busy_ms_step > 0 else 0.0
    stages = {k: round(v / steps / 1e6 * scale, 4) for k, v in bucket_ns.items()}
    sched_host = round(wall_ms_step - gpu_ms_step, 4)

    doc = {
        "schema": "neuralsplice.g67-c8-decode-stage-breakdown/v1",
        "goal": "G67",
        "commit": args.commit,
        "decode_steps": steps,
        "wall_ms_per_step": round(wall_ms_step, 4),
        "gpu_ms_per_step_uninstrumented": round(gpu_ms_step, 4),
        "stages_ms_per_step": {k: stages.get(k, 0.0) for k in
                               ("attention_kv", "mlp_expert", "sampling", "other_gpu", "memops")},
        "scheduler_host_ms_per_step": sched_host,
        "gpu_shares_from_trace": {k: round(bucket_ns.get(k, 0.0) / sum(bucket_ns.values()), 4) if bucket_ns else 0.0
                                  for k in ("attention_kv", "mlp_expert", "sampling", "other_gpu", "memops")},
        "trace_window_kernels": len(in_window),
        "conditions": args.conditions.read_text().splitlines()[0] if args.conditions.exists() else "unknown",
        "kernel_bucket_map": {n: b for b, names in bucket_names.items() for n in sorted(names)},
        "method": __doc__.strip().split("Method:")[1].strip(),
    }
    stages_all = dict(doc["stages_ms_per_step"])
    stages_all["scheduler_host"] = sched_host
    doc["largest_stage"] = max(stages_all, key=lambda k: stages_all[k])
    args.out.write_text(json.dumps(doc, indent=2) + "\n")
    print(json.dumps({k: doc[k] for k in ("stages_ms_per_step", "scheduler_host_ms_per_step", "largest_stage", "gpu_shares_from_trace")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
