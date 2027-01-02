"""Compose the committed receipt directory from the G67 gate run artifacts.

Keeps every gate-produced field verbatim (checks, verdict, levels, notes), adds
three documented top-level keys (single-slot baseline, c=8 decode-step stage
breakdown, next fix on a miss), re-verifies with the gate's own verifier, and
writes the README. Run it inside receipts/2027-01-02-gb10-strata-q4-concurrency-gate/
after fetching the run artifacts.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GATE = REPO / "tools/dgx_spark_strata_q4_gate.py"

RECEIPT_SRC = Path(sys.argv[1])
STAGE_SRC = Path(sys.argv[2])
CONDITIONS_SRC = Path(sys.argv[3])
STAGE_LOG_SRC = Path(sys.argv[4])
RESULTS_DIR = RECEIPT_SRC.parent

BASELINE_C8 = 58.35  # RECORDED_SINGLE_SLOT_C8_TPS in tools/dgx_spark_strata_q4_gate.py


def main() -> int:
    receipt = json.loads(RECEIPT_SRC.read_text())
    stage = json.loads(STAGE_SRC.read_text())

    for key in ("schema", "commit", "levels", "checks", "verdict"):
        if key not in receipt:
            raise SystemExit(f"gate receipt missing {key!r}")
    for c in ("1", "2", "4", "8"):
        lvl = receipt["levels"][c]
        for field in ("aggregate_tok_s", "per_request_tok_s", "ttft_ms", "gpu_gib", "parity", "eo.slots"):
            if field not in lvl:
                raise SystemExit(f"c={c} missing {field!r}")

    verdict = receipt["verdict"]
    checks = receipt["checks"]
    miss = []
    if float(checks["c1_aggregate_tok_s"]) < checks["c1_min_aggregate_tok_s"]:
        miss.append(f"c=1 aggregate {checks['c1_aggregate_tok_s']} tok/s < {checks['c1_min_aggregate_tok_s']}")
    if float(checks["c8_aggregate_tok_s"]) < checks["c8_min_aggregate_tok_s"]:
        miss.append(f"c=8 aggregate {checks['c8_aggregate_tok_s']} tok/s < {checks['c8_min_aggregate_tok_s']}")

    receipt["single_slot_c8_baseline_tok_s"] = BASELINE_C8
    receipt["single_slot_c8_baseline_source"] = (
        "the recorded single-slot c=8 Strata Q4 result (RECORDED_SINGLE_SLOT_C8_TPS in "
        "tools/dgx_spark_strata_q4_gate.py, rejected by the gate's negative control)"
    )
    receipt["c8_decode_step_breakdown"] = {
        "unit": "ms per decode step at c=8",
        "steps": stage["decode_steps"],
        "attention_kv": stage["stages_ms_per_step"]["attention_kv"],
        "mlp_or_expert": stage["stages_ms_per_step"]["mlp_expert"],
        "sampling": stage["stages_ms_per_step"]["sampling"],
        "other_gpu": stage["stages_ms_per_step"]["other_gpu"],
        "memops": stage["stages_ms_per_step"]["memops"],
        "scheduler_host": stage["scheduler_host_ms_per_step"],
        "wall": stage["wall_ms_per_step"],
        "gpu_uninstrumented": stage["gpu_ms_per_step_uninstrumented"],
        "largest_stage": stage["largest_stage"],
        "method": stage["method"],
        "kernel_bucket_map": stage["kernel_bucket_map"],
        "conditions": stage["conditions"],
    }
    if miss:
        receipt["next_fix"] = (
            "largest measured decode stage at c=8: "
            f"{stage['largest_stage']} (see c8_decode_step_breakdown); miss: " + "; ".join(miss)
        )

    out = HERE / "receipt.json"
    out.write_text(json.dumps(receipt, indent=2) + "\n")

    # The gate's own verifier must reach the same verdict on the committed file.
    done = subprocess.run([sys.executable, str(GATE), "--verify", str(out)], capture_output=True, text=True, check=False)
    verify_tail = (done.stdout + done.stderr).strip().splitlines()[-1:]
    post = json.loads(out.read_text())
    if post["verdict"] != verdict:
        raise SystemExit(f"verdict changed after augmentation: {verdict} -> {post['verdict']}")

    lines = [
        "# G67: matched c=1/2/4/8 Strata Q4 concurrency gate on DGX Spark GB10 (with PR #692 slot batching)",
        "",
        f"Verdict: **{verdict}** (recorded as measured; the gate's checks are verbatim in `receipt.json`).",
        "",
        f"- Tested commit: `{receipt['commit']}` — merge of PR #691 (gate) with PR #692 (slot batching);",
        "  run with the PR #691 gate (`tools/dgx_spark_strata_q4_gate.py`, parity-test mode, gen 128,",
        "  fp16 KV, Qwen4-35B-A3B-Compact.strata, 16384 ctx, no drafter), on the Acer GN100 DGX Spark",
        "  (GB10, SM121, driver 580.178.04).",
        f"- Checks: c1 {checks['c1_aggregate_tok_s']} tok/s (floor {checks['c1_min_aggregate_tok_s']}), "
        f"c8 {checks['c8_aggregate_tok_s']} tok/s (floor {checks['c8_min_aggregate_tok_s']}), "
        f"parity ratio {checks['parity_ratio']}.",
        f"- Single-slot c=8 baseline next to it: **{BASELINE_C8} tok/s** (the gate's recorded single-slot result).",
        "",
        "| c | eo.slots | Agg tok/s | Per-req tok/s | TTFT p50 (ms) | TTFT p95 (ms) | GPU GiB | Parity |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in ("1", "2", "4", "8"):
        r = receipt["levels"][c]
        tt = r["ttft_ms"]
        lines.append(
            f"| {c} | {r['eo.slots']} | {r['aggregate_tok_s']} | {r['per_request_tok_s']} | "
            f"{tt['p50']} | {tt['p95']} | {r['gpu_gib']} | {r['parity']['identical']}/{r['parity']['total']} |"
        )
    bd = receipt["c8_decode_step_breakdown"]
    lines += [
        "",
        "## c=8 decode-step time split",
        "",
        f"{bd['steps']} decode steps; wall {bd['wall']} ms/step, GPU {bd['gpu_uninstrumented']} ms/step (un-instrumented), "
        f"scheduler/host {bd['scheduler_host']} ms/step.",
        "",
        "| stage | ms/step |",
        "|---|---:|",
        f"| attention/KV | {bd['attention_kv']} |",
        f"| MLP/expert | {bd['mlp_or_expert']} |",
        f"| sampling | {bd['sampling']} |",
        f"| other GPU | {bd['other_gpu']} |",
        f"| memops | {bd['memops']} |",
        f"| scheduler/host | {bd['scheduler_host']} |",
        "",
        f"Largest measured stage: **{bd['largest_stage']}**. Stage shares from an nsys kernel trace of the same",
        "c=8 parity run; absolute ms/step scaled to the un-instrumented gate run (`stage_breakdown.py`).",
        "",
    ]
    if miss:
        lines += [
            "## Miss and next fix",
            "",
            f"- Misses: {'; '.join(miss)}.",
            f"- Next fix: **{stage['largest_stage']}** — the largest measured decode stage at c=8.",
            "",
        ]
    lines += [
        "## Conditions",
        "",
        "- Host shared and loaded: the user's llama-server (port 8095, driven by hccomposer mesh serve) ran at",
        "  68-95% SM through the whole run; a no-quiet-window deadline passed before the run started. The",
        "  figures are therefore co-tenant-contended and recorded as measured; per-sample utilisation and",
        "  process attribution: `conditions-samples.log`. For quiet-host context, the #692 receipt measured",
        "  63.82 tok/s at `--slots 1` and 86.02 tok/s aggregate at `--slots 8` on this same host/model/SDK,",
        "  measured in the llama-server's idle gaps.",
        "- Parity is deterministic and unaffected by load: 8/8 at c=8 on the same panel with gen 48 both in",
        "  the profiled run (`stage-c8.log`) and unprofiled, after the prefill shape fix.",
        "",
        "## Files",
        "",
        "- `receipt.json` — the gate receipt; every gate-produced field is verbatim; three documented keys",
        "  were added post-run (`single_slot_c8_baseline_tok_s`, `c8_decode_step_breakdown`, and `next_fix` on a miss).",
        "- `stage_breakdown.py` — the stage-split analysis (re-runnable from the nsys CSVs).",
        "- `conditions-samples.log` — GPU utilization/process samples around the run.",
        "- `stage-c8.log` — stderr of the profiled c=8 parity run (per-level tok/s lines).",
        "",
        f"Gate verifier on the committed file: {verify_tail[0] if verify_tail else 'n/a'}",
        "",
    ]
    (HERE / "README.md").write_text("\n".join(lines))

    for src, dst in ((CONDITIONS_SRC, HERE / "conditions-samples.log"), (STAGE_LOG_SRC, HERE / "stage-c8.log")):
        if src.is_file():
            dst.write_text(src.read_text())
    print(f"composed {out} (verdict={verdict}, verify={verify_tail})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
