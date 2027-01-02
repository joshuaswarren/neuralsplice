#!/usr/bin/env python3
"""Score every DFlash2 decode ABBA receipt on this branch with tools/g24_abba_gate.py.

No benchmark runs here: this reads the rows the receipts already committed and puts
the goal's own gate over them, so the verdict table is reproducible from the tree.

    python3 receipts/2026-12-29-g24-dflash2-suffix-gate/score_local_runs.py

Two row formats exist. The abba.py panels (rows.json) carry one leg per row with
``arm`` S/A/B (S = the untouched stock server, the reference the parity rule compares
against; A = plain decode; B = managed DFlash2), ``n_decode`` and ``decode_s``. Only
A and B are paired. tools/dflash2_bench.py writes rows.jsonl with ``arm`` plain/spec,
``name`` and ``tok_s``, which the gate reads unchanged.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def load_gate():
    spec = importlib.util.spec_from_file_location("g24_abba_gate", ROOT / "tools" / "g24_abba_gate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


g = load_gate()

ABBA_RUNS = [
    ("GB10 (dgx-spark), llama.cpp, Qwen4-35B-A3B UD-Q4_K_M, DFlash2 Q8_0, k=3",
     "receipts/2026-12-17-gb10-llamacpp-dflash2-managed/panel-3190633"),
    ("GB10 (dgx-spark), managed, Swift-Qwen4-35B-A3B Q4_K_M, DFlash2 Q8_0, k=3",
     "receipts/2026-12-15-gb10-dflash2-managed-decode"),
    ("GB10 (gb10-host), Qwen4-35B-A3B UD-Q4_K_M, DFlash2 Q8_0, k=4",
     "receipts/2026-12-16-gb10-dflash2-base-quiet/run-fixed"),
    ("RTX 3090, Qwen4-35B-A3B IQ3_XXS, DFlash2 Q8_0, k=2 (held-out panel)",
     "receipts/2026-12-16-rtx3090-qwen4-dflash2-managed/heldout-k2"),
    ("RTX 5060 Ti, Qwen4-35B-A3B IQ2X-mix, DFlash2 Q4_K_M, k=3",
     "receipts/2026-12-16-5060ti-dflash2-managed-decode"),
    ("GB10 (dgx-spark), PrismML, Qwen4-35B-A3B UD-Q4_K_M, DFlash2 Q8_0, k=3",
     "receipts/2026-12-17-gb10-prismml-dflash2-managed/panel-3286775"),
]
JSONL_RUNS = [
    ("Intel Arc Pro B60 (Vulkan), Qwen4-35B-A3B IQ2X",
     "receipts/2026-12-18-b60-vulkan-iq2x-dflash2/abba/rows.jsonl"),
]

ARM = {"A": "plain", "B": "spec"}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def abba_rows(path):
    rows = []
    for r in json.loads(path.read_text()):
        kind, n, secs = ARM.get(r.get("arm")), r.get("n_decode"), r.get("decode_s")
        if kind is None or not n or not secs or secs <= 0:
            continue  # a stock leg, or a leg that decoded nothing: not evidence either way
        rows.append({"arm": kind, "prompt": r["prompt"], "tok_s": n / secs, "leg": r["label"]})
    return rows


def jsonl_rows(path):
    return [{"arm": "plain" if r["arm"] in g.PLAIN_ARMS else "spec",
             "prompt": r.get("name") or r.get("prompt"), "tok_s": r["tok_s"], "leg": r.get("leg")}
            for r in g.load_rows(path)]


def score(label, rows, path, receipt):
    ratios, _ = g.per_prompt_ratios(rows)
    # repo-relative, so the verdict names the committed file and not this checkout
    where = path.relative_to(ROOT).as_posix()
    if not ratios:
        return {"run": label, "rows": where, "rows_sha256": sha256(path), "verdict": "UNSCORABLE"}
    values = list(ratios.values())
    low, high, mean = g.bootstrap_ci(values)
    verdict = g.gate(ratios, low, high, None)
    parity = (receipt or {}).get("token_parity") or {}
    return {
        "run": label, "rows": where, "rows_sha256": sha256(path),
        "prompts_paired": len(ratios),
        "prompt_ratio_min": min(values), "prompt_ratio_max": max(values),
        "prompts_at_or_above_2x": sum(v >= g.RATIO_FLOOR for v in values),
        "mean_ratio": mean, "ci95": [low, high],
        "token_parity": {"identical": parity.get("identical"), "legs": parity.get("legs")} if parity else None,
        "receipt_speedup": (receipt or {}).get("speedup"),
        "failed": verdict["failed"], "passed": verdict["passed"],
    }


def main():
    results = []
    for label, d in ABBA_RUNS:
        base = ROOT / d
        results.append(score(label, abba_rows(base / "rows.json"), base / "rows.json",
                             json.loads((base / "receipt.json").read_text())))
    for label, p in JSONL_RUNS:
        results.append(score(label, jsonl_rows(ROOT / p), ROOT / p, None))
    out = HERE / "local-decode-verdicts.json"
    out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
    print(f"{'mean':>6} {'ci95':>17} {'n':>3} {'>=2x':>4}  verdict  run")
    for r in results:
        if "mean_ratio" not in r:
            print(f"{'-':>6}  {r['verdict']}  {r['run']}")
            continue
        verdict = "PASS" if r["passed"] else "FAIL (" + ", ".join(r["failed"]) + ")"
        print(f"{r['mean_ratio']:6.3f} [{r['ci95'][0]:.3f}, {r['ci95'][1]:.3f}] {r['prompts_paired']:3d} "
              f"{r['prompts_at_or_above_2x']:4d}  {verdict}  {r['run']}")
    print("wrote", out.relative_to(ROOT))
    return 0 if any(r.get("passed") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
