#!/usr/bin/env python3
"""Render benchmarks.aba_sparse_spec reports as Markdown, for a CI step summary or a receipt README.

    tools/render_sparse_spec.py report.json [another.json ...]

One table row per report: the target and its drafter, the prefix, the paired
speedup and its interval, token parity, drafts accepted against offered, the
decode-only ratio (the door's managed time against the stock server's predicted
time: the part of the gain that is speculation, which on a CPU is usually a
loss), and the verdict with its reasons. A view only: the harness is the gate.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SPEED_NOTE = ("Effective tok/s counts prompt and generated tokens, including the reused root, divided by "
              "wall time per request and averaged over requests. Speedup is the paired geometric mean. "
              "CPU results do not measure GPU performance.")


def _x(value):
    return "n/a" if value is None else f"{value:.2f}x"


def _rate(arm):
    value = arm["tok_s"]
    return "n/a" if value is None else f"{value:.2f}"


def _control(report):
    """How stock's own prompt cache (arm C) scored against A and B; n/a without the control."""
    c = report.get("stock_cache_control")
    if not c:
        return "n/a"
    return f"C=A {c['identical_to_baseline']}/{c['total']}, B=C {c['splice_identical_to_it']}/{c['total']}"


def _first_difference(report):
    differences = report.get("parity", {}).get("differences") or []
    if not differences:
        return ""
    first = differences[0]
    return (f"; first at request {first['request']} index {first['index']}: A {first['baseline_id']} "
            f"B {first['splice_id']} C {first['stock_cache_id']}")


def row(report):
    parity, spec, decode, ci = report["parity"], report["spec"], report["decode"], report["ci95"]
    interval = "n/a" if ci[0] is None else f"[{_x(ci[0])}, {_x(ci[1])}]"
    accepted = "n/a" if spec["offered"] is None else f"{spec['accepted']}/{spec['offered']}"
    drafter = report["drafter"]
    return (f"| {report.get('target') or '?'} | {drafter['file']} ({drafter['variant']}) | "
            f"{report['workload']['root_prefix']}/{report['workload']['prefix_len']} | "
            f"{_rate(report['baseline'])} | {_rate(report['splice'])} | {_x(report['speedup'])} | {interval} | "
            f"{parity['identical']}/{parity['total']} | {accepted} | {_x(decode['ratio'])} | "
            f"{_control(report)} | {report['verdict']}{_first_difference(report)} |")


def render(reports):
    lines = [("| Target | Drafter | Root/prefix | Stock tok/s | Combined tok/s | Speedup | 95% CI | Parity | "
              "Drafts | Decode-only | Stock cache | Verdict |"),
             "|---|---|---:|---:|---:|---:|---|---|---:|---:|---|---|"]
    lines += [row(r) for r in reports]
    for r in reports:
        lines += [f"- {r.get('target') or '?'}: {reason}" for reason in r["reasons"][1:]]
    lines.append(SPEED_NOTE)
    return "\n".join(lines)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        raise SystemExit(__doc__)
    print(render([json.loads(Path(p).read_text()) for p in argv]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
