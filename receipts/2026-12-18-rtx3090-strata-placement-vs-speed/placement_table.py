#!/usr/bin/env python3
"""Strata plain-decode speed against the share of experts on the card, from the engine logs of the locked-table runs in the sibling receipts.

Usage: placement_table.py   (reads ../2026-12-18-rtx3090-strata-mtp-memlock/** and ../2026-12-18-rtx3090-strata-verify-kprof/*.log)
The untraced runs are fitted; the traced kprof runs are listed but excluded from the fit (the tracer slows decode about 1.3x)."""
import re
from pathlib import Path

R = Path(__file__).resolve().parents[1]
M = R / "2026-12-18-rtx3090-strata-mtp-memlock"
K = R / "2026-12-18-rtx3090-strata-verify-kprof"
RUNS = [
    ("old build K2", M / "panel-k2-oldbuild.log", True),
    ("BW fast K2", M / "panel-k2-bw-fast.log", True),
    ("BW fast K1", M / "panel-k1-bw-fast.log", True),
    ("BW exact K2", M / "panel-k2-bw-exact.log", True),
    ("interleave P1 (plain only)", M / "interleave" / "P1.log", True),
    ("interleave M1", M / "interleave" / "M1.log", True),
    ("interleave M2", M / "interleave" / "M2.log", True),
    ("interleave P2 (plain only)", M / "interleave" / "P2.log", True),
    ("kprof P (traced)", K / "P.log", False),
    ("kprof M1 (traced)", K / "M1.log", False),
    ("kprof M2 (traced)", K / "M2.log", False),
]
def parse_log(name, path):
    """One run's (pct, free, tokens-per-second), with every absence named.

    The sibling receipt holds an aborted leg: a log without decode lines
    divided zero by zero here, and a missing header line raised TypeError
    on re.search(...)[1].
    """
    text = path.read_text(errors="replace")
    pct = re.search(r"of \d+ MiB of experts on the card \((\d+(?:\.\d+)?) %", text)
    free = re.search(r"card free before (\d+(?:\.\d+)?) GiB", text)
    if pct is None or free is None:
        raise ValueError(f"{name}: no 'experts on the card' or 'card free before' header")
    plain = [(int(a), float(b))
             for a, b in re.findall(r"plain decode (\d+) tokens (\d+(?:\.\d+)?) s", text)]
    if not plain:
        raise ValueError(f"{name}: no plain decode lines - an aborted run cannot be tabled")
    tps = sum(n for n, _ in plain) / sum(s for _, s in plain)
    return float(pct.group(1)), float(free.group(1)), tps


rows = []
for name, path, fit in RUNS:
    rows.append((name, *parse_log(name, path), fit))
print(f"{'process':28s} {'experts on card':>16s} {'card free at start':>19s} {'plain tok/s':>12s}")
for name, pct, free, tps, fit in sorted(rows, key=lambda r: r[1]):
    print(f"{name:28s} {pct:14.1f} % {free:16.2f} GiB {tps:12.2f}{'' if fit else '   (traced, not fitted)'}")


def fit_line(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        # identical x values (or y values) have no slope and no correlation:
        # the divisions below are zeros and NaNs that would print as a fit.
        raise ValueError("degenerate fit: x or y values are all identical")
    b = sxy / sxx
    return b, my - b * mx, sxy / (sxx * syy) ** 0.5


use = [r for r in rows if r[4]]
b, a, r = fit_line([r[1] for r in use], [r[3] for r in use])
print(f"\nplain tok/s = {a:.1f} + {b:.2f} x (% of experts on card)   r = {r:.3f}   over {len(use)} untraced processes, {min(r[1] for r in use):.1f}-{max(r[1] for r in use):.1f} %")
b2, a2, r2 = fit_line([r[2] for r in use], [r[1] for r in use])
print(f"% of experts on card = {a2:.1f} + {b2:.2f} x (GiB free when the engine started)   r = {r2:.3f}")
