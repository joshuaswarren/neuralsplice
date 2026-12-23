#!/usr/bin/env python3
"""Fit managed-verify round cost against verified rows per round, from committed receipt rows.json files.

For each receipt: plain step time = mean(A decode_s / n_decode); B legs give rows/round (verify_rows /
rounds) and verify ms/round (verify_us / rounds). Cost is normalized by that receipt's own plain step so
GPUs compare. Least-squares fit: cost_ratio = a + b * rows. Prints the fit and the speedup ceiling for a
free drafter with 100% acceptance: speedup(K) = (K + 1) / (a + b * (K + 1)).
"""
import json
import sys

RECEIPTS = [
    ("5060 Ti ngram-simple", "receipts/2026-12-16-5060ti-ngram-managed/rows.json"),
    ("5060 Ti DFlash2", "receipts/2026-12-16-5060ti-dflash2-managed-decode/rows.json"),
    ("5060 Ti draft-mtp", "receipts/2026-12-17-5060ti-mtp-managed/rows.json"),  # optional: not on main until merged
    ("3090 DFlash2 K=2", "receipts/2026-12-16-rtx3090-qwen4-dflash2-managed/heldout-k2/rows.json"),
]
# Shown for comparison only, NOT in the fit: a different regime (see docs/moe-verify-cost-model.md).
OTHER = [
    ("GB10 DFlash2 (managed)", "receipts/2026-12-15-gb10-dflash2-managed-decode/rows.json"),
    ("GB10 DFlash2 (base-quiet)", "receipts/2026-12-16-gb10-dflash2-base-quiet/rows.json"),
]


def load_rows(path):
    with open(path) as fh:
        d = json.load(fh)
    return d if isinstance(d, list) else d.get("rows", [])


def summarize(path):
    try:
        rows = load_rows(path)
    except FileNotFoundError:
        return None
    plain = [r["decode_s"] / r["n_decode"] * 1e3 for r in rows if r.get("arm") == "A" and r.get("n_decode")]
    legs = [r for r in rows if r.get("arm") == "B" and r.get("rounds") and r.get("verify_rows") and r.get("verify_us")]
    if not plain or not legs:
        return None
    step = sum(plain) / len(plain)
    rounds = sum(r["rounds"] for r in legs)
    rows_pr = sum(r["verify_rows"] for r in legs) / rounds
    ms_pr = sum(r["verify_us"] for r in legs) / rounds / 1e3
    return step, rows_pr, ms_pr, len(legs)


def main():
    pts = []
    print(f"{'receipt':<24} {'plain ms':>9} {'rows/rd':>8} {'verify ms':>10} {'ratio':>6} {'legs':>5}")
    for name, path in RECEIPTS:
        s = summarize(path)
        if s is None:
            print(f"{name:<24} (no per-round verify data)")
            continue
        step, rows_pr, ms_pr, n = s
        pts.append((rows_pr, ms_pr / step))
        print(f"{name:<24} {step:9.2f} {rows_pr:8.2f} {ms_pr:10.2f} {ms_pr / step:6.2f} {n:5d}")
    if len(pts) < 2:
        sys.exit("need >= 2 receipts with verify data")
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    a = my - b * mx
    worst = max(abs(a + b * x - y) / y for x, y in pts)
    print(f"\nfit: verify_cost / plain_step = {a:.2f} + {b:.2f} * rows   (max residual {100 * worst:.1f}%, {n} points)")
    print("ceiling, free drafter and 100% acceptance:")
    for k in (1, 2, 3, 7):
        print(f"  K={k}: {(k + 1) / (a + b * (k + 1)):.2f}x")
    print(f"  K->inf: {1 / b:.2f}x")
    print("\nfused next-round draft (FuseSpec, arXiv:2612.37709): one more draft of R rows costs b * R plain steps")
    print("and Eq. 9 credits it with at most one token, so at plain-decode speed it can only pay below 1/b rows:")
    print(f"  1/b = {1 / b:.1f} rows; the paper's 16-row draft costs {16 * b:.1f} plain steps")
    print("\nnot in the fit (different regime), ratio vs fit-predicted:")
    for name, path in OTHER:
        s = summarize(path)
        if s:
            step, rows_pr, ms_pr, n = s
            print(f"  {name:<26} rows/rd {rows_pr:5.2f} ratio {ms_pr / step:5.2f}  fit-predicted {a + b * rows_pr:5.2f}")


if __name__ == "__main__":
    main()
