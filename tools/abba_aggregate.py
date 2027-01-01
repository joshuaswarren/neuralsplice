#!/usr/bin/env python3
"""Aggregate a combined ABBA bench log and gate on token-exact digests.

Input: one or more log paths (or dirs) containing lines like

    ==== cycle=3 arm=head ====
    argmax_v128256_r16 wall_ns=     123.4 cpu_ns=     120.1 evals=    1.0 digest=205ea507e9881d22

Prints a markdown table per case (stock/head CPU medians, head p95, CPU and wall
speedups, wins, digest count) plus the geomean CPU speedup. Exits 1 if any case
has more than one distinct digest across all runs, or any digest differs from
the PR #540 claimed digest (token-exactness across arms AND machines).
"""
import glob
import json
import math
import os
import re
import statistics
import sys

EXPECTED = {
    "argmax_v128256_r16": "205ea507e9881d22",
    "argmax_v151936_r32": "cb6be2cebe355c97",
    "argmax_v248320_r32": "d29c4a8af8820e02",
    "argmax_v248320_r64": "fbfb8d4478539025",
    "argmax_v248323_r29_tail": "44f09e15c2305b51",
    "argmax_v65536_r32_noisy": "a80dd7291125cffd",
    "argmax_v16384_r16_iso": "1f23f9ac1616c425",
    "index_build_v16384_d512_r32": "63a5170802ad818f",
}
SEP = re.compile(r"^====\s*cycle=(\S+)\s+arm=(\S+)\s*====\s*$")
LINE = re.compile(r"^(\S+)\s+wall_ns=\s*(\S+)\s+cpu_ns=\s*(\S+)\s+evals=\s*(\S+)\s+digest=([0-9a-f]+)\s*$")


def iter_files(args):
    for a in args:
        if os.path.isdir(a):
            yield from sorted(glob.glob(os.path.join(a, "*.log")))
        else:
            yield a


def load(args):
    data = {}  # case -> arm -> list of (wall_ns, cpu_ns, evals, digest)
    for path in iter_files(args):
        arm = None
        with open(path) as fh:
            for raw in fh:
                line = raw.strip()
                sep = SEP.match(line)
                if sep:
                    arm = sep.group(2)
                    continue
                m = LINE.match(line)
                if not m:
                    continue
                if arm is None:
                    raise SystemExit(f"{path}: bench line before any ==== arm= separator: {line}")
                case, wall, cpu, evals, digest = m.groups()
                data.setdefault(case, {"stock": [], "head": []})[arm].append(
                    (float(wall), float(cpu), float(evals), digest))
    return data


def p95(xs):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = max(1, int(round(0.95 * len(xs))))
    return xs[min(k, len(xs)) - 1]


def main():
    data = load(sys.argv[1:])
    if not data:
        print("NO DATA PARSED")
        return 1
    rows, fails = [], []
    print("| case | stock cpu med (ms) | head cpu med (ms) | head cpu p95 (ms) | cpu speedup | wall speedup | wins(head<stock) | distinct digests | digest==PR |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for case, arms in sorted(data.items()):
        for arm in ("stock", "head"):
            if not arms[arm]:
                fails.append(f"{case}: missing arm {arm}")
        sc = [x[1] for x in arms["stock"]]
        hc = [x[1] for x in arms["head"]]
        sw = [x[0] for x in arms["stock"]]
        hw = [x[0] for x in arms["head"]]
        digs = {x[3] for x in arms["stock"] + arms["head"]}
        if len(digs) != 1:
            fails.append(f"{case}: {len(digs)} distinct digests")
        ok_pr = None
        if case in EXPECTED:
            ok_pr = digs == {EXPECTED[case]}
            if not ok_pr:
                fails.append(f"{case}: digest {sorted(digs)} != PR {EXPECTED[case]}")
        cpu_sp = statistics.median(sc) / statistics.median(hc)
        wall_sp = statistics.median(sw) / statistics.median(hw)
        wins = sum(1 for a, b in zip(hc, sc) if a < b)
        print(f"| {case} | {statistics.median(sc)/1e6:.3f} | {statistics.median(hc)/1e6:.3f} "
              f"| {p95(hc)/1e6:.3f} | {cpu_sp:.2f}x | {wall_sp:.2f}x | {wins}/{len(hc)} "
              f"| {len(digs)} | {'yes' if ok_pr else 'NO' if ok_pr is False else 'n/a'} |")
        rows.append({"case": case, "stock_cpu_ms_med": statistics.median(sc)/1e6,
                     "head_cpu_ms_med": statistics.median(hc)/1e6,
                     "head_cpu_ms_p95": p95(hc)/1e6, "cpu_speedup": cpu_sp,
                     "wall_speedup": wall_sp, "wins": wins, "n": len(hc),
                     "digests": sorted(digs)})
    geo = math.exp(sum(math.log(r["cpu_speedup"]) for r in rows) / len(rows))
    print(f"\nruns: stock={sum(len(r) for r in (d['stock'] for d in data.values()))//len(data)} "
          f"head={sum(len(r) for r in (d['head'] for d in data.values()))//len(data)} per case "
          f"(cases={len(rows)})")
    print(f"geomean cpu speedup: {geo:.2f}x")
    if fails:
        print("FAILURES:", "; ".join(fails))
        return 1
    print("DIGESTS OK: one distinct digest per case, matching PR #540's claimed digests (token-exact)")
    out = os.path.join(os.path.dirname(sys.argv[1]) or ".", "summary.json")
    with open(out, "w") as fh:
        json.dump({"rows": rows, "geomean_cpu_speedup": geo}, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
