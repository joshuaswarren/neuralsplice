#!/usr/bin/env python3
"""Aggregate ABBA bench logs: abba/<cycle>-<arm>.log with bench_merlin_head output lines.

Prints a markdown table (per case: stock/head CPU medians, wall medians, speedups,
digest set) and fails (exit 1) if any case has more than one distinct digest across
all runs, or if any digest differs from the PR #540 claimed digest.
"""
import glob
import json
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
LINE = re.compile(r"^(\S+)\s+wall_ns=(\S+)\s+cpu_ns=(\S+)\s+evals=(\S+)\s+digest=([0-9a-f]+)\s*$")


def load(dirname):
    data = {}  # case -> arm -> list of (wall_ns, cpu_ns, evals, digest)
    for path in sorted(glob.glob(os.path.join(dirname, "*.log"))):
        arm = "stock" if "-stock" in os.path.basename(path) else "head"
        with open(path) as fh:
            for line in fh:
                m = LINE.match(line.strip())
                if not m:
                    continue
                case, wall, cpu, evals, digest = m.groups()
                data.setdefault(case, {"stock": [], "head": []})[arm].append(
                    (float(wall), float(cpu), float(evals), digest))
    return data


def p95(xs):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    # nearest-rank
    k = max(1, int(round(0.95 * len(xs))))
    return xs[min(k, len(xs)) - 1]


def main():
    dirname = sys.argv[1] if len(sys.argv) > 1 else "abba"
    data = load(dirname)
    if not data:
        print("NO DATA PARSED from", dirname)
        return 1
    rows = []
    digest_fail = []
    print("| case | stock cpu med (ms) | head cpu med (ms) | head p95 cpu (ms) | cpu speedup | wall speedup | wins(head<stock) | digests distinct | digest==PR |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for case, arms in sorted(data.items()):
        for arm in ("stock", "head"):
            if not arms[arm]:
                print(f"MISSING ARM {arm} for {case}")
                digest_fail.append(case)
        sc = [x[1] for x in arms["stock"]]
        hc = [x[1] for x in arms["head"]]
        sw = [x[0] for x in arms["stock"]]
        hw = [x[0] for x in arms["head"]]
        digs = {x[3] for x in arms["stock"] + arms["head"]}
        if len(digs) != 1:
            digest_fail.append(case)
        ok_pr = digs == {EXPECTED[case]} if case in EXPECTED else None
        if ok_pr is False:
            digest_fail.append(case + ":digest-mismatch")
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
    import math
    geo = math.exp(sum(math.log(r["cpu_speedup"]) for r in rows) / len(rows))
    print(f"\ngeomean cpu speedup: {geo:.2f}x over {len(rows)} cases")
    if digest_fail:
        print("DIGEST FAILURES:", digest_fail)
        return 1
    print("DIGESTS OK: single distinct digest per case and matching PR #540 claims")
    with open(os.path.join(dirname, "summary.json"), "w") as fh:
        json.dump({"rows": rows, "geomean_cpu_speedup": geo}, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
