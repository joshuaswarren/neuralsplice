"""Median paired KL difference between two arms, with a 95% bootstrap interval. usage: analyse.py run.jsonl"""

import json
import sys
from collections import defaultdict

import numpy as np

FIRST, LAST = "question_first", "question_last"
PAIRS = [
    ("default", "reuse", (FIRST, LAST)),
    ("default", "random_recompute", (FIRST, LAST)),
    ("keep50", "keep50_random", (FIRST, LAST)),
    ("default", "default_first_probe", (LAST, FIRST)),
    ("keep50", "keep50_first_probe", (LAST, FIRST)),
]

rows = defaultdict(dict)
with open(sys.argv[1]) as f:
    for r in map(json.loads, f):
        rows[r["layout"], r["arm"]][r["case"]] = r
cases = sorted(rows[FIRST, "default"])
size = sorted(r["message"] for r in rows[FIRST, "default"].values())
print(f"{len(cases)} cases, message tokens {size[0]} to {size[-1]}, {size.count(320)} cut at 320")
parity = max(r["kl"] for x in (FIRST, LAST) for r in rows[x, "recompute_all"].values())
print(f"largest KL of recompute_all {parity:.1e}")
rng = np.random.default_rng(0)
for a, b, layouts in PAIRS:
    for layout in layouts:
        d = np.array([rows[layout, a][c]["kl"] - rows[layout, b][c]["kl"] for c in cases])
        lo, hi = np.percentile(np.median(rng.choice(d, (20000, len(d))), axis=1), [2.5, 97.5])
        print(f"{layout:15} {a} - {b}: {np.median(d):+.5f} [{lo:+.5f}, {hi:+.5f}]")
for (layout, arm), got in rows.items():
    full = rows[layout, "full_prefill"]
    changed, right = sum(not r["same"] for r in got.values()), sum(r["gold"] for r in got.values())
    lost = sum(full[c]["gold"] and not got[c]["gold"] for c in got)
    print(f"{layout:15} {arm:20} changed {changed:3} right {right:3} lost {lost:3}")
