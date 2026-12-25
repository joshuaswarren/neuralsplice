#!/usr/bin/env python3
"""Re-derive each engines-table speedup from its per-leg rows, independently of the paper generator.

For every managed-decode row pinned in paper/verified_receipts.json, decode tok/s of the managed (B) legs over
the plain (A) legs, from rows.json (sum n_decode / sum decode_s, prefill excluded), must equal the speedup the
sibling receipt.json states, within TOL. Exit 0 only if every row agrees.
"""
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "paper" / "verified_receipts.json"
ROWS_KEYS = ("ENGNGM1ROWS", "ENGVULKANM1ROWS", "VROWS3090", "ENGNG5060ROWS", "DFLASH25060ROWS", "ENGSTRATA3090ROWS")
TOL = 2e-3


def _checked_rate(rows, arm):
    """Sum(n)/sum(s) over one arm's decode legs, refusing leg shapes whose
    ratio would be meaningless. A verifier that scores sign-flipped or
    non-finite values would verify the very receipts it exists to check:
    negative-over-negative ratios come out positive and pass, and an
    all-zero time sum is a division by zero instead of a named refusal.
    Whole zero legs (n_decode 0 and no decode time -- the receipts carry
    20 of the 532 pinned legs) add nothing and stay legal; time without
    tokens or tokens without time do not."""
    legs = [r for r in rows if r.get("arm") == arm]
    if not legs:
        raise ValueError("rows need both plain (A) and managed (B) legs")
    total_n = 0
    total_s = 0.0
    for r in legs:
        n, s = r["n_decode"], r["decode_s"]
        for name, v in (("n_decode", n), ("decode_s", s)):
            if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v < 0:
                raise ValueError(f"{arm} leg {name} {v!r} is not a finite non-negative number")
        if (n == 0) != (s == 0):
            raise ValueError(f"{arm} leg pairs n_decode {n} with decode_s {s}: "
                             "a decode leg has both or neither")
        total_n += n
        total_s += s
    if total_s <= 0:
        raise ValueError(f"{arm} legs sum to {total_s!r} decode seconds")
    return total_n / total_s


def ratio(rows):
    plain = [r for r in rows if r.get("arm") == "A"]
    managed = [r for r in rows if r.get("arm") == "B"]
    if not plain or not managed:
        raise ValueError("rows need both plain (A) and managed (B) legs")
    return _checked_rate(rows, "B") / _checked_rate(rows, "A")


def main():
    pins = json.loads(PINS.read_text())
    bad = 0
    for key in ROWS_KEYS:
        rows_path = ROOT / pins[key]["path"]
        rows = json.loads(rows_path.read_text())
        rows = rows if isinstance(rows, list) else rows["rows"]
        stated = json.loads((rows_path.parent / "receipt.json").read_text())["speedup"]
        got = ratio(rows)
        ok = abs(got - stated) <= TOL
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {key:<16} from rows {got:.3f}  receipt {stated:.3f}  ({rows_path.parent.name})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
