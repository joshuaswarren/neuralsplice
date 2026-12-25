#!/usr/bin/env python3
"""metacontroller_gate.py — SHA-256 locked promotion gate for SPLM checkpoints.

Adapted from the NousResearch/proof-finder gate pattern: a trained
metacontroller checkpoint may be promoted into the serving path ONLY if
all three locks pass:

  (a) Harness lock: every file named in the lockfile hashes to its
      recorded SHA-256 — the oracle/benchmark harness cannot drift.
  (b) Parity lock: the Phase-1 parity report shows 100% bit-exact
      passes (zero tolerated mismatches).
  (c) ABBA lock: matched ABBA wall-clock tok/s of the steered
      configuration STRICTLY beats BOTH the static-K and the
      unsteered baselines.

Lockfile schema (JSON):
  {"harness": {"<path>": "<sha256hex>", ...}}

Parity report (JSON):
  {"cases": [{"name": ..., "bit_exact": true}, ...]}

ABBA report (JSON):
  {"steered_tok_s": F, "static_k_tok_s": F, "unsteered_tok_s": F}

On success the checkpoint is copied to --promote-to and a receipt JSON
is written alongside it (<dest>.receipt.json). Exit 0 = promoted,
exit 1 = refused (reasons on stderr and in the receipt when requested).
"""

import argparse
import hashlib
import math
from pathlib import Path
import json
import shutil
import sys


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(lockfile_path, parity_path, abba_path):
    """Return (ok, reasons, details)."""
    reasons = []
    details = {}

    lock = json.loads(Path(lockfile_path).read_bytes())
    harness = lock.get("harness", {})
    if not harness:
        reasons.append("lockfile has no harness entries")
    mismatched = []
    for path, want in harness.items():
        try:
            got = sha256(path)
        except OSError as e:
            mismatched.append({"path": path, "error": str(e)})
            continue
        if got.lower() != want.lower():
            mismatched.append({"path": path, "want": want, "got": got})
    if mismatched:
        reasons.append(f"harness SHA-256 mismatch ({len(mismatched)} files)")
    details["harness_checked"] = len(harness)
    details["harness_mismatch"] = mismatched

    parity = json.loads(Path(parity_path).read_bytes())
    cases = parity.get("cases", [])
    n_pass = sum(1 for c in cases if c.get("bit_exact") is True)
    if not cases:
        reasons.append("parity report has no cases")
    elif n_pass != len(cases):
        reasons.append(f"parity {n_pass}/{len(cases)} bit-exact (need 100%)")
    details["parity_pass"] = n_pass
    details["parity_total"] = len(cases)

    abba = json.loads(Path(abba_path).read_bytes())
    try:
        steered = float(abba["steered_tok_s"])
        static_k = float(abba["static_k_tok_s"])
        unsteered = float(abba["unsteered_tok_s"])
        if not all(math.isfinite(v) and v > 0.0 for v in (steered, static_k, unsteered)):
            raise ValueError("tok/s values must be finite and positive")
    except (KeyError, TypeError, ValueError, OverflowError) as e:
        reasons.append(f"abba report missing/invalid field: {e}")
        steered = static_k = unsteered = 0.0
    else:
        if not steered > static_k:
            reasons.append(f"steered {steered} tok/s <= static-K {static_k} tok/s")
        if not steered > unsteered:
            reasons.append(f"steered {steered} tok/s <= unsteered {unsteered} tok/s")
    details["tok_s"] = {"steered": steered, "static_k": static_k, "unsteered": unsteered}

    return (not reasons), reasons, details


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--checkpoint", required=True, help="SPLM blob to promote")
    p.add_argument("--lockfile", required=True)
    p.add_argument("--parity-report", required=True)
    p.add_argument("--abba-report", required=True)
    p.add_argument("--promote-to", help="destination path; omit to audit only")
    p.add_argument("--receipt", help="write verdict JSON here (default <dest>.receipt.json)")
    a = p.parse_args(argv)

    ok, reasons, details = check(a.lockfile, a.parity_report, a.abba_report)
    verdict = {
        "promoted": ok and bool(a.promote_to),
        "checkpoint": a.checkpoint,
        "checkpoint_sha256": sha256(a.checkpoint),
        "reasons": reasons,
        **details,
    }

    if ok and a.promote_to:
        shutil.copyfile(a.checkpoint, a.promote_to)
        verdict["promoted_to"] = a.promote_to
        print(f"PROMOTED {a.checkpoint} -> {a.promote_to}")
    elif ok:
        print("PASS (audit only — no --promote-to given)")
    else:
        for r in reasons:
            print(f"REFUSE: {r}", file=sys.stderr)

    rcpt = a.receipt or (a.promote_to + ".receipt.json" if a.promote_to else None)
    if rcpt:
        with open(rcpt, "w") as f:
            json.dump(verdict, f, indent=2, sort_keys=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
