#!/usr/bin/env python3
"""Recompute panel-summary.json from the four raw legs per K.

    python3 pool.py            # writes panel-summary.json next to this file
    python3 pool.py --check    # verify panel-summary.json matches the legs
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KS = ("1", "2", "3")
LEGS = ("P1", "M1", "M2", "P2")


def pooled(k, base=HERE):
    """Pool the four raw legs of panel-k{k}.

    Every failure names the leg: the panel directory holds an ABORTED leg
    log, and an aborted run has no decode or SUMMARY lines - the pooled
    divisions used to die as bare ZeroDivisionError, a malformed number
    like 1.2.3 crashed float() with no context, and a missing SUMMARY line
    raised AttributeError inside group().
    """
    ps = pt = ss = st = rounds = 0.0
    identical = total = 0
    for leg in LEGS:
        text = (Path(base) / f"strata-panel-k{k}" / f"{leg}.txt").read_text()
        for m in re.finditer(r"plain decode 192 tokens (\d+(?:\.\d+)?) s", text):
            pt += 192
            ps += float(m.group(1))
        if not leg.startswith("M"):
            continue
        for m in re.finditer(
            r"spec K=\d+: 192 tokens, (\d+) rounds \((\d+(?:\.\d+)?) tok/round\), decode (\d+(?:\.\d+)?) s",
            text,
        ):
            st += 192
            ss += float(m.group(3))
            rounds += int(m.group(1))
        sm = re.search(r"SUMMARY: (\d+) / (\d+) prompts identical", text)
        if sm is None:
            raise ValueError(
                f"panel-k{k}/{leg}.txt: no 'SUMMARY: N / M prompts identical' line")
        identical += int(sm.group(1))
        total += int(sm.group(2))
    if pt <= 0 or ps <= 0 or st <= 0 or ss <= 0:
        raise ValueError(
            f"panel-k{k}: a leg produced no usable decode timings "
            f"(plain {pt} tok over {ps} s, spec {st} tok over {ss} s); "
            "an aborted or empty leg cannot pool")
    plain, spec = pt / ps, st / ss
    return {
        "plain_tok_s": round(plain, 2),
        "spec_tok_s": round(spec, 2),
        "speedup": round(spec / plain, 4),
        "prompt_legs_identical": f"{identical}/{total}",
        "tokens_per_round": round(st / rounds, 3) if rounds else None,
    }


def build():
    ks = {k: pooled(k) for k in KS}
    best = max(ks, key=lambda k: ks[k]["speedup"])
    return {
        "engine": "strata-q4-lite",
        "host": "DGX Spark GB10",
        "model": "Qwen4-35B-A3B-Compact.strata",
        "drafter": "Qwen4-35B-A3B-MTP.strata (engine-native MTP, no NeuralSplice worker)",
        "n_decode": 192,
        "prompts_per_leg": 12,
        "legs_per_k": list(LEGS),
        "ks": ks,
        "best_k": int(best),
    }


if __name__ == "__main__":
    summary = build()
    out = HERE / "panel-summary.json"
    if "--check" in sys.argv:
        if json.loads(out.read_text()) != summary:
            raise SystemExit("panel-summary.json is stale: rerun pool.py")
        print("panel-summary.json matches the raw legs")
    else:
        out.write_text(json.dumps(summary, indent=1) + "\n")
        print(f"wrote {out}")
