#!/usr/bin/env python3
"""G24 acceptance gate: DFlash2 suffix drafting on local decode.

The goal is stated as two numbers, so this tool computes exactly those two
numbers and nothing else:

  * speed   -- an ABBA-paired spec/plain tok/s ratio whose bootstrap CI lower
               bound is above 1.9x, from a benchmark run on the local host;
  * quality -- a perplexity delta against the BF16 baseline under 5%.

Why a gate rather than a median. `tools/dflash2_bench.py` prints a median per
arm. A median of the spec arm against a median of the plain arm is not paired:
the two arms are measured at different points of the run, so machine drift
lands entirely on the difference. ABBA ordering exists to cancel that drift,
and it only cancels if the ratio is formed inside each prompt, from the plain
legs that bracket the spec legs, before anything is averaged.

Why a bootstrap. The prompts are the sampling unit, not the tokens. Resampling
the per-prompt ratios with replacement and taking the percentile interval is
the interval that answers "how much of this gain survives a different prompt
set". A CI lower bound above 1.9x is the claim; a point estimate is not.

    python3 tools/g24_abba_gate.py --rows rows.jsonl \
        --ppl-baseline 6.42 --ppl-candidate 6.51

Rows are JSONL with at least ``arm`` (``plain``/``spec``, or ``natorig``/
``dflash2``), ``prompt`` and ``tok_s``. ``leg`` (run order index) is optional
and only used to report the pairing it found. Exit code is 0 only when both
clauses hold; a run that cannot be scored exits 2 and never "passes".
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

PLAIN_ARMS = {"plain", "natorig"}
SPEC_ARMS = {"spec", "dflash2"}

RATIO_FLOOR = 2.0      # the goal's point estimate
CI_FLOOR = 1.9         # the goal's bootstrap lower bound
PPL_CEILING = 0.05     # 5% relative delta against BF16
# A draft only chooses which rows are verified; every emitted token is the
# target's own argmax, so the perplexities are the same number. A delta that
# large and in the *better* direction is not a win, it is a mistyped baseline,
# a different tokenizer, or a shorter context. Refuse it as loudly as a loss.
PPL_IMPROVE_FLOOR = -0.05
ALPHA = 0.05           # two-sided 95% interval
DEFAULT_ITERS = 10000
DEFAULT_SEED = 20261229


def arm_kind(arm):
    """Map a benchmark's arm name onto the two sides of the comparison."""
    name = str(arm or "").strip().lower()
    if name in PLAIN_ARMS:
        return "plain"
    if name in SPEC_ARMS:
        return "spec"
    return None


def per_prompt_ratios(rows):
    """Spec/plain ratio inside each prompt, never across prompts.

    Every prompt contributes one ratio: the mean of its spec legs over the mean
    of its plain legs. Under ABBA order the plain legs bracket the spec legs,
    so a drift that is linear over the run moves both means by the same factor
    and cancels in the quotient. Prompts with no timed leg on either side, or
    with a non-positive plain mean, are dropped rather than silently imputed --
    a prompt that cannot be paired is not evidence either way.
    """
    plain, spec, legs = {}, {}, {}
    for row in rows:
        kind = arm_kind(row.get("arm"))
        tok_s = row.get("tok_s")
        # The harnesses disagree on this field: tools/dflash2_bench.py writes
        # "name", older panels write "prompt". Both are the pairing key.
        name = row.get("prompt", row.get("name"))
        if kind is None or name is None or not isinstance(tok_s, (int, float)) or tok_s <= 0:
            continue
        bucket = plain if kind == "plain" else spec
        bucket.setdefault(name, []).append(float(tok_s))
        legs.setdefault(name, {"plain": [], "spec": []})[kind].append(row.get("leg"))

    ratios = {}
    for name in sorted(set(plain) & set(spec)):
        base = statistics.mean(plain[name])
        if base <= 0:
            continue
        ratios[name] = statistics.mean(spec[name]) / base
    return ratios, legs


def bootstrap_ci(values, iters=DEFAULT_ITERS, seed=DEFAULT_SEED, alpha=ALPHA):
    """Percentile bootstrap CI for the mean, resampling the given units.

    ``values`` must be the independent units -- here, one ratio per prompt.
    Returns (low, high, mean). With no values the interval is undefined and the
    caller is expected to fail the gate, not to read a number.
    """
    if not values:
        raise ValueError("no paired ratios to bootstrap")
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(iters):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    lo = means[int((alpha / 2) * iters)]
    hi = means[min(iters - 1, int((1 - alpha / 2) * iters))]
    return lo, hi, statistics.mean(values)


def perplexity_delta(baseline, candidate):
    """Relative perplexity change against the BF16 baseline."""
    if not baseline or baseline <= 0:
        raise ValueError("BF16 perplexity baseline must be positive")
    return (candidate - baseline) / baseline


def gate(ratios, low, high, ppl=None, ppl_ceiling=PPL_CEILING):
    """Both clauses, or a named reason. Never a partial pass."""
    mean = statistics.mean(ratios.values()) if ratios else 0.0
    checks = {
        "point_ratio": {"value": mean, "floor": RATIO_FLOOR, "ok": mean >= RATIO_FLOOR},
        "ci_low": {"value": low, "floor": CI_FLOOR, "ok": low > CI_FLOOR},
    }
    if ppl is None:
        checks["perplexity"] = {"value": None, "ceiling": ppl_ceiling, "ok": False,
                                "why": "no perplexity numbers supplied"}
    else:
        checks["perplexity"] = {"value": ppl, "ceiling": ppl_ceiling,
                                "ok": PPL_IMPROVE_FLOOR < ppl < ppl_ceiling}
    failed = [k for k, v in checks.items() if not v["ok"]]
    return {"passed": not failed, "failed": failed, "checks": checks, "prompts": len(ratios)}


def load_rows(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rows", required=True, help="ABBA rows JSONL from the benchmark")
    ap.add_argument("--ppl-baseline", type=float, default=None, help="BF16 perplexity")
    ap.add_argument("--ppl-candidate", type=float, default=None, help="suffix-drafted perplexity")
    ap.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--json", default=None, help="write the verdict here")
    args = ap.parse_args(argv)

    try:
        rows = load_rows(args.rows)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"cannot read rows: {exc}", file=sys.stderr)
        return 2
    if not rows:
        print("rows file is empty", file=sys.stderr)
        return 2

    ratios, legs = per_prompt_ratios(rows)
    if not ratios:
        print("no prompt had a timed leg on both sides; nothing to score", file=sys.stderr)
        return 2

    low, high, mean = bootstrap_ci(list(ratios.values()), iters=args.iters, seed=args.seed)

    ppl = None
    if args.ppl_baseline is not None and args.ppl_candidate is not None:
        ppl = perplexity_delta(args.ppl_baseline, args.ppl_candidate)

    verdict = gate(ratios, low, high, ppl)

    print(f"prompts paired: {len(ratios)}")
    for name, r in ratios.items():
        print(f"  {name:<24} {r:.3f}x")
    print(f"mean ratio {mean:.3f}x, {int((1-ALPHA)*100)}% bootstrap CI "
          f"[{low:.3f}, {high:.3f}] over {args.iters} resamples")
    if ppl is not None:
        print(f"perplexity delta {ppl*100:+.2f}% vs BF16")
    else:
        print("perplexity delta: not supplied")
    for name, check in verdict["checks"].items():
        mark = "ok" if check["ok"] else "FAIL"
        print(f"  {name:<12} {mark}")
    print("VERDICT:", "PASS" if verdict["passed"] else f"FAIL ({', '.join(verdict['failed'])})")

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"verdict": verdict, "ratios": ratios, "legs": legs,
             "mean": mean, "ci": [low, high], "iters": args.iters, "seed": args.seed,
             "ppl_delta": ppl}, indent=2, sort_keys=True))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
