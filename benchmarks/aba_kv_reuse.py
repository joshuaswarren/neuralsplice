"""ABBA benchmark: NeuralSplice prefix KV reuse against a stock stateless engine.

Workload (prefill-heavy): every request is one shared prefix of --prefix-len
tokens plus SUFFIX_LEN private tokens, answered with GEN greedy tokens. Two
arms, both driven client-side from this host:

  A  stock engine, POST /completion with cache_prompt=false: every request
     re-evaluates its whole prompt (stateless serving).
  B  NeuralSplice door, POST /v1/completions with a session root lease: the
     engine restores the leased root KV and evaluates only the rest.

--sparsity s is the share of the prefix evicted from the resident set: B leases
the first (1 - s) of the prefix and the engine re-evaluates the remainder
exactly, so A and B stay comparable token for token. At s = 0.5 the later half
of the prefix is still re-evaluated, so the gain cannot reach 2x: even at a
flat per-token cost the default sizes cap at 33088/16704 = 1.98x. Full prefix
reuse is --sparsity 0 (the default).

Schedule: one untimed warm-up per arm (for B it also fills the root), then
--superblocks of A,B,B,A over the same request set, so drift lands on both arms
alike. tok/s is workload tokens (prompt + generated) per request-second. The
speedup is the paired geometric mean of per-request tok/s ratios (B/A); the 95%
interval is a percentile bootstrap over the paired units.

PASS needs every request to succeed, B's measured cache_n within
REUSE_SLACK_TOKENS of the lease, A evaluating its whole prompt, identical raw
output ids on every paired request, speedup >= MIN_SPEEDUP and interval low >
MIN_CI_LOW. Exit 0 on PASS, 1 otherwise. A run that cannot show reuse is
reported as such, never as a speedup.

usage: python -m benchmarks.aba_kv_reuse --prefix-len 32k --sparsity 0.5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from http.client import HTTPException
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from abba_harness import abba

SUFFIX_LEN = 256  # private tokens per request on top of the shared prefix
GEN = 64  # generated tokens per request: a 32k prefix against 320 new tokens is prefill-heavy
SESSION = "aba-kv-reuse"
RESAMPLES = 2000
# the engine re-evaluates the boundary token and may round a restored prefix to a KV block
REUSE_SLACK_TOKENS = 64
MIN_SPEEDUP, MIN_CI_LOW = 2.0, 1.8
_WORDS = ("time", "year", "people", "way", "day", "man", "thing", "woman", "life", "child", "world", "school",
          "state", "family", "student", "group", "country", "problem", "hand", "part", "place", "case", "week",
          "company", "system", "program", "question", "work", "government", "number", "night", "point", "home",
          "water", "room", "mother", "area", "money", "story", "fact", "month", "lot", "right", "study", "book",
          "eye", "job", "word", "business", "issue", "side", "kind", "head", "house", "service", "friend",
          "father", "power", "hour", "game", "line", "end", "member", "law", "car", "city", "name", "team")


def parse_len(text):
    """Token count: a plain integer or one with a k/m (1024-based) suffix."""
    scale = {"k": 1024, "m": 1024 ** 2}.get(text[-1:].lower(), 1)
    try:
        n = int(text[:-1] if scale != 1 else text) * scale
    except ValueError:
        n = 0
    if n <= 0:
        raise SystemExit(f"expected a positive token count with an optional k/m suffix, got {text!r}")
    return n


def _positive(text):
    try:
        n = int(text)
    except ValueError:
        n = 0
    if n <= 0:
        raise SystemExit(f"expected a positive integer, got {text!r}")
    return n


def _sparsity(text):
    s = float(text)
    if not 0 <= s < 1:
        raise SystemExit(f"--sparsity must be in [0, 1): a full eviction leaves no root to lease, got {text!r}")
    return s


def _prose(rng, words):
    return " ".join(rng.choice(_WORDS) for _ in range(words)) + "."


def workload(prefix_len, requests, seed, tokenizer_url):
    """Token ids, tokenized once on the stock engine and sent raw to both arms.
    Each suffix starts with its own two-letter word (a distinct first letter for
    the first 26 requests, no leading space), so its first token differs from
    every other suffix's: an engine restores the root and never a previous
    request's suffix."""
    rng = random.Random(seed)
    root = []
    while len(root) < prefix_len:
        root += abba._ids(_prose(rng, 2048), tokenizer_url)
    suffixes = [
        abba._ids(f"{chr(97 + i % 26)}{chr(97 + i // 26 % 26)} " + _prose(rng, 512), tokenizer_url)[:SUFFIX_LEN]
        for i in range(requests)
    ]
    return [root[:prefix_len] + suffix for suffix in suffixes]


def _row(run, tokens):
    try:
        return run(tokens)
    except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError) as exc:
        return {"error": f"{type(exc).__name__}: {exc}"[:200]}


def measure(prompts, arms, *, superblocks):
    """One untimed warm-up per arm on the last request, then A,B,B,A per superblock."""
    for name in ("A", "B"):
        _row(arms[name], prompts[-1])
    rows = []
    for block in range(superblocks):
        for name, half in (("A", 0), ("B", 0), ("B", 1), ("A", 1)):
            rows += [{"arm": name, "block": block, "half": half, "request": i, "input_n": len(tokens),
                      **_row(arms[name], tokens)} for i, tokens in enumerate(prompts)]
    return rows


def bootstrap_ci(log_ratios, *, resamples=RESAMPLES, seed=0):
    """Percentile interval of the mean log-ratio over resamples of the paired units."""
    rng = random.Random(seed)
    n = len(log_ratios)
    means = sorted(statistics.fmean([log_ratios[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    return math.exp(means[int(0.025 * resamples)]), math.exp(means[int(0.975 * resamples) - 1])


def _tok_s(row):
    return (row["input_n"] + row["n_gen_actual"]) / row["wall_s"]


def _units(rows):
    """(A row, B row) per superblock half and request: A before B in the first half, B before A in the second."""
    index = {(r["arm"], r["block"], r["half"], r["request"]): r for r in rows}
    return [(a, index[("B", a["block"], a["half"], a["request"])]) for a in rows if a["arm"] == "A"]


def _lease_problem(row, root_prefix):
    """Why a splice row does not show a root restore at the lease, or None.

    door.zig reports ``timings.restored``, ``root_n`` and ``prompt_n`` instead
    of ``cache_n``; when those fields are present, a restore is proven by the
    flag and the evaluated tail. A requested ``root_n`` without ``restored`` is
    not a hit: the Python router sets it even when nothing was retained."""
    timings = row.get("server_timings") or {}
    if "restored" in timings or "root_n" in timings:
        root_n = timings.get("root_n")
        prompt_n = timings.get("prompt_n")
        want_prompt = row["input_n"] - root_prefix
        if (timings.get("restored") is True and root_n is not None
                and abs(root_n - root_prefix) <= REUSE_SLACK_TOKENS
                and prompt_n is not None
                and abs(prompt_n - want_prompt) <= REUSE_SLACK_TOKENS):
            return None
        return (f"restored={timings.get('restored')!r} root_n={root_n} prompt_n={prompt_n} "
                f"(want {want_prompt}+/-{REUSE_SLACK_TOKENS})")
    cache_n = row.get("cache_n")
    if cache_n is not None and abs(cache_n - root_prefix) <= REUSE_SLACK_TOKENS:
        return None
    return f"cache_n {cache_n}"


def summarize(rows, *, root_prefix):
    reasons = []
    errors = [r["error"] for r in rows if r.get("error")]
    if errors:
        reasons.append(f"request errors ({len(errors)}): {errors[0]}")
    off_lease = [problem for r in rows if r["arm"] == "B" and not r.get("error")
                 and (problem := _lease_problem(r, root_prefix)) is not None]
    if off_lease:
        reasons.append(f"reuse not measured at the lease on {len(off_lease)} requests: splice "
                       f"{off_lease[0]} against root_prefix {root_prefix}")
    if any(r.get("prompt_n") is not None and r["prompt_n"] < r["input_n"] for r in rows if r["arm"] == "A"):
        reasons.append("baseline reused KV: stock prompt_n below the prompt length, not a stateless baseline")
    units = _units(rows)
    valid = [(a, b) for a, b in units if not a.get("error") and not b.get("error")]
    identical = sum(a["tokens"] == b["tokens"] for a, b in valid)
    if identical != len(units):
        reasons.append(f"outputs differ on {len(units) - identical}/{len(units)} paired requests")
    log_ratios = [math.log(_tok_s(b) / _tok_s(a)) for a, b in valid]
    speedup = math.exp(statistics.fmean(log_ratios)) if log_ratios else None
    low, high = bootstrap_ci(log_ratios) if log_ratios else (None, None)
    if speedup is not None and speedup < MIN_SPEEDUP:
        reasons.append(f"speedup {speedup:.3f}x below {MIN_SPEEDUP}x")
    if low is not None and low <= MIN_CI_LOW:
        reasons.append(f"bootstrap 95% lower bound {low:.3f}x not above {MIN_CI_LOW}x")

    def arm(name):
        own = [r for r in rows if r["arm"] == name and not r.get("error")]
        return {"requests": len(own), "tok_s": statistics.fmean(map(_tok_s, own)) if own else None,
                "cache_n": sum(r["cache_n"] for r in own if r["cache_n"] is not None),
                "prompt_n": sum(r["prompt_n"] for r in own if r["prompt_n"] is not None)}

    return {"baseline": arm("A"), "splice": arm("B"),
            "parity": {"identical": identical, "total": len(units)}, "speedup": speedup, "ci95": [low, high],
            "verdict": "PASS" if not reasons else "FAIL", "reasons": reasons}


def _parse(argv):
    parser = argparse.ArgumentParser(prog="python -m benchmarks.aba_kv_reuse",
                                     description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prefix-len", type=parse_len, default=32768, help="shared prefix tokens per request")
    parser.add_argument("--sparsity", type=_sparsity, default=0.0,
                        help="fraction of the prefix evicted from the resident set and re-evaluated exactly")
    parser.add_argument("--baseline", default="http://127.0.0.1:8080",
                        help="stock llama-server: /tokenize and /completion")
    parser.add_argument("--splice", default="http://127.0.0.1:18092", help="NeuralSplice door: /v1/completions")
    parser.add_argument("--model", default="local", help="model id the door serves (GET /v1/models)")
    parser.add_argument("--requests", type=_positive, default=8, help="requests per arm run")
    parser.add_argument("--superblocks", type=_positive, default=4, help="A,B,B,A superblocks")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="also write the JSON report here")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse(argv)
    root_prefix = args.prefix_len - round(args.sparsity * args.prefix_len)
    try:
        prompts = workload(args.prefix_len, args.requests, args.seed, args.baseline)
    except OSError as exc:
        raise SystemExit(f"tokenize failed against {args.baseline}: {exc}") from exc
    arms = {
        "A": lambda tokens: abba.run_llama(args.baseline, tokens, GEN, cache_prompt=False),
        "B": lambda tokens: abba.run_router(args.splice, tokens, GEN, args.model, cache_prompt=True,
                                            session=SESSION, root_prefix=root_prefix),
    }
    rows = measure(prompts, arms, superblocks=args.superblocks)
    report = {
        "harness": "benchmarks.aba_kv_reuse",
        "workload": {"prefix_len": args.prefix_len, "sparsity": args.sparsity, "root_prefix": root_prefix,
                     "suffix_len": SUFFIX_LEN, "gen": GEN, "requests": args.requests,
                     "superblocks": args.superblocks, "seed": args.seed,
                     "prompt_ids_sha256": hashlib.sha256(json.dumps(prompts).encode()).hexdigest()},
        "arms": {"baseline": {"url": args.baseline, "request": "stock /completion, cache_prompt=false"},
                 "splice": {"url": args.splice, "model": args.model,
                            "request": "door /v1/completions, session root lease, cache_prompt=true"}},
        **summarize(rows, root_prefix=root_prefix),
    }
    text = json.dumps(report, indent=1)
    parity = report["parity"]
    print(f"{report['verdict']}: speedup {report['speedup']} ci95 {report['ci95']} "
          f"parity {parity['identical']}/{parity['total']}")
    for reason in report["reasons"]:
        print(f"  {reason}")
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n")
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
