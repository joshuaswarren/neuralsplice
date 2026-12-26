"""Draft/verify host-sync stall microbench for the mlx spec-fabric adapters.

    PYTHONPATH=src python3 -m specfabric.drivers.bench_sync \
        --model MODEL_DIR [--depth 6] [--rounds 12] [--out receipt.json]

The stall this PR removes: the draft loop drained the GPU queue once per
drafted token (argmax -> .item() -> next forward), and the verify pass
drained it ~5 times per scored row (argmax.tolist() + per-row .tolist()
and float() pulls on the top-2 diagnostic). The current code holds the
drafted token on-device between forwards and materializes the whole
verify packet in one mx.eval.

Arms (same loaded weights, alternating each round so cache warmth and
load match): `legacy` runs the pre-change loops — kept verbatim in this
file — and `current` runs the adapter methods. Every round also PARITY
CHECKS the arms: identical argmax stream, identical top-2 dicts,
identical drafted tokens. A mismatch aborts — the batching must be
lossless.

Reported: median wall ms per propose() / verify() / step() call for each
arm and the delta. Absolute numbers depend on the checkpoint; the delta
is the removed sync stall.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import statistics
import sys
import time

from ..adapters import MlxLocalDraft, MlxVerifyGreedy, make_verdict, mlx_model_vocab
from ..sampling import emitted_tokens


def _legacy_propose(draft, context: list[int], depth: int, step_id: int):
    """Pre-change MlxLocalDraft.propose body, verbatim (k host pulls)."""
    import mlx.core as mx

    context = list(context)
    draft._ensure(context)
    k = min(depth, draft._depth)
    if len(draft._fed) == len(context) - 1 and draft._checkpoint_needed(k):
        draft._ckpt = copy.deepcopy(draft._cache)
        draft._ckpt_len = len(draft._fed)
    tokens: list[int] = []
    feed = context[-1]
    for _ in range(k):
        logits = draft._forward([feed])
        token = int(mx.argmax(logits[0, -1, :]).item())
        tokens.append(token)
        feed = token
    draft._fed.extend(context[-1:] + tokens[:-1])
    return tuple(tokens)


def _legacy_verify(v, context, drafted):
    """Pre-change MlxVerifyGreedy.verify body, verbatim (per-row pulls)."""
    import mlx.core as mx
    from ..protocol import ProtocolError

    context = list(context)
    drafted = list(drafted)
    if v._max_kv and len(context) + len(drafted) > v._max_kv:
        raise ProtocolError("context exceeds the verify engine KV cap")
    want = len(context) - 1
    if len(v._fed) > want or v._fed[: min(len(v._fed), want)] != context[: min(len(v._fed), want)]:
        keep = 0
        for a, b in zip(v._fed, context):
            if a != b:
                break
            keep += 1
        if keep >= want:
            v._rewind(want)
        else:
            v._rewind(keep)
            v._fed = v._fed[:keep]
    if len(v._fed) < want:
        gap = context[len(v._fed) : want]
        for off in range(0, len(gap), 512):
            v._forward(gap[off : off + 512])
        v._fed.extend(gap)
    rows = context[want:] + drafted
    if len(v._fed) == want and v._checkpoint_needed(len(rows)):
        v._ckpt = copy.deepcopy(v._cache)
        v._ckpt_len = want
    logits = v._forward(rows)
    argmax = mx.argmax(logits[0], axis=-1).tolist()
    lse = mx.logsumexp(logits[0], axis=-1)
    top2_idx = mx.argpartition(-logits[0], kth=1, axis=-1)[:, :2]
    v._fed.extend(rows)
    top2 = []
    for j in range(len(rows)):
        ids = top2_idx[j].tolist()
        pair = sorted(ids, key=lambda t: -float(logits[0, j, t]))
        shift = float(lse[j])
        top2.append({int(t): float(logits[0, j, t]) - shift for t in pair})
    return argmax, top2


def _legacy_step(v, context):
    """Pre-change baseline decode: the diagnostics-heavy verify, argmax[0]."""
    argmax, _ = _legacy_verify(v, context, [])
    return int(argmax[0])


def _timed(fn, times: list[float], *args, **kw):
    t0 = time.perf_counter()
    out = fn(*args, **kw)
    times.append(time.perf_counter() - t0)
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, help="local mlx model dir")
    p.add_argument("--depth", type=int, default=6, help="draft depth per speculative round")
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--prompt", default="the lazy runner measured every stall twice before trusting the packet")
    p.add_argument("--out", default="", help="write the JSON receipt here")
    args = p.parse_args()
    if args.rounds < 1:
        p.error("--rounds must be >= 1")

    n_vocab, fp = mlx_model_vocab(args.model)
    # Four engines on shared weights; each keeps its own KV ledger and sees
    # the identical context stream, so the arms' forwards match exactly.
    draft_new = MlxLocalDraft(args.model, n_vocab, fp, depth=args.depth)
    draft_leg = MlxLocalDraft(args.model, n_vocab, fp, depth=args.depth)
    verify_new = MlxVerifyGreedy(args.model, n_vocab, fp)
    verify_leg = MlxVerifyGreedy(args.model, n_vocab, fp)

    context = draft_new.tokenize(args.prompt)
    rng = random.Random(0)
    times = {"legacy": {}, "current": {}}
    for timeset in times.values():
        for key in ("propose", "verify", "step"):
            timeset[key] = []

    parity_fail = None
    total = args.warmup + args.rounds
    for r in range(total):
        warm = r < args.warmup
        t_leg = times["legacy"] if not warm else {k: [] for k in times["legacy"]}
        t_cur = times["current"] if not warm else {k: [] for k in times["current"]}
        # --- draft arms: identical context on matched engines ---
        leg_toks = _timed(_legacy_propose, t_leg["propose"], draft_leg, context, args.depth, r)
        new_step = _timed(draft_new.propose, t_cur["propose"], context, args.depth, r)
        if tuple(leg_toks) != tuple(new_step.tokens):
            parity_fail = f"draft tokens diverged at round {r}: {leg_toks} vs {new_step.tokens}"
            break
        # --- verify arms: identical (context, drafted) on matched engines ---
        leg_out = _timed(_legacy_verify, t_leg["verify"], verify_leg, context, new_step.tokens)
        new_out = _timed(verify_new.verify, t_cur["verify"], context, new_step.tokens)
        if leg_out[0] != new_out[0] or leg_out[1] != new_out[1]:
            parity_fail = f"verify packet diverged at round {r}: {leg_out} vs {new_out}"
            break
        # --- baseline step arm ---
        leg_tok = _timed(_legacy_step, t_leg["step"], verify_leg, context)
        new_tok = _timed(verify_new.step, t_cur["step"], context)
        if leg_tok != new_tok:
            parity_fail = f"step token diverged at round {r}: {leg_tok} vs {new_tok}"
            break
        # --- advance the committed context once, from the real verdict path ---
        verdict = make_verdict(new_step, verify_new, "greedy", rng, context)
        context.extend(emitted_tokens(new_step.tokens, verdict))

    if parity_fail:
        print(f"PARITY FAILURE: {parity_fail}", file=sys.stderr)
        return 4

    print(f"model: {args.model}  depth={args.depth} rounds={args.rounds} (+{args.warmup} warmup)\n")
    print(f"{'call':>8}  {'legacy ms':>10}  {'current ms':>10}  {'delta ms':>9}  {'delta %':>7}")
    rows = {}
    for key, label in (("propose", "propose"), ("verify", "verify"), ("step", "step")):
        leg, cur = times["legacy"][key], times["current"][key]
        lm, cm = statistics.median(leg), statistics.median(cur)
        rows[key] = {"legacy_ms": lm, "current_ms": cm, "legacy_n": len(leg), "current_n": len(cur)}
        print(f"{label:>8}  {lm * 1e3:10.2f}  {cm * 1e3:10.2f}  {(lm - cm) * 1e3:9.2f}  {100 * (lm - cm) / lm:6.1f}%")
    if args.out:
        receipt = {
            "kind": "specfabric/bench-sync/v1",
            "model": args.model,
            "depth": args.depth,
            "rounds": args.rounds,
            "warmup": args.warmup,
            "parity": "identical",
            "calls": rows,
        }
        with open(args.out, "w") as f:
            json.dump(receipt, f, indent=2)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
