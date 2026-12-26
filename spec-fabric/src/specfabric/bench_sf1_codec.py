"""Matched ABBA before/after benchmark for the SF1 wire codec.

The draft<->verify IPC path serializes one DraftStep per speculative step on
the proxy and deserializes it on the verifier, then serializes the
VerifyVerdict back. Before this change every block walked per-element
``struct.Struct.pack``/``unpack_from`` calls (one call per token, per top-k
entry, per logprob), and decode copied the payload plus every block out of the
receive buffer. The candidate packs each block with a single vectorized
``struct.pack``/``unpack_from`` over a computed format string and decodes
through zero-copy ``memoryview`` slices.

Baseline is loaded from an extracted copy of the pre-change ``protocol.py``
(e.g. ``git show <base-sha>:spec-fabric/src/specfabric/protocol.py``) under an
alias module name so both implementations run in one process.

Usage:
    python3 -m specfabric.bench_sf1_codec --base-file base_protocol.py
    python3 -m specfabric.bench_sf1_codec --base-file base_protocol.py --quick --json out.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path
from types import ModuleType

from specfabric import protocol as cand


def load_base(path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location("specfabric._bench_base_protocol", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sampled_step(mod: ModuleType, step_id: int = 7, depth: int = 16, k: int = 8):
    vocab = mod.VocabFingerprint(vocab_size=32000, fingerprint=0xDEADBEEF12345678)
    topk = tuple(
        tuple((p * 977 + i * 131 + 11, -0.05 * (i + 1)) for i in range(k))
        for p in range(depth)
    )
    return mod.DraftStep(
        step_id=step_id,
        vocab=vocab,
        tokens=tuple(table[0][0] for table in topk),
        selected_logprobs=tuple(table[0][1] for table in topk),
        topk=topk,
        engine="codec-bench-draft",
    )


def _greedy_step(mod: ModuleType, step_id: int = 9, depth: int = 16):
    return mod.DraftStep(
        step_id=step_id,
        vocab=mod.VocabFingerprint(vocab_size=32000, fingerprint=0xDEADBEEF12345678),
        tokens=tuple(1000 + 7 * i for i in range(depth)),
    )


def _verdict(mod: ModuleType, step_id: int = 7, positions: int = 16, k: int = 8):
    return mod.VerifyVerdict(
        step_id=step_id,
        vocab=mod.VocabFingerprint(vocab_size=32000, fingerprint=0xDEADBEEF12345678),
        n_accept=positions - 1,
        bonus_token=4242,
        resample_token=mod.NO_TOKEN,
        resample_logprob=None,
        target_topk=tuple((i * 37 + 3, -0.1 * (i + 1)) for i in range(k)),
        position_topk=tuple(
            tuple((p * 331 + i * 17 + 1, -0.2 * (i + 1)) for i in range(k))
            for p in range(positions)
        ),
        engine="codec-bench-target",
    )


def _once(fn, *args) -> float:
    t0 = time.perf_counter_ns()
    fn(*args)
    return (time.perf_counter_ns() - t0) / 1e3


def abba(base_fn, cand_fn, args_a, args_b, iters: int) -> tuple[float, float]:
    """Interleaved A/B/B/A timing; returns (base_us, cand_us) medians."""
    base_t: list[float] = []
    cand_t: list[float] = []
    # warmup
    for _ in range(8):
        base_fn(*args_a)
        cand_fn(*args_b)
    for _ in range(iters):
        base_t.append(_once(base_fn, *args_a))
        cand_t.append(_once(cand_fn, *args_b))
        cand_t.append(_once(cand_fn, *args_b))
        base_t.append(_once(base_fn, *args_a))
    return statistics.median(base_t), statistics.median(cand_t)


def _step_key(d) -> tuple:
    return (d.step_id, d.tokens, d.selected_logprobs, d.topk, d.engine)


def _verdict_key(v) -> tuple:
    return (
        v.step_id, v.n_accept, v.bonus_token, v.resample_token,
        v.resample_logprob, v.target_topk, v.position_topk, v.engine,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-file", required=True,
                    help="extracted pre-change protocol.py (git show <sha>:...)")
    ap.add_argument("--iters", type=int, default=120)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--json", metavar="PATH")
    args = ap.parse_args()
    if args.quick:
        args.iters = 30

    base = load_base(args.base_file)
    prompt = tuple((i * 17 + 3) % 31999 for i in range(8192))

    # ---------------- parity gate: bytes must be identical ----------------
    pairs = [
        ("draft_step_sampled", _sampled_step(cand), _sampled_step(base),
         cand.encode_draft_step, base.encode_draft_step),
        ("draft_step_greedy", _greedy_step(cand), _greedy_step(base),
         cand.encode_draft_step, base.encode_draft_step),
        ("verdict", _verdict(cand), _verdict(base),
         cand.encode_verify_verdict, base.encode_verify_verdict),
    ]
    frames = {}
    for name, cobj, bobj, cenc, benc in pairs:
        cf, bf = cenc(cobj), benc(bobj)
        if cf != bf:
            print(f"PARITY FAIL {name}: encoded frames differ", file=sys.stderr)
            return 2
        frames[name] = cf
    if cand.encode_prompt_frame(prompt) != base.encode_prompt_frame(prompt):
        print("PARITY FAIL prompt_frame: encoded frames differ", file=sys.stderr)
        return 2
    frames["prompt"] = cand.encode_prompt_frame(prompt)

    if _step_key(cand.decode_draft_step(frames["draft_step_sampled"])) != _step_key(
        base.decode_draft_step(frames["draft_step_sampled"])
    ):
        print("PARITY FAIL: decoded draft steps differ", file=sys.stderr)
        return 2
    if _verdict_key(cand.decode_verify_verdict(frames["verdict"])) != _verdict_key(
        base.decode_verify_verdict(frames["verdict"])
    ):
        print("PARITY FAIL: decoded verdicts differ", file=sys.stderr)
        return 2
    if cand.decode_prompt_frame(frames["prompt"]) != base.decode_prompt_frame(frames["prompt"]):
        print("PARITY FAIL: decoded prompts differ", file=sys.stderr)
        return 2
    print("PARITY: all encoded frames byte-identical, all decodes equal")

    # ---------------- ABBA timing ----------------
    stages = [
        ("draft_step_encode", base.encode_draft_step, cand.encode_draft_step,
         (_sampled_step(base),), (_sampled_step(cand),)),
        ("draft_step_decode", base.decode_draft_step, cand.decode_draft_step,
         (frames["draft_step_sampled"],), (frames["draft_step_sampled"],)),
        ("verdict_encode", base.encode_verify_verdict, cand.encode_verify_verdict,
         (_verdict(base),), (_verdict(cand),)),
        ("verdict_decode", base.decode_verify_verdict, cand.decode_verify_verdict,
         (frames["verdict"],), (frames["verdict"],)),
        ("prompt_encode", base.encode_prompt_frame, cand.encode_prompt_frame,
         (prompt,), (prompt,)),
        ("prompt_decode", base.decode_prompt_frame, cand.decode_prompt_frame,
         (frames["prompt"],), (frames["prompt"],)),
    ]
    results = {}
    print(f"\n{'stage':<22} {'base_us':>10} {'cand_us':>10} {'speedup':>8}")
    for name, bfn, cfn, barg, carg in stages:
        b_us, c_us = abba(bfn, cfn, barg, carg, args.iters)
        speed = b_us / c_us if c_us > 0 else float("inf")
        results[name] = {"base_us": b_us, "cand_us": c_us, "speedup": speed}
        print(f"{name:<22} {b_us:>10.2f} {c_us:>10.2f} {speed:>7.2f}x")

    # Per-step IPC codec cost each side pays: draft-step encode+decode plus
    # verdict encode+decode (the wire bytes crossing in both directions).
    step_base = sum(results[s]["base_us"] for s in (
        "draft_step_encode", "draft_step_decode", "verdict_encode", "verdict_decode"))
    step_cand = sum(results[s]["cand_us"] for s in (
        "draft_step_encode", "draft_step_decode", "verdict_encode", "verdict_decode"))
    step_speed = step_base / step_cand
    results["per_step_ipc_codec"] = {
        "base_us": step_base, "cand_us": step_cand, "speedup": step_speed
    }
    print(f"{'per_step_ipc_codec':<22} {step_base:>10.2f} {step_cand:>10.2f} {step_speed:>7.2f}x")

    if args.json:
        Path(args.json).write_text(json.dumps({"iters": args.iters, "stages": results}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
