#!/usr/bin/env python3
"""ABBA driver for the spec-decode margin-veto wall-clock proof.

Runs ls_bench.py once per (prompt, arm) in alternating arm order:

    rep even:  g13c -> specsplit-ng -> specsplit -> specveto
    rep odd:   specveto -> specsplit -> specsplit-ng -> g13c

Arms:
  g13c         monolith target decode (reference)
  specsplit-ng static heuristic spec decode (n-gram draft, no drafter)
  specsplit    static spec decode, model drafter, fixed K
  specveto     Tier-2 learned margin veto over the model-drafter loop

Each arm runs in a fresh ls_bench process, so worker load and channel
setup never leak into a neighbouring arm's timing. Token parity is
checked across all four arms per prompt; the merged report lands in
--out-dir/abba-summary.json.
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile

ARMS = ["g13c", "specsplit-ng", "specsplit", "specveto"]
DRAFT_ARMS = {"specsplit", "specveto"}
GAP_ARMS = {"g13c", "specsplit-ng", "specsplit", "specveto"}


def _parity_detail(t, ref, gaps, ref_gaps):
    """One run's token-parity verdict against the reference.

    zip() stops at the shorter sequence, so a run whose tokens are a
    strict prefix of the reference must count its missing tail too —
    otherwise a truncated run reads "exact" while the row's parity_0diff
    flag says the sequences differ. A length mismatch is not a tie.
    """
    n = min(len(t), len(ref))
    diffs = [i for i, (a, b) in enumerate(zip(t, ref)) if a != b]
    diffs += range(n, max(len(t), len(ref)))
    gaps = gaps or []
    if not diffs:
        return {"verdict": "exact", "n_diff": 0, "first_diff": None}
    i = diffs[0]
    first = {"pos": i,
             "got": t[i] if i < len(t) else None,
             "ref": ref[i] if i < len(ref) else None}
    if i < n:
        if 0 <= i - 1 < len(gaps):
            first["gap"] = gaps[i - 1]
        if 0 <= i - 1 < len(ref_gaps):
            first["ref_gap"] = ref_gaps[i - 1]
        near = min(first.get("gap", 9), first.get("ref_gap", 9)) <= 0.5
        verdict = "near_tie" if near else "diverged"
    else:
        verdict = "diverged"
    return {"verdict": verdict, "n_diff": len(diffs), "first_diff": first}


def _median(values):
    """Median tok/s for an arm's runs — the real middle: with the default
    --reps 2 the upper middle element is just the luckier of the two runs,
    which inflates every arm's rate and skews the speedup ratio below."""
    return statistics.median(values) if values else None


def run_arm(args, bench, prompt_ids, prompt_name, arm, rep, out_dir):
    # leaked workers from a prior failed arm steal cores and skew
    # wall-clock; sweep any worker carrying a agent session prefix
    subprocess.call(["pkill", "-f", "ls-worker-llamacpp.*--session agent"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rep_dir = os.path.join(out_dir, f"{prompt_name}-rep{rep}")
    os.makedirs(rep_dir, exist_ok=True)
    ids_path = os.path.join(rep_dir, "ids.json")
    with open(ids_path, "w") as f:
        json.dump(prompt_ids, f)
    out_path = os.path.join(rep_dir, f"{arm}.json")
    cmd = [sys.executable, bench,
           "--model", args.model,
           "--gguf-layers", str(args.gguf_layers),
           "--gguf-vocab", str(args.gguf_vocab),
           "--target-bin", args.target_bin,
           "--target-threads", str(args.target_threads),
           "--target-ctx", str(args.target_ctx),
           "--prompt-tokens", str(len(prompt_ids)),
           "--prompt-ids-file", ids_path,
           "--n-tokens", str(args.n_tokens),
           "--arms", "specsplit" if arm == "specsplit-ng" else arm,
           "--session", f"agent{prompt_name}r{rep}{arm.replace('-', '')}",
           "--out", out_path]
    if args.target_gpu_layers is not None:
        cmd += ["--target-gpu-layers", str(args.target_gpu_layers)]
    if arm in DRAFT_ARMS:
        cmd += ["--draft-gpu-layers", str(args.draft_gpu_layers)]
        cmd += ["--draft-model", args.draft_model,
                "--draft-layers", str(args.draft_layers),
                "--draft-threads", str(args.draft_threads),
                "--draft-bin", args.draft_bin or args.target_bin,
                "--n-draft", str(args.n_draft)]
        if args.draft_op:
            cmd += ["--draft-op"]
    if arm in GAP_ARMS:
        cmd += ["--send-logits"]
    if arm == "specveto":
        cmd += ["--veto-file", args.veto_file]
        if args.veto_log:
            cmd += ["--veto-log",
                    os.path.join(rep_dir, "veto-rounds.jsonl")]
    env = dict(os.environ,
               PYTHONPATH=os.path.dirname(os.path.dirname(bench)))
    t_log = os.path.join(rep_dir, f"{arm}.log")
    with open(t_log, "w") as lf:
        rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT,
                             env=env)
    if rc != 0 or not os.path.exists(out_path):
        return {"error": f"ls_bench rc={rc}", "log": t_log}
    rep_json = json.load(open(out_path))
    arm_key = "specsplit" if arm == "specsplit-ng" else arm
    return rep_json["arms"].get(arm_key, {"error": "arm missing"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gguf-layers", type=int, default=48)
    ap.add_argument("--gguf-vocab", type=int, default=151936)
    ap.add_argument("--target-bin", required=True)
    ap.add_argument("--target-threads", type=int, default=12)
    ap.add_argument("--target-ctx", type=int, default=8192)
    ap.add_argument("--draft-model", required=True)
    ap.add_argument("--draft-layers", type=int, default=28)
    ap.add_argument("--draft-threads", type=int, default=4)
    ap.add_argument("--draft-bin", default=None)
    ap.add_argument("--draft-op", action="store_true")
    ap.add_argument("--n-draft", type=int, default=4)
    ap.add_argument("--n-tokens", type=int, default=128)
    ap.add_argument("--veto-file", required=True)
    ap.add_argument("--veto-log", action="store_true",
                    help="also record veto-arm round JSONL per run")
    ap.add_argument("--prompts", required=True,
                    help="json file: {name: [token ids]}")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--arms", default=",".join(ARMS),
                    help="subset of arms to run; g13c and specveto are "
                    "always needed (reference and subject)")
    ap.add_argument("--target-gpu-layers", type=int, default=None,
                    help="layers of the target on the GPU (default: "
                    "ls_bench's own default)")
    ap.add_argument("--draft-gpu-layers", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    bench = os.path.join(os.path.dirname(__file__), "..", "layersplice",
                         "ls_bench.py")
    prompts = json.load(open(args.prompts))
    os.makedirs(args.out_dir, exist_ok=True)

    arms = [a for a in ARMS if a in args.arms.split(",")]
    if not {"g13c", "specveto"} <= set(arms):
        ap.error("--arms must keep g13c and specveto")
    results = {}
    for rep in range(args.reps):
        order = arms if rep % 2 == 0 else list(reversed(arms))
        for name, ids in prompts.items():
            for arm in order:
                print(f"[abba] rep{rep} {name} {arm}", flush=True)
                r = run_arm(args, bench, ids, name, arm, rep, args.out_dir)
                results.setdefault(name, {}).setdefault(arm, []).append(r)

    summary = {"arms": arms, "reps": args.reps,
               "n_tokens": args.n_tokens, "prompts": {}}
    parity_ok = True
    for name, by_arm in results.items():
        row = {"arms": {}, "parity_0diff": True,
               "specveto_exact": True}
        ref_runs = by_arm.get("g13c", [])
        ref = next((r.get("tokens") for r in ref_runs if r.get("tokens")),
                   None)
        ref_gaps = next(
            (r.get("logit_top2_gaps") for r in ref_runs
             if r.get("logit_top2_gaps")), [])
        for arm in arms:
            runs = by_arm.get(arm, [])
            toks = [r.get("tokens") for r in runs]
            dec = [r["decode_s"] for r in runs if "decode_s" in r]
            tps = [r["decode_tok_s"] for r in runs if "decode_tok_s" in r]
            spec = next((r["spec"] for r in runs if "spec" in r), {})
            med = _median(tps)
            # parity_detail per run: same taxonomy as ls_bench —
            # exact / near_tie (first-diff margin <= 0.5) / diverged
            details = []
            for r in runs:
                t = r.get("tokens")
                if t is None or ref is None:
                    continue
                details.append(_parity_detail(
                    t, ref, r.get("logit_top2_gaps"), ref_gaps))
            row["arms"][arm] = {
                "decode_s": dec, "decode_tok_s": tps,
                "decode_tok_s_mean": (round(sum(tps) / len(tps), 2)
                                      if tps else None),
                "decode_tok_s_median": (round(med, 2)
                                        if med is not None else None),
                "spec": spec or None,
                "parity_detail": details,
                "runs": [{"error": r.get("error")} for r in runs
                         if "error" in r]}
            if ref is not None and any(
                    t is not None and t != ref for t in toks):
                row["parity_0diff"] = False
            if arm == "specveto" and any(
                    d["verdict"] != "exact" for d in details):
                row["specveto_exact"] = False
                parity_ok = False
        summary["prompts"][name] = row
    summary["parity_0diff_all"] = parity_ok
    summary["specveto_exact_all"] = all(
        r["specveto_exact"] for r in summary["prompts"].values())
    base = {}
    for name, row in summary["prompts"].items():
        v = row["arms"]["specveto"]["decode_tok_s_median"]
        for arm in arms:
            b = row["arms"][arm]["decode_tok_s_median"]
            if v and b:
                base.setdefault(arm, []).append(v / b)
    summary["specveto_speedup_vs"] = {
        arm: round(sum(v) / len(v), 3) for arm, v in base.items()
        if arm != "specveto"}
    out = os.path.join(args.out_dir, "abba-summary.json")
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(json.dumps({k: v for k, v in summary.items()
                      if k != "prompts"}, indent=2))
    for name, row in summary["prompts"].items():
        print(name, "parity:", row["parity_0diff"], {
            a: r["decode_tok_s_mean"] for a, r in row["arms"].items()})


if __name__ == "__main__":
    main()
