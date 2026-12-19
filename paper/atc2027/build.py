"""Build the ATC draft with Python 3, latexmk, acmart and the ACM fonts."""

import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = HERE / "build"
SOURCE = HERE / "neuralsplice-atc2027.tex"
sys.path.insert(0, str(ROOT / "scripts"))
import sync_paper_tables as paper

# The ATC draft adds the verifier ablation from #208 to the original paper's evidence.
M6 = {
    "path": "receipts/2026-12-19-m6-conductor-v3/measurement.json",
    "sha256": "04232697d9f806455fe8b2c3dfb403e19b3fb61acfcbe7b1309a5443c3ee0d53",
}


def receipts():
    pins = json.loads((ROOT / paper.PINS).read_bytes())
    values = paper.Out()
    bridge = paper.verified(ROOT, pins["XKV64K"])
    runs = bridge["runs"]
    ids = paper.token_ids(runs[0]["tokens"])
    pairs = bridge["pairs"]
    if (bridge["prompt_tokens"] != 65536 or len(ids) != bridge["n_gen"]
            or any(run["tokens"] != ids for run in runs) or len(pairs) != 4):
        raise ValueError("64K handoff: expected matching continuations in every pair")
    remote, local = (paper.legs_mean(bridge, side) for side in "RL")
    values.put("xkv.64k.tokens", len(ids))
    values.put("xkv.64k.pairs", f"{sum(p['tokens_equal'] for p in pairs)}/{len(pairs)}")
    values.put("xkv.64k.remote", f"{remote:.2f}")
    values.put("xkv.64k.local", f"{local:.2f}")
    values.put("xkv.64k.speedup", f"{local / remote:.2f}")
    for key, run in zip(("r1", "l1", "l2", "r2"), runs, strict=True):
        if run["leg"] != key[0].upper():
            raise ValueError("64K handoff: expected split, receiver, receiver, split")
        values.put(f"xkv.{key}", f"{run['total_s']:.3f}")

    worker = paper.verified(ROOT, pins["ENGSTRATA3090"])
    count = paper.check_strata_panel(paper.verified(ROOT, pins["ENGSTRATA3090ROWS"]), worker)
    if worker["mode"] != "managed-decode" or not 0 < worker["accepted"] <= worker["offered"]:
        raise ValueError("RTX 3090: expected active managed decode")
    values.put("rtx.prompts", worker["prompts"])
    values.put("rtx.tokens", worker["n_decode"])
    values.put("engines.strata3090.parity", f"{count}/{count}")
    values.put("engines.strata3090.spec-k", worker["spec_k"])
    for clock, key in (("tok_s", "managed"), ("pure_decode_tok_s", "pure"), ("wall_tok_s", "wall")):
        control = "plain" if key == "managed" else f"{key}-plain"
        values.put(f"engines.strata3090.{key}", f"{worker['managed_' + clock]:.2f}")
        values.put(f"engines.strata3090.{control}", f"{worker['plain_' + clock]:.2f}")

    experiments = paper.verified(ROOT, M6)["runs"]
    budget = len(paper.token_ids(experiments["copy"]["summary"]["greedy_ids"]))
    values.put("m6.tokens", budget)
    for prompt in ("copy", "code"):
        run = experiments[prompt]
        rows = run["measurements"]
        arms = run["parameters"]["warmup"]
        if [r["arm"] for r in rows] != (arms + arms[::-1]) * 3:
            raise ValueError(f"M6 {prompt}: expected three forward/reverse pairs")
        if (not run["summary"]["matches_parent_greedy_ids"] or any(r["max_ulp"] for r in run["parity"])
                or len({r["cache_sha256"] for r in rows}) != 1 or any(r["tokens"] != budget for r in rows)):
            raise ValueError(f"M6 {prompt}: verifier, output or cache mismatch")
        rates = {}
        for arm in ("plain", "serial", "ane", "cpu"):
            rates[arm] = statistics.median(1000 * budget / r["decode_ms"] for r in rows if r["arm"] == arm)
            values.put(f"m6.{prompt}.{arm}", f"{rates[arm]:.2f}")
        if prompt == "copy":
            values.put("m6.copy.gain", round(100 * (rates["ane"] / rates["plain"] - 1)))
    return values


def main():
    values = receipts()
    paper.lint(SOURCE.read_text(), values)
    BUILD.mkdir(exist_ok=True)
    (BUILD / "receipts.tex").write_text(paper.generate(values))
    subprocess.run(
        ["latexmk", "-pdf", "-halt-on-error", "-interaction=nonstopmode", "-file-line-error", "-silent", SOURCE],
        cwd=BUILD, env={**os.environ, "BIBINPUTS": f"{HERE.parent}{os.pathsep}"}, check=True,
    )
    pdf = BUILD / SOURCE.with_suffix(".pdf").name
    log = pdf.with_suffix(".log").read_text(errors="replace")
    issues = re.findall(r"^.*(?:^!|undefined|multiply defined|Overfull|Missing character:).*$", log, re.M)
    if issues or not pdf.stat().st_size:
        raise SystemExit("PDF check failed:\n" + "\n".join(issues))
    aux = pdf.with_suffix(".aux").read_text()
    end = re.search(r"\\newlabel\{end:body\}\{\{[^}]*\}\{(\d+)\}", aux)
    if not end or int(end[1]) > 12:
        raise SystemExit("Cannot verify the ATC 12-page body limit")
    print(f"{pdf}: {end[1]} body pages, 0 errors, 0 unresolved references, 0 overfull boxes")


if __name__ == "__main__":
    main()
