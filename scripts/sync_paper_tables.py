#!/usr/bin/env python3
"""Generate paper/receipts.tex from hash-pinned receipts; --check never writes.

Every measured number in the paper comes from here: tables are emitted as
\\rtab{name} floats and prose values as \\rv{key}. The manuscript is linted so a
measurement literal typed by hand, or an unknown key, fails the check.

Register a result in paper/verified_receipts.json only after review of
workload, engine engagement, warmup, and controls. GAP1, GAP2, GAP3A, and GAP3B
accept a JSON `rows` array in baseline/candidate/candidate/baseline order. Use
the unsuffixed keys for a canonical Qwen4 `model`, or append `_INKLING` for
Inkling-2-Mini. Each row carries measured `wall_s` and complete `ids`. A pin
with `values` transcribes numbers from a prose receipt: each value must occur
inside its quoted anchor, and the anchor inside the pinned bytes.
A hash pin identifies what was reviewed; it does not attest to hardware.
"""

import argparse
import hashlib
import json
import math
import re
import statistics
import tempfile
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
PAPER = "paper/neuralsplice.tex"
GENERATED = "paper/receipts.tex"
PINS = "paper/verified_receipts.json"
ABLATIONS = "paper/ablations.json"
CUDA_ARMS = {
    "native": "Plain llama-server",
    "draft": "Native draft-simple",
    "k1": "Fixed $K=1$",
    "k2": "Fixed $K=2$",
    "k3": "Fixed $K=3$",
    "k4": "Fixed $K=4$",
    "online": "Online bandit",
    "splm": "Learned SPLM",
}
GAPS = ("1", "2", "3A", "3B")
FAMILIES = (
    ("Qwen4 family", "Qwen4", ""),
    ("Inkling-2-Mini", "Inkling-2-Mini", "_INKLING"),
)
# Managed-decode coverage across worker engines: each key pins one
# engine's newest verified receipt. ENGPRISMML is optional; the row renders
# pending without it. ENGVULKANM1ROWS pins the per-leg IDs behind
# ENGVULKANM1 so the table can count only the independent decode legs.
ENGINE_KEYS = (
    "ENGLLAMA3090", "ENGADAPT5060", "ENGVULKANM1", "ENGVULKANM1ROWS",
    "ENGMLXCPU", "ENGSTRATA", "ENGSTRATA3090", "ENGSTRATA3090ROWS", "ENGPRISMML",
    "ENGNGM1MAX", "ENGNGM1ROWS", "ENGNG5060", "ENGNG5060ROWS",
    "ENGLLAMAGB10", "ENGPRISMGB10", "STRATABGB10",
)
REQUIRED = {
    "C14", "X32", "X14", "FROZEN3", "GAP2C", "GAP2C_HQ1", "GAP2C_HQ2",
    "GAP2C_HQ3", "GAP2CNOTE", "XKVSAMEHOST", "XKV64K", "XKV64KNOTE",
    "XKV3090_16K", "XKV3090_48K", "HELDOUT5090", "MARGINVETO", "SPLITVERIFY",
    "SPLITVERIFY5060", "COST5060", "PANEL5060", "PROOF2", "PROOF2HELDOUT", "GB10HELDOUT",
    "PROOF3", "PROOF3CTX8K", "GAP3CVERIFY", "CPUVERIFY", "DFLASH2GB10",
    "TIER2ANE", "M6LATENCY", "M6THERMAL", "MARGINVETO", "CONDUCTORV4", "CONDUCTORV5",
    "GB10DENSEVERIFY", "GB10VETO32",
    "GB10VETO14", "DFLASH25060", "DFLASH25060ROWS", "VROWS3090",
    "STRATAWIN", "STRATAWIN3090", "STRATAK1", "STRATAK2", "STRATAK3", "PLACE5060",
    "MLXQ4MTP", "STRATACLI3090", "STRATACOMPACT",
}


class Sample(NamedTuple):
    arm: str
    wall_s: float
    tokens: int
    exact: bool


class Out:
    """Everything the manuscript may quote: prose values and table floats."""

    def __init__(self):
        self.values = {}
        self.tables = {}

    def put(self, key, value):
        if key in self.values:
            raise ValueError(f"duplicate receipt value: {key}")
        self.values[key] = str(value)


def verified(root, pin):
    path = Path(pin["path"])
    resolved = (root / path).resolve()
    if path.is_absolute() or not resolved.is_relative_to(root):
        raise ValueError(f"receipt path escapes the repository: {path}")
    text_pin = "values" in pin
    admissible = (".json", ".jsonl", ".md", ".log") if text_pin else (".json", ".jsonl")
    if resolved.suffix not in admissible or "quarantined" in (
        *path.parts,
        *resolved.relative_to(root).parts,
    ):
        raise ValueError(f"not an admissible receipt: {path}")
    raw = resolved.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    if text_pin:
        text = raw.decode("utf-8")
        for key, (value, anchor) in pin["values"].items():
            # The value must stand alone in the anchor: 1.625 is not a reading of 21.625.
            alone = re.search(rf"(?<![\d.]){re.escape(value)}(?!\d|\.\d)", anchor)
            if not alone or anchor not in text:
                raise ValueError(f"{path}: transcribed value {key} is not in the receipt")
        return {key: value for key, (value, _) in pin["values"].items()}
    if resolved.suffix == ".jsonl":
        return [json.loads(l) for l in raw.splitlines() if l.strip()]
    receipt = json.loads(raw)
    if not isinstance(receipt, (dict, list)):
        raise TypeError(f"expected a JSON receipt object or row list: {path}")
    return receipt


def token_ids(ids):
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(i) is not int or i < 0 for i in ids)
    ):
        raise ValueError("expected nonempty integer token IDs")
    return ids


def sample(row, ref):
    ids = token_ids(row["ids"])
    wall = row["wall_s"]
    if len(ids) != len(ref):
        raise ValueError("ABBA legs have different token counts")
    if type(wall) not in (int, float) or not math.isfinite(wall) or wall <= 0:
        raise ValueError("expected a positive, finite measured wall_s")
    return Sample(row["arm"], wall, len(ids), ids == ref)


def abba(rows, arms):
    if [row["arm"] for row in rows] != list(arms + arms[::-1]):
        raise ValueError(f"invalid ABBA order for {', '.join(arms)}")
    ref = token_ids(rows[0]["ids"])
    return [sample(row, ref) for row in rows]


def of_arm(samples, name):
    return [s for s in samples if s.arm == name]


def tok_s(samples):
    if not all(s.exact for s in samples):
        return "--"
    return f"{sum(s.tokens for s in samples) / sum(s.wall_s for s in samples):.2f}"


def parity(samples):
    return f"{sum(s.exact for s in samples)}/{len(samples)}"


def ms(x):
    """Milliseconds to two decimals, rounding a receipt's exact half up."""
    return str(Decimal(str(x)).quantize(Decimal("0.01"), ROUND_HALF_UP))


def r2(x):
    """Two decimals from a receipt that stores four; refuse a tie it cannot resolve."""
    if f"{x:.4f}".endswith("50"):
        raise ValueError(f"cannot round {x} to two decimals without the raw value")
    return f"{x:.2f}"


def pct(new, base):
    return f"{(new / base - 1) * 100:+.1f}".replace("-", "$-$")


def thousands(n):
    return f"{n:,}".replace(",", "{,}")


def close(got, want, tol, what):
    if abs(got - want) > tol:
        raise ValueError(f"{what} does not recompute from its receipt")


# Identifiers with underscores (sm_120, Q4_K_M) read correctly only in monospace.
IDENTIFIER = re.compile(r"(?<![{\\\w])([A-Za-z0-9-]+(?:\\_[A-Za-z0-9]+)+)")


def _row_cells(row):
    """Cells in a row, counting \\multicolumn spans."""
    n = row.count(" & ") + 1
    for m in re.finditer(r"\\multicolumn\{(\d+)\}", row):
        n += int(m.group(1)) - 1
    return n


def table(columns, heading, rows, caption, label, *, wide=False, font_size=r"\small", tabcolsep="4.5pt"):
    row_end = r" \\"
    env = "table*" if wide else "table"
    # A row wider than the column spec is a fatal pdflatex error
    # ("Extra alignment tab"), so refuse to emit one.
    for r in rows:
        if r.startswith(RULE):
            continue
        if _row_cells(r) > len(columns):
            raise ValueError(
                f"{label}: row has {_row_cells(r)} cells for {len(columns)} "
                f"columns: {r[:90]}"
            )
    return IDENTIFIER.sub(r"\\texttt{\1}", "\n".join(
        (
            rf"\begin{{{env}}}[t]",
            rf"\centering{font_size}\setlength{{\tabcolsep}}{{{tabcolsep}}}",
            rf"\begin{{tabular}}{{@{{}}{columns}@{{}}}}",
            r"\toprule",
            heading + row_end,
            r"\midrule",
            *(r if r.startswith(r"\midrule") and r.endswith("%") else r + row_end for r in rows),
            r"\bottomrule",
            r"\end{tabular}",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            rf"\end{{{env}}}",
        )
    ))


RULE = r"\midrule%"


def cuda_table(receipt, out):
    rows = receipt["rows"]
    domains = ("reasoning", "prose", "code")
    arms = tuple(CUDA_ARMS)
    legs = tuple(enumerate(arms + arms[::-1], 1))
    if [(r["leg"], r["arm"]) for r in rows] != [leg for leg in legs for _ in domains]:
        raise ValueError("C14: invalid forward/reverse arm order")
    if {(r["leg"], r["domain"]) for r in rows} != {
        (n, d) for n, _ in legs for d in domains
    }:
        raise ValueError("C14: each leg must contain each domain once")
    per_domain = {d: abba([r for r in rows if r["domain"] == d], arms) for d in domains}
    samples = [s for group in per_domain.values() for s in group]
    cells = []
    for arm, label in CUDA_ARMS.items():
        runs = of_arm(samples, arm)
        rates = [
            tok_s(of_arm(per_domain[d], arm)) for d in ("code", "prose", "reasoning")
        ]
        out.put(f"c14.{arm}", tok_s(runs))
        out.put(f"c14.{arm}.exact", parity(runs))
        cells.append(" & ".join([label, tok_s(runs), parity(runs), *rates]))
    return table(
        "lrrrrr",
        "Arm & All tok/s & Exact replies & Code & Prose & Reasoning",
        cells,
        "Depth ablation: Qwen3-14B Q4\\_K\\_M with a fixed draft model on one RTX 5060 Ti, "
        "arms in forward then reverse order. A rate is withheld when any reply in the cell "
        "differs from the reference.",
        "tab:cuda",
        wide=True,
    )


def require_exact(samples, label):
    if not all(s.exact for s in samples):
        raise ValueError(f"{label}: full-sequence token parity failed")


def xkv_row(label, receipt, receiver, out):
    arms = ("cuda", receiver, "xkv")
    samples = abba(receipt["rows"], arms)
    require_exact(samples, label)
    means = [f"{sum(s.wall_s for s in of_arm(samples, arm)) / 2:.2f}" for arm in arms]
    for name, mean in zip(("source", "receiver", "split"), means):
        out.put(f"{label.lower()}.{name}", mean)
    out.put(f"{label.lower()}.exact", parity(samples))
    return " & ".join([label, *means, parity(samples)])


def gap_row(root, pins, gap, prefix, suffix):
    key = f"GAP{gap}{suffix}"
    receipt = verified(root, pins[key])
    model = receipt.get("model")
    if not isinstance(model, str) or not re.fullmatch(
        rf"{re.escape(prefix)}(?:-[A-Za-z0-9.]+)*", model
    ):
        raise ValueError(
            f"{key}: the headline row requires a canonical {prefix}-family model"
        )
    samples = abba(receipt["rows"], ("baseline", "candidate"))
    require_exact(samples, key)
    label = rf"\shortstack[l]{{Gap {gap}\\{model}}}"
    return (
        f"{label} & {tok_s(of_arm(samples, 'baseline'))} & "
        f"{tok_s(of_arm(samples, 'candidate'))} & {parity(samples)}"
    )


FROZEN3_ARMS = (
    ("natorig", "Same build, verify off (ref.)", ""),
    ("fplain", "Resident, forced plain", ""),
    ("k0", "Door worker, $K=0$", ""),
    ("ngram8", "Lookup 8/8", RULE + "\n"),
    ("f1res", "Resident, forced lookup", ""),
    ("dflash", "DFlash2 drafter", RULE + "\n"),
    ("f2res", "Resident, forced DFlash2", ""),
    ("dfdrop", "Forced DFlash2 + price input", ""),
    ("learned", "Learned route", RULE + "\n"),
    ("combined", "Learned route + price input", ""),
)


def frozen3_table(receipt, out):
    rows = receipt["rows"] if isinstance(receipt, dict) else receipt
    if {r["arm"] for r in rows} != {arm for arm, _, _ in FROZEN3_ARMS}:
        raise ValueError("FROZEN3: unexpected arm set")
    ref = {}
    for r in rows:
        stem = r["request_id"].replace(f":leg{r['leg']}:", ":X:")
        if r["arm"] == "natorig":
            ref[stem] = r["token_ids"]
    stats = {a: {"wall": 0.0, "toks": 0, "exact": 0, "n": 0} for a, _, _ in FROZEN3_ARMS}
    for r in rows:
        stem = r["request_id"].replace(f":leg{r['leg']}:", ":X:")
        s = stats[r["arm"]]
        s["wall"] += r["wall_ms"]
        s["toks"] += len(r["token_ids"])
        s["n"] += 1
        if stem in ref and r["token_ids"] == ref[stem]:
            s["exact"] += 1
    rate = {a: s["toks"] * 1000 / s["wall"] for a, s in stats.items()}
    cells = []
    for arm, label, rule in FROZEN3_ARMS:
        s = stats[arm]
        delta = "--" if arm == "natorig" else pct(rate[arm], rate["natorig"]) + r"\%"
        out.put(f"frozen3.{arm}", f"{rate[arm]:.1f}")
        out.put(f"frozen3.{arm}.vs-ref", pct(rate[arm], rate["natorig"]))
        cells.append(f"{rule}{label} & {rate[arm]:.1f} & {delta} & {s['exact']}/{s['n']}")
    exact = sum(s["exact"] for s in stats.values())
    if exact != len(rows):
        raise ValueError("FROZEN3: a reply differs from the reference; review the prose")
    out.put("frozen3.rows", len(rows))
    out.put("frozen3.dflash.ratio", r2(rate["dflash"] / rate["natorig"]))
    out.put("frozen3.exact", f"{exact}/{len(rows)}")
    out.put("frozen3.per-arm", f"{stats['dflash']['exact']}/{stats['dflash']['n']}")
    return table(
        "lrrr",
        "Arm & tok/s & vs.\\ ref. & Exact",
        cells,
        f"Proposal-source ablation on \\qwen{{}} UD-IQ3\\_XXS, one RTX 5090, consolidated "
        f"verify build: {len(rows)} arm-interleaved requests of 128 tokens in a palindromic "
        "leg order. Groups: no proposer, history lookup, neural drafter, learned route. "
        "Resident arms load both proposers. Exact counts full ID arrays equal to the "
        "reference arm.",
        "tab:frozen3",
    )


def gap2c_table(receipts, out):
    rows, mono, spec, exact, arms, acc, off = [], [], [], 0, 0, 0, 0
    for label, rec in receipts:
        g = rec["arms"]["g13c"]
        s = rec["arms"]["specsplit"]
        for arm in (g, s):
            arms += 1
            detail = arm["parity_detail"]
            exact += detail["n_diff"] == 0 and detail["n_tokens"] == arm["n_decode"]
        mono.append(g["decode_tok_s"])
        spec.append(s["decode_tok_s"])
        acc += s["spec"]["accepted"]
        off += s["spec"]["offered"]
        rows.append(
            f"{label} & {g['decode_tok_s']:.2f} & {s['decode_tok_s']:.2f} & "
            f"{s['parity_detail']['n_diff']} & {s['spec']['accepted']}/{s['spec']['offered']}"
        )
    if exact != arms:
        raise ValueError("GAP2C: an arm is not token-exact")
    ratio = statistics.mean(spec) / statistics.mean(mono)
    rows.append(
        f"{RULE}\nmean & {statistics.mean(mono):.2f} & {statistics.mean(spec):.2f} & 0 & {acc}/{off}"
    )
    out.put("gap2c.mono", f"{statistics.mean(mono):.2f}")
    out.put("gap2c.spec", f"{statistics.mean(spec):.2f}")
    out.put("gap2c.ratio", f"{ratio:.2f}")
    out.put("gap2c.exact", f"{exact}/{arms}")
    out.put("gap2c.tokens", receipts[0][1]["arms"]["g13c"]["n_decode"])
    return table(
        "lrrrr",
        "Prompt & Monolith tok/s & Split tok/s & ID diffs & Acc./off.",
        rows,
        "Cross-engine draft and verify on one Apple M1 Ultra: an MLX draft model proposes to a "
        f"llama.cpp Metal verifier holding \\qwen{{}} Q4\\_K\\_M. All {arms} arms are "
        f"token-exact; the composed path runs at {ratio:.2f}$\\times$ the monolith.",
        "tab:gap2c",
    )


def legs_mean(result, leg):
    runs = [r for r in result["runs"] if r["leg"] == leg]
    if len(runs) != 2 or result["legs"] != "RLLR" or any(r["ties"] for r in result["runs"]):
        raise ValueError("XKV: expected a tie-free R,L,L,R run")
    if not all(p["tokens_equal"] and p["n_diff"] == 0 for p in result["pairs"]):
        raise ValueError("XKV: a remote/local pair is not token-exact")
    return statistics.mean(r["total_s"] for r in runs)


def xkv_table(samehost, r64, note, r3090, out):
    cells = []
    by_size = {row["prompt_tokens"] // 1024: row for row in samehost["rows"]}
    tie = re.search(
        r"tie-flip at decode index (\d+): .*\(margin ([\d.]+)\); local sat on an exact "
        r"0\.0 logit tie over the identical top-5 candidate set; streams resynchronized "
        r"at step (\d+)",
        by_size[48]["parity_detail"],
    )
    if not tie or by_size[48]["tokens_equal"] or not by_size[16]["tokens_equal"]:
        raise ValueError("XKVSAMEHOST: the 48K tie record changed; review it")
    if int(tie[3]) != int(tie[1]) + 1:
        raise ValueError("XKVSAMEHOST: the 48K streams differ at more than one index")

    if (
        "local MLX prefill" not in by_size[64]["parity_detail"]
        or note.get("xkv.64k.receiver") != "Vulkan decode on the Apple iGPU"
        or "16K/48K: RTX 5060 Ti CUDA; 64K: Apple M1 Max GPU Vulkan" not in samehost["device"]
    ):
        raise ValueError("XKVSAMEHOST: the decode-device evidence changed; review the table")
    n = by_size[48]["greedy_tokens"]
    out.put("xkv.48k.tie.index", tie[1])
    out.put("xkv.48k.tie.margin", tie[2])
    out.put("xkv.48k.match", f"{n - 1}/{n}")
    remote64, local64 = legs_mean(r64, "R"), legs_mean(r64, "L")
    close(remote64, by_size[64]["remote_s"], 0.01, "XKV 64K remote time")
    close(local64, by_size[64]["local_s"], 0.01, "XKV 64K local time")
    margins = [m for run in r64["runs"] for m in run["margins"] if m is not None]
    out.put("xkv.64k.min-margin", f"{min(margins):.2f}")
    out.put("xkv.64k.pairs", f"{len(r64['pairs'])}/{len(r64['pairs'])}")
    cells.append(
        r"\multicolumn{5}{@{}l}{\textit{5060 Ti prefill; MLX CUDA (16/48K), M1 Max (64K)}}"
    )
    for size, remote, local, par in (
        (16, by_size[16]["remote_s"], by_size[16]["local_s"], f"{n}/{n} IDs"),
        (48, by_size[48]["remote_s"], by_size[48]["local_s"], f"{n - 1}/{n} IDs$^{{\\dagger}}$"),
        (64, remote64, local64, f"{len(r64['pairs'])}/{len(r64['pairs'])} pairs"),
    ):
        close(local / remote, by_size[size]["speedup"], 0.06, f"XKV {size}K speedup")
        out.put(f"xkv.{size}k.remote", f"{remote:.1f}")
        out.put(f"xkv.{size}k.local", f"{local:.1f}")
        out.put(f"xkv.{size}k.speedup", f"{local / remote:.2f}")
        cells.append(
            f"{size}K & {ms(remote)} & {ms(local)} & {local / remote:.2f}$\\times$ & {par}"
        )
    split = by_size[48]["remote_split_s"]
    out.put("xkv.48k.export", f"{split['export']:.1f}")
    out.put("xkv.48k.wire", f"{split['wire']:.1f}")
    out.put("xkv.16k.local-prefill", f"{by_size[16]['local_prefill_s']:.1f}")
    out.put("xkv.48k.local-prefill", f"{by_size[48]['local_prefill_s']:.1f}")
    for key, value in note.items():
        out.put(key, value)
    cells.append(
        f"{RULE}\n" r"\multicolumn{5}{@{}l}{\textit{llama.cpp CUDA on RTX 3090, both stages}}"
    )
    pairs = 0
    for size, result in r3090:
        remote, local = legs_mean(result, "R"), legs_mean(result, "L")
        if result["prompt_tokens"] != size * 1024:
            raise ValueError("XKV3090: prompt size does not match its pin")
        pairs += len(result["pairs"])
        out.put(f"xkv3090.{size}k.remote", f"{remote:.1f}")
        out.put(f"xkv3090.{size}k.local", f"{local:.1f}")
        out.put(f"xkv3090.{size}k.speedup", f"{local / remote:.2f}")
        out.put(f"xkv3090.{size}k.pairs", f"{len(result['pairs'])}/{len(result['pairs'])}")
        cells.append(
            f"{size}K & {ms(remote)} & {ms(local)} & "
            f"{local / remote:.2f}$\\times$ & {len(result['pairs'])}/{len(result['pairs'])} pairs"
        )
    out.put("xkv3090.pairs", f"{pairs}/{pairs}")
    return table(
        "lrrrl",
        "Prompt & Bridge s & Local s & Local/bridge & Parity",
        cells,
        "XKV state bridge on one host, Qwen3-0.6B, prompt plus "
        f"{n} greedy tokens, buffered wall seconds. Bridge: llama.cpp CUDA prefill, state "
        "exported over loopback, imported by the receiving decoder. Local: the receiving "
        "engine prefills and decodes alone. MLX receivers use f16 state: "
        "16K and 48K: RTX 5060 Ti (CUDA), single runs; "
        "64K: M1 Max GPU (Vulkan), R,L,L,R. The two CUDA runs are single trials; "
        "the Vulkan run is counterbalanced. Bottom rows: llama.cpp CUDA on both "
        "sides of an RTX 3090 (Q8\\_0 "
        f"state, R,L,L,R). $^{{\\dagger}}$One ID differs at decode index {tie[1]}, where the "
        "local run's top two logits are exactly tied.",
        "tab:xkv",
    )


def heldout_table(receipt, out):
    stats = {}
    for call in receipt["calls"]:
        w, t, e, n = stats.get(call["arm"], (0.0, 0, 0, 0))
        stats[call["arm"]] = (
            w + call["wall_s"], t + 128, e + (call["first_mismatch"] is None), n + 1
        )
    rate = {arm: t / w for arm, (w, t, e, n) in stats.items()}
    direct = ("native", "draft", "ngram", "longng")
    managed = [arm for arm in stats if arm not in direct]
    if any(stats[a][2] != stats[a][3] for a in managed + ["native"]):
        raise ValueError("HELDOUT5090: a managed arm or the plain replay is not exact")
    fixed = max((a for a in managed if re.fullmatch(r"k[1-9]", a)), key=rate.get)
    control = max(direct, key=rate.get)
    labels = [
        ("native", "Plain llama-server"),
        ("draft", "Native draft-simple"),
        ("ngram", "Native lookup 3/3"),
        ("longng", "Native lookup 8/8"),
        ("k0", "Door, no proposal ($K=0$)"),
        ("k1", "Door, fixed $K=1$"),
        ("splm", "Door, frozen SPLM"),
        ("online", "Door, bandit + draft model"),
        ("lookup", "Door, bandit + history lookup"),
    ]
    rows = []
    for arm, label in labels:
        w, t, e, n = stats[arm]
        delta = "--" if arm == "native" else pct(rate[arm], rate["native"]) + r"\%"
        out.put(f"heldout.{arm}", f"{rate[arm]:.2f}")
        rows.append(f"{label} & {rate[arm]:.2f} & {delta} & {e}/{n}")
    ids = sum(stats[a][1] for a in managed)
    out.put("heldout.calls", len(receipt["calls"]))
    out.put("heldout.prompts", len(receipt["prompts"]))
    out.put("heldout.managed.arms", len(managed))
    out.put("heldout.managed.ids", thousands(ids))
    out.put("heldout.lookup.vs-plain", pct(rate["lookup"], rate["native"]))
    out.put("heldout.lookup.vs-k0", pct(rate["lookup"], rate["k0"]))
    out.put("heldout.lookup.ratio", r2(rate["lookup"] / rate["native"]))
    out.put("heldout.lookup.vs-fixed", pct(rate["lookup"], rate[fixed]))
    out.put("heldout.lookup.vs-control", pct(rate["lookup"], rate[control]))
    out.put("heldout.best-fixed", f"{rate[fixed]:.2f}")
    out.put("heldout.best-fixed.k", fixed[1:])
    out.put("heldout.best-control", f"{rate[control]:.2f}")
    if (fixed, control) != ("k1", "ngram"):
        raise ValueError("HELDOUT5090: the strongest controls changed; review the prose")
    return table(
        "lrrr",
        "Arm & tok/s & vs.\\ plain & Exact",
        rows,
        f"Held-out policy panel: Qwen3-14B Q4\\_K\\_M on one RTX 5090, "
        f"{len(receipt['prompts'])} held-out prompts, {len(receipt['calls'])} calls with "
        "arms in forward then reverse order, rates over emitted tokens. All "
        f"{len(managed)} door arms ($K=0$--$8$ and three policies) return "
        f"{thousands(ids)} of {thousands(ids)} reference IDs. Native speculative arms keep "
        "their rates but diverge on some replies.",
        "tab:heldout5090",
    )


def common_prefix_len(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def prompt_domain_counts(per_prompt, domains):
    """Count measured prompts per domain.

    Prompt stems abbreviate domain names ("sum-2" -> "summarization",
    "code-1" -> "coding"), so ownership is the domain sharing the
    longest common prefix with the stem. Prompts with no measured
    tokens do not count.
    """
    counts = {d: 0 for d in domains}
    for k, v in per_prompt.items():
        if v.get("tokens", 0) <= 0:
            continue
        stem = k.split("-")[0]
        # Held-out prompts carry an h- prefix ("hcode" -> "coding").
        variants = (stem, stem[1:] if stem.startswith("h") else stem)
        best = max(
            domains,
            key=lambda d: max(common_prefix_len(s, d) for s in variants),
        )
        counts[best] += 1
    return counts


def legs_identical(text, label):
    m = re.match(r"(\d+)/(\d+) (?:prompt-)?legs (?:identical|match)", text)
    if not m or m[1] != m[2]:
        raise ValueError(f"{label}: not every leg matches the stock reference")
    return m[1]


def panel5060(receipt, label):
    """Validate a 5060 Ti multi-domain panel; every ratio is recomputed."""
    plain = receipt["plain_optout_tok_s"]
    splice = receipt["splice_default_tok_s"]
    ctrl = receipt["plain_default_tok_s"]
    close(splice / plain, receipt["speedup"], 1e-4, f"{label} pooled ratio")
    close(ctrl / plain, receipt["plain_default_vs_optout"], 1e-4, f"{label} ring ratio")
    if receipt.get("ring_refused") != 0:
        raise ValueError(f"{label}: ring refusals present, not a clean panel")
    for name, v in receipt["domains"].items():
        close(v["splice_tok_s"] / v["plain_tok_s"], v["speedup"], 1e-4, f"{label} {name}")
    per_prompt = receipt["per_prompt"]
    measured = [k for k, v in per_prompt.items() if v.get("tokens", 0) > 0]
    return {
        "plain": plain,
        "splice": splice,
        "pooled": receipt["speedup"],
        "ring": receipt["plain_default_vs_optout"],
        "domains": {k: r2(v["speedup"]) for k, v in receipt["domains"].items()},
        "pairs": [p["speedup"] for p in receipt["pairs"]],
        "legs": legs_identical(receipt["token_parity"], label),
        "measured": len(measured),
        "prompts": len(per_prompt),
        "below": sum(per_prompt[k]["splice_s"] > per_prompt[k]["plain_s"] for k in measured),
        "prompt-lo": min(per_prompt[k]["splice_s"] / per_prompt[k]["plain_s"] for k in measured),
        "counts": prompt_domain_counts(per_prompt, receipt["domains"]),
    }


def panelgb10(receipt):
    close(receipt["splice_tok_s"] / receipt["plain_tok_s"], receipt["speedup"], 1e-3,
          "GB10 pooled ratio")
    parts = re.match(
        r"(\d+)/(\d+) legs match the stock greedy reference: (\d+) exactly, (\d+) up to "
        r"stock's trailing end-of-generation token",
        receipt["token_parity"],
    )
    if not parts or parts[1] != parts[2] or int(parts[3]) + int(parts[4]) != int(parts[1]):
        raise ValueError("GB10HELDOUT: leg parity record changed; review it")
    prompts = receipt["prompts"]
    legs = len(receipt["pairs"])
    emitted = legs * sum(p["n_decode"] for p in prompts.values())
    if (
        sum(p["accepted"] for p in prompts.values()) != receipt["accepted"]
        or sum(p["offered"] for p in prompts.values()) != receipt["offered"]
    ):
        raise ValueError("GB10HELDOUT: per-prompt draft counts do not sum")
    return {
        "plain": receipt["plain_tok_s"],
        "splice": receipt["splice_tok_s"],
        "pooled": receipt["speedup"],
        "domains": {k: r2(v["speedup"]) for k, v in receipt["domains"].items()},
        "pairs": [p["speedup"] for p in receipt["pairs"]],
        "legs": parts[1],
        "legs_full": parts[3],
        "legs_eog": parts[4],
        "emitted": emitted,
        "split_legs": legs,
    }


def panels_table(tuned, held, gb, out):
    names = sorted(tuned["domains"])
    out.put("held.ratio", r2(held["pooled"]))
    if not names == sorted(held["domains"]) == sorted(gb["domains"]):
        raise ValueError("panels: the three panels must share their domains")
    cells = []
    for name in names:
        mark = "$^{\\ast}$" if tuned["counts"][name] == 1 else ""
        cells.append(
            f"{name}{mark} & {tuned['domains'][name]} & {held['domains'][name]} & "
            f"{gb['domains'][name]}"
        )
        for tag, panel in (("tuned", tuned), ("held", held), ("gb10", gb)):
            out.put(f"{tag}.{name}", panel["domains"][name])
    cells.append(
        f"{RULE}\npooled & {tuned['pooled']:.3f} & {held['pooled']:.3f} & {gb['pooled']:.3f}"
    )
    cells.append(
        "slowest pair & " + " & ".join(f"{min(p['pairs']):.3f}" for p in (tuned, held, gb))
    )
    cells.append(
        "fastest pair & " + " & ".join(f"{max(p['pairs']):.3f}" for p in (tuned, held, gb))
    )
    cells.append(
        f"{RULE}\nplain tok/s & {tuned['plain']:.2f} & {held['plain']:.2f} & {gb['plain']:.2f}"
    )
    cells.append(f"plain with ring & {tuned['ring']:.3f} & {held['ring']:.3f} & --")
    cells.append(
        f"legs equal to stock & {tuned['legs']}/{tuned['legs']} & {held['legs']}/{held['legs']} & "
        f"{gb['legs']}/{gb['legs']}"
    )
    for tag, panel in (("tuned", tuned), ("held", held), ("gb10", gb)):
        out.put(f"{tag}.pooled", f"{panel['pooled']:.3f}")
        out.put(f"{tag}.plain", f"{panel['plain']:.1f}")
        out.put(f"{tag}.splice", f"{panel['splice']:.1f}")
        out.put(f"{tag}.legs", f"{panel['legs']}/{panel['legs']}")
        out.put(f"{tag}.pair.lo", f"{min(panel['pairs']):.3f}")
        out.put(f"{tag}.pair.hi", f"{max(panel['pairs']):.3f}")
    for tag, panel in (("tuned", tuned), ("held", held)):
        out.put(f"{tag}.ring", f"{panel['ring']:.3f}")
        out.put(f"{tag}.ring.tax", f"{(1 - panel['ring']) * 100:.1f}")
        out.put(f"{tag}.measured", panel["measured"])
        out.put(f"{tag}.prompts", panel["prompts"])
        out.put(f"{tag}.below", panel["below"])
        out.put(f"{tag}.prompt-lo", r2(panel["prompt-lo"]))
    single = [n for n in names if tuned["counts"][n] == 1]
    star = (
        f" $^{{\\ast}}$One measured prompt in the tuning panel ({', '.join(single)})."
        if single else ""
    )
    return table(
        "lrrr",
        "Domain & \\shortstack[r]{5060 Ti\\\\tuning} & \\shortstack[r]{5060 Ti\\\\held-out} & "
        "\\shortstack[r]{GB10\\\\held-out}",
        cells,
        "Managed split VERIFY on \\qwen{} against plain decode of the same worker, four "
        "interleaved pairs per panel, greedy with the chat template, up to 128 tokens. "
        "Entries are speedups unless labeled. Lookup match length was tuned on the tuning "
        "panel; both held-out panels use prompts written before the run." + star,
        "tab:panels",
    )


def gb10_tables(receipt, gb, out):
    prompts = receipt["prompts"]
    cost = {k: min(v) for k, v in receipt["verify_cost_ms"].items()}
    plain = next(v for k, v in cost.items() if k.startswith("mono"))
    c4 = cost["W4"] / plain
    cells = []
    for name, p in prompts.items():
        emitted = gb["split_legs"] * p["n_decode"]
        out.put(f"gb10.{name}", r2(p["speedup"]))
        out.put(f"gb10.{name}.acc", f"{p['accepted']}/{p['offered']}")
        cells.append(
            f"{name} & {r2(p['speedup'])} & {p['accepted']}/{p['offered']} & "
            f"{p['offered'] / emitted * 100:.1f} & {p['accepted'] / emitted * 100:.1f}"
        )
    acc, off, emitted = receipt["accepted"], receipt["offered"], gb["emitted"]
    cells.append(
        f"{RULE}\npooled & {gb['pooled']:.3f} & {acc}/{off} & "
        f"{off / emitted * 100:.1f} & {acc / emitted * 100:.1f}"
    )
    # Fewest possible rounds: every round offers the full adaptive cap of three drafts.
    rounds = off / 3
    out.put("gb10.accepted", acc)
    out.put("gb10.offered", off)
    out.put("gb10.emitted", thousands(emitted))
    out.put("gb10.coverage", f"{off / emitted * 100:.1f}")
    out.put("gb10.yield", f"{acc / emitted * 100:.1f}")
    out.put("gb10.cap.free-verify", f"{1 / (1 - acc / emitted):.3f}")
    out.put("gb10.cap.measured-verify", f"{1 / (1 - (acc - rounds * (c4 - 1)) / emitted):.3f}")
    out.put("gb10.legs.full", gb["legs_full"])
    out.put("gb10.legs.eog", gb["legs_eog"])
    bar = receipt["default_on_bar"]
    if bar["result"] != "FAIL":
        raise ValueError("GB10HELDOUT: the default-on verdict changed; review the prose")
    out.put("gb10.bar.pooled", f"{bar['pooled_min']:.2f}")
    out.put("gb10.bar.prompt", f"{bar['prompt_min']:.2f}")
    out.put(
        "gb10.bar.prompt-misses", sum(not m.startswith("pooled") for m in bar["misses"])
    )
    for key, text in receipt["exactness"].items():
        rows = re.match(r"(\d+)/(\d+)", text)
        if rows[1] != rows[2]:
            raise ValueError("GB10HELDOUT: an exactness harness row failed")
        out.put(f"gb10.exact.{key}", f"{rows[1]}/{rows[2]}")
    rollbacks = re.search(r"(\d+)/(\d+) rollbacks", receipt["exactness"]["resident"])
    if rollbacks[1] != rollbacks[2]:
        raise ValueError("GB10HELDOUT: a rollback row failed")
    out.put("gb10.exact.rollbacks", f"{rollbacks[1]}/{rollbacks[2]}")
    out.tables["gb10"] = table(
        "lrrrr",
        "Prompt & Speedup & Acc./off. & Offered \\% & Accepted \\%",
        cells,
        "GB10 held-out panel by prompt. Offered and accepted are lookup draft tokens as a "
        f"share of the {thousands(emitted)} tokens emitted over the {gb['split_legs']} "
        "split-VERIFY legs.",
        "tab:gb10",
    )
    return cost, plain


def dflash2_5060(receipt, rows, out):
    """Managed DFlash2 decode on the 16 GB card: aggregates, parity from raw rows."""
    par = receipt["token_parity"]
    if par["legs"] != par["identical"] or par["differing"]:
        raise ValueError("DFLASH25060: a leg differs from its stock reference")
    by = {}
    for r in rows:
        by.setdefault(r["prompt"], []).append(r)
    strict = 0
    for prompt, legs in by.items():
        stocks = [l for l in legs if l["arm"] == "S"]
        ref = stocks[0]["ids"]
        if any(l["ids"] != ref for l in stocks[1:]):
            raise ValueError(f"DFLASH25060ROWS: the stock legs differ on {prompt}")
        for l in legs:
            # A drive leg may stop one terminal end-of-generation ID early.
            if l["ids"] == ref or l["ids"] == ref[:-1]:
                strict += 1
            else:
                raise ValueError(f"DFLASH25060ROWS: leg {l['label']} differs on {prompt}")
    if strict != len(rows):
        raise ValueError("DFLASH25060: raw-row parity does not match the receipt")
    for p in receipt["pairs"]:
        close(p["managed_tok_s"] / p["plain_tok_s"], p["speedup"], 1e-3, "DFLASH25060 pair")
    close(receipt["managed_tok_s"] / receipt["plain_tok_s"], receipt["speedup"], 1e-3,
          "DFLASH25060 pooled")
    if (
        sum(p["offered"] for p in receipt["pairs"]) != receipt["offered"]
        or sum(p["accepted"] for p in receipt["pairs"]) != receipt["accepted"]
        or sum(p["rounds"] for p in receipt["pairs"]) != receipt["rounds"]
    ):
        raise ValueError("DFLASH25060: per-pair draft counts do not sum")
    ms = receipt["managed_ms_per_round"]
    round_ms = ms["draft"] + ms["verify"] + ms["commit"]
    plain_ms = 1000.0 / receipt["plain_tok_s"]
    if receipt["tokens_per_round"] >= round_ms / plain_ms:
        raise ValueError("DFLASH25060: the arm would pay; the receipt shows a loss")
    out.put("df5060.pooled", r2(receipt["speedup"]))
    out.put("df5060.parity", f"{par['legs']}/{par['legs']}")
    out.put("df5060.round.ms", r2(round_ms))
    out.put("df5060.plain.ms", r2(plain_ms))
    out.put("df5060.round-steps", r2(round_ms / plain_ms))
    out.put("df5060.tokens-per-round", r2(receipt["tokens_per_round"]))


def gb10veto_table(r32, r14, out):
    """Wall-clock GB10 panel: plain vs static K=3 vs the learned margin veto."""
    cells = []
    for tag, header, r in (
        ("32b", r"\multicolumn{4}{@{}l}{\textit{Qwen3-32B Q4\_K\_M}}", r32),
        ("14b", r"\multicolumn{4}{@{}l}{\textit{Qwen3-14B Q4\_K\_M (fine-tune)}}", r14),
    ):
        arms = r["runs"]
        if set(arms) != {"g13c", "specsplit", "specveto"} or arms != r["exact_runs"]:
            raise ValueError(f"GB10VETO {tag}: an arm is not exact or the arms changed")
        tok = r["pooled_tok_s"]
        plain, static, veto = tok["g13c"], tok["specsplit"], tok["specveto"]
        close(static / plain, r["static_over_plain"], 1e-3, f"GB10VETO {tag} static ratio")
        close(veto / plain, r["veto_over_plain"], 1e-3, f"GB10VETO {tag} veto ratio")
        close(r["veto_over_plain"] / r["static_over_plain"], r["veto_over_static"], 1e-3,
              f"GB10VETO {tag} veto-vs-static")
        for name, v in r["per_prompt"].items():
            close(v["tok_s"]["specsplit"] / v["tok_s"]["g13c"], v["static_over_plain"], 1e-3,
                  f"GB10VETO {tag} {name}")
            close(v["tok_s"]["specveto"] / v["tok_s"]["g13c"], v["veto_over_plain"], 1e-3,
                  f"GB10VETO {tag} {name}")
        if min(v["static_over_plain"] for v in r["per_prompt"].values()) <= 1:
            raise ValueError(f"GB10VETO {tag}: static does not beat plain on every prompt")
        gates = r["gates"]
        if gates["1_exact"] is not True or gates["4_veto"] is not False or (
            gates["prompts_at_or_above_plain"] != "4/4"
        ):
            raise ValueError(f"GB10VETO {tag}: the gate record changed; review the prose")
        par = f"{sum(r['exact_runs'].values())}/{sum(arms.values())}"
        out.put(f"gb10veto.{tag}.plain", r2(plain))
        out.put(f"gb10veto.{tag}.static", r2(static))
        out.put(f"gb10veto.{tag}.veto", r2(veto))
        out.put(f"gb10veto.{tag}.static-vs-plain", r2(r["static_over_plain"]))
        out.put(f"gb10veto.{tag}.veto-vs-plain", r2(r["veto_over_plain"]))
        out.put(f"gb10veto.{tag}.veto-vs-static", r2(r["veto_over_static"]))
        out.put(f"gb10veto.{tag}.parity", par)
        cells.append(RULE if tag == "14b" else "")
        cells.append(header)
        cells.append(f"Plain decode & {r2(plain)} & -- & {par}")
        cells.append(
            f"Static $K=3$ & {r2(static)} & {r2(r['static_over_plain'])}$\\times$ & {par}"
        )
        cells.append(
            f"Learned margin veto & {r2(veto)} & {r2(r['veto_over_plain'])}$\\times$ & {par}"
        )
    return table(
        "lrrr",
        "Arm & tok/s & vs.\\ plain & Exact",
        [c for c in cells if c],
        "Dense Qwen3 on GB10 against plain decode of the same worker: static $K=3$ "
        "speculation with a \\qmini{} draft, and the same speculation with each round "
        "first scored by the learned margin veto. Wall-clock ABBA, four held-out "
        "prompts, four repeats per arm, 96 greedy tokens; every speculative run is "
        "token-identical to the plain arm.",
        "tab:gb10veto",
    )


def verifycost_table(gb10_cost, gb10_plain, c5060, metal, cpu, out):
    def row(tag, name, plain, costs):
        cells = [name, ms(plain)]
        for w in (2, 3, 4):
            cells.append(ms(costs[w]))
            out.put(f"cost.{tag}.w{w}", ms(costs[w]))
            out.put(f"cost.{tag}.c{w}", f"{costs[w] / plain:.2f}")
        c4 = costs[4] / plain
        out.put(f"cost.{tag}.plain", ms(plain))
        out.put(f"cost.{tag}.break-even", f"{c4 - 1:.2f}")
        out.put(f"cost.{tag}.min-frac", f"{(c4 - 1) / 3:.2f}")
        return " & ".join(cells + [f"{c4:.2f}", f"{c4 - 1:.2f} of 3"])

    w5060 = {w: float(c5060[f"cost.5060.ms.w{w}"]) for w in (1, 2, 3, 4)}
    cells = [
        row("5060", f"RTX 5060 Ti, sm\\_120, {c5060['quant.5060']}", w5060[1], w5060),
        row("gb10", "GB10, sm\\_121, Q4\\_K\\_M", gb10_plain,
            {w: gb10_cost[f"W{w}"] for w in (2, 3, 4)}),
    ]
    single, lo, hi = (float(metal[k]) for k in
                      ("gap2c.metal.single-ms", "gap2c.metal.w5.lo", "gap2c.metal.w5.hi"))
    out.put("cost.metal.c5.lo", f"{lo / single:.1f}")
    out.put("cost.metal.c5.hi", f"{hi / single:.1f}")
    cells.append(
        f"{RULE}\nM1 Ultra Metal, Q4\\_K\\_M & {single:.0f} & "
        f"\\multicolumn{{3}}{{r}}{{{lo:.0f}--{hi:.0f} at $W=5$}} & "
        f"{lo / single:.1f}--{hi / single:.1f} & {lo / single - 1:.1f}--{hi / single - 1:.1f} of 4"
    )
    a_lo, a_hi = float(cpu["cpu.alpha.lo"]), float(cpu["cpu.alpha.hi"])
    cells.append(
        f"16-core CPU, Qwen3-30B-A3B & {cpu['cpu.mono.lo']}--{cpu['cpu.mono.hi']} & "
        f"\\multicolumn{{3}}{{r}}{{at $W=3$, with commit}} & {a_lo:.2f}--{a_hi:.2f} & "
        f"{a_lo - 1:.2f}--{a_hi - 1:.2f} of 2"
    )
    for key, value in {**metal, **cpu}.items():
        out.put(key, value)
    return table(
        "lrrrrrr",
        "Verifier & Plain & $W=2$ & $W=3$ & $W=4$ & $c_W$ & Break-even $\\bar a$",
        cells,
        "VERIFY cost by width. Columns two to five are milliseconds per step or per "
        "$W$-row VERIFY; $c_W$ is the widest measured VERIFY in plain steps; the last "
        "column is the accepted drafts per round needed to break even, $c_W-1$, of the "
        "$W-1$ offered. CUDA rows hold \\qwen{} at the stated quantization and report the "
        "better of two passes on GB10. The Metal and CPU rows are instrumented round "
            "costs from their serving runs.",
        "tab:verifycost",
        wide=True,
    )


def round_cost(rows, label):
    """Plain step and mean managed verify round from per-leg rows: (step ms, rows/round, verify ms/round)."""
    plain = [r["decode_s"] / r["n_decode"] * 1e3 for r in rows if r.get("arm") == "A" and r.get("n_decode")]
    legs = [r for r in rows if r.get("arm") == "B" and r.get("rounds") and r.get("verify_rows") and r.get("verify_us")]
    if not plain or not legs:
        raise ValueError(f"{label}: no plain legs or no managed legs with per-round verify data")
    rounds = sum(r["rounds"] for r in legs)
    return (sum(plain) / len(plain), sum(r["verify_rows"] for r in legs) / rounds,
            sum(r["verify_us"] for r in legs) / rounds / 1e3)


def verifyrows_table(sources, out):
    """Verify round cost, in the receipt's own plain steps, against rows per round; least-squares line."""
    pts = []
    cells = []
    for tag, name, rows in sources:
        step, nrows, vms = round_cost(rows, tag)
        pts.append((nrows, vms / step))
        out.put(f"vrows.{tag}.step", ms(step))
        out.put(f"vrows.{tag}.rows", f"{nrows:.2f}")
        out.put(f"vrows.{tag}.ms", ms(vms))
        out.put(f"vrows.{tag}.ratio", f"{vms / step:.2f}")
        cells.append((tag, name, step, nrows, vms))
    n = len(pts)
    mx, my = sum(x for x, _ in pts) / n, sum(y for _, y in pts) / n
    b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    a = my - b * mx
    worst = max(abs(a + b * x - y) / y for x, y in pts)
    out.put("vrows.a", f"{a:.2f}")
    out.put("vrows.b", f"{b:.2f}")
    out.put("vrows.resid", f"{100 * worst:.1f}")
    for k in (1, 2, 3):
        out.put(f"vrows.ceil.k{k}", f"{(k + 1) / (a + b * (k + 1)):.2f}")
    out.put("vrows.ceil.inf", f"{1 / b:.2f}")
    for acc in (0.8, 0.9):  # scenario parameters, not measurements
        tokens = (1 - acc ** 4) / (1 - acc)
        out.put(f"vrows.acc{round(acc * 100)}.k3", f"{tokens / (a + b * 4):.2f}")
        out.put(f"vrows.acc{round(acc * 100)}.pct", f"{round(acc * 100)}")
    out.put("vrows.pred4", f"{a + 4 * b:.2f}")
    # Absolute cost of one extra row, in ms: the isolated microbenchmark and the serving rounds.
    w1, w4 = float(out.values["cost.5060.plain"]), float(out.values["cost.5060.w4"])
    out.put("vrows.abs.5060", f"{(w4 - w1) / 3:.1f}")
    g1, g4 = float(out.values["cost.gb10.plain"]), float(out.values["cost.gb10.w4"])
    out.put("vrows.abs.gb10", f"{(g4 - g1) / 3:.1f}")
    for tag, _, step, nrows, vms in cells:
        if tag == "3090":
            out.put("vrows.abs.3090", f"{(vms - step) / (nrows - 1):.1f}")
    rows_out = [
        " & ".join([name, ms(step), f"{nrows:.2f}", ms(vms), f"{vms / step:.2f}", f"{a + b * nrows:.2f}"])
        for _, name, step, nrows, vms in cells
    ]
    return table(
        "lrrrrr",
        "Run & Plain & Rows/round & VERIFY & Ratio & Line",
        rows_out,
        "VERIFY cost against rows per round, from serving runs. Plain and VERIFY are "
        "milliseconds per step and per round; Ratio is VERIFY over the same run's plain step; "
        "Line is the least-squares fit to these rows.",
        "tab:verifyrows",
        wide=True,
    )


STRATA_WIDTHS = (1, 2, 3, 4, 5, 6, 8)


def strata_fit(win):
    """Window ms, plain-step ratios and the least-squares line a + b r from a pinned --bench-window log."""
    w = {n: float(win[f"strata.ms.w{n}"]) for n in STRATA_WIDTHS}
    ratio = {n: w[n] / w[1] for n in STRATA_WIDTHS}
    pts = [(n, ratio[n]) for n in STRATA_WIDTHS]
    mx, my = sum(x for x, _ in pts) / len(pts), sum(y for _, y in pts) / len(pts)
    b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    a = my - b * mx
    resid = 100 * max(abs(a + b * x - y) / y for x, y in pts)
    return w, ratio, a, b, resid


def strata_3090(win, out):
    """The same window curve on the RTX 3090 (Balanced build, most experts on the card)."""
    w, ratio, a, b, resid = strata_fit(win)
    out.put("strata3090.step", ms(w[1]))
    out.put("strata3090.c4", f"{ratio[4]:.2f}")
    out.put("strata3090.c8", f"{ratio[8]:.2f}")
    out.put("strata3090.a", f"{a:.2f}")
    out.put("strata3090.b", f"{b:.2f}")
    out.put("strata3090.resid", f"{resid:.1f}")
    out.put("strata3090.resident", win["strata.resident"])


def strata_tables(win, panels, place, out):
    """Strata verify-window curve and native-MTP speculation panel, all from pinned logs."""
    widths = STRATA_WIDTHS
    w, ratio, a, b, resid = strata_fit(win)
    step = w[1]
    out.put("strata.a", f"{a:.2f}")
    out.put("strata.b", f"{b:.2f}")
    out.put("strata.resid", f"{resid:.1f}")
    out.put("strata.resident", win["strata.resident"])
    out.put("strata.gib", f"{float(win['strata.trunk']) + float(win['strata.experts']):.2f}")
    out.put("place.5060.gib", f"{float(place['place.5060.gpu']) / 1024:.2f}")
    out.put("strata.step", ms(step))
    for n in widths:
        out.put(f"strata.c{n}", f"{ratio[n]:.2f}")
    for k in (1, 2, 3):
        out.put(f"strata.ceil.k{k}", f"{(k + 1) / (a + b * (k + 1)):.2f}")
    llama = {1: "1.00", **{n: out.values[f"cost.5060.c{n}"] for n in (2, 3, 4)}}
    win_rows = [
        " & ".join([str(n), ms(w[n]), f"{ratio[n]:.2f}", llama.get(n, "--")]) for n in widths
    ]
    out_win = table(
        "rrrr",
        "Width & Strata ms & Strata steps & llama.cpp steps",
        win_rows,
        "VERIFY window cost on the RTX 5060 Ti with every routed expert on the card. "
        "Strata is its \\texttt{--bench-window} on the Compact build; llama.cpp is the "
        "split-VERIFY microbenchmark of Table~\\ref{tab:verifycost}. Steps are the window "
        "cost over that engine's own plain step.",
        "tab:stratawin",
    )
    spec_rows = []
    overheads = []
    for k in (1, 2, 3):
        p = panels[k]
        round_ms = float(p[f"sp.k{k}.tpr"]) / float(p[f"sp.k{k}.spec"]) * 1e3
        per_draft = (round_ms - w[k + 1]) / k
        overheads.append(per_draft)
        out.put(f"strata.over.k{k}", f"{per_draft:.1f}")
        accept = " / ".join(p[f"sp.k{k}.acc{i}"] for i in range(1, k + 1))
        for name in ("plain", "spec", "x", "tpr"):
            out.put(f"sp.k{k}.{name}", p[f"sp.k{k}.{name}"])
        out.put(f"sp.k{k}.n", p[f"sp.k{k}.n"])
        for i in range(1, k + 1):
            out.put(f"sp.k{k}.acc{i}", p[f"sp.k{k}.acc{i}"])
        spec_rows.append(" & ".join([
            str(k), p[f"sp.k{k}.plain"], p[f"sp.k{k}.spec"], f"{p[f'sp.k{k}.x']}$\\times$",
            p[f"sp.k{k}.tpr"], accept,
        ]))
    out.put("strata.over.mean", f"{sum(overheads) / len(overheads):.1f}")
    out_spec = table(
        "rrrrrl",
        "$K$ & Plain tok/s & Spec tok/s & Speedup & Tokens/round & Accept by step",
        spec_rows,
        "Strata native MTP speculation on the RTX 5060 Ti (Compact build, every routed expert on the card), "
        "twelve held-out prompts of four kinds, 192 tokens each. Every prompt is identical to Strata's own "
        "plain decode. Engine-native speculation without a NeuralSplice worker.",
        "tab:strataspec",
        wide=True,
    )
    return out_win, out_spec


def exact_table(sv5090, s5060, c5060, multi, dense, out):
    cal = sv5090["calibration"]
    cells = []

    def rows_ok(text, label):
        m = re.match(r"(?:rows )?(\d+)/(\d+)", text)
        if not m or m[1] != m[2]:
            raise ValueError(f"{label}: a logit row differs")
        return f"{m[1]}/{m[2]}"

    wide = cal["widths_2_to_9_after_keep_tail"]
    cells.append(
        f"RTX 5090, sm\\_120 & \\qwen{{}} IQ3\\_XXS & -- & "
        f"{rows_ok(wide['ngram8']['result'], 'SPLITVERIFY')} & "
        f"{rows_ok(wide['resident']['result'], 'SPLITVERIFY')} & --"
    )
    cells.append(
        f"RTX 5060 Ti, sm\\_120 & \\qwen{{}} {c5060['quant.5060']} & {c5060['exact.5060.w4']} & "
        f"{c5060['exact.5060.w9']} & {c5060['exact.5060.w9']} & {c5060['exact.5060.rollbacks']}"
    )
    cells.append(
        f"GB10, sm\\_121 & \\qwen{{}} Q4\\_K\\_M & {out.values['gb10.exact.plain']} & "
        f"{out.values['gb10.exact.ngram8']} & {out.values['gb10.exact.resident']} & "
        f"{out.values['gb10.exact.rollbacks']}"
    )
    cells.append(
        f"GB10, sm\\_121 & Qwen3-14B Q4\\_K\\_M & "
        f"{rows_ok(dense['dense.gb10.14b.rows'], 'GB10DENSEVERIFY')} & -- & -- & --"
    )
    cells.append(
        f"GB10, sm\\_121 & Qwen3-32B Q4\\_K\\_M & "
        f"{rows_ok(dense['dense.gb10.32b.rows'], 'GB10DENSEVERIFY')} & -- & -- & --"
    )
    for key, value in dense.items():
        out.put(key, value)
    cells.append(RULE)
    stock = []
    for name, cell in multi["results"].items():
        arch = re.match(r"(sm_\d+) \((\w+),", name)
        stock.append(cell["stock_control_rows"])
        cells.append(
            f"{arch[2].upper()}, {arch[1].replace('_', chr(92) + '_')} & Qwen3-4B Q4\\_K\\_M & "
            f"{rows_ok(cell['verify_rows_bit_identical'], 'GAP3CVERIFY')} & -- & -- & --"
        )
    out.put("exact.logits-per-row", thousands(cal["logits_per_row"]))
    out.put("exact.rows.w9", rows_ok(wide["resident"]["result"], "SPLITVERIFY"))
    out.put("exact.rows.w4", rows_ok(multi["results"]["sm_80 (a100, Ampere)"]["verify_rows_bit_identical"], "GAP3CVERIFY"))
    out.put("exact.stock.best", max(stock, key=lambda s: int(s.split("/")[0])))
    out.put("exact.stock.5060", c5060["exact.5060.stock"])
    out.put("exact.archs", len(multi["results"]) + 2)
    decline = re.match(r"(\d+/\d+) at widths", multi["qwen4_decline"]["rows_identical"])
    out.put("exact.qwen4.decline", decline[1])
    out.put("exact.5060.replies", re.match(r"\d+/\d+", s5060["token_parity"])[0])
    out.put("exact.5060.speedup", f"{s5060['speedup']:.3f}")
    return table(
        "llrrrr",
        "Device & Target & $W\\le4$ & $W\\le9$ & Resident & Rollbacks",
        cells,
        "Logit rows of a batched VERIFY that are bit-identical to serial single-row decode "
        "on the same device, four prefix lengths per harness, every logit of every row "
        "compared. Resident adds the recurrent-state ring; rollbacks restore the serial "
        "state after a full-width VERIFY.",
        "tab:exact",
        wide=True,
    )


PROOF3_ARMS = {
    "natorig": "Native greedy",
    "spec": "Native draft-simple",
    "t1": "Door, Tier 1",
    "t2": "Door, Tier 1 + Tier 2",
}


def proof3_medians(receipt):
    arms = tuple(dict.fromkeys(r["arm"] for r in receipt))
    if arms != tuple(PROOF3_ARMS):
        raise ValueError("PROOF3: unexpected arm order")
    return {
        a: statistics.median(r["tps"] for r in receipt if r["arm"] == a) for a in arms
    }


def proof3_table(receipt, ctx8k, out):
    """Counterbalanced serving run, per-line {"leg","arm","dom","rep","tps","ids"}.
    Parity per (dom, rep) group: every arm's IDs equal, or equal after one terminal
    end-of-generation ID that the native arms record and the door arms consume as the
    stop signal. Anything else refuses."""
    medians = proof3_medians(receipt)
    base = medians["natorig"]
    cells = []
    for a, label in PROOF3_ARMS.items():
        delta = "--" if a == "natorig" else pct(medians[a], base) + r"\%"
        out.put(f"proof3.{a}", f"{medians[a]:.1f}")
        cells.append(f"{label} & {medians[a]:.1f} & {delta}")
    groups, fired = {}, {}
    for r in receipt:
        # Every leg of every arm is audited: an arm runs once per direction.
        groups.setdefault((r["dom"], r["rep"]), []).append((r["arm"], r["ids"]))
        count = (r.get("stats") or {}).get("metacontroller", {}).get("tier2_overrides", 0)
        fired[r["arm"], r["leg"]] = max(fired.get((r["arm"], r["leg"]), 0), count)
    identical, terminal = 0, set()
    for key, g in groups.items():
        outs = [ids for _, ids in g]
        n = min(map(len, outs))
        if any(v[:n] != outs[0][:n] for v in outs) or max(map(len, outs)) - n > 1:
            raise ValueError(f"PROOF3: arms diverge in {key!r}")
        if len({len(v) for v in outs}) == 1:
            identical += 1
            continue
        if {(a in ("t1", "t2"), len(v) == n) for a, v in g} != {(True, True), (False, False)}:
            raise ValueError(f"PROOF3: unexpected short arm in {key!r}")
        terminal.update(v[-1] for v in outs if len(v) > n)
    if len(terminal) > 1:
        raise ValueError("PROOF3: the extra terminal ID is not one end-of-generation ID")
    # The counter restarts with each server, so the run's total is the sum over legs.
    overrides = sum(fired.values())
    out.put("proof3.t1.vs-native", pct(medians["t1"], base))
    out.put("proof3.t1.ratio", r2(medians["t1"] / base))
    out.put("proof3.t1.vs-spec", pct(medians["t1"], medians["spec"]))
    out.put("proof3.spec.vs-native", pct(medians["spec"], base))
    out.put("proof3.t2.vs-t1", pct(medians["t2"], medians["t1"]))
    out.put("proof3.overrides", overrides)
    out.put("proof3.groups", len(groups))
    out.put("proof3.groups.full", identical)
    out.put("proof3.groups.eog", len(groups) - identical)
    out.put("proof3.domains", len({r["dom"] for r in receipt}))
    out.put("proof3.legs", len({r["leg"] for r in receipt}))
    out.put("proof3.per-arm", len(receipt) // len(medians))
    slow = proof3_medians(ctx8k)
    out.put("ctx8k.t1", f"{slow['t1']:.1f}")
    out.put("ctx8k.native", f"{slow['natorig']:.1f}")
    out.put("ctx8k.t1.vs-native", pct(slow["t1"], slow["natorig"]))
    out.put("ctx8k.t2.vs-native", pct(slow["t2"], slow["natorig"]))
    return table(
        "lrr",
        "Arm & Median tok/s & vs.\\ native",
        cells,
        f"Serving run on one RTX 5090: Qwen3-14B with a 4B draft, "
        f"{len({r['dom'] for r in receipt})} domains, two repetitions, "
        f"{len({r['leg'] for r in receipt})} counterbalanced legs, context 2048, VERIFY "
        f"width 4, {len(receipt) // len(medians)} requests per arm. The Tier-2 advisory "
        f"runs the same package on its CPU backend and fired {overrides} overrides. "
        f"All {len(groups)} (domain, repetition) groups are token-identical across arms: "
        f"{identical} including the terminal ID, {len(groups) - identical} up to it.",
        "tab:proof3",
    )


def tier2_table(ane, m6, thermal, veto, cond4, cond5, out):
    live = ane["live_ane_verification"]
    lat, par = live["latency_us"], live["numerical_parity"]
    if not live["ane_hardware_active"] or live["gpu_contention_check"]["delta_jobs"] != 0:
        raise ValueError("TIER2ANE: accelerator inactive or GPU jobs observed")
    agree = min(
        par["moe_k_decision_match_rate"],
        par["phase_route_decision_match_rate"],
        par["spiral_alert_match_rate"],
    )
    if agree != 1.0:
        raise ValueError("TIER2ANE: accelerator decisions differ from the CPU reference")
    rounds = veto["rounds"]
    close(veto["avoided_losing_rounds"] - veto["wrong_veto_winners"], veto["net_bypass"], 0,
          "margin veto net")
    out.put("ane.p50", f"{lat['ane_p50_us']:.1f}")
    out.put("ane.p95", f"{lat['ane_p95_us']:.1f}")
    out.put("ane.iters", lat["iterations"])
    out.put("ane.windows", par["samples"])
    out.put("ane.max-logit-diff", f"{par['max_abs_logit_diff']:.3f}")
    out.put("ane.poll-ns", f"{ane['hardware']['shm_poll_hosts']['aarch64_m1_max_ns_per_poll']:.1f}")
    out.put("m6.single", f"{m6['arms_us']['ane0_serial']:.1f}")
    out.put("m6.dual", f"{m6['arms_us']['ane_split_dual']:.1f}")
    out.put("m6.call-ms", f"{m6['per_call_split_ms']['wall_avg']:.3f}")
    route = thermal["routing_decision"]
    out.put("m6.thermal.idle", f"{thermal['idle_baseline_c']['max']:.1f}")
    out.put("m6.thermal.max", f"{route['steady_state_max_c']:.1f}")
    out.put("m6.thermal.rounds", len(thermal["load_route_c"]))
    out.put("veto.train", rounds["train"])
    out.put("veto.heldout", rounds["val"])
    out.put("veto.avoided", veto["avoided_losing_rounds"])
    out.put("veto.wrong", veto["wrong_veto_winners"])
    out.put("veto.net", f"{veto['net_bypass']:+d}")
    out.put("veto.threshold", f"{veto['calibrated_thr']:.2f}")

    # Conductor v4: recompute Apple M6 medians and 0-ULP parity from raw measurement rows.
    cp = cond4["runs"]["code_pair"]
    ed = cond4["runs"]["edit"]
    for run_name, run_obj in cond4["runs"].items():  # the table claims 0-ULP over the legs of every suite
        parity, legs = run_obj.get("parity", []), run_obj["measurements"]
        if {p["arm"] for p in parity} != {m["arm"] for m in legs} - {"plain"}:
            raise ValueError(f"CONDUCTORV4 {run_name}: a drafting arm has no parity row")
        if any(p["max_ulp"] != 0 or not p["raw_rows_checked"] or not p["cache_cuts_checked"] for p in parity):
            raise ValueError(f"CONDUCTORV4 {run_name}: non-zero ULP parity failure")
        if len({m["cache_sha256"] for m in legs}) != 1:
            raise ValueError(f"CONDUCTORV4 {run_name}: final caches differ")
    total_legs = sum(len(r["measurements"]) for r in cond4["runs"].values())

    def _med_arm(run_obj, arm):
        rows = [m for m in run_obj["measurements"] if m["arm"] == arm]
        if not rows:
            raise ValueError(f"CONDUCTORV4: missing arm {arm}")
        return statistics.median(m["tok_s"] for m in rows)

    def _med_score_p50(run_obj, arm):
        vals = [m["score_us"]["p50"] for m in run_obj["measurements"] if m["arm"] == arm]
        return statistics.median(vals)

    c4_plain = _med_arm(cp, "plain")
    c4_cpu = _med_arm(cp, "mlp_cpu")
    c4_ane = _med_arm(cp, "mlp_ane")
    c4_lookup = _med_arm(cp, "cpu")
    c4_sc_cpu = _med_score_p50(cp, "mlp_cpu")
    c4_sc_ane = _med_score_p50(cp, "mlp_ane")
    c4_edit_ane = _med_arm(ed, "mlp_ane")
    c4_edit_lookup = _med_arm(ed, "cpu")
    out.put("cond4.plain", f"{c4_plain:.2f}")
    out.put("cond4.cpu", f"{c4_cpu:.2f}")
    out.put("cond4.ane", f"{c4_ane:.2f}")
    out.put("cond4.lookup", f"{c4_lookup:.2f}")
    out.put("cond4.vs-plain", r2(c4_ane / c4_plain))
    out.put("cond4.vs-cpu", pct(c4_ane, c4_cpu))
    out.put("cond4.score.cpu", f"{c4_sc_cpu:.1f}")
    out.put("cond4.score.ane", f"{c4_sc_ane:.1f}")
    out.put("cond4.score.ratio", r2(c4_sc_cpu / c4_sc_ane))
    out.put("cond4.edit.ane", f"{c4_edit_ane:.2f}")
    out.put("cond4.edit.lookup", f"{c4_edit_lookup:.2f}")
    out.put("cond4.edit.vs-lookup", pct(c4_edit_ane, c4_edit_lookup))
    out.put("cond4.legs", str(total_legs))

    # Conductor v5: active ANE control plane on Apple M1 Ultra.
    for key, value in cond5.items():
        out.put(key, value)

    v = out.values
    cells = [
        rf"Conductor v5, M1 Ultra (active ANE) & Concurrent $256\times256$ fp16 policy tile "
        rf"(width/source/prefetch/sparse-KV): {v['cond5.ane']} vs.\ {v['cond5.fixed']} fixed "
        rf"({v['cond5.vs-fixed']}$\times$) and {v['cond5.plain']} tok/s plain "
        rf"({v['cond5.vs-plain']}$\times$); Coda 32K rescoring cut {v['cond5.coda.cut']}$\times$ "
        rf"({v['cond5.coda.keys']} vs.\ {v['cond5.coda.fixed-keys']} keys, {v['cond5.coda.hits']} hits); 0-ULP parity",
        rf"\addlinespace Conductor v4, M6 (ANE drafter) & Prompt-trained MLP scored on ANE during MLX verify: "
        rf"{v['cond4.ane']} vs.\ {v['cond4.cpu']} CPU batch ({v['cond4.vs-cpu']}\%) and "
        rf"{v['cond4.plain']} tok/s plain ({v['cond4.vs-plain']}$\times$); "
        rf"{v['cond4.score.ratio']}$\times$ ANE scoring ({v['cond4.score.ane']} vs.\ {v['cond4.score.cpu']}\,$\mu$s); 0-ULP over {v['cond4.legs']} legs",
        rf"\addlinespace Neural Engine, M1 Max (advisory) & Inference p50 {v['ane.p50']}\,$\mu$s over "
        rf"{v['ane.iters']} runs; decisions equal the CPU fp32 reference on "
        rf"{v['ane.windows']}/{v['ane.windows']} windows; zero GPU jobs",
        rf"\addlinespace Neural Engine, M6 (microbench) & Inference {v['m6.single']}\,$\mu$s on one engine, "
        rf"{v['m6.dual']}\,$\mu$s split across two",
        rf"\addlinespace CPU, serving loop & {v['proof3.overrides']} overrides in the run of "
        rf"Table~\ref{{tab:proof3}}; {v['proof3.t2.vs-t1']}\% against Tier 1 alone",
        rf"\addlinespace Offline, logged margins & Margin veto: {v['veto.avoided']} losing rounds avoided, "
        rf"{v['veto.wrong']} winners vetoed, net {v['veto.net']} of {v['veto.heldout']} "
        "held-out rounds",
        rf"\addlinespace Wall clock, GB10 & Static $K=3$ beats plain at "
        rf"{v['gb10veto.32b.static-vs-plain']}$\times$ (Qwen3-32B) and "
        rf"{v['gb10veto.14b.static-vs-plain']}$\times$ (Qwen3-14B), all runs exact; the "
        rf"learned veto trails static ({v['gb10veto.32b.veto-vs-static']}$\times$, "
        rf"{v['gb10veto.14b.veto-vs-static']}$\times$) and is not promoted",
    ]
    return table(
        ">{\\raggedright\\arraybackslash}p{0.31\\columnwidth}"
        ">{\\raggedright\\arraybackslash}p{0.62\\columnwidth}",
        "Backend & Evidence",
        cells,
        "Tier-2 Neural Conductor evidence across Apple Neural Engine (v5 active control plane, "
        "v4 branch drafter, standalone advisory) and CPU/GPU baselines. All live ANE arms preserve "
        "0-ULP verifier parity and identical logical cache digests.",
        "tab:tier2",
    )


def check_strata_panel(rows, summary):
    prompts = 12
    budget = 192
    measured = [row for row in rows if row["label"] != "S0"]
    expected = [(leg, f"p{i:02}") for leg in ("A1", "B1", "B2", "A2") for i in range(prompts)]
    if [(r["label"], r["prompt"]) for r in measured] != expected:
        raise ValueError("ENGSTRATA3090ROWS: expected all 12 prompts in ABBA order")
    for index, row in enumerate(measured):
        ref = measured[index % prompts]
        if row["arm"] != row["label"][0] or row["prompt_tokens"] != ref["prompt_tokens"]:
            raise ValueError("ENGSTRATA3090ROWS: mismatched arm or prompt length")
        if row["n_decode"] != budget or len(token_ids(row["ids"])) != budget or row["ids"] != ref["ids"]:
            raise ValueError("ENGSTRATA3090ROWS: expected 192 identical IDs per prompt")
        if not 0 < row["decode_s"] <= row["wall_s"] < math.inf:
            raise ValueError("ENGSTRATA3090ROWS: invalid decode or wall time")

    for arm, name in (("A", "plain"), ("B", "managed")):
        legs = [row for row in measured if row["arm"] == arm]
        decode = sum(r["decode_s"] for r in legs)
        wall = sum(r["wall_s"] for r in legs)
        tokens = len(legs) * budget
        close(tokens / decode, summary[f"{name}_tok_s"], 1e-4, f"{name} decode")
        close((tokens - len(legs)) / decode, summary[f"{name}_pure_decode_tok_s"], 1e-4, f"{name} post-prefill")
        close(tokens / wall, summary[f"{name}_wall_tok_s"], 1e-4, f"{name} HTTP wall")
    close(summary["managed_wall_tok_s"] / summary["plain_wall_tok_s"], summary["wall_speedup"], 1e-4, "HTTP ratio")
    return len(measured)


def engines_table(root, pins, out, df5060):
    """Decode rates and parity by worker or engine-native mode."""
    managed_rows = []
    matched_rows = []
    native_rows = []
    split_rows = []

    def managed_row(key, engine, host, target, parity=None, *, group=managed_rows):
        r = verified(root, pins[key])
        par = r["token_parity"]
        if par["legs"] != par["identical"] or par["differing"]:
            raise ValueError(f"{key}: a leg differs from its stock reference")
        close(r["managed_tok_s"] / r["plain_tok_s"], r["speedup"], 1e-3, key)
        cell = parity if parity is not None else f"{par['legs']}/{par['legs']} legs"
        group.append(" & ".join((
            engine, host, target,
            f"{r2(r['speedup'])}$\\times$", cell,
        )))
        return r

    r = managed_row("ENGLLAMA3090", r"llama.cpp, DFlash2", "RTX 3090",
                    r"Qwen4-35B-A3B GSQ-RCO IQ3\_XXS")
    out.put("engines.llama3090.speedup", r2(r["speedup"]))
    out.put("engines.llama3090.managed", r2(r["managed_tok_s"]))
    out.put("engines.llama3090.plain", r2(r["plain_tok_s"]))
    out.put("engines.llama3090.parity", f"{r['token_parity']['legs']}/{r['token_parity']['legs']}")
    out.put("engines.llama3090.spec-k", r["spec_k"])

    rs = managed_row("ENGSTRATA3090", "Strata, DFlash2", "RTX 3090", "Qwen4-35B-A3B Compact")
    audited = check_strata_panel(verified(root, pins["ENGSTRATA3090ROWS"]), rs)
    if audited != rs["token_parity"]["legs"]:
        raise ValueError("ENGSTRATA3090: parity count differs from the measured panel")
    if rs.get("mode") != "managed-decode" or rs.get("engine") != "strata":
        raise ValueError("ENGSTRATA3090: expected managed-decode Strata worker receipt")
    if rs.get("offered", 0) <= 0 or rs.get("accepted", 0) <= 0:
        raise ValueError("ENGSTRATA3090: expected nonzero spec offered/accepted counters")
    out.put("engines.strata3090.speedup", r2(rs["speedup"]))
    out.put("engines.strata3090.managed", r2(rs["managed_tok_s"]))
    out.put("engines.strata3090.plain", r2(rs["plain_tok_s"]))
    out.put("engines.strata3090.wall", r2(rs["managed_wall_tok_s"]))
    out.put("engines.strata3090.wall-plain", r2(rs["plain_wall_tok_s"]))
    out.put("engines.strata3090.wall-speedup", r2(rs["wall_speedup"]))
    out.put("engines.strata3090.pure", r2(rs["managed_pure_decode_tok_s"]))
    out.put("engines.strata3090.pure-plain", r2(rs["plain_pure_decode_tok_s"]))
    out.put("engines.strata3090.stream", r2(rs["streaming_12p"]["pooled_wall_tok_s"]))
    out.put("engines.strata3090.parity", f"{audited}/{audited}")
    out.put("engines.strata3090.fnv", rs["token_parity"]["cross_binary_fnv64_vs_strata_cli"])
    out.put("engines.strata3090.spec-k", rs["spec_k"])
    cli = verified(root, pins["STRATACLI3090"])["strata3090.cli"]
    out.put("strata3090.cli", cli)
    out.put("strata3090.overhead", f"{100 * (1 - rs['managed_tok_s'] / float(cli)):.1f}")
    out.put("strata3090.round", r2(rs["managed_ms_per_round"]))
    out.put("strata3090.stream", r2(rs["streaming_12p"]["pooled_wall_tok_s"]))

    # Prose receipt: the adaptive-K README's pooled table and parity audit.
    v = verified(root, pins["ENGADAPT5060"])
    pooled, plain = float(v["adaptive-pooled"]), float(v["plain-pooled"])
    close(pooled / plain, float(v["vs-plain"]), 1e-3, "ENGADAPT5060 ratio")
    close(pooled / float(v["static-k3-pooled"]), float(v["vs-static"]), 1e-3,
          "ENGADAPT5060 vs static")
    if v["ids"] != "32/32":
        raise ValueError("ENGADAPT5060: adaptive parity cell changed")
    managed_rows.append(" & ".join((
        r"llama.cpp, adaptive-K", "RTX 5060 Ti", r"Qwen3-4B Q4\_K\_M",
        f"{r2(pooled / plain)}$\\times$",
        thousands(int(v["calls"].replace(",", ""))) + " calls",
    )))
    out.put("engines.adapt5060.speedup", r2(pooled / plain))
    out.put("engines.adapt5060.vs-static", r2(pooled / float(v["static-k3-pooled"])))
    out.put("engines.adapt5060.pooled", v["adaptive-pooled"])
    out.put("engines.adapt5060.plain", v["plain-pooled"])
    out.put("engines.adapt5060.calls", thousands(int(v["calls"].replace(",", ""))))

    # The receipt's 84 legs include one S0 stock-reference leg per prompt, equal
    # to the reference by construction; the table counts the 72 independent legs,
    # re-verified leg-by-leg against the pinned per-leg IDs.
    leg_rows = verified(root, pins["ENGVULKANM1ROWS"])
    reference = {}
    for row in leg_rows:
        if row.get("label") == "S0":
            reference[row["prompt"]] = row["ids"]
    independent = identical = 0
    for row in leg_rows:
        if row.get("label") == "S0":
            continue
        independent += 1
        stock = reference.get(row["prompt"], [])
        ids = row["ids"]
        # The receipt's rule: a drive leg stops before the end-of-generation
        # token stock returns, so the leg is a prefix of the stock pass missing
        # at most that one token.
        identical += (
            row["prompt"] in reference
            and stock[: len(ids)] == ids
            and len(stock) - len(ids) <= 1
        )
    r = managed_row(
        "ENGVULKANM1", r"llama.cpp, Vulkan", "M1 Max",
        "Qwen4-35B IQ2X-mix",
        parity=f"{identical}/{independent} legs",
    )
    par = r["token_parity"]
    if (independent + len(reference) != par["legs"]
            or identical != par["identical"] - len(reference)):
        raise ValueError("ENGVULKANM1ROWS: leg counts do not match the receipt")
    out.put("engines.vulkanm1.speedup", r2(r["speedup"]))
    out.put("engines.vulkanm1.managed", r2(r["managed_tok_s"]))
    out.put("engines.vulkanm1.plain", r2(r["plain_tok_s"]))
    out.put("engines.vulkanm1.parity", f"{identical}/{independent}")
    out.put("engines.vulkanm1.reflegs", str(len(reference)))

    # The 5060 Ti DFlash2 loss reuses the DFLASH25060 pin verified above.
    par = df5060["token_parity"]
    managed_rows.append(" & ".join((
        r"llama.cpp, DFlash2", "RTX 5060 Ti", "Qwen4-35B IQ2X-mix",
        f"{out.values['df5060.pooled']}$\\times$", f"{par['legs']}/{par['legs']} legs",
    )))

    # ngram-simple managed decode (#130): the drafter is the target's own
    # token history, so it needs no draft-model memory. Each receipt runs the
    # same 7-arm panel: S0/S1/S2 are stock passes (S0 is the parity reference,
    # S1/S2 its determinism repeats) and A1/A2/B1/B2 are the managed drive
    # legs. Report the managed subset and the full panel separately.
    def ngram_row(key, rowskey, engine, host):
        leg_rows = verified(root, pins[rowskey])
        reference = {
            row["prompt"]: row["ids"]
            for row in leg_rows
            if row.get("label") == "S0"
        }
        managed = stock_repeat = 0
        for row in leg_rows:
            if row.get("label") == "S0":
                continue
            stock = reference.get(row["prompt"], [])
            ids = row["ids"]
            identical = (
                row["prompt"] in reference
                and stock[: len(ids)] == ids
                and len(stock) - len(ids) <= 1
            )
            if not identical:
                raise ValueError(f"{rowskey}: a leg differs from its stock reference")
            if row.get("arm") in ("A", "B"):
                managed += 1
            else:
                stock_repeat += 1
        if managed != 48 or stock_repeat != 24 or len(reference) != 12:
            raise ValueError(f"{rowskey}: arm mix changed; review the parity cell")
        r = managed_row(
            key, engine, host, r"Qwen4-35B IQ2X-mix",
            parity=f"{managed}/{managed} managed, {len(leg_rows)}/{len(leg_rows)} total",
        )
        if r["token_parity"]["legs"] != len(leg_rows):
            raise ValueError(f"{key}: total parity count differs from raw rows")
        if r.get("drafter") != "ngram-simple":
            raise ValueError(f"{key}: drafter changed; review the row label")
        return r

    r = ngram_row("ENGNGM1MAX", "ENGNGM1ROWS", r"llama.cpp, ngram-simple", "M1 Max")
    out.put("engines.ngramm1.speedup", r2(r["speedup"]))
    out.put("engines.ngramm1.managed", r2(r["managed_tok_s"]))
    out.put("engines.ngramm1.plain", r2(r["plain_tok_s"]))
    out.put("engines.ngramm1.parity", "48/48")
    out.put("engines.ngram.total", f"{r['token_parity']['identical']}/{r['token_parity']['legs']}")

    r = ngram_row("ENGNG5060", "ENGNG5060ROWS", r"llama.cpp, ngram-simple", "RTX 5060 Ti")
    out.put("engines.ngram5060.speedup", r2(r["speedup"]))
    out.put("engines.ngram5060.managed", r2(r["managed_tok_s"]))
    out.put("engines.ngram5060.plain", r2(r["plain_tok_s"]))
    out.put("engines.ngram5060.parity", "48/48")

    # Strata: layer-split greedy parity anchor. The receipt carries no draft,
    # verify or managed fields, and the row must keep saying so: a receipt swap
    # that adds a managed round has to fail here, not silently upgrade the cell.
    s = verified(root, pins["ENGSTRATA"])

    def managed_marker(node):
        if isinstance(node, dict):
            return any(
                any(m in str(k).lower() for m in ("draft", "verify", "managed", "spec"))
                or managed_marker(v)
                for k, v in node.items()
            )
        if isinstance(node, list):
            return any(managed_marker(v) for v in node)
        return False

    if managed_marker(s):
        raise ValueError("ENGSTRATA: receipt gained a managed-decode field")
    arms = s["arms"]
    if s["greedy_match"] is not True or len(arms) < 2:
        raise ValueError("ENGSTRATA: greedy arms do not match")
    toks = [a["tokens"] for a in arms.values()]
    if any(t != toks[0] for t in toks[1:]) or len(toks[0]) != s["decode_steps"]:
        raise ValueError("ENGSTRATA: arm token streams differ")
    split_rows.append(" & ".join((
        "Strata (greedy parity)", "GB10", r"Qwen4-35B, 40-layer split", "--",
        f"{s['decode_steps']}/{s['decode_steps']} steps",
    )))
    if "greedy" not in split_rows[-1]:
        raise ValueError("ENGSTRATA: the row must say greedy parity")
    out.put("engines.strata.parity", f"{s['decode_steps']}/{s['decode_steps']}")

    # Strata's own MTP speculation, measured on its engine with no NeuralSplice worker: shown for
    # completeness and labelled in the row; it must not be mistaken for a managed-decode cell.
    k1 = verified(root, pins["STRATAK1"])
    close(float(k1["sp.k1.spec"]) / float(k1["sp.k1.plain"]), float(k1["sp.k1.x"]), 1e-3, "STRATAK1")
    native_rows.append(" & ".join((
        "Strata (own MTP, no worker)", "RTX 5060 Ti", r"Qwen4-35B-A3B Compact",
        rf"{k1['sp.k1.x']}$\times$", f"{k1['sp.k1.n']}/{k1['sp.k1.n']} prompts",
    )))
    if "no worker" not in native_rows[-1]:
        raise ValueError("STRATAK1: the row must say no worker took part")
    out.put("engines.stratamtp.speedup", k1["sp.k1.x"])
    out.put("engines.stratamtp.parity", f"{k1['sp.k1.n']}/{k1['sp.k1.n']}")

    # GB10 matched panel: one host, one 12-prompt x 192-token decode
    # panel, stock reference legs plus ABBA plain/managed legs per engine.
    # llama.cpp and PrismML rows are managed decode with the same DFlash2
    # drafter; the Strata row is the engine's own MTP K sweep, labelled
    # no-worker like the 5060 Ti row.
    gb = managed_row("ENGLLAMAGB10", r"llama.cpp, DFlash2", "GB10",
                     r"Qwen4-35B-A3B UD-Q4\_K\_M", group=matched_rows)
    out.put("engines.gb10llama.speedup", r2(gb["speedup"]))
    out.put("engines.gb10llama.managed", r2(gb["managed_tok_s"]))
    out.put("engines.gb10llama.plain", r2(gb["plain_tok_s"]))
    out.put("engines.gb10llama.parity",
            f"{gb['token_parity']['legs']}/{gb['token_parity']['legs']}")

    gp = managed_row("ENGPRISMGB10", "PrismML", "GB10",
                     r"Qwen4-35B-A3B UD-Q4\_K\_M", group=matched_rows)
    out.put("engines.gb10prism.speedup", r2(gp["speedup"]))
    out.put("engines.gb10prism.managed", r2(gp["managed_tok_s"]))
    out.put("engines.gb10prism.plain", r2(gp["plain_tok_s"]))
    out.put("engines.gb10prism.parity",
            f"{gp['token_parity']['legs']}/{gp['token_parity']['legs']}")

    st = verified(root, pins["STRATABGB10"])
    if st.get("engine") != "strata-q4-lite" or str(st.get("best_k")) not in st.get("ks", {}):
        raise ValueError("STRATABGB10: receipt shape changed")
    for k, cell in st["ks"].items():
        close(cell["spec_tok_s"] / cell["plain_tok_s"], cell["speedup"], 1e-3,
              f"STRATABGB10 K={k}")
        if cell["prompt_legs_identical"] != "24/24":
            raise ValueError(f"STRATABGB10 K={k}: parity cell changed")
    bk = st["ks"][str(st["best_k"])]
    matched_rows.append(" & ".join((
        "Strata (own MTP, no worker)", "GB10", r"Qwen4-35B-A3B Compact",
        rf"{r2(bk['speedup'])}$\times$", "24/24 prompts",
    )))
    if "no worker" not in matched_rows[-1]:
        raise ValueError("STRATABGB10: the row must say no worker took part")
    for k, cell in st["ks"].items():
        out.put(f"engines.stratamtp.gb10.k{k}", r2(cell["speedup"]))
    out.put("engines.stratamtp.gb10.best", r2(bk["speedup"]))
    out.put("engines.stratamtp.gb10.best-k", str(st["best_k"]))
    out.put("engines.stratamtp.gb10.parity", "24/24")

    # PrismML: token-exact managed decode; draft offers fired on one of three
    # prompts (the pin anchors the offered=0 lines for the other two).
    if "ENGPRISMML" in pins:
        v = verified(root, pins["ENGPRISMML"])
        legs = sum(int(v[f"p{i}"].split("/")[0]) for i in range(3))
        if any(v[f"p{i}"] != "64/64" for i in range(3)):
            raise ValueError("ENGPRISMML: a prompt's IDs differ")
        drafted = 3 - sum(
            v.get(f"p{i}-offered") == "offered=0" for i in range(3)
        )
        if drafted != 1 or int(v["offered"]) <= 0:
            raise ValueError("ENGPRISMML: draft coverage changed; review the prose")
        managed_rows.append(" & ".join((
            "PrismML", "RTX 3090", r"Ternary-Bonsai-2.5-27B PTQ1\_0", "--",
            f"{legs}/{legs} IDs",
        )))
        out.put("engines.prismml.parity", f"{legs}/{legs}")
        out.put("engines.prismml.drafting", "one")
        out.put("engines.prismml.offered", v["offered"])
        out.put("engines.prismml.accepted", v["accepted"])
    else:
        managed_rows.append(" & ".join((
            "PrismML", "RTX 3090", r"Ternary-Bonsai-2.5-27B PTQ1\_0", "--",
            r"\textit{in review}",
        )))

    # MLX family: two engines, token-exact managed decode on CPU; speed unmeasured.
    m = verified(root, pins["ENGMLXCPU"])
    engines = m["engines"]
    if set(engines) != {"omlx", "mlx-lm"}:
        raise ValueError("ENGMLXCPU: the engine set changed")
    for name, e in engines.items():
        if e["mode"] != "managed-decode" or "144/144" not in e["token_exact"]:
            raise ValueError(f"ENGMLXCPU {name}: parity claim changed")
    if "speed" not in m["not_measured"]:
        raise ValueError("ENGMLXCPU: the no-speed-claim note changed")
    managed_rows.append(" & ".join((
        r"MLX (mlx-lm, oMLX)", "CPU", "tiny Qwen3", "--",
        r"2 engines, 144/144 IDs each",
    )))
    out.put("engines.mlx.parity", "144/144")
    out.put("engines.mlx.engines", "2")

    # MLX own MTP on the checkpoint's MTP head, measured on its engine with
    # no NeuralSplice worker: parallel to the Strata own-MTP row. The receipt
    # carries every arm's per-prompt ids, so parity is re-counted here against
    # mlx-lm's own plain decode rather than trusted from a summary field. The
    # plain2 determinism arm must reproduce plain on every prompt.
    if "MLXQ4MTP" in pins:
        q = verified(root, pins["MLXQ4MTP"])
        if q.get("gen") != 192 or "oQ4e-mtp" not in str(q.get("model", "")):
            raise ValueError("MLXQ4MTP: panel shape or target changed")
        qrows = q.get("rows")
        qarms = q.get("arms")
        if not isinstance(qrows, list) or not isinstance(qarms, dict):
            raise ValueError("MLXQ4MTP: receipt lost its per-prompt rows")
        spec_ks = sorted(
            int(a[3:]) for a in qarms if a.startswith("mtp") and a[3:].isdigit())
        if not spec_ks or "plain2" not in qarms:
            raise ValueError("MLXQ4MTP: expected plain/plain2/mtp<K> arms")
        by_arm = {}
        for r in qrows:
            by_arm.setdefault(r["arm"], {})[r["prompt"]] = r
        plain_ids = {p: r["ids"] for p, r in by_arm["plain"].items()}
        for p, r in by_arm["plain2"].items():
            if r["ids"] != plain_ids.get(p):
                raise ValueError(f"MLXQ4MTP {p}: plain2 does not reproduce plain")
        best = None
        for k in spec_ks:
            arm = f"mtp{k}"
            ident = 0
            for p, r in by_arm[arm].items():
                if r["ids"] == plain_ids.get(p):
                    ident += 1
                else:
                    fd = next(
                        (i for i, (u, v) in enumerate(zip(r["ids"], plain_ids[p]))
                         if u != v),
                        min(len(r["ids"]), len(plain_ids[p])))
                    if r.get("first_diff") != fd:
                        raise ValueError(
                            f"MLXQ4MTP {p} {arm}: first_diff record is wrong")
            n = len(by_arm[arm])
            if n == 0:
                raise ValueError(f"MLXQ4MTP {arm}: no prompts recorded")
            speed = qarms[arm].get("speedup_vs_plain")
            if speed is None:
                raise ValueError(f"MLXQ4MTP {arm}: no speedup recorded")
            if best is None or speed > best[1]:
                best = (arm, speed, ident, n, k)
        arm, speed, ident, n, k = best
        entry = qarms[arm]
        managed = entry["decode_tok_s_median"]
        plain_med = qarms["plain"]["decode_tok_s_median"]
        close(managed / plain_med, float(speed), 1e-3, "MLXQ4MTP ratio")
        native_rows.append(" & ".join((
            r"MLX (own MTP, no worker)", "M1 Max",
            rf"Qwen4-35B-A3B oQ4e-mtp, $K={k}$",
            rf"{r2(speed)}$\times$", f"{ident}/{n} prompts",
        )))
        if "no worker" not in native_rows[-1]:
            raise ValueError("MLXQ4MTP: the row must say no worker took part")
        out.put("engines.mlxmtp.speedup", r2(speed))
        out.put("engines.mlxmtp.managed", r2(managed))
        out.put("engines.mlxmtp.plain", r2(plain_med))
        out.put("engines.mlxmtp.parity", f"{ident}/{n}")
        out.put("engines.mlxmtp.spec-k", str(k))
        for kk in spec_ks:
            out.put(f"engines.mlxmtp.k{kk}.speedup",
                    r2(qarms[f'mtp{kk}']["speedup_vs_plain"]))

    return table(
        "lllrl",
        "Engine & Host & Target & Speedup & Parity",
        [
            r"\multicolumn{5}{@{}l}{\textit{Managed workers}}", *managed_rows, RULE,
            r"\multicolumn{5}{@{}l}{\textit{Matched GB10 panel: two managed workers and one native control}}",
            *matched_rows, RULE,
            r"\multicolumn{5}{@{}l}{\textit{Engine-native speculation}}", *native_rows, RULE,
            r"\multicolumn{5}{@{}l}{\textit{Layer split without speculation}}", *split_rows,
        ],
        r"Each ratio uses that engine's own plain control, not a cross-engine rate. "
        r"Worker panels time decode; adaptive-$K$ and HTTP wall include prefill. "
        r"A dash means parity only. Strata on the RTX 3090 uses a warm Q4Lite worker "
        r"with locked PLE-Q8 tables. The ngram-simple total includes the stock reference "
        r"and two repeats per prompt; the ngram rows count managed legs only. "
        r"MTP rows run outside \sys{}; the MLX MTP rate fails the equality test. "
        r"On GB10 the two DFlash2 workers share a checkpoint; Strata uses Compact. "
        r"The ratios do not rank engines.",
        "tab:engines",
        wide=True,
        font_size=r"\footnotesize",
        tabcolsep="4pt",
    )


def summary_table(out):
    v = out.values
    cells = [
        rf"Online policy with lookup & RTX 5090 & Qwen3-14B & plain serving & "
        rf"{v['heldout.lookup.ratio']}$\times$ & {v['heldout.managed.ids']} IDs",
        rf"Door serving loop & RTX 5090 & Qwen3-14B & native greedy & "
        rf"{v['proof3.t1.ratio']}$\times$ & {v['proof3.groups']}/{v['proof3.groups']} groups",
        rf"DFlash2 drafter & RTX 5090 & \qwen{{}} & verify-off build & "
        rf"{v['frozen3.dflash.ratio']}$\times$ & {v['frozen3.per-arm']} replies",
        RULE,
        rf"Strata managed, DFlash2 & RTX 3090 & \qwen{{}} Compact & plain worker & "
        rf"{v['engines.strata3090.speedup']}$\times$ & {v['engines.strata3090.parity']} legs",
        rf"Split VERIFY, held-out & RTX 5060 Ti & \qwen{{}} & plain worker & "
        rf"{v['held.ratio']}$\times$ & {v['held.legs']} legs",
        RULE,
        rf"Static $K=3$, draft model & GB10 & Qwen3-32B & plain worker & "
        rf"{v['gb10veto.32b.static-vs-plain']}$\times$ & {v['gb10veto.32b.parity']} runs",
        rf"Static $K=3$, draft model & GB10 & Qwen3-14B & plain worker & "
        rf"{v['gb10veto.14b.static-vs-plain']}$\times$ & {v['gb10veto.14b.parity']} runs",
        RULE,
        rf"Conductor v5 (ANE control) & Apple M1 Ultra & Qwen3.5-2B 4-bit & plain / fixed@3 & "
        rf"{v['cond5.vs-plain']}$\times$ / {v['cond5.vs-fixed']}$\times$ & 0-ULP + digest",
        rf"Conductor v4 (ANE drafter) & Apple M6 & Qwen3.5 4-bit & plain MLX & "
        rf"{v['cond4.vs-plain']}$\times$ & 0-ULP ({v['cond4.legs']} legs)",
        RULE,
        rf"XKV qualification, 64K & M1 Max + 5060 Ti & Qwen3-0.6B & MLX alone & "
        rf"{v['xkv.64k.speedup']}$\times$ & {v['xkv.64k.pairs']} pairs",
    ]
    return table(
        "lllllr",
        "Cell & Hardware & Target & Control & Speedup & Token parity",
        cells,
        "Selected wins against the named controls. Strata compares DFlash2 decode rates "
        "with the same worker without drafts; buffered HTTP including prefill gives "
        rf"{v['engines.strata3090.wall-speedup']}$\times$. Blocks report serving tok/s, "
        "decode tok/s, wall-clock tok/s and buffered request time. The bridge compares "
        "total time against the MLX receiver, not standalone CUDA; it includes 24 greedy "
        "tokens after prefill. See Section~\\ref{sec:routing-ablation} for slower routes.",
        "tab:summary",
        wide=True,
        font_size=r"\footnotesize",
        tabcolsep="3.5pt",
    )


def render(root, pins):
    allowed = REQUIRED | set(ENGINE_KEYS) | {
        f"GAP{gap}{suffix}" for _, _, suffix in FAMILIES for gap in GAPS
    }
    if not isinstance(pins, dict) or not REQUIRED <= pins.keys() <= allowed:
        raise ValueError(
            "missing required or unknown receipt ID in verified_receipts.json"
        )
    out = Out()

    def get(key):
        return verified(root, pins[key])

    out.tables["cuda"] = cuda_table(get("C14"), out)
    out.tables["xkvlan"] = table(
        "lrrrr",
        "Cell & Source & Receiver & Bridge & Exact",
        [
            xkv_row("X32", get("X32"), "apple", out),
            xkv_row("X14", get("X14"), "radeon", out),
        ],
        "XKV across machines: mean buffered wall seconds on one transcription prompt, "
        "GB10 CUDA source, Vulkan receivers (M2 Max for Qwen3-32B, RX 9070 for Qwen3-14B), "
        "arms in forward then reverse order.",
        "tab:xkvlan",
    )
    gap_rows = [
        gap_row(root, pins, g, prefix, suffix)
        for _, prefix, suffix in FAMILIES for g in GAPS if f"GAP{g}{suffix}" in pins
    ]
    out.tables["gaps"] = table(
        "lrrr",
        "Cell & Base tok/s & New tok/s & Exact",
        gap_rows,
        "Reviewed counterbalanced quartets with full token parity.",
        "tab:gaps",
    ) if gap_rows else ""
    out.tables["frozen3"] = frozen3_table(get("FROZEN3"), out)
    metal = get("GAP2CNOTE")
    out.tables["gap2c"] = gap2c_table(
        [("hq0", get("GAP2C"))] + [(f"hq{i}", get(f"GAP2C_HQ{i}")) for i in (1, 2, 3)], out
    )
    out.tables["xkv"] = xkv_table(
        get("XKVSAMEHOST"), get("XKV64K"), get("XKV64KNOTE"),
        [(16, get("XKV3090_16K")), (48, get("XKV3090_48K"))], out,
    )
    out.tables["heldout"] = heldout_table(get("HELDOUT5090"), out)
    tuned, held = panel5060(get("PROOF2"), "PROOF2"), panel5060(get("PROOF2HELDOUT"), "PROOF2HELDOUT")
    if tuned["below"] or not held["below"]:
        raise ValueError("panels: the below-plain prompt counts changed; review the prose")
    gb10 = get("GB10HELDOUT")
    gb = panelgb10(gb10)
    out.tables["panels"] = panels_table(tuned, held, gb, out)
    cost, plain = gb10_tables(gb10, gb, out)
    c5060 = get("COST5060")
    c5060["quant.5060"] = get("PANEL5060")["quant.5060"].replace("_", "\\_")
    out.put("quant.5060", IDENTIFIER.sub(r"\\texttt{\1}", c5060["quant.5060"]))
    out.tables["verifycost"] = verifycost_table(cost, plain, c5060, metal, get("CPUVERIFY"), out)
    s5060 = get("SPLITVERIFY5060")
    out.tables["exact"] = exact_table(
        get("SPLITVERIFY"), s5060, c5060, get("GAP3CVERIFY"), get("GB10DENSEVERIFY"), out
    )
    out.tables["gb10veto"] = gb10veto_table(get("GB10VETO32"), get("GB10VETO14"), out)
    dflash2_5060(get("DFLASH25060"), get("DFLASH25060ROWS"), out)
    out.tables["verifyrows"] = verifyrows_table([
        ("5060ng", "RTX 5060 Ti, ngram-simple", get("ENGNG5060ROWS")),
        ("5060df", "RTX 5060 Ti, DFlash2", get("DFLASH25060ROWS")),
        ("3090", "RTX 3090, DFlash2, $K=2$", get("VROWS3090")),
    ], out)
    out.tables["stratawin"], out.tables["strataspec"] = strata_tables(
        get("STRATAWIN"), {k: get(f"STRATAK{k}") for k in (1, 2, 3)}, get("PLACE5060"), out
    )
    strata_3090(get("STRATAWIN3090"), out)
    compact = get("STRATACOMPACT")
    for key, value in compact.items():
        out.put(key, value)
    out.put("strata3090.compact.c8", r2(
        float(compact["strata3090.compact.w8"]) / float(compact["strata3090.compact.step"])
    ))
    out.tables["engines"] = engines_table(root, pins, out, get("DFLASH25060"))
    out.tables["proof3"] = proof3_table(get("PROOF3"), get("PROOF3CTX8K"), out)
    out.tables["tier2"] = tier2_table(
        get("TIER2ANE"), get("M6LATENCY"), get("M6THERMAL"), get("MARGINVETO"),
        get("CONDUCTORV4"), get("CONDUCTORV5"), out,
    )
    for key, value in get("DFLASH2GB10").items():
        out.put(key, value)
    out.tables["summary"] = summary_table(out)
    abl_path = root / ABLATIONS
    if abl_path.exists():
        abl = json.loads(abl_path.read_text())
        if abl.get("pins_sha256") != hashlib.sha256((root / PINS).read_bytes()).hexdigest():
            raise ValueError(
                "paper/ablations.json is stale: rerun scripts/run_ablations.py"
            )
        rows = []
        for row in abl["rows"]:
            label = row["engine"].replace("host-recompute", "host recompute")
            script = row["script"].replace("_", r"\_")
            cells = [label, rf"\texttt{{{script}}}", row["status"]]
            runs = [
                rf"{rec['device']}: {rec['speedup']:.2f}$\times$, {rec['parity']} legs"
                + (" total" if rec["pin"] in ("ENGNGM1MAX", "ENGNG5060") else "")
                for rec in row.get("receipts", []) if "speedup" in rec
            ]
            if label == "MLX/oMLX":
                runs.append(f"CPU: {out.values['engines.mlx.parity']} IDs each")
            rows.append(" & ".join([*cells, runs[0] if runs else "tests only"]))
            rows.extend(f" &  &  & {run}" for run in runs[1:])
        out.tables["ablations"] = table(
            "llll", "Engine & Harness & Status & Verified run", rows,
            r"Reproduction coverage from \texttt{scripts/run\_ablations.py} "
            rf"(harness SHA-256 \texttt{{{abl['harness_sha256'][:12]}}}). "
            r"Verified runs are pinned receipts, not fresh hardware runs. Leg counts "
            r"include stock passes where present. M1 Max and 5060 Ti lookup runs use "
            r"ngram-simple. Live harnesses need their respective host environments.",
            "tab:ablations",
            wide=True, font_size=r"\footnotesize",
        )
    return out


HEADER = r"""% Generated by scripts/sync_paper_tables.py from paper/verified_receipts.json.
% Do not edit: change the receipt or the generator, then rerun it.
\makeatletter
\newcommand{\rv}[1]{\ifcsname rv@#1\endcsname\csname rv@#1\endcsname\else
  \PackageError{receipts}{Unknown receipt value '#1'}{Run scripts/sync_paper_tables.py.}\fi}
\newcommand{\rtab}[1]{\ifcsname rt@#1\endcsname\csname rt@#1\endcsname\else
  \PackageError{receipts}{Unknown receipt table '#1'}{Run scripts/sync_paper_tables.py.}\fi}
"""


def generate(out):
    lines = [HEADER.rstrip("\n")]
    lines += [rf"\@namedef{{rv@{k}}}{{{v}}}" for k, v in sorted(out.values.items())]
    for name, body in sorted(out.tables.items()):
        if "\n\n" in body:
            raise ValueError(f"table {name}: blank line inside a macro body")
        lines.append(rf"\@namedef{{rt@{name}}}{{%" + "\n" + body + "}")
    lines.append(r"\makeatother")
    return "\n".join(lines) + "\n"


# Decimals, ratios, percentages and multipliers are measurements unless wrapped in \const.
MEASUREMENT = re.compile(r"\d+\.\d+|\d+/\d+|\d\s*\\%|\d\s*\$?\\times")
IGNORED = re.compile(
    r"\\(?:rv|rtab|const|cite[pt]?|ref|label)\{[^{}]*\}"
    r"|\d*\.\d+\\(?:columnwidth|textwidth)"
)


def lint(text, out):
    """Refuse a manuscript that quotes a number the registry does not carry.

    Guards against accidents and drift, not against an author who hides a number
    (\\const, a fraction macro, a split literal). Bare integers are not caught.
    """
    if r"\begin{document}" not in text:
        raise ValueError("manuscript has no \\begin{document}")
    # The whole file is read, preamble included; a layout dimension says so on its line.
    body = "\n".join(l for l in text.splitlines() if not l.rstrip().endswith("% layout"))
    body = re.sub(r"(?<!\\)%.*", "", body)
    inputs = re.findall(r"\\(?:input|include)\{([^{}]*)\}", body)
    if inputs != ["receipts"]:
        raise ValueError("manuscript may only \\input{receipts}; found: " + ", ".join(inputs))
    body = re.sub(r"\\begin\{(tikzpicture|verbatim)\}.*?\\end\{\1\}", "", body, flags=re.S)
    for macro, known in (("rv", out.values), ("rtab", out.tables)):
        missing = sorted(set(re.findall(rf"\\{macro}\{{([^{{}}]*)\}}", body)) - known.keys())
        if missing:
            raise ValueError(f"manuscript uses unknown \\{macro} keys: {', '.join(missing)}")
    unused = sorted(out.tables.keys() - set(re.findall(r"\\rtab\{([^{}]*)\}", body)))
    if unused:
        raise ValueError(f"generated tables never placed: {', '.join(unused)}")
    hits = MEASUREMENT.findall(IGNORED.sub("", body))
    if hits:
        raise ValueError(
            "manuscript states measurements by hand (use \\rv, or \\const for a constant): "
            + ", ".join(dict.fromkeys(hits))
        )


def check_thesis_lock(root):
    """Enforce the paper/THESIS_LOCK.md invariants on the manuscript.

    Skipped when the lock file is absent so the unit-test fixture (which
    builds a minimal paper in a tmp root) stays valid.
    """
    if not (root / "paper/THESIS_LOCK.md").exists():
        return
    text = (root / PAPER).read_text(encoding="utf-8")
    abstract_match = re.search(
        r"\\begin\{abstract\}(.*?)\\end\{abstract\}", text, re.S
    )
    if not abstract_match:
        raise ValueError("thesis lock: no abstract found")
    abstract = abstract_match.group(1)
    words = len(
        re.sub(r"\\[a-zA-Z]+(?:\{[^{}]*\})?|[{}$~\\]|--", " X ", abstract).split()
    )
    if words > 180:
        raise ValueError(f"thesis lock: abstract is {words} words (cap 180)")
    intro_match = re.search(
        r"\\section\{Introduction\}(.*?)\\section\{Problem statement\}",
        text,
        re.S,
    )
    if not intro_match:
        raise ValueError("thesis lock: cannot slice the introduction")
    intro = intro_match.group(1)
    for scope_name, scope in (("abstract", abstract), ("introduction", intro)):
        for token in (
            "Neural Reflex",
            "Neural Conductor",
            "engine composition",
            "xkv-bridge",
            "OECP-1",
        ):
            if token.casefold() not in scope.casefold():
                raise ValueError(
                    f"thesis lock: {scope_name} does not name '{token}'"
                )
    if re.search(r"\bLAN\b|\bcluster\b", abstract):
        raise ValueError("thesis lock: multi-device framing in the abstract")
    multi = [
        s
        for s in re.split(r"(?<=[.!?])\s+", intro)
        if re.search(r"\bLAN\b|\bcluster\b|across machines|multi-device", s)
    ]
    if len(multi) > 1:
        raise ValueError(
            "thesis lock: multi-device framing spans more than one intro sentence"
        )
    if re.search(
        r"\b(?:lose|loses|losing|lost)\b|slower than|stay empty|PENDING",
        abstract + intro,
    ):
        raise ValueError(
            "thesis lock: losing-cell framing in abstract or introduction"
        )


def update(root, check):
    pins = json.loads((root / PINS).read_bytes())
    out = render(root, pins)
    lint((root / PAPER).read_text(encoding="utf-8"), out)
    check_thesis_lock(root)
    target = root / GENERATED
    generated = generate(out)
    if target.exists() and target.read_text(encoding="utf-8") == generated:
        return
    if check:
        raise ValueError("stale paper/receipts.tex; run python3 scripts/sync_paper_tables.py")
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=target.parent, delete=False
    ) as tmp:
        pending = Path(tmp.name)
        try:
            tmp.write(generated)
            tmp.close()
            pending.chmod(0o644)
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify the generated file and the manuscript without writing",
    )
    try:
        update(ROOT, parser.parse_args().check)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
        parser.exit(1, f"paper receipts: {error}\n")


if __name__ == "__main__":
    main()
