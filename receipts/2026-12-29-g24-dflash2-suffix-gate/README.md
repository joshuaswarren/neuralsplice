# G24 verdict: DFlash2 suffix drafting does not reach the local-decode bar

Written 2026-12-29 on `worker-j4`; extended 2027-01-01 on `worker-j3`. Both are
x86_64 LXC guests with **no GPU** (no `nvidia-smi`, no CUDA, no MLX, no local
model weights). Nothing here is a new benchmark run. This receipt records what
the gate says about every DFlash2 decode ABBA run the tree already holds, all
of them measured on local hardware.

## Goal as stated

> ABBA benchmark on local hardware shows >=2x effective tok/s gain with
> bootstrap CI lower bound above 1.9x, and quality parity with BF16 baseline
> (perplexity delta <5%).

## What this adds

`tools/g24_abba_gate.py` + `tools/test_g24_abba_gate.py` (16 tests). The
existing harness, `tools/dflash2_bench.py`, prints a **median per arm** and a
greedy token-id parity line. It has no bootstrap interval and no perplexity
comparison, so it cannot express this goal's two clauses, and its median-vs-
median number is unpaired: both medians are taken over the whole run, so
machine drift lands entirely on the difference. The gate forms the ratio
*inside each prompt* from the plain legs that bracket the spec legs (which is
what ABBA ordering buys), then bootstraps the per-prompt ratios — prompts are
the sampling unit, not tokens.

The gate refuses to pass on a partial result:

| check | floor | refuses |
|---|---|---|
| `point_ratio` | >= 2.0x | a gain under the stated bar |
| `ci_low` | > 1.9x | a point estimate whose interval straddles the bar |
| `perplexity` | -5% < delta < +5% | a loss, **and** a missing number, **and** an implausibly large "improvement" |

The last cell is deliberate. Suffix decoding emits the target's own argmax, so
it cannot lower perplexity; a large decrease is a mistyped baseline, a
different tokenizer, or a shorter context, and reading it as a pass would hide
the error. Exit code is 0 only when all three hold; an unscorable run exits 2
and never passes.

## Measured: the gate over every committed DFlash2 decode ABBA run

`score_local_runs.py` in this directory reads each receipt's committed rows,
pairs plain against DFlash2 inside each prompt and runs the gate. The table is
its output; `local-decode-verdicts.json` holds the numbers with each rows
file's sha256.

| Local hardware, target | Mean per-prompt ratio | 95% CI | Prompts | At >= 2x | Legs token-identical | Gate |
|---|---:|---|---:|---:|---|---|
| GB10 (dgx-spark), llama.cpp, Qwen4-35B-A3B UD-Q4_K_M, k=3 | 1.413x | [1.271, 1.569] | 12 | 0 | 132/132 | FAIL |
| GB10 (dgx-spark), managed, Swift-Qwen4-35B-A3B Q4_K_M, k=3 | 1.235x | [1.117, 1.372] | 12 | 0 | 132/132 | FAIL |
| GB10 (gb10-host), Qwen4-35B-A3B UD-Q4_K_M, k=4 | 1.004x | [0.928, 1.090] | 12 | 0 | 84/84 | FAIL |
| RTX 3090, Qwen4-35B-A3B IQ3_XXS, k=2, held-out panel | 1.076x | [1.005, 1.157] | 8 | 0 | 88/88 | FAIL |
| RTX 5060 Ti, Qwen4-35B-A3B IQ2X-mix, k=3 | 0.732x | [0.690, 0.783] | 11 | 0 | 132/132 | FAIL |
| GB10 (dgx-spark), PrismML, Qwen4-35B-A3B UD-Q4_K_M, k=3 | 0.913x | [0.866, 0.951] | 12 | 0 | 84/84 | FAIL |
| Intel Arc Pro B60 (Vulkan), Qwen4-35B-A3B IQ2X | 0.820x | [0.786, 0.855] | 11 | 0 | 9/12 prompts | FAIL |

Every run fails `point_ratio` and `ci_low`. The best one's **upper** bound,
1.569x, is under the 1.9x floor. Across 78 paired prompts the best single
prompt is 1.938x and none reaches 2x. The B60 verdict on its own is
`verdict-b60-vulkan-iq2x.txt` / `.json` (rows sha256
`c7c1ccc444f8b6c9b0211f0a7a6098a3ba99cfe353e9fb8131b78381e6faa657`); that arm
is also not lossless there (three prompts diverge from batched-vs-single-row
reduction order), a quality failure as well as a speed one. The earlier GB10
figure of ~1.68x (`receipts/2026-12-15-dflash2-qwen4-spark.md`) is not in the
table: its rows were never committed, it used another target quant, and its
own words are "~1.68x is a spec-decode number, not a lossless-verified one".

**No existing measurement meets the speed clause on decode.** The per-prompt
mean sits close to each receipt's own aggregate managed/plain tok/s (1.369x,
1.188x, 1.002x, 1.060x, 0.714x, 0.892x), so this is the same evidence the
receipts published, paired the way the goal asks.

The `perplexity` column fails in every row only because no decode receipt
carries a BF16 perplexity pair; with greedy verify the drafted tokens are the
target's own argmax, so that clause measures the target quant, not the
drafter. #625 scores it for its hosted-CPU targets: Qwen3-1.7B Q8_0 at 56.80
against its BF16 twin's 56.39 (+0.74%), LFM3-1.7B Q8_0 at 56.91 against 57.12
(-0.37%), both on `benchmarks/eval/heldout.txt`.

## Where the >= 2x in #625 comes from

#625 (`benchmarks/aba_sparse_spec.py`) passes at 3.19x [3.17, 3.21] on
Qwen3-1.7B and 2.85x [2.81, 2.87] on LFM3-1.7B, 16/16 token-identical each
(CI run 53186941060, a hosted 4-thread CPU). Its own report splits that
number. Per request, the stock arm evaluates 2304 prompt tokens (Qwen3; LFM3:
2816) and the splice arm 384 (LFM3: 768), the rest restored by the root lease;
that is where the ratio comes from. The **decode-only** ratio in the same
reports, the drafter's own contribution, is **0.949x** (Qwen3) and **0.900x**
(LFM3), with 1.06 and 1.11 tokens per verify round. Gemma4 on the previous
head measured the same way: 2.10x with decode at 0.920x. That is prefix reuse
on a hosted runner, not suffix drafting on local hardware, and the goal's
decode clause is untouched by it.

## What would close it as written

1. Run the ABBA panel on a GPU host with the target/drafter GGUFs
   (`tools/dflash2_bench.py` already emits `rows.jsonl` with `arm`, `name`,
   `tok_s`; the gate reads it unchanged, and `score_local_runs.py` shows how
   the abba.py panels map onto it).
2. Feed those rows plus a BF16 perplexity pair to
   `tools/g24_abba_gate.py --ppl-baseline P --ppl-candidate Q`.
3. Land a verdict JSON with exit code 0.

The table says step 1 will not clear 2.0x with the drafter as it stands on any
card measured. In the best run (GB10, 1.413x) a verify round spends 4.2 ms
drafting and 28.5 ms verifying to emit 2.40 tokens, against 18.9 ms per plain
token; on the 5060 Ti it spends 24.6 ms to emit 1.75, against 10.0 ms per
plain token (`managed_ms_per_round` in each `receipt.json`). Across the six
abba.py receipts the verify forward costs 1.5x to 2.3x one plain step while a
round returns 1.75 to 2.41 tokens, so the drafter's own contribution tops out
at 1.41x.
Reaching G24 as written needs a cheaper draft or verify path, or a much
higher acceptance, on local hardware; or the goal's bar restated to what #625
measures (per-request tok/s with the shared prefix restored, token-exact in
CI).

Reproduce:

```sh
python3 tools/test_g24_abba_gate.py                                   # 16 tests
python3 tools/g24_abba_gate.py --rows receipts/2026-12-18-b60-vulkan-iq2x-dflash2/abba/rows.jsonl
python3 receipts/2026-12-29-g24-dflash2-suffix-gate/score_local_runs.py  # the table above
```
