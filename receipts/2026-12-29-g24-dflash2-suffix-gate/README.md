# G24 verdict: DFlash2 suffix drafting does not reach the local-decode bar

Date 2026-12-29. Host: `worker-j4`, x86_64, **no GPU** (no `nvidia-smi`, no
CUDA, no MLX, no local model weights). Nothing here is a new benchmark run.
This receipt records what the gate says about the runs that already exist, and
what still has to be measured before G24 can be called done.

## Goal as stated

> ABBA benchmark on local hardware shows >=2x effective tok/s gain with
> bootstrap CI lower bound above 1.9x, and quality parity with BF16 baseline
> (perplexity delta <5%).

## What was added this turn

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

## Measured, from the existing DFlash2 ABBA run

`receipts/2026-12-18-b60-vulkan-iq2x-dflash2/abba/rows.jsonl`
(sha256 `c7c1ccc444f8b6c9b0211f0a7a6098a3ba99cfe353e9fb8131b78381e6faa657`),
Intel Arc Pro B60 Vulkan, Qwen4-35B-A3B IQ2X, strict ABBA
plain/spec/spec/plain, 11 timed prompts:

```
mean ratio 0.820x, 95% bootstrap CI [0.786, 0.855]
```

**Every one of the 11 prompts is below 1.0** (0.742x to 0.931x). The whole
interval sits under plain decode: on this card DFlash2 is an **18% slowdown**,
not a 2x gain. The gate verdict is `FAIL (point_ratio, ci_low, perplexity)` —
`verdict-b60-vulkan-iq2x.txt` / `.json`.

The run's own README already said so ("Speculation is **slower** than plain on
this card at both draft lengths, so it must stay opt-in here") and adds that
the speculative arm is **not lossless**: 9 of 12 prompts identical, three
diverging at a fixed token from batched-vs-single-row reduction order. That is
a quality-parity failure as well as a speed one.

Context from `receipts/2026-12-15-dflash2-qwen4-spark.md`: GB10/Spark reached
~1.68x mean (1.38-2.13x) *without* token-id parity — that receipt's own words
are "~1.68x is a spec-decode number, not a lossless-verified one". 1.68x is
below the 2.0x bar even before the CI clause, and it was measured with a
different target quant, so it does not transfer to the B60 row above.

## Why this turn could not close it

The goal needs a benchmark **on local hardware**. This host cannot produce one:
no GPU and no weights. I did not substitute a synthetic or CPU-toy run for it,
because a number from a different host is exactly what the goal's "on local
hardware" clause excludes, and reporting one as a pass would be the failure
this gate exists to prevent.

## What would close it

1. Run the ABBA panel on a host with a GPU and the target/drafter GGUFs
   (`tools/dflash2_bench.py` already emits `rows.jsonl` with `arm`, `name`,
   `tok_s` — the gate reads it unchanged).
2. Feed those rows plus a BF16 perplexity pair to
   `tools/g24_abba_gate.py --ppl-baseline P --ppl-candidate Q`.
3. Land a verdict JSON with exit code 0.

Current evidence says step 1 will not clear 2.0x on the B60 and is
parity-broken there; the Spark-class numbers top out near 1.68x. Reaching G24
as written needs either a backend where the verify step keeps the reduction
order of single-row decode (so acceptance is lossless), or the goal's bar
restated.
