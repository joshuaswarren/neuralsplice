# Why managed decode tops out near 1.1-1.4x on a 35B-A3B at consumer scale

A cost model fitted to committed receipts (`python3 tools/verify_cost_fit.py` reproduces every number
here). It explains the recorded RTX 5060 Ti and RTX 3090 speedups, and bounds what a better drafter can do
on those cards.

## The observation

For Qwen4-35B-A3B (top-8 of 256 experts) on the consumer cards we have receipts for, a managed
verify round's cost grows about linearly with the rows it verifies, normalized by that receipt's own
plain decode step:

    verify_ms / plain_step_ms  ~  0.54 + 0.46 * rows_per_round        (3 receipts, max residual 8.5%)

| receipt | plain step | rows/round | verify ms/round | ratio |
|---|---:|---:|---:|---:|
| 5060 Ti ngram-simple | 9.88 ms | 1.21 | 11.13 | 1.13 |
| 5060 Ti DFlash2 | 10.03 ms | 3.53 | 22.71 | 2.26 |
| 3090 DFlash2 K=2 | 8.61 ms | 2.98 | 15.05 | 1.75 |

Adding the draft-mtp run (PR #142; 10.74 ms, 1.82 rows, 14.18 ms, ratio 1.32) gives `0.50 + 0.47 * rows`:
the fit does not move. Each extra verified row costs about **half a plain step**; about half the cost
of one row is fixed.

## What it implies

Speedup = tokens_per_round / (verify_ratio + draft_cost_ratio). With a free drafter and 100% acceptance
at draft depth K (rows = K + 1) the ceiling is:

| K | 1 | 2 | 3 | 7 | infinity |
|---|---:|---:|---:|---:|---:|
| ceiling | 1.38x | 1.57x | 1.69x | 1.91x | 2.19x |

Real drafters sit far below 100% acceptance. At 80% per-position acceptance and K=3 the model gives about
1.2x; reaching 1.4x needs about 90% acceptance and a free drafter. Measured arms agree: ngram 1.06-1.16x,
3090 DFlash2 1.06x, 5060 Ti DFlash2 0.71x (1.75 tokens/round against a 2.26-step verify), draft-mtp
0.87x (0.31 accept_len at a 1.3-step verify plus drafting cost). So on these cards a better drafter alone
does not buy "multi-x" on this model; fewer rows or a cheaper row would.

## What is and is not established

- Established: the fit above, on the receipts named, normalized per receipt. The CUPTI breakdown
  (`receipts/2026-12-17-cupti-kernel-share-5060ti`, #141) shows quantized GEMV is 62-65% of GPU time on
  this model, consistent with a weight-traffic-bound round.
- Independent check: the line was fitted to serving rounds only; the isolated four-row microbenchmark
  (paper Table `verifycost`) was not in the fit and measures 2.35 plain steps against the line's 2.37.
- The cause is **not known**, and the simplest account (each extra row costs more weight bytes) is
  argued against by a same-card comparison: Strata's Compact build, with every routed expert on the
  same RTX 5060 Ti, pays 0.27 of a plain step per extra row (VERIFY window 1.77 plain steps at four rows)
  against 0.46 (2.35) for llama.cpp, while keeping more weights resident (10.11 vs 6.71 GiB). The builds
  differ in quantization and kernels together, so this compares engines, not factors.
- Not covered: GB10. Its DFlash2 verify rounds cost 1.5-2.05 plain steps at ~3.8 rows where this fit
  predicts ~2.3, so GB10 is a different regime (the script prints it separately); this model does not
  explain, and does not limit, its 1.34-1.65x receipts. The Qwen3-4B adaptive-depth 1.446x is a dense
  model and also outside it.
- Three or four points, one model, drafter and rows/round are confounded across receipts. Treat it as a
  planning model with a stated error, not a law.

## Reproduce

    python3 tools/verify_cost_fit.py

Missing receipts are skipped, so it runs on any branch.

## How many next-round drafts pay

FuseSpec ([arXiv:2612.37709](https://arxiv.org/abs/2612.37709)) drafts the next round during VERIFY, from up
to M guesses of where the proposal will be accepted. It picks M and the verify width by Eq. 9: expected
accepted tokens, plus the chance that a guess is right, minus a latency penalty per draft.

**On these cards, one.** A further draft adds at most one token to Eq. 9, and in one fused pass it costs its
own rows. At the fit above, a draft pays only below about 2 rows (1 / 0.47); the paper's 16-row draft costs
about 7.5 plain steps. `tools/verify_cost_fit.py` prints both. This extends the fit past the 3.5 rows it was
measured to. The paper's GB200 is the other regime: its extra rows are nearly free, with one request running.

**What the door does with it.** `layer-splice/native/splice-core/src/draft_budget.zig` is the paper's
O(rows x M) dynamic program and its online latency estimate. `--metacontroller adaptive --draft-budget` uses
it to choose the draft depth and whether to draft the next round while VERIFY runs, in place of fixed
acceptance thresholds. No NeuralSplice worker runs several next-round drafts, so the door's M is 0 or 1.

| | Paper | Door |
|---|---|---|
| Verified rows | free | each depth at its measured cost |
| A right guess | one token | the drafting time it saves, measured |
| Latency penalty | 0.5 tokens per ms, relearned per request | this request's best measured rate, kept across requests |
| Latency estimate | mean of the first four pairs of rounds, then a 1/8 moving average | median of the last five pairs |
| Second request live | not covered | no look-ahead, and its rounds teach nothing about latency |

The look-ahead needs a drafter on its own device. With `--shared-gpu`, or with a second request running or
waiting, the budget picks the depth that `adaptive` picks without it.

The flag is off by default and has no hardware receipt. In the simulation that ships as a test (8 cost shapes,
4 acceptance mixes) it runs from 1.8% slower to 17.5% faster than the thresholds, 5.1% faster on average.

The median is there for rounds that stall. A stalled round puts its whole stall into one pair; averaged in at
1/8, 250 ms moves the estimate by 30 ms and takes some 25 more pairs to fade, and the look-ahead choice is
wrong until then. In the same simulation with one round in 100 losing 250 ms, the budget is 3.7% faster than
the thresholds on average with the paper's average and 9.2% faster with the median; its worst case goes from
6.3% slower to 4.4% slower.

## Strata, same card (receipts/2026-12-17-strata-qwen4-compact-5060ti)

`strata-q4-lite --bench-window` on the Compact build, 100% of routed experts on the card, 20 windows each:

| window rows | 1 (plain) | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| ms | 10.02 | 11.88 | 14.76 | 17.78 | 19.71 | 22.64 | 28.87 |
| plain steps | 1.00 | 1.19 | 1.47 | 1.77 | 1.97 | 2.26 | 2.88 |

Line: 0.68 + 0.27 r (max residual 5.4%). Free-drafter ceilings 1.65x / 2.02x / 2.28x at K = 1 / 2 / 3.

Strata's own MTP speculation, 12 prompts (the llama.cpp ngram panel's), 192 tokens, each identical to
Strata's plain decode: K=1 **1.42x** (129.56 vs 91.25 tok/s, 1.77 tokens/round, first-draft acceptance
0.766), K=2 1.32x, K=3 1.15x. A round costs ~1.7-1.8 ms more than its window per drafted token, which
with falling later-step acceptance is why speedup falls with K. Limits: "identical" is against Strata's own
plain decode, not the llama.cpp reference; no NeuralSplice worker was involved (managed decode through a
Strata worker is not measured); pack files match the published SHA-256 sums.
