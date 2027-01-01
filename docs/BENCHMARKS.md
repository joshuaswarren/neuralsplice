# NeuralSplice benchmarks and reproduction

Measurements below belong to the revision, hardware, prompts and controls in each linked receipt. Experimental results are not defaults or guarantees. Build commands run from the repository root.

## RTX 3090 Strata Q4Lite + DFlash2 managed decode (`303.79 tok/s` decode / `280.35 tok/s` pooled HTTP wall)

[Run configuration and raw token IDs](../receipts/2026-12-19-rtx3090-strata-e2e-managed/README.md) ·
[12 prompts](../receipts/2026-12-17-gb10-strata-mtp-panel/strata-prompts.txt)

Strata supplies DFlash2 and CUDA Graphs. The [standalone CLI](../receipts/2026-12-19-rtx3090-qwen4-300tps-r5/README.md)
reached 309.89 tok/s in a separate run, so the managed rate is about 2% lower.
The 2.20x comparison below is **against the no-draft worker**, not the CLI.
Both paths used the same managed Strata Q4Lite worker on one 24 GB RTX 3090.
The 8 GiB expert weights stayed on the GPU. A 20.27 GiB per-layer embedding
table stayed locked in host memory. The test excluded model load and warmup.

Matched interleaved ABBA (`S0` warmup discarded, then `A1, B1, B2, A2`) over all 12 prompts in `prompts12.txt` × 192 greedy tokens (`temperature: 0.0`, persistent HTTP/1.1 `/v1/completions`):

After the warmup, each pass ran all 12 prompts at temperature zero, 192 output
tokens per request, over persistent HTTP/1.1 `/v1/completions`. A ran with
`--no-draft`. B used DFlash2 with a window of eight, confidence 0.95 and
the adaptive controller off. Pass order: A1, B1, B2, A2.

| Clock | A: plain (tok/s) | B: draft (tok/s) | B/A |
|---|---:|---:|---:|
| Worker decode, 192 tokens per request | 138.27 | 303.79 | 2.197x |
| Same time, 191 tokens after prefill | 137.55 | 302.21 | 2.197x |
| Buffered HTTP, including prefill | 133.22 | 280.35 | 2.104x |

Divide total tokens by total seconds per arm. The 48 sequences include the
12 A1 references. Every later sequence matched its reference. A separate
12-request streaming run reached 272.08 tok/s over HTTP. All streams finished.
Its middle two first-token times were 66.87 and 68.47 ms (median 67.67 ms).
The saved summary uses the upper middle value.

From the repository root, check the recorded runs without loading weights:

```sh
python3 scripts/sync_paper_tables.py --check && python3 tools/check_engine_ratios.py
```

## Independent RTX 3090 retest at 240K context (`256.7 tok/s` warm code decode / `83.3x` same-worker prefix reuse)

An independent third-party retest ([full report](https://gist.github.com/wjarka/2b59912554fb0513dc6a6a2a01677413),
commit `3ed1dbe6`) launched `splice up Qwen4-35B-A3B-Compact.strata` with zero
serving flags and zero `STRATA_*`/`LS_*` variables across three
245,760-245,909-token histories in the default 262,144-token window. Single RTX
3090 24 GB, 20.3 GiB RAM-locked Q8 PLE, peak 22,906 MiB VRAM, 50 requests, 0 respawns.

| Workload (occupied 240K context) | Production MTP-3 | Plain Q4 control | Managed Q4 (`splice up`) |
|---|---:|---:|---:|
| Warm code follow-up decode (192 tok) | 175.8 tok/s | 112.5 tok/s | **256.7 tok/s** (2.28x plain, +46% prod) |
| Warm marker retrieval decode (60 tok) | 235.5 tok/s | 113.8 tok/s | **373.0 tok/s** (3.28x plain) |
| Median cached 240K code follow-up (HTTP wall) | 1.79 s | 2.09 s | **1.13 s** (-37% vs prod) |
| Complete warm 3-turn round (2 rounds) | 6.04-8.00 s | 4.95-4.97 s | **2.85-2.89 s** (2.1-2.8x faster) |
| Streaming 192-tok code TTFT / wall | 0.775 / 1.768 s | 0.388 / 2.095 s | **0.377 / 1.113 s** (-51% TTFT) |
| Cold 240K parser (HTTP wall) | **59.20 s** | 94.85 s | 93.80 s (1.58x slower) |

The managed-vs-plain column is a warm cached-vs-cached comparison: all three
arms served from their own warm session state, so the 1.13 s follow-up isolates
managed decode's gain over an already-cached production stack.

**Same-worker prefix reuse, not a cross-engine handoff.** The managed worker
keeps the conversation's KV resident between requests: its logs confirmed
`reused=245760` across follow-ups, cutting full-request code latency from
93.84 s forced-fresh to 1.13 s cached - an **83.3x** reuse speedup on the same
GPU with no KV on the wire. That mechanism is distinct from `xkv-bridge`'s
OECP-1 handoff, which moves live KV between different engines and hosts:
**7.16x** on the 64K CUDA `llama.cpp` to M1 Max Vulkan MLX transfer (47.48 s vs
339.90 s local prefill) and **33.1x** on the 16K-token hybrid to the same Mac
(6.77 s vs 223.95 s). See [xkv-bridge](../xkv-bridge/README.md).

**Parity:** exact raw-token-ID and UTF-8 byte parity passed 12/12 managed vs
plain (1,776 positions) and 18/18 cached vs fresh (2,664 positions).

**Scope and open gaps:** fixed-order workload test (not ABBA or repeated cold
trials). Production runs IQ4_XS weights rather than Compact Q4, so
cross-production raw-ID parity is not claimed. Cold 240K prefill trails
production (93.80 s vs 59.20 s). `.strata` managed decode covers greedy
(`temperature=0`) text; OpenAI tool calling, reasoning controls, local GPU
vision and non-zero temperature speculative rejection sampling are active
follow-ups.

## Held-out RTX 5090

[320 calls, full token streams and nine gate results](../layer-splice/receipts/2026-12-13-neural-reflex-5090-heldout.json).
Qwen3-14B Q4_K_M on one GPU, built against the pinned `llama.cpp` baseline
commit `fb8774a79f7138415cb6d48d5fc85c632bfcdc0f` (newer upstream `llama.cpp`
builds with later SM120/Blackwell kernels have higher plain-decode baselines,
so compare matched arms against the same `llama.cpp` revision). After the [invalid control](../layer-splice/receipts/2026-12-13-neural-reflex-5090-rejected-control.json)
we froze ten different prompts and kept the same domain and load mix.
Sixteen arms ran forward and backward, reversing prompts within each
block of six and four. Each process warmed up for eight tokens. Four
prompts ran under concurrent CUDA memory traffic. The numerator is
emitted tokens, the denominator total `/v1/completions` wall time.
Native IDs came from untimed `/completion` replays with identical text.

| Tokens/s | Plain | Native draft | Native lookup 3/3 | Native lookup 8/8 | Best fixed model draft | Online + model | Online history | Frozen SPLM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Two copy tasks | 128.47 | 187.29 | 300.30 | 331.58 | 196.41 (K7) | 287.46 | 316.77 | 137.04 |
| Eight others | 135.82 | 127.32 | 139.61 | 134.08 | 147.27 (K3) | 141.91 | 146.77 | 131.90 |
| All | 134.29 | 136.03 | 156.34 | 152.21 | 149.46 (K1) | 157.90 | **164.42** | 132.89 |

**Only online history cleared promotion**, for the full mix. Its aggregate
rate beat plain by 22.44%, the fastest fixed K by 10.01% and the fastest
direct control by 5.17%. Forward and reverse rates were 164.98 and 163.87.
History and K=0 each beat plain in 20/20 calls; on prose the rates were
152.41 and 151.89 vs plain 147.77. K=0 averaged 139.18 overall. With a
model drafter, online still lost on prose (128.34) and two other prompts.
Two calls per prompt are not a guarantee for future traffic.

The winning `lookup` arm ran `splice serve` over a pinned `splice-door`
with the Blackwell patch enabled (now the default), `--splice-only --metacontroller online --meta-max-k 3`
and the target isolated from draft discovery. The CPU controller tries up
to three tokens from a previous three-token suffix match, otherwise zero,
subject to safety vetoes. It is not a trained predictor or a learned
bandit win. Its cumulative mean decision time was 0.3–0.5 µs as reported
by the controller, excluding the suffix search. The separate `online`
and `splm` arms had a Qwen3-0.6B draft. Both native lookup settings used
`--spec-type ngram-simple` and one minimum hit; both accepted proposals
on both timed copy tasks in each order.

The gate checked 19 file hashes and all 260 plain and NeuralSplice
responses. Each of the 12 NeuralSplice arms matched 2,560/2,560 IDs.
Native draft-simple matched 1,894, native lookup 3/3 matched 2,420
and 8/8 matched 2,468. Their times still counted. The comparator was
the fastest of all four direct controls and the fastest single K=0…8.
We withheld promotion unless every prompt also met the paired plain floor.
`promoted: true` records a binary copy in disposable benchmark storage,
not a change to serving defaults. Recompute the verdict with
`python3 -m pytest -q layer-splice/tests/unit/test_heldout.py`.

## Measured limits

[Qwen3-14B Q4_K_M on one RTX 5060 Ti](../layer-splice/receipts/2026-12-13-public-cuda-14b.json):
three prompts, two passes in reverse order, 128 greedy tokens each. Rates
are total tokens divided by warm HTTP wall time, including prompt processing.
NeuralSplice arms used `splice serve ROUTE.json` over a pinned `splice-door` GPU
pair. Native controls ran directly. Neither cold start nor automatic route
selection is timed.

| Arm | Code | Prose | Reasoning | Combined |
|---|---:|---:|---:|---:|
| Plain llama-server | 43.27 | 43.10 | 43.09 | 43.15 |
| Native draft-simple | 73.92 | 50.50* | 59.32 | 59.78* |
| Fixed K=1 | 64.99 | 56.29 | 59.24 | 59.96 |
| Fixed K=2 | 76.03 | 63.61 | 71.16 | 69.89 |
| Fixed K=3 | 82.85 | 62.04 | 68.60 | 70.15 |
| Fixed K=4 | 56.29 | 38.15 | 46.80 | 45.91 |
| Neural Reflex: online bandit | 76.31 | 61.25 | 69.19 | 68.36 |
| Neural Reflex: learned SPLM | 77.31 | 57.38 | 64.61 | 65.45 |

\* Native draft-simple diverged at prose index 106 twice. All six NeuralSplice
arms matched 768/768 reference IDs each. Control IDs came from untimed
replays checked against the timed text. All draft arms used the same 0.6B
GGUF with one padding label aligned and all 311 tensors unchanged.
Neural Reflex ran the policies separately with adaptive K capped at 3.
Both improved on [the earlier run](../layer-splice/receipts/2026-12-13-cuda-14b.json)
by avoiding competing draft work during verification and returning only
the two leading scores and IDs when safe. K=2 led prose and reasoning;
K=3 led code. This small trial does not establish a universal policy win.

[Six-domain mixed-load test](../layer-splice/receipts/2026-12-13-neural-reflex-mixed.json):
with concurrent CUDA traffic on two prompts and reversed run order, fixed
K=3 won the original test (68.64 vs 61.25 tok/s online) and the rerun
with bounded draft tails (**66.63 vs 62.69**). In the rerun, plain decoding
reached 35.57 and native draft-simple reached 62.49 tok/s. Each NeuralSplice
arm matched 1,536/1,536 IDs. Native drafting diverged on math and prose
in both orders. K=2 led on prose and loaded math; K=3 led on the other four.
Picking the best fixed depth per prompt in hindsight yields 67.39 tok/s.
These measurements predate the acceptance-triggered retry.

[With the retry enabled](../layer-splice/receipts/2026-12-13-neural-reflex-recovery.json),
Neural Reflex closed 93% of the forward/reverse JSON time gap (609 to 42 ms).
Across the same six prompts it reached **66.26 tok/s**, 1.861× plain
(35.61) and 5.76% faster than native draft-simple (62.65). Neural Reflex
matched 1,536/1,536 IDs; native draft-simple matched 1,058. Fixed K=3
was faster at 68.97 tok/s. Adding inventory JSON and
Polish verse under load brought the eight-prompt rates to 55.71 online,
59.17 fixed K=3 and 57.05 native draft-simple. Each NeuralSplice arm
matched 2,048/2,048 reference tokens; native draft-simple matched 1,360.
The retry helped this ordering problem, not enough to beat fixed K=3.

[A separate paired check](../layer-splice/receipts/2026-12-13-verify-fallback.json)
counted **executed** depth. Under load, Neural Reflex used K=0 for 98 and
99 of 119 rounds on the verse prompt. Single-row verification with the
margin took 38.13 ms/step there versus 39.50 for plain scalar decoding
in a worker-only test. Across all eight prompts over HTTP the two policies
were close: online trailed fixed K=3 by 0.41% (57.73 vs 57.97 tok/s),
both exact.

[Prompt lookup and bounded retries](../layer-splice/receipts/2026-12-13-neural-reflex-lookup.json):
Neural Reflex can propose tokens from the prompt instead of running the
drafter. The target still checks every token. On a manifest edit and
contract extraction this reached **90.10 vs 73.94 tok/s** for fixed K=3.
On the original eight requests, online lost **57.56 vs 59.84**. Across
all ten in both orders the gate **refused**: 62.04 online vs 62.21 for
the best fixed depth (K=3, sweeping 0–8). Plain reached 34.01, native
draft-simple 60.66. Every NeuralSplice arm matched 2,560/2,560 reference
IDs; native drafting matched 1,872. This compares policies, not depth
alone. An earlier attempt hit a CUDA illegal memory access on static
K=5. All legs were rerun. The fault surfaced on a full-logit read after
the CUDA scheduler rebuilt its buffers, not necessarily in the kernel
that caused it. The old worker repeatedly rebuilt that scheduler between
VERIFY and prefill; the live regression reproduced this churn, **not**
the original Xid 31. The worker now keeps the sampler bound across resets.

[CUDA reset stress](../layer-splice/receipts/2026-12-13-cuda-reset-stress.json):
on an RTX 5060 Ti, fixed K=4, 5 and 6 matched all **15,360** native
reference tokens over 120 public requests on Qwen3 4B and 14B Q4_K_M,
with no CUDA errors or kernel Xids. Each target reserved its scheduler
twice, at startup and first sampler attachment. The 14B file differs
from the original run. An earlier auxiliary 4B sweep stopped on a
tokenizer bind failure; the launcher now checks bindability rather than
assuming a refused connection means a free port.

[Four-round startup window](../layer-splice/receipts/2026-12-13-neural-reflex-window.json):
the same ten prompts, 12 policies and two orders passed the speed and parity
gate. Neural Reflex reached **62.09 tok/s**, 0.97% above the best fixed
depth (K=3, 61.50) and ahead in both orders. Plain reached 34.00 and
native draft-simple 60.34. Each NeuralSplice arm matched 2,560/2,560 IDs;
native drafting matched 1,872. Prompt lookup mattered: online won the two
copy tasks (90.11 vs 73.37) but lost the original eight (57.61 vs 59.10).
The forward Python request still trailed K=3 by 360 ms. Across runs,
online saved 32 ms while K=3 took 479 ms longer. This narrow win does not
establish that the startup change caused it.

[Draft catch-up and confidence pricing](../layer-splice/receipts/2026-12-13-neural-reflex-pricing.json):
with a different 14B GGUF and the initial always-on confidence scan,
Neural Reflex beat the best fixed depth
on the two copy tasks (82.24 vs 72.88 tok/s), but not on the other eight
(55.97 vs 56.67; SPLM 52.82). All eleven NeuralSplice policies matched
2,560/2,560 plain greedy IDs each; native draft-simple matched 2,398.
The timer cut off four reverse plain requests. These are paired policy
comparisons against the first plain token stream, not a promotion pass.

The closed-loop follow-up in the same receipt **failed** at request 239:
GPU Xid 32 on the target during reverse fixed K=1, followed by an HTTP
timeout. No new scheduler reserve appeared after the previous request;
the cause is unresolved. In completed pairs, online beat K=3 on copy
(83.40 vs 72.93 tok/s) but lost on non-copy (56.15 vs 56.87; SPLM 53.10).
All 26,624 observed NeuralSplice IDs matched. Reverse K=1 was incomplete
and reverse K=0 and plain never ran. Neither run qualifies for promotion.

[First complete RTX 5090 run](../layer-splice/receipts/2026-12-13-neural-reflex-5090-pricing.json):
charging only full-depth batches for their descendants brought Neural Reflex
to 247.49 vs 166.63 tok/s on copy (best fixed K=7). **Non-copy still lost**:
136.29 vs 136.69 (K=3). On six of eight reverse non-copy prompts the
controller stayed at K=0 for all 127 steps. With no draft proposals, it
could not learn that acceptance had changed.

[Repricing on fresh text](../layer-splice/receipts/2026-12-13-neural-reflex-5090-reprice.json)
restored proposals, but not a win: 129.33 tok/s on non-copy vs 130.70
for K=3 and 131.43 plain. Both complete runs retained every reverse control.
We used their outputs to investigate proposal confidence, so these ten
prompts are a development benchmark, not an independent generalization test.

[Single-pass proposal scan, variable VERIFY widths](../layer-splice/receipts/2026-12-13-neural-reflex-5090-variable.json):
both fixed and adaptive drafts used the faster x86 scan. Fixed K=3
reached 143.00 tok/s on non-copy; online fell to 128.06. Saving draft
passes did not pay for changing the target batch shape.

[Stable physical VERIFY width](../layer-splice/receipts/2026-12-13-neural-reflex-5090-stable.json)
kept the calibrated CUDA batch shape while discarding unused KV rows.
Neural Reflex measured 243.07 vs 190.01 tok/s on copy, but 141.26 vs
147.55 on non-copy. The pooled +0.19% does not clear both gates.

[Pricing by accepted rows, RTX 5090](../layer-splice/receipts/2026-12-13-neural-reflex-5090-yield.json):
Neural Reflex keeps a full batch when the verification passes it saves
pay for the draft chain. All 26 legs completed, including reverse plain.
Rates are output tokens divided by total HTTP wall seconds, not mean request rates.

| Workload | Plain | Native draft-simple | Best fixed | Neural Reflex online | Frozen SPLM |
|---|---:|---:|---:|---:|---:|
| Copy | 121.91 | 180.32 | 199.70 (K=7) | 274.10 | 150.51 |
| Non-copy | 128.88 | 126.74 | 151.69 (K=3) | 149.26 | 127.52 |
| Combined | 127.42 | 134.74 | 153.45 (K=3) | 164.22 | 131.54 |

**Not promoted.** Online beat every fixed depth combined (+7.02%) and
on copy (+37.25%), but lost on non-copy in both orders (−1.60% pooled
across those orders). Frozen SPLM cleared none of the three gates.
All eleven NeuralSplice arms matched 2,560/2,560 greedy IDs each;
native draft-simple matched 1,982 positions but only 1,870 prefix tokens
(8/20 calls diverged). Forward to reverse, online fell from 170.60 to
158.29 tok/s (−7.21%), K3 from 160.03 to 147.39 (−7.89%). No native
ngram-simple control ran in this experiment. This does not resolve the earlier
RTX 5060 Ti device error.

[Rejected RTX 5090 control](../layer-splice/receipts/2026-12-13-neural-reflex-5090-rejected-control.json):
the x86 worker skipped noncontending logits in groups of 16 and the CUDA
worker no longer requested unused prompt logits for whole-model greedy
prefill. Across ten new prompts K=0 reached 130.78 tok/s vs plain 126.20;
on prose it reached 148.27 vs 146.44. This is not a paired estimate of
the code change. Online reached 154.61 overall but only 129.83 on prose,
and lost to plain on four prompts. **No gate ran.** The native lookup
control generated zero proposals in both orders: this llama.cpp revision
requires at least N continuation tokens but returns at most M, so N=8,
M=3 can never draft. All 280 calls are retained, not pooled with later runs.

[Single Apple M2 Max, Linux CPU only](../layer-splice/receipts/2026-12-13-m2-cpu-lookup.json):
Qwen3-1.7B Q4_K_M, eight performance cores, same CPU libraries, no GPU
backend. Four prompts from the rejected-control run, forward then reverse,
128 tokens per call. With no second model, Neural Reflex tried a local
continuation only when the last three tokens had occurred before. Through
`splice serve` the configuration edit took 4.95 and 5.53 s vs plain
llama-server's 5.55 and 5.89 s (**24.44 vs 22.37 tok/s**). Native
`ngram-simple` with N=M=3 was faster on that edit (34.70 tok/s).
Across all four prompts the online route **lost** to plain, 24.51 vs
25.94 tok/s. K=0 reached 24.35. Both NeuralSplice arms matched all
1,024 reference IDs; native lookup reached 27.53 but matched only 832,
diverging on Python and JSON in both orders.

[Two hosts, one Qwen3-32B Q4_K_M file](../xkv-bridge/receipts/2026-12-13-public-32b-vulkan.json):
for a 4,455-token transcription prompt, CUDA prefill and Apple M2 Max
Vulkan decode over Q8_0 XKV took **29.51 s** via `splice serve`. Both
128-token replies matched both standalone hosts. This beat Apple alone
(89.89 s) but lost to GB10 CUDA alone (18.50 s). With 11.27 s of measured
non-decode time, the 127 remaining steps would need to average less than
56.94 ms each to beat CUDA. They averaged 143.64 ms. Both fixed cost and
decode cost were higher than CUDA's; extrapolating these rates gives no
positive output-length crossover. This is one workload, not a routing rule.

[Bulk KV reads on an M1 Max CPU](../xkv-bridge/receipts/2026-12-13-apple-cpu-import.json)
cut import time from 1,246 to 174 ms (7.17×). With decode, the receiver
went from 16.44 to 15.16 s. This excludes source prefill and transfer.

[GB10 CUDA → RX 9070 Vulkan, Qwen3-14B](../xkv-bridge/receipts/2026-12-13-public-14b-radv.json):
all six 512-token transcriptions matched for an 8,255-token input.
`splice serve` averaged **36.71 s**, versus **31.66 s** on CUDA and **29.44 s**
on Radeon. CUDA prefill saved under a second versus local Radeon prefill.
Transferring 718.6 MB over 2.5 GbE alone requires at least 2.30 s before
protocol overhead; Vulkan state import added another 4.27 s. At these
rates the split cannot beat Radeon by increasing output length: both
use the same decoder.

[sandrune v0.4.0 on Bonsai-27B Q1_0, M1 Max against M4 Max](../receipts/2026-12-17-sandrune-040-bonsai-maxchips/README.md)
compares sandrune's Vulkan kernels on against off inside one binary
(`sandrune bench --compare-stock`), not against upstream llama.cpp. With
the kernels on, decode rose from **33.41 to 47.65 tok/s** across the two
machines: 1.426× for 1.365× the memory bandwidth at the same 32 GPU cores.
The kernels-off arm rose 3.365×, from 9.94 to 33.45 tok/s, more than the
bandwidth ratio explains. sandrune's own gain is therefore **3.36× on the
M1 Max and 1.43× on the M4 Max**: most of it is recovering how slowly the
generic kernels run on the older chip. On this model and quant, decode
follows bandwidth rather than core count. One 1.58-bit ternary model was
measured, which is the lightest-weights case; a 4-bit model was not.

The [two-host Qwen3-4B trial](../xkv-bridge/receipts/2026-12-13-5060ti-m2-q8.json)
compared local MLX with CUDA prefill and Q8_0 KV transfer over 2.5 GbE.
At 16,382 input tokens, the first token reached the decode engine 11.62×
sooner and the full HTTP response was 4.83× faster. This measures warm
`/v1/decode`, not streaming TTFT or a comparison with CUDA alone.
At 4,094 tokens both remote runs diverged at token index 61; neither counts
as a win.
A [same-host replay test](../xkv-bridge/receipts/2026-12-13-mlx-q8-replay.json)
reproduced that divergence: a local tie became a 0.125-logit lead for a
different token. The MLX service now restarts locally on ambiguous Q8_0
results. Both retries matched all 128 tokens, but took about 46 seconds
each versus 27 seconds locally. This guard is not a general parity proof.

The RTX 5090 post-calibration result
at `ae18817` found the monolith fastest on Qwen3-8B (84.3 tok/s).
It did not test direct handoff. The model verification matrix compares
split and uncut LSP1 workers, not throughput against a native server.

[Matched public-API trials](../layer-splice/receipts/2026-12-13-public-abba.json)
include full token IDs, negative controls and wall times. These are **not**
a zero-regret or composition speedup result:

- One RTX 5060 Ti, Qwen3-4B Q4: auto selected plain llama-server twice.
  Steady-state rates were 111.47 tok/s via auto vs 111.60 native. Every
  NeuralSplice arm matched 128/128 greedy IDs after switching CUDA verification to
  single rows. Forced speculation was slower. Native draft-simple diverged.
- Qwen3-0.6B, same-host CUDA F16 prefill → M1 Max MLX BF16 decode:
  128/128 IDs matched, 26.62 tok/s vs local MLX 27.43 and native CUDA 183.31.
  Q4 prefill diverged from local MLX at index 27.
- Two machines, same prompt and weights: x86 CPU prefill → M1 Max MLX
  over SSH matched all 128 IDs but delivered 12.68 tok/s vs 27.82 local MLX.
- Real H13 ANE sidecar: 128/128 and 192/192 IDs matched the same CPU door
  without a sidecar. The longer run recorded two veto decisions. These
  tests measured actuation and parity, not prediction accuracy.
- The paper's [experimental ANE prototype](../layer-splice/receipts/tier2-ane-prototype-verify.json)
  took 385.7 µs median over 300 runs and matched CPU decisions on 120 simulated
  and replayed windows. This is isolated inference, not a serving speedup.
- A [separate 64-step replay](../layer-splice/receipts/2026-12-13-conductor-v2.json)
  ran **2.63× faster** on the M1 Max ANE than the fastest tested CPU
  configuration (326.50 vs 859.24 µs median, 2,681 paired windows).
  This compares the same model, not the smaller CPU-only alternative.
  The replay uses an augmented motif-continuation proxy and evaluation-informed
  features, not a held-out production workload.
  Two repetition alerts led the watchdog by two and three emitted tokens.
  In a [separate H13 comparison](../layer-splice/receipts/2026-12-13-conductor-controls.json)
  Neural Conductor caught 5/7 events early versus 2/7 for a period rule,
  with no false alarms on 39 clean captures. The additional catches
  were **draft-acceptance collapses**, not repetitions. On 16 new
  n-gram requests it tied the period rule (2/7) and lost to a combined
  period and rejection rule (3/7). This is replay, not a generation speedup.
- The [earlier 16-step Neural Conductor](../layer-splice/receipts/2026-12-13-conductor-replay.json)
  took 244 µs median on H13 versus 24 µs on CPU. Its three early alerts
  led by 1, 4 and 37 emitted tokens in replay. This is not a demonstration
  of preventing unwanted repetition.
- [Separate Neural Conductor research model](../layer-splice/receipts/2026-12-13-neural-conductor-temporal.json):
  a 64-step window took **235 µs** median on the M1 ANE vs **742 µs**
  on the fastest tested OpenBLAS CPU configuration, including feature
  construction and readout. The controller held no GPU descriptors;
  other GPU activity was present. It warned early on only 3 of 6 real
  events and raised false alarms on 4 of 16 clean traces. Requiring
  three consecutive hits reduced those counts to 2 and 3. This is a
  replay result, not the shipped sidecar or a generation speedup.

## Lanes

Each top-level directory with a `pyproject.toml` is an independent package
(a "lane"); lanes share wire formats and typed protocols, never imports
(`tools/boundaries.py` enforces this).

- **`composer/`** — the `splice` CLI and the live-probed, parity-gated
  planner/router: hardware and link micro-probers, an analytical crossover
  planner and a parity ledger. `splice up` discovers local engines and runs
  `splice-engine-door` for OpenAI requests by served model ID. `splice serve`
  starts the same Zig binary from a saved route. Split planning is separate.
- **`layer-splice/`** — per-layer heterogeneous engine swapping over a
  zero-copy shared-memory activation mailbox: the frozen C99 `lsp1`
  single-producer/single-consumer channel (`native/lsp1.{h,c}`, `ABI.md`),
  the `layersplice` Python harness (adapters, auto-router, Viterbi DP
  planner `layersplice_plan`), per-engine worker shims under `native/`, and
  `splice-door` — the single-model supervisor. Eligible runs compare
  matched greedy probes with local native servers, including GGUF
  n-gram and available model-draft controls. [Admission and fallback](metacontroller-formats.md#native-serving-floor-splice-door-serve)
  are workload-specific, not a guarantee of lower latency. Direct exec
  replaces the supervisor; use `--splice-only` for NeuralSplice stats and control.
- **`layer-splice/native/splice-core/`** — the Zig door: a small OpenAI
  HTTP server (`zig build` → `zig-out/bin/splice-core`) that fronts LSP1
  workers, plus Neural Reflex (`splm-dump` and the SPLM steering
  hooks).
  Optional [Neural Conductor steering](../layer-splice/tier2-ane/README.md) can veto
  speculation. On [34 captured generations](../layer-splice/receipts/2026-12-13-conductor-v2.json),
  the shipped model warned before three draft-acceptance collapses and
  two of four repetitions, with no alarms on 27 event-free requests.
  Separately, it caught 24/24 **simulated** events early.
- **`xkv-bridge/`** — cross-engine KV-cache wire format and translators:
  a canonical KV descriptor plus layout/RoPE/quant translation so a fast
  CUDA/Vulkan prefill can stream KV pages to an Apple-Silicon decode engine
  over 10GbE/100GbE.
- **`spec-fabric/`** — cross-engine asymmetric speculative decoding: a
  `<64 KB/step` token + logprob wire protocol with zero KV coupling and a
  bounded TLC model of rollback (`formal/SpecFabricRollback.tla`).
- **`formal/`** — TLA+ specifications and [Lean 4 proofs](../formal/lean/).
- **`tools/`** — lane-boundary checker and the two-host end-to-end verifier.
- **`receipts/`** — measured results, one JSON per run.

## Install

The `neuralsplice` distribution lives in `composer/`. Install it from this
checkout in a fresh environment, not alongside the former `hc-composer`
distribution. Both install `splice`.

Python 3.11+, a C toolchain (`cc`/`make`) for the mailbox library, and Zig
0.17.1 for splice-core (the CI pin). Set `SPLICE_STRICT_BENCH=1` on an idle
host to enforce the ReleaseFast Neural Reflex latency budgets:

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -e ./composer -e './layer-splice[test]' -e ./xkv-bridge -e ./spec-fabric
# `splice up` builds just the native front door if it isn't on PATH.
make -C layer-splice/native            # liblsp1.{a,so}, lsp1_echo
# For llama.cpp serving, point to a layer-splice patched checkout and its build:
make -C layer-splice/native ls-worker-llamacpp ls-tokenizer \
    LLAMA_SRC=/path/to/llama.cpp LLAMA_BUILD=/path/to/llama.cpp/build-ls
(cd layer-splice/native/splice-core && zig build)   # zig-out/bin/splice-core
```

Console scripts (unique per lane — nothing clobbers):

| script | lane | purpose |
|---|---|---|
| `splice` (alias `neuralsplice`) | composer | discover, plan, parity-gate and serve the front door |
| `hc-composer` | composer | legacy alias for `splice` |
| `splice-door` | layer-splice | zero-flag LSP1 door supervisor for one model |
| `layersplice_plan` | layer-splice | SHM bench → DP solve → plan.json |

Worker binaries and engine interpreters are discovered, not hardcoded:
`native/ls-worker-*` build outputs are preferred, then `PATH`, and
`LS_<ENGINE>_BIN` / `LS_<ENGINE>_PY` / `LS_<ENGINE>_WORKER` override per
host. `splice-core` itself resolves via `SPLICE_CORE_BIN`, then `PATH`,
then the in-repo `zig-out` build.

## DFlash2 draft on Qwen4-35B-A3B

[DFlash2 first numbers on DGX Spark GB10](../receipts/2026-12-15-dflash2-qwen4-spark.md):
llama.cpp's native `--spec-type draft-dflash2` with the foobarbif Q8_0
drafter measured a median 83.47 tok/s on Swift Qwen4-35B-A3B Q4_K_M vs the
64.50 tok/s frozen5q4 natorig reference, not a paired arm (1.29x), and the
31.39 tok/s door specsplit path (~2.7x). A second paired run on the
8-prompt mixed panel (gufo Q4_K_M drafter) measured ~1.68x mean but is NOT
token-identical on stock GB10 (content identical 5/8, reasoning diverges);
the gated splice_q4 path is the exactness route. Harness:
`tools/dflash2_bench.py`.

[The same drafter inside the worker, exact](../receipts/2026-12-15-gb10-dflash2-managed-decode/README.md):
`ls-worker-llamacpp --draft-spec draft-dflash2` behind `splice-core drive
--managed-decode`, no `LS_*` flag. On an unseen 12-prompt panel (coding,
reasoning, editing, prose; 192 tokens), run twice, all 264 prompt-legs
returned stock llama-server's token IDs. On a GPU shared with an uncontrolled
co-tenant, managed decode ran 75.98 tok/s against 63.95 plain in the same
ABBA (1.188x; 67.36 stock, 1.128x) and, under heavier load, 64.33 against
59.42 (1.083x; 67.99 stock, 0.946x). Taking each prompt's fastest leg per
arm: 1.212x and 1.138x. Reasoning gains most (1.388x, 1.314x); one prose
prompt is slower with the drafter in both runs. On the held-out set of the
lookup receipt, 1.304x (Swift) and 1.298x (cos401), where history lookup
measured 0.996x.

## DSpark drafters on hybrid targets, CPU

[Acceptance and token parity on two 1B hybrids](../receipts/2026-12-26-dspark-hybrid-cpu/README.md):
the managed worker runs the drafter on its whole trained block and offers the
first 7 tokens. That gave 4.48 tokens per round on LFM2.5-1.2B (block 9) and
3.13 on MiniCPM-V-4.7-1B (block 15). A drafter cut to 7 slots gave 4.35 and
2.66. More tokens per round can still be slower, so `splice up` measures 2, 4
and 7. All 144 drafted answers had the token IDs of plain decode. llama-server
verifies a draft in one pass and changed 6 to 12 of 24 answers from a draft
limit of 4 up. No drafted arm was faster than plain decode on this 4-thread
CPU, and there is no GPU measurement yet. Harness: `tools/dspark_bench.py`.

## Sparse KV reuse + DFlash2 in one decode path, CPU (G24)

`python -m benchmarks.aba_sparse_spec` compares stock stateless llama-server
(A) with a NeuralSplice door that restores a partial session root lease and
uses DFlash2 for managed suffix decoding (B). The `sparse-spec-bench` workflow
reports effective tok/s for both arms (prompt plus generated tokens per request
second, including reused tokens), paired B/A speedup and decode-only ratio.
The gate requires raw token parity, proof of restoration and drafting, at
least 2x effective speedup and a bootstrap 95% lower bound above 1.8x.

A quality parity gate sits next to token parity: `llama-perplexity` from the
stock tree scores `benchmarks/eval/heldout.txt` (frozen from two docs the speed
corpus never prompts) with the family's BF16 reference GGUF and with the
target, four chunks of 512 tokens each, and the target must keep at least 95%
of the reference's perplexity (`min(1, ppl_reference / ppl_target)`). The door
returns no logits, so this is the perplexity of the model the path serves,
which is the path's own while the path is token-exact. The harness reads both
GGUF headers for the models' architecture and precision (the type most of a
model's tensors have, the loader's rule; the tool prints no loader metadata on
a hosted run): the reference must be F32/F16/BF16 and the target's
architecture, and the eval set must share no 40-character line with
`docs/BENCHMARKS.md`. A missing or cut log, a reference that is not a GGUF, or
a quantized reference refuses the run before any request. `--no-require-speed`
does not waive it. The report's `quality` block carries both models' tensor
types, both perplexities with the seconds per pass, the eval set's sha256 and
the overlap check; a manual `workflow_dispatch` run can raise the bar
(`min_quality`) to watch the gate fail on a real measurement.

CI re-evaluates 128 shared tokens on Qwen3 and Gemma4, and 512 on LFM3,
plus 256 private tokens in each case. Three pins make a restored lease
bit-identical to a continuous pass:

- `--samplers temperature` on stock: some GGUFs ship `general.sampling.*`
  metadata that llama-server folds into its sampler chain — LFM3 carries
  `penalty_repeat = 1.1` — while the worker is a raw-argmax engine, and an
  ABBA between a penalized engine and an unpenalized one flips greedy tokens
  wherever a high-logit token repeats inside the penalty window (LFM3's
  second greedy token: 5974 raw, 3121 penalized).
- The CPU comparison flags force the worker's SWA cache to the compact layout
  a stock llama-server runs (the llama.cpp library default is a full-size
  one): llama.cpp pads every attention read to 256 cells from the cells in
  use, so a full-size worker cache and a trimmed stock cache reduce over
  different lengths and the noise flips greedy tokens (the worker's own seed
  request diverged at generated index 1, no restore involved).
- `LS_SNAP_ON_DEVICE=0` and `LS_STATE_KEEP_MASKED=1` on the worker: the
  hybrid state save keeps SWA-masked cells (`llama-kv-cache.cpp` in
  `llama-ls-partial.patch`) so a restored seq carries the same used-cell
  presence a continuous prefill has — a save that drops them restores a cache
  whose padded KV length differs from the live one at every position. The
  patched state image also carries the saved cell ranges and stream heads
  (`LLAMA_STATE_SEQ_VERSION` 5): a restore replays them, so the restored seq
  sits at the same physical cells in the same order the live seq held —
  without that, `find_slot` places cells by the ring's history, the padded
  attention reductions round differently from a continuous prefill at the
  same positions, and greedy tokens flip at near-ties (a 2564-row lfm3
  snapshot/continuation probe went 16/64 to 64/64 greedy-exact when the
  layout replay landed; local e2e at the CI geometry then held 4/4 requests
  exact, including the request that had flipped at generated index 1). Host
  snapshots skip the patched device staging, which aborts on a compact
  member. LFM3 leases at a recurrent prefill boundary and additionally runs
  `--flash-attn off` on stock and `--cpu-no-fa` on the worker, so the
  unfused attention reduction is identical too.

The gate also names the reference's graph before any tensor is scored: the
target's attention layout (which blocks carry their own K/V) must be the
reference's. Every published gemma-4-E2B-it BF16 GGUF materializes per-block
K/V for the 20 blocks the real graph shares (`num_kv_shared_layers`), so the
workflow converts Google's own safetensors with the pinned tree instead.

The stock arm also serves plain greedy (`--samplers temperature`): some GGUFs
ship `general.sampling.*` metadata that llama-server folds into its sampler
chain — LFM3 carries `penalty_repeat = 1.1` — while the worker is a raw-argmax
engine, and an ABBA between a penalized engine and an unpenalized one flips
greedy tokens wherever a high-logit token repeats inside the penalty window.

[The earlier full-prefix control](../receipts/2026-12-29-g24-sparse-spec-cpu/README.md)
on a 4-thread hosted CPU passed
the whole gate on two of three families: Qwen3-1.7B 4.12x and gemma-4-E2B-it
2.90x, 16/16 token IDs equal to the stateless pass and to the stock server's
own prompt cache, drafts accepted 64% and 44%. The speed is the prefill not
redone; decode-only ran at 0.92x to 0.95x with the drafter on the same cores.
LFM3-1.7B failed with and without the drafter: the worker ran a full-size SWA
cache against stock's compact one (`lease-only` 0/16), and stock's own cache
also differed from its stateless pass (8/16). A 3-row VERIFY pass changed one
gemma4 answer at the CPU start width, so the run sets `LS_VERIFY_LIMIT=1`.

## Concurrent agent slots at a cool thermal state

The door admits several chats at once (`ChatAdmissionGate.max_inflight`, 4 by
default), and it halves that ceiling while the OS reports thermal throttling
(#582, #596). `tools/bench_slot_throughput.py` measures what those slots
actually sustain: it sweeps 4, 8 and 16 concurrent chats, times each burst, and
reports aggregate tokens per second against the peak CPU and GPU temperature
reached during that burst. Nothing here is measured yet on a GPU host, so this
section states the method and not a figure; the one measured slot ceiling is
[16 slots on one eGPU](#measured-thermal-safe-agent-slot-ceiling-16-slots-on-one-egpu).

Two properties of the sweep are the reason to trust a number it produces:

- **Cool is a precondition, not a claim.** The run will not start on a host the
  OS already reports as throttled (exit 2, unless `--allow-warm`); every step
  records the thermal state it began in, and between steps the sweep waits for
  the CPU die to fall back near where it started. A throughput figure taken
  while the machine is hot measures the machine's heat, not the door's capacity.
- **An absent sensor is null, never zero.** A host with no CPU or GPU
  temperature source reports `peak_*_c: null` and the reason in
  `temperatures.*.source`, and the rendered table prints `n/a`. That is
  distinguishable from a genuinely cool reading, which is the only way the
  number can be believed.

```sh
python3 tools/bench_slot_throughput.py --door http://127.0.0.1:18092 \
    --slots 4,8,16 --requests 16 --max-tokens 128 --out slot-throughput.json
python3 tools/bench_slot_throughput.py --render slot-throughput.json   # job summary
```

The result records the peak, and `saturates_at` names the first slot count
whose aggregate throughput fell below a smaller one — the ceiling this sweep
exists to find. The `slot-throughput-bench` workflow runs the tests on every
pull request and the live sweep on `main`, a schedule or by hand, when a
self-hosted runner sets `SLOT_BENCH_DOOR`; it uploads `slot-throughput.json` as
an artifact either way, and a runner with no door leaves an artifact saying so.

### Sustained SandRunes thermal comparison

Run on the engine host with an idle local Composer door, an explicit model
served by `sandrunes_slots`, and at least 16 slots in both `max_inflight` and
SandRunes `/props`. This is a separate, opt-in run, not the nightly cool sweep.

```sh
python3 tools/bench_sandrunes_thermal.py --door http://127.0.0.1:18092 \
    --model "$MODEL" --seconds 120 --out sandrunes-thermal.json
```

Each of 4, 8 and 16 agents immediately replaces its completed chat for the
specified duration per width. The benchmark checks `/v1/telemetry` for the
requested simultaneous grants while cool, then reconciles admission and
output-token deltas against all completed chats. A slot here is a Composer
grant, not a physical `id_slot`. The SandRunes pool does not use the batch
gate's automatic halving rule.

The hot band starts at **90 °C CPU or 85 °C GPU** (`--cpu-c` and `--gpu-c`
can lower these boundaries). For each width the script compares engine output
tokens divided by summed chat seconds, hot versus initially cool. It excludes
chats spanning a transition or draining after the deadline. A pass requires
at least five measured seconds from **every** agent in each band and a hot
rate **below 90%** of that width's cool rate at all three widths. A missing
crossing or insufficient concurrency is inconclusive, not a pass. The ratio
measures association with temperature, not proof of hardware clock throttling.

The JSON separates peak hwmon fan RPM from NVIDIA's `fan.speed` target
percentage. At least one fan and one temperature source are required. A lost
sensor, CPU ≥95 °C, GPU ≥90 °C, failed chat or lost door stops new work and
aborts the sweep. In-flight requests may drain. Only a pass exits zero. The
script never changes clocks, fan controls or thermal protections; do not
force a threshold crossing. A completed run checks service continuity, not
the absence of every possible hardware fault.

## Measured thermal-safe agent-slot ceiling: 16 slots on one eGPU

**The maximum sustainable concurrent agent slot count measured before thermal
throttling engages is 16.** That figure comes from the eGPU pool benchmark in
[omarchy-mlx](https://github.com/joshuaswarren/omarchy-mlx), not from the two
harnesses above: merged receipt
[`2026-12-31-g29-egpu-slot-throughput`](https://github.com/joshuaswarren/omarchy-mlx/blob/main/receipts/2026-12-31-g29-egpu-slot-throughput/README.md)
([PR #3200](https://github.com/joshuaswarren/omarchy-mlx/pull/3200), merge
commit `923dd7324`), from CI run
[52903069772](https://github.com/joshuaswarren/omarchy-mlx/actions/runs/52903069772)
(workflow `eGPU shared-prefix slots`, `workflow_dispatch` on `main`, head
`d70ac85a4199`).

One Intel Arc Pro B60 eGPU (BMG G21, xe driver, ANV Mesa 26.3.1-arch1.3,
firmware GuC 70.72.1 / HuC 8.2.10 / DMC 2.6, kernel 7.3.0-6-2-egpu-ARCH) served
one pinned mlx-lm 0.31.3 server: Qwen3-4B-Instruct-2507 (4 bit), a 696-token
agent prompt per slot of which 655 were shared and served from the server
prompt cache after the cold wave, 128 greedy tokens per slot, three waves per
level. The in-repo gate `scripts/ci/egpu_slots_receipt.py` recomputed every
published number from the raw waves (`exit 0`, schema `egpu-slots-v1`), and the
committed receipt is sha256
`d05a4a5afbdea864dd3fbafd22a2666337054092e5bdcf5848db512972f797bb`.

| Slots | Aggregate tok/s | vs 4 | Median slot tok/s | Worst slot tok/s | TTFT s | Peak °C |
|---:|---:|---:|---:|---:|---:|---:|
| 4  | 22.46 | 1.000× | 5.91 | 5.90 | 1.319 | 43.0 |
| 8  | 29.55 | 1.316× | 3.97 | 3.97 | 2.322 | 50.0 |
| 16 | 51.58 | 2.297× | 3.54 | 3.54 | 3.789 | 57.0 |

At 16 slots the card peaked at **57.0 °C** (`pci:hwmon:max`, sampled every
0.5 s; 319 samples at that level, 863 over the run, 25.0 °C at start and
56.0 °C after the final wave). The receipt carries no throttle counter or
event — its thermal evidence is that temperature series, and the run's lab
entry records the card governor as nominal, below thermal throttle.
Aggregate throughput rose 2.30× from 4 to 16 slots while the per-slot share
fell to 1.000 / 0.673 / 0.599, so 16 is also the highest aggregate rate in the
matrix rather than a width whose throughput had begun to fall.

What the ceiling does and does not bound:

- **16 is the top of the measured matrix.** It is the highest concurrent slot
  count this receipt sustains without throttling; no width above 16 was
  measured, so the receipt does not establish where throttling begins.
- **One card, one model, one prompt shape.** Shared-prefix batched decode on a
  single external Vulkan GPU, not a multi-device pool and not a mixed workload.
- **A slot here is a server slot, not a Composer grant.** The measured slots
  are mlx-lm server slots on one eGPU; they are neither `max_inflight` grants
  nor physical SandRunes `id_slot`s, and the door's own halving rule reads host
  CPU and GPU sensors (90 °C CPU, 85 °C GPU, #582/#596/#606), not this card's
  hwmon sensor. This figure therefore does not validate those thresholds.
- **This repository's own sweeps are still unmeasured.** The scheduled
  `slot-throughput-bench` artifacts are `SKIPPED.md` because no runner sets
  `SLOT_BENCH_DOOR`, and no `bench_sandrunes_thermal.py` receipt has landed.

## Model draft on dense Qwen3, DGX Spark GB10

[Margin-veto panel on GB10](../receipts/2026-12-16-gb10-margin-veto/README.md):
a Qwen3-1.7B draft on the same card as the target, K=3, one four-row VERIFY
per round, through `ls_bench` (the worker protocol, not `splice serve`). Four
held-out prompts, four repeats, every run token-identical to the same worker's
plain decode (48 of 48 per target). Qwen3-32B Q4_K_M: 18.70 tok/s against
10.19 plain (1.84x). A Qwen3-14B Q4_K_M fine-tune: 34.06 against 23.88
(1.43x). The learned Tier-2 margin veto in front of the same loop was slower
than the loop alone on both (0.76x and 0.96x of it) and stays opt-in. Before
[the two dense-verify changes](../receipts/2026-12-16-gb10-dense-verify/README.md)
GB10 verified dense targets one row at a time, and a K=3 loop with a 4B draft
ran 0.38x and 0.49x of plain. Other tenants were loaded on the host throughout.

[The same 32B panel after the veto fixes](../receipts/2026-12-16-gb10-margin-veto-sync/README.md):
plain steps no longer leave a hole in the drafter's context, the gate is
consulted only after a speculative round, and the trainer keeps only a
threshold that saves time out of fold. 48 of 48 runs token-identical; plain
10.35, static K=3 19.74 (1.91x), behind the veto 20.04 (1.94x, 1.015x of
static). The gate vetoed none of the 476 panel rounds, so the two arms ran the
same rounds; the veto now matches static on this pair and stays opt-in.

## Learned draft depth on a mixed panel, RTX 5060 Ti

[Adaptive draft depth](../receipts/2026-12-16-5060ti-adaptive-k-mixed/README.md):
Qwen3-4B Q4_K_M with a Qwen3-0.6B draft on one RTX 5060 Ti, `splice-core serve`,
a fresh door per leg, two ABBA blocks, 192 greedy tokens per prompt, HTTP wall time
including prefill. On a held-out panel of five prompts where K=3 beats plain and three
where it loses (classes from a plain-vs-K=3 screen run first):

| tok/s | pooled | high | low |
|---|---:|---:|---:|
| plain | 114.77 | 114.64 | 115.05 |
| static K=3 | 131.54 | 162.83 | 93.76 |
| `on` | 150.27 | 174.40 | 116.48 |
| `online` | 150.81 | 164.39 | 128.54 |
| `adaptive` | **165.97** | **195.92** | 125.67 |

`--metacontroller adaptive` ran 1.26x static K=3 and 1.45x plain, and every one of its
legs was faster than every K=3 and `online` leg. All 160 calls returned plain decoding's
token IDs. A door restarted on its saved state ran 168.65 against 168.54 cold. Two earlier
panels failed their bars and are kept in the receipt with the two causes they exposed: a
clamp that stopped drafting on repetitive text, and a round cost learned under a load spike
that a parked request never re-priced. With K=4 and no depth cap, as `splice serve` passes
them, the policy ran 165.19 tok/s against 95.61 for static K=4 on the same (spent) panel.
`splice serve` now picks `adaptive` for draft-model routes. Before serving it times the door
against llama-server; on this card the door came within 1.2% of llama-server's per-token
cost (9,623 against 9,512 us) but lost its 128-token holdout, as the earlier default did, so
serve still runs llama-server here. The receipt keeps a paired check that the review fixes
cost nothing (153.60 against 153.56 tok/s on the held-out panel). One card and one model pair.

## Verify

**Exact CUDA VERIFY** is automatic on a patched backend (single Blackwell or GB10 GPU, dense
Qwen3 Q4_K_M with 8 KV heads and 128-wide keys and values, or Qwen4-exp MoE such as
Qwen4-35B-A3B in Q4_K_M / Q3_K_S / IQ2_XS mixes; context 259 or larger; admission re-probes
row-wise logits at the 256-token KV pad boundary below min(n_ctx/2, 16K, n_ctx-8)). Apply
[`llama-cuda-verify.patch`](../layer-splice/native/llama-cuda-verify.patch)
to a separate LayerSplice llama.cpp checkout at `fb8774a79f7138415cb6d48d5fc85c632bfcdc0f`
and rebuild its CUDA backend. Leave the reference server unmodified.
With `LLAMA_SRC` and `LLAMA_BUILD` pointing at that checkout and build:

```sh
make -C layer-splice/native ls-worker-llamacpp test_cuda_verify
layer-splice/native/test_cuda_verify "$TARGET"
```

Run the check for each target first. It compares **every float** in each
VERIFY row with a single-token decode at the same position, without a
sampler or rollback. Eligible whole-model GPU workers also check widths 2–4
against serial logits at two prefix lengths before signaling readiness.
Qwen3.5 / 3.8 hybrids such as Qwen3.8-27B can also try up to 8 rows when a drafter is attached and
the KV is F16. The worker first checks widths 2–8, the row after each batch, and every rollback of
1–7 rows. No receipt covers these models yet, so treat neither exactness nor speed as measured.
A failed check, unsupported shape or stock CUDA keeps width 1. Set
`LS_CUDA_VERIFY=0` before startup to disable the patch and force width 1.
`LS_VERIFY_LIMIT=N` caps any worker's width at N after every other rule; 1 is the serial control.
The CPU start width of 3 is not exact on every target: see the G24 sparse KV + DFlash2 receipt
([combined run](../receipts/2026-12-29-g24-sparse-spec-cpu/README.md)).
Rebuild older patched backends to pick up the new default.
The RTX 5060 Ti passed all 36 rows per model on 1.7B, 4B and 14B. A DGX Spark GB10 passed all 36 on 14B and 32B
([receipt](../receipts/2026-12-16-gb10-dense-verify/README.md)); before that receipt's two changes its dense rows
failed calibration and kept width 1. A dense worker keeps each physical VERIFY inside one 256-cell KV pad block.
Workers logging `verify_limit=4` can return just the two leading scores
and IDs per row. The worker keeps that sampler across ordinary greedy
prefills and request resets. Ambiguous pairs trigger rollback and full-logit
replay. A tie, draft operation or raw vocabulary request after attachment
switches that worker to raw logits for the rest of its lifetime. Four rows fit the
anchor plus three proposals (`--meta-max-k 3` caps adaptive drafting).
The patch batches weight projections, not softmax reductions. It keeps
greedy attention partitions and RMS/RoPE reductions and avoids the
four-row MMQ kernel switch. The finite checks do not establish identity
on arbitrary weights, devices or prompts.

### Qualia A100 raw-FP32 Q4 verify GEMM

Build the opt-in native target with CMake 3.18+ and a CUDA toolkit:

```sh
cmake -S layer-splice/native -B build/qualia -DLS_QUALIA_Q4=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build/qualia --target ls_qualia_q4_verify
```

Link `ls_qualia_q4_verify` and call `ls_qualia_q4::launch` from `qualia_q4_verify.h`
with packed Q4_K, Compact-Q4, or IQ4_XS weights and K-major FP32 activations.
The dispatcher accepts SM80 and widths 4, 8, and 16. It is not a replacement
for llama.cpp's Q8_1-activation MMVQ and does not change managed VERIFY or its
width calibration. The Qualia Round 2 A100 timings are standalone kernel
measurements, not NeuralSplice throughput or parity results.

### ALDRISE-inspired experiments on GB10

Apply [`llama-aldrise.patch`](../layer-splice/native/llama-aldrise.patch) after
the exact CUDA VERIFY patch above. Both options are off by default.

- `LS_DROP_WEIGHT_PAGE_CACHE=1` requests Linux `POSIX_FADV_DONTNEED` on loaded
  GGUF descriptors after a successful non-mmap load. For `llama-server`, pass
  `--no-mmap`. The loader skips mmap and lazy tensors. The kernel can ignore
  the advice; this does not unload weights or change global cache settings.
- `LS_CUDA_SINGLETON_VERIFY=1` lets eligible GB10 Q4_K and Q6_K MoE operations
  use one native vector dot per routed slot at 2 to 32 verify rows. It uses
  the existing Qwen4 verify mode and leaves worker width admission unchanged.

Run `make -C layer-splice/native test-aldrise-hooks LLAMA_SRC="$LLAMA_SRC"` for
the host-side checks. GPU parity and speed need a separate GB10 run before use.

Each lane's suite runs under its own rootdir (its `pyproject.toml` sets
`pythonpath`; same-named test modules across lanes cannot share one run):

```sh
(cd layer-splice && python3 -m pytest tests)
(cd composer && python3 -m pytest tests)
(cd xkv-bridge && python3 -m pytest tests)
(cd spec-fabric && python3 -m pytest tests)
python3 -m pytest tools formal     # lane-boundary gate + TLA+ suite
```

The mailbox test fixture runs `make` to refresh `liblsp1.so` when a C
toolchain is available; `formal` needs Java 11+ and fetches the pinned TLA+ tools
jar on first run.

## Gates

Run from the repository root before a merge:

```
python3 -m pytest tools formal
```

- `tools/boundaries.py` keeps the lanes apart. Every top-level directory
  with a `pyproject.toml` is a lane; a lane's Python code may import the
  standard library, third-party packages and its own packages, never
  another lane's. Lanes talk only through wire formats and typed protocols.
- `formal/SpecFabricRollback.tla` models spec-fabric's draft, verify and
  KV rollback across two hosts, with retransmitted steps. TLC checks that
  both sides only commit the target's greedy tokens, that no cache keeps an
  uncommitted token, and that generation finishes. The tests also run TLC
  on three broken variants, and each must fail: a rollback that keeps the
  rejected token, a verifier that re-applies a duplicate step, and a draft
  client that applies a verdict without checking its step id.
  `formal/tlc.sh` fetches the pinned, checksummed TLA+ tools jar; it needs
  Java 11 or newer.
- `cd formal/lean && python3 verify.py` checks the frozen contracts for greedy rollback, sequence-counter
  reads under arbitrary single-writer interleavings, per-pull bandit update invariants
  and the Walsh–Hadamard involution. The model assumes ordered memory and
  no counter wrap during a read. It does not prove hardware memory ordering
  or regret bounds for Neural Reflex's floating-point policy.

  For one proof, run `python3 verify.py --only exact_plane` in `formal/lean`.
  Use a full theorem name if the suffix is ambiguous. The exit code is nonzero
  on failure; the JSON `diagnostics` include Lean's open goals and source
  positions when the selected proof fails to elaborate. This is a local
  fast loop, not a substitute for the unfiltered CI run.

  `NeuralSplice/Specs/` holds the model and named propositions, never proof or
  backend imports. `NeuralSplice/Proofs/` implements those contracts. CI checks
  theorem types and axiom dependencies independently of the proof scripts and
  keeps `verify_pin.py`'s runtime source checks. `--base <commit>` also rejects
  changes to existing spec files; add a new version alongside the original for
  a new contract. Require the `lean` check and code-owner review of verifier
  policy on the protected branch. These checks are about proof integrity, not
  a sandbox for executing arbitrary native code.

See `docs/SPLICE-REQUIREMENTS.md` for the unified NeuralSplice requirements and
Neural Reflex and Neural Conductor architecture, `docs/prior-art-survey-2026-12-07.md`
for the 33-paper arXiv + 27-repo GitHub prior-art map, and
`docs/standing-service.md` for the standing front-door service (systemd
user unit / launchd agent), per-engine surface notes and the dogfooding
harness.

## Paper ablations and reproduction

One command re-verifies every measurement behind the paper and re-runs
everything that does not need a GPU:

```sh
python3 scripts/run_ablations.py            # verify + run + table
python3 scripts/run_ablations.py --stage verify   # hash-check all pinned receipts
python3 scripts/run_ablations.py --stage run      # rerun host-runnable suites
python3 scripts/run_ablations.py --stage table    # emit paper/ablations.json
```

`verify` hash-checks every entry in `paper/verified_receipts.json`
against the pinned bytes and recomputes `paper/receipts.tex` from them
(`--check` semantics: a mismatch exits nonzero and names the pin).
`run` re-executes the host-runnable recompute suites (held-out RTX 5090
verdict, lane-boundary and launch-hygiene gates) plus
`scripts/sync_paper_tables.py --check`; the four live-engine suites
(llama.cpp CUDA, Strata, PrismML, MLX/oMLX) list their required
`LS_*`/`STRATA_SRC` environment and skip only when that host is absent —
never silently. `table` writes `paper/ablations.json`, which pins the
harness and pin-registry SHA-256 alongside one status row per suite, so
the paper's ablation tables are bound to the exact harness bytes that
produced them. `tools/test_run_ablations.py` holds the contract,
including the corrupted-receipt teeth probe.

See `layer-splice/ENGINE-MATRIX.md` for engine tiers. Live CI requires
llama.cpp and omarchy-mlx; mlx-serve, vLLM and SGLang run when configured.
A DONE experimental adapter means a one-off receipt, not production support.
