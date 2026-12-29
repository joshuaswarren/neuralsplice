# Benchmarking and parity

[Documentation home](README.md) · Previous: [Neural Conductor](neural-conductor.md) · Next: [Troubleshooting](troubleshooting.md)

Every number NeuralSplice publishes is measured, not estimated, and every speedup is gated on output that is identical to the plain engine — not approximately equal. This page says how results are measured, which numbers are current, and how to reproduce them. The full record with per-run controls is [BENCHMARKS.md](BENCHMARKS.md).

## How results are measured

- **Paired arms.** Each arm is run against its own direct control in the same session, and palindromic ABBA ordering (arm A, arm B, arm B, arm A) cancels drift and thermal order effects. Only the 64K long-context row below was measured this way; the 16K and 48K rows are single-run qualification measurements (one card, one model, one prompt family), and the 48K row carries the single index-4 tie-flip.
- **Token-ID parity, not text.** Responses are compared by token ID against the standalone engine's own greedy decode. A full text match is not enough; the gate requires IDs.
- **Held-out prompts.** Promotion decisions use prompts that were not used to pick the winning policy, under a frozen harness.
- **Honest exceptions.** A tie flip — two backends choosing between effectively equal logits, margin under 0.25 logits — is reported and counted, never hidden inside a pass. A row that is not exact says so.

## Current headline numbers

All from [xkv-bridge long context](xkv-bridge-long-context.md), on one host (a 16-inch M1 Max with a 16 GB RTX 5060 Ti as an eGPU): llama.cpp prefills on the CUDA card and the KV cache streams over loopback. The decode device differs per row — the 16K and 48K rows decode with mlx-omarchy on the RTX 5060 Ti (CUDA), the 64K row decodes with mlx-omarchy on the Apple iGPU (Vulkan, local legs chunked with `LOCAL_STEP=512`). Baseline is MLX doing its own prefill and decode on the same device as that row's bridge leg, so the CUDA-card and iGPU baselines are never mixed. Model: Qwen3-0.6B bf16, a matched pair with identical effective weights on both sides.

| Prompt | Decode device | Bridge | Local baseline | Speedup | Token parity |
|---|---|---:|---:|---:|---|
| 16K | RTX 5060 Ti, mlx-omarchy CUDA | 10.26 s | 45.23 s | **4.4x** | Exact, 24 of 24 |
| 48K | RTX 5060 Ti, mlx-omarchy CUDA | 41.60 s | 251.13 s | **6.0x** | One greedy tie-flip at index 4, resynchronized next token |
| 64K | Apple iGPU, mlx-omarchy Vulkan (`LOCAL_STEP=512`) | 47.48 s | 339.90 s | **7.16x** | Exact in all 4 ABBA pairs, zero ties |

The 64K run held 9,298 MiB (9.3 GB) of VRAM on the 16 GB card at the prefill node. The 64K row ran as a true ABBA sequence with the top five logits captured on every generated token; the smallest top-1 to top-2 margin on either path was 0.32 logits.

On GB10 (DGX Spark, kept distinct from the RTX 5060 Ti rows above), the held-out lossless verification panel passed its exactness gate — **72 of 72 prompt-legs matched the stock engine** (36 token-exact, 36 equal up to stock's trailing end-of-generation token) — but pooled held-out speed was **0.996x plain, failing the default-on 1.05x bar**, so split VERIFY stays opt-in. Within that panel the editing domain measured **1.226x**, driven by the single prompt hedit-2 at **1.387x** (hedit-1 1.093x). On a held-out RTX 5090 panel, the online-history policy measured 164.42 tok/s against 134.29 plain on the same frozen prompts (+22.44%), with all 260 gated responses matching token for token.

With a neural drafter in the worker the same GB10 path does clear that bar on the held-out set: the public Qwen4-35B-A3B DFlash2 drafter behind managed decode measured **1.304x** and **1.298x** plain on two Q4_K_M targets (one ABBA pair each, slowest prompt 1.078x), 40 of 40 prompt-legs each matching stock token for token, so the worker turns split VERIFY on by itself when a drafter is attached. On a new 12-prompt panel, run twice on a GPU shared with an uncontrolled co-tenant, all **264 of 264** prompt-legs matched stock; pooled speed was **1.188x** and **1.083x** plain in the same session (1.128x and 0.946x against stock legs timed at the two ends of each session), reasoning gained **1.388x** and **1.314x**, and one prose prompt was slower than plain in both runs. See the [DFlash2 managed-decode receipt](../receipts/2026-12-15-gb10-dflash2-managed-decode/README.md).

## Relay decode against one GPU

The slot relay lets one GPU prefill and another decode. Its current gap to the best single GPU is **+79.3%** (0.207x), measured with an RTX 3090 prefilling for an Apple M1 over 2.5 GbE. The 3090 alone wins at every prompt length, and the relay beats the M1 alone by 1.06x at 261 prompt tokens and 2.92x at 7126. 9 of 12 prompts match the M1 token for token. Two similar GPUs in one machine have not been measured. [Receipt and limits](../receipts/2026-12-28-relay-decode-gap/README.md).

The decode stage itself keeps the decode device's own rate: through the relay the M1 decoded at 0.999x its standalone throughput (geometric mean; worst prompt size −3.6%), within the 5% bar that CI prints with the receipt.

`tools/relay_decode_bench.py` measures any pair; `--help` has the commands. The `relay-decode-bench` CI job prints the newest committed receipt, then runs the relay on two CPU servers for Qwen3, Llama, Gemma 3 and LFM2, for f16 and q8_0 KV and both transports, and fails unless every token equals the decode server's own. That includes Gemma 3 f16 prompts longer than the sliding window, which needs llama.cpp b13791 or newer with `--swa-full` ([why](../composer/README.md)).

## Formal proofs

The rollback rules are machine-checked, not just tested:

- **Lean 4 proofs** cover greedy rollback, the shared-memory sequence counter, and the recurrent-state ring — see [formal/lean/](../formal/lean/).
- A **TLA+ model** covers draft, verify and KV rollback across two hosts with retransmitted steps — see [formal/SpecFabricRollback.tla](../formal/SpecFabricRollback.tla).

Run them with `python3 -m pytest tools formal` (the `formal` suite needs Java 11+ and fetches the pinned TLA+ tools).

## Reproduce

Every table in [BENCHMARKS.md](BENCHMARKS.md) names its receipt, harness, prompts and controls:

```sh
python3 -m pytest tools/test_docs.py        # the docs and parity gates
python3 -m pytest -q layer-splice/tests/unit/test_heldout.py   # the held-out promotion verdict
python3 -m pytest tools formal                # lane-boundary gate + TLA+ suite
```

Build commands run from the repository root. Numbers belong to the revision, hardware, prompts and controls in each linked receipt; experimental results are not defaults or guarantees.

## Where to go next

- [Troubleshooting](troubleshooting.md): when tokens differ or the door is not ready.
