# DSpark drafters on two hybrid targets: acceptance and token parity

[CI run 51882540601](https://github.com/joshuaswarren/neuralsplice/actions/runs/51882540601), 2026-12-26, on hosted
4-thread x86_64 CPU runners. `tools/dspark_bench.py`, llama.cpp `fb8774a79f71` (b13001), greedy, 12 prompts of ours
(code, math, editing, chat), up to 96 tokens each. The JSON files are the run's own, without the indentation.

| Target (Q4_K_M) | Drafter (Q8_0) | Block | Layers it reads | Full-attention layers of the target |
|---|---|---:|---|---|
| MiniCPM-V-4.7-1B | MiniCPM-V-4.7-1B-DSpark | 15 | 3, 7, 11, 15, 19 | 3, 7, 11, 15, 19, 23 |
| LFM2.5-1.2B-Instruct | LFM2.5-1.2B-Instruct-DSpark | 9 | 2, 5, 8, 11, 14 | 2, 5, 8, 10, 12, 14 (11 is a convolution) |

## Managed worker: run the whole block, offer the first K

llama.cpp runs a DSpark drafter on as many slots as its draft limit. A limit below the trained block gives the drafter a
shorter input than it was trained on. The worker can run the whole block and offer only its first K tokens.
Acceptance length is tokens per verification round, the target's own token included.

| Offered | Slots run | LFM2.5 | LFM2.5 drafter time | MiniCPM | MiniCPM drafter time |
|---:|---|---:|---:|---:|---:|
| 2 | 2 | 2.537 | 17 ms | 2.190 | 28 ms |
| 2 | whole block | 2.615 | 75 ms | 2.228 | 112 ms |
| 4 | 4 | 3.493 | 31 ms | 2.544 | 44 ms |
| 4 | whole block | 3.614 | 76 ms | 2.772 | 111 ms |
| 7 | 7 | 4.353 | 53 ms | 2.657 | 70 ms |
| **7** | **whole block** | **4.478** | 76 ms | **3.129** | 112 ms |

All 144 drafted answers have the token IDs of the worker's own plain decode, so every arm drafted for the same text.

Tokens per round are not speed. As an estimate, take the RTX 3090 costs of
[the DFlash2 panel](../2026-12-16-rtx3090-qwen4-dflash2-managed/README.md): 2.6 ms of drafting per round, 15.0 ms to verify
three rows, 3.0 ms for each further row, and 8.6 ms for a plain token.

| Offered from the whole block | LFM2.5, ms per token | MiniCPM, ms per token |
|---:|---:|---:|
| 2 | 6.7 | **7.9** |
| 4 | **6.5** | 8.5 |
| 7 | 7.3 | 10.4, slower than plain |

No single K is best, so `splice up` measures a DSpark drafter at 2, 4 and 7 and keeps the fastest exact arm.

## llama-server: one-pass verification

| Draft limit | LFM2.5 speed against plain | LFM2.5 same tokens | MiniCPM speed against plain | MiniCPM same tokens |
|---:|---:|---:|---:|---:|
| 2 | 0.709x | 24/24 | 0.815x | 24/24 |
| 4 | 0.629x | 18/24 | 0.705x | 12/24 |
| 7 | 0.444x | 14/24 | 0.589x | 12/24 |
| whole block | 0.423x | 14/24 | 0.562x | 12/24 |

The draft limit of 2 also rolls back rejected tokens and stays exact. Answers change from a limit of 4, which verifies five
rows at once: llama.cpp's CPU code uses another matrix kernel from four rows (`verify_limit.h`). The gap between the
target's two best tokens at the first difference is 0.01 to 0.68 in log-probability. It depends on the CPU too: at one such
place it was 0.55 here and 0.05 in [an earlier run](https://github.com/joshuaswarren/neuralsplice/actions/runs/51879228198)
on another runner, where the same limits also changed answers.

## What this does not show

- **No speedup.** Every drafted arm was slower than plain decode on this CPU. Nothing here was measured on a GPU.
- **The whole block costs drafter time**: 59% more per round than 7 slots on MiniCPM here, for 18% more tokens per round.
  Whether that pays on a GPU has to be measured there. `splice up` serves a drafter only when it beats the native server.
- **Small targets, short answers.** 96 tokens on 1B models say little about long contexts or large targets.
- **Ling-3.3-flash-dspark was not run.** It reads the target's last three full-attention layers (55, 63 and 71). There is no
  GGUF of it, and this llama.cpp has no converter or graph for its mixture-of-experts drafter.
