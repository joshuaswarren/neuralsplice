# Relay decode on two GPUs against one: RTX 3090 to Apple M1

`tools/relay_decode_bench.py` at `9bd9449b1f87`, 2026-12-28. The RTX 3090 (CUDA) prefills, its KV slot crosses the
composer's slot relay, and an Apple M1 (Linux, Vulkan) decodes. The router and harness run on the M1's host. Both
server logs show 29 of 29 layers on the GPU. All figures are in [result.json](result.json), with every run's token IDs.

**Current gap: +79.3%.** The relay runs at 0.207x the speed of the best single GPU, which is the 3090 at every size.

| Prompt tokens | 3090 alone | M1 alone | Relay | Gap to the 3090 | Relay against the M1 | KV moved | Move time | Parity with the M1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 261 | 0.179 s | 1.033 s | 0.973 s | +81.7% | 1.06x | 28.6 MiB | 0.138 s | 2/3 |
| 984 | 0.359 s | 1.847 s | 1.496 s | +76.0% | 1.23x | 109.1 MiB | 0.509 s | 2/3 |
| 3017 | 0.758 s | 5.352 s | 3.048 s | +75.1% | 1.76x | 330.0 MiB | 1.537 s | 3/3 |
| 7126 | 1.046 s | 18.189 s | 6.237 s | +83.2% | 2.92x | 781.5 MiB | 3.669 s | 2/3 |

Medians of six runs per arm (three prompts, two runs each, order A B R R B A), 64 output tokens, greedy.

## What the gap is made of

- **The decode device.** With a free KV move the relay would still reach only 0.22x to 0.53x of the 3090, because the
  M1 decodes at 36 to 85 tok/s. No change to the relay closes this pair's gap.
- **The network.** The transfer runs at 266 to 273 MiB/s, about 91% of the 2.5 GbE line rate, and is most of the move time.
- Against the M1 alone the relay wins at every size, and by more as the prompt grows.

## Token parity

9 of 12 prompts match the M1 alone, token for token. Every arm repeats its own tokens exactly, so the three misses are
reproducible. They start at output tokens 4, 11 and 2 (counted from 0). In one the relay equals the 3090 instead. Two
identical CPU servers with one binary also differ on 2 of 4 prompts
([CI run](https://github.com/joshuaswarren/neuralsplice/actions/runs/52257630443)), so different GPUs are not the only
cause. Logit margins were not recorded, so these are not classified as tie flips.

## Limits

- One pair of unequal GPUs in two hosts, one small model (Qwen3-0.6B Q4_0). This is not the gap of two similar cards in
  one machine, which has not been measured.
- The 3090's own times vary: 0.217 to 0.624 s at 984 tokens and 0.398 to 0.972 s at 3017. Its slowest run against the
  relay's fastest still leaves a gap of at least 56% at every size.
- The 3090 also held a resident llama-server, at 0% utilization when probed before the run and not watched during it.
  On the M1 the scan at the start and end of the run found one other process with the GPU open, a display service, and no
  GPU time used by it. The third note in `result.json` says both GPUs held a resident server; for the M1 that is wrong.
- The llama.cpp builds differ: `fb8774a79` on the 3090, `e2dd959dea` on the M1. Both use `LLAMA_STATE_SEQ_VERSION` 4. An
  earlier attempt with a version 2 build failed: the decode server refuses the slot file.
