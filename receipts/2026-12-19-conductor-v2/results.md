# Conductor v2: the M1 Max missed the launch threshold

Conductor needed 38.104 decode tok/s to beat all three controls by 10%. It reached 35.238.
The first half slightly favored K=1 (35.020 vs 35.016). The reverse half favored Conductor (35.463 vs 34.268).
One mirrored run on a panel used for tuning does not establish a repeatable win.

## Matched run

The [full panel](panel.json) contains all 200 timed requests, input and output IDs, finish reasons, counters and build hashes.
The M1 Max ran Vulkan on Linux with 42/42 layers on the GPU. The CPU ran the sidecar. No ANE timing.
The target was `cos401-qwen4-35b-jwcore-r13-Q4_K_M.gguf` with `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf`.
The worker used llama.cpp `fb8774a79f7138415cb6d48d5fc85c632bfcdc0f` with the local patches.

Each leg started a resident worker, warmed every prompt, and ran a 64-token warmup on `code-new`.
The ten arms ran in table order, then in reverse. Each leg used the same ten prompts in order.
Each arm returned 2,374 IDs. Decode excludes the first token per request and pools 2,354 tokens over total decode time.
Wall throughput includes prefill and the buffered HTTP request. It excludes startup and warmup.

| Arm | Decode tok/s | Wall tok/s | Accepted / offered |
| --- | ---: | ---: | ---: |
| Plain | 31.063 | 12.760 | 0 / 0 |
| K=1 | 34.640 | 13.289 | 996 / 1,338 |
| K=2 | 34.099 | 13.213 | 1,280 / 2,110 |
| K=3 | 29.802 | 12.523 | 1,368 / 2,884 |
| K=4 | 25.518 | 11.700 | 1,422 / 3,630 |
| K=5 | 19.595 | 10.293 | 1,450 / 4,390 |
| K=6 | 14.659 | 8.747 | 1,452 / 5,232 |
| K=7 | 11.664 | 7.600 | 1,470 / 5,938 |
| Reflex alone | 33.582 | 13.083 | 1,257 / 2,075 |
| Conductor + Reflex | 35.238 | 13.384 | 1,142 / 1,424 |

Conductor improved decode by 13.44% over plain, 1.73% over K=1 and 4.93% over Reflex.
The corresponding wall gains were 4.89%, 0.71% and 2.30%.

| Workload, decode tok/s | Plain | K=1 | Reflex | Conductor | Best static in that workload |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 31.218 | 35.511 | 35.912 | 41.945 | K=2: 36.062 |
| JSON and tools | 31.596 | 36.274 | 37.271 | 35.433 | K=2: 37.977 |
| Prose | 31.540 | 32.644 | 29.812 | 29.549 | K=1: 32.644 |
| Math | 31.583 | 35.661 | 33.864 | 33.138 | K=1: 35.661 |
| Long context (4,077 and 4,087 input tokens) | 29.642 | 32.697 | 30.753 | 35.957 | K=1: 32.697 |

The two copying prompts explain the gain. Conductor saved 4.346 seconds over K=1 on those prompts combined.
It spent 56.312 seconds on the other eight, against 53.119 for K=1. Prose fell below plain decode.
The controller recorded 122 prompt copies, 31 n-gram choices, 138 skips and 901 model choices.
The branch width limits the suffix candidates. The target verifies one selected path, not a tree of parallel paths.
The memory budget controls reusable prefill checkpoints, not the live target KV allocation.

## Correctness and controls

Every ID and finish reason matched plain. The scorer rejected a one-bit change to a returned token ID.
The [separate probe](m1-q4-exact.log) matched 210 rows of 248,320 logits bit for bit (0 ULP) and 48 rollbacks.
It tested prefixes 48, 90, 128, 255, 2048 and 4095. Eight-row rollbacks started at 48, 90, 128, 248, 2048 and 4088.
The worker limits verification to the current KV block. The probe does not compare every logit in the timed requests.
One million reads of an unchanged advisory averaged 0.76 ns. This does not measure contention or tail latency.

The [RTX 3090 unsplit control](unsplit.log) failed 35 rows at prefix 4095. The split probe matched 210 rows and 48 rollbacks.
Three RTX timing attempts stopped at a load timeout, tokenizer failure and GPU memory exhaustion.
Another process allocated GPU memory during the locked run. No RTX timing contributes to these results.

## Earlier trials and failure analysis

- The [IQ2X run](iq2-panel.json) failed the length check. `math-count` and `long-reason` stopped after one ID in all 20 legs.
  The [IQ2X probe](m1-iq2-exact.log) alone could not certify a throughput comparison.
  DFlash2 also computed the maximum batch before trimming. The Q4 runs cap the work at the requested depth on all arms.
- The [first Q4 run](q4-first.json) measured 34.147 decode tok/s and 10.100 wall tok/s for Conductor.
  Skips fell from 330 to 138 after requiring sustained losses. The earlier checkpoint budget missed a new long document.
  The first `long-reason` request spent 32.729 seconds outside decode. Depth-based retention cut that to 4.756 seconds.
  Both Q4 runs used the same prompts. The final run is not a holdout.
- The [old CPU result](../2026-12-15-frozen4q3c-verifylimit.md) was against Reflex, not K=3: 164.3 to 160.8 tok/s.
  Across 3,004 polls the [raw rows](../2026-12-15-frozen4q3c-rows.jsonl) recorded 93 stale reads and only ten overrides.
  Overrides do not prove a change in action. Tier 2 offered 4,828 proposals vs 4,614 and accepted 3,027 vs 2,872.
  The logs lack per-decision costs. They cannot establish how much of the 2.1% loss came from polling.
- The [learned veto](../2026-12-16-gb10-margin-veto/README.md) fed its prior decision back into the next decision.
  Stale margins and a positive veto-run weight chained 492 of 504 vetoes on 32B. Plain steps also left the draft context behind.
  Accepted proposals fell from 1,056 to 692. Throughput fell from 18.70 to 14.20 tok/s.
  On 14B, 48 of 564 rounds vetoed. Accepted proposals fell from 1,008 to 976 and throughput from 34.06 to 32.75.
  [Context repair](../2026-12-16-gb10-margin-veto-sync/README.md) alone did not recover the loss.
  Held-out fitting without chained vetoes selected zero vetoes in 476 rounds.

## Reproduce under an exclusive GPU lock

Build the patched worker, tokenizer, Zig service and native tests. Set `LLAMA_BUILD`, `TARGET` and `DRAFT` to local paths.
Run from `layer-splice/native` with the Vulkan GPU selected:

```sh
./test_conductor
LS_Q4_SPLIT_VERIFY=1 ./test_cuda_verify "$TARGET" --managed --kv-blocks
python3 conductor_abba.py "$TARGET" "$DRAFT" --output panel.json --negative-control
```

Require both `gate_caught: True` and `score.decode.double_digit: true` for a speed claim. The second condition failed.
