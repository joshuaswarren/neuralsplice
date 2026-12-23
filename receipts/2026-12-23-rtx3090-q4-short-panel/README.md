# RTX 3090: Q4 short-panel parity after the plain-step fix

Live check of `strata-q4-greedy-plain-step.patch` on one RTX 3090 (24 GB, driver 595.112.07, CUDA 12.0), 2026-12-23.
Managed decode is a bare `splice up Qwen4-35B-A3B-Compact.strata`. Plain is the same worker with `--no-draft` and INT8 KV.

| Arm, against `plain-A1` | 240K requests | Short requests | Rounds (drafted) |
|---|---|---|---|
| `managed-B1` | 9/9 | 24/24 | 3,833 (938) |
| `managed-B2` | 9/9 | 24/24 | 3,354 (1,172) |
| `plain-A2` | 9/9 | 24/24 | not applicable |
| `control-unfixed` | not run | **6/24** | 3,382 (685) |

A pass needs identical token IDs, text and finish reason. The three streamed 240K requests in each full arm also matched
their buffered text.

The control is the same build without the patch. All 18 of its misses first differ at token 5 and repeat the opening
tokens, as in the external report. For the prompt that report quotes:

```
plain    8160 369 264 15352 11 11346 50802 314 220 16
unfixed  8160 369 264 15352 11 369 264 15352 11 11346
fixed    8160 369 264 15352 11 11346 50802 314 220 16
```

## What this does not show

- **Seven of the 12 short prompts are ours.** The report published five; the rest follow its template. On its five, the
  fixed arms match 10/10 and the control 3/10.
- **The 240K history is synthetic**, not the reporter's. It is cut to length before its third marker, so it tests parity,
  not retrieval.
- **It is not a speed test.** A compile job shared the CPU. Short-panel throughput, HTTP included, was 125.0 and 116.8
  tok/s managed against 132.4 and 120.0 tok/s plain: no managed gain here.
- **Prefix reuse varied.** `plain-A1` and most of `managed-B2` recomputed every 240K prompt, because host RAM was too
  short for a snapshot. `managed-B1` and `plain-A2` reused the prefix on 11 of 12 long requests. Tokens matched either way.
- **The report's explicit-root miss was not reproduced.** One seeded root request matched plain in `managed-B1`,
  `plain-A2` and `control-unfixed`. Restoring a root was not tested.

`managed-B1` ran last. Its first start failed before any request: `splice up` stopped waiting while the model was still
loading from a cold disk.

## Reproduce

Run each arm with `panel.py arm` (see its docstring), then:

```sh
python panel.py compare plain-A1.json managed-B1.json managed-B2.json plain-A2.json   # exits 0
python panel.py compare plain-A1.json control-unfixed.json                            # exits 1
```

Worker SHA-256: fixed `febff0580313`, unfixed `dd25c9eb4b04`. Model SHA-256: `57bd0ebba181`, equal to the published file.
