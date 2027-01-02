# G67: matched c=1/2/4/8 Strata Q4 concurrency gate on DGX Spark GB10 (with PR #692 slot batching)

Verdict: **fail** (recorded as measured; the gate's checks are verbatim in `receipt.json`).

- Tested commit: `b76bf733a8c15e95040db3c56aedd9252ddd41af` — merge of PR #691 (gate) with PR #692 (slot batching);
  run with the PR #691 gate (`tools/dgx_spark_strata_q4_gate.py`, parity-test mode, gen 128,
  fp16 KV, Qwen4-35B-A3B-Compact.strata, 16384 ctx, no drafter), on the Acer GN100 DGX Spark
  (GB10, SM121, driver 580.178.04).
- Checks: c1 30.17 tok/s (floor 60.0), c8 54.43 tok/s (floor 115.0), parity ratio 1.0.
- Single-slot c=8 baseline next to it: **58.35 tok/s** (the gate's recorded single-slot result).

| c | eo.slots | Agg tok/s | Per-req tok/s | TTFT p50 (ms) | TTFT p95 (ms) | GPU GiB | Parity |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 30.17 | 30.17 | 188.974 | 188.974 | 42.625 | 1/1 |
| 2 | 2 | 42.07 | 21.03 | 185.86 | 409.446 | 38.43 | 2/2 |
| 4 | 4 | 57.62 | 14.41 | 412.868 | 777.525 | 39.117 | 4/4 |
| 8 | 8 | 54.43 | 6.8 | 723.067 | 1479.987 | 41.205 | 8/8 |

## c=8 decode-step time split

47 decode steps; wall 147.4714 ms/step, GPU 146.8429 ms/step (un-instrumented), scheduler/host 0.6285 ms/step.

| stage | ms/step |
|---|---:|
| attention/KV | 25.7829 |
| MLP/expert | 104.8975 |
| sampling | 0.4204 |
| other GPU | 15.6038 |
| memops | 0.1383 |
| scheduler/host | 0.6285 |

Largest measured stage: **mlp_expert**. Stage shares from an nsys kernel trace of the same
c=8 parity run; absolute ms/step scaled to the un-instrumented gate run (`stage_breakdown.py`).

## Miss and next fix

- Misses: c=1 aggregate 30.17 tok/s < 60.0; c=8 aggregate 54.43 tok/s < 115.0.
- Next fix: **mlp_expert** — the largest measured decode stage at c=8.

## Conditions

- Host shared and loaded: the user's llama-server (port 8095, driven by hccomposer mesh serve) ran at
  68-95% SM through the whole run; a no-quiet-window deadline passed before the run started. The
  figures are therefore co-tenant-contended and recorded as measured; per-sample utilisation and
  process attribution: `conditions-samples.log`. For quiet-host context, the #692 receipt measured
  63.82 tok/s at `--slots 1` and 86.02 tok/s aggregate at `--slots 8` on this same host/model/SDK,
  measured in the llama-server's idle gaps.
- Parity is deterministic and unaffected by load: 8/8 at c=8 on the same panel with gen 48 both in
  the profiled run (`stage-c8.log`) and unprofiled, after the prefill shape fix.

## Files

- `receipt.json` — the gate receipt; every gate-produced field is verbatim; three documented keys
  were added post-run (`single_slot_c8_baseline_tok_s`, `c8_decode_step_breakdown`, and `next_fix` on a miss).
- `stage_breakdown.py` — the stage-split analysis (re-runnable from the nsys CSVs).
- `conditions-samples.log` — GPU utilization/process samples around the run.
- `stage-c8.log` — stderr of the profiled c=8 parity run (per-level tok/s lines).

Gate verifier on the committed file:   FAIL: c=8 aggregate tok/s 54.43 < 115.00
