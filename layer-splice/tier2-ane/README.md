# Neural Conductor (Tier 2) (`layer-splice/tier2-ane`)

Neural Conductor is an **experimental** controller for Apple Silicon. On
[16 fresh requests](../receipts/2026-12-13-conductor-controls.json) its
early warnings caught 2/7 events, tied with a period rule and behind a
period-plus-rejection rule (3/7). This is replay, not a live rescue.
Opt in with `--tier2-shm PATH` on
`splice-door serve` or `splice-core serve` / `drive` with `--metacontroller on`
or `online`. Add `--watchdog` to supply rejection and repetition evidence.
The [H13 replay](../receipts/2026-12-13-conductor-v2.json) measured
326.50 µs median on ANE (p95 380.20 µs) versus 859.24 µs with the fastest
tested CPU setting (four OpenBLAS threads). The earlier, smaller network
took [24 µs on CPU](../receipts/2026-12-13-conductor-replay.json). A
[separate live test](../receipts/2026-12-13-public-abba.json) with earlier
weights recorded two vetoes and 192 matching generated tokens. Neither
measurement establishes faster generation.

## Portable ONNX controller export (opt-in)

Export the seven existing FP32 reference controllers for model-level testing on
non-Hailo runtimes, such as XDNA on AMD Strix Halo. This uses their public
exporters and default weights; it does not compile HEFs, install a runtime,
change controller placement or add GPU decoding support.

From this directory, with Python, NumPy and ONNX available:

```sh
PYTHONPATH="$PWD/../../composer/src:$PWD/..:$PWD" python3 export_controllers.py /tmp/neuralsplice-controllers
```

The output path must be new and must not be a symlink. The command validates
all seven ONNX files and writes `manifest.json` with their basenames, SHA-256
digests, and input/output names, dtypes and shapes. Hailo calibration artifacts
remain in temporary staging and are not part of the portable output. Generation
and validation occur in a private sibling staging directory; validated files are
then hard-linked into the new output path without overwriting concurrent files,
so its filesystem must be the same as the output parent. Failure cleanup removes
private staging and any published files from this invocation, not unrelated
output files; existing Hailo commands are unchanged.

## Hailo-10H USB policy tile (experimental)

This is the `NpuConductorBackend` for `conductor.Policy`, **not** the
temporal alarm worker below. It does not set an ANE flag, publish seqlock
advisories or change serving defaults. One HailoRT device holds one
compiled 256×256 tile. A different prompt-derived matrix needs a new pack;
do not compile in a decode loop. Only the target commits tokens.

From this directory, with Python 3.11+ and NumPy:

```sh
python3 hailo_policy.py                         # CPU INT8 estimate only
# On a compiler host with Hailo Dataflow Compiler for hailo10h and ONNX:
python3 hailo_policy.py --compile /tmp/policy   # new directory
# Copy tile.hef and tile.json together to /tmp/policy on the Spark.
python3 hailo_spark.py                          # read-only preflight
python3 hailo_spark.py --benchmark /tmp/policy
```

Install matching vendor **AArch64** HailoRT 5.3.x or 5.5.x CLI, library,
Python wheel and USB loader/firmware bundle on Ubuntu. Check the vendor
[USB setup](https://github.com/hailo-ai/hailort/blob/v5.5.0/hailort/scripts/install_usb.sh)
and `51-hailo-usb-udev.rules`; reconnect after installation. Run as the
intended user. Check `lsusb -t` for **10000M** on the dongle itself, not
just the 10/20 Gbps root hub. A missing device, driver, permission or
slow negotiated link blocks the benchmark (exit 2); a failed inference,
pack mismatch or parity failure exits 1. No CPU fallback. DFC compilation,
USB enumeration, on-device parity and timings are **pending hardware/SDK
validation**. The pack hashes catch stale files, not untrusted artifacts.

The fixture uses the first calibration generation as a fixed policy prompt.
It replays pre-round token prefixes, acceptance, entropy, prior commit length
and context position from the recorded captures. Missing fields retain
`LiveStats` defaults. This compares projections, not closed-loop decoding.
The CPU estimate fits signed INT8 input and per-output weight scales on
calibration rows only, with INT32 accumulation. DFC separately optimizes a
1×1 convolution on those rows; HailoRT applies the HEF's own quantization.
Both paths compare FP16 score rows and all four `Policy.decide` choices
against the same FP16 tile on disjoint evaluation captures. The gate allows
at most 0.10 absolute score error and requires at least 99% complete decision
agreement, **not** exact equivalence. Timing covers synchronous host projection
including USB after 16 warmups, not setup, GPU overlap or token throughput.

For an already compiled policy, keep `Conductor` inside the residency
context so its scoring thread drains before the device closes:

```python
from tier2_ane.conductor import Conductor
from tier2_ane.hailo import HailoConductorBackend

with HailoConductorBackend(pack).resident(policy.weights, 0, 0) as project:
    with Conductor(policy, project) as worker:
        worker.begin(history)
        # Run the target verifier before worker.commit(committed, entropy).
```

## Architecture

1. **Lock-free Shared-Memory Control Plane (`tier2_shm.h` / `tier2_bridge.zig` / `tier2_ane/shm_bridge.py`):**
   - Single 4 KiB `MAP_SHARED` region (`magic = 0x5432414E`, `abi_version = 1`).
   - SPSC seqlock telemetry window (`W=16` steps × `8` `MetaFeatures`).
     Three formerly reserved words carry rejections among the last eight
     tested proposals, the longest matching suffix at lags 1–8 (capped at
     eight), and the largest suffix length divided by its lag (capped at two).
     These are sampled before issuing the next proposal, after any rewind.
   - Advisory slot with `valid_until_step` TTL. The isolated Zig poll benchmark
     measures `<50 ns` and rejects uninitialized, torn, or expired advisories.
2. **Temporal Neural Controller (`tier2_ane/model.py` -> `artifacts/h13/`):**
   - One checkpoint combines a 16-frame CPU collapse head with a 64-frame
     temporal block. The sidecar keeps only overlapping history, resetting
     on a fresh request or missed window. Pairwise differences and products
     feed a single `64 × 1024` by `1024 × 1024` ANE projection with ReLU.
     A pooled CPU readout contributes short-horizon motif risk, expert
     count and phase route. The reference replaces only the ANE projection
     with OpenBLAS. No GPU descriptors were open at measurement; other
     system GPU jobs were present.
   - The motif task learns a proxy: recognize partial third copies of
     synthetic motifs, with suffix length and period-normalized progress
     as inputs. This is not training on future real loop events. A direct
     test of period progress (`> 1`) alone gave the same two early repetition
     warnings and no alarms on the 27 clean requests. The inference speedup
     compares identical model workloads, not this inexpensive rule.

3. **Three Advisory Responsibilities:**
   - **Spiral and collapse prediction:** a neural alert also needs five
     rejections, three contiguous matches, or a full window with high
     acceptance and a rising margin or falling entropy. Evidence alone
     cannot trigger an action. Scores are not probabilities of intervention.
   - **MoE expert scaling:** recommends `k=4/8/16`; Eq. 4 rescaling is tested
     separately, not applied by a live MoE engine here.
   - **Strategic routing:** recommends a phase route; it does not execute
     `xkv-bridge` or dual-quant swaps.

## What the replay tested

Training used [29 accelerator](../receipts/2026-12-13-conductor-calibration.jsonl)
and [24 CPU](../receipts/cpu-conductor-calibration.jsonl) captures plus
simulations. The alarm policy was developed with diagnostics from
[16 accelerator](../receipts/2026-12-13-conductor-captures.jsonl) and
[six CPU](../receipts/fresh-conductor-captures.jsonl) evaluation requests.
The [next 12 CPU requests](../receipts/blind-conductor-captures.jsonl)
were originally held out for the earlier 16-step controller. The 53
calibration prompts and 34 replay prompts are distinct.

All 34 evaluation requests informed feature development for this revision.
In replay, no alarms fired on 27 event-free requests. Warnings preceded
three draft-acceptance collapses by 1, 4 and 37 tokens and two of four
repetitions by 2 and 3 tokens. The other two warnings were late. Requested
patterns are not necessarily unwanted loops. Separately, 24/24 simulated
events were caught early. The pooled 29/31 result (median lead 12 tokens)
is dominated by simulations. Another [12 clean CPU captures](../receipts/conductor-v2/independent-conductor-captures.jsonl)
produced no alarms in CPU replay. No real MoE labels were available.
A live asynchronous worker can miss frames; a warning is not prevention.

## Matched early-warning controls

The [H13 comparison](../receipts/2026-12-13-conductor-controls.json)
uses the same committed prefixes for every policy. An early warning must
precede the first watchdog round, not merely precede its final token.
The simple rule fires when period progress exceeds one; the stronger
control also fires on at least seven misses in the last eight tested
proposals. The receipt includes every threshold from one to eight.

| Real captures | Neural Conductor | Period only | Period or seven misses |
|---|---:|---:|---:|
| Previous 34 + 12 clean controls | 5/7 | 2/7 | 2/7 |
| [16 new n-gram requests](../receipts/conductor-v2/ngram-conductor-captures.jsonl) | 2/7 | 2/7 | 3/7 |

These three policies produced zero false alarms on 39 and 9 clean
requests respectively. On the previous set, lowering the cutoff to
six matched Neural Conductor's five catches but raised two false alarms.
The extra neural warnings were for draft rejection, not repetition.
The new set used no learned drafter. Neither acceptance collapse there
was predicted by Neural Conductor. This small comparison does not show
a general advantage, and the inexpensive rules do not require an ANE.

To reproduce, put **only** the capture files named by one cohort's `files`
map together in a temporary directory. Run `live_ane_verify.py` against
that directory with the shipped H13 package, `--backend ane` and `--iters`
equal to the cohort's window count. Compare `real_results` and
`period_or_misses` under `proactive_spiral_lead_time`, not pooled counts.

## Usage

`splice serve --tier2-shm PATH --tier2-pkg artifacts/h13` launches the
advisory worker as a supervised child of the door (add `--tier2-backend ane`
to require hardware, `cpu` to pin the reference). Manually: start the door
first with a **new** path in a private directory, then start
`python3 -m tier2_ane.worker --shm PATH --pkg artifacts/h13 --backend ane`
from this directory. Remove the page after both processes exit. A missing
worker, failed page creation, torn read, expired or previous-request advice
leaves Neural Reflex in control. Steps count decode decisions, not output tokens.
`disable_spec_shortcut` and `fallback_monolith` veto drafting (K=0).
`adjust_sampling` penalizes an immediate repeat in native llama DRAFT
proposals only. `anchor_checkpoint` protects the verified prefix against
watchdog rewind once per advisory on retractable buffered requests.
`escalate_precision` bypasses compact batch verification for one plain
target row per decision (full-vocabulary FP32 argmax on native llama).
This is not a weight upgrade. The target stays greedy; expert counts
and worker admission stay unchanged. These controls are experimental,
not evidence of accurate detection or faster generation.
`/v1/splice/stats` reports `tier2_polls`, `tier2_stale`, `tier2_overrides`.
The flag keeps the door active instead of exec'ing a standalone server.
Without it there is no page creation, publishing or polling.

```sh
# SHM clients need a C11 compiler on first use. Training needs CPU PyTorch and mil-hwxc.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 train_and_compile.py --target H13 --out-dir artifacts/h13

# Run live Apple Silicon ANE verification (on M1/M2 Linux with /dev/accel/accel0):
# On the measured Linux host, repeat with 4, 2 and 1 threads under the ANE lease:
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 LD_PRELOAD=/usr/lib/libopenblas.so taskset -c 4-7 python3 live_ane_verify.py --pkg artifacts/h13 --backend ane --iters 2681 --out-json replay.json

# Run Neural Conductor SHM + parity + lead-time tests (skips hardware leg cleanly when ANE absent):
(cd .. && python3 -m pytest tests/unit/test_tier2_ane.py)
```

## IOSurface KV handoff probe

This opt-in macOS runner joins a retained prefill program and a Metal
single-query attention consumer in one process. The prefill program writes
dense FP16 `[layer, K/V, head, token, dim]` directly into an IOSurface; the
consumer binds the same surface as a read-only texture. No XKV frames,
KV packing, CPU KV copy, or blit is performed in the shared arm. The producer
must complete before texture use, and the GPU command must complete before the
surface can be reused. It does not attach to an external MLX server or serve
an end-to-end model.

On an arm64 macOS host with a device lease and an Apple toolchain, from this
directory:

```sh
clang -O2 -fobjc-arc -dynamiclib -framework Foundation -framework IOSurface \
  -framework CoreVideo -framework Metal \
  horizon_macos.m kv_handoff_macos.m -o /tmp/kv_handoff.dylib
python3 kv_handoff_bench.py --dylib /tmp/kv_handoff.dylib --quartets 5
```

The harness uses a deterministic hardware projection fixture with changing inputs
and the same Metal attention in both arms. The copied arm moves the exact
KV payload to a second surface before attaching it. A same-process ABBA run
requires bit-identical results and agreement with an independent FP32 reference.
Its report separates prefill, attach, decode and combined time; warmup, parity
checks and initial allocation are outside those samples. The payload byte
counts describe explicit copies, not measured memory-bus traffic.

For offline `splice plan` comparisons, a mode entry is
`{"type":"unified-kv","prefill":"ane","decode":"metal","attach_s":0.001}`.
Supply a calibrated attach time and matching engine costs; the number here is
illustrative. This mode is parity-gated like other splits and is not eligible in
the HTTP router even for loopback endpoints.
