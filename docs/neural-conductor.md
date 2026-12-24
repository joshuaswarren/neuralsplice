# Neural Conductor

[Documentation home](README.md) · Previous: [xkv-bridge long context](xkv-bridge-long-context.md) · Next: [Benchmarking and parity](benchmarking-and-parity.md)

The Neural Conductor is the optional third tier of control: an advisor that watches the machine NeuralSplice lands on and recommends how hard to work, rather than deciding for the request. It is experimental, and it is off unless you turn it on.

## What it measures

On the first `splice serve`, before the model loads, NeuralSplice profiles the host:

- the chip (an Apple chip's family and tier, as the system names it) and the accelerators it has, with each GPU's memory, CUDA compute capability or core count, and the Neural Engine,
- the RAM size and sustained RAM read bandwidth,
- storage sequential and random read speed,
- the live power mode and whether the OS is throttling it for heat.

Those numbers set where the KV cache spills from RAM to SSD: a fast SSD admits the spill earlier, a slow one is held back until pressure forces it, and on battery the spill is deferred because the I/O costs energy. The profile is cached and re-read in place when the power mode changes during serving.

The Conductor adds a second, slower view on top: it polls host signals — RAM and SSD bandwidth under load, power mode — and feeds them into the spill policy and the draft policy, so the door adapts to a machine that is busy or on battery instead of serving one fixed plan.

## Re-measure a machine that changed

The host is profiled once, on first serve. After a hardware change (a new disk, an eGPU, a different power source), measure again:

```sh
splice tune
```

It probes the GPU and NPU inventory, RAM read bandwidth, storage read speed, the power mode and the thermal state, replaces this machine's profile, and tells every running door to re-read it in place. No restart, and no request is dropped. A quantity it cannot measure is printed as unmeasured with the reason.

The profile carries a hardware signature: the CPU, the RAM size and every accelerator with its memory, compute capability and core count. Power, thermal state and measured bandwidth are left out, because they change from run to run on the same machine. `splice tune` names any launch decision (below) that was measured on other hardware.

## The launch decision it keeps

`splice serve MODEL` measures every way it can serve the model before it serves: each native llama-server arm, the routing door and, where a drafter is on disk, managed decode. It starts the fastest arm that is token-identical to the native greedy reference, and falls back to native otherwise. When every arm was measured, the Conductor records that decision for this machine and model: the arm, the native reference token IDs and the measured speeds.

On the next start only the recorded native reference and the recorded arm are measured. The arm serves when both still reproduce the recorded token IDs exactly, a door or managed arm still beats native as measured now, and the arm is no more than 10% slower than recorded. Anything else rolls the decision back: the record keeps it in its history with the reason, and every arm is measured again. Each start reads the hardware inventory, so a decision is never replayed on other hardware, even when `splice tune` was not run, and never after the model, the door or any engine binary changed.

```sh
splice tune --model MODEL.gguf     # measure every arm for `splice up MODEL.gguf` now and record the winner
splice up MODEL.gguf --retune      # measure every arm again before serving
```

## What survives a restart

Learned state is kept per machine and per model under `~/.local/state/neuralsplice` (or `$SPLICE_STATE_DIR`): the Neural Reflex policy (the `online` bandit, or the `adaptive` policy's round costs and acceptance, each in its own file), the engine router's bandit, the host profile and the launch decision. Every file carries a schema version and is replaced whole, never edited in place; the Reflex policy and the router bandit are saved after every request. A state file from another version or policy, a truncated one or one with impossible values is ignored: that controller starts cold and its next save replaces the file. A host profile the door cannot read leaves the host unprofiled. `--no-persist-state` or `SPLICE_NO_PERSIST=1` turns persistence off.

## What it can and cannot do

- Advice is advisory. Missing, stale or torn advice is ignored, so the Conductor can never stall decoding.
- It never changes a token. Draft proposals still go through verification by the target model, and every speedup still passes the parity gate.
- Nothing is estimated. A quantity that cannot be measured is recorded as unmeasured, and an unmeasured host is priced the same as an unprofiled one.

## Turn it on

```sh
splice serve --metacontroller online --meta-max-k 3 MODEL.gguf
```

`--metacontroller online` lets the in-process controller choose how many tokens to draft each round, up to `--meta-max-k`. Add the advisory worker to let the Conductor steer from a separate process over a shared-memory channel; each leg reports `tier2_polls`, `tier2_overrides` and `tier2_stale` in the stats endpoint so you can see how much the advisor actually changed. An override count of zero means the advisor agreed with the default policy on every poll.

`--metacontroller adaptive` chooses the depth from what it measures rather than from a bandit, and is what `splice serve` uses with a draft model unless you name a controller. Each round it compares the tokens a K-draft round should emit per measured millisecond, given this request's draft acceptance, with a plain single-token step. A request whose drafts keep failing switches to plain decoding and probes again at growing intervals; a continuation found in the prompt is drafted for free while it keeps being accepted. The round costs and the acceptance it learns are kept per machine and model, so a restarted door starts calibrated. The advisory worker needs `on` or `online`.

Check it with:

```sh
curl -fsS http://127.0.0.1:18092/v1/splice/stats
```

## Where to go next

- [Benchmarking and parity](benchmarking-and-parity.md): how the Conductor's effect is measured.
- [Troubleshooting](troubleshooting.md): when drafts are not offered.
