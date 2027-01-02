# NeuralSplice documentation

NeuralSplice sits in front of the inference engines you already run and serves them on one OpenAI-compatible port, `:18092`. It routes each request to the fastest measured path, speeds up decoding with drafts that the real model verifies token for token, and moves a model's working memory between engines when a second GPU or machine can help. Output is identical to the plain engine, not approximately equal.

## Guides

Read them in order the first time. Each page links to the next.

| Guide | What it covers |
|---|---|
| [Quickstart](quickstart.md) | Install, put NeuralSplice in front of an engine, repoint a client, and confirm it is working |
| [Architecture and three-tier control](architecture.md) | The front door, Neural Reflex and Neural Conductor, and how draft, verify and rollback keep output exact |
| [Engine compatibility matrix](engine-compatibility.md) | Which engines have adapters, which are covered by live CI, and what each has been verified to do |
| [SandRunes](sandrunes.md) | Native layer and OECP-1.0 integration, XKV1 state exchange, and the v0.10.3 HTTP fallback |
| [xkv-bridge long context](xkv-bridge-long-context.md) | Prefill on one engine and decode on another: the 16K, 48K and 64K results and how to run the bridge |
| [Neural Conductor](neural-conductor.md) | The optional NPU-side advisor: what it measures, what it advises, and how to turn it on |
| [Benchmarking and parity](benchmarking-and-parity.md) | How results are measured, the current numbers with their receipts, and the Lean 4 and TLA+ proofs |
| [Troubleshooting](troubleshooting.md) | What to check when the door is not ready, drafts are not offered, or tokens differ |

## Find a task

| I want to | Go to |
|---|---|
| Start managed decode | [Quickstart](quickstart.md#four-steps) |
| Confirm the server is offering drafts | [Quickstart](quickstart.md#confirm-it-is-working) |
| Know whether my engine is supported | [Engine compatibility matrix](engine-compatibility.md#the-matrix) |
| Understand why output stays identical | [Architecture](architecture.md#draft-verify-rollback) |
| Speed up long prompts with a second GPU | [xkv-bridge long context](xkv-bridge-long-context.md) |
| Reproduce a number | [Benchmarking and parity](benchmarking-and-parity.md#reproduce) |
| Benchmark vision and audio on a DGX Spark | [ASUS UGen300 experiments](experiments/ugen300-edge-vision-audio.md) |
| Close an RTX 3090 retest report | [RTX 3090 retest workflow](rtx3090-retest.md) |
| Escalate an external RTX 3090 regression | [P0 tracker](rtx3090-retest.md#escalation-ci-opens-the-tracker-and-assigns-p0) |
| Fix something | [Troubleshooting](troubleshooting.md) |

## Reference

| Page | What it covers |
|---|---|
| [Benchmark record](BENCHMARKS.md) | Every measured result with its controls, limits and reproduction commands |
| [Standing service](standing-service.md) | Running the front door as a systemd or launchd service, LiteLLM and OpenAI client setup |
| [Extending NeuralSplice](EXTENDING.md) | The four seams: a new engine, a new KV translator, a new Reflex rule, a new Conductor model |
| [Open Engine Composition Protocol (OECP-1)](standard/README.md) | Proposed vendor-neutral standard (L0–L3) for inference engines to expose discovery, exact verify/rollback, canonical KV/recurrent state transfer, and composable hooks in `main` |
| [Metacontroller formats](metacontroller-formats.md) | Trace, bandit state, hardware profile and checkpoint formats |
| [Engine adapter matrix](../layer-splice/ENGINE-MATRIX.md) | The full per-engine record: adapters, cut-points, receipts and known traps |
| [xkv-bridge](../xkv-bridge/README.md) | The KV wire format, the decode service contract and the transfer cost table |
| [Agent runbook](../AGENTS.md) | The end-to-end setup a coding agent follows |
| [Formal models](../formal/lean/) | The Lean 4 sources |

## Engineering records

These files hold requirements, plans and research notes for the people building NeuralSplice.

- [Requirements](SPLICE-REQUIREMENTS.md), [roadmap](ROADMAP.md) and [backlog](BACKLOG.md).
- [Prior-art survey](prior-art-survey-2026-12-07.md).
- Engine notes: [MTPLX](mtplx-mtp-note.md), [SoloSpec](solospec-note.md), [YASAKANI](yasakani-note.md), [Merlin](target-engine-merlin.md).
- Model notes: [GLM-5.4](glm-5.4-note.md).
- [CloudRift fast stage](cloudrift-fast-stage.md).
