# Open Engine Composition Protocol (OECP-1)

[Documentation home](../README.md) · [Normative Specification](SPEC.md) · [Engine Compatibility Map](ENGINE-COMPATIBILITY.md) · [Adoption Guide & Conformance](ADOPTION-GUIDE.md)

The OpenAI HTTP API standardized how applications send prompts to an inference engine and stream text back. It did not standardize how inference engines cooperate with each other or with external orchestrators.

**OECP-1 (Open Engine Composition Protocol, version 1.0)** fills that gap. It defines a minimal, vendor-neutral, layered contract that any inference engine can implement directly in `main` so orchestrators, routers, speculative-decoding controllers, disaggregated prefill/decode clusters, evaluation harnesses, and multi-accelerator runtimes can compose engines without out-of-tree patches or engine-specific glue.

NeuralSplice is the reference orchestrator for OECP-1, not its owner. Any application or runtime can speak OECP-1 to any conforming engine.

---

## Why OECP-1 exists

Modern local and cluster inference rarely gets peak speed or capacity from one monolithic engine on one accelerator:

- A fast discrete GPU excels at compute-bound long-context prefill, while a high-memory unified-memory machine (such as Apple Silicon) excels at memory-bandwidth-bound decode for 30B–400B models.
- An idle Neural Processing Unit (NPU), Apple Neural Engine (ANE), small GPU, or in-process Multi-Token Prediction (MTP) / DFlash2 head can propose draft tokens while a target engine verifies them in batches.
- Hybrid architectures (such as Qwen3.5/3.8/4, DeepSeek-V3/V4, and Kimi-Linear) mix attention key-value (KV) caches with Gated Delta-Net (GDN), State-Space Model (SSM), short-convolution, or Multi-Head Latent Attention (MLA) state that cannot be truncated like a plain dense KV cache.
- Batched verification on quantized kernels (CUDA MMVQ, FlashAttention, Vulkan, ternary/1-bit weights) can silently diverge from single-token decode due to floating-point reduction order unless exactness bounds are explicitly calibrated and advertised.

Without a shared standard, every orchestrator maintains brittle engine forks, scrapes undocumented `/props` endpoints, guesses KV layouts, and breaks on every upstream release. OECP-1 replaces out-of-tree patches with a small, stable interface inside upstream `main`.

---

## Why inference engine maintainers want to implement OECP-1 in `main`

OECP-1 is designed so that implementing it pays back the engine maintainer directly, even if they never use NeuralSplice:

1. **Free cross-engine speculative decoding and adaptive steering.** Implementing Level 1 lets an engine accept drafts from external accelerators (small GPUs, ANE/NPUs, history drafters) or expose its own MTP/DFlash2/n-gram drafter to external microsecond depth controllers—without the engine having to build and maintain every drafter and controller internally.
2. **Free prefill/decode disaggregation and portable prefix caches.** Implementing Level 2 lets an engine participate in heterogeneous prefill/decode pipelines (for example, CUDA or ROCm prefill handing off to Apple Silicon decode) and shared RAM/SSD prefix pools using one canonical descriptor instead of separate connectors for every router or cache middleware.
3. **A free, standards-backed exactness CI suite.** The single-command conformance suite (`oecp-verify`) tests the three invariants every engine fights internally: `drafted == plain`, `restored == cold`, and `batched == solo`. It catches reduction-order drift, hybrid recurrent-state rollback leaks, and reserved-token mask bugs before users encounter them.
4. **Universal interoperability with zero standalone tax.** OECP-1 is strictly opt-in with zero third-party dependencies. When no orchestrator connects, the engine's standalone serving path runs untouched with zero runtime overhead.
5. **No forced architectural refactoring.** Monolithic or CUDA-graph-captured engines do not need to split layers to be first-class citizens. Levels 0, 1, and 2 operate entirely at whole-model boundaries; mid-layer component hooks live exclusively in optional Level 3.

---

## Layered adoption tiers (L0 → L3)

Engines adopt OECP-1 incrementally. Each tier unlocks a concrete class of capabilities and declares its support explicitly so orchestrators never guess.

| Tier | Name | Typical Delta in `main` | What it unlocks |
|---|---|---:|---|
| **L0** | **Discovery, Identity & Exactness Contract** | ~80–150 LOC | Automatic engine/hardware/model discovery, canonical tokenizer fingerprinting, hybrid state-topology reporting, reference determinism mode, and standardized telemetry. |
| **L1** | **Token Execution, Batched Verify & Transactional Rollback** | ~180–350 LOC | Lossless cross-engine speculative decoding, microsecond external steering over local binary IPC/SHM, transactional KV + recurrent-state rollback, and single-RTT in-process managed rounds (MTP/DFlash2/n-gram). |
| **L2** | **Canonical KV & Recurrent State Transfer** | ~150–350 LOC | Zero-copy local, non-coherent `cxl_shm` (CXL / TB5 RDMA), and streaming cross-host KV/MLA/GDN/SSM handoff, prefill/decode disaggregation across heterogeneous engines, and two-segment prefix deduplication. |
| **L3** | **Composable Component & Feature-Tap Hooks** *(optional)* | ~150–450 LOC | Layer-range splits, sub-layer splits (attention, MLP, shared/routed experts, sampler), explicit residual-stream carrier layouts, hidden-state feature taps for DFlash2/EAGLE/MTP, and projection/expert offload hooks. |

---

## Three-plane architecture

OECP-1 strictly separates control, low-latency decode stepping, and bulk tensor movement so convenience never penalizes decode latency:

```text
+-------------------------------------------------------------------------+
|  Orchestrator / App (NeuralSplice, Router, Eval Harness, Cluster Ctrl)  |
+-------------------+-------------------------+---------------------------+
                    |                         |                           |
     [Control Plane]|        [Fast Decode Plane]         [Bulk Tensor Plane]
     HTTP/JSON      |        C ABI (oecp.h) OR           Zero-copy SHM /
     (TCP or UDS)   |        SPSC SHM (<5 us) OR         memfd / dma-buf /
                    |        UDS Binary Framing          IOSurface / CUDA|HIP IPC /
                    |        (no JSON, no HTTP)          cxl_shm (CXL/TB5 RDMA) /
                    |                                    XKV1 over TCP/RDMA
                    v                         v                           v
+-------------------------------------------------------------------------+
|                    Conforming Inference Engine (main)                   |
|  L0: /.well-known/oecp, /v1/oecp/stats, reference determinism mode      |
|  L1: session, prefill, verify_batch, commit_rewind, draft, managed_round|
|  L2: state_describe, state_export, state_import (KV + MLA + GDN/SSM)    |
|  L3: layer_span, sublayer_parts, tap_layers, offload / prefetch hooks   |
+-------------------------------------------------------------------------+
```

### Five core design invariants

1. **Fail-closed capability honesty.** Every feature is reported as `supported`, `limited` (with explicit bounds), or `absent`. Calling an unadvertised operation returns a structured `OECP_ERR_UNSUPPORTED` error—never a silent fallback.
2. **Exactness is queryable, never assumed.** Every loaded model declares `greedy_batched_exact_max_width` (the maximum verify batch width proven exact against single-row decode), `rollback_exact`, and `kv_import_exact`. If batched verify is only proven exact at width 1, the engine advertises `1` and stays 100% compliant.
3. **Hybrid state is first-class.** Dense attention KV caches, MLA latent caches, and recurrent GDN/SSM/conv states share one unified topology and rollback model. Engines declare their exact rollback strategy (`native_truncate`, `ring_snapshot`, `checkpoint_replay`, or `window_only`) and refuse out-of-range trims loudly.
4. **One round trip for in-process drafters.** Drafters that require internal hidden-state taps or shared caches (MTP/NextN heads, DFlash2, LoRA self-speculation) execute inside the target engine via `managed_round(anchor, max_k)`, keeping orchestrator control while eliminating cross-process activation copies.
5. **Transport-agnostic semantics.** The exact same operations, error codes, and invariants apply whether bound in-process via `oecp.h`, over local SPSC shared memory, over Unix domain sockets, or over HTTP/RDMA.

---

## Document map

- **[Normative Specification (`SPEC.md`)](SPEC.md)** — Complete OECP-1.0 protocol contract: L0–L3 operations, JSON schemas, C99 `oecp.h` ABI, SPSC shared-memory and UDS binary framing, canonical KV/MLA/GDN descriptors, zero-copy tensor handles, component carrier layouts, telemetry, and error codes.
- **[Engine Compatibility Map (`ENGINE-COMPATIBILITY.md`)](ENGINE-COMPATIBILITY.md)** — Code-level audit of `llama.cpp`, `PrismML`, `Strata`, `TensorFold`, `mlx-serve`, `oMLX`, `omarchy-mlx`, `ROCm/plasm`, `vLLM`, and `SGLang`, mapping each engine's existing internal primitives to OECP-1 tiers with LOC estimates and upstream `main` integration paths.
- **[Adoption Guide & Conformance (`ADOPTION-GUIDE.md`)](ADOPTION-GUIDE.md)** — Step-by-step maintainer guide ("Ship L0 in an afternoon"), minimal C99 and Python sketches, the `oecp-verify` conformance and lossless parity test suite, and how NeuralSplice layers automatically on top of any OECP-1 engine with zero patches.
- **[ADR: SubFrame KV Spill & Prefix Store Mapping (`ADR-subframe-kv-spill-prefix-oecp.md`)](ADR-subframe-kv-spill-prefix-oecp.md)** — Maps `jayleaton/subframe`'s swappable KV spill and prefix store Ports & Adapters contract (`KvSpillStore`, `PrefixCache`, `KvSlotExecutor`, opaque `slot_id`) onto OECP-1.0 port boundaries with a prioritized gap list.
