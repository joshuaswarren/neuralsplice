# SandRunes backend

[Documentation home](README.md) · [Engine matrix](engine-compatibility.md) · [OECP-1.0 specification](standard/SPEC.md)

[SandRunes](https://github.com/KyaniteLabs/SandRunes) is a GGUF inference backend. Choose the transport by capability, not by version string: a native-capable build can still report `engine.version: "0.10.3"` in its HTTP metadata.

| Path | What it supports | Status |
|---|---|---|
| SandRunes `v0.10.3` | OpenAI-compatible HTTP and same-engine prefix reuse via `/completion` | Released fallback; no native OECP discovery or session ABI |
| SandRunes native-capable source | `llama_ls_*` layer/component cuts and per-layer KV access; OECP-1.0 HTTP discovery and local C/UDS sessions | [Upstream integration](https://github.com/KyaniteLabs/SandRunes/pull/395); [source pin](https://github.com/KyaniteLabs/SandRunes/commit/0344df2a87715b1e653ce358f9a6d0204f3f01ef) |
| NeuralSplice native worker | `ls-worker-sandrunes`: LSP1 or a dedicated OECP binary session | [Worker changes under review](https://github.com/joshuaswarren/neuralsplice/commit/c421e86f10bf1a15d714794a29c4016407ffda3e); not a released NeuralSplice path |

## v0.10.3 HTTP fallback

Start an existing [v0.10.3 server](https://github.com/KyaniteLabs/SandRunes/releases/tag/v0.10.3) on loopback with your GGUF, or use one you already run. Check its model ID and restrict discovery to that endpoint:

```sh
curl -fsS http://127.0.0.1:8080/v1/models
splice up --endpoints http://127.0.0.1:8080
```

With the routing door on its default port, point OpenAI clients at `http://127.0.0.1:18092/v1`. HTTP forwarding to SandRunes does not let NeuralSplice verify drafts or access the engine's KV. Check the startup mode and `/v1/splice/stats` as in the [quickstart](quickstart.md#confirm-it-is-working). A missing OECP endpoint on this release is expected. The old `sandrune-ls-partial.patch` is a separate split experiment, not required for HTTP and not qualified against this release.

## Native layer and OECP integration

- **`llama_ls_*`** is the C layer-splice surface in `libllama`: layer ranges (`llama_ls_set_layer_range`), component selection (`llama_ls_set_parts`), architecture-specific split support and per-layer KV shape/read/write. Query split support for the loaded model before choosing a cut. No legacy patch is needed.
- **HTTP L0 discovery** is `GET /.well-known/oecp` (also `GET /v1/oecp/capabilities`). Look for `oecp_version: "1.0"`, `engine.name: "sandrune"` and `supported_levels: [0]`. These endpoints do not expose binary sessions or state import/export.
- **Local L0/L1 sessions** use `llama_oecp_*` and `uds_bin`. On a checkout with the worker changes, link `ls-worker-sandrunes` against matching SandRunes headers and shared libraries (`SANDRUNE_SRC` and `SANDRUNE_BUILD` in the native Makefile). An existing binary prints `sandrunes-abi:1` for `--sandrunes-abi` without loading a model. A supervisor passes a connected `AF_UNIX/SOCK_STREAM` descriptor to `--oecp-fd`; the worker is not a listener. That flag excludes LSP1 channels, layer cuts and drafters. The worker's OECP mode uses exact verify width 1; do not assume wider verification, arbitrary rollback depth, or concurrent sessions.

The legacy [R8 receipt](../layer-splice/receipts/sandrune-parity.json) checks 8/8 greedy tokens on each of three split arms on CPU. It does not qualify the new worker for accelerated managed decode. That claim requires a separate receipt with positive offered and accepted drafts and lossless token parity.

## XKV1 state exchange

[XKV1](../xkv-bridge/README.md) is the canonical bulk-state format, separate from the OECP control protocol and same-worker prefix reuse. SandRunes has separate [XKV1 and `cxl_shm` tooling](https://github.com/KyaniteLabs/SandRunes/pull/394). A shared-memory slot can carry a framed XKV1 stream; carrier and codec interoperability does not prove a live model can continue from imported state. The native L1 UDS handler does **not** implement `STATE_EXPORT` or `STATE_IMPORT`.

Only hand off on a path that advertises state transfer and validates compatible model/tokenizer identity, positions and RoPE, KV layout/precision, and any recurrent state. Reject unqualified imports and prefill locally instead. Compare greedy token IDs against a forced-fresh run before claiming exact handoff. See [long-context handoff](xkv-bridge-long-context.md) for measured paths; those numbers are not SandRunes results.
