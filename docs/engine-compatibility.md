# Engine compatibility matrix

[Documentation home](README.md) · Previous: [Architecture and three-tier control](architecture.md) · Next: [xkv-bridge long context](xkv-bridge-long-context.md)

NeuralSplice works with an engine in one of two ways. Any engine with an OpenAI-compatible endpoint can sit behind the front door and be routed to. An engine with an adapter can also be split, verified against, or handed a KV cache. This page summarizes which engines have which. The [full adapter matrix](../layer-splice/ENGINE-MATRIX.md) is the per-engine record with cut-points, patches and receipts.

## How to read it

**Status** says whether an adapter exists.

- **Done.** The adapter exists. The Verified column says what its receipt shows.
- **In progress.** The adapter exists and its qualification is not complete.
- **Open.** Discovery or a manifest only. Not runnable as a split.

**Tier** says how it is kept working.

- **Tier 1.** Covered by the live smoke workflow. llama.cpp and omarchy-mlx are required to pass. mlx-serve, vLLM and SGLang must pass when configured.
- **Experimental.** A one-off receipt on named hardware. The adapter exists; that is the whole claim.

## The matrix

| Engine | Platforms | Status | Tier | Verified |
|---|---|---|---|---|
| llama.cpp | CUDA, Vulkan, CPU | Done | Tier 1 | Layer-range and sub-layer splits, KV export and import, draft and verify. Exact batched CUDA verify on Blackwell-class GPUs |
| omarchy-mlx | macOS, Linux on Vulkan | Done | Tier 1 | Layer-range split, and a cross-engine split with llama.cpp |
| mlx-serve | macOS, Metal | Done | Tier 1 | Split parity through the family plugin table, including whole-model bodies |
| vLLM | Linux, CUDA | Done | Tier 1 | Layer-range split |
| SGLang | Linux, CUDA | Done | Tier 1 | Layer-range split with bitwise-equal hidden records |
| ik_llama.cpp | CUDA, CPU | Done | Experimental | Greedy split parity on Qwen3 |
| Ollama | All | Done | Experimental | Greedy split parity on Qwen3 |
| Strata | CUDA | Done | Experimental | RTX 3090 managed decode (`ls-worker-strata-q4` + DFlash2, zero opt-in env vars, warm RAM-locked PLE-Q8): 303.79 vs 138.27 tok/s decode (2.20x) and 280.35 vs 133.22 tok/s pooled HTTP wall (2.10x), 48/48 ABBA legs bit-identical + 12/12 cross-binary FNV-64, live positive-temperature `SEND_LOGITS` fallback verified; GB10 16/16 two-way split and managed NextN decode |
| Betelgeuse | Linux, CUDA (sm_86; sm_120 via source build) | In progress | Experimental | OECP-1 discovery and engine target; own DFlash2 decode 0.94x on an RTX 5060 Ti (byte-identical); the earlier RTX 3090 headline was withdrawn as a cold-paging artifact |
| splash | macOS Metal | Done | Experimental | Qwen3.8-27B split token-identical 8 of 8 on M1 Ultra |
| sandrune | Apple Silicon Linux, Vulkan | Done | Experimental | Layer-range and component splits, 8 of 8 greedy |
| Phosphene | macOS Apple Silicon | Done | Experimental | Layer-range and component splits, 8 of 8 greedy |
| emmy | Linux, CUDA | Done | Experimental | Bitwise-equal hidden states 12 of 12 |
| mlx and mlx-lm | macOS Metal, Linux | In progress | Experimental | |
| oMLX | macOS | In progress | Experimental | |
| TensorFold | macOS Metal, Linux CUDA, ROCm/HIP, Vulkan | Live discovery + speculation delegation | v1.4.7+ | Live `/health`, `/v1/status`, `/v1/myelin/status`, `/metrics` capability probe (`--myelin`, `--myelin-day0`, `LBF11`, native MTP/DFlash2, prefix caching, `spec_arbiter`, `auto_serve_tuner`); the router gates external SpecFabric layering on active native speculation (zero double-speculation); prefix-cache/autotuner findings are advisory via `/v1/splice/status`; native Qwen3.5 Metal LSP1 manifest |
| nanoattention | macOS Metal | In progress | Experimental | Partial forward, draft, transactional rewind, validated KV |
| omarchy-ane | Apple Silicon Linux | In progress | Experimental | |
| sushi | macOS | Open | Experimental | Capability manifest |
| MTPLX | macOS Apple Silicon | Open | Experimental | Discovery only. Speculation stays inside the engine |
| SoloSpec | NVIDIA GB200-class | Open | Experimental | Discovery only |
| Lemonade | Linux/Windows on Radeon Vulkan/ROCm GPUs + Ryzen AI NPU (XDNA2) | Open | Experimental | Discovery + live capability metadata: `/v1/system-info` gfx targets, NPU family and per-recipe Vulkan/ROCm backend states, health-checked and receipted (G64). No split adapter; speculation path unknown |

## Three things the matrix does not say

**Split parity is not speculative-verify parity.** A model that splits cleanly across two engines has shown that hidden states cross the boundary intact. It has not shown that batched verification is exact. Verification is qualified separately, per backend and per model shape.

**An adapter is not a speedup.** A working adapter means the engine can take part in a plan. Whether mixing engines is faster is a measurement the planner makes on your hardware, and it routes to a single engine whenever that is faster.

**Parity is compared within a backend.** Two different backends can pick different tokens at a near-tie in bf16. Correctness receipts compare a split against the same backend's whole-model run.

## Can I split a model across GPUs?

| Goal | What the engines must provide |
|---|---|
| Shard a layer across GPUs today | Run one TP-capable engine behind `:18092`. Configure ranks in that engine, not in the router. |
| Prefill on one engine, decode on another | OECP-1 L2 state export and import with compatible KV and, where applicable, recurrent GDN state. |
| Divide the forward pass | OECP-1 L3 `layer_span` for contiguous layers or `sublayer_parts` for named components, with matching activation layouts. |
| Shard the same layer across independent engines over RDMA | Not supported by OECP-1. A fast link alone supplies neither synchronized per-layer collectives nor deterministic reduction order. |

Check `models[i].parallelism` on `GET /.well-known/oecp`. For example,
`{"tp_size":4,"vendors":["nvidia"],"exactness_scope":"engine"}` describes
four ranks under one engine. Compare against that group's own reference,
not a one-GPU baseline. An absent descriptor means unknown; `unverified`
does not certify parity. A vendor list is not a cross-vendor compatibility
claim. See [where TP lives](architecture.md#where-tensor-parallelism-lives).

## Exact batched verify

Batched verification is the step that turns accepted drafts into saved forward passes, so it is admitted only where it has been shown bit-exact.

| Requirement | Supported |
|---|---|
| GPU | One NVIDIA Blackwell-class GPU or a GB10 (DGX Spark) |
| Backend | llama.cpp CUDA at the pinned revision with `llama-cuda-verify.patch`, in a checkout separate from your reference server |
| Dense models | Qwen3 in Q4_K_M with 8 KV heads and 128-wide keys and values |
| MoE models | Qwen4-exp such as Qwen4-35B-A3B, in Q4_K_M, Q3_K_S and IQ2_XS mixes |
| Hybrid models | Qwen3.5 / 3.8 gated delta-net trunks such as Qwen3.8-27B, with a drafter and F16 KV. The worker checks them at startup; no receipt covers them yet |
| Context | 259 tokens or larger |

Run the check for each target before relying on it. It must report every row identical:

```sh
make -C layer-splice/native ls-worker-llamacpp test_cuda_verify
layer-splice/native/test_cuda_verify "$TARGET"
```

Anything outside this table, or a failed check, keeps verification at width 1. That is slower and still exact. The [benchmark record](BENCHMARKS.md#verify) has the full admission rules, and the [agent runbook](../AGENTS.md#blackwell-verification) has the build commands.

## Model families

The llama.cpp patch declares 17 architectures with layer-range and sub-layer cuts, plus two with range-only cuts (Qwen4-exp and Inkling-2). Declared is not the same as verified: each family is qualified by its own parity receipt, listed in the [full adapter matrix](../layer-splice/ENGINE-MATRIX.md).

Hybrid models that keep recurrent state beside the KV cache are carried by xkv-bridge for the Qwen3.5 gated delta-net family. See [xkv-bridge long context](xkv-bridge-long-context.md#what-crosses-the-wire).

### Whole-model routing

`python -m layersplice.auto_router --model PATH --json` inspects a local GGUF or Hugging Face directory. The following profiles describe the **text trunk**, not the vision encoder or auxiliary prediction weights.

| Release | Routing ID | Geometry and format |
|---|---|---|
| [Meta Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/config.json) | `muse_glimmer` | HF `muse_glimmer_text` or GGUF `muse-glimmer`. 52 dense layers: 39 sliding-window, 13 global NoPE. The five-layer DFlash2 drafter is separate. |
| [Mistral 5 Nano](https://huggingface.co/antirez/mistral-5-nano-gguf) | `mistral5` | GDP, squared ReLU, MXFP4 routed experts and Tekken. DwarfStar GGUF counts 44 blocks, excluding MTP. This format is profile-only, not a llama.cpp pack. |
| [NemoChonk-Nano-95B-A7B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/params.json) | `nemochonk` | The same Nano checkpoint has 72 source slots. llama.cpp folds them into 40 mixers (32 GDP, 8 MQA/NoPE with DSA), with 28 MoE and four dense FFNs. MXFP4 experts use a latent projection. MTP-2 and external DFlash2 are distinct candidates. |
| [NVIDIA Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/main/config.json) | `nemotron_cascade3` | 52 layers: 23 Mamba-2, six attention, 23 MoE. Keep `Cascade-3` in the model path or metadata to distinguish it from other `nemotron_h` / `nemotron_h_moe` packs. |

Recognition is not a parity receipt. The router considers whole-model llama.cpp workers for compatible GGUFs and the whole-model oMLX worker for compatible HF conversions. The installed engine must support the pack. Native Mistral `params.json` directories are profile-only. The router refuses unqualified layer splits and replays on alternate-target switches instead of reusing KV.

### DFlash2 discovery

For GGUF targets `qwen4exp`, `inkling2`, `muse_glimmer`, `nemochonk` and `glm5_next`, `splice up` looks for `DFlash2` or `DFlash-2` GGUFs beside the model and in configured model roots. It prefers Q8_0 among compatible files. `LS_DFLASH2_DRAFT=/path/to/draft.gguf` pins one candidate; an invalid pin disables discovery. Explicit draft flags take precedence.

Use the drafter trained for that exact target. The launcher checks architecture, hidden width, target taps, vocabulary size when present and conflicting family labels. These checks cannot prove training provenance. The automatic managed arm must still beat the native baseline with identical token IDs. No additional batched-verify or speedup claim follows from discovery.

## What fits my hardware

```sh
splice probe-host            # this machine's GPUs and NPUs
splice engines recommend     # engines this hardware is missing, ranked against the verified matrix
```

Recommendations install nothing. `splice engines install` is the explicit opt-in;
`splice engines install --auto` is the hands-off form — it installs the top
auto-installable recommendation without prompting and moves to the next
candidate when one cannot install.

## Add an engine

A new engine joins through the `lsp1` shared-memory ABI. It reports a capability manifest naming the cut-points it implements, and it earns its row with a parity receipt against its own whole-model run. [Extending NeuralSplice](EXTENDING.md) has the steps.
