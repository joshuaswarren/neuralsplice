# OECP-1 Engine Compatibility & Upstream `main` Adoption Map

[Standard overview](README.md) · [Normative Specification](SPEC.md) · [Adoption Guide & Conformance](ADOPTION-GUIDE.md)

OECP-1 was designed directly from the internal codebases of the inference engines used in local and heterogeneous clusters—not from an abstract whiteboard. Every engine audited below already contains **70%–90%** of the internal machinery needed for Levels 0–2. What is missing is a small, uniform surface in upstream `main`.

---

## Executive summary table

| Engine | Language / Backends | Best First Target in `main` | L0 Delta | L1 Delta | L2 Delta | L3 Optional? | Natural Rollback Strategy |
|---|---|---|---:|---:|---:|---|---|
| **llama.cpp** | C/C++ (CUDA, Vulkan, Metal, CPU) | L0 + L1 + L2 | ~120 LOC | ~280 LOC | ~250 LOC | Optional (already proven in patch) | `native_truncate` (dense) / `checkpoint_replay` or `ring_snapshot` (hybrid GDN/SSM) |
| **PrismML** | C/C++ (`llama.cpp` `prism` fork, PTQ1_0) | L0 + L1 | ~100 LOC | ~220 LOC | ~200 LOC | Optional | Same as `llama.cpp`; advertises `max_exact_width=1` until ternary batched GEMV passes calibration |
| **Strata** | C++/CUDA (Qwen4-exp, Inkling, Hy4) | L0 + L1 (`managed_round`) | ~100 LOC | ~200 LOC | ~300 LOC | Built-in `set_stage` (`hyper_connection`) | `window_only` (native `Verifier::commit` + in-process `MtpDrafter`) |
| **TensorFold** | Zig (Metal, CUDA, HIP/ROCm, Vulkan, XPU, ANE) | L0 + L1 + L2 | ~90 LOC | ~220 LOC | ~220 LOC | Proven (`runSlice`, `residual_flat`) | `native_truncate` (`kv_pool`) + `checkpoint_replay` (`core/checkpoint` / `dflash_checkpoint`) |
| **mlx-serve** | Zig/C (macOS Metal, ANE) | L0 + L1 + L2 | ~80 LOC | ~180 LOC | ~220 LOC | Built-in `LayerSpan` + `dflash_capture` | `native_truncate` + `SSMCheckpoint` (`checkpoint_replay` / `ring_snapshot`) |
| **oMLX** | Python/MLX (macOS Metal) | L0 + L1 + L2 | ~100 LOC | ~250 LOC | ~180 LOC | Optional | `KVCache.trim` + `BoundarySnapshotStore` + `processing_sampler` snapshots |
| **omarchy-mlx** | Python/C++ MLX (macOS Metal + Linux Vulkan) | L0 + L1 + L2 + L3 | ~90 LOC | ~200 LOC | ~150 LOC | Already proven (`worker_mlx`) | `KVCache.trim` + `_UntrimLedger` (`ArraysCache` snapshots) |
| **ROCm/plasm** | C/HIP/ASM (`/dev/kfd`, AMD RDNA4/CDNA) | L0 + L1 (`managed_round`) + L2 | ~100 LOC | ~220 LOC | ~250 LOC | **Skip L3** (monolithic ASM) | `window_only` or `native_truncate` inside DFlash2 block verify |
| **vLLM** | Python/CUDA (v1 engine) | L0 + L2 (`KVConnector`) + L1 | ~100 LOC | ~280 LOC | ~150 LOC | Optional (`residual_split_pair`) | `native_truncate` (paged block table / slot refcounts) |
| **SGLang** | Python/CUDA (`ModelRunner` + `RadixCache`) | L0 + L1 + L2 | ~100 LOC | ~260 LOC | ~180 LOC | Built-in `ReplayHandoff` (`residual_split_pair`) | `native_truncate` (`RadixCache` prefix tree) |
| **Betelgeuse** | C++ (`llama.cpp` fork, CUDA SM86 Tier-1) | L0 + L1 + L2 (BasinKV-aware) | ~120 LOC | ~280 LOC | ~250 LOC | Optional | Same as `llama.cpp`; BasinKV host tier needs explicit residency metadata on export |

---

## Detailed engine-by-engine audit

### 1. `llama.cpp` (`ggml-org/llama.cpp`)

**Existing internal primitives:**
- **Control & identity:** `tools/server/server.cpp` exposes `/health`, `/props`, `/metrics`, `/v1/models`, `/tokenize`, `/detokenize`, `/slots`.
- **Execution & verify:** `llama_decode()`, `llama_get_logits_ith()`, and `common/speculative.{h,cpp}` (`common_speculative_init`, `common_speculative_process`, `common_speculative_draft`, `common_speculative_accept`) covering n-gram, external draft models, MTP, and in-process DFlash2 hidden-state taps.
- **State & rollback:** `llama_memory_seq_rm()` (O(1) dense KV trim), `llama_model_is_recurrent()`, `llama_model_is_hybrid()`, and `llama_state_seq_get_data()` / `llama_state_seq_set_data()` (full sequence snapshot/restore for hybrid GDN/SSM models).
- **KV layout:** `src/llama-kv-cache.cpp` (`state_write_data`) stores `v_trans`, `n_layer`, `n_rot_k`, `n_rot_v`, plus `ggml_llama_permuted` K order for Llama-family converters and Walsh-Hadamard rotation on quantized KV (`Q8_0`/`Q4_0`).

**Why out-of-tree patches hurt today:**
NeuralSplice currently maintains two large patches (`llama-ls-partial.patch` across 33 files and `llama-cuda-verify.patch` across 19 files) to obtain partial graphs, deterministic batched CUDA/Vulkan verify, and per-layer KV export. Forks such as `PrismML` and `ik_llama.cpp` diverge in those exact files.

**Exact OECP-1 path in upstream `main`:**
- **L0 (~120 LOC):** Add `GET /.well-known/oecp` in `tools/server/server-http.cpp` backed by existing `llama_model` metadata (`n_layer`, `n_embd`, `n_head_kv`, `rope_type`, `llama_model_is_hybrid`), `OECP_VOCAB_PROBE_V1` fingerprint, and runtime exactness self-calibration.
- **L1 (~280 LOC):** Ship an opt-in CMake module (`-DLLAMA_OECP=ON`) exposing `oecp.h` and a `uds_bin` / `shm_spsc` session endpoint over `libllama` + `libcommon`:
  - `verify_batch` + `commit_rewind` using `llama_memory_seq_rm` (dense) and snapshot+replay or fixed `rs_replay` ring (hybrid GDN).
  - `managed_round` wrapping `common_speculative_*` (`ngram`, `draft-model`, `draft-mtp`, `draft-dflash2`) with zero cross-process tap copies.
  - Startup calibration checks `W=2, 4, 8` against `W=1` serial decode and reports the exact `greedy_batched_exact_max_width` honestly (`1` on backends where MMVQ/fattn reduction order differs; `4`/`8` where deterministic reduction holds).
- **L2 (~250 LOC):** Expose per-layer K/V + recurrent-state read/write helper functions in `llama.h` carrying explicit `{dim_order, n_rot_k, n_rot_v, v_trans}` metadata instead of only the opaque `io_magic = 0xaf143cd8` blob.
- **L3 (~400 LOC, optional):** Optional `layer_lo`/`layer_hi` and `tap_layers` parameters in `llm_graph_context`.

---

### 2. `PrismML` (`PrismML-Eng/llama.cpp`, `prism` branch)

**Existing internal primitives:**
- Inherits `llama.cpp`'s C API (`llama_decode`, `llama_memory_seq_rm`, `llama_state_seq_*`, `common_speculative_*`) and adds ultra-low-bit ternary/1-bit `PTQ1_0` weight quantization kernels (e.g., Ternary-Bonsai-2.5-27B).
- Already proven token-identical (192/192 IDs) through managed decode rounds at width 1.

**Exact gaps & why OECP-1 solves a real maintenance bottleneck:**
- The `prism` branch diverges from upstream `llama.cpp` in 7 core files (`mmvq.cu`, `llama-context.cpp`, `llama-graph.{cpp,h}`, `llama-memory-recurrent.{cpp,h}`, `delta-net-base.cpp`), causing out-of-tree patches to fail on rebase.
- Batched `PTQ1_0` kernels currently show row-reduction differences at `W > 1` on hybrid models.

**Exact OECP-1 path in `prism` `main`:**
- **L0 (~100 LOC):** Reuse the `llama.cpp` OECP L0 handler, reporting `weight_quant: "PTQ1_0"` and startup-calibrated `greedy_batched_exact_max_width: 1` (fail-closed, 100% compliant).
- **L1 (~220 LOC):** Share the `oecp_llama` L1 binary session shim. As soon as PrismML's batched ternary CUDA kernels pass `oecp-verify` at `W=4` or `W=8`, `greedy_batched_exact_max_width` flips automatically with zero orchestrator changes.
- **L2 (~200 LOC):** `PTQ1_0` applies to weights, while KV caches remain standard FP16/BF16/Q8_0—so L2 immediately enables pairing a PrismML ternary decode node with any FP16/FP8 prefill engine.

---

### 3. `Strata` (`Niko1221/Strata`)

**Existing internal primitives:**
- **Stage execution already in `main`:** `Verifier::set_stage(layer_begin, layer_end, handoff_in, handoff_out)` and `Verifier::set_handoff_rows()` (`include/strata/core/verify.hpp`) already support contiguous layer splits with verified 16/16 token-identical 2-stage parity.
- **Native speculation already in `main`:** `strata::core::MtpDrafter` (`include/strata/core/mtp.hpp`), `Verifier::final_R_all()`, `Verifier::commit()`, and `src/core/dflash2.cpp`.
- **Expert & cache infrastructure:** GPU `ExpertCache` + CPU doorbell `ExpertPool` (`expert_source.hpp`), paged `QsaState` (QSA/GDN hybrid), and `hy4flash_gguf/kv_cache.hpp` (MLA compressed latent `kv_cmpr` + `k_pe`).

**Exact gaps:**
- `CMakeLists.txt` produces executables rather than a linkable `strata_engine` library.
- No HTTP capability discovery endpoint or external binary session interface.
- `Verifier::commit` rolls back cleanly within the tentative verify window, while deeper rollbacks across GDN recurrence are unsupported (`window_only`).
- Quantized KV (`int8`, `q4_0` Hadamard, Inkling per-position-head FP8) layouts are internal to CUDA kernels.

**Exact OECP-1 path in upstream `main`:**
- **L0 (~100 LOC):** Add `GET /.well-known/oecp` and C ABI `oecp_get_capabilities_json()` reporting `native_drafters: ["mtp_nextn", "dflash2"]`, `rollback_strategy: "window_only"`, `state_topology` (QSA + GDN or `mla_latent`), and `carrier_layout: "hyper_connection"` (`hc*n_embd + n_embd + hc`).
- **L1 (~200 LOC):** Add a `strata_engine` library target and expose `managed_round` directly over `MtpDrafter` + `Verifier::commit` (completely avoiding foreign-cache GDN trimming!) plus `verify_batch` + window-bounded `commit_rewind` (returning `OECP_ERR_ROLLBACK_RANGE` on deeper trims).
- **L2 (~300 LOC):** Export/import FP16 paged `QsaState` + GDN recurrent tensors and `hy4flash` `mla_latent` (`kv_cmpr`, `k_pe`); dequantize or refuse proprietary quantized KV modes explicitly.
- **L3 (~250 LOC, optional):** Bind existing `Verifier::set_stage` directly to `layer_span` (`carrier_layout: "hyper_connection"`), and bind `ExpertCache` hot-expert loading to `expert_prefetch_hint`.

---

### 4. `TensorFold` (`ashhart/TensorFold`)

**Existing internal primitives:**
- **Multi-backend native Zig engine:** Supports Metal (macOS), CUDA (NVIDIA), HIP/ROCm (AMD), Vulkan (Linux/Apple Silicon/AMD/Intel), XPU (Intel), and ANE (`zig/src/accel/ane.zig`) across 40+ model families (`qwen3`, `qwen3_5`, `qwen4`, `deepseek_v41`, `hy4_flash`, `glm`, `glm_dsa`, `inkling2`, `kimi_k3`, `minimax_m3`, `lfm2`/`lfm3`, `gemma4`, `llama`, `dflash`, `flashnext`).
- **Control & reference mode:** `zig/src/server/routes.zig` and `zig/src/server/router/front.zig` serve `/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/recall`, `/score`, and `/rerank`, with structured hardware/model inspection (`zig/src/cli/info.zig`, `benchmark_receipt.zig`) and `--policy kernels=reference`.
- **Native speculation & exactness contracts:** Built-in MTP (`--mtp-drafts`, `--mtp-confidence`), DFlash (`zig/src/families/dflash/`, `zig/src/core/dflash_checkpoint.zig`), `zig/src/core/draft_ops.zig` (explicit rounding boundaries), `draft_sources.zig`, `draft_depth.zig`, and per-family exactness records (`zig/src/core/contract/`).
- **Paged KV, hybrid GDN/MLA, and checkpointing:** `zig/src/core/kv_pool.zig`, `kv_ledger.zig` (byte/page admission ledger), `kv_classes.zig`, `checkpoint.zig` / `checkpoint_cache.zig` / `checkpoint_file_cache.zig` / `cluster/checkpoint.zig` (`--checkpoint-slots`, `--spill-gib`, `--kv-cache fp8`), and per-block hybrid state commits (`families/qwen3_5/state.zig` storing paged KV + GDN `delta.recurrence` and `delta.conv`).
- **Proven partial-forward seam:** `tensorfold-ls-partial.patch` (`runSlice`, `Cache.commitRange`, `libtf_ls.a`) + `ls_tensorfold.zig` already proved lossless BF16 residual-stream handoff (`residual_flat`) and mixer/MLP sub-block splits on Qwen3.5 Metal.

**Exact gaps:**
- No `GET /.well-known/oecp` capability endpoint or external `uds_bin`/`shm_spsc` token-step session interface (forcing `tensorfold-ls-partial.patch` out of tree).
- `ls_tensorfold.zig` currently covers Qwen3.5 Metal only and leaves TensorFold's built-in MTP/DFlash drafters unwired.

**Exact OECP-1 path in upstream `ashhart/TensorFold` `main`:**
- **L0 (~90 LOC):** Add `GET /.well-known/oecp` and `GET /v1/oecp/stats` in `zig/src/server/routes.zig` (and `router/front.zig`) backed by existing `cli/info.zig`, `kv_ledger.zig`, `OECP_VOCAB_PROBE_V1`, and `--policy kernels=reference` for reference determinism mode.
- **L1 (~220 LOC):** Ship an opt-in Zig `oecp` UDS/SHM session worker target in `build.zig` wrapping `verify_batch`, `commit_rewind` (`kv_pool` + `core/checkpoint.zig` / `dflash_checkpoint.zig` for hybrid GDN/SSM), and `managed_round` over TensorFold's built-in MTP (`--mtp-drafts`) and DFlash drafters—covering Metal, CUDA, Vulkan, HIP, and XPU through one uniform seam.
- **L2 (~220 LOC):** Bridge `core/kv_pool.zig` + `core/checkpoint.zig` (paged KV + GDN `recurrence`/`conv` + `hy4_flash`/`deepseek_v41` MLA latent caches) to `OecpStateDescriptor` over `macos_iosurface`/`cuda_ipc`/`hip_ipc`/`posix_shm` and `XKV1` TCP/RDMA.
- **L3 (~200 LOC, optional):** Upstream `runSlice` + `Cache.commitRange` onto OECP-1 `layer_span` + `sublayer_parts` (`carrier_layout: "residual_flat"`) and expose `accel/ane.zig` as `prefill_projection_offload`.

---

### 5. `mlx-serve` (`ddalcu/mlx-serve`)

**Existing internal primitives:**
`mlx-serve` is already structurally aligned with OECP-1:
- **Versioned C ABI:** `src/abi/engine.zig` and `src/abi/plugin.zig` already use `size`-prefixed `extern struct`s, explicit `Caps` bitmasks, and named `Verdict` refusals.
- **Explicit exactness contracts:** `abi.plugin.Caps` already tracks `exact_drafted`, `exact_resumed`, `exact_concurrent`, `verify_truncates`, `dflash_capture`, `spec_rollback`, and `ane_prefill`.
- **Reference determinism mode:** `abi.engine.Request` already has `no_drafts: bool` and `CacheHint.cold: bool`.
- **Hybrid state checkpoints:** `src/engines/mlx/ssm/checkpoint.zig` (`SSMCheckpoint`, `captureSsmCheckpoint`, `ssmRestore`) handles GDN conv + delta + PLE conv + QSA history checkpoints with materialized ownership.
- **Exact verify argmax:** `src/engines/mlx/spec/verify.zig` (`CommittedArgmax`, `verifyArgmax`) enforces reserved-ID masking and release-checked `specDecodeUnsupported` guards.
- **Component seams:** Family plugin tables expose `LayerSpan`, `Forward.capture_layers`, and `Embed`/`Norm`/`Mixer`/`Mlp`/`Seam`/`Head` blocks.

**Exact gaps:**
- `abi/engine.zig` is request-level (`submit`/`Event`), not token-step composition (`verify_batch`/`commit_rewind`/`managed_round`).
- No `/.well-known/oecp` HTTP endpoint or `uds_bin`/`shm_spsc` external session loop (requiring out-of-tree `mlx-serve-ls.patch`).

**Exact OECP-1 path in upstream `main`:**
- **L0 (~80 LOC):** Serialize existing `abi.engine.Info` + `abi.plugin.Caps` directly to `GET /.well-known/oecp` (`exact_drafted` -> `greedy_batched_exact_max_width`, `exact_resumed` -> `rollback_exact`).
- **L1 (~180 LOC):** Expose `uds_bin` / `shm_spsc` OECP session loop driving existing `verifyArgmax`, `KVCache.trim`, `captureSsmCheckpoint`/`ssmRestore`, and native MTP/PLD/DFlash2 `managed_round`.
- **L2 (~220 LOC):** Bridge `KVCache` + `SSMCheckpoint` to `OecpStateDescriptor` over `macos_iosurface` / `posix_shm` (zero-copy on Apple Silicon unified memory) and `XKV1` TCP.
- **L3 (~200 LOC, optional):** Expose existing `LayerSpan`, `dflash_capture` (`tap_layers`), and `ane_prefill` (`prefill_projection_offload`) through OECP-1 L3 handles.

---

### 6. `oMLX` (`jundot/omlx`)

**Existing internal primitives:**
- **Rich HTTP control plane:** `omlx/server.py` already serves `/health`, `/api/status`, `/v1/models/status`, `/tokenize`, `/detokenize`, `/v1/completions`, `/v1/chat/completions`, `/v1/responses`.
- **Paged KV + hybrid SSD cache:** `omlx/cache/paged_ssd_cache.py` pages 256-token `mlx-lm` blocks (`KVCache`, `QuantizedKVCache`, `Affine4KVCache`, `Affine8KVCache`, `TurboQuantKVCache`) with SHA-256 chain block hashes (`omlx/cache/paged_cache.py`).
- **Non-sliceable recurrent snapshots:** `omlx/cache/boundary_snapshot_store.py` already snapshots GDN/SSM `ArraysCache` layers with versioned codecs (`fp32`, `bf16`, `int8`, `rht_int8`, `rht_int16`) plus `deepseek_v41_delta.py` and `pooling_delta.py`.
- **Speculative decoding & stateful samplers:** `omlx/speculative/` wraps `vlm_mtp.py`, `dflash`, and `processing_sampler.py` (which already implements `sample_target(logprobs, row_ids, positions)` with `snapshot_state()` / `restore_state()` for `ThinkingBudgetProcessor`!).
- **Cluster helpers:** `omlx/cluster/prompt_snapshot_cache.py` and `link_bandwidth.py`.

**Exact gaps:**
- No `/.well-known/oecp` endpoint or token-level `uds_bin`/`shm_spsc` session mode outside `BatchGenerator`/`Scheduler`.
- `PagedSSDCacheManager` uses oMLX-private safetensors metadata rather than canonical `OecpStateDescriptor`.
- `TurboQuantKVCache` is engine-private and must dequantize on L2 export until registered.

**Exact OECP-1 path in upstream `main`:**
- **L0 (~100 LOC):** Add `GET /.well-known/oecp` and `GET /v1/oecp/stats` routes in `omlx/server.py` backed by `model_registry`, `cache/factory.py`, and existing `/tokenize`.
- **L1 (~250 LOC):** Add an opt-in OECP binary session runner alongside `engine_core.py` exposing `verify_batch`, `commit_rewind` (`KVCache.trim` + `BoundarySnapshotStore` rollback + `processing_sampler` state restore), and `managed_round` over `vlm_mtp`/`dflash`.
- **L2 (~180 LOC):** Add an `OecpStateDescriptor` exporter/importer on `PagedSSDCacheManager` + `BoundarySnapshotStore` (mapping oMLX block hashes directly to `prefix_hash`, `KVCache`/`QuantizedKVCache` to `f16`/`bf16`/`mlx_affine`, GDN sidecars to `recurrent_gdn` `f32`/`rht_int8`, and dequantizing `TurboQuantKVCache` to `f16` on export).

---

### 7. `omarchy-mlx` (`joshuaswarren/omarchy-mlx` / `mlx-lm` on Metal & Linux Vulkan)

**Existing internal primitives:**
- Runs MLX across both macOS Metal and Apple Silicon Linux Vulkan (`mlx-lm` `KVCache.trim`, `QuantizedKVCache`, `ArraysCache`).
- Native speculative & cache primitives already in tree: `omarchy_mlx/spec_verify_batch.py` (`fused_topk_logprobs`), `omarchy_mlx/inkling2_mtp`, `omarchy_mlx/solospec.py`, `omarchy_mlx/mflashkv_io.py`.
- Proven hybrid rollback (`_UntrimLedger` snapshotting `(cache, left_padding, lengths)` on `ArraysCache`) and full L3 sub-layer splits (`attn`, `mlp`, `shared_expert`, `routed_experts`, `sampler`) already demonstrated in `worker_mlx.py`.
- Proven KV translation with automatic `_wire_rounding` detection (catching the MLX Vulkan f32 fused-multiply-add difference vs two-step rounding) in `xkv/engines/mlx_cache.py`.

**Exact gaps:**
- `serve/` does not yet expose `/.well-known/oecp` or `/v1/oecp/stats`.
- The LSP1 worker currently lives in NeuralSplice (`worker_mlx.py`) rather than natively in `omarchy-mlx`.

**Exact OECP-1 path in `main`:**
- **L0 (~90 LOC):** Expose `GET /.well-known/oecp` in `omarchy-mlx/serve` declaring Metal vs Vulkan backend, MLX version, `_wire_rounding` result, and calibrated `greedy_batched_exact_max_width`.
- **L1 (~200 LOC):** Ship native `omarchy-mlx oecp-worker` over `uds_bin`/`shm_spsc` using `spec_verify_batch.py`, `KVCache.trim`, `_UntrimLedger`, and `inkling2_mtp`/`solospec` `managed_round`.
- **L2 (~150 LOC):** Adopt `OecpStateDescriptor` directly (reusing `from_mlx`/`to_mlx` with automatic `_wire_rounding` fallback to native floats on FMA-divergent Vulkan kernels).
- **L3 (~150 LOC):** Standardize existing `layers[lo:hi]` and `parts` flags onto OECP-1 L3 descriptors.

---

### 8. `ROCm/plasm` (`ROCm/plasm`)

**Existing internal primitives:**
- Bare-metal `/dev/kfd` AMD HIP/assembly engine targeting modern AMD GPUs (e.g., RDNA4 `gfx1201`, Zen 5) with hand-tuned WMMA/FP8/FP4 kernels and fused memory management.
- Native block-level `qwen4-dflash2` speculative verification ($B=8$) and OpenAI-compatible HTTP `/v1/completions` + `/health` + `/props`.

**Exact gaps (illustrated by NeuralSplice's current `ls_plasm.c`):**
- Because Plasm currently exposes only HTTP `/v1/completions`, an external adapter (`layer-splice/native/backends/ls_plasm.c`) has to run token-by-token HTTP requests, cannot drive batched verification or transactional rollback, cannot inspect logit margins, and cannot export KV caches.
- Because Plasm's speed comes from monolithic fused assembly dispatch, forcing per-layer hooks would defeat its design.

**Exact OECP-1 path in upstream `main` (L0 + L1 + L2; intentionally skip L3):**
- **L0 (~100 LOC):** Add `GET /.well-known/oecp` reporting AMD ISA (`gfx1201`, etc.), VRAM, `weight_quant`, `native_drafters: ["dflash2"]`, and calibrated `greedy_batched_exact_max_width` (e.g., `8`).
- **L1 (~220 LOC):** Implement `oecp.h` over `uds_bin` / `shm_spsc`:
  - `managed_round(anchor, max_k)` wraps Plasm's existing DFlash2 block-verify loop, letting external microsecond controllers dynamically tune block depth `max_k` (including `0` to veto low-acceptance spans) and collect `OecpStepMetrics` with <10 µs overhead.
  - `verify_batch` + `commit_rewind` unlocks external drafters without HTTP serialization.
- **L2 (~250 LOC):** Export/import FP16/BF16/FP8 KV pages via `hipIpcMemHandle_t` / `linux_dmabuf` locally or `XKV1` over TCP/RoCEv2—allowing an RDNA4/CDNA node running Plasm to serve as a high-throughput prefill or decode peer alongside Apple Silicon or NVIDIA hosts.
- **L3:** Intentionally `absent` (advertised honestly in L0).

---

### 9. `vLLM` (`vllm-project/vllm`)

**Existing internal primitives:**
- **Pluggable KV transfer already in `main`:** `vllm/distributed/kv_transfer/kv_connector/v1/base.py` (`KVConnectorBase_V1`: `save_kv_layer`, `start_load_kv`, `wait_for_layer_load`) with `--kv-transfer-config` dynamic loading.
- **Documented paged KV layout:** `[num_blocks, H_kv, block_size, 2*D]` (`NHD`/`HND` stride views), post-RoPE K in `hf` order (`is_neox_style=True`), FP8 E4M3FN with `__NV_SATFINITE` saturation and per-tensor/per-head `k_scale`/`v_scale`.
- **Native speculation & server:** Built-in draft-model / EAGLE / MTP / n-gram speculative decoding, FastAPI OpenAI server, `/tokenize`, `/v1/models`.

**Exact gaps:**
- `KVConnectorBase_V1` connectors (LMCache, NIXL) target CUDA datacenter peers and lack a cross-engine canonical descriptor covering MLX/llama.cpp/Strata/hybrid GDN.
- No token-level `verify_batch` / `commit_rewind` / `managed_round` binary control interface.
- Fused `add + RMSNorm` passes `(hidden, residual)` pairs across decoder layers.

**Exact OECP-1 path in upstream `main` (zero core scheduler rewrites!):**
- **L0 (~100 LOC):** FastAPI router adding `GET /.well-known/oecp` and `GET /v1/oecp/stats` from `VllmConfig`, `CacheConfig`, and tokenizer fingerprint.
- **L2 FIRST (~150 LOC — highest-leverage PR!):** Ship `OecpKVConnector(KVConnectorBase_V1)` using vLLM's existing pluggable connector interface (translating `save_kv_layer` / `start_load_kv` to `OecpStateDescriptor` + `cuda_ipc` / `XKV1` TCP/RDMA, building directly on `xkv/engines/vllm_paged.py`). Immediately bridges vLLM with Apple Silicon (`oMLX`, `mlx-serve`, `omarchy-mlx`) and `llama.cpp`!
- **L1 (~280 LOC):** Opt-in `OecpSessionWorker` over `uds_bin` / `shm_spsc` exposing `verify_batch`, `commit_rewind` (shrinking sequence slot tables), and `managed_round` over vLLM's native speculators.
- **L3 (~200 LOC, optional):** Expose `layer_span` with `carrier_layout: "residual_split_pair"` (already proven in `vllm_backend.py`).

---

### 10. `SGLang` (`sgl-project/sglang`)

**Existing internal primitives:**
- **Prefix-tree state rollback already in `main`:** `RadixCache` manages token-to-KV slot trees, making prefix checkpointing and suffix rollback natural and fast.
- **Clean residual-stream handoff already in `main`:** `sglang.srt.layers.layer_boundary.residual` (`ReplayHandoff`, `stream_of(fb).export()`, `import_replay_handoff()`) already encapsulates the 3-state `(value, residual)` fused-norm stream!
- **Disaggregation & speculation:** Native Mooncake/NIXL disaggregation backend, `ModelRunner`, `ForwardBatch`, EAGLE/MTP/SoloSpec speculative runners, ZMQ internal IPC + HTTP server.

**Exact gaps:**
- Disaggregation currently assumes SGLang-to-SGLang CUDA peers.
- No `/.well-known/oecp` endpoint or standard binary `verify_batch`/`commit_rewind`/`managed_round` surface for external orchestrators.

**Exact OECP-1 path in upstream `main`:**
- **L0 (~100 LOC):** Add `GET /.well-known/oecp` from `ServerArgs`, `ModelConfig`, `SpeculativeAlgorithm`, and tokenizer probe.
- **L1 (~260 LOC):** Add UDS/SHM OECP session handler driving `ModelRunner` + `RadixCache` (`checkpoint_create`/`commit_rewind`) + `managed_round` over EAGLE/MTP/SoloSpec.
- **L2 (~180 LOC):** Add an `OecpDisaggBackend` exporting/importing `token_to_kv_pool` via `OecpStateDescriptor` + `cuda_ipc` / `XKV1` (already proven in `sglang_backend.py`'s `kv_export_records`/`kv_import`).
- **L3 (~180 LOC, optional):** Map existing `ReplayHandoff` 1:1 onto OECP-1 `carrier_layout: "residual_split_pair"` (`[2,S,D]` pending / `[3,S,D]` written).

---

### 11. `Betelgeuse` (`Betelgeuse-AI/Betelgeuse`)

**Existing internal primitives:**
- **llama.cpp fork (MIT)** — inherits the full `llama.cpp` C API surface (`llama_decode`, `llama_memory_seq_rm`, `llama_state_seq_*`, `common/speculative.*`) and the derived HTTP server (`/props`, `/v1/models`, `/metrics`, OpenAI-compatible on `127.0.0.1:8080` via `betelgeuse serve` / raw `bel-server`).
- **Native DFlash2 draft path** — `src/models/dflash2.cpp`, `--spec-type draft-dflash2` with the published `Betelgeuse-AI/sagittarius-a` MXFP4 GGUF drafter (212 MB, 5 draft blocks, file type 15) for Qwen4-35B-A3B, plus `draft-mtp`, `draft-dspark`, `draft-dflash`, and `ngram-*` spec types in `tools/server/README.md`.
- **BasinKV** — host-backed NVFP4 KV cache (`-ctk nvfp4 -ctv nvfp4 --kv-host-mib/--kv-hot-mib`): elastic NVFP4 history with direct-to-host migration, i.e. KV already lives split across a GPU hot tier and host memory.
- **Unified VMM expert bank** — permanent + dynamic expert slots per ten-layer group (`src/llama-moe-cache.{h,cpp}`; the validated profile uses 1000 permanent + 327 dynamic slots) with SM86-tuned kernels.
- **Validated target** — Qwen4-35B-A3B GGUF (UD-IQ4_XS, GSQ-RCO IQ3_XXS) on Linux x86-64 CUDA 13.3 SM86 (release Tier 1); Inkling 2 Mini native safetensors is also SM86-only.

**Exact gaps:**
- No `/.well-known/oecp` or `/v1/oecp/*` surface; `/betelgeuse/telemetry` is the only machine-readable runtime endpoint and is dashboard telemetry, not a capability document.
- No L1 session transport — `bel-server` is HTTP-only like stock `llama-server`.
- BasinKV residency split means an L2 export must describe the hot/host tier boundary; NVFP4 KV needs dequantize-or-refuse semantics on the canonical side.
- Published binaries are SM86-only; other SKUs are compile-only CI artifacts, so capability reporting must be per-build honest.

**Exact OECP-1 path:**
- **L0 (~120 LOC):** Same handler shape as `llama.cpp` on the inherited server; report GGUF `weight_quant`, startup-calibrated `greedy_batched_exact_max_width` (upstream does *not* claim batched DFlash2 verify bitwise-identical — calibrate, do not assume), and `native_drafters: ["dflash2", "mtp", "dspark", "dflash", "ngram-*"]`.
- **L1 (~280 LOC):** Share the `oecp_llama` binary session shim over `libllama` + `libcommon`; `verify_batch` + `commit_rewind` via `llama_memory_seq_rm`, `managed_round` over the DFlash2 draft path.
- **L2 (~250 LOC, BasinKV-aware):** Export hot-tier KV plus host-tier residency descriptors, or dequantize NVFP4 to the canonical layout; BasinKV's existing host backing makes it a natural `XKV1`/prefill-peer candidate.
- **L3 (optional):** Map the unified VMM expert bank onto `expert_prefetch_hint`.

---

## Rollup of additional engines in the ecosystem

| Engine | Best OECP-1 Fit | Key Existing Seams | Notes |
|---|---|---|---|
| **nanoattention** (Zig/Metal/CUDA) | L0 + L1 + L2 + L3 | `forwardPartial`, transactional rewind, dense BF16 KV export | Already implements exact pre-verify checkpoint rewind and explicit dtype refusal. |
| **splash** (C++/Metal/Vulkan) | L0 + L1 + L3 | `LsPartial` step-runner, Qwen3.8 GDN split parity | Expose L0 + L1 `managed_round`/`verify_batch`; advertise `state_export: absent` honestly. |
| **omarchy-ane** (C/Linux ANE) | L0 + L1 (`draft`) + L3 (`prefill_projection_offload` / `mlp`) | `ane-session` v2 `LOADIDX`/`LINK`/`CALL` | Natural L1 drafter and L3 projection-offload peer for Apple Silicon Linux GPUs. |
| **[SandRunes](../sandrunes.md)** | L0 HTTP; L0–L1 native ABI; separate XKV1 tooling | `llama_ls_*`, `llama_oecp_*`, XKV1/`cxl_shm` | Discover the running transport first: HTTP discovery does not grant binary sessions, and native L1 does not expose state import/export. |
| **ik_llama.cpp / Ollama** | Inherit `llama.cpp` L0–L2 | `llama.cpp` C API derivatives | These forks can reuse the same integration seams. |
| **MTPLX / SoloSpec** | L0 + L1 (`managed_round`) | In-engine MTP / LoRA-LiteTree self-speculation | Zero foreign-cache trim needed; ~150 LOC gives external Reflex/Conductor full steering + telemetry. |
