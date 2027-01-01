# LayerSplice tracked-engine adapter matrix

Runnable adapters use the frozen C99 `lsp1.h` SHM ABI
(`native/lsp1.{h,c}`, macOS + Linux). Stage schema is the merged
`plan_stages()` shape: `{engine, device, layers:'lo:hi', parts: all|attn|mlp}`.

## Status legend
- **DONE** — adapter exists; check the artifact column for independently verifiable parity
- **WIP** — in flight
- **PLANNED** — assigned, not started
- **OPEN** — not yet runnable

### Linux llama.cpp mmap opt-in

On a Linux Vulkan driver whose AUTO detection declines mmap on an integrated GPU,
set `LS_LLAMA_MMAP=1` for `ls-worker-llamacpp` before starting the normal managed
worker. This only requests `LLAMA_LOAD_MODE_MMAP`; every other default, including
on non-Linux platforms, is unchanged. A build whose header lacks load modes warns
and keeps its default. Rebuild with the usual paths, for example:

```sh
make -C layer-splice/native LLAMA_SRC=/path/to/llama.cpp \
    LLAMA_BUILD=/path/to/llama-build ls-worker-llamacpp
```

The tradeoff is real file-backed model mappings and their page-cache/residency
pressure instead of AUTO's loading choice; this is not a speedup claim, GPU-memory
claim, Halo Context dependency, or change to admission. Reproduce the Strix Halo
check by starting the normal managed setup with the flag, then substituting the
registered native holder and GGUF path below:

```sh
grep -F 'MODEL.gguf' /proc/PID/maps   # real GGUF mappings, owned by the holder
```

The worker must still report its stats, serve a response, match the managed greedy
reference, and shut down cleanly. A missing GGUF mapping must still fail xkv
admission; never substitute another process's maps.

The current llama.cpp patch declares 17 architectures with range and
sub-layer cuts plus two range-only (QWEN4EXP, INKLING2). This is not 19
live parity results: [the multiarch receipt](receipts/f4-qwen35-multiarch-parity.json)
matches only 3/4 Qwen3.5 prompts (prose diverges at index 77). Legacy patch builds support the original six graphs only.

A split-parity result does not certify speculative VERIFY. In the
[RTX 5060 Ti comparison](receipts/2026-12-13-public-abba.json),
Qwen3-4B Q4 batched VERIFY diverged at index 45 even at width 2. With
single-row CUDA verification all tested NeuralSplice modes matched 128/128 IDs,
but forced drafts were slower than plain. Native draft-simple still diverged
at 45. This is one prompt, not a cross-prompt parity guarantee.

[Inkling-2-Mini CPU smoke](receipts/2026-12-14-inkling-loop-cpu.json):
the looped IQ1_M GGUF uses 24 physical blocks and 48 cache slots. `splice up`
matched the controller-off worker on 48/48 token IDs. This tests neither
answer quality nor a speedup. A separate Q4_K_M export declared 48 blocks
but lacked the tensor for block 24. The pinned loader rejected it.
Inkling's native DSpark needs a separate compatible head; this test used
history lookup, not DSpark.

On Qwen4exp, a single embedded NextN head enables a native `draft-mtp`
startup trial, subject to the same greedy parity and timing gates as other
native candidates. An independent MoE draft comparison requires `--spec-k`
and a compatible draft. A prediction head alone is not a decoder.

## Tier legend

- **Tier-1 (live CI)** — `tools/tier1_smoke.py` and
  the Tier-1 smoke workflow require llama.cpp and omarchy-mlx.
  mlx-serve, vLLM and SGLang must pass if configured; absent endpoints skip.
- **experimental** — every other adapter. Its parity receipts are
  one-off artifacts on named hardware, not a production-readiness
  claim, and it is not covered by live CI. A DONE experimental adapter
  still means "adapter exists", never "engine supported".

`CAPABILITY-COVERAGE.md` separates manifest probes from model runs. Historical R1–R5 notes have no committed raw receipts. They are not verifiable parity evidence.

## Managed-decode claim law

No engine is "supported/accelerated" unless it participates in managed decode:
real offered/accepted counters plus lossless verify parity, receipted under
`receipts/` and registered in `validate_capabilities.py
MANAGED_DECODE_RECEIPTS`. Claims without receipts are CI failures
(`test_draft_verify_claim_needs_managed_receipt`). Proxy-only HTTP doors state
`mode=http-proxy` and `spec_decode_active:false` (PR #74); they never count as
acceleration. Receipted managed decode today: **llama.cpp** (RTX 5060 Ti
split-verify, offered=108/accepted=88). Everyone else: stub/absent until a
receipt lands.

## Matrix

| # | Engine | Family | Platforms | Adapter | Owner | Status | Tier | Notes |
|---|--------|--------|-----------|---------|-------|--------|------|-------|
| 1 | omarchy-mlx | mlx | macOS+Linux/Vulkan | `layersplice/worker_mlx.py` | — | DONE | Tier-1 | R1, R3 (historical) |
| 2 | mlx / mlx-lm | mlx | macOS Metal, Linux | `layersplice/worker_mlx.py` (mlx 0.32.0/mlx-lm 0.31.3) | — | WIP | experimental | Counter sequence only; not a parity qualification. |
| 3 | oMLX | mlx | macOS | `layersplice/worker_mlx.py` | — | WIP | experimental | The counter test ran worker_mlx.py, not oMLX. No oMLX receipt. |
| 4 | mlx-serve | mlx | macOS (Metal) | `native/mlx-serve-ls.patch` → `zig build ls-worker` → `ls-worker-mlxserve` | — | DONE | Tier-1 | receipt R10 (`receipts/mlx-serve-parity.json`); patch on ddalcu/mlx-serve @ `1b323d5f` adds a standalone exe resolving the pack through its family plugin table (qwen3 / qwen3_5 / qwen3_next / qwen4_exp — the union of their `claims`) and driving the body's decoder blocks (Embed/Norm/Mixer/Mlp/Seam/Head) over lsp1.h; bodies with no block seam (qwen4_exp's hyper-connection trunk, qwen3_5's prism arm) run whole-model via `table.forward` with `layer_range:false, monolith:true` in the manifest — no engine changes needed beyond the build step; cut-points: embed, layer_range, attn, mlp, routed_experts (MoE bodies), lm_head, monolith, sample=greedy, verify/commit (Qwen3 attention spans only) — refused: norm (folded into the parts' seams), shared_expert, kv_export/import, draft. DeepSeek-V4.1-Flash-1214 is not an ls-worker split target: route its ddalcu lossless pack via stock mlx-serve / oMLX (Engram SSD offload on) |
| 5 | llama.cpp | llamacpp | CUDA/Vulkan/CPU | `native/ls-worker-llamacpp` + `native/llama-ls-partial.patch` | — | DONE | Tier-1 | R1–R4 (historical); `receipts/2026-12-13-public-abba.json`; managed decode: `receipts/2026-12-14-rtx5060ti-qwen4-split-verify` (offered=108, accepted=88) per the claim law |
| 6 | ik_llama.cpp | llamacpp | CUDA/CPU | `ls-worker-llamacpp` + `native/ik-ls-partial.patch` | — | DONE | experimental | greedy split parity receipt `receipts/ik-qwen3-0p6b-split-parity.json` (full = 2-stage = 3-stage, token-identical); same worker source via shim; qwen3 gated (other arches not yet) |
| 7 | TensorFold | native | aarch64 macOS Metal (Zig 0.17; Qwen3.5 hybrid family) | `native/backends/ls_tensorfold.zig` (generic worker) + `native/tensorfold-ls-partial.patch` (`runSlice` + range `commit` + `libtf_ls` target) | — | WIP | experimental | `--capabilities` manifest via `ls_engine_capabilities()`; wire D = hidden bf16-packed f32; cut-points: layer_range+embed+attn (mixer: delta+attention)+mlp+norm_tail+lm_head+hop+sample+kv_export/kv_import (per-block: attn keys+values / delta recurrence+conv); shared/routed_experts absent (dense blocks), draft/verify absent (MTP head unwired) |
| 8 | Strata | native (qwen4exp) | CUDA (macOS+Linux tree) | `native/ls-worker-strata` + `native/ls-worker-strata-q4` + `native/strata-ls-porting.txt` | — | DONE (`receipts/strata-parity.json`: teacher-forced sequential replay: 16/16 token-identical 2-way split 0:20→20:40 vs full 0:40 on GB10 CUDA; RTX 3090 Q4Lite managed decode: `../receipts/2026-12-19-rtx3090-strata-e2e-managed/receipt.json`, 303.79 tok/s decode, 2.20x plain, 280.35 tok/s pooled HTTP wall, 48/48 ABBA legs bit-exact) | experimental | `--capabilities` manifest (capability-gated discovery: SDK-free `ls-worker-strata-q4` reports `engine_bind=none` / `cap=verify stub` and is rejected by `probe_engines()`); wire D = `handoff_floats(g)` = hc*n_embd+n_embd+hc (gated residual, NOT n_embd); cut-points: layer_range+embed+lm_head+sample (`SEND_LOGITS [1,1,V]` fp16 on `ls-worker-strata-q4`) on stock `Verifier::set_stage`; draft/verify SUPPORTED per the claim law: NextN managed rounds (`--mtp <rt dir>`, one MANAGED op = draft + verify + commit in-process) receipted at `receipts/strata-managed-mtp-gb10.json` — GB10 CUDA, token-exact vs the whole-model arm, ~1.2x matched ABBA (offered/accepted counters in the receipt) AND Q4Lite DFlash2 Tree8 managed rounds (`ls-worker-strata-q4`, default zero-flag `splice up MODEL.strata`) receipted at `../receipts/2026-12-19-rtx3090-strata-e2e-managed/receipt.json` — RTX 3090 CUDA, 303.79 vs 138.27 tok/s decode (2.20x) and 280.35 vs 133.22 tok/s pooled HTTP wall (2.10x), 48/48 legs bit-exact + 12/12 cross-binary FNV-64 + live positive-temperature `SEND_LOGITS` fallback verified; attn/mlp/shared_expert/routed_experts/norm_tail/kv_export/kv_import/hop need the intent patch (`strata_ls_*`, -DHAVE_STRATA_LS); parts extend to 4=shared_expert 5=routed_experts; fail-closed live gate `tests/test_strata_cuda_live.py` |
| 9 | omarchy-ane | ane | Asahi (H13/T6001 verified) | `native/ls-worker-ane` (`backends/ls_ane.c` + `ls_ane.model` manifest; drives `ane-session` v2 LOADIDX/LINK/CALL, no libane link) | — | WIP | experimental | MLP-only comparison reported without a committed raw receipt; not full-model parity. |
| 10 | sandrune | llamacpp-fork | Apple-Silicon Linux/Vulkan | `native/sandrune-ls-partial.patch` + `native/ls-worker-llamacpp` | — | DONE | experimental | receipt R8 (`receipts/sandrune-parity.json`); patch applied cleanly on 9d1acea — flagged batch_ext divergence does not exist on this tree |
| 11 | vLLM | python | Linux CUDA | `layersplice/engines/vllm_backend.py` + `ls_worker_gpu.py` | — | DONE | Tier-1 | R5 (historical) |
| 12 | SGLang | python | Linux CUDA | `layersplice/engines/sglang_backend.py` + `ls_worker_gpu.py` | — | DONE | Tier-1 | receipt R6 (`receipts/spark-gb10-sglang-parity.json`); plane-encoded (value,residual) wire records documented in ABI.md |
| 13 | Ollama | llamacpp | all | `ls-worker-ollama` (Makefile target) + `native/ollama-ls-partial.patch` | — | DONE | experimental | greedy split parity receipt `receipts/ollama-qwen3-0p6b-split-parity.json` (full = 2-stage, token-identical); patch applies to pinned llama.cpp b13085 atop llama/compat; GGML_BACKEND_DL variants symlinked into worker dir |
| 14 | splash | native (qwen3_8) | aarch64 macOS (Metal; Vulkan module on Linux) | `native/backends/ls_splash.cpp` (generic worker) + `native/splash-ls-partial.patch` (LsPartial step-runner) | — | DONE | experimental | `--capabilities` manifest via `ls_engine_capabilities()`; cut-points: layer_range+embed+attn+mlp+norm_tail+lm_head+hop+sample+draft/verify supported; kv_export/kv_import absent (KV pages stay in-engine); shared/routed_experts absent (Qwen3.8 dense, GDN mixer not MoE); live greedy parity PASS on M1 Ultra Metal — Qwen3.8-27B-MLX-4bit monolithic 0:64 vs 32/32 split token-identical 8/8 (receipt `receipts/metal-splash-27b-split-parity.json`) |
| 15 | nanoattention | native | aarch64 macOS Metal (Zig 0.17; CUDA-only on Linux v0.3.85+) | `native/backends/ls_nano.zig` (generic worker) + `native/nano-ls-partial.patch` (`forwardPartial` + `libnano_ls` target) | — | WIP | experimental | `--capabilities` manifest via `ls_engine_capabilities()`; cut-points: layer_range+embed+attn+mlp+shared_expert+routed_experts+norm_tail+lm_head+hop+sample+kv_export/kv_import+draft/verify/commit_trim; kv_export/kv_import take native BF16 only (dense unwrapped) and any other dtype is a named refusal, never a cast, so FP32-KV models such as flint-int4 hand off nothing on the generic wire; draft/verify supported (serial full-model drafter on a dedicated first+last parts=all engine; exact snapshot rewind after DRAFT, else the pre-verify checkpoint or the replay sentinel); expert halves composable engine-direct only (norm + routed-sum handoff, bit-exact vs the intact MLP) — the generic residual-only chain refuses by name (fused MLP shares post-norm input — use mlp for parity) |
| 16 | Phosphene | python | macOS Apple Silicon | `layersplice/worker_phosphene.py` (adapters.py `phosphene`; panel venv mlx==0.31.1) | — | DONE | experimental | receipt R9 (`receipts/phosphene-parity.json`); drives the panel's MLX stacks (Gemma-3 via mlx_vlm or any mlx_lm checkpoint) |
| 17 | emmy | python | Linux CUDA | `layersplice/engines/emmy_backend.py` + `ls_worker_gpu.py` | — | DONE | experimental | receipt R7 (`receipts/spark-gb10-emmy-parity.json`); vLLM-free (drives EmmyGenRunner kernels + caller-stitched SDPA); needs patches/emmy-ptxas-sm121.patch on sm_121 |
| 18 | sushi | native (Zig/Metal; beamivalice fork of mlx-serve) | macOS only — upstream `build.zig` early-returns on non-macOS (no Linux/Vulkan target; verified @ `bde637a`) | `native/sushi-ls.patch` → `zig build ls-worker` → `ls-worker-sushi` (hosts point `LS_SUSHI_BIN`) | — | OPEN | experimental | `--capabilities` manifest + full lsp1 arg surface shipped in patch; run modes refuse explicitly — monolith forward seam pending (sushi's decode runs through services/scheduler + recorded Cooler pipelines, no isolated `table.forward` like mlx-serve; per-layer seams absent by design). Claimed model_types = served arch registry set {qwen4_exp, qwen4_moe, deepseek_v41, glm5_next, hy_v4_flash}; mimo_v2 unsupported upstream since 1.5.1, step5_vl unshipped |
| 19 | MTPLX | openai-compat (native-MTP; `youssofal/MTPLX`, Apache-2.0) | macOS Apple Silicon (`pip install mtplx` / `brew install youssofal/mtplx/mtplx`) | none — OpenAI-compat endpoint on `:8000`; composer `discovery.py` watches the port and identifies it via `owned_by:"mtplx"` on `/v1/models` entries | — | OPEN | experimental | discovery/catalog only: `mtplx serve` answers `/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `/v1/messages`, `/health`, `/metrics`; MTP-head draft means no lsp1 KV-trim seam needed but also no external draft hook — spec path stays in-engine |
| 20 | solospec | openai-compat (SGLang patch; NVlabs/SoloSpec, MIT) | NVIDIA GB200-class (SGLang + `serving/sglang_qwen38` patch; not fleet-runnable — no GB200 hosts) | SGLang server with SoloSpec patch on `:30000`; composer discovery `solospec` family | — | OPEN | experimental | in-engine self-speculation (LoRA draft adapter + LiteTree verification, zero separate draft model, zero extra KV cache); no external draft hook and no KV export needed (same weights throughout); draft_verify in-engine; draft adapter weights under per-adapter terms (see HF model cards); `docs/solospec-note.md` |
| 21 | YASAKANI | openai-compat (native DFlash2/specx; `yasakani-dev/yasakani`, Apache-2.0, source builds only — prebuilt DLLs never fetched) | single RTX NVIDIA (sm_70/86/89/120/120a), experimental AMD HIP gfx1100/1200/1151, Vulkan | none — OpenAI+Anthropic endpoint on `:8765`; composer `discovery.py` watches the port and identifies it via the `/health` schema (`loaded`/`version`/`model`/`requests_total`/`cached_tokens_total`/`draft_accept_rate`) | — | OPEN | experimental | discovery/catalog only: `yasakani serve` answers `/v1/chat/completions`, `/v1/messages`, `/v1/models`, `/health`, `/metrics`, `/v1/diagnostics`; 4-bit RotG4 KV + opt-in CUDA VMM dynamic KV (`YSKN_Q4_DYNAMIC_KV`, `yskn_q4_kv_control`); in-engine Q8 DFlash2 tree-8 / specx wide-copy speculation means no external draft hook — composer delegates speculation to the engine (double-speculation guard); model packs are `.yskn` format, not GGUF |

## Receipts

| # | Claim | Machine | Numbers |
|---|-------|---------|---------|
| R1 | lsp1 C mailbox echo, cross-process ping-pong | Linux host (x86_64, futex) | `lsp1_echo selftest` PASS, 1000 msgs, best RTT 3.61us |
| R2 | lsp1 C mailbox echo, macOS shared-ulock path | Mac Studio (M1 Ultra, arm64) | `lsp1_echo selftest` PASS, 1000 msgs, best RTT 2.00us; mailbox.py roundtrip+EOS PASS on darwin ctypes path |
| R3 | llama.cpp layer-range + cross-engine split | M1 Max (G13C mlx 0:18 -> 5060Ti llamacpp 18:36, fp32 SHM) | bench_split.py: pp512 426.0 t/s / tg32 33.00 t/s; pp2048 377.8 t/s / tg64 32.48 t/s; 8/8 greedy vs same-backend full-model ref |
| R4 | parts split (attn/mlp) + hop ring | M1 Max | self-loop + 2-worker ring: 8/8 greedy bit-exact vs same-backend monolithic |
| R5 | vLLM 0.35.0 layer-range split | CUDA (GB10 sm_121, vllm/vllm-openai) | Qwen3-0.6B 12/12 greedy tokens vs LLM.generate; fused-norm pair keeps tail bit-consistent |
| R6 | SGLang layer-range split | CUDA (GB10, lmsysorg/sglang:qwen4 fork) | Qwen3-0.6B 12/12 greedy vs ModelRunner.extend/decode + BITWISE-equal hidden records via (value,residual) pair encoding |
| R7 | emmy layer-range split | CUDA (GB10, emmy 0.1.14 on sglang image) | Qwen3-0.6B inproc chained vs full: bitwise-equal hidden 12/12; mailbox split identical tokens; HF greedy cross-check 10/12 (2 near-tie flips vs emmy-compiled kernels) |
| R8 | sandrune layer-range split K=14/K=7 + component attn/mlp hop ring | CPU (x86_64, patched sandrune 9d1acea build-ls, CPU) | Qwen3-0.6B-Q8_0: 8/8 greedy vs patched-tree monolithic `llama-completion` ref on all 3 arms (receipts/sandrune-parity.json); capability manifest via `--report`: layer_range, embed, attn, mlp, lm_head, kv_export/import, draft/verify/commit, sample |
| R9 | Phosphene layer-range split K=18 + component attn/mlp hop ring | Metal (M1 Ultra, mlx==0.31.1/mlx-lm==0.31.1) | Qwen3-4B-4bit: 8/8 greedy vs same-worker 0:36 monolithic ref on both arms (receipts/phosphene-parity.json); manifest: layer_range, embed, attn, mlp, norm, lm_head, kv_export/import, sample |

Note on R2: the `__APPLE__` path uses `__ulock_wait/__ulock_wake` with
`UL_COMPARE_AND_WAIT_SHARED` (opcode 3) — shared-page keyed, so it is a true
cross-process futex. `ENOENT` on wake means no waiters (benign);
`timeout_us == 0` means wait-forever.

## Conformance and remaining work

The vLLM and SGLang adapters already run layer ranges (R5 and R6). SGLang
also carries a residual plane. Recheck both against same-backend references
when updating engines: mailbox echo, full-model parity, two-stage split,
then component split where supported. A working adapter is not evidence
that mixing engines is faster. The sushi forward seam remains open (row 18).

## Known traps (update as found)

- **Cross-backend bf16 argmax ties**: correctness receipts must compare
  same-backend (CPU ref vs CUDA ref diverge at near-tie steps).
- **Stale channel files**: a leftover `.shm` file satisfies open checks and
  serves seq/payload leftovers — session dirs must start clean.
- **KV cell dedup (llama.cpp hop mode)**: repeated positions across hops
  must reuse the (seq,pos) cell — `allow_pos_repeat` + seq_pos_get lookup.
- **Attn-stage tail**: an attn-only stage at hi==n_layer must skip
  output_norm/lm_head or it emits logits instead of h.
- **Record ndim is per-record**: `lsp1_produce`/`send_frame` stamp the
  record's actual rank into the header; a rank-2 record on a rank-3 channel
  must not read a stale third dim.
- **Send_logits ordering**: the argmax token record goes first and carries
  the flags (incl. SEND_LOGITS + EOS); the logits record follows on the same
  channel so the driver knows to drain it.

## Capability manifests

Each adapter records the cut-points it actually implements over lsp1.h.
Cut-point schema: `layer_range`, `embed`, `attn`, `mlp`, `shared_expert`,
`routed_experts`, `lm_head`, `kv_export`, `kv_import`, `draft`, `verify`,
`sample`.

| Engine | Manifest |
|--------|----------|
| llama.cpp | `layer_range` (any [lo,hi)), `attn`/`mlp` sub-layer parts, `embed` (tok_embd input stage), `lm_head` (output_norm+output at hi==n_layer), `kv_export`/`kv_import` (fp16 K/V, [n_kv,n_pos,head_dim] fp32 wire), `draft`, `verify`, `sample` (worker-side argmax) |
| ik_llama.cpp | same cut-points via `llama_ls_*` port: `layer_range` [lo,hi) via `ls_layer_lo/hi`, `attn`(1)/`mlp`(2) parts at post-residual handoffs, `embed`/`lm_head` boundary blocks, `kv_export`/`kv_import` (fp16 only; ik K=[head_dim,n_kv*rows] cell-major, transposed-V handled), `draft`, `verify`, `sample`. Restrictions: qwen3 graph only so far; F16 KV cache types only; `shared_expert`/`routed_experts` not yet split (qwen3moe build pending). Hop-mode pos-repeat is accepted but a no-op (no KV cell reuse path yet). |
| Ollama | `llama-ls-partial.patch` (live upstream port incl. `llama_ls_kv_*`) applies clean to the pinned llama.cpp (b13085) atop `llama/compat`: `layer_range` [lo,hi), `attn`/`mlp` parts, `embed`/`lm_head` boundaries, `kv_export`/`kv_import`, `draft`, `verify`, `sample`. Restrictions: qwen3 graph gated only (patch covers `src/models/qwen3.cpp`); same upstream kv io semantics; backend variants must be reachable for `ggml_backend_load_all` (symlink `libggml-cpu-*.so` next to the worker). |
