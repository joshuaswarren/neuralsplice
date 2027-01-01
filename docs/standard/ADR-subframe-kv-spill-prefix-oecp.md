# ADR: Mapping `jayleaton/subframe` KV Spill & Prefix Store Ports & Adapters onto OECP-1.0

[Standard overview](README.md) · [Normative Specification](SPEC.md) · [Engine Compatibility Map](ENGINE-COMPATIBILITY.md) · [Adoption Guide & Conformance](ADOPTION-GUIDE.md)

- **Goal:** `G63`
- **Status:** Proposed
- **Audited Revisions:**
  - `jayleaton/subframe` @ `bacc93dee20f7613695ee3f79427a5ff0659ab1f` (`v0.0.2`)
  - `joshuaswarren/neuralsplice` @ `3d3795959dc70b392554df9dfc06c4fd380675e5` (`OECP-1.0`)
- **Scope:** Interface contract mapping and gap analysis between SubFrame's swappable KV spill / prefix store Ports & Adapters boundary (`crates/rk-kv`, `crates/subframe`, `include/subframe_core.h`) and NeuralSplice's OECP-1.0 protocol boundaries (`docs/standard/SPEC.md`, `oecp/`, `xkv-bridge/`). This PR introduces no runtime code changes and does not modify normative `SPEC.md`.

---

## 1. Context and Architectural Thesis

`jayleaton/subframe` structures its Rust serving shell around five explicit **Ports & Adapters** (`crates/subframe/src/ports.rs`, configured via `subframe::Server::builder(core)`). Port 2 — **KV Spill / Prefix Store** — isolates tier selection, spill/restore storage mechanics, and eviction cleanup behind the `KvSpillStore` trait (`crates/rk-kv/src/spill_store.rs`) while keeping `PrefixCache` (`crates/rk-kv/src/prefix_cache.rs`) and the underlying C11 model core (`SfCoreVtableV1`, `include/subframe_core.h`) decoupled.

NeuralSplice's **OECP-1.0** (`docs/standard/SPEC.md`) solves the orthogonal multi-engine, cross-host problem across four tiers (L0–L3) and three planes (HTTP/JSON Control, C99/`uds_bin`/`shm_spsc` Fast Decode, and `OecpTensorHandle`/`cxl_shm`/`XKV1` Bulk State). Inside NeuralSplice today, KV spill and prefix persistence are implemented by four concrete stores (`oecp/oecp/prefix_cache.py`, `xkv-bridge/xkv/ssd_kv.py`, `xkv-bridge/xkv/cold_store.py`, and `oecp/oecp/cxl_shm.py`) plus an in-memory block-table index (`xkv-bridge/xkv/prefix_tree.py`), without a unified swappable port trait.

### Core Impedance Mismatch

| Architectural Axis | SubFrame (`rk-kv` / `subframe_core.h`) | NeuralSplice OECP-1.0 (`SPEC.md` / `oecp` / `xkv-bridge`) |
|---|---|---|
| **State Visibility** | **100% opaque `slot_id` (`u32`)**: KV/SSM layout, dtype, RoPE, and quant stay private inside `SfCore`; `KvSpillStore` is a policy + lifecycle seam around `core_slot_spill`/`core_slot_restore`. | **Canonical self-describing state (`OecpStateDescriptor`)**: L2 requires explicit per-layer `kv_attn`/`mla_latent`/`recurrent_gdn` shapes, `rope`, `dim_order`, encodings, and verified byte payloads for cross-engine portability. |
| **Scope & Lifetime** | Single engine (or lockstep TP/PP `CoreCluster`); `slot_id` is ephemeral and dies with the process. | Cross-engine, cross-process, cross-host; prefix stores (`oecp.prefix_cache`, `xkv.cold_store`) are restart-durable and content-addressed. |
| **Prefix Identity** | 64-bit truncated SHA-256 (`KvBlockId(u64)`) chained per `kv_page_tokens` over `(tokens, vision_spans)`; no model/vocab/layout salt. | 256-bit SHA-256 (`oecp.prefix_cache._key`) or 224-bit `XKt1` tagged parallel tensor digest salted with `model_id`, `vocab_fingerprint`, `quant`, `rope`, `default_kv_format`, and `layers`. |
| **Transfer Granularity** | Synchronous, blocking, whole-slot call on the dedicated engine thread. | Layer-pipelined streaming chunks `[tail_offset_tokens, n_tokens)` + recurrent `STATE` frames with bounded read-ahead (`prefetch()`). |
| **Tiering Abstraction** | Explicit 3-tier port (`Device`, `HostRam`, `Nvme`), `KvBudget`, `TierUsage`, swappable `select_spill_tier`, `on_evict`, and single-entry quarantine. | No unified tiering port in OECP-1.0; each store manages its own budget, eviction policy, and 2 GiB free-disk floor; adds a 4th non-coherent fabric tier (`cxl_shm`). |

### Boundary Topology

```text
SubFrame Serving Shell (Single Engine / Lockstep CoreCluster)
  Server::builder(core).kv_spill_store(Arc<dyn KvSpillStore>)
    │
    ├── PrefixCache (rk-kv: PrefixKey + VisionHashSpan + LRU + TierUsage + Quarantine)
    │     ├── KvSpillStore Port (can_spill, select_spill_tier, spill, restore, on_evict)
    │     │     └── Default: CoreKvSpillStore ──► KvSlotSpillOps (core_slot_spill/restore)
    │     └── KvSlotExecutor (DirectSlotExecutor | CoreCluster multi-rank lockstep)
    │           └── C11 SfCoreVtableV1 (opaque slot_id: alloc/free/clone_cow/spill/restore + draft_*)
    │
    ▼  [Bridge A: SubFrame-as-OECP-Engine]               ▲  [Bridge B: NeuralSplice OecpSpillPort]
    │  L0/L1: zero ABI change (opaque local prefix)      │  Adopts KvSpillStore pattern across:
    │  L2:    requires additive SF_EXT_OECP_STATE_IO_V1  │   • oecp.prefix_cache.PrefixCache (Nvme durable)
    │                                                    │   • xkv.ssd_kv.PrefixSpill        (Nvme O_DIRECT)
    ▼                                                    │   • xkv.cold_store.ColdStore      (Nvme hit-promoted)
OECP-1.0 Port Boundaries                                 │   • oecp.cxl_shm.CxlShmRegion     (Fabric non-coherent)
  ├── L0 Control Plane:   GET /.well-known/oecp, GET /v1/oecp/stats, vocab_fingerprint
  ├── L1 Decode Plane:    oecp.h / uds_bin / shm_spsc (session_*, prefill, verify_batch, commit_rewind, checkpoint_*)
  └── L2 Bulk State Plane: state_describe (OecpStateDescriptor), state_export, state_import (OecpTensorHandle / cxl_shm / XKV1)
```

---

## 2. Architecture Decisions

### D1. Keep SubFrame's opaque `slot_id` untouched for OECP L0/L1; gate OECP L2 portability on an additive `v1.x` extension

SubFrame's `SfCoreVtableV1` (`232` bytes on 64-bit) intentionally forbids exposing KV internals so cores can implement arbitrary paged, MLA, or hybrid GDN/SSM layouts with zero shell edits.

- **Today (no SubFrame ABI change):** A SubFrame server can conform to OECP-1.0 **L0 + L1** directly, keeping its `PrefixCache` + `KvSpillStore` engine-internal behind `OECP_SESSION_FLAG_COLD` (`0` = allow prefix reuse, `1` = bypass cache) and reporting hits/reused tokens via `GET /v1/oecp/stats`. It `MUST` advertise `state_export: "absent"` and `state_import: "absent"` (fail-closed per `SPEC.md` §2).
- **For cross-engine OECP L2:** Rather than breaking `SfCoreVtableV1`, SubFrame cores opting into OECP L2 export/import register an additive named extension via `sf_core_query_extension_v1("subframe.oecp_state_io.v1")` (following the exact `SfExtensionHeader` pattern in `include/subframe_ext.h`) exposing `slot_describe`, `slot_export`, and `slot_import` backed by `OecpStateDescriptor` and `OecpTensorHandle`/`XKV1`.

### D2. Adopt SubFrame's `KvSpillStore` Ports & Adapters separation as an internal OECP-1.0 storage port (`OecpSpillPort`), widened to 4 tiers and canonical identity

NeuralSplice should adopt SubFrame's clean separation between **cache orchestration** (LRU, hit tracking, quarantine, tier accounting) and **spill backend adapters** (`can_spill`, `select_spill_tier`, `spill`, `restore`, `on_evict`) across `oecp/` and `xkv-bridge/`, with three OECP-specific upgrades:

1. **Four tiers:** `Device`, `HostRam`, `Nvme`, and **`Fabric`** (covering `cxl_shm` non-coherent pools and RDMA remote KV pools).
2. **Canonical record identity:** Replace `KvSpillRecord`'s bare `(slot_id, KvBlockId(u64))` with a validated `(OecpStateDescriptor, quant, key_sha256_256bit, tail_offset_tokens, exact_bytes)`.
3. **Pipelined restore & safety floors:** Support optional asynchronous `prefetch(key)` (matching `SpilledLayers.prefetch` / `ColdLayers.prefetch`) and enforce NeuralSplice's mandatory **2 GiB free-disk floor** (`_FREE_FLOOR` / `FREE_DISK_FLOOR`) and `0600`/`0700` POSIX permissions (`SPEC.md` §8).

### D3. Never export SubFrame's 64-bit `KvBlockId` directly as an OECP `prefix_hash`

`PrefixKey` (`rk-kv/src/prefix_key.rs`) truncates SHA-256 to 64 bits and omits model, tokenizer, quantization, RoPE, and layer-format metadata. Crossing into OECP L2 `MUST` construct a full 256-bit digest binding `(model_id, weight_quant, vocab_fingerprint, oecp_state_version, pos0, rope, default_kv_format, layers, token_ids_sha256, vision_spans_sha256)` (matching `oecp/oecp/prefix_cache.py:_key` plus multimodal spans).

### D4. Preserve fail-closed wire rejection (`T2.3`) while adopting SubFrame's single-entry quarantine in the Coordinator

OECP-1.0 `T2.3` requires `state_import` to reject corrupted payloads or descriptor mismatches loudly (`OECP_ERR_INTEGRITY` / `OECP_ERR_STATE_FORMAT` / `OECP_ERR_VOCAB_MISMATCH`) before mutating session state. SubFrame's `PrefixCache::quarantine_on_recoverable_err` (`rk-kv/src/prefix_cache_tier.rs`) proves the complementary coordinator rule:

- **Fatal errors** (`SF_ERR_BACKEND`, `SF_ERR_INTERNAL` ↔ `OECP_ERR_INTERNAL`) propagate immediately and fail the session closed.
- **Recoverable cache-entry errors** (`SF_ERR_IO`, `SF_ERR_INVALID_SLOT` ↔ `OECP_ERR_INTEGRITY` on a spilled entry, `OECP_ERR_INVALID_ARG` on a stale slot) quarantine **only the corrupt entry** (`on_evict` + free/unlink), leave sibling entries healthy, and fall back to a cold cache miss (fresh prefill).

### D5. Keep target and external-drafter KV spill decoupled in OECP L2, preserving SubFrame's unsynced-reset invariant

SubFrame couples target and drafter slots inside `PrefixCache` (`draft_spill_slot` / `draft_restore_slot`, rolling back target spill if `draft_spill_slot` fails and marking `drafter_state_synced = false` if drafter spill/restore is unavailable or fails). In OECP-1.0, external drafters are independent L1 sessions (`draft` + `commit_rewind`) potentially hosted on a separate accelerator or process. Therefore:

- Each engine persists/transfers its own `OecpStateDescriptor` keyed by its own `(model_id, vocab_fingerprint)`.
- At the Coordinator, a target prefix hit survives a drafter spill/restore failure or capability absence (`!SF_DRAFTER_FLAG_SUPPORTS_SPILL`) by calling `session_reset` on the drafter and setting `drafter_state_synced = false` (never cloning stale drafter state).

---

## 3. Interface-by-Interface Contract Mapping

### 3.1 Context: SubFrame's 5 Shell Ports on OECP-1.0

| SubFrame Port (`crates/subframe/src/ports.rs`) | SubFrame Boundary | OECP-1.0 Boundary | Mapping Status |
|---|---|---|---|
| **1. Model Core & KV** | `SfCoreVtableV1` (`include/subframe_core.h`), `CoreSource`, `InferenceBackend` | L0 (`/.well-known/oecp`), L1 (`oecp.h` / `uds_bin` / `shm_spsc`), L2 (`state_*`) | L0/L1 direct; L2 blocked by opaque `slot_id` (**GAP-01**) |
| **2. KV Spill / Prefix Store** *(primary focus)* | `KvSpillStore`, `KvSlotSpillOps`, `KvSpillRecord`, `PrefixCache`, `KvSlotExecutor` | L0 `cache` stats + `FLAG_COLD`, L2 `prefix_hash` dedup + bulk bindings (`cxl_shm`, `XKV1`, `oecp.prefix_cache`) | Partial; missing unified OECP spill/tier port (**GAP-01..12**) |
| **3. Tokenizer & Prompt Formatter** | `Tokenizer`, `PromptFormatter` | L0 `tokenizer` (`vocab_size`, `eos_token_ids`, `vocab_fingerprint`) | Direct; shell computes `OECP_VOCAB_PROBE_V1` (**GAP-10**) |
| **4. Output / Tool & Reasoning Codec** | `OutputCodec`, `OutputCodecStream` | Out of scope for OECP-1.0 (OpenAI HTTP layer above token IDs) | Orthogonal (no conflict) |
| **5. Scheduler / Speculation Policy** | `SchedulerPolicy` (`select_decode_route`, `select_draft_width`, `on_verify_observation`) | Coordinator layer (Neural Reflex / Neural Conductor driving `max_k` via `managed_round` + `OecpStepMetrics`) | Complementary; SubFrame owns local batching, OECP steers depth |

### 3.2 `KvSpillStore` & Tier Types (`rk-kv/src/spill_store.rs`, `lib.rs`) → OECP-1.0

| SubFrame Type / Method | Exact SubFrame Contract | OECP-1.0 Equivalent / Target Boundary | Delta / Gap |
|---|---|---|---|
| `KvSpillStore::can_spill(&self, config)` | Default `config.supports_slot_spill`; out-of-core adapters may return `true` even when core lacks `SF_CORE_CAP_SLOT_SPILL`. | L0 `features.state_export` + `transports.bulk_state` + coordinator-attached store availability. | OECP has no separate `slot_spill` feature flag distinct from `state_export` (**GAP-01**, **GAP-04**). |
| `KvSpillStore::select_spill_tier(&self, config, usage, estimated_bytes) -> Option<KvTier>` | Default prefers `Nvme` over `HostRam` within `KvBudget`; `PrefixCache` rejects `Some(KvTier::Device)` and falls back to LRU eviction on `None`. | No OECP-1.0 equivalent; `oecp.prefix_cache`, `xkv.ssd_kv`, `xkv.cold_store`, and `oecp.cxl_shm` each enforce isolated limits. | Missing unified tier selector and `Fabric` (`cxl_shm`/RDMA) tier (**GAP-04**). |
| `KvSpillStore::spill(&self, record, target_tier, core_ops)` | Synchronous whole-slot offload; default delegates to `core_ops.core_slot_spill(record.slot_id)`. | L2 `state_export(sid, layer_range, token_range, target_binding)` → store `put(...)` / `PrefixSpill.spill(...)` / `CxlShmRegion.publish(...)`. | Opaque slot vs canonical bytes (**GAP-01**); blocking whole-slot vs layer-pipelined streaming (**GAP-05**). |
| `KvSpillStore::restore(&self, record, core_ops)` | Synchronous whole-slot restore to `KvTier::Device`; default delegates to `core_ops.core_slot_restore(record.slot_id)`. Must preserve `record.tier` during rollback restore. | Store `get(...)` / `CxlShmRegion.read_view(...)` + CRC/SHA-256 verification → L2 `state_import(sid, descriptor, source_binding)`. | Same opacity & streaming gaps (**GAP-01**, **GAP-05**); quarantine semantics split (**GAP-08**). |
| `KvSpillStore::on_evict(&self, record)` | Called on LRU eviction, quarantine, and `clear_exec` whenever `entry.tier != KvTier::Device`. | `SpilledLayers.release()` (`BlockStore.free`), `ColdStore.discard()`, `oecp.prefix_cache._trim()`, `CxlShmRegion.reset()`. | No standardized eviction callback in OECP L2; `CxlShmRegion` lacks per-slot reclamation (whole-region `reset()` only) (**GAP-04**). |
| `KvSlotSpillOps` (`core_slot_spill`, `core_slot_restore`) | Narrow core hook trait blanket-implemented over `KvSlotExecutor` (single-rank or multi-rank lockstep). | OECP L2 engine-side `state_export` / `state_import` (or `SF_EXT_OECP_STATE_IO_V1` on SubFrame cores). | `KvSlotSpillOps` passes only `slot_id: u32`, no descriptor, token range, or bulk handle (**GAP-01**). |
| `KvSpillRecord<'a>` | `{ slot_id, content_id: KvBlockId(u64), seq_len, estimated_bytes, tier, page_blocks: &[KvBlockId] }` | `OecpStateDescriptor` + `prefix_hash` (256-bit) + `tail_offset_tokens` + `OecpTensorHandle` / `XKV1` stream. | Lacks model/vocab/layout identity (**GAP-02**), exact variable-size accounting (**GAP-09**), and partial-tail offsets (**GAP-05**). |
| `KvTier` | `Device \| HostRam \| Nvme` | Local VRAM/UMA (`Device`), `posix_shm`/`linux_memfd`/`macos_iosurface` (`HostRam`), `oecp.prefix_cache`/`xkv.ssd_kv`/`xkv.cold_store` (`Nvme`), **`cxl_shm`/RDMA (`Fabric`)**. | `KvTier` omits non-coherent shared-memory / RDMA fabric tier (**GAP-04**). |
| `KvBudget` & `TierUsage` | Per-tier byte caps (`device_bytes`, `host_ram_bytes`, `nvme_bytes`) and live usage (`*_bytes_used`, `cached_entries`, `spilled_entries`, `cached_tokens`, `cached_blocks`). | `hardware.memory_available_bytes` (L0), `OecpStepMetrics.kv_bytes_used` (L1), `cache.*` counters (L0 `/v1/oecp/stats`), per-store `max_bytes` + `FREE_DISK_FLOOR` (`2 GiB`). | `/v1/oecp/stats` lacks spill/restore/eviction/tier-bytes counters (**GAP-10**); SubFrame lacks `FREE_DISK_FLOOR` (**GAP-09**). |

### 3.3 `PrefixCache`, `PrefixKey`, `KvSlotExecutor`, & `SfCoreVtableV1` → OECP-1.0 L0 / L1 / L2

| SubFrame Component / Operation | Exact SubFrame Semantics | OECP-1.0 Boundary Mapping | Gap Ref |
|---|---|---|---|
| `PrefixCacheConfig::from_model_desc` | Derives `kv_page_tokens`, static `bytes_per_token`, `max_cached_slots`, `hybrid_ssm` (`SF_STATE_RECURRENT_SSM`), `supports_slot_cow`, `supports_slot_spill` from `SfModelDesc`. | L0 `models[i]` (`state_topology`, `exactness`, `features`). | Linear `bytes_per_token` misprices constant-size hybrid recurrent states (**GAP-09**); `SfModelDesc` lacks RoPE/dim-order/kv-dtype/`vocab_fingerprint` (**GAP-10**). |
| `PrefixKey` (`rk-kv-page-v1:`, `rk-kv-key-v1:`) + `VisionHashSpan` (`rk-vision-v1:`) | Chained 64-bit SHA-256 per `kv_page_tokens` block incorporating `(prev_block, start, end, tokens, vision_spans)`; `common_prefix_len_with_vision` enforces image-span equality before cut. | L2 `prefix_hash` + `oecp.prefix_cache._key` + `xkv.prefix_digest.compute` (`XKt1`) + `xkv.prefix_tree.PrefixTree` (128-bit keyed BLAKE2b chained block hashes). | 64-bit unsalted key collisions (**GAP-02**); OECP has no multimodal `vision_spans` in `OecpStateDescriptor` or `prefix_cache` (**GAP-03**). |
| `clone_prefix_slot_exec` + `slot_clone_cow` + last-slot adoption | Restores spilled slot if needed, clones `[0..matched_tokens)` via `slot_clone_cow`, adopts `src_slot` on `NoFreeSlots` when `entry.len() == matched_tokens`, returns `first_greedy_token` on exact greedy hit (`temperature <= 0`). | L1 `session_open(flags & ~FLAG_COLD)` (engine-internal reuse) OR L2 `state_import` (`descriptor.next_token` mirrors `first_greedy_token`). | L1 has no `session_clone_cow` or last-slot adoption; `OecpStateDescriptor.next_token` lacks explicit greedy-only precondition (**GAP-06**). |
| Hybrid-SSM matching (`hybrid_ssm == true`) & `SF_ERR_STATE_NOT_REPLAYABLE` | Only exact-entry-length prefix matches (`raw_common == entry_len`) are allowed; `StateNotReplayable` returns clean miss (`Ok(None)`). | L1 `exactness.rollback_strategy` + `OECP_ERR_ROLLBACK_RANGE`; L2 `recurrent_gdn`/`ssm_mamba` `STATE` frames carry final state at `n_tokens` only. | Must align exact-length / checkpoint-boundary gating on hybrid & looped caches (**GAP-11**). |
| `cache_post_prefill_with_drafter_sync_exec` | Clones post-prefill slot into cache; spills LRU when over `budget.device_bytes`, evicts when over `max_cached_slots`; tracks `drafter_synced`. | Coordinator calls `state_export` → `OecpSpillPort::put` (optionally hit-promoted as in `xkv.cold_store.ColdStore`). | SubFrame caches every post-prefill slot eagerly in-memory (ephemeral across restarts); `ColdStore` is restart-durable and hit-promoted (**GAP-12**). |
| Drafter lockstep (`draft_clone_slot`, `draft_spill_slot`, `draft_restore_slot`) | Spills/restores drafter alongside target if `SF_DRAFTER_FLAG_SUPPORTS_SPILL`; rolls back target spill (with `record.tier = target_tier`) on `draft_spill_slot` error; falls back to `draft_reset_slot` + `drafter_synced = false`. | Independent OECP L1 drafter session (`draft`, `commit_rewind`, `session_reset`). | No coupled multi-session spill/restore primitive in OECP-1.0 (**GAP-07**). |
| Multi-rank `CoreCluster` (`CoordinatorCluster` + `dist_follower`) | Broadcasts `OP_SLOT_SPILL`, `OP_SLOT_RESTORE`, `OP_SLOT_CLONE_COW`, `OP_DRAFT_*` with `FLAG_REQUIRE_ACK` across TP/PP/EP ranks (`SfKvGroupMode`). | L0 `models[i].parallelism` (`tp_size`, `vendors`, `exactness_scope`) — explicitly discovery-only (`SPEC.md` §3.1). | OECP-1.0 defines no multi-rank sharded KV gather/scatter or lockstep spill collective (**GAP-10**). |

### 3.4 Existing NeuralSplice Stores Mapped onto an Adopted `OecpSpillPort`

If NeuralSplice introduces a SubFrame-inspired swappable spill/prefix store port in `oecp/`, every existing NeuralSplice storage module maps cleanly as a concrete adapter:

| NeuralSplice Module | Target `KvTier` | Addressing & Integrity | Durability & Eviction | Streaming / Prefetch | Current Limitation vs. Unified Port |
|---|---|---|---|---|---|
| `oecp/oecp/prefix_cache.py` (`PrefixCache`) | `Nvme` | 256-bit SHA-256 `(state_fingerprint, token_sha256)` + `OECPKV01` header + CRC-32 + streaming byte compare | Restart-durable POSIX dir (`0700`), `flock`, mtime LRU, `max_bytes`, 2 GiB free floor | Whole-blob `bytes` (`put`/`get`) | Synchronous whole-blob copy; no layer streaming or `vision_spans`. |
| `xkv-bridge/xkv/ssd_kv.py` (`BlockStore` + `PrefixSpill`) | `Nvme` | Per-layer `Record` over unlinked `O_DIRECT` 1 MiB pages + 16 MiB windowed GF(2) CRC-32 | Ephemeral (unlinked at open, `0600`), heap-freed pages, 2 GiB free floor | Per-layer `SpilledLayers.prefetch()` bounded read-ahead + atomic rollback | Bound to `wire._Prefix` / numpy arrays; no standalone tier selector. |
| `xkv-bridge/xkv/cold_store.py` (`ColdStore` + `ColdLayers`) | `Nvme` | 256-bit `prefix_hash` + `.bin` + atomic `.json` manifest + background SHA-256 verification | Restart-durable (`scan()`/`seed()`), hit-promoted (`remember()`), mtime LRU, `max_bytes`, 2 GiB free floor | `mmap` zero-copy + `MADV_WILLNEED` `prefetch()` | Coupled to `xkv.node.fetch` peer `addr` tuple; 2-slot async writer queue. |
| `oecp/oecp/cxl_shm.py` (`CxlShmRegion`) & `oecp/c/oecp_shm.{h,c}` | `Fabric` *(new tier)* | Base-relative 64-bit offsets (`OCXL`), 64B cache-line slots, `prefix_hash_lo` (u64) + slot & payload CRC-32 | Volatile / fabric-backed (`0600`), 2-tier lock (`RLock` + `fcntl`), visibility `msync` barriers | Zero-copy `read_view()` (`memoryview`) | No per-slot eviction (`reset()` clears entire arena); `prefix_hash_lo` is only 64 bits. |
| `xkv-bridge/xkv/prefix_tree.py` (`PrefixTree`) | `Device` / `HostRam` index | Chained 128-bit keyed BLAKE2b (`digest_size=16`) per `DEFAULT_BLOCK_SIZE` (16) + optional namespace salt `key` + refcounts | In-memory refcounted blocks (`allocate` → `write_plan` → `commit` → `release`) | Block-granular page table | Index/allocator only (no spill/restore hooks); no `vision_spans`. |

### 3.5 Bidirectional Status & Error Code Mapping (`SfStatusCode` ↔ `oecp_status_t`)

| SubFrame `SfStatusCode` (`rk-abi/src/error.rs`) | OECP-1.0 `oecp_status_t` (`SPEC.md` §2) | Coordinator Quarantine Rule | Notes |
|---|---|---|---|
| `SF_OK` (`0`) | `OECP_OK` (`0`) | N/A | Success. |
| `SF_ERR_UNSUPPORTED` (`-6`) | `OECP_ERR_UNSUPPORTED` (`1`) | Fail closed (do not retry unsupported tier) | Also returned for unadvertised L2/L3 hooks. |
| `SF_ERR_INVALID_ARG` (`-1`), `SF_ERR_INVALID_SLOT` (`-5`) | `OECP_ERR_INVALID_ARG` (`2`) | Quarantine entry on `InvalidSlot` during clone/restore; fail closed on bad caller args | Adapter distinguishes stale cached slot from malformed caller input. |
| *(no direct SubFrame code)* | `OECP_ERR_VOCAB_MISMATCH` (`3`) | Reject before session open / import | Enforced at SubFrame shell L0/L1 boundary via `OECP_VOCAB_PROBE_V1`. |
| *(no direct SubFrame code)* | `OECP_ERR_EXACTNESS_LIMIT` (`4`) | Clamp or reject verify width | Mapped from `SfCoreLimitsV1.max_verify_tokens` + L0 startup calibration. |
| `SF_ERR_STATE_NOT_REPLAYABLE` (`-10`) | `OECP_ERR_ROLLBACK_RANGE` (`5`) | Clean miss (`Ok(None)`) on prefix clone; fail closed on explicit `commit_rewind` | Exact match for hybrid GDN/SSM non-replayable trim/clone limits. |
| `SF_ERR_ABI_MISMATCH` (`-2`), `SF_ERR_WEIGHTS` (`-9`) | `OECP_ERR_STATE_FORMAT` (`6`) | Reject before install (`T2.3`) | Also used when cross-engine descriptor/RoPE/quant differs. |
| `SF_ERR_IO` (`-7`) | `OECP_ERR_INTEGRITY` (`7`) | **Quarantine single entry** (`on_evict` + `slot_free`) → cold miss | Wire `state_import` still returns `OECP_ERR_INTEGRITY` loudly; coordinator quarantines store entry. |
| *(L3 only)* | `OECP_ERR_CARRIER_MISMATCH` (`8`) | Reject session / stage attach | Not applicable to KV spill/prefix port. |
| `SF_ERR_OUT_OF_MEMORY` (`-3`), `SF_ERR_NO_FREE_SLOTS` (`-4`), `SF_ERR_BUFFER_TOO_SMALL` (`-11`) | `OECP_ERR_CAPACITY` (`9`) | Trigger LRU spill/evict/adoption before surfacing | On `NoFreeSlots`, `PrefixCache` evicts LRU or adopts exact-length slot before returning `OECP_ERR_CAPACITY`. |
| *(single engine thread; backpressure via waiting queue)* | `OECP_ERR_BUSY` (`10`) | Safe to retry | Returned on `cxl_shm` fabric lease contention or single-flight session busy. |
| `SF_ERR_BACKEND` (`-8`), `SF_ERR_INTERNAL` (`-12`) | `OECP_ERR_INTERNAL` (`11`) | **Never quarantine/swallow; fail closed** | Device/runtime fault leaves session state undefined; must reset or close. |

---

## 4. Concrete Gap List

### Summary Table

| Gap ID | Severity | Primary Owner | Short Title | Blocks |
|---|---|---|---|---|
| **GAP-01** | **P0 (Blocker)** | SubFrame + OECP | Opaque `slot_id` vs. canonical `OecpStateDescriptor` & byte export/import | Cross-engine OECP L2 with SubFrame cores |
| **GAP-02** | **P0 (Blocker)** | Bridge / SubFrame | 64-bit unsalted `KvBlockId` vs. 256-bit layout-salted OECP `prefix_hash` | Shared multi-model / cross-engine prefix pools |
| **GAP-03** | **P1 (High)** | OECP-1.0 | Missing multimodal `VisionHashSpan` identity in `OecpStateDescriptor` & `prefix_cache` | Lossless multimodal prefix caching in OECP L2 |
| **GAP-04** | **P1 (High)** | NeuralSplice / OECP | No unified swappable `OecpSpillPort` + missing `Fabric` tier & `cxl_shm` slot eviction | Swappable spill/prefix backends across `oecp` & `xkv` |
| **GAP-05** | **P1 (High)** | SubFrame + Bridge | Synchronous whole-slot `spill`/`restore` vs. layer-pipelined & partial-tail streaming | Low-TTFT disaggregated handoff without stalling batch decode |
| **GAP-06** | **P2 (Medium)** | OECP-1.0 + Bridge | No L1 `session_clone_cow` / last-slot adoption; unguarded `next_token` temperature contract | Same-engine CoW prefix sharing through OECP L1 |
| **GAP-07** | **P2 (Medium)** | Bridge / Coordinator | Coupled target+drafter spill/restore atomicity vs. independent OECP drafter sessions | Speculative decode parity across prefix spills |
| **GAP-08** | **P2 (Medium)** | Bridge / OECP | Status code asymmetry (`SF_ERR_IO`/`InvalidSlot` quarantine vs. `OECP_ERR_INTEGRITY`) | Safe self-healing prefix stores without violating `T2.3` |
| **GAP-09** | **P2 (Medium)** | SubFrame + Bridge | Linear `bytes_per_token` mispricing hybrid recurrent state & missing 2 GiB free-disk floor | Accurate hybrid tier budgets & disk-full safety |
| **GAP-10** | **P2 (Medium)** | SubFrame + OECP | Missing `vocab_fingerprint`, spill/tier `/v1/oecp/stats` counters, and multi-rank TP KV export | Full L0 discovery, observability, and TP>1 L2 handoff |
| **GAP-11** | **P3 (Low)** | Bridge / OECP | Hybrid-SSM & looped-cache partial-prefix refusal alignment | Lossless prefix hits on Qwen3.5/3.8/4 and GLM-5.4 |
| **GAP-12** | **P3 (Low)** | SubFrame + Bridge | Ephemeral `slot_id` index vs. restart-durable `scan()`/`seed()` & hit-promoted persistence | Warm prefix reuse across engine restarts |

---

### Detailed Gap Specifications

#### GAP-01 — Opaque `slot_id` vs. Canonical `OecpStateDescriptor` & Byte Export/Import *(P0)*
- **SubFrame:** `SfCoreVtableV1` (`include/subframe_core.h`) exposes `slot_spill(core, slot_id)` and `slot_restore(core, slot_id)` with zero byte buffers, tensor handles, or layout metadata. `KvSpillStore` (`crates/rk-kv/src/spill_store.rs`) receives `KvSpillRecord` (metadata only) and `KvSlotSpillOps` (`core_slot_spill`/`core_slot_restore`); out-of-core adapters cannot extract KV tensors from a core that implements only v1.0.
- **OECP-1.0:** L2 (`SPEC.md` §5.1–5.3) requires `state_describe` (`OecpStateDescriptor`), `state_export`, and `state_import` transferring canonical `[H_kv, T, D]` KV tensors, `mla_latent` (`kv_cmpr`, `k_pe`), and `recurrent_gdn`/`ssm_mamba` states with explicit `rope`, `dim_order`, `hadamard_block`, and encodings.
- **Mismatch:** A SubFrame core cannot act as an OECP L2 prefill/decode peer without breaking opacity or adding an opt-in export seam.
- **Resolution:** Keep `SfCoreVtableV1` (`232` B) frozen; specify an opt-in SubFrame v1.x extension table (`#define SF_EXT_OECP_STATE_IO_V1 "subframe.oecp_state_io.v1"` via `sf_core_query_extension_v1`) exposing `slot_describe_oecp`, `slot_export_oecp`, and `slot_import_oecp`. Cores without this extension remain compliant OECP L0+L1 engines advertising `state_export: "absent"`, `state_import: "absent"`.

#### GAP-02 — 64-Bit Unsalted `KvBlockId` vs. 256-Bit Layout-Salted OECP `prefix_hash` *(P0)*
- **SubFrame:** `PrefixKey::new` (`crates/rk-kv/src/prefix_key.rs`) produces 64-bit truncated SHA-256 `KvBlockId(u64)` hashes (`b"rk-kv-page-v1:"`, `b"rk-kv-key-v1:"`) over `(prev_block, start, end, tokens, vision_spans)` only.
- **OECP-1.0:** `oecp/oecp/prefix_cache.py:_key` and `xkv-bridge/xkv/prefix_digest.py:compute` produce 256-bit digests (or `XKt1` + 224-bit SHA-256) explicitly binding `model_id`, `weight_quant`, `vocab_fingerprint`, `oecp_state_version`, `pos0`, `rope`, `default_kv_format`, and `layers`.
- **Mismatch:** Reusing raw `KvBlockId(u64)` in a shared multi-model, multi-quant, or cluster prefix pool risks cross-model KV corruption and birthday collisions (`~2^32` blocks).
- **Resolution:** Treat `KvBlockId` as strictly engine-local. At the OECP boundary, derive a 256-bit composite key incorporating the full `OecpStateDescriptor` layout JSON + `vocab_fingerprint` + `weight_quant` + token/vision digest (and widen `cxl_shm`'s `prefix_hash_lo: u64` slot lookup to verify a full 256-bit digest in metadata before accepting a hit).

#### GAP-03 — Missing Multimodal `VisionHashSpan` Identity in OECP-1.0 *(P1)*
- **SubFrame:** `VisionHashSpan { insert_token_pos: u32, content_hash: u64 }` (`crates/rk-kv/src/lib.rs`, `b"rk-vision-v1:"` over `dtype, width, height, channels, len, data`) is folded into both `PrefixKey` page hashes and `common_prefix_len_with_vision`.
- **OECP-1.0:** `SPEC.md` §5.1–5.2 and `oecp/oecp/prefix_cache.py` hash only `uint32[]` token IDs.
- **Mismatch:** Two multimodal prompts with identical `<image>` placeholder token IDs at the same positions but different pixel/patch payloads will collide on `prefix_hash` in OECP L2 and silently serve stale visual KV state.
- **Resolution:** Add an optional canonical `vision_spans: [{"insert_token_pos": u32, "sha256": "<64-hex>"}]` field to `OecpStateDescriptor` (omitted for text-only sessions for v1 backward compatibility) and fold sorted `vision_spans` into `oecp.prefix_cache._key` and `xkv.prefix_digest`.

#### GAP-04 — No Unified Swappable `OecpSpillPort`, Missing `Fabric` Tier, & Coarse `cxl_shm` Reclamation *(P1)*
- **SubFrame:** `KvSpillStore` cleanly abstracts `can_spill`, `select_spill_tier`, `spill`, `restore`, and `on_evict` over `KvBudget`/`TierUsage` (`Device`, `HostRam`, `Nvme`), wired once via `Server::builder(core).kv_spill_store(...)`.
- **OECP-1.0:** NeuralSplice has four separate storage modules (`oecp.prefix_cache`, `xkv.ssd_kv`, `xkv.cold_store`, `oecp.cxl_shm`) with incompatible APIs and no shared tier-selection port. In addition, SubFrame's `KvTier` has no `Fabric` tier for `cxl_shm`/RDMA, and `oecp.cxl_shm.CxlShmRegion` (`oecp/oecp/cxl_shm.py`) supports bump allocation + whole-region `reset()` rather than per-slot `evict(slot_id)` reclamation.
- **Resolution:** Define `OecpSpillPort` in `oecp/` mirroring `KvSpillStore` with 4 tiers (`Device`, `HostRam`, `Nvme`, `Fabric`), adapt the four existing stores to it, and add per-slot tombstoning / free-list reclamation to `CxlShmRegion` so `on_evict` can reclaim individual `Fabric` slots without wiping the pool.

#### GAP-05 — Synchronous Whole-Slot Spill/Restore vs. Layer-Pipelined & Partial-Tail Streaming *(P1)*
- **SubFrame:** `KvSpillStore::spill` and `restore` are synchronous, blocking, whole-slot methods executed on the dedicated scheduler engine thread (`crates/rk-scheduler/src/scheduler_admit.rs`, `scheduler_prefill.rs`). `KvSpillRecord` has no `layer_range` or `tail_offset_tokens`.
- **OECP-1.0:** `SPEC.md` §5.2–5.3, `xkv.transport`, `xkv.ssd_kv.SpilledLayers`, and `xkv.cold_store.ColdLayers` explicitly pipeline layer-by-layer transfer and bounded async read-ahead (`prefetch()`) to hide NVMe/network latency behind prefill, and transfer only `[tail_offset_tokens, n_tokens)` on two-segment prefix hits.
- **Mismatch:** Running remote RDMA or multi-GiB NVMe restore synchronously inside SubFrame's engine thread stalls every other active batch slot's decode step.
- **Resolution:** Support non-blocking `prefetch(key)` and layer-streaming handles on `OecpSpillPort` (with a synchronous whole-slot compatibility wrapper for `CoreKvSpillStore`). In SubFrame, stage out-of-core restores asynchronously before admitting the waiting request onto the hot engine thread.

#### GAP-06 — L1 CoW Slot Cloning, Last-Slot Adoption, and `next_token` Determinism Preconditions *(P2)*
- **SubFrame:** `PrefixCache::clone_prefix_slot_exec` relies on `slot_clone_cow(src, prefix_tokens)`, adopts `src_slot` in place when `NoFreeSlots` occurs on an exact-length match (`crates/rk-kv/tests/last_slot_adopt.rs`), and bypasses final-token prefill via `first_greedy_token` only when `allow_exact = (temperature <= 0.0)` (`scheduler_admit.rs:151`).
- **OECP-1.0:** L1 (`SPEC.md` §4.1–4.2) has `session_open` and `checkpoint_create`/`checkpoint_restore`, not `session_clone_cow`. L2 `OecpStateDescriptor.next_token` carries the exact analog of `first_greedy_token`, but `SPEC.md` §5.3 does not state whether `next_token` was sampled greedily or stochastically.
- **Resolution:** Document `OecpStateDescriptor.next_token` as greedy-argmax under reference mode (or add an optional `next_token_mode: "greedy" | "sampled"` field) so coordinators only bypass final-token prefill when sampling parameters match. Keep CoW cloning and last-slot adoption engine-internal under L1 (`FLAG_COLD = 0`), or add an optional L1 `session_clone(src_sid, prefix_tokens)` capability in OECP-1.1.

#### GAP-07 — Coupled Target + External-Drafter Spill/Restore Atomicity *(P2)*
- **SubFrame:** `PrefixCache::spill_lru_exec` and `clone_prefix_slot_exec` coordinate `draft_spill_slot` / `draft_restore_slot` in lockstep with target `spill_store`, rolling back target spill with `rollback_record.tier = target_tier` if `draft_spill_slot` fails and clearing `drafter_synced` when rollback or restore fails (`crates/rk-kv/tests/drafter_spill_parity.rs`).
- **OECP-1.0:** External drafters are separate L1 sessions (`draft`, `commit_rewind`), and L2 `OecpStateDescriptor` represents a single model's state with no linked drafter handle or `drafter_state_synced` provenance field.
- **Resolution:** Keep target and drafter L2 state stores independent; implement SubFrame's fail-safe state machine in NeuralSplice's Coordinator (on target prefix hit: attempt drafter prefix restore if supported; on miss, capability absence, or recoverable error, call `session_reset` on the drafter and run target-only or re-absorb without invalidating the target hit).

#### GAP-08 — Error Taxonomy & Quarantine Semantics Asymmetry *(P2)*
- **SubFrame:** `quarantine_on_recoverable_err` (`rk-kv/src/prefix_cache_tier.rs`) fails closed on `StatusCode::Backend | StatusCode::Internal`, and quarantines only the failing entry (`on_evict` + `slot_free` + `Ok(None)`) on recoverable errors like `Io` or `InvalidSlot` (`crates/rk-kv/tests/restore_quarantine.rs`).
- **OECP-1.0:** `oecp_status_t` collapses storage I/O faults and checksum/framing corruption into `OECP_ERR_INTEGRITY` (or `OECP_ERR_INTERNAL`), and `SPEC.md` §5.3 / `T2.3` require rejecting bad imports loudly without defining a standard coordinator quarantine transition.
- **Resolution:** Standardize the §3.5 mapping table: engines and wire parsers `MUST` still return `OECP_ERR_INTEGRITY` / `OECP_ERR_STATE_FORMAT` loudly (passing `T2.3`), while `OecpSpillPort` callers treat `OECP_ERR_INTEGRITY` from a *cached* entry as recoverable quarantine (`on_evict` + unlink + cold prefill) and `OECP_ERR_INTERNAL` as fatal fail-closed.

#### GAP-09 — Static `bytes_per_token` Estimation & Missing Free-Disk Safety Floor *(P2)*
- **SubFrame:** `PrefixCacheConfig::from_model_desc` (`crates/rk-kv/src/prefix_key.rs`) computes `bytes_per_token = (kv_pool_bytes + recurrent_pool_bytes) / (max_batch_slots * max_seq_len)` and estimates every entry as `tokens.len() * bytes_per_token`. Neither `PrefixCache` nor `CoreKvSpillStore` enforces a filesystem free-space floor.
- **OECP-1.0 / XKV:** Hybrid recurrent layers (`recurrent_gdn`, `ssm_mamba`, `short_conv`) have **constant** byte size independent of `tokens.len()`, and mixed per-layer precision (`layer_formats`) varies bytes per token by layer. All NeuralSplice NVMe stores (`oecp.prefix_cache` `_FREE_FLOOR`, `xkv.ssd_kv` / `xkv.cold_store` `FREE_DISK_FLOOR`) enforce a `2 GiB` free-disk floor and `0600`/`0700` permissions before writing.
- **Resolution:** Replace single-scalar `estimated_bytes` at the OECP port with exact descriptor-derived `kv_bytes(tokens) + recurrent_bytes`, and require every NVMe-backed `KvSpillStore` / `OecpSpillPort` adapter to enforce the 2 GiB free-disk floor and `0600`/`0700` permissions before allocating/writing.

#### GAP-10 — Discovery (`vocab_fingerprint`), Spill/Tier Telemetry, and Multi-Rank TP KV Export *(P2)*
- **SubFrame:** `SfModelDesc` lacks OECP's `vocab_fingerprint` (`OECP_VOCAB_PROBE_V1`), `rope_style`/`rope_theta`, `dim_order`, and `kv_dtype`. `CoreCluster` executes `slot_spill`/`slot_restore` in lockstep across TP/PP/EP ranks (`SfKvGroupMode`: `EVEN_SHARD`, `REPLICATED`, `UNEVEN_SPLIT`).
- **OECP-1.0:** `GET /v1/oecp/stats` (`SPEC.md` §3.4) reports only `cache.{prefix_hits, prefix_tokens_reused, state_exports, state_imports}` — omitting SubFrame's `prefix_spills`, `prefix_restores`, `prefix_evictions`, and per-tier byte usage (`TierUsage`). Furthermore, `models[i].parallelism` (`SPEC.md` §3.1) is strictly discovery-only and specifies no collective gather/scatter for sharded TP KV export.
- **Resolution:**
  1. Compute `vocab_fingerprint` in SubFrame's L0 HTTP layer using `rk-tokenizer` (`Tokenizer::encode(OECP_VOCAB_PROBE_V1)`).
  2. Extend `GET /v1/oecp/stats` `cache` additively (optional fields, backward-compatible with L0) with `prefix_spills`, `prefix_restores`, `prefix_evictions`, and `tier_bytes_used: {device, host_ram, nvme, fabric}`.
  3. For `tp_size > 1` cores, advertise `state_export: "absent"` unless the Rank 0 coordinator gathers all `kv_group_start..kv_group_start+kv_group_count` shards into canonical `[H_kv, T, D]` order before export.

#### GAP-11 — Hybrid-SSM & Looped-Cache Partial-Prefix Refusal Alignment *(P3)*
- **SubFrame:** When `SF_STATE_RECURRENT_SSM` is set, `PrefixCache` forbids partial prefix matching (`raw_common == entry_len` only); `SF_STATE_LOOPED_STEPS` exists in `SfModelDesc.state_flags`, though `PrefixCacheConfig` currently keys only on `SF_STATE_RECURRENT_SSM`.
- **OECP-1.0 / XKV:** `SPEC.md` §5.2 allows `tail_offset_tokens > 0` for attention layers while requiring final `STATE` frames at `n_tokens`, and `xkv-bridge/SPEC.md` explicitly refuses two-segment prefix handoff and layer slicing for looped/indexed caches (GLM-5.4 `loop`/`index`).
- **Resolution:** Gate partial-prefix reuse (`tail_offset_tokens < entry_len`) off whenever either `recurrent_layers` is non-empty (without a boundary snapshot at `tail_offset_tokens`) or `SF_STATE_LOOPED_STEPS` / XKV `loop`/`index` is present.

#### GAP-12 — Ephemeral `slot_id` Index vs. Restart-Durable `scan()`/`seed()` & Hit-Promoted Persistence *(P3)*
- **SubFrame:** `PrefixCache::entries` lives only in RAM keyed by live `cache_slot: u32`; on process restart or core reload (`allow_reload`), previously spilled NVMe files cannot be re-attached because `KvSpillStore` has no cold-start `scan()` / `seed()` hook and no way to materialize a `slot_id` from disk without an existing slot.
- **OECP-1.0 / XKV:** `oecp.prefix_cache.PrefixCache` uses the directory itself as the durable index, and `xkv.cold_store.ColdStore` implements crash-safe `scan()` + `seed()` across restarts with hit-promoted persistence (writing to durable NVMe only after a prefix answers a hit, avoiding write amplification on one-shot prompts).
- **Resolution:** Keep restart-durable prefix indexing at the OECP L2 / Coordinator layer (importing into a fresh `sid` via `state_import` on cold miss) or add an optional `scan`/`seed` lifecycle to `OecpSpillPort` with configurable persistence policy (`eager` vs. `hit_promoted`).

---

## 5. Incremental Implementation & Verification Path

Each phase is independently shippable and gated by existing test suites without breaking either project's frozen v1 ABI:

| Phase | Scope | Concrete Deliverables | Verification Gates |
|---|---|---|---|
| **Phase 1: SubFrame OECP L0 + L1 Adapter** | Zero SubFrame ABI changes (`SfCoreVtableV1` untouched) | Add `GET /.well-known/oecp` + `GET /v1/oecp/stats` (computing `vocab_fingerprint` from `rk-tokenizer`, advertising `state_export/import: "absent"`, mapping `PrefixCache` metrics) + L1 `uds_bin` session loop over `CoreHandle` (`FLAG_COLD` toggles `enable_prefix_cache`). | `oecp-verify --level L0` (`T0.1`–`T0.4`), `oecp-verify --level L1` (`T1.1`–`T1.3`, `T1.5`), `cargo test -p rk-kv`. |
| **Phase 2: Unified `OecpSpillPort` in NeuralSplice** | Internal refactor in `oecp/` + `xkv-bridge/` | Introduce swappable `OecpSpillPort` (`can_spill`, `select_spill_tier`, `spill`, `restore`, `prefetch`, `on_evict`, 4-tier `Device\|HostRam\|Nvme\|Fabric`, 2 GiB free floor, quarantine rule); wrap `oecp.prefix_cache`, `xkv.ssd_kv`, `xkv.cold_store`, and `oecp.cxl_shm` (adding per-slot reclamation to `CxlShmRegion`); add optional `vision_spans` to `OecpStateDescriptor` and `oecp.prefix_cache._key`. | `pytest oecp/tests/ xkv-bridge/tests/unit/`, planted-fault quarantine + disk-floor + multimodal collision tests, `T2.1`–`T2.3`. |
| **Phase 3: Cross-Engine L2 via `SF_EXT_OECP_STATE_IO_V1`** | Opt-in SubFrame v1.x extension (`include/subframe_ext.h`) | Define `SfOecpStateIoExtV1` (`slot_describe_oecp`, `slot_export_oecp`, `slot_import_oecp`) discovered via `sf_core_query_extension_v1`; implement reference support in `rk-mock-core` and bridge to `OecpSpillPort` / `XKV1` / `cxl_shm` with 256-bit layout-salted keys and `tp_size == 1` guard (or Rank 0 gather). | `cargo test -p rk-abi --test c_abi_parity`, `cargo test -p rk-kv --test spill_store_port --test drafter_spill_parity --test restore_quarantine`, `oecp-verify --level L2` (`T2.1`–`T2.4`). |
