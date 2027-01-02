# LayerSplice ABI v1

Per-layer / per-component heterogeneous engine handoff. One activation tensor crosses
a process boundary per switch; the mailbox is a single-producer/single-consumer (SPSC)
shared-memory channel. No HTTP, no JSON, no serialization layer on the data path.

Status: **frozen for adapter integration** (2026-12-10). Bump `abi_version` on any
header-layout or protocol change.

## 1. Transport objects

A **session** is a directory `/dev/shm/layersplice-<session_id>/` containing:

| File | Purpose |
|---|---|
| `ctrl.fifo` | session lifecycle + plan handshake (tiny control channel; see §5) |
| `<name>.shm` | one SPSC channel's shared memory (memfd materialized to /dev/shm) |
| `session.json` | registry: channel names, shape, dtype, peer pids, api version |

A **channel** carries hidden-state buffers in exactly one direction. Bidirectional
communication uses two channels (`a2b.shm`, `b2a.shm`).

Channel names are alphanumeric plus `-_`, ≤ 48 chars.

## 2. Shared-memory layout

All fields little-endian, naturally aligned. `W`/`R` = written by writer / reader only.

| Offset | Size | Type | W/R | Field |
|---:|---:|---|:---:|---|
| 0 | 4 | u32 | W | magic `0x4C535031` ("LSP1") |
| 4 | 4 | u32 | W | abi_version = 1 |
| 8 | 4 | u32 | W | dtype: 1=fp16, 2=bf16, 3=fp32, 4=u32 |
| 12 | 4 | u32 | W | ndim (2 or 3) |
| 16 | 8 | u64 | W | capacity: payload bytes (shape B·S·D·dsize) |
| 24 | 24 | u8[24] | W | name (NUL-padded channel name) |
| 48 | 4 | u32 | R/W | **w_waiters** — parked consumer count for `write_seq` (Windows cross-process Dekker gate; 0 on POSIX) |
| 52 | 4 | u32 | R/W | **r_waiters** — parked producer count for `read_seq` (Windows cross-process Dekker gate; 0 on POSIX) |
| 56 | 4 | u32 | W | **progress** — bumped (release store) after each prompt batch a worker finishes before its reply, and after each batch it reads again for a rewind. A consumer whose wait runs out may read it to tell a long prefill from a stalled worker. Optional: 0 forever means the producer reports nothing |
| 60 | 4 | — | — | reserved, zero |
| 64 | 4 | u32 | W | **write_seq** — futex/doorbell word, producer doorbell |
| 68 | 60 | — | — | pad to next cache line |
| 128 | 4 | u32 | R | **read_seq** — futex word, consumer ack |
| 132 | 60 | — | — | pad |
| 192 | 4 | u32 | W | shape[0] (B) |
| 196 | 4 | u32 | W | shape[1] (S) |
| 200 | 4 | u32 | W | shape[2] (D) |
| 204 | 4 | u32 | W | flags: bit0 = END_OF_SESSION, bit1 = SEND_LOGITS, bit2 = EXPORT_KV, bit3 = VERIFY, bit4 = COMMIT, bit5 = DRAFT, bit20 = MANAGED (§3) |
| 208 | 2096 | — | — | reserved, zero |
| 4096 | capacity | bytes | W | payload, contiguous row-major [B,S,D] |

The two futex words sit on separate 64-byte lines so producer and consumer never
share a dirty cache line.

## 3. Protocol (SPSC mailbox, "latest slot + seq ack")

Producer (the engine finishing a layer) and consumer (the engine starting the next):

```
produce(buf):                        consume():
  memcpy(payload, buf, capacity)       futex_wait(&write_seq, seen)   # until write_seq != seen
  *write_seq = seq   (plain store)     seq = *write_seq
  futex_wake(&write_seq, 1)            ... read payload in place, or memcpy out ...
                                       *read_seq = seq              # ack = release point
                                       futex_wake(&read_seq, 1)
```

- Sequences are u32, starting at 1, wrapping mod 2^32 (compare with `!=`, not `<`).
- The producer MUST NOT rewrite the payload until `read_seq >= write_seq` it
  last wrote (single-slot backpressure). The consumer reads in place (zero-copy)
  or copies out, but MUST finish reading before publishing its `read_seq` ack —
  the ack is the release point that lets the producer reuse the slot.
- **Memory ordering is mandatory, not optional.** Every write_seq/read_seq
  store is a RELEASE store; every read of them (in spin loops and before
  futex_wait) is an ACQUIRE load. On aarch64 that means `stlr`/`ldar` (or
  C11 `__atomic_*_n` with `__ATOMIC_RELEASE`/`__ATOMIC_ACQUIRE`); on x86_64
  a plain mov suffices. The futex syscall boundary alone orders the
  futex-taken path but NOT a userspace spin — a consumer that observes the
  bumped write_seq without an acquire can read a half-written payload on
  ARM64 (verified: torn reads at 300k msgs on M2 Max before the fix).
- `futex_wait`'s expected value MUST be the last-observed (stale) seq word —
  never a fresh reload. Producer: sleep while `read_seq` still holds the
  un-acked value. Re-reading and sleeping "until it changes again" loses the
  wake that already fired (producer and consumer park on each other).
- `futex_wake`/`futex_wait` syscall boundaries give the release/acquire edge
  on the futex path. The reference impl spins on the doorbell word for a
  bounded window (`_SPIN_NS`, 20 us) before falling into `futex_wait` —
  steady-state handoffs never take a syscall. Adapters SHOULD replicate
  bounded-spin-then-futex; unbounded spinning is forbidden (it starves
  sibling engine workers).
- Futex ops MUST NOT set `FUTEX_PRIVATE_FLAG` — private keys don't match across
  processes on a shared file mapping (verified empirically on Linux 6.x).
- **Windows cross-process transport:** `WaitOnAddress` / `WakeByAddressSingle`
  are strictly intra-process and MUST NOT be used. Windows mappings use
  `CreateFileW` (`FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE`) +
  `CreateFileMappingW(PAGE_READWRITE)` + `MapViewOfFile(FILE_MAP_ALL_ACCESS)`.
  After the same `150 us` zero-syscall userspace atomic spin on `write_seq` /
  `read_seq`, waiters park on Win32 **Named Auto-Reset Events**
  (`Local\lsp1-<hash16>-w` for `write_seq`, `Local\lsp1-<hash16>-r` for
  `read_seq`, created via `CreateEventW(NULL, FALSE, FALSE, name)`), gated by
  a Dekker `.seq_cst` protocol on `w_waiters` (offset 48) and `r_waiters`
  (offset 52):
  - Signaler: `.seq_cst` store to `write_seq`/`read_seq`, then `.seq_cst` load
    of `w_waiters`/`r_waiters`; call `SetEvent` only if non-zero (zero syscalls
    while peer spins).
  - Waiter: `.seq_cst` `fetch_add(waiters, 1)`, `.seq_cst` re-check of
    `seq != still_eq`, `WaitForSingleObject(ev, wait_ms)`, `.seq_cst`
    `fetch_sub(waiters, 1)`.
  - `<hash16>` is the 16-char lowercase hex FNV-1a 64-bit digest
    (`offset = 0xcbf29ce484222325`, `prime = 0x100000001b3`) of the canonical
    UTF-8 full channel path (`GetFullPathNameW` / `os.path.abspath`, strip
    leading `\\?\`, convert `/` to `\`, strip trailing `\` except drive root
    `x:\`, ASCII-lowercase `A`..`Z`).
- Python surface: `recv()` copies-before-ack (safe default); `peek()`/`ack()`
  is the zero-copy pair — the view stays valid until `ack()` because the
  producer may not touch the slot until the read_seq bump.
- Timeout policy is the caller's; recommended 5 s, then treat as engine fault.
- EOS is a write_seq bump with `flags & END_OF_SESSION` set: either sent as the
  final real payload (`send(last=True)`) or as a payload-less sentinel
  (`finish()`). The seq bump is what guarantees the wake — a consumer parked in
  futex_wait can never miss it. Payload bytes on an EOS record are undefined;
  consumers must not read them when end_of_session is true.
- The shape fields (offsets 192–204) describe the record just written, so a
  record MAY be smaller than `capacity` (`send()` requires `len == capacity`;
  `send_frame()` accepts `len <= capacity` and stamps shape+flags). A consumer
  MUST size its read by `prod(shape) * dtype_size`, not by capacity; bytes past
  that prefix are stale. dtype 4 (u32) carries token ids and argmax outputs;
  it does not participate in the parity gate.
- `flags & SEND_LOGITS` on an input record asks a last-stage engine to emit an
  extra `[1,1,V]` fp16 logits record immediately after its token record on the
  SAME channel. `flags & EXPORT_KV` on an input record additionally asks the
  stage to exit after its token record, handing its channel's consumer role to
  a repatriation stage. A stage with a KV-out channel burst-exports its owned
  layers' KV during the flagged token's forward (per-forward streaming was
  measured to serialize against the exporting GPU's compute queue — a 4x
  prefill regression): `2 * n_owned` records in layer order (K then V per
  layer, `[n_kv,s_i,head_dim]` u16 records carrying bf16 bits on a dtype=2
  channel), followed by one EOS sentinel record. The repatriating consumer
  concatenates each layer's parts along S. Both flags are
  producer-driven hints; a consumer MUST handle records carrying either flag
  by forwarding or ignoring it per its own stage role.

- `splice-door serve --hot-experts N` opts a whole CPU llama.cpp MoE target into
  `WANT_EXPERTS` (4096) on VERIFY. Only `HAS_EXPERTS` (8192) on the reply
  announces a trailing u32 record **after** any gap record, also flagged 8192:
  successful prefetch syscall count, then `(layer, count, expert_ids[count])`
  for the anchor only. `EXPERT_PLAN` (16384) sends a `[layers,N]` u32 table of
  hot IDs back to that worker without ingesting a token or producing output.
  The next VERIFY applies `MADV_WILLNEED` to addressable host weight ranges.
  `/v1/splice/stats` counts observations, plans and accepted hints; the OS
  decides residency. No pinning, GPU transfer or throughput gain is implied.

- `flags & COMMIT` on an input record is a control op for KV-managing
  workers (spec-decode drafting): the u32 payload is `n_trim`; the consumer
  removes the last `n_trim` positions from its KV state for the session's
  sequence, emits NOTHING, and keeps looping. END_OF_SESSION on the same
  record still terminates the worker. COMMIT is implemented by
  `ls-worker-llamacpp` (via `llama_memory_seq_rm`) and by `worker_mlx`
  (via `KVCache.trim`), in both non-hop and hop consume paths; it is
  meaningless to engines that keep no per-session KV. A worker that does
  NOT implement COMMIT MUST fail loudly on `flags & COMMIT` — silently
  forwarding or dropping it leaves the consumer's KV and the driver's
  bookkeeping permanently diverged (ls_worker_gpu and
  other unsupported workers raise/die on it).
  `RESET` (bit 7; bit 6 is NEXT_COMPANION) is sent together with
  `COMMIT` and `n_trim == 0xFFFFFFFF` for compatibility. Clear sequence
  0 from position 0 through the end, including recurrent snapshots.
  Linear split stages pass the raw u32 control record downstream even on
  fp32 hidden channels; the final stage emits no reply. Hop cycles must
  not echo controls. Persistent serving (the door keeps workers resident across
  requests) sends this at every request boundary — without it each
  request after the first decodes on the accumulated context of every
  prior request.
  COMMIT has three rollback implementations in ls-worker-llamacpp,
  picked by model capability at runtime:
  (a) dense KV models use `llama_memory_seq_rm` position-trim
      directly;
  (b) on the layersplice llama.cpp fork (HAVE_LLAMA_RS_SEQ, detected
      by `n_rs_seq` in llama.h), `cparams.n_rs_seq` reserves per-seq
      recurrent-state snapshots so `seq_rm` rolls back hybrid
      recurrent state natively at zero replay cost — `--n-rs-seq N`
      sets the ring depth (default 32);
  (c) with HAVE_LLAMA_STATE_SEQ, recurrent/hybrid models can keep one
      sequence snapshot before an uncommitted span. A trim within that
      span restores the snapshot via `llama_state_seq_set_data` and
      replays the accepted prefix. Whole-model scalar `VERIFY_PREFIX`
      stops at rejection, so after the first decode it skips new snapshots
      when the full local token history is available. A zero trim then
      needs no copy. A rewind without a covering snapshot replays the
      retained IDs using the original prompt checkpoint cuts followed by
      single-token decode. Imported KV is not a replayable token prefix.
      Snapshots are gated on `!hop_mode &&
      (llama_model_is_recurrent || llama_model_is_hybrid)` so dense
      models pay nothing, and are disabled when (b) handles rollback.
      Replay re-ingests token ids only: path (c) covers --first
      token-ingest stages (the spec-decode draft/verify shape) —
      hidden-input stages do not produce replayable ids, so a COMMIT
      landing past a hidden-state ingest falls through to seq_rm.
      A rewind outside a snapshot with incomplete history fails rather
      than silently substituting a different prefix.
  Both rollback paths verified EXACT on Qwen3.8-27B (qwen35/GDN
  hybrid) on GB10: path (b) at 1.07x on natural-prose decode,
  path (c) exercised directly with `--n-rs-seq 0` — 128/128 tokens
  identical to monolith decode including keep>0 prefix replays
  (receipts sp31/spdbg4/5/spnat/spnfb).
  LIVE FINDING (2026-12-12): under the spec-decode
  COMMIT workload above, `commit seq_rm failed` fired on the same
  Qwen3.8-27B hybrid GDN worker at default `--n-rs-seq 32` — path (b)
  does not hold there despite the earlier EXACT note; rerun every
  session with `--n-rs-seq 0` so path (c) snap_state+replay serves
  COMMIT (verified live: 23/40 drafts accepted [LIVE]). Treat (b) on
  hybrid GDN as suspect until re-verified under load.
  FIX (same day): the worker now forces `cparams.n_rs_seq = 0` when the
  model is recurrent or hybrid, so path (c) snap_state serves COMMIT
  automatically — explicit `--n-rs-seq 0` is no longer required (still
  harmless), and hybrid sessions skip the (1+n_rs_seq)x recurrent-state
  snapshot ring. Root cause on the fork side: under `rs_replay`, each
  COMMIT zeroes `cell.rs_max`, so rollback depth can outrun retained
  snapshots on the next trim — `seq_rm` then returns false. Path (b)
  on hybrid GDN remains suspect until the fork's snapshot-cadence
  issue is re-verified under load; the worker no longer exposes it.

- `flags & DRAFT` on an input record is a drafting op for KV-managing
  workers (spec-decode): the u32 payload is `{anchor, K}`; the consumer
  ingests `anchor`, runs a K-step greedy autoregression entirely
  worker-side, and emits ONE u32 record of shape (1,K,1) carrying the
  proposed token chain — K draft tokens for the price of one mailbox
  RTT. The worker's KV then holds anchor + the first K-1 proposals.
  For `j < K` accepts, realign with COMMIT `n_trim = K-1-j`. On full
  acceptance ingest the missing last proposal before the next anchor,
  separately or with `DRAFT_PAIR` below.
  Implemented by ls-worker-llamacpp and worker_mlx in non-component
  --first --last mode; END_OF_SESSION terminates after the emit.
  A worker that does NOT implement DRAFT MUST fail loudly on
  `flags & DRAFT`, same as COMMIT.
  Optional `DRAFT_PENALTY` (bit 10) subtracts one logit from the
  immediately previous ID during each proposal step. A supporting drafter
  acknowledges with `PENALTY_APPLIED` (bit 11); echoing bit 10 is not
  enough. Neither bit affects target sampling.
  A DRAFT reply with `DRAFT_PAIR` (bit 15) permits the driver to set that
  bit on a subsequent `{anchor, K, prior}` request. Ingest `prior` before
  `anchor` in the first batch; only `anchor` produces logits. `prior` is
  already committed by the target, so neither K nor the trim formula changes.
  `DRAFT_ADAPTIVE` (bit 31, DRAFT input only) permits a reply length
  1..K. Stop after an uncertain proposal instead of speculating beyond
  it. The reply shape determines actual KV progress, trim and reward.
  Without the flag, return exactly K proposals.
  On `VERIFY` inputs shorter than 8192 rows, bit 29 (`VERIFY_PREFIX`)
  permits a whole-target scalar worker to stop on the first rejection.
  A short reply must end with that mismatch. The argmax, gap, piece and
  KV counts use the returned length; the proposal count is unchanged.
  Without the hint, or on a legacy worker, return the full span.
  On `VERIFY` input only, bit 30 means `VERIFY_STABLE`: a
  calibrated causal worker may right-pad to a stable physical width.
  It must discard the padding from KV before replying. Output counts,
  EOG, gaps and COMMIT always refer to the unpadded input. Older
  workers can ignore this hint. Argmax replies replace bits 16..31 with
  the EOG ordinal. For older drivers the llama worker still reads the old
  bit 15 on VERIFY and bit 16 on DRAFT, never as global flags.

- `flags & MANAGED` (bit 20) on an input record is a managed decode round
  for a whole-model worker that runs its drafter in process: the u32
  payload is `{anchor, K}`. The worker asks its drafter for at most `K`
  tokens to follow `anchor`, runs the VERIFY of `[anchor, proposals]`
  and then the COMMIT that removes the rejected rows, both with the code
  the wire ops use. It replies ONE u32 argmax record of `accepted + 1`
  tokens: the proposals the target reproduced, then the target's own next
  token. `WANT_PIECES` and the EOG ordinal apply to that record as on any
  argmax reply. Afterwards the worker's KV holds `anchor` and the
  accepted proposals, so the last returned token is the next `anchor`.
  `K = 0`, or a drafter with nothing to propose, is a plain decode step.
  The worker may offer fewer than `K`: it never drafts past one VERIFY
  submit (`verify_limit - 1` proposals where batched rows are calibrated
  exact), so a rejection always trims inside the rows it just decoded.
  Only `MANAGED_DONE` (`DRAFT | VERIFY | COMMIT`, all three) on the reply
  signals support; it announces a trailing u32 `[1,6,1]` record:
  `offered, accepted, rows, draft_us, verify_us, commit_us`, where `rows`
  counts the target rows VERIFY decoded (fewer than `offered + 1` when a
  scalar prefix verify stopped on the mismatch). A reader takes the first
  six words and ignores later ones. A driver MUST refuse a reply without
  the ack, or whose counts contradict its tokens (`offered > K`,
  `accepted > offered`, `tokens != accepted + 1`). A wire COMMIT may
  still follow a round to rewind further. The drafter only proposes: it
  sees each target decode and each trim, and loses nothing but proposals
  if it falls out of step (it stays silent until the next RESET).
  Implemented by `ls-worker-llamacpp` with `--draft-spec TYPES` and/or
  `--draft-model GGUF`, which put llama.cpp's own speculators behind the
  seam in `native/ls_managed.h`; `draft-dflash2` reads the target's
  hidden-state taps there, which no separate drafter process can. At
  startup the worker decodes one probe with and without the drafter
  attached and exits unless every target logit is bitwise identical.
  With a drafter on a Qwen4 CUDA target the worker also asks for the
  calibrated 8-row split VERIFY on its own (`LS_Q4_SPLIT_VERIFY=0`
  opts out); without one that stays opt-in (`LS_Q4_SPLIT_VERIFY=1`).
  Qwen3.5 / 3.8 hybrids (`qwen35`, `qwen35moe`) follow the same flag on
  patched CUDA with F16 KV, and stop each round at a 256-cell KV pad block.
  Without a drafter the same worker answers MANAGED with plain steps.
  Also implemented by `worker_mlx.py` with `--draft-spec suffix`, for a whole model without recurrent
  layers. It drafts from text: what followed the last tokens earlier in the request, or in an answer it
  gave before (`--draft-corpus-tokens`, 1M by default in 20 MiB on the device, 0 to turn it off). Of
  the K it is asked for, it verifies as many as pay at the pass times it measured at startup. Logits of
  a pass of several rows are not bitwise those of one-row passes, so a row whose best two tokens are less
  than 0.5 logits apart is decoded again alone: in the next round, or in the same one when it is the first
  row. The counters then leave the second pass out of `rows`, and `verify_us` has both. The KV that wider
  passes wrote can still tip such a near-tie: there, and only there, an answer may differ from plain decode.
  `splice-core drive|serve --managed-decode [--spec-k K]` drives it with
  one round trip per round instead of a draft RTT, a VERIFY RTT and a
  COMMIT, and `/v1/splice/stats` adds `managed` round, row and
  microsecond totals to the `spec` counters.

- On a `SEND_LOGITS` prefill reply only, bit 15 advertises managed sampling.
  Without that bit the door continues to sample each target row itself.
  With it the door may send `MANAGED | SAMPLE_MANAGED` (bit 21) in `[1,9,0]`
  u32 records: anchor, K, temperature (f64), top_p (f64), seed (u64),
  and the unpadded vocabulary width. Each two-word value uses native order.
  The reply uses the same token and stats records as greedy `MANAGED`.
  The Strata worker uses a deterministic DFlash2 proposal `d` and accepts
  with target probability `p(d)`. Otherwise it draws from the target with
  `d` excluded. Each other token `i` thus has probability
  `(1-p(d)) * p(i)/(1-p(d)) = p(i)`. All accepted rows earn one target draw.

- A `COMMIT | RESET` before a root seed is `[1,2,0]`: `0xffffffff`, then the
  row count of the whole prompt. The root arrives as its own record, so a
  worker whose output depends on batch shape needs the count to cut the root
  as it would inside the full prompt. Other workers read word 0 only.
  `ls-worker-llamacpp` on a recurrent model then matches an unrooted request
  batch for batch when `root_prefix` is a multiple of 2048 and more than 516
  rows follow it. Any other root adds one cut at the root.

- `RESET_OWNER` (bit 22) extends `COMMIT | RESET` to `[1,11,0]`:
  `0xffffffff`, the 32-byte session digest, and the u64 root epoch.
  Plain resets select the anonymous cache. A hit also requires exact token IDs.

- `SLOTS` (bit 23) is the only record kind `ls-worker-strata-q4 --slots N`
  (N = 2..16) takes, besides a bare payload-less `END_OF_SESSION` sentinel
  (`finish()`) for clean shutdown; any other record stops it, and a `--slots 1`
  worker never takes this one. Each slot is an independent greedy sequence with
  its own KV.
  - `SLOTS | COMMIT | RESET`, `[1,2,0]`: `0xffffffff`, slot. Empties the slot. No reply.
  - `SLOTS`, `[1,1+S,0]`: slot, then S token IDs. Reads a prompt into an empty slot.
  - `SLOTS`, `[B,2,0]`: B rows of slot, token ID. One decode step of B different
    live slots, in any order. Slots may join and leave between steps.
  - Each token record gets one `SLOTS` reply `[B,3,1]`: slot, next token ID, and 1 if
    that ID ends generation, in request order.

  Rows return the IDs the same prompt gets alone at `--slots 1`. This needs an SDK
  with `strata-q4-batch-exact.patch`; the worker refuses `--slots` without it. There
  is no drafter, sampling, prefix cache or root support in this mode, and
  `splice-core` does not send these records yet.

- `WANT_PIECES` (bit 8) requests inline target vocabulary bytes. Only
  `HAS_PIECES` (bit 9) signals success. The u32 `[1,S,18]` payload is
  S contiguous argmax IDs followed by S slots of one u32 byte length and
  64 raw bytes, zero padded. Bytes can split UTF-8. Old workers, small
  channels and oversized pieces use the ordinary IDs-only reply; the
  door falls back to its pooled HTTP detokenizer. No extra record.
- On argmax replies, bits 16–31 encode the **one-based** first model
  end-of-generation position, zero if absent. Only the emitted prefix of
  a VERIFY batch counts. This is independent of END_OF_SESSION.
- `flags & VERIFY` on an input record asks the argmax stage for
  per-position argmaxes (spec-decode verify): instead of one u32 token
  the last stage emits ONE u32 record of shape (1,S,1) — the greedy
  token at every input position — which the driver compares against the
  draft proposals to score accepts. Implemented by ls-worker-llamacpp
  and worker_mlx, plus non-hop ls-worker-generic and mlx-serve spans.
  Generic spans may implement `ls_engine_rewind` for a trim within the
  immediately preceding VERIFY. Exact trim needs no replay; checkpoint
  restore replays only the retained rows of that VERIFY. Intervening records
  invalidate the checkpoint. Other trims and Splash use full reopen/replay.
  mlx-serve truncates its Qwen3 KV cache.
  A producer-driven hint: intermediate stages forward
  it; a last stage that ignores it still emits a correct single
  argmax (a visible shape mismatch, not silent corruption).

- Hidden-state records are fp32 tensors whose leading shape dim encodes the
  producer backend's residual-stream state, not a batch axis. Most backends
  emit `[1,S,D]`: the materialized hidden vector. The sglang backend emits
  plane-encoded records because SGLang keeps `(value, residual)` separate in
  `forward_batch.residual_stream` and the split must transport the pair
  verbatim or the consumer's first fused add+norm rounds differently:

  | `shape[0]` | payload | consumer rebuilds |
  |---|---|---|
  | 1 | `[S,D]` value | fresh residual stream; value is the input |
  | 2 | `[value; residual]` | `import_replay_handoff` pair (pending contribution) |
  | 3 | `[value; 0; 0]` | written residual (stream fully collapsed) |

  A backend that does not understand the encoding MUST reject `shape[0] != 1`
  rather than silently misdecode plane 0. Planes are byte-packed identically
  (`prod(shape) * 4` fp32), so the mailbox layer is agnostic; only
  `decode_hidden` interprets them.

  The emmy backend carries a single-plane `[1,S,D]` carrier for full-layer
  records (its residual stream is materialized inside the carrier, so a
  plain value record is lossless). For `--parts` hop splits the attn peer
  emits `[1,S,D_attn+D]` — `attn_out` (width `n_heads*head_dim`)
  concatenated with the carrier along the feature axis, because the two
  widths differ and cannot ride sglang-style planes. The mlp peer splits
  the record at `D_attn` and MUST reject any other width; consumers of a
  full-layer record MUST reject `shape[0] != 1` or width `!= D`.

### 3.1 Hop ring (per-layer component split)

A component split alternates sub-layers across two engines inside every
layer: stage A computes `h += attn(norm1(h))`, stage B computes
`h += mlp(norm2(h))`, ping-ponging per layer. Per forward on an N-layer
span the ring carries:

- A consumes 1 forward-start record on its `chan_in` (u32 token ids when
  `--first`, fp32 h otherwise), then `N-1` post-mlp returns on its
  `chan_hop_in`; produces `N` post-attn h records on `chan_out`.
- B consumes `N` post-attn records on `chan_in`; produces `N-1` post-mlp h
  records on its return channel plus one u32 argmax record on its token
  channel at the final layer.

Channels are SPSC single-slot; the ring self-paces because each produce
needs the peer's previous consume. Flags on the forward-start record
forward verbatim onto every hop record of that forward — END_OF_SESSION
therefore rides all `N` hop records of the final forward, and a consumer
MUST only act on it at the last-layer hop. Record counts balance exactly
(N a2b forward + N-1 b2a returns + 1 argmax); a 36th return record would
drift every subsequent forward by one — the last layer's post-mlp h goes
to norm+lm_head, never back into the ring.

Session dirs are not self-cleaning: consumers that open before unlinking
inherit a dead run's seq/payload state. Drivers MUST unlink channel files
(or the session dir) before `create`, or use a fresh session id per run.

### 3.2 Explicit component arms in `splice-core serve`

With `--metacontroller on` or `online`, repeat `--component-arm ROLE:IN:OUT`
to register independently provisioned LSP1 workers. Use distinct channel
names and the same checkpoint, vocabulary, precision and layer boundaries
within each role. This is a local trusted launch contract, not discovery
or numerical equivalence checking.

- `draft` replaces `--drafter` (u32 → u32). The router selects before
  RESET, then pins that model until the request ends. Use `--draft-op`
  only if all draft workers implement DRAFT.
- `sampler` receives fp32 hidden states and returns u32 greedy IDs and
  optional gaps. With this role, `--out` names **hidden** `[1,S,D]`
  fp32 from the upstream worker, not a token channel. For MLX use
  `--terminal-hidden` upstream, `--last --parts sampler` downstream.
  Only the upstream chain owns attention KV and receives trim/reset.
- For a standard top-k final MoE layer, stop upstream after its attention
  (`--parts attn --terminal-hidden`). Register `moe_shared` for the shared
  expert if present and `moe_routed` for the routed experts, using MLX
  `--parts shared_expert` and `--parts routed_experts` respectively.
  Both are fp32 → fp32. Each owns only that final layer, as does the
  sampler. The routed arm receives the original post-attention residual
  as NEXT_COMPANION when following a shared arm. No hybrid blocks.
  Without expert arms the sampler expects an already complete residual.

Every stateless choice is made per frame. A failed component stream
requires restarting the group: a late reply must not cross requests.
Don't combine explicit arms with alternate full targets, heat plans
or single-worker respawn. `native/test_component_arms.py` exercises the
public HTTP and mailbox protocol using arithmetic fixtures, not MLX
performance or hardware parity.

## 4. Planner interface (`layersplice_plan`)

The planner hands each engine a plan fragment; engines exchange activations through
channels named in the plan file:

```
/run/layersplice/<session>/plan.json    # {"stages":[{stage,layer,component,engine,channel_in,channel_out}],...}
/dev/shm/layersplice-<session>/<channel>.shm
```

An engine adapter MUST:

1. `mmap` its `channel_in` (created by the upstream peer or the planner) and
   `channel_out` (created by itself).
2. Consume one payload per switch, run its component, produce downstream.
3. Pass the parity probe during planning: planner writes a fixture tensor into the
   engine's input channel and requires the output activation to match the
   reference within `cos ≥ 1-1e-3` (fp16) / `1-1e-2` (bf16) / `1-1e-6` (fp32),
   and `max_ulp ≤ 4` for fp32.

## 5. Control channel

`ctrl.fifo` carries ≤ 4 KB line records `OP arg...` (OPEN, READY, DONE, FAULT,
PLAN). Lifecycle only — never data.

## 6. Performance contract

Decode-step handoff of [1,1,2560] fp16 (5 KB) or [1,1,4096] bf16 (8 KB) must measure
< 15 µs end-to-end (produce → consume-visible) on Linux ARM64. `tests/test_shm_microbench.py`
prints the measured number; `layersplice.bench` is the reference producer/consumer.
