# SPDX-License-Identifier: Apache-2.0
"""Hybrid MLX runtime helpers for worker_mlx.py.

Targets hybrid linear-attention + full-attention models (Qwen4-35B-A3B, Qwen3.5)
running long-context and multi-turn / shared-prefix (32K-4) workloads:

1. ``BoundedUntrimLedger``: bounds retained recurrent-state (ArraysCache)
   snapshots to a small rolling rollback window plus pinned prefix boundaries
   instead of keeping up to 256 snapshots (multiple GiB of pinned GDN state),
   and copies the cache list on restore so subsequent ``ArraysCache[i] = ...``
   writes never alias and corrupt the stored checkpoint (including pos 0).
2. ``HybridPrefixManager``: defers ``RESET | COMMIT(0xFFFFFFFF)`` until the
   next prompt arrives, finds the vectorized NumPy longest common prefix,
   reuses exact deterministic chunk-cut checkpoints across both ``ArraysCache``
   (O(1) reference restore) and trimmable ``KVCache`` / ``CacheList`` layers,
   and runs long prompts in fixed-width chunks while materializing only cache
   state between chunks so peak activation memory stays O(step_size).
3. ``eval_last_stage``: fuses ``lm_head``, ``argmax``, and optional
   ``SEND_LOGITS`` (unordered-safe ``abs(top2_0 - top2_1)`` gap on VERIFY,
   fp16 logits otherwise) into one ``mx.eval`` barrier per step.
"""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np

DEFAULT_PREFILL_STEP = 512
DEFAULT_RECENT_SNAPS = 16
DEFAULT_PREFIX_SNAPS = 12


def env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return max(minimum, value)


def env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def _clone_opt(value):
    return list(value) if isinstance(value, list) else value


def _snapshot_cache(cache):
    """Snapshot an untrimmable cache with O(1) immutable MLX handle copies."""
    if hasattr(cache, "cache") and hasattr(cache, "left_padding") and hasattr(cache, "lengths"):
        return ("arrays", list(cache.cache), _clone_opt(cache.left_padding), _clone_opt(cache.lengths))
    state = cache.state
    if isinstance(state, list):
        return ("state", list(state))
    if isinstance(state, tuple):
        return ("state", tuple(_clone_opt(item) for item in state))
    return ("state", state)


def _restore_cache(cache, snap) -> None:
    """Restore an untrimmable cache without aliasing the stored checkpoint."""
    kind = snap[0]
    if kind == "arrays":
        # Copy the list on restore too: ArraysCache.__setitem__ mutates
        # cache.cache[idx] in place on the next forward, which would otherwise
        # overwrite the saved checkpoint (including pos 0 after RESET).
        cache.cache = list(snap[1])
        cache.left_padding = _clone_opt(snap[2])
        cache.lengths = _clone_opt(snap[3])
        return
    val = snap[1]
    if isinstance(val, list):
        cache.state = list(val)
    elif isinstance(val, tuple):
        cache.state = tuple(_clone_opt(item) for item in val)
    else:
        cache.state = val


def _collect_cache_arrays(cache, out: list) -> None:
    """Collect materializable array leaves from KVCache, ArraysCache, or CacheList."""
    if cache is None:
        return
    if isinstance(cache, (list, tuple)):
        for sub in cache:
            _collect_cache_arrays(sub, out)
        return
    sub_caches = getattr(cache, "caches", None)
    if sub_caches is not None:
        for sub in sub_caches:
            _collect_cache_arrays(sub, out)
        return
    keys = getattr(cache, "keys", None)
    values = getattr(cache, "values", None)
    if keys is not None:
        out.append(keys)
    if values is not None:
        out.append(values)
    arr_list = getattr(cache, "cache", None)
    if isinstance(arr_list, (list, tuple)):
        for elem in arr_list:
            if elem is not None:
                out.append(elem)


def eval_caches(mx, caches) -> None:
    """Materialize only cache tensors between prefill chunks to release activations."""
    if mx is None:
        return
    leaves: list = []
    for cache in caches:
        _collect_cache_arrays(cache, leaves)
    arr_type = getattr(mx, "array", None)
    if isinstance(arr_type, type):
        leaves = [x for x in leaves if isinstance(x, arr_type)]
    else:
        leaves = [x for x in leaves if hasattr(x, "shape")]
    if leaves:
        mx.eval(*leaves)


class BoundedUntrimLedger:
    """Bounded per-position state snapshots for caches that cannot trim.

    Trimmable caches roll back via ``c.trim()``; this ledger covers the rest
    (hybrid GDN ``ArraysCache``) with two distinct budgets:
    - ``max_recent_snaps``: rolling window of recent step checkpoints for
      speculative COMMIT rollback.
    - ``max_prefix_snaps``: pinned chunk-boundary checkpoints for cross-request
      hybrid prefix reuse (e.g. 32K-4 shared prefixes and multi-turn chats).
    Position 0 is always retained once recorded so RESET can always roll back
    to the clean empty state without aliasing.
    """

    def __init__(
        self,
        caches,
        *,
        max_recent_snaps: int | None = None,
        max_prefix_snaps: int | None = None,
    ):
        self.caches = [
            c for c in caches
            if not getattr(c, "is_trimmable", lambda: False)()
        ]
        self.pos = 0
        self.snaps: dict[int, list] = {}
        self._pinned: set[int] = set()
        self.max_recent_snaps = (
            DEFAULT_RECENT_SNAPS if max_recent_snaps is None
            else max(1, int(max_recent_snaps))
        )
        self.max_prefix_snaps = (
            DEFAULT_PREFIX_SNAPS if max_prefix_snaps is None
            else max(0, int(max_prefix_snaps))
        )

    def _capture(self, pos: int, *, pin: bool = False) -> None:
        self.snaps[pos] = [_snapshot_cache(c) for c in self.caches]
        if pin or pos == 0:
            self._pinned.add(pos)
            self._prune_pinned()
        self._prune_recent()

    def _prune_pinned(self) -> None:
        if self.max_prefix_snaps <= 0:
            for k in list(self._pinned):
                if k != 0:
                    self._pinned.discard(k)
            return
        nonzero = sorted(k for k in self._pinned if k != 0)
        if len(nonzero) <= self.max_prefix_snaps:
            return
        # Keep the newest half of pinned boundaries plus evenly spaced earlier
        # ones so both long shared prefixes and earlier fork points survive.
        keep_tail = max(1, self.max_prefix_snaps // 2)
        keep_head = self.max_prefix_snaps - keep_tail
        tail = nonzero[-keep_tail:]
        head_pool = nonzero[:-keep_tail]
        if keep_head > 0 and head_pool:
            step = len(head_pool) / keep_head
            head = [head_pool[min(int(i * step), len(head_pool) - 1)] for i in range(keep_head)]
        else:
            head = []
        keep = {0, *head, *tail}
        for k in nonzero:
            if k not in keep:
                self._pinned.discard(k)
                self.snaps.pop(k, None)

    def _prune_recent(self) -> None:
        unpinned = [k for k in self.snaps if k != 0 and k not in self._pinned]
        excess = len(unpinned) - self.max_recent_snaps
        if excess <= 0:
            return
        unpinned.sort()
        for k in unpinned[:excess]:
            self.snaps.pop(k, None)

    def ensure_origin(self) -> None:
        """Record the empty pos-0 checkpoint if no snapshots exist yet."""
        if self.caches and 0 not in self.snaps and self.pos == 0:
            self._capture(0, pin=True)

    def note(self, s_len: int, *, pin: bool = False) -> None:
        """Snapshot the pre-forward position, then advance by ``s_len``."""
        if not self.caches:
            return
        self._capture(self.pos, pin=pin)
        self.pos += s_len

    def advance_without_snap(self, s_len: int) -> None:
        """Advance logical position across a chunk that is not checkpointed."""
        if not self.caches:
            return
        self.ensure_origin()
        self.pos += s_len

    def record_boundary(self, *, pin: bool = True) -> None:
        """Snapshot the post-forward cache state at the current position."""
        if not self.caches:
            return
        self._capture(self.pos, pin=pin)

    def rollback(self, n_trim: int) -> None:
        """Restore the snapshot at ``pos - n_trim`` (clamped at 0).

        A target at the live position rolls back nothing — including a
        pre-first-forward reset and a COMMIT(0). A target behind the position
        without a snapshot is a sender bug, so it raises KeyError.
        """
        if not self.caches:
            return
        tgt = max(0, self.pos - n_trim)
        if tgt == self.pos:
            return
        if tgt not in self.snaps:
            raise KeyError(f"no untrim checkpoint at pos {tgt}")
        for c, s in zip(self.caches, self.snaps[tgt]):
            _restore_cache(c, s)
        self.pos = tgt
        for k in list(self.snaps):
            if k > tgt and k != 0:
                del self.snaps[k]
                self._pinned.discard(k)


def common_prefix_len(a: np.ndarray, b: np.ndarray) -> int:
    """Vectorized longest common prefix length of two 1-D token arrays."""
    n = min(int(a.size), int(b.size))
    if n == 0:
        return 0
    diff = np.flatnonzero(a[:n] != b[:n])
    return int(diff[0]) if diff.size else n


def plan_prefill_chunks(total: int, step_size: int, start: int = 0) -> list[tuple[int, int]]:
    """Deterministic fixed-stride chunk schedule covering ``[start, total)``.

    When ``start`` lies on a ``step_size`` boundary, every full chunk ends at
    ``k * step_size``, matching the cold schedule's exact batch shapes so
    reused hybrid recurrent states stay numerically aligned with cold prefill.
    """
    if total <= start:
        return []
    if step_size <= 0 or (total - start) <= step_size:
        return [(start, total)]
    chunks: list[tuple[int, int]] = []
    pos = start
    while pos < total:
        rem_to_grid = step_size - (pos % step_size)
        nxt = min(total, pos + rem_to_grid)
        chunks.append((pos, nxt))
        pos = nxt
    return chunks


def select_checkpoint_ends(chunk_ends: Sequence[int], budget: int) -> set[int]:
    """Choose up to ``budget`` intermediate chunk-end positions to pin.

    Balances recent tail boundaries (for multi-turn & short-suffix 32K-4 reuse)
    with evenly spaced earlier boundaries (for mid-prompt forks).
    """
    n = len(chunk_ends)
    if budget <= 0 or n == 0:
        return set()
    if n <= budget:
        return set(chunk_ends)
    keep_tail = max(1, (budget + 1) // 2)
    keep_head = budget - keep_tail
    selected = set(chunk_ends[-keep_tail:])
    head_pool = chunk_ends[:-keep_tail]
    if keep_head > 0 and head_pool:
        stride = len(head_pool) / keep_head
        for i in range(keep_head):
            idx = min(int((i + 1) * stride) - 1, len(head_pool) - 1)
            selected.add(head_pool[max(0, idx)])
    return selected


def last_matching_cut(
    prev_cuts: Sequence[int],
    common: int,
    total: int,
    step_size: int,
    available_snaps: set[int] | None = None,
) -> int:
    """Highest prefix boundary ``<= common`` whose chunk cuts match the cold schedule.

    Mirrors ``layer-splice/native/prompt_cuts.h:last_matching_prompt_cut``:
    even dense attention can round differently if a shared prefix changes
    the shapes of the matrix multiplies used for a cold prefill.
    """
    if common <= 0 or total <= 1:
        return 0
    cap = min(common, total - 1)
    cold_ends = [end for _lo, end in plan_prefill_chunks(total, step_size, 0)]
    best = 0
    for old_end, cold_end in zip(prev_cuts, cold_ends):
        if old_end != cold_end or cold_end > cap:
            break
        if available_snaps is None or cold_end in available_snaps:
            best = cold_end
    return best


def _cache_can_trim(cache) -> bool:
    if not getattr(cache, "is_trimmable", lambda: False)():
        return True
    if callable(getattr(cache, "trim", None)):
        return True
    sub = getattr(cache, "caches", None)
    if sub is not None:
        return all(_cache_can_trim(s) for s in sub)
    if isinstance(cache, (list, tuple)):
        return all(_cache_can_trim(s) for s in cache)
    return False


def _trim_trimmable(caches, n_trim: int) -> None:
    if n_trim <= 0:
        return
    for c in caches:
        if not getattr(c, "is_trimmable", lambda: False)():
            continue
        trim_fn = getattr(c, "trim", None)
        if callable(trim_fn):
            trim_fn(n_trim)
        else:
            sub = getattr(c, "caches", None)
            if sub is not None:
                _trim_trimmable(sub, n_trim)
            elif isinstance(c, (list, tuple)):
                _trim_trimmable(c, n_trim)


class HybridPrefixManager:
    """Lazy-RESET prefix reuse + chunked 32K prefill for monolith MLX workers."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        prefill_step: int = DEFAULT_PREFILL_STEP,
        max_prefix_snaps: int = DEFAULT_PREFIX_SNAPS,
    ):
        self.enabled = bool(enabled)
        self.prefill_step = max(0, int(prefill_step))
        self.max_prefix_snaps = max(0, int(max_prefix_snaps))
        self.cached_ids = np.empty(0, dtype=np.uint32)
        self.chunk_ends: list[int] = []
        self.pending_reset = False
        self.prefix_hits = 0
        self.prefix_tokens_reused = 0
        self.prefix_tokens_prefilled = 0
        self.prefill_chunks = 0

    def stats(self) -> dict[str, int]:
        return {
            "hits": self.prefix_hits,
            "tokens_reused": self.prefix_tokens_reused,
            "tokens_prefilled": self.prefix_tokens_prefilled,
            "prefill_chunks": self.prefill_chunks,
        }

    def on_reset_or_commit(self, flags: int, reset_flag: int, n_trim: int, caches, untrim, managed) -> bool:
        """Handle COMMIT/RESET. Returns True if RESET was deferred for lazy LCP reuse."""
        is_full_reset = bool(flags & reset_flag) and n_trim >= 0xFFFFFFFF
        if is_full_reset and self.enabled and self.cached_ids.size > 0 and not managed:
            self.pending_reset = True
            return True
        if self.pending_reset:
            self.flush_pending_reset(caches, untrim)
            if is_full_reset:
                if managed:
                    managed.rewind(n_trim)
                return False
        _trim_trimmable(caches, n_trim)
        untrim.rollback(n_trim)
        if managed:
            managed.rewind(n_trim)
        self.on_trim(n_trim)
        return False

    def flush_pending_reset(self, caches, untrim) -> None:
        """Commit a deferred RESET immediately (before VERIFY/DRAFT/EXPORT/miss)."""
        if not self.pending_reset:
            return
        self.pending_reset = False
        _trim_trimmable(caches, 0xFFFFFFFF)
        untrim.rollback(0xFFFFFFFF)
        self.cached_ids = np.empty(0, dtype=np.uint32)
        self.chunk_ends.clear()

    def invalidate(self) -> None:
        """Drop tracked prefix metadata without touching live caches."""
        self.pending_reset = False
        self.cached_ids = np.empty(0, dtype=np.uint32)
        self.chunk_ends.clear()

    def on_trim(self, n_trim: int) -> None:
        if n_trim <= 0 or self.cached_ids.size == 0:
            return
        keep = max(0, int(self.cached_ids.size) - n_trim)
        if keep == 0:
            self.cached_ids = np.empty(0, dtype=np.uint32)
            self.chunk_ends.clear()
        else:
            self.cached_ids = self.cached_ids[:keep]
            self.chunk_ends = [end for end in self.chunk_ends if end <= keep]

    def record_appended(self, token_ids: np.ndarray, *, chunk_ends: Sequence[int] | None = None) -> None:
        flat = np.asarray(token_ids, dtype=np.uint32).reshape(-1)
        if flat.size == 0:
            return
        base = int(self.cached_ids.size)
        if base == 0:
            self.cached_ids = flat.copy()
        else:
            self.cached_ids = np.concatenate((self.cached_ids, flat))
        if chunk_ends:
            self.chunk_ends.extend(int(e) for e in chunk_ends)
        else:
            self.chunk_ends.append(base + int(flat.size))

    def prepare_prompt(self, new_ids: np.ndarray, caches, untrim) -> tuple[np.ndarray, int]:
        """Resolve a deferred RESET against ``new_ids`` and return ``(suffix_ids, reuse)``.

        Always leaves at least 1 token in ``suffix_ids`` so the final forward
        computes fresh next-token logits.
        """
        flat = np.asarray(new_ids, dtype=np.uint32).reshape(-1)
        if not self.pending_reset:
            return flat, 0
        if not self.enabled or flat.size <= 1 or self.cached_ids.size == 0 or not all(_cache_can_trim(c) for c in caches):
            self.flush_pending_reset(caches, untrim)
            return flat, 0
        lcp = min(common_prefix_len(self.cached_ids, flat), int(flat.size) - 1)
        if lcp <= 0:
            self.flush_pending_reset(caches, untrim)
            return flat, 0
        reuse = last_matching_cut(
            self.chunk_ends,
            lcp,
            int(flat.size),
            self.prefill_step,
            available_snaps=set(untrim.snaps) if untrim.caches else None,
        )
        if reuse <= 0:
            self.flush_pending_reset(caches, untrim)
            return flat, 0
        live_len = int(self.cached_ids.size)
        n_trim = live_len - reuse
        self.pending_reset = False
        _trim_trimmable(caches, n_trim)
        if untrim.caches:
            untrim.rollback(untrim.pos - reuse)
        self.cached_ids = self.cached_ids[:reuse]
        self.chunk_ends = [end for end in self.chunk_ends if end <= reuse]
        self.prefix_hits += 1
        self.prefix_tokens_reused += reuse
        return flat[reuse:], reuse


def eval_last_stage(mx, normed, lm_head, *, verify: bool, send_logits: bool):
    """Single-barrier eval for --last stages: (top_u32, optional_fp16_extra)."""
    logits = lm_head(normed)
    ids = mx.argmax(logits, axis=-1)
    if send_logits:
        if verify:
            top2 = mx.topk(logits, k=2, axis=-1)
            extra = abs(top2[..., 0] - top2[..., 1]).astype(mx.float16)
        else:
            extra = logits.astype(mx.float16)
        mx.eval(ids, extra)
        return np.asarray(ids).astype(np.uint32), np.asarray(extra)
    mx.eval(ids)
    return np.asarray(ids).astype(np.uint32), None


def run_monolith_step(
    mx,
    embed,
    normalize,
    lm_head,
    fwd,
    caches,
    untrim: BoundedUntrimLedger,
    prefix_mgr: HybridPrefixManager,
    arr: np.ndarray,
    *,
    send_logits: bool,
    managed=None,
):
    """Execute one plain monolith (--first --last) prompt or decode record.

    Combines:
    - lazy RESET prefix reuse at matching prefill chunk boundaries,
    - deterministic chunked prefill for prompts wider than ``prefill_step``
      (materializing only cache tensors between intermediate chunks so peak
      activation memory stays O(step_size)),
    - single-barrier fused ``eval_last_stage`` (1 ``mx.eval`` instead of 2-3).
    """
    flat = np.asarray(arr, dtype=np.uint32).reshape(-1)
    suffix, _ = prefix_mgr.prepare_prompt(flat, caches, untrim)
    if managed:
        managed.feed(flat)

    start_pos = int(prefix_mgr.cached_ids.size)
    total = start_pos + int(suffix.size)
    if prefix_mgr.prefill_step > 0 and int(suffix.size) > prefix_mgr.prefill_step:
        chunks = plan_prefill_chunks(total, prefix_mgr.prefill_step, start=start_pos)
    else:
        chunks = [(start_pos, start_pos + int(suffix.size))]

    prefix_mgr.prefix_tokens_prefilled += int(suffix.size)
    prefix_mgr.prefill_chunks += len(chunks)

    # Pin up to max_prefix_snaps intermediate chunk ends (plus the boundary
    # right before the final chunk) without snapshotting discarded chunks.
    inter_ends = [hi for _lo, hi in chunks[:-1]]
    pin_ends = select_checkpoint_ends(inter_ends, prefix_mgr.max_prefix_snaps)

    h = None
    chunk_ends_recorded: list[int] = []
    for idx, (lo, hi) in enumerate(chunks):
        piece = suffix[lo - start_pos : hi - start_pos]
        piece_len = int(piece.size)
        is_last_chunk = idx == len(chunks) - 1
        if is_last_chunk:
            # Snapshot pre-final-chunk position so a subsequent COMMIT can
            # roll back this step (matching standard untrim.note contract).
            untrim.note(piece_len)
        else:
            untrim.advance_without_snap(piece_len)
        ids = mx.array(piece.reshape(1, -1))
        h, _ = fwd(embed(ids), caches, ids=ids)
        chunk_ends_recorded.append(hi)
        if not is_last_chunk:
            eval_caches(mx, caches)
            if hi in pin_ends:
                untrim.record_boundary(pin=True)

    assert h is not None
    normed = normalize(h[:, -1:, :])
    top, extra = eval_last_stage(mx, normed, lm_head, verify=False, send_logits=send_logits)
    prefix_mgr.record_appended(suffix, chunk_ends=chunk_ends_recorded)
    # Pin prompt-end boundary on multi-token prompts so multi-turn follow-ups
    # can reuse the full aligned prompt if it ended on a grid boundary.
    if int(suffix.size) > 1 and untrim.caches and len(chunks) > 1:
        untrim.record_boundary(pin=True)
    return top, extra, int(suffix.size)
