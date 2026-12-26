"""Live multi-request serving over one paged KV layer (astra mechanism #5).

A multi-request server keeps one paged pool: every in-flight request owns a
block table into the shared layer, and requests sharing a prompt prefix
hold block tables that name the same physical pages. `PagedBatch` is that
pool — requests `open()` with their table, `append()` as decode rounds
advance them, and each serving round calls `gather()` for the batch's
per-request (K, V) through `batch_gather`'s certified shared-page dispatch:
prefix blocks cross the fetch boundary once for the whole reader group
instead of once per request.

The fetch counter is per-pool telemetry: a serving path can read
`pool.fetches` after a round and check it against the physical floor the
tables prove, instead of trusting the schedule.
"""

from __future__ import annotations

import numpy as np

from .engines import shared_paged


class PagedBatch:
    """Live paged pool: registered requests, one certified gather per round."""

    def __init__(self, kv_layer: np.ndarray, encoding: str):
        self.layer = kv_layer
        self.encoding = encoding
        self.block_size = kv_layer.shape[2]
        self._tables: dict[int, list[int]] = {}
        self._lengths: dict[int, int] = {}
        self._next_seq = 0
        self._reader = shared_paged.SharedReader(kv_layer)
        self._plan_key: tuple[int, ...] | None = None
        self._runs: list[shared_paged._Run] | None = None

    @property
    def fetches(self) -> dict[int, int]:
        """Physical fetches the pool's gathers have made so far."""
        return self._reader.fetches

    def open(self, block_table, n_tokens: int) -> int:
        """Register a request over `block_table`; returns its seq id."""
        if n_tokens < 0:
            raise ValueError(f"length must be >= 0, got {n_tokens}")
        need = -(-n_tokens // self.block_size)
        if len(block_table) < need:
            raise ValueError(f"{len(block_table)} blocks cannot hold {n_tokens} tokens")
        seq = self._next_seq
        self._next_seq += 1
        self._tables[seq] = list(block_table)
        self._lengths[seq] = n_tokens
        self._plan_key = None
        return seq

    def append(self, seq: int, n_tokens: int) -> None:
        """Advance `seq` by `n_tokens` after a decode round grew its KV."""
        if seq not in self._lengths:
            raise KeyError(f"unknown seq {seq}")
        new = self._lengths[seq] + n_tokens
        need = -(-new // self.block_size)
        if len(self._tables[seq]) < need:
            raise ValueError(f"seq {seq}: table cannot hold {new} tokens")
        self._lengths[seq] = new

    def close(self, seq: int) -> None:
        """Free `seq`'s request slot."""
        if seq not in self._lengths:
            raise KeyError(f"unknown seq {seq}")
        del self._tables[seq], self._lengths[seq]
        self._plan_key = None
        self._runs = None

    def gather(self, k_scale=1.0, v_scale=1.0):
        """One serving round: {seq: (k, v)} through certified dispatch."""
        seqs = list(self._tables)
        tables = [self._tables[s] for s in seqs]
        lengths = [self._lengths[s] for s in seqs]
        # A token append within the same page changes only the read extent.
        # Replan when slot membership or the number of live pages changes.
        key = tuple(-(-n // self.block_size) if n >= 0 else n for n in lengths)
        if self._plan_key != key:
            self._runs = shared_paged._plan_batch(tables, self.block_size, lengths)
            self._plan_key = key
        pairs = shared_paged._batch_with_plan(
            self.layer, self._runs, tables, lengths, self.encoding,
            k_scale, v_scale, self._reader)
        return dict(zip(seqs, pairs, strict=True))
