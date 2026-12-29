"""Prefix-tree index: one physical KV block per distinct block-aligned token prefix.

A paged KV pool hands every request its own physical blocks, so four agents that
open with the same system prompt pay for that prompt four times. `PrefixTree`
indexes the pool by block-aligned token content instead. A request walks the
tree one block at a time, takes the physical block behind every prefix block it
finds, and allocates only for the blocks that diverge from everything indexed so
far. Sharing is exact, never approximate: a block's key is the hash of its
parent block's key and its own token ids, so two requests name the same physical
block only when every token up to and including that block is identical.

Two phases, because a block may only be advertised once its KV is written:

    seq = tree.allocate(prompt_ids)   # hits share, misses take fresh blocks
    write the KV of seq.write_plan()  # only the blocks this request owns
    tree.commit(seq)                  # now other requests can match them
    tree.append(seq, new_ids)         # decode growth, same two phases
    tree.release(seq)                 # refcounts drop; unreferenced blocks return

The last partial block of a sequence stays private until it fills: publishing it
early would let another request read a block whose tail tokens are not there.

Every sequence holds one reference on each block it names, so a shared prefix
outlives the request that first wrote it and dies with its last reader. The
index is thread-safe: one lock covers allocation, publication and release.
"""

from __future__ import annotations

import hashlib
import threading
from collections.abc import Iterable
from collections.abc import Sequence as _TokenSeq

import numpy as np

DEFAULT_BLOCK_SIZE = 16


class BlockPoolExhausted(RuntimeError):
    """The pool has no free block left for a miss."""


def _ids(tokens) -> np.ndarray:
    """Token ids as a contiguous little-endian uint32 vector."""
    if isinstance(tokens, np.ndarray) and tokens.dtype == np.dtype("<u4") and tokens.ndim == 1:
        return tokens
    ids = np.asarray(tokens)
    if ids.ndim != 1:
        raise ValueError(f"token ids must be one-dimensional, got shape {ids.shape}")
    if ids.dtype.kind not in "iu":
        raise ValueError(f"token ids must be integers, got dtype {ids.dtype}")
    if ids.size and (ids.min() < 0 or ids.max() >= 2**32):
        raise ValueError("token ids must lie in [0, 2**32)")
    return np.ascontiguousarray(ids, dtype="<u4")


class _Node:
    """One block of one token prefix. `block` is its physical page id."""

    __slots__ = ("block", "children", "key", "parent", "published", "refs")

    def __init__(self, key: bytes, block: int, parent: _Node | None):
        self.key = key
        self.block = block
        self.refs = 0
        self.parent = parent
        self.children: dict[bytes, _Node] = {}
        self.published = False  # linked into parent.children; matchable by others


class PrefixSequence:
    """One request's block table over the pool, plus what it still owes the pool."""

    __slots__ = ("_nodes", "_planned", "_released", "_tail", "_tail_tokens", "block_size", "block_table",
                 "n_tokens", "seq_id")

    def __init__(self, seq_id: int, block_size: int):
        self.seq_id = seq_id
        self.block_size = block_size
        self.block_table: list[int] = []
        self.n_tokens = 0
        self._planned = 0  # tokens the last write_plan() covered
        self._nodes: list[_Node] = []
        self._tail: int | None = None
        self._tail_tokens: list[int] = []
        self._released = False

    @property
    def tail_block(self) -> int | None:
        """The private block holding this sequence's unfilled tail, if any."""
        return self._tail

    @property
    def shared_blocks(self) -> int:
        """Blocks this sequence shares with at least one other sequence."""
        return sum(1 for node in self._nodes if node.refs > 1)

    def write_plan(self) -> list[tuple[int, int, int, int]]:
        """(column, block, token_start, token_stop) for every block this request
        must fill before `commit`: the blocks no other sequence has written, and
        the private tail."""
        plan = []
        for column, node in enumerate(self._nodes):
            if not node.published:
                start = column * self.block_size
                plan.append((column, node.block, start, start + self.block_size))
        if self._tail is not None:
            start = len(self._nodes) * self.block_size
            plan.append((len(self._nodes), self._tail, start, self.n_tokens))
        self._planned = self.n_tokens
        return plan


class PrefixTree:
    """Block allocator that deduplicates KV pages across requests by token prefix.

    `num_blocks` bounds the pool (`None` for unbounded). `key` namespaces the
    index, so blocks of different models or tenants never collide.
    """

    def __init__(self, block_size: int = DEFAULT_BLOCK_SIZE, num_blocks: int | None = None,
                 key: bytes = b"xkv-prefix-tree"):
        if block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {block_size}")
        if num_blocks is not None and num_blocks < 0:
            raise ValueError("num_blocks must not be negative")
        self.block_size = block_size
        self.num_blocks = num_blocks
        self._salt = key
        self._root = _Node(b"", -1, None)
        self._root.published = True
        self._free: list[int] = []
        self._high_water = 0  # physical ids ever created
        self._in_use = 0
        self._peak_in_use = 0
        self._allocated = 0  # pool hand-outs: every block a miss had to pay for
        self._reused = 0  # hand-outs served by the free list
        self._hits = 0  # blocks served by the index instead of the pool
        self._nodes = 0
        self._next_seq = 0
        self._seqs: dict[int, PrefixSequence] = {}
        self._lock = threading.Lock()

    # -- block pool ---------------------------------------------------------

    def _new_block(self) -> int:
        if self._free:
            self._reused += 1
            block = self._free.pop()
        else:
            if self.num_blocks is not None and self._high_water >= self.num_blocks:
                raise BlockPoolExhausted(self._exhausted_message())
            block = self._high_water
            self._high_water += 1
        self._allocated += 1
        self._in_use += 1
        self._peak_in_use = max(self._peak_in_use, self._in_use)
        return block

    def _exhausted_message(self) -> str:
        return (f"pool of {self.num_blocks} blocks is exhausted; "
                f"{self._in_use} in use, {len(self._free)} free")

    def _room(self, needed: int) -> bool:
        if self.num_blocks is None:
            return True
        return len(self._free) + (self.num_blocks - self._high_water) >= needed

    def _free_block(self, block: int) -> None:
        self._free.append(block)
        self._in_use -= 1

    def _digest(self, parent_key: bytes, chunk: np.ndarray) -> bytes:
        return hashlib.blake2b(parent_key + chunk.tobytes(), digest_size=16, key=self._salt).digest()

    # -- request lifecycle --------------------------------------------------

    def allocate(self, tokens) -> PrefixSequence:
        """Admit a prompt: share every indexed prefix block, allocate the rest.

        The returned sequence's `write_plan()` names the blocks whose KV this
        request must write; call `commit` once they are written.
        """
        ids = _ids(tokens)
        with self._lock:
            seq = PrefixSequence(self._next_seq, self.block_size)
            self._next_seq += 1
            try:
                self._admit_locked(seq, ids)
            except BlockPoolExhausted:
                self._drop_locked(seq)  # a half-built sequence must not hold blocks
                raise
            self._seqs[seq.seq_id] = seq
            return seq

    def _admit_locked(self, seq: PrefixSequence, ids: np.ndarray) -> None:
        bs = self.block_size
        node = self._root
        n_full, tail = divmod(len(ids), bs)
        walking = True  # a miss ends the walk: nothing below an absent block exists
        for i in range(n_full):
            chunk = ids[i * bs:(i + 1) * bs]
            key = self._digest(node.key, chunk)
            child = node.children.get(key) if walking else None
            if child is None:
                walking = False
                child = _Node(key, self._new_block(), node)
            else:
                self._hits += 1
            child.refs += 1
            seq._nodes.append(child)
            seq.block_table.append(child.block)
            node = child
        if tail:
            seq._tail = self._new_block()
            seq._tail_tokens = [int(t) for t in ids[n_full * bs:]]
            seq.block_table.append(seq._tail)
        seq.n_tokens = len(ids)

    def append(self, seq: PrefixSequence, tokens) -> None:
        """Grow `seq` by decode output: fill its tail block, then take new blocks."""
        ids = _ids(tokens)
        with self._lock:
            self._check_live(seq)
            if not len(ids):
                return
            bs = self.block_size
            # Only tokens beyond the private tail need new blocks. Fail before staging it.
            take = min(bs - len(seq._tail_tokens), len(ids)) if seq._tail is not None else 0
            rest = ids[take:]
            n_full, tail = divmod(len(rest), bs)
            if not self._room(n_full + (1 if tail else 0)):
                raise BlockPoolExhausted(self._exhausted_message())

            if take:
                seq._tail_tokens.extend(int(t) for t in ids[:take])
                if len(seq._tail_tokens) == bs:
                    # Full and therefore immutable: stage it for the index.
                    parent = seq._nodes[-1] if seq._nodes else self._root
                    chunk = np.asarray(seq._tail_tokens, dtype="<u4")
                    node = _Node(self._digest(parent.key, chunk), seq._tail, parent)
                    node.refs += 1
                    seq._nodes.append(node)
                    seq._tail = None
                    seq._tail_tokens = []
            for i in range(n_full):
                parent = seq._nodes[-1] if seq._nodes else self._root
                chunk = rest[i * bs:(i + 1) * bs]
                node = _Node(self._digest(parent.key, chunk), self._new_block(), parent)
                node.refs += 1
                seq._nodes.append(node)
                seq.block_table.append(node.block)
            if tail:
                seq._tail = self._new_block()
                seq._tail_tokens = [int(t) for t in rest[n_full * bs:]]
                seq.block_table.append(seq._tail)
            seq.n_tokens += len(ids)

    def commit(self, seq: PrefixSequence) -> None:
        """Advertise the blocks `seq` has written. Blocks another request published
        in the meantime are adopted and this request's duplicate is returned.
        Refuses, unchanged, when a block to publish has rows no write plan named."""
        with self._lock:
            self._check_live(seq)
            for column, node in enumerate(seq._nodes):
                if not node.published and (column + 1) * self.block_size > seq._planned:
                    raise ValueError(f"seq {seq.seq_id}: block {column} has rows no write_plan() has named")
            prev = self._root
            for column, node in enumerate(seq._nodes):
                if node.published:
                    prev = node
                    continue
                node.parent = prev
                existing = prev.children.get(node.key)
                if existing is None:
                    prev.children[node.key] = node
                    node.published = True
                    self._nodes += 1
                    prev = node
                    continue
                self._free_block(node.block)
                node.refs -= 1
                existing.refs += 1
                seq._nodes[column] = existing
                seq.block_table[column] = existing.block
                prev = existing

    def release(self, seq: PrefixSequence) -> None:
        """Drop `seq`'s references; blocks no sequence names return to the pool."""
        with self._lock:
            self._check_live(seq)
            self._drop_locked(seq)
            seq._released = True
            del self._seqs[seq.seq_id]

    def _drop_locked(self, seq: PrefixSequence) -> None:
        """Give back every block `seq` names. Deepest node first, so a parent is
        only unlinked once the children that kept it alive are gone."""
        for node in reversed(seq._nodes):
            node.refs -= 1
            if node.refs:
                continue
            if not node.published:
                self._free_block(node.block)
            elif node.children:
                continue  # unreachable while a descendant lives; keep the block
            else:
                del node.parent.children[node.key]
                self._nodes -= 1
                self._free_block(node.block)
        if seq._tail is not None:
            self._free_block(seq._tail)
        seq._nodes = []
        seq._tail = None
        seq._tail_tokens = []

    def _check_live(self, seq: PrefixSequence) -> None:
        if seq._released or self._seqs.get(seq.seq_id) is not seq:
            raise KeyError(f"seq {seq.seq_id} is not live in this tree")

    # -- telemetry ----------------------------------------------------------

    @property
    def allocated_blocks(self) -> int:
        """Blocks the pool had to hand out: what dedup saves."""
        return self._allocated

    @property
    def peak_blocks(self) -> int:
        """Most physical blocks ever in use at once."""
        return self._peak_in_use

    @property
    def hits(self) -> int:
        """Block references served by the index rather than by the pool."""
        return self._hits

    def stats(self) -> dict[str, int | None]:
        with self._lock:
            return {
                "block_size": self.block_size,
                "capacity": self.num_blocks,
                "allocated_blocks": self._allocated,
                "reused_from_freelist": self._reused,
                "fresh_blocks": self._high_water,
                "index_hits": self._hits,
                "blocks_in_use": self._in_use,
                "peak_blocks_in_use": self._peak_in_use,
                "free_blocks": len(self._free),
                "indexed_blocks": self._nodes,
                "live_sequences": len(self._seqs),
            }


def blocks_for(n_tokens: int, block_size: int = DEFAULT_BLOCK_SIZE) -> int:
    """Blocks a request needs when nothing is shared."""
    return -(-n_tokens // block_size)


def unique_blocks(prompts: Iterable[_TokenSeq[int]], block_size: int = DEFAULT_BLOCK_SIZE) -> int:
    """Distinct block-aligned prefixes in `prompts` — the floor a prefix tree reaches."""
    seen: set[bytes] = set()
    for prompt in prompts:
        ids = _ids(prompt)
        key = b""
        for start in range(0, len(ids) - block_size + 1, block_size):
            key = hashlib.blake2b(key + ids[start:start + block_size].tobytes(), digest_size=16).digest()
            seen.add(key)
    return len(seen) + sum(1 for prompt in prompts if len(prompt) % block_size)
