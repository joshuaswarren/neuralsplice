#!/usr/bin/env python3
"""Unique KV-cache blocks allocated: private block tables vs the prefix-tree index.

Four agents serve one shared system prompt, each with private context and its own
conversation turns, interleaved the way a multi-request server admits them. Both
arms run the identical workload over a real paged layer:

  private  every sequence takes its own blocks, as a pool without prefix caching
  tree     xkv.prefix_tree.PrefixTree shares blocks whose block-aligned token
           prefix is identical

Each arm writes the KV of the blocks it owns and reads every sequence back, and
the two arms' rows are compared bit for bit, so a saving that changed a single
value would fail the run rather than print a number.

    python tools/bench_prefix_tree.py                 # 4 agents, default shape
    python tools/bench_prefix_tree.py --agents 8 --turns 6 --json out.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from xkv import prefix_tree
from xkv.engines import vllm_paged
from xkv.tensor import F16, encode

H, D = 2, 32  # one layer's KV heads and head dim; the block count does not depend on them


def workload(agents: int, system_tokens: int, context_tokens: int, turn_tokens: int,
             turns: int, seed: int):
    """Per agent: the shared system prompt, a private context, then `turns` turns."""
    rng = np.random.default_rng(seed)
    system = rng.integers(1, 32000, size=system_tokens, dtype=np.uint32)
    streams = []
    for _ in range(agents):
        parts = [system.copy(), rng.integers(1, 32000, size=context_tokens, dtype=np.uint32)]
        parts += [rng.integers(1, 32000, size=turn_tokens, dtype=np.uint32) for _ in range(turns)]
        streams.append(parts)
    return streams


def kv_for(ids: np.ndarray):
    """Deterministic K and V, [H, S, D], a function of the token id and its position only."""
    ids = ids.astype(np.float64)
    pos = np.arange(len(ids), dtype=np.float64)
    base = ids[:, None] * 0.5 + pos[:, None] * 0.25 + np.arange(D)[None, :] * 0.125
    return (np.stack([base, base + 1.0]).astype(np.float32),
            np.stack([base - 0.5, base + 2.0]).astype(np.float32))


class PrivateAllocator:
    """The arm without prefix caching: one bump allocator, a block per block of tokens."""

    def __init__(self, block_size: int):
        self.block_size = block_size
        self._next = 0
        self._free: list[int] = []
        self.allocated = 0
        self.peak = 0
        self._in_use = 0

    def take(self, n_tokens: int) -> list[int]:
        table = []
        for _ in range(prefix_tree.blocks_for(n_tokens, self.block_size)):
            block = self._free.pop() if self._free else self._next
            if block == self._next:
                self._next += 1
            self.allocated += 1
            self._in_use += 1
            self.peak = max(self.peak, self._in_use)
            table.append(block)
        return table

    def give(self, table: list[int]) -> None:
        self._free.extend(table)
        self._in_use -= len(table)


def write(layer, ids, table, plan=None, block_size=16):
    """Scatter a sequence's KV. With a plan, only the blocks this request owns are
    written and the shared ones are left alone; without one, every block is."""
    k, v = kv_for(ids)
    if plan is None:
        plan = [(c, block, c * block_size, min((c + 1) * block_size, len(ids)))
                for c, block in enumerate(table)]
    for _, block, start, stop in plan:
        vllm_paged.scatter(encode(k[:, start:stop], F16), encode(v[:, start:stop], F16), layer, [block])


def serve(streams, block_size: int, arm: str, arena_blocks: int):
    """Serve every agent's turns round-robin. Returns (allocator stats, rows read back)."""
    tree = prefix_tree.PrefixTree(block_size=block_size) if arm == "tree" else None
    private = PrivateAllocator(block_size) if arm == "private" else None
    layer = np.zeros((arena_blocks, H, block_size, 2 * D), np.float16)
    seqs: list[prefix_tree.PrefixSequence] = []
    tables: list[list[int]] = []
    tokens: list[np.ndarray] = []
    rows: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def grow(agent: int, new: np.ndarray) -> None:
        tokens[agent] = np.concatenate([tokens[agent], new])
        ids = tokens[agent]
        if tree is not None:
            seq = seqs[agent]
            tree.append(seq, new)
            write(layer, ids, seq.block_table, seq.write_plan(), block_size)
            tree.commit(seq)
            tables[agent] = seq.block_table
        else:
            have = len(tables[agent]) * block_size
            tables[agent] = tables[agent] + private.take(len(ids) - have)
            write(layer, ids, tables[agent], block_size=block_size)

    for agent, parts in enumerate(streams):
        tokens.append(parts[0])
        if tree is not None:
            seq = tree.allocate(parts[0])
            seqs.append(seq)
            tables.append(seq.block_table)
            write(layer, parts[0], seq.block_table, seq.write_plan(), block_size)
            tree.commit(seq)
        else:
            tables.append(private.take(len(parts[0])))
            write(layer, parts[0], tables[agent], block_size=block_size)

    for turn in range(max(len(parts) for parts in streams) - 1):
        for agent, parts in enumerate(streams):  # interleaved, as a server admits them
            if turn + 1 < len(parts):
                grow(agent, parts[turn + 1])

    for agent, ids in enumerate(tokens):
        k, v = vllm_paged.gather(layer, tables[agent], len(ids), F16)
        rows[agent] = (k.data["x"], v.data["x"])
    if tree is not None:
        stats = tree.stats()
        return {"allocated_blocks": stats["allocated_blocks"], "peak_blocks": stats["peak_blocks_in_use"],
                "index_hits": stats["index_hits"], "indexed_blocks": stats["indexed_blocks"]}, rows
    return {"allocated_blocks": private.allocated, "peak_blocks": private.peak,
            "index_hits": 0, "indexed_blocks": 0}, rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--agents", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--system-tokens", type=int, default=4096, help="the prompt all agents share")
    parser.add_argument("--context-tokens", type=int, default=512, help="per-agent private context")
    parser.add_argument("--turn-tokens", type=int, default=512, help="tokens each turn adds")
    parser.add_argument("--turns", type=int, default=6)
    parser.add_argument("--seed", type=int, default=29)
    parser.add_argument("--min-reduction", type=float, default=0.30)
    parser.add_argument("--json", type=Path, help="write the receipt here")
    args = parser.parse_args(argv)

    streams = workload(args.agents, args.system_tokens, args.context_tokens,
                       args.turn_tokens, args.turns, args.seed)
    arena = sum(prefix_tree.blocks_for(sum(len(p) for p in parts), args.block_size) for parts in streams)
    base, base_rows = serve(streams, args.block_size, "private", arena)
    tree, tree_rows = serve(streams, args.block_size, "tree", arena)

    for agent in base_rows:
        for got, want in zip(tree_rows[agent], base_rows[agent], strict=True):
            if not np.array_equal(got, want):
                print(f"agent {agent}: prefix-tree rows differ from the private pool", file=sys.stderr)
                return 1

    reduction = 1 - tree["allocated_blocks"] / base["allocated_blocks"]
    peak_reduction = 1 - tree["peak_blocks"] / base["peak_blocks"]
    report = {
        "bench": "prefix-tree shared KV-cache block deduplication",
        "agents": args.agents,
        "block_size": args.block_size,
        "system_tokens": args.system_tokens,
        "context_tokens": args.context_tokens,
        "turn_tokens": args.turn_tokens,
        "turns": args.turns,
        "seed": args.seed,
        "private": base,
        "prefix_tree": tree,
        "unique_block_reduction": reduction,
        "peak_block_reduction": peak_reduction,
        "rows_bitwise_equal": True,
        "min_reduction": args.min_reduction,
        "pass": reduction >= args.min_reduction,
    }
    print(f"{args.agents} agents, {args.system_tokens}-token shared system prompt, "
          f"{args.turns} turns of {args.turn_tokens} tokens, block size {args.block_size}")
    print(f"  unique blocks allocated: private {base['allocated_blocks']} -> "
          f"prefix tree {tree['allocated_blocks']} ({reduction:.1%} fewer)")
    print(f"  peak blocks resident:    private {base['peak_blocks']} -> "
          f"prefix tree {tree['peak_blocks']} ({peak_reduction:.1%} fewer)")
    print(f"  blocks served by the index: {tree['index_hits']}; "
          f"rows bitwise equal to the private pool: yes")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"  receipt: {args.json}")
    if not report["pass"]:
        print(f"  FAIL: reduction {reduction:.1%} is under the {args.min_reduction:.0%} bar", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
