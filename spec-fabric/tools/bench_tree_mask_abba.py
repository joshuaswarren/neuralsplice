"""Compare wide tree-mask construction against an unchanged baseline checkout.

Run with PYTHONPATH=spec-fabric/src and pass the baseline checkout root.
"""

from __future__ import annotations

import argparse
import importlib.util
import statistics
import sys
import time
from pathlib import Path

import numpy as np
from specfabric.spec_tree import PrunedTree, TreeNode
from specfabric.tree_pack import build_tree_attention_mask, pack_draft_tree


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()

    path = args.baseline / "spec-fabric/src/specfabric/tree_pack.py"
    spec = importlib.util.spec_from_file_location("specfabric._baseline_tree_pack", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    arms = (module.build_tree_attention_mask, build_tree_attention_mask)

    print("rows additive before_us after_us speedup")
    for n in (16, 64, 65, 128, 256):
        nodes = [TreeNode(0, -1, 0, 1.0)]
        for i in range(1, n):
            parent = (i - 1) // 2
            depth = nodes[parent].depth + 1
            nodes.append(TreeNode(i, parent, depth, 0.5**depth))
        packed = pack_draft_tree(PrunedTree(nodes, 0, 0, False), root_token=0)
        for additive in (False, True):
            np.testing.assert_array_equal(*(fn(packed, additive=additive) for fn in arms))
            calls = max(20, 4096 // n)
            samples = ([], [])
            for rep in range(12):
                order = (1, 0, 0, 1) if (rep + args.reverse) % 2 else (0, 1, 1, 0)
                for arm in order:
                    fn = arms[arm]
                    start = time.perf_counter_ns()
                    for _ in range(calls):
                        fn(packed, additive=additive)
                    samples[arm].append((time.perf_counter_ns() - start) / (1000 * calls))
            before, after = map(statistics.median, samples)
            print(f"{n:4d} {additive!s:>8} {before:9.2f} {after:8.2f} {before / after:7.2f}x")


if __name__ == "__main__":
    main()
