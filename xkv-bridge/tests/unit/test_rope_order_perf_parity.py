"""Bit-exact parity and ABBA benchmark coverage for the GGML/HF order kernel."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from xkv import rope

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_rope_order  # noqa: E402


def test_order_translation_matches_permutation_reference_on_strided_input():
    base = np.random.default_rng(27).standard_normal((4, 100, 256)).astype(np.float32)
    x = base[:, ::3, ::2]
    p = rope.ggml_llama_permutation(x.shape[-1])

    ref_ggml = x[..., p]
    ggml = rope.from_hf_order(x, rope.GGML_LLAMA_PERMUTED)
    assert np.array_equal(ggml, ref_ggml)

    ref_hf = np.empty_like(x)
    ref_hf[..., p] = x
    hf = rope.to_hf_order(x, rope.GGML_LLAMA_PERMUTED)
    assert np.array_equal(hf, ref_hf)


def test_bench_rope_order_abba_smoke():
    report = bench_rope_order.run_benchmark(heads=2, tokens=2048, dim=128, rounds=1, inner=5)
    assert report["all_bit_exact"] is True
    for arm_name, stats in report["arms"].items():
        assert stats["bit_exact"] is True, arm_name
        assert stats["wall_speedup_x"] > 1.0, arm_name
    # The decode-side half of this cross-family translation is the hot path:
    # contiguous GGML-order KV arriving from llama.cpp is canonicalized for
    # MLX/vLLM.  Keep a margin that is loose enough for shared CI hardware but
    # strict enough to prevent regression to the scalar fancy-index scatter.
    assert report["arms"]["ggml_to_hf"]["wall_speedup_x"] > 1.5
