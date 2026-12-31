"""Cross-lane parity test for Invention #6: tier2_ane.thinking_budget vs hccomposer.npu_thinking."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_ROOT / "layer-splice" / "tier2-ane"), str(_ROOT / "composer" / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hccomposer import npu_thinking
from tier2_ane import thinking_budget


def test_thinking_budget_contracts_match_across_lanes():
    assert npu_thinking.THINKING_BUDGET_SLOT == thinking_budget.THINKING_BUDGET_SLOT
    assert npu_thinking.THINKING_FEAT_DIM == thinking_budget.THINKING_FEAT_DIM == 64
    assert npu_thinking.THINKING_HIDDEN_DIM == thinking_budget.THINKING_HIDDEN_DIM == 32
    assert npu_thinking.THINKING_OUT_DIM == thinking_budget.THINKING_OUT_DIM == 4
    assert npu_thinking.EFFORT_LEVELS == thinking_budget.EFFORT_LEVELS == ("minimal", "low", "medium", "high")
    assert npu_thinking.ENABLE_THINKING_EFFORTS == thinking_budget.ENABLE_THINKING_EFFORTS == frozenset(
        {"medium", "high"}
    )


def test_bit_identical_features_weights_and_predictions_across_lanes():
    w_t2 = thinking_budget.default_thinking_budget_weights()
    w_hc = npu_thinking.default_thinking_budget_weights()
    assert np.array_equal(w_t2.w1, w_hc.w1)
    assert np.array_equal(w_t2.b1, w_hc.b1)
    assert np.array_equal(w_t2.w2, w_hc.w2)
    assert np.array_equal(w_t2.b2, w_hc.b2)

    # Check bit-identical feature vectors & predictions across 256 diverse prompts.
    _, _, prompts = thinking_budget.build_thinking_budget_dataset(n_per_class=64, seed=20270101)
    for i, prompt in enumerate(prompts):
        sys_p = "" if i % 2 == 0 else "You are a helpful assistant."
        msg_n = (i % 4) + 1
        max_tok = 64 if i % 3 == 0 else None

        f_t2 = thinking_budget.featurize_thinking_prompt(
            prompt, system_prompt=sys_p, message_count=msg_n, max_tokens=max_tok
        )
        f_hc = npu_thinking.featurize_thinking_prompt(
            prompt, system_prompt=sys_p, message_count=msg_n, max_tokens=max_tok
        )
        assert np.array_equal(f_t2, f_hc), f"feature mismatch at prompt {i}"

        l_t2 = thinking_budget.thinking_budget_mlp_forward(f_t2, w_t2)
        l_hc = npu_thinking.thinking_budget_mlp_forward(f_hc, w_hc)
        assert np.array_equal(l_t2, l_hc), f"logit mismatch at prompt {i}"

        e_t2, c_t2 = thinking_budget.effort_from_logits(l_t2)
        e_hc, c_hc = npu_thinking.effort_from_logits(l_hc)
        assert e_t2 == e_hc
        assert c_t2 == c_hc

    # Also verify payload field extraction matches identically.
    payloads = [
        {"messages": [{"role": "system", "content": "Short."}, {"role": "user", "content": "What is 9 * 7?"}]},
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "Summarize this."}]}], "max_tokens": 128},
        {"prompt": "Write a SQL window function query.", "max_completion_tokens": 512},
        {"prompt": ["First line.", "Second line."]},
    ]
    for body in payloads:
        assert thinking_budget.extract_thinking_prompt_fields(body) == npu_thinking.extract_thinking_prompt_fields(body)


def test_default_weights_are_bit_portable_across_openblas_thread_counts():
    script = (
        "import hashlib, sys; "
        f"sys.path[:0] = [{str(_ROOT / 'layer-splice' / 'tier2-ane')!r}, {str(_ROOT / 'composer' / 'src')!r}]; "
        "from tier2_ane import thinking_budget as t2; "
        "from hccomposer import npu_thinking as hc; "
        "h = lambda w: hashlib.sha256(b''.join(a.tobytes() for a in (w.w1, w.b1, w.w2, w.b2))).hexdigest(); "
        "print(h(t2.default_thinking_budget_weights()), h(hc.default_thinking_budget_weights()))"
    )
    digests = []
    for threads in ("1", "4"):
        env = {**os.environ, "OPENBLAS_NUM_THREADS": threads}
        out = subprocess.check_output([sys.executable, "-c", script], env=env, text=True).strip()
        h_t2, h_hc = out.split()
        assert h_t2 == h_hc
        digests.append(h_t2)
    assert digests[0] == digests[1]


def test_composer_npu_thinking_has_zero_cross_lane_imports():
    forbidden = {"tier2_ane", "xkv", "specfabric"}
    for rel in (
        "composer/src/hccomposer/npu_thinking.py",
        "composer/src/hccomposer/fleet_mesh.py",
        "composer/tests/test_npu_thinking.py",
    ):
        tree = ast.parse((_ROOT / rel).read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, (rel, alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, (rel, node.module)
