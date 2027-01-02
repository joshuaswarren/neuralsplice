"""Regression tests for neuralsplice issues #693, #694, and #695."""
from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest

from layersplice.engines.sglang_backend import _Stage
from layersplice.worker_ane_full import Chain, Refuse
from layersplice.worker_phosphene import apply_attn_block, apply_mlp_block


class _NonIdentityFake:
    """Fake ANE decoder whose argmax output differs from its input token (output = (input + 1) % 4)."""

    def __init__(self, n=2):
        self.progs = [{} for _ in range(n)]
        self.max_len = 16
        self.resident_states = False
        self.states = [{"s": np.zeros(2, np.float16)} for _ in range(n)]
        self.calls: list[tuple[int, int]] = []
        self.closed = False

    def drain(self):
        pass

    def reset(self):
        self.states = [{"s": np.zeros(2, np.float16)} for _ in self.progs]

    def step(self, token, pos, cos, sin, embed, check=None):
        self.calls.append((token, pos))
        for st in self.states:
            st["s"] = st["s"] + 1
        hidden = np.zeros(4, np.float32)
        hidden[(token + 1) % 4] = 3.0
        return hidden, [(0.0, 0.1)] * len(self.progs)

    def close(self):
        self.closed = True


def test_ane_trim_target_replays_input_tokens_not_predictions():
    """#694: trim_target must replay original input tokens, not predicted top1 outputs."""
    target = _NonIdentityFake()
    draft = _NonIdentityFake()
    embed = np.zeros((8, 4), np.float32)
    head = np.eye(4, dtype=np.float32)
    chain = Chain(target, embed, head, None, None, draft=draft, eos=7)

    # Inputs [0, 1, 2] -> outputs [1, 2, 3].
    out = chain.verify_serial([0, 1, 2])
    assert out == [1, 2, 3]
    assert [c[0] for c in target.calls] == [0, 1, 2]

    before = len(target.calls)
    chain.trim_target(1)
    replayed = [c[0] for c in target.calls[before:]]
    # Must replay original inputs [0, 1] at pos [0, 1], NOT outputs [1, 2]!
    assert replayed == [0, 1]
    assert [c[1] for c in target.calls[before:]] == [0, 1]
    assert chain.pos == 2
    assert chain.history == [1, 2]

    with pytest.raises(Refuse):
        chain.trim_target(5)


def test_ane_trim_draft_replays_input_tokens_not_predictions():
    """#694: trim_draft must also replay draft input tokens (starting at anchor)."""
    target = _NonIdentityFake()
    draft = _NonIdentityFake()
    embed = np.zeros((8, 4), np.float32)
    head = np.eye(4, dtype=np.float32)
    chain = Chain(target, embed, head, None, None, draft=draft, eos=7)

    # anchor=0 -> steps feed [0, 1, 2], emit [1, 2, 3]
    drafted = chain.draft_k(0, 3)
    assert drafted == [1, 2, 3]
    assert [c[0] for c in draft.calls] == [0, 1, 2]

    before = len(draft.calls)
    chain.trim_draft(1)
    replayed = [c[0] for c in draft.calls[before:]]
    assert replayed == [0, 1]
    assert chain.draft_pos == 2


def test_phosphene_gemma3_four_norm_vs_llama_two_norm():
    """#695: apply_attn_block / apply_mlp_block honor Gemma-3's 4-norm wiring and preserve Llama 2-norm."""
    # Gemma-3 style layer with 4 distinct norms (scaled cleanly to verify exact order).
    gemma_layer = SimpleNamespace(
        input_layernorm=lambda x: x * 2.0,
        self_attn=lambda x, m, c: x + 1.0,
        post_attention_layernorm=lambda x: x * 3.0,
        pre_feedforward_layernorm=lambda x: x * 5.0,
        mlp=lambda x: x + 2.0,
        post_feedforward_layernorm=lambda x: x * 7.0,
    )
    h0 = np.array([1.0], dtype=np.float32)
    # Attn: h0 + post_attn_norm(self_attn(in_norm(h0))) = 1 + 3*(2*1 + 1) = 10
    h1 = apply_attn_block(gemma_layer, h0, None, None)
    assert np.allclose(h1, [10.0])
    # MLP: h1 + post_ff_norm(mlp(pre_ff_norm(h1))) = 10 + 7*(5*10 + 2) = 10 + 364 = 374
    h2 = apply_mlp_block(gemma_layer, h1)
    assert np.allclose(h2, [374.0])

    # Llama / Qwen style 2-norm layer (no pre_feedforward_layernorm).
    llama_layer = SimpleNamespace(
        input_layernorm=lambda x: x * 2.0,
        self_attn=lambda x, m, c: x + 1.0,
        post_attention_layernorm=lambda x: x * 3.0,
        mlp=lambda x: x + 2.0,
    )
    # Attn: h0 + self_attn(in_norm(h0)) = 1 + (2*1 + 1) = 4
    l1 = apply_attn_block(llama_layer, h0, None, None)
    assert np.allclose(l1, [4.0])
    # MLP: l1 + mlp(post_attn_norm(l1)) = 4 + (3*4 + 2) = 18
    l2 = apply_mlp_block(llama_layer, l1)
    assert np.allclose(l2, [18.0])


def test_sglang_multi_token_extend_preserves_prefix_indices_and_frees_old_row(monkeypatch):
    """#693: post-prefill n_tok > 1 extend must forward prefix_indices and free the old pool row."""
    captured = {"prefix_indices": [], "freed": [], "extend_starts": []}

    class _FakeSlots(list):
        def clone(self):
            return list(self)

    class _FakePool:
        def __init__(self):
            self.table = {0: [10, 11, 12, 13, 0, 0]}

        class _Indexer:
            def __init__(self, table):
                self._table = table

            def __getitem__(self, key):
                row, sl = key
                return _FakeSlots(self._table[row][sl])

        @property
        def req_to_token(self):
            return self._Indexer(self.table)

        def free(self, row):
            captured["freed"].append(row)

    # Stub minimal sglang forward_batch_info module so _forward_batch runs offline without GPU.
    fake_fb_mod = types.ModuleType("sglang.srt.model_executor.forward_batch_info")
    fake_fb_mod.ForwardBatch = SimpleNamespace(init_new=lambda batch, runner, **kw: SimpleNamespace(batch=batch))
    monkeypatch.setitem(sys.modules, "sglang", types.ModuleType("sglang"))
    monkeypatch.setitem(sys.modules, "sglang.srt", types.ModuleType("sglang.srt"))
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor", types.ModuleType("sglang.srt.model_executor"))
    monkeypatch.setitem(sys.modules, "sglang.srt.model_executor.forward_batch_info", fake_fb_mod)

    backend = object.__new__(_Stage)
    backend._torch = SimpleNamespace()
    backend.device = "cpu"
    backend.parts = "mlp"
    backend.pos = 4
    backend._req = SimpleNamespace(req_pool_idx=0)
    backend._batch = SimpleNamespace()
    backend.runner = SimpleNamespace(
        req_to_token_pool=_FakePool(),
        _prepare_eager_forward_batch=lambda fb: None,
    )

    def fake_new_batch(n_tok, extend_start=0, prefix_indices=None):
        captured["extend_starts"].append((n_tok, extend_start))
        captured["prefix_indices"].append(prefix_indices)
        backend._req = SimpleNamespace(req_pool_idx=1)
        return SimpleNamespace(req=backend._req)

    backend._new_batch = fake_new_batch
    backend._forward_batch(3)

    assert captured["extend_starts"] == [(7, 4)]
    assert captured["prefix_indices"] == [[10, 11, 12, 13]]
    assert captured["freed"] == [0]
