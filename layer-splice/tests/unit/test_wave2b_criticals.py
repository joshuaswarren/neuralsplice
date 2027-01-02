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


def test_sglang_multi_token_extend_reuses_held_req_and_preserves_prefix_in_place(monkeypatch):
    """#693: post-prefill n_tok > 1 extend must reuse the held Req with req.prefix_len = pos
    matching SGLang's Req.kv.req_pool_idx / Req.prefix_len / ReqToTokenPool.alloc contract
    (strict __slots__ stand-ins refuse unknown attributes like req.req_pool_idx or req.prefix_indices)."""

    class _StrictReqKv:
        __slots__ = ("kv_allocated_len", "kv_committed_len", "req_pool_idx")

        def __init__(self):
            self.req_pool_idx = None
            self.kv_allocated_len = 0
            self.kv_committed_len = 0

        @property
        def holds_kv(self):
            return self.req_pool_idx is not None

        def set_row_len(self, end):
            self.kv_allocated_len = end
            self.kv_committed_len = end

    class _StrictReq:
        __slots__ = (
            "extend_end",
            "extend_start_loc",
            "full_untruncated_fill_ids",
            "kv",
            "logprob_start_len",
            "origin_input_ids",
            "origin_input_text",
            "prefix_len",
            "rid",
            "sampling_params",
        )

        def __init__(self, rid, origin_input_text, origin_input_ids, sampling_params):
            self.rid = rid
            self.origin_input_text = origin_input_text
            self.origin_input_ids = origin_input_ids
            self.sampling_params = sampling_params
            self.full_untruncated_fill_ids = origin_input_ids
            self.logprob_start_len = -1
            self.prefix_len = 0
            self.extend_start_loc = 0
            self.extend_end = len(origin_input_ids)
            self.kv = _StrictReqKv()

        @property
        def extend_len(self):
            return self.extend_end - self.prefix_len

    class _StrictReqToTokenPool:
        def __init__(self, size=4, width=32):
            self.free_slots = list(range(size))
            self.req_to_token = [[0] * width for _ in range(size)]
            self._next_kv = 10

        def alloc(self, reqs):
            reusing = [i for i, r in enumerate(reqs) if r.kv.holds_kv]
            assert all(reqs[i].kv.kv_allocated_len > 0 for i in reusing)
            needed = len(reqs) - len(reusing)
            assert len(self.free_slots) >= needed
            out = []
            for r in reqs:
                if not r.kv.holds_kv:
                    r.kv.req_pool_idx = self.free_slots.pop(0)
                out.append(r.kv.req_pool_idx)
            return out

        def free(self, req):
            assert isinstance(req, _StrictReq), "free() takes a Req object, not an int"
            assert req.kv.holds_kv
            self.free_slots.append(req.kv.req_pool_idx)
            req.kv.req_pool_idx = None

    class _StrictScheduleBatch:
        def __init__(self, reqs, pool):
            self.reqs = reqs
            self.req_to_token_pool = pool
            self.input_ids = [0]
            self.prefill_input_ids_cpu = None
            self.prefix_lens = []
            self.extend_lens = []
            self.seq_lens = []

        @classmethod
        def init_new(cls, *, reqs, req_to_token_pool, **_kw):
            return cls(reqs, req_to_token_pool)

        def prepare_for_extend(self):
            rows = self.req_to_token_pool.alloc(self.reqs)
            for req, row in zip(self.reqs, rows, strict=True):
                prefix_len = req.prefix_len
                extend_len = req.extend_len
                assert extend_len > 0
                # Mirrors SGLang _prefix_kv_indices + write_cache_indices:
                # held row keeps [0, prefix_len) in place and writes new slots at [prefix_len, extend_end).
                for pos in range(prefix_len, req.extend_end):
                    self.req_to_token_pool.req_to_token[row][pos] = self.req_to_token_pool._next_kv
                    self.req_to_token_pool._next_kv += 1
                req.kv.set_row_len(req.extend_end)
                self.prefix_lens.append(prefix_len)
                self.extend_lens.append(extend_len)
                self.seq_lens.append(req.extend_end)

    sb_mod = types.ModuleType("sglang.srt.managers.schedule_batch")
    sb_mod.Req = _StrictReq
    sb_mod.ScheduleBatch = _StrictScheduleBatch
    rc_mod = types.ModuleType("sglang.srt.runtime_context")
    rc_mod.get_schedule = lambda: SimpleNamespace(page_size=1)
    sp_mod = types.ModuleType("sglang.srt.sampling.sampling_params")
    sp_mod.SamplingParams = lambda **kw: SimpleNamespace(**kw)
    spec_mod = types.ModuleType("sglang.srt.speculative.spec_info")
    spec_mod.SpeculativeAlgorithm = SimpleNamespace(NONE="NONE")
    fb_mod = types.ModuleType("sglang.srt.model_executor.forward_batch_info")
    fb_mod.ForwardBatch = SimpleNamespace(init_new=lambda batch, runner, **kw: SimpleNamespace(batch=batch))

    for name, mod in (
        ("sglang", types.ModuleType("sglang")),
        ("sglang.srt", types.ModuleType("sglang.srt")),
        ("sglang.srt.managers", types.ModuleType("sglang.srt.managers")),
        ("sglang.srt.managers.schedule_batch", sb_mod),
        ("sglang.srt.runtime_context", rc_mod),
        ("sglang.srt.sampling", types.ModuleType("sglang.srt.sampling")),
        ("sglang.srt.sampling.sampling_params", sp_mod),
        ("sglang.srt.speculative", types.ModuleType("sglang.srt.speculative")),
        ("sglang.srt.speculative.spec_info", spec_mod),
        ("sglang.srt.model_executor", types.ModuleType("sglang.srt.model_executor")),
        ("sglang.srt.model_executor.forward_batch_info", fb_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    pool = _StrictReqToTokenPool(size=4, width=32)
    backend = object.__new__(_Stage)
    backend._torch = SimpleNamespace()
    backend.device = "cpu"
    backend.n_ctx = 32
    backend.parts = "mlp"
    backend.pos = 0
    backend._req = None
    backend._batch = None
    backend.runner = SimpleNamespace(
        device="cpu",
        model_config=SimpleNamespace(),
        req_to_token_pool=pool,
        token_to_kv_pool_allocator=SimpleNamespace(),
        _prepare_eager_forward_batch=lambda fb: None,
    )

    # 1. Initial prefill of 4 tokens allocates row 0 with slots [10, 11, 12, 13].
    backend._forward_batch(4)
    backend.pos = 4
    first_req = backend._req
    row0 = first_req.kv.req_pool_idx
    assert row0 == 0
    assert pool.req_to_token[row0][:4] == [10, 11, 12, 13]
    free_after_prefill = list(pool.free_slots)

    # 2. Post-prefill multi-token extend (3 tokens) must reuse the exact same Req & row,
    #    set prefix_len=4, preserve [10, 11, 12, 13] in place, append [14, 15, 16], and leak 0 rows.
    backend._forward_batch(3)
    assert backend._req is first_req
    assert backend._req.kv.req_pool_idx == row0
    assert backend._batch.prefix_lens == [4]
    assert backend._batch.extend_lens == [3]
    assert backend._batch.seq_lens == [7]
    assert pool.req_to_token[row0][:7] == [10, 11, 12, 13, 14, 15, 16]
    assert pool.free_slots == free_after_prefill
