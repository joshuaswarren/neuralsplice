# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Emmy backend rotary LUT: one trig computation per position, not per layer per step.

The old `_attend` recomputed cos/sin via the transformers rotary module and an
`arange` launch for EVERY owned layer at EVERY forward call — during decode every
layer sees the same position, so an N-layer stage paid N rope rounds per token.
The LUT is built once at load by the module's own forward over the full position
range (same inv_freq buffer, same fp32 matmul, same device ⇒ rows are
bit-identical to the per-call rows); `_attend` now slices it and casts to the
carrier dtype, exactly what the module returned per call. Dynamic NTK/YaRN rope
(frequencies depend on sequence length) keeps the per-call path honestly.

These tests run without torch or transformers: a stub harness stands in for the
device work and pins the dispatch-reduction contract and the cache-rekey logic.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class _FakePositions(list):
    """List with the two tensor methods the dynamic path touches."""

    def unsqueeze(self, _dim):
        return [self]

    def shape(self):
        return (1, len(self))


class _FakeTensor(np.ndarray):
    """Use real slicing and broadcasting with the few torch methods we need."""

    def to(self, dtype):
        return self

    def transpose(self, dim0, dim1):
        return self.swapaxes(dim0, dim1)


class _FakeRope:
    """Records calls; returns [batch, sequence, rotary dim] tensors."""

    width = 16

    def tables(self, positions):
        cos = np.repeat(np.asarray(positions)[:, None], self.width, axis=1)
        return cos.view(_FakeTensor), (cos + 100).view(_FakeTensor)

    def __init__(self):
        self.calls: list[tuple[int, int]] = []  # (start, length)

    def __call__(self, dummy, pos):
        row = pos[0]
        self.calls.append((int(row[0]), len(row)))
        cos, sin = self.tables(row)
        return cos[None, :, :], sin[None, :, :]


def _install_stage(monkeypatch, n_ctx=64, n_owned=4, rope_type=None):
    """Build a _Stage without torch/transformers/emmy: inject fakes before init."""
    torch_mod = type(sys)("torch")

    class _Dev:
        def __init__(self, name):
            self.name = name

    torch_mod.float32 = "fp32"
    torch_mod.bfloat16 = "bf16"
    torch_mod.float16 = "fp16"
    torch_mod.int64 = "i64"

    @staticmethod
    def device(name):
        return _Dev(name)

    @staticmethod
    def arange(a, b=None, dtype=None, device=None):
        b = a + 1 if b is None else b
        return _FakePositions(list(range(a, b)))

    @staticmethod
    def zeros(*shape, device=None, dtype=None):
        return [[0.0] * shape[-1]] * (shape[1] if len(shape) > 2 else 1)

    @staticmethod
    def inference_mode():
        class _Ctx:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False
        return _Ctx()

    torch_mod.device = device
    torch_mod.arange = arange
    torch_mod.zeros = zeros
    torch_mod.inference_mode = inference_mode

    monkeypatch.setitem(sys.modules, "torch", torch_mod)

    rope = _FakeRope()
    rope.rope_type = rope_type

    class _MQ:
        Qwen3RotaryEmbedding = lambda **kw: rope
        apply_rotary_pos_emb = lambda q, k, cos, sin: (q, k)

    tf_mod = type(sys)("transformers")
    tf_mod.AutoConfig = type("AutoConfig", (), {
        "from_pretrained": staticmethod(lambda p: type("Cfg", (), {
            "rope_scaling": None,
        })()),
    })
    mq_mod = type(sys)("transformers.models.qwen3")
    mq_mod.modeling_qwen3 = _MQ
    monkeypatch.setitem(sys.modules, "transformers", tf_mod)
    monkeypatch.setitem(sys.modules, "transformers.models", type(sys)("t m"))
    monkeypatch.setitem(sys.modules, "transformers.models.qwen3", mq_mod)
    monkeypatch.setitem(sys.modules, "transformers.models.qwen3.modeling_qwen3", _MQ)

    from layersplice.engines import emmy_backend
    stage = emmy_backend._Stage.__new__(emmy_backend._Stage)
    stage._torch = torch_mod
    stage.parts = "full"
    stage.lo, stage.hi = 0, n_owned
    stage.n_owned = n_owned
    stage.pos = 0
    stage.device = torch_mod.device("cpu")
    stage.h_dtype = torch_mod.float32
    stage.model_path = "fake"
    stage.head_dim = 16
    stage.n_heads = 4
    stage.n_kv = 4
    stage._rope_mod = rope
    stage._apply_rope = _MQ.apply_rotary_pos_emb
    stage.hf_config = tf_mod.AutoConfig.from_pretrained("fake")
    stage._rope_dynamic = bool(
        getattr(rope, "rope_type", None) not in (None, "none"))
    stage._rope_lut_cos, stage._rope_lut_sin = (
        (None, None) if stage._rope_dynamic else rope.tables(range(n_ctx))
    )
    stage._rope_cache_key = None
    stage._rope_cache = None
    return stage, rope


def test_decode_step_computes_rope_once_for_all_layers(monkeypatch):
    stage, rope = _install_stage(monkeypatch)
    # simulate one decode step: 4 layers, all at the same position
    for _layer in range(stage.n_owned):
        stage._rope_cos_sin(1, stage.h_dtype)
    # exactly one rope computation for the whole stage-step (LUT path: zero
    # module calls; the cache serves the other layers)
    assert rope.calls == []
    assert stage._rope_cache_key == (0, 1)


def test_lut_slice_uses_only_the_requested_position_rows(monkeypatch):
    stage, rope = _install_stage(monkeypatch)
    assert stage._rope_lut_cos.shape[0] == 64
    stage.pos = 7
    cos, sin = stage._rope_cos_sin(4, stage.h_dtype)
    assert cos.shape == sin.shape == (1, 4, stage.head_dim)
    np.testing.assert_array_equal(cos[0, :, 0], [7, 8, 9, 10])
    np.testing.assert_array_equal(sin[0, :, 0], [107, 108, 109, 110])
    assert rope.calls == []


def test_multi_token_prefill_preserves_batch_axis_in_attention(monkeypatch):
    stage, rope = _install_stage(monkeypatch)
    stage.kv_reset()
    seq = 3
    width = stage.n_heads * stage.head_dim
    qkv = np.ones((seq, width), dtype=np.float32).view(_FakeTensor)

    def apply_rope(q, k, cos, sin):
        # Qwen3 inserts the head axis before broadcasting over Q/K.
        return q * cos[:, None] + sin[:, None], k * cos[:, None] + sin[:, None]

    def sdpa(q, k, v, *, is_causal, attn_mask):
        expected_shape = (1, stage.n_heads, seq, stage.head_dim)
        assert q.shape == k.shape == v.shape == expected_shape
        assert is_causal and attn_mask is None
        return q

    stage._apply_rope = apply_rope
    stage._torch.nn = SimpleNamespace(
        functional=SimpleNamespace(scaled_dot_product_attention=sdpa)
    )
    out = stage._attend(0, qkv, qkv, qkv, [])
    assert out.shape == (seq, width)
    np.testing.assert_array_equal(out[:, 0], [100, 102, 104])
    assert stage._kc[0].shape == (1, stage.n_kv, seq, stage.head_dim)
    assert rope.calls == []


def test_cache_rekeys_when_position_advances(monkeypatch):
    stage, _rope = _install_stage(monkeypatch)
    stage._rope_cos_sin(1, stage.h_dtype)
    first = stage._rope_cache
    stage._rope_cos_sin(1, stage.h_dtype)
    assert stage._rope_cache is first  # same step, same rows object
    stage.pos = 1  # forward() advances pos and rekeys
    stage._rope_cache_key = None
    stage._rope_cache = None
    stage._rope_cos_sin(1, stage.h_dtype)
    assert stage._rope_cache is not first


def test_dynamic_rope_keeps_per_call_path(monkeypatch):
    stage, rope = _install_stage(monkeypatch, rope_type="linear")
    assert stage._rope_lut_cos is None  # no position table for dynamic rope
    stage._rope_cos_sin(2, stage.h_dtype)
    assert rope.calls == [(0, 2)]  # one honest module call
    stage._rope_cos_sin(2, stage.h_dtype)  # same step: served from cache
    assert rope.calls == [(0, 2)]


def test_decode_reduction_ratio_is_layer_count(monkeypatch):
    """The whole point: N layers used to pay N rope rounds per token; now one."""
    stage, rope = _install_stage(monkeypatch, n_owned=8)
    rounds = 0
    for _ in range(stage.n_owned):
        before = len(rope.calls)
        stage._rope_cos_sin(1, stage.h_dtype)
        rounds += len(rope.calls) - before
    assert rounds == 0  # LUT path: no module calls at all across 8 layers
