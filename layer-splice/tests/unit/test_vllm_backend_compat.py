"""vllm_backend against the vLLM 0.27.1 and 0.35.0 interfaces it calls.

The field lists are copied from FlashAttentionMetadata in each release, and
the parameters from set_forward_context, which are the same in both. No vLLM,
torch or GPU is needed: the stubs only record what the backend passes.
"""

import dataclasses
import sys
from types import ModuleType, SimpleNamespace

import pytest

from layersplice.engines import vllm_backend

COMMON = ["num_actual_tokens", "max_query_len", "query_start_loc",
          "max_seq_len", "seq_lens", "block_table", "slot_mapping"]
CASCADE = ["use_cascade", "common_prefix_len", "cu_prefix_query_lens",
           "prefix_kv_lens", "suffix_kv_lens"]
DEFAULTED = ["max_dcp_context_kv_len", "dcp_context_kv_lens",
             "num_decode_reqs", "num_prefill_reqs", "num_decode_tokens",
             "num_prefill_tokens", "scheduler_metadata", "max_num_splits",
             "causal", "rswa_prefix_lens", "rswa_window",
             "rswa_window_tensor"]


def _metadata_cls(required, defaulted=()):
    return dataclasses.make_dataclass(
        "FlashAttentionMetadata",
        [(name, object) for name in required]
        + [(name, object, dataclasses.field(default=None))
           for name in [*DEFAULTED, *defaulted]])


V0271 = _metadata_cls(COMMON + CASCADE, [
    "prefix_scheduler_metadata", "sliding_window", "mm_prefix_range_tensor"])
V0350 = _metadata_cls(COMMON, ["mm_prefix_query_range_tensor"])


def set_forward_context(
        attn_metadata, vllm_config, num_tokens=None, num_tokens_across_dp=None,
        cudagraph_runtime_mode=None, batch_descriptor=None, ubatch_slices=None,
        slot_mapping=None, skip_compiled=False, is_padding=None):
    return attn_metadata, num_tokens, slot_mapping, skip_compiled


def _stage(monkeypatch, cls):
    flash_attn = ModuleType("vllm.v1.attention.backends.flash_attn")
    flash_attn.FlashAttentionMetadata = cls
    for name in ("vllm", "vllm.v1", "vllm.v1.attention",
                 "vllm.v1.attention.backends"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, flash_attn.__name__, flash_attn)
    context = ModuleType("vllm.forward_context")
    context.set_forward_context = set_forward_context
    monkeypatch.setitem(sys.modules, context.__name__, context)
    stage = vllm_backend._Stage.__new__(vllm_backend._Stage)
    stage._torch = SimpleNamespace(
        int32="int32", int64="int64",
        arange=lambda lo, hi, **kw: list(range(lo, hi)),
        tensor=lambda data, **kw: data)
    stage._metadata_extra = vllm_backend.metadata_compat(cls)
    stage._block_table = [[0, 1]]
    stage.device = "cpu"
    stage.pos = 0
    return stage


def test_metadata_builds_on_0271_without_cascade(monkeypatch):
    meta, slots = _stage(monkeypatch, V0271)._metadata(3)
    assert [getattr(meta, name) for name in CASCADE] == [
        False, 0, None, None, None]
    assert (meta.seq_lens, meta.num_prefill_tokens) == ([3], 3)
    assert slots == [0, 1, 2]


def test_metadata_builds_on_0350(monkeypatch):
    stage = _stage(monkeypatch, V0350)
    stage.pos = 3
    meta, slots = stage._metadata(1)
    assert (meta.seq_lens, meta.num_decode_tokens) == ([4], 1)
    assert slots == [3]


@pytest.mark.parametrize("cls", [V0271, V0350])
def test_forward_context_covers_every_owned_layer(monkeypatch, cls):
    stage = _stage(monkeypatch, cls)
    stage.vllm_config = object()
    # Both releases look metadata and slots up by layer name.
    stage.attn_names = ["model.layers.4.attn", "model.layers.5.attn"]
    metas, num_tokens, slots, skip_compiled = stage._ctx(2)
    assert list(metas) == list(slots) == stage.attn_names
    assert all(isinstance(meta, cls) for meta in metas.values())
    assert list(slots.values()) == [[0, 1], [0, 1]]
    assert (num_tokens, skip_compiled) == (2, True)


@pytest.mark.parametrize(("cls", "field"), [
    (_metadata_cls([*COMMON, "new_field"]), "new_field"),
    (_metadata_cls(COMMON[1:]), "num_actual_tokens"),
])
def test_unknown_metadata_layout_is_named(cls, field):
    with pytest.raises(vllm_backend.VllmCompatError, match=field):
        vllm_backend.metadata_compat(cls)


@pytest.mark.parametrize("version", ["0.27.0", "0.9.2", "0.26.1+cu130"])
def test_too_old_vllm_is_refused_before_anything_loads(monkeypatch, version):
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    vllm = ModuleType("vllm")
    vllm.__version__ = version
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    with pytest.raises(vllm_backend.VllmCompatError, match="too old"):
        vllm_backend.load("model", 0, 1, "all")


@pytest.mark.parametrize(("version", "note"), [
    ("0.35.0", ""),
    ("0.35.0+cu130", ""),
    ("0.27.1", "not on 0.27.1"),
    ("0.36.0rc1", "not on 0.36.0rc1"),
    ("0.1.dev1+g6e448d0", "cannot tell"),
    ("dev", "cannot tell"),
])
def test_unvalidated_vllm_is_noted(capsys, version, note):
    vllm_backend.check_vllm_version(version)
    err = capsys.readouterr().err
    assert (note in err) if note else err == ""
