"""Folded Nano trunks: GGUF directories, cache budgets and offline launch plans."""

import json
import os
import struct
import sys
from pathlib import Path

import pytest
from test_auto_router import _engines, _mk_gguf
from test_release_models import _gguf

from layersplice import auto_router as ar
from layersplice import gguf_facts, gpu_budget, llama_kv, splice_cli

GIB = 1 << 30
# Published UD-Q4_K_XL shards, unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF.
SHARDS = (49_524_185_280, 3_858_659_584)
STATE = 32 * 4 * (3 * (3072 + 3 * (3072 + 1536)) + 24 * 128 * 128)


@pytest.fixture
def nano(tmp_path, monkeypatch):
    """Only the headers are real; no large file allocation even on non-sparse filesystems."""
    files = {}
    for i, size in enumerate(SHARDS):
        path = tmp_path / f"NemoChonk-95B-A7B-UD-Q4_K_XL-{i + 1:05d}-of-00002.gguf"
        _gguf(
            path,
            "nemochonk",
            [
                ("split.count", 4, 2),
                ("split.no", 4, i),
                ("general.file_type", 4, 15),
                ("nemochonk.context_length", 4, 1048576),
                ("nemochonk.attention.indexer.key_length", 4, 128),
            ],
            nextn=0,
        )
        files[str(path)] = size
    getsize = os.path.getsize
    monkeypatch.setattr(os.path, "getsize", lambda p: files.get(str(p), getsize(p)))
    monkeypatch.delenv("LS_ROOT_MAX_BYTES", raising=False)
    return next(iter(files))


@pytest.mark.parametrize(
    ("arch", "expected"),
    [
        ("nemo-chonk", "nemochonk"),
        ("NemoChonk", "nemochonk"),
        ("mistral5", "mistral5"),
        ("mistral_5_nano", "mistral5"),
        ("Mistral5Nano", "mistral5"),
        ("Mistral 5 Nano", "mistral5"),
    ],
)
def test_folded_architecture_uses_producer_keys_not_filename(tmp_path, arch, expected):
    path = tmp_path / "model.gguf"
    _mk_gguf(
        path,
        arch,
        40,
        3072,
        262144,
        512,
        10,
        16,
        1,
        12288,
        [(f"{arch}.expert_feed_forward_length", 4, 4096), (f"{arch}.ssm.group_count", 4, 24)],
    )
    p = ar.profile_gguf(str(path))
    assert p.arch == p.model_type == expected and p.is_moe and p.is_recurrent
    assert (p.n_layers, p.attention_layers, p.recurrent_layers, p.moe_layers) == (40, 8, 32, 28)
    assert (p.num_experts, p.top_k) == (512, 10)
    assert round(p.params_total) == 95 and round(p.params_active) == 7
    assert ar.decide(p, _engines(("sandrune",))).engine == "sandrune"


def test_unrelated_pack_is_not_promoted_by_name(tmp_path):
    path = tmp_path / "mtp-NemoChonk-UD-Q4_K_XL.gguf"
    _mk_gguf(path, "llama", extra=[("general.file_type", 4, 15)])
    p = ar.profile_gguf(str(path))
    assert (p.arch, p.quant_name, p.recurrent_bytes) == ("llama", "Q4_K_M", 0)


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("attention.recurrent_layers", [0] * 40),
        ("ssm.group_count", 0),
        ("ssm.inner_size", 999),
        ("ssm.time_step_rank", 12),
        ("ssm.state_size", 64),
        ("attention.indexer.key_length", 0),
    ],
)
def test_reject_contradictory_cache_geometry(tmp_path, key, bad):
    path = tmp_path / "bad.gguf"
    _gguf(path, "nemochonk", [(f"nemochonk.{key}", 4, bad)], nextn=0)
    with pytest.raises(ValueError):
        ar.profile_gguf(str(path))


def test_dynamic_quant_all_shards_and_facts(nano, capsys):
    p = ar.profile_gguf(nano)
    assert p.size_bytes == sum(SHARDS)
    assert p.quant_name == "UD-Q4_K_XL" and p.file_type == 15
    assert p.quant_bits == pytest.approx(4.49, abs=0.01)
    with pytest.raises(ValueError, match="over budget"):
        ar.decide(p, _engines(), budget_gb=52)  # would fit shard one, or 95B * 4 bits
    assert gguf_facts.main([nano]) == 0
    facts = json.loads(capsys.readouterr().out)
    assert facts["weight_bytes"] == sum(SHARDS) and facts["quant_name"] == p.quant_name
    assert facts["kv_bytes_per_token"] == 8 * (256 * 2 + 128) * 2
    assert facts["recurrent_bytes"] == STATE
    second = gpu_budget.split_files(nano)[1]
    with pytest.raises(ValueError, match="open the first"):
        ar.profile_gguf(second)
    Path(second).unlink()
    with pytest.raises(FileNotFoundError):
        ar.profile_gguf(nano)


def _directory(path, tensors):
    header = bytearray(path.read_bytes())
    struct.pack_into("<Q", header, 8, len(tensors))
    offset = 0
    for layer, kind, size in tensors:
        name = f"blk.{layer}.ffn_down_exps.weight".encode()
        header += struct.pack("<Q", len(name)) + name + struct.pack("<IQIQ", 1, 256, kind, offset)
        offset += size
    path.write_bytes(header + bytes(-len(header) % 32 + offset))


def test_mixed_layer_extents_drive_partial_offload(tmp_path):
    # Q4_K rows, then two F16 rows. The last block is split across files.
    parts = [[(i, 12, 160) for i in range(39)] + [(39, 1, 512)], [(39, 1, 512)]]
    for i, tensors in enumerate(parts):
        path = tmp_path / f"pack-{i + 1:05d}-of-00002.gguf"
        _gguf(
            path,
            "nemochonk",
            [("split.count", 4, 2), ("split.no", 4, i), ("general.name", 8, "Nano UD-Q4_K_XL")],
            nextn=0,
        )
        _directory(path, tensors)
    p = ar.profile_gguf(str(tmp_path / "pack-00001-of-00002.gguf"))
    assert p.layer_bytes == (160,) * 39 + (1024,)
    assert p.quant_bits == 8 * p.size_bytes / (41 * 256)
    one = gpu_budget.gpu_bytes_for(p, 1, 8192)
    assert one == 1024 + STATE // 32  # last block is recurrent, no per-token K/V
    assert gpu_budget.gpu_bytes_for(p, 4, 8192) == 1024 + 3 * 160 + 3 * (STATE // 32) + 8192 * 1280
    assert gpu_budget.layers_for(p, n_ctx=8192, vram_bytes=one, headroom_bytes=0) == 1
    assert gpu_budget.layers_for(p, n_ctx=8192, vram_bytes=one - 1, headroom_bytes=0) == 0
    assert gpu_budget.gpu_bytes_for(p, 0, 8192) == 0


@pytest.mark.parametrize(("k", "v", "per_layer"), [("f16", "f16", 1280), ("q8_0", "f16", 920), ("q8_0", "q8_0", 680)])
def test_snapshot_covers_index_keys_and_fixed_gdp_state(nano, k, v, per_layer):
    p = ar.profile_gguf(nano)
    ctx = 245760
    token_planes = 8 * per_layer * ctx
    assert gpu_budget.kv_ctx_bytes(p, ctx, k, v) == token_planes
    assert gpu_budget.snapshot_bytes(p, ctx, k, v) == token_planes + STATE
    assert llama_kv.kv_total_bytes(p, ctx, k, v) == token_planes + STATE
    assert gpu_budget.gpu_bytes_for(p, 99, ctx, k, v) == sum(SHARDS) + token_planes + STATE


def _meminfo(available):
    return f"MemTotal: {96 << 20} kB\nMemAvailable: {available >> 10} kB\n"


def test_unified_needs_a_second_state_and_respects_worker_root_cap(nano, monkeypatch):
    p = ar.profile_gguf(nano)
    root = gpu_budget.snapshot_bytes(p, 262144)
    live = sum(SHARDS) + root
    budget = dict(floor=8192, cap=262144)
    assert gpu_budget.context_for(p, free_bytes=live + 2 * GIB, **budget) == 262144
    assert gpu_budget.context_for(p, free_bytes=live + 2 * GIB - 1, **budget) == 245760
    # Host limit preserves 10 GiB for the OS after the load.
    room = live + root + 10 * GIB
    assert gpu_budget.unified_context_for(p, meminfo=_meminfo(room + 1024), **budget) == 262144
    assert gpu_budget.unified_context_for(p, meminfo=_meminfo(room - 1024), **budget) == 245760
    monkeypatch.setenv("LS_ROOT_MAX_BYTES", str(root - 1))
    assert gpu_budget.unified_context_for(p, meminfo=_meminfo(90 * GIB), **budget) == 245760


@pytest.fixture
def workers(monkeypatch):
    engines = _engines(("llamacpp", "llamacpp-cpu", "sandrune"))
    monkeypatch.setattr(ar, "probe_engines", lambda: engines)
    monkeypatch.setattr(ar, "discover_draft", lambda *a: "")
    monkeypatch.setattr(splice_cli, "collect_draft_candidates", lambda *a: [])
    monkeypatch.setattr(gpu_budget, "probe_vram_bytes", lambda: None)
    monkeypatch.setattr(gpu_budget, "probe_unified_memory", lambda: _meminfo(80 * GIB))
    monkeypatch.setenv("SPLICE_CORE_BIN", sys.executable)
    monkeypatch.setenv("LS_LLAMA_SERVER_BIN", sys.executable)
    monkeypatch.setenv("LS_TOKENIZER_BIN", sys.executable)
    monkeypatch.setenv("LS_SANDRUNE_BIN", "/test/fork")
    monkeypatch.setenv("LS_LLAMACPP_BIN", "/test/upstream")
    return engines


@pytest.mark.parametrize(
    ("backend", "expected"), [("auto", "llamacpp"), ("llamacpp", "llamacpp"), ("sandrune", "sandrune")]
)
def test_worker_and_cache_plan(nano, workers, capsys, backend, expected):
    assert splice_cli.main(["serve", "--model", nano, "--dry-run", "--gguf-backend", backend, "--kv", "int8"]) == 0
    output = capsys.readouterr()
    plan = json.loads(output.out)
    (stage,) = plan["plan"]["stages"]
    assert stage["engine"] == expected
    argv = stage["argv"]
    assert argv[0] == ("/test/fork" if expected == "sandrune" else "/test/upstream")
    assert "0:40" in argv and argv[argv.index("--n-ctx") + 1] == "262144"
    assert argv[argv.index("--cache-type-v") + 1] == "q8_0"
    assert plan["memory"]["snapshot_bytes"] == 262144 * 8 * 680 + STATE
    assert plan["memory"]["live_bytes"] == sum(SHARDS) + plan["memory"]["snapshot_bytes"] + 2 * GIB
    assert plan["tokenizer"][0] == sys.executable
    if backend != "auto":
        assert plan["native_candidates"] == []
    if expected == "sandrune":
        assert "not accelerated" in output.err and "--managed-decode" not in plan["door"]
    else:
        assert all("--spec-type" not in cmd for cmd in plan["native_candidates"])


def test_backend_fallback_and_explicit_choice_fail_closed(nano, workers, capsys):
    workers["llamacpp"]["spawnable"] = False
    cmd = ["serve", "--model", nano, "--dry-run", "--n-ctx", "16384"]
    assert splice_cli.main(cmd) == 0
    plan = json.loads(capsys.readouterr().out)
    (stage,) = plan["plan"]["stages"]
    assert stage["engine"] == "sandrune" and not plan["native_candidates"]
    assert stage["argv"][stage["argv"].index("--n-ctx") + 1] == "16384"
    assert splice_cli.main([*cmd, "--gguf-backend", "llamacpp"]) == 2
    assert "LS_LLAMACPP_BIN" in capsys.readouterr().err
    workers["sandrune"]["kv_precisions"] = ("fp16",)
    assert splice_cli.main([*cmd, "--kv", "int8"]) == 2
    assert "ls-worker-sandrune" in capsys.readouterr().err


def test_no_cpu_offload_escape_on_unified_memory(nano, workers, monkeypatch, capsys):
    monkeypatch.setattr(gpu_budget, "probe_unified_memory", lambda: _meminfo(48 * GIB))
    assert splice_cli.main(["serve", "--model", nano, "--dry-run"]) == 2
    assert "exceeding available unified memory" in capsys.readouterr().err
