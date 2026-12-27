"""Unit tests for IQ4_XS + q8_0 INT8 KV and Strata Q4 INT8 KV wiring."""

from __future__ import annotations

import argparse
import io
import json
import stat
import struct
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock

import pytest

from layersplice import admission, auto_router, persist_state, splice_cli


def _gguf_kv_str(key: str, value: str) -> bytes:
    kb = key.encode("utf-8")
    vb = value.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<I", 8) + struct.pack("<Q", len(vb)) + vb


def _gguf_kv_u32(key: str, value: int) -> bytes:
    kb = key.encode("utf-8")
    return struct.pack("<Q", len(kb)) + kb + struct.pack("<II", 4, value)


def _gguf_kv_bool_array(key: str, values: list[bool]) -> bytes:
    kb = key.encode("utf-8")
    return (struct.pack("<Q", len(kb)) + kb
            + struct.pack("<IIQ", 9, 7, len(values))
            + bytes(1 if v else 0 for v in values))


def _write_gguf(path: Path, *, arch: str = "qwen4exp", file_type: int | None = 30,
                layers: int = 40, head_count: int = 16, kv_heads: int = 2,
                key_length: int = 256, extra_kvs: list[bytes] | None = None) -> Path:
    kvs = [
        _gguf_kv_str("general.architecture", arch),
        _gguf_kv_u32(f"{arch}.block_count", layers),
        _gguf_kv_u32(f"{arch}.embedding_length", 2048),
        _gguf_kv_u32(f"{arch}.attention.head_count", head_count),
        _gguf_kv_u32(f"{arch}.attention.head_count_kv", kv_heads),
        _gguf_kv_u32(f"{arch}.attention.key_length", key_length),
        _gguf_kv_u32(f"{arch}.feed_forward_length", 512),
        _gguf_kv_u32(f"{arch}.vocab_size", 248320),
    ]
    if file_type is not None:
        kvs.append(_gguf_kv_u32("general.file_type", file_type))
    if extra_kvs:
        kvs += extra_kvs
    header = struct.pack("<IIQQ", 0x46554747, 3, 0, len(kvs))
    path.write_bytes(header + b"".join(kvs))
    return path


def test_profile_gguf_detects_iq4_xs_header_and_filename_fallback(tmp_path: Path):
    iq4 = _write_gguf(tmp_path / "model-a.gguf", file_type=30)
    p = auto_router.profile_gguf(str(iq4))
    assert p.file_type == 30
    assert p.quant_name == "IQ4_XS"
    assert p.quant_bits == 4.25
    assert auto_router.is_iq4_xs(p)

    q4km = _write_gguf(tmp_path / "model-IQ4_XS-misnamed.gguf", file_type=15)
    p_q4 = auto_router.profile_gguf(str(q4km))
    assert p_q4.file_type == 15
    assert p_q4.quant_name == "Q4_K_M"
    assert not auto_router.is_iq4_xs(p_q4)

    fallback = _write_gguf(tmp_path / "Qwen4-35B-A3B-IQ4_XS.gguf", file_type=None)
    p_fb = auto_router.profile_gguf(str(fallback))
    assert p_fb.file_type == -1
    assert p_fb.quant_name == "IQ4_XS"
    assert auto_router.is_iq4_xs(p_fb)


def test_resolve_kv_cache_zero_flag_iq4_xs_and_overrides(tmp_path: Path):
    iq4 = _write_gguf(tmp_path / "qwen4-iq4_xs.gguf", file_type=30)
    prof = auto_router.profile_gguf(str(iq4))
    route = auto_router.Route(mode="monolith", engine="llamacpp", verify=True)

    # Zero-flag IQ4_XS enables q8_0 INT8 KV on both worker and native llama-server arm.
    w_flags, n_flags, meta = splice_cli.resolve_kv_cache(prof, route, argparse.Namespace())
    assert w_flags == ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    assert n_flags == ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on"]
    assert meta == {"k": "q8_0", "v": "q8_0", "auto": True}

    # Explicit --kv fp16 opts out.
    w_fp16, n_fp16, meta_fp16 = splice_cli.resolve_kv_cache(
        prof, route, argparse.Namespace(kv="fp16", kv_int8=False, cache_type_k="", cache_type_v="")
    )
    assert w_fp16 == []
    assert n_fp16 == []
    assert meta_fp16 == {"k": "f16", "v": "f16", "auto": False}

    # Conflicting flags raise cleanly.
    with pytest.raises(ValueError, match="conflicts"):
        splice_cli.resolve_kv_cache(prof, route, argparse.Namespace(kv="fp16", kv_int8=True))


def test_serve_dry_run_iq4_xs_wires_worker_managed_arm_and_native_reference(
    tmp_path: Path, monkeypatch
):
    iq4 = _write_gguf(tmp_path / "Qwen4-35B-IQ4_XS.gguf", file_type=30, extra_kvs=[
        _gguf_kv_bool_array("qwen4exp.attention.recurrent_layers", [True, True, True, False] * 10),
    ])
    monkeypatch.setattr(splice_cli.gpu_budget, "probe_vram_bytes", lambda: None)
    fake_core = tmp_path / "splice-core"
    fake_core.write_text("#!/bin/sh\nexit 0\n")
    fake_core.chmod(0o755)
    fake_llama_srv = tmp_path / "llama-server"
    fake_llama_srv.write_text("#!/bin/sh\nexit 0\n")
    fake_llama_srv.chmod(0o755)

    monkeypatch.setattr(splice_cli, "find_splice_core", lambda: str(fake_core))
    monkeypatch.setattr(splice_cli, "find_llama_server", lambda: str(fake_llama_srv))
    monkeypatch.setattr(splice_cli, "find_tokenizer", lambda: ("", ""))
    real_which = splice_cli.shutil.which
    monkeypatch.setattr(
        splice_cli.shutil,
        "which",
        lambda name, *a, **k: None if name == "llama-server" else real_which(name, *a, **k),
    )
    monkeypatch.setattr(
        auto_router,
        "probe_engines",
        lambda: {
            "llamacpp": {
                "spawnable": True,
                "kind": "bin",
                "verify": True,
                "kv_precisions": ("fp16", "int8"),
            }
        },
    )

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = splice_cli.main([
            "serve",
            "--model", str(iq4),
            "--n-ctx", "245760",
            "--dry-run",
            "--no-persist-state",
        ])
    assert rc == 0
    doc = json.loads(buf.getvalue())
    assert doc["kv_cache"] == {"k": "q8_0", "v": "q8_0", "auto": True}

    stage_argv = doc["plan"]["stages"][0]["argv"]
    assert "--cache-type-k" in stage_argv
    assert stage_argv[stage_argv.index("--cache-type-k") + 1] == "q8_0"
    assert stage_argv[stage_argv.index("--cache-type-v") + 1] == "q8_0"
    assert stage_argv[stage_argv.index("--n-ctx") + 1] == "245760"

    # Native llama-server reference matches KV precision and enables flash attention.
    assert doc["native_candidates"]
    native0 = doc["native_candidates"][0]
    assert native0[native0.index("--cache-type-k") + 1] == "q8_0"
    assert native0[native0.index("--cache-type-v") + 1] == "q8_0"
    assert native0[native0.index("--flash-attn") + 1] == "on"
    assert native0[native0.index("--ctx-size") + 1] == stage_argv[stage_argv.index("--n-ctx") + 1]
    assert native0[native0.index("--batch-size") + 1] == "2048"
    assert native0[native0.index("--ubatch-size") + 1] == "512"
    assert "--spec-type" not in native0

    # Explicit FP16 uses the same batching and cannot inherit a quantized native KV cache.
    fp16 = splice_cli.native_commands(
        argparse.Namespace(model=str(iq4), n_ctx=262144, no_tokenizer=False, tokenizer_url="",
                           meta_trace="", metacontroller="online"), recurrent=True,
    )[0]
    assert fp16[fp16.index("--cache-type-k") + 1] == fp16[fp16.index("--cache-type-v") + 1] == "f16"
    assert fp16[fp16.index("--flash-attn") + 1] == "auto"
    assert fp16[fp16.index("--batch-size") + 1] == "2048"
    assert fp16[fp16.index("--ubatch-size") + 1] == "512"

    # Managed DFlash2 arm inherits the q8_0 KV flags from plan.
    route = auto_router.Route(mode="monolith", engine="llamacpp", verify=True)
    arm_args, arm_plan = splice_cli.managed_arm(
        argparse.Namespace(
            n_ctx=245760, spec_k=0, draft_spec="", draft_model="",
            chonk_cache_mib=None, metacontroller="online",
            mc_state="", router_state="", component_profile="",
            meta_trace="", meta_max_k=None,
        ),
        route,
        doc["plan"],
        "draft-dflash2",
        str(tmp_path / "dflash2-q8_0.gguf"),
    )
    managed_argv = arm_plan["stages"][0]["argv"]
    assert managed_argv[managed_argv.index("--cache-type-k") + 1] == "q8_0"
    assert managed_argv[managed_argv.index("--cache-type-v") + 1] == "q8_0"
    assert managed_argv[managed_argv.index("--draft-spec") + 1] == "draft-dflash2"
    assert arm_args.draft_spec == "draft-dflash2"


def test_strata_q4_kv_int8_capability_probe_and_refusal(tmp_path: Path):
    pack = tmp_path / "Qwen4-35B.strata"
    pack.write_bytes(b"STRATA\x00" + b"\x00" * 64)
    prof = auto_router.profile_strata(str(pack))
    route = auto_router.Route(mode="monolith", engine="strata-q4", verify=True)

    # Linked binary advertising int8 KV precision succeeds and emits --kv-int8.
    linked_int8 = tmp_path / "ls-worker-strata-q4-int8"
    linked_int8.write_text(
        "#!/bin/sh\n"
        "echo engine=strata\n"
        "echo 'engine_bind=linked (q4lite)'\n"
        "echo 'cap=verify supported'\n"
        "echo 'cap=kv_precision supported (fp16, int8)'\n"
    )
    linked_int8.chmod(stat.S_IRWXU)
    linked, verify, precs = auto_router._probe_bin_capability_details(str(linked_int8))
    assert linked is True
    assert verify is True
    assert precs == ("fp16", "int8")

    engines_ok = {"strata-q4": {"spawnable": True, "verify": True, "kv_precisions": precs}}
    w_flags, n_flags, meta = splice_cli.resolve_kv_cache(
        prof, route, argparse.Namespace(kv_int8=True), engines=engines_ok
    )
    assert w_flags == ["--kv-int8"]
    assert n_flags == []
    assert meta == {"k": "int8", "v": "int8", "auto": False}

    # Older binary lacking cap=kv_precision int8 cleanly refuses --kv-int8 with fallback guidance.
    linked_fp16_only = tmp_path / "ls-worker-strata-q4-fp16"
    linked_fp16_only.write_text(
        "#!/bin/sh\n"
        "echo engine=strata\n"
        "echo 'engine_bind=linked (q4lite)'\n"
        "echo 'cap=verify supported'\n"
    )
    linked_fp16_only.chmod(stat.S_IRWXU)
    linked2, verify2, precs2 = auto_router._probe_bin_capability_details(str(linked_fp16_only))
    assert linked2 is True and verify2 is True and precs2 == ("fp16",)
    engines_old = {"strata-q4": {"spawnable": True, "verify": True, "kv_precisions": precs2}}
    with pytest.raises(ValueError, match="ls-worker-llamacpp"):
        splice_cli.resolve_kv_cache(
            prof, route, argparse.Namespace(kv_int8=True), engines=engines_old
        )

    # Asymmetric K/V is rejected cleanly on strata-q4.
    with pytest.raises(ValueError, match="symmetric"):
        splice_cli.resolve_kv_cache(
            prof,
            route,
            argparse.Namespace(kv_int8=False, kv="", cache_type_k="q8_0", cache_type_v="f16"),
            engines=engines_ok,
        )


def test_admission_path_separates_fp16_and_int8_kv(tmp_path: Path):
    iq4 = _write_gguf(tmp_path / "m.gguf", file_type=30)
    prof = auto_router.profile_gguf(str(iq4))
    route = auto_router.Route(mode="monolith", engine="llamacpp", verify=True)
    env = {"SPLICE_STATE_DIR": str(tmp_path / "state")}
    base = argparse.Namespace(
        model=str(iq4), metacontroller="online", meta_max_k=None, spec_k=0,
        draft="", draft_spec="", draft_model="", draft_candidate=[],
        alt_target="", hot_experts=0, n_ctx=8192, splice_only=False,
        kv_int8=False, kv="", cache_type_k="", cache_type_v="",
    )
    q8 = argparse.Namespace(**{**vars(base), "cache_type_k": "q8_0", "cache_type_v": "q8_0"})
    assert persist_state.admission_path(prof, route, base, env=env) != persist_state.admission_path(
        prof, route, q8, env=env
    )


@pytest.mark.parametrize("stderr,want", [
    ("ls-worker-llamacpp: unknown arg", ("fp16",)),
    ("ls-worker-llamacpp: required: --model --session --layers lo:hi", ("fp16", "int8")),
])
def test_llama_worker_kv_probe(tmp_path: Path, stderr, want):
    worker = tmp_path / "ls-worker-llamacpp"
    worker.write_text(f"#!/bin/sh\necho '{stderr}' >&2\nexit 1\n")
    worker.chmod(stat.S_IRWXU)
    assert auto_router._probe_llama_kv(str(worker)) == want


def test_stale_llama_worker_serves_f16_on_zero_flag_and_refuses_explicit(tmp_path: Path, capsys):
    prof = auto_router.profile_gguf(str(_write_gguf(tmp_path / "m-IQ4_XS.gguf", file_type=30)))
    route = auto_router.Route(mode="monolith", engine="llamacpp", verify=True)
    stale = {"llamacpp": {"kv_precisions": ("fp16",)}}
    worker, native, meta = splice_cli.resolve_kv_cache(prof, route, argparse.Namespace(), stale)
    assert (worker, native) == ([], [])
    assert meta == {"k": "f16", "v": "f16", "auto": False}
    assert "rebuild" in capsys.readouterr().err
    with pytest.raises(ValueError, match="rebuild"):
        splice_cli.resolve_kv_cache(prof, route, argparse.Namespace(kv_int8=True), stale)


def test_llama_kv_estimate_and_host_budget(monkeypatch):
    from layersplice import llama_kv
    monkeypatch.delenv("LS_ROOT_MAX_BYTES", raising=False)

    # 28 attn layers, GQA-4, head_dim 128: f16 row 256B, q8_0 row 136B.
    prof = argparse.Namespace(attention_layers=0, n_layers=28, n_kv=4,
                             head_dim=128, head_dim_v=128)
    n_ctx = 245760
    f16 = llama_kv.kv_total_bytes(prof, n_ctx, "f16", "f16")
    q8 = llama_kv.kv_total_bytes(prof, n_ctx, "q8_0", "q8_0")
    assert f16 == 2 * 28 * 4 * n_ctx * 256
    assert q8 == 2 * 28 * 4 * n_ctx * 136
    assert q8 < f16

    # Invalid geometry or unaligned quantized head_dim -> 0 (no estimate).
    assert llama_kv.kv_total_bytes(argparse.Namespace(), n_ctx) == 0
    assert llama_kv.kv_total_bytes(
        argparse.Namespace(n_layers=28, n_kv=4, head_dim=100, head_dim_v=100),
        n_ctx, "q8_0", "q8_0") == 0

    meminfo = ("MemTotal:       67108864 kB\n"
               "MemAvailable:   33554432 kB\n")
    # avail/2 = 16 GiB, floor_keep = min(10 GiB, 16 GiB) = 10 GiB,
    # above_floor = 32-10 = 22 GiB -> budget = min(16, 22, 8) = 8 GiB.
    assert llama_kv.host_root_limit(meminfo) == llama_kv.ROOT_SNAPSHOT_CAP
    # Small host: avail 8 GiB, total 16 GiB -> floor 4 GiB, above 4 GiB,
    # avail/2 = 4 GiB -> budget 4 GiB.
    small = ("MemTotal:       16777216 kB\n"
             "MemAvailable:    8388608 kB\n")
    assert llama_kv.host_root_limit(small) == 4 << 30
    # No MemAvailable -> fallback capped at 8 GiB.
    assert llama_kv.host_root_limit("MemTotal: 16777216 kB\n") == llama_kv.ROOT_SNAPSHOT_CAP
    # LS_ROOT_MAX_BYTES mirrors the worker override.
    monkeypatch.setenv("LS_ROOT_MAX_BYTES", "1073741824")
    assert llama_kv.host_root_limit(meminfo) == 1 << 30
    monkeypatch.setenv("LS_ROOT_MAX_BYTES", "bogus")
    assert llama_kv.host_root_limit(meminfo) == 0


def test_resolve_kv_cache_auto_int8_for_arbitrary_gguf_quants(tmp_path: Path, monkeypatch):
    """Q4_K_M (and any non-IQ4_XS GGUF) auto-enables q8_0 KV when the f16 KV
    footprint at the requested context exceeds the parked-root budget but
    q8_0 fits — the same reuse IQ4_XS gets unconditionally."""
    from layersplice import llama_kv
    monkeypatch.setattr(llama_kv, "host_root_limit", lambda *a, **k: llama_kv.ROOT_SNAPSHOT_CAP)

    # 28 layers / GQA-4 / head_dim 128 @ 240K: f16 ~13.1 GiB > 8 GiB cap,
    # q8_0 ~7.0 GiB fits.
    gguf = _write_gguf(tmp_path / "model-Q4_K_M.gguf", arch="qwen3", file_type=15,
                       layers=28, kv_heads=4, key_length=128)
    prof = auto_router.profile_gguf(str(gguf))
    assert prof.quant_name == "Q4_K_M"
    route = auto_router.Route(mode="monolith", engine="llamacpp", verify=True)
    args = argparse.Namespace(kv_int8=False, kv="", cache_type_k="", cache_type_v="",
                              n_ctx=245760)

    w_flags, n_flags, meta = splice_cli.resolve_kv_cache(prof, route, args)
    assert w_flags == ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    assert n_flags == ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on"]
    assert meta == {"k": "q8_0", "v": "q8_0", "auto": True}

    # Small context: the f16 snapshot fits the budget -> stays f16.
    _, _, meta_small = splice_cli.resolve_kv_cache(
        prof, route, argparse.Namespace(**{**vars(args), "n_ctx": 8192}))
    assert meta_small == {"k": "f16", "v": "f16", "auto": False}

    # Explicit --kv fp16 always wins over auto-detection.
    _, _, meta_fp16 = splice_cli.resolve_kv_cache(
        prof, route, argparse.Namespace(**{**vars(args), "kv": "fp16"}))
    assert meta_fp16 == {"k": "f16", "v": "f16", "auto": False}

    # Even q8_0 cannot fit the budget -> stay f16 (parked roots impossible anyway).
    big = _write_gguf(tmp_path / "model-Q8_0.gguf", arch="qwen3", file_type=7)
    prof_big = auto_router.profile_gguf(str(big))
    _, _, meta_big = splice_cli.resolve_kv_cache(prof_big, route, args)
    assert meta_big == {"k": "f16", "v": "f16", "auto": False}

    # Non-GGUF profiles never auto-detect.
    hf_like = argparse.Namespace(fmt="hf", attention_layers=0, n_layers=28,
                                n_kv=4, head_dim=128, head_dim_v=128,
                                quant_name="", path="x")
    _, _, meta_hf = splice_cli.resolve_kv_cache(hf_like, route, args)
    assert meta_hf == {"k": "f16", "v": "f16", "auto": False}


def test_resolve_kv_cache_auto_int8_stale_worker_fallback(tmp_path: Path, monkeypatch, capsys):
    from layersplice import llama_kv
    monkeypatch.setattr(llama_kv, "host_root_limit", lambda *a, **k: llama_kv.ROOT_SNAPSHOT_CAP)
    gguf = _write_gguf(tmp_path / "model-Q4_K_M.gguf", arch="qwen3", file_type=15,
                       layers=28, kv_heads=4, key_length=128)
    prof = auto_router.profile_gguf(str(gguf))
    route = auto_router.Route(mode="monolith", engine="llamacpp", verify=True)
    args = argparse.Namespace(kv_int8=False, kv="", cache_type_k="", cache_type_v="",
                              n_ctx=245760)
    stale = {"llamacpp": {"kv_precisions": ("fp16",)}}
    worker, native, meta = splice_cli.resolve_kv_cache(prof, route, args, stale)
    assert (worker, native) == ([], [])
    assert meta == {"k": "f16", "v": "f16", "auto": False}
    assert "Q4_K_M" in capsys.readouterr().err
    with pytest.raises(ValueError, match="rebuild"):
        splice_cli.resolve_kv_cache(
            prof, route, argparse.Namespace(**{**vars(args), "kv_int8": True}), stale)


def test_serve_dry_run_arbitrary_gguf_quant_wires_int8_kv_for_parked_roots(
    tmp_path: Path, monkeypatch
):
    """`splice up`/`serve` zero-flag on a Q4_K_M GGUF at 240K ctx auto-wires
    q8_0 KV on the worker and native arms when f16 cannot fit a parked root."""
    from layersplice import llama_kv
    monkeypatch.setattr(llama_kv, "host_root_limit", lambda *a, **k: llama_kv.ROOT_SNAPSHOT_CAP)

    gguf = _write_gguf(tmp_path / "Qwen3-32B-Q4_K_M.gguf", arch="qwen3", file_type=15,
                       layers=28, kv_heads=4, key_length=128)
    fake_core = tmp_path / "splice-core"
    fake_core.write_text("#!/bin/sh\nexit 0\n")
    fake_core.chmod(0o755)
    fake_llama_srv = tmp_path / "llama-server"
    fake_llama_srv.write_text("#!/bin/sh\nexit 0\n")
    fake_llama_srv.chmod(0o755)

    monkeypatch.setattr(splice_cli, "find_splice_core", lambda: str(fake_core))
    monkeypatch.setattr(splice_cli, "find_llama_server", lambda: str(fake_llama_srv))
    monkeypatch.setattr(splice_cli, "find_tokenizer", lambda: ("", ""))
    real_which = splice_cli.shutil.which
    monkeypatch.setattr(
        splice_cli.shutil,
        "which",
        lambda name, *a, **k: None if name == "llama-server" else real_which(name, *a, **k),
    )
    monkeypatch.setattr(
        auto_router,
        "probe_engines",
        lambda: {
            "llamacpp": {
                "spawnable": True,
                "kind": "bin",
                "verify": True,
                "kv_precisions": ("fp16", "int8"),
            }
        },
    )

    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = splice_cli.main([
            "serve",
            "--model", str(gguf),
            "--n-ctx", "245760",
            "--dry-run",
            "--no-persist-state",
        ])
    assert rc == 0
    doc = json.loads(buf.getvalue())
    assert doc["kv_cache"] == {"k": "q8_0", "v": "q8_0", "auto": True}

    stage_argv = doc["plan"]["stages"][0]["argv"]
    assert stage_argv[stage_argv.index("--cache-type-k") + 1] == "q8_0"
    assert stage_argv[stage_argv.index("--cache-type-v") + 1] == "q8_0"

    native0 = doc["native_candidates"][0]
    assert native0[native0.index("--cache-type-k") + 1] == "q8_0"
    assert native0[native0.index("--flash-attn") + 1] == "on"


def _hybrid_qwen4_gguf(path: Path, *, with_mask: bool = True,
                       with_interval: bool = True,
                       mask: list[bool] | None = None) -> Path:
    """Qwen4-35B Q4_K_M layout: 41 blocks, 1 NextN, interval-4 full attention
    (10 KV layers of 40 trunk layers), GQA-2, K/V width 256."""
    extra = [_gguf_kv_u32("qwen4exp.nextn_predict_layers", 1)]
    if with_interval:
        extra.append(_gguf_kv_u32("qwen4exp.full_attention_interval", 4))
    if with_mask:
        extra.append(_gguf_kv_bool_array(
            "qwen4exp.attention.recurrent_layers",
            mask if mask is not None else [True, True, True, False] * 10 + [True]))
    return _write_gguf(path, arch="qwen4exp", file_type=15, layers=41,
                       kv_heads=2, key_length=256, extra_kvs=extra)


def test_profile_gguf_attention_layers_from_recurrent_mask_and_interval(tmp_path: Path):
    masked = _hybrid_qwen4_gguf(tmp_path / "masked.gguf")
    p = auto_router.profile_gguf(str(masked))
    assert p.n_layers == 40  # 41 blocks - 1 NextN
    assert p.attention_layers == 10

    # Without the mask the architecture interval gives the same count.
    unmasked = _hybrid_qwen4_gguf(tmp_path / "unmasked.gguf", with_mask=False)
    p2 = auto_router.profile_gguf(str(unmasked))
    assert p2.n_layers == 40
    assert p2.attention_layers == 10

    # With neither key the qwen4exp engine default (interval 4) still applies.
    bare = _hybrid_qwen4_gguf(tmp_path / "bare.gguf",
                              with_mask=False, with_interval=False)
    p2b = auto_router.profile_gguf(str(bare))
    assert p2b.n_layers == 40
    assert p2b.attention_layers == 10

    # A mask that disagrees with the interval wins: 8 full trunk layers.
    odd = _hybrid_qwen4_gguf(
        tmp_path / "odd.gguf",
        mask=[False] * 8 + [True] * 32 + [False])
    p2c = auto_router.profile_gguf(str(odd))
    assert p2c.attention_layers == 8

    # Dense GGUF keeps attention_layers=0 -> estimator uses n_layers.
    dense = _write_gguf(tmp_path / "dense.gguf", arch="qwen3", file_type=15,
                        layers=28, kv_heads=4, key_length=128)
    p3 = auto_router.profile_gguf(str(dense))
    assert p3.attention_layers == 0


def test_resolve_kv_cache_hybrid_mask_sizes_snapshot_correctly(tmp_path: Path, monkeypatch):
    """41-block/1-NextN Q4_K_M reproducer: 10 KV layers, not 40. f16 @122880
    fits an 8 GiB budget; q8_0 @245760 fits a 4 GiB budget where f16 does not."""
    from layersplice import llama_kv
    gguf = _hybrid_qwen4_gguf(tmp_path / "Qwen4-35B-Q4_K_M.gguf")
    prof = auto_router.profile_gguf(str(gguf))
    route = auto_router.Route(mode="monolith", engine="llamacpp", verify=True)

    monkeypatch.setattr(llama_kv, "host_root_limit", lambda *a, **k: 8 << 30)
    _, _, meta_122k = splice_cli.resolve_kv_cache(
        prof, route, argparse.Namespace(kv_int8=False, kv="", cache_type_k="",
                                        cache_type_v="", n_ctx=122880))
    assert meta_122k == {"k": "f16", "v": "f16", "auto": False}

    monkeypatch.setattr(llama_kv, "host_root_limit", lambda *a, **k: 4 << 30)
    w_flags, n_flags, meta_245k = splice_cli.resolve_kv_cache(
        prof, route, argparse.Namespace(kv_int8=False, kv="", cache_type_k="",
                                        cache_type_v="", n_ctx=245760))
    assert w_flags == ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    assert n_flags == ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--flash-attn", "on"]
    assert meta_245k == {"k": "q8_0", "v": "q8_0", "auto": True}



def test_strata_kv_pool_math_mirrors_worker(tmp_path: Path):
    """Byte-exact mirror of ls_q4_kv_pool_bytes on the real .strata profile:
    10 QSA is_full layers x 2 KV heads x head_dim 256 (pinned SDK
    q4_manifest.hpp / native test_q4_prefix.cpp), fp16 cell 2048 B,
    int8 cell 1056 B."""
    from layersplice import llama_kv
    pack = tmp_path / "Qwen4-35B.strata"
    pack.write_bytes(b"STRATA\x00" + b"\x00" * 64)
    prof = auto_router.profile_strata(str(pack))
    assert (prof.kv_layers, prof.n_kv, prof.kv_head_dim) == (10, 2, 256)

    assert llama_kv.strata_per_cell_bytes(2, 256, "fp16") == 2048
    assert llama_kv.strata_per_cell_bytes(2, 256, "int8") == 1056
    assert llama_kv.strata_per_cell_bytes(2, 100, "int8") == 0   # hd % 64
    assert llama_kv.strata_per_cell_bytes(2, 256, "bogus") == 0

    # Native constants (test_q4_prefix.cpp): 10 QSA x 2 x 256 @ 262144.
    assert llama_kv.strata_kv_pool_bytes(prof, 262144, "fp16") == 5368709120
    assert llama_kv.strata_kv_pool_bytes(prof, 262144, "int8") == 2768240640

    # 16-attention-layer geometry at 245760: int8*64 == fp16*33 (~1.94x).
    p16 = argparse.Namespace(fmt="strata", kv_layers=16, n_kv=2, kv_head_dim=256,
                             attention_layers=0, n_layers=0, head_dim=0)
    f16_240k = llama_kv.strata_kv_pool_bytes(p16, 245760, "fp16")
    i8_240k = llama_kv.strata_kv_pool_bytes(p16, 245760, "int8")
    assert i8_240k * 64 == f16_240k * 33

    # 4-token page rounding: n_ctx+1 costs a whole extra page per layer.
    assert llama_kv.strata_kv_pool_bytes(prof, 262145, "fp16") == 10 * (262144 + 4) * 2048
    # Incomplete geometry -> 0 (no estimate).
    assert llama_kv.strata_kv_pool_bytes(argparse.Namespace(), 262144, "fp16") == 0


def test_resolve_kv_cache_auto_int8_for_strata_packs(tmp_path: Path, monkeypatch, capsys):
    """Deliberate launcher policy (STRATA_INT8_AUTO_POOL_BYTES, 2 GiB):
    zero-flag .strata prefers --kv-int8 once the fp16 KV pool reaches
    2 GiB; explicit flags always win; the heuristic does not model
    worker admission."""
    pack = tmp_path / "Qwen4-35B.strata"
    pack.write_bytes(b"STRATA\x00" + b"\x00" * 64)
    prof = auto_router.profile_strata(str(pack))
    route = auto_router.Route(mode="monolith", engine="strata-q4", verify=True)
    args = argparse.Namespace(kv_int8=False, kv="", cache_type_k="", cache_type_v="",
                              n_ctx=245760)

    w_flags, n_flags, meta = splice_cli.resolve_kv_cache(prof, route, args)
    assert w_flags == ["--kv-int8"]
    assert n_flags == []
    assert meta == {"k": "int8", "v": "int8", "auto": True}
    assert "expert headroom" in capsys.readouterr().err

    # Default .strata context (262144, fp16 pool 5.0 GiB) fires with no --n-ctx.
    _, _, meta_default = splice_cli.resolve_kv_cache(
        prof, route, argparse.Namespace(kv_int8=False, kv="", cache_type_k="",
                                        cache_type_v="", n_ctx=0))
    assert meta_default["k"] == "int8" and meta_default["auto"] is True

    # Small context: fp16 pool 160 MiB < 2 GiB -> stays fp16.
    _, _, meta_small = splice_cli.resolve_kv_cache(
        prof, route, argparse.Namespace(**{**vars(args), "n_ctx": 8192}))
    assert meta_small == {"k": "fp16", "v": "fp16", "auto": False}

    # Explicit --kv fp16 always wins over the policy.
    _, _, meta_fp16 = splice_cli.resolve_kv_cache(
        prof, route, argparse.Namespace(**{**vars(args), "kv": "fp16"}))
    assert meta_fp16 == {"k": "fp16", "v": "fp16", "auto": False}

    # Explicit --kv-int8 works even below the auto floor.
    w_small, _, meta_i8 = splice_cli.resolve_kv_cache(
        prof, route, argparse.Namespace(kv_int8=True, kv="", cache_type_k="",
                                        cache_type_v="", n_ctx=8192))
    assert w_small == ["--kv-int8"] and meta_i8 == {"k": "int8", "v": "int8", "auto": False}


def test_resolve_kv_cache_auto_int8_strata_stale_worker_falls_back(
    tmp_path: Path, monkeypatch, capsys
):
    """An ls-worker-strata-q4 that does not advertise int8 keeps serving fp16
    on auto-detect (warning), while an explicit --kv-int8 still refuses."""
    pack = tmp_path / "Qwen4-35B.strata"
    pack.write_bytes(b"STRATA\x00" + b"\x00" * 64)
    prof = auto_router.profile_strata(str(pack))
    route = auto_router.Route(mode="monolith", engine="strata-q4", verify=True)
    stale = {"strata-q4": {"spawnable": True, "verify": True,
                           "kv_precisions": ("fp16",)}}
    args = argparse.Namespace(kv_int8=False, kv="", cache_type_k="", cache_type_v="",
                              n_ctx=245760)

    worker, native, meta = splice_cli.resolve_kv_cache(prof, route, args, stale)
    assert (worker, native) == ([], [])
    assert meta == {"k": "fp16", "v": "fp16", "auto": False}
    assert "predates int8 KV" in capsys.readouterr().err

    with pytest.raises(ValueError, match="does not advertise int8"):
        splice_cli.resolve_kv_cache(
            prof, route, argparse.Namespace(**{**vars(args), "kv_int8": True}), stale)


def _dry_run(tmp_path, monkeypatch, *argv, free_gib=24, file_type=30, candidates=(), vram=24 << 30,
             unified=None):
    """`splice-door serve` with a 24 GiB card, `free_gib` of it unused, and no --n-ctx unless argv has one.
    `vram` is what the layer budget is told the card has left."""
    model = _write_gguf(tmp_path / "model.gguf", file_type=file_type,
                        extra_kvs=[_gguf_kv_u32("qwen4exp.context_length", 262144)])
    tool = tmp_path / "tool"
    tool.write_text("#!/bin/sh\nexit 0\n")
    tool.chmod(0o755)
    monkeypatch.setattr(splice_cli, "find_splice_core", lambda: str(tool))
    monkeypatch.setattr(splice_cli, "find_llama_server", lambda: str(tool))
    monkeypatch.setenv("PATH", str(tmp_path))  # the planner also asks PATH for a second llama-server
    monkeypatch.setattr(splice_cli, "find_tokenizer", lambda: ("", ""))
    monkeypatch.setattr(splice_cli, "collect_draft_candidates", lambda *a: list(candidates))
    real_which = splice_cli.shutil.which
    monkeypatch.setattr(
        splice_cli.shutil,
        "which",
        lambda name, *a, **k: None if name == "llama-server" else real_which(name, *a, **k),
    )
    monkeypatch.setattr(auto_router, "probe_engines", lambda: {"llamacpp": {
        "spawnable": True, "kind": "bin", "verify": True, "kv_precisions": ("fp16", "int8")}})
    monkeypatch.setattr(splice_cli.gpu_budget, "probe_vram_bytes", lambda: free_gib and vram)
    monkeypatch.setattr(splice_cli.gpu_budget, "probe_free_vram_bytes", lambda: free_gib and free_gib << 30)
    monkeypatch.setattr(splice_cli.gpu_budget, "probe_unified_memory", lambda: unified)
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert splice_cli.main(["serve", "--model", str(model), "--dry-run", "--no-persist-state", *argv]) == 0
    doc = json.loads(buf.getvalue())
    argv = doc["plan"]["stages"][0]["argv"]
    context = int(argv[argv.index("--n-ctx") + 1])
    # The prompt channel and the llama-server reference must be sized with the worker.
    assert doc["plan"]["channels"][0]["shape"] == [1, context]
    for plain in doc["native_candidates"][:1]:
        assert plain[plain.index("--ctx-size") + 1] == str(context)
    return context, doc


def test_zero_flag_iq4_xs_serves_a_240k_context(tmp_path, monkeypatch, capsys):
    context, doc = _dry_run(tmp_path, monkeypatch)
    assert context == 262144 and doc["native_candidates"]
    assert doc["kv_cache"] == {"k": "q8_0", "v": "q8_0", "auto": True}
    argv = doc["plan"]["stages"][0]["argv"]
    assert int(argv[argv.index("--n-gpu-layers") + 1]) >= 40, "a longer context must not push layers off the card"
    said = "context 262144 (2.7 GiB of q8_0 KV) fits 24.0 GiB of free VRAM; --n-ctx overrides"
    assert said in capsys.readouterr().err


@pytest.mark.parametrize("argv", [(), ("--n-ctx", "262144")])
def test_iq4_xs_serves_no_unchecked_native_speculation(tmp_path, monkeypatch, argv):
    """RTX 3090 retest, 2026-12-23: ngram-simple passed the 128-token trial and was served, then matched plain
    llama-server on 6 of 9 requests at 240K tokens. Plain is the only native arm a recurrent model gets."""
    draft = str(tmp_path / "dflash2.gguf")
    for candidates in ((), [("draft-dflash2", draft)]):
        doc = _dry_run(tmp_path, monkeypatch, *argv, candidates=candidates)[1]
        assert len(doc["native_candidates"]) == 1
        assert "--spec-type" not in doc["native_candidates"][0]
        assert doc["fixed_native"] == doc["native_candidates"][0]
        # Discovery is still visible for an explicit trial.
        assert doc["draft_candidates"] == [{"method": m, "path": p} for m, p in candidates]


def test_native_speculation_recorded_before_the_upgrade_is_not_served_again(tmp_path, monkeypatch, capsys):
    """The Conductor replays its last decision. An upgraded RTX 3090 can still hold one for ngram-simple."""
    commands = _dry_run(tmp_path, monkeypatch, "--n-ctx", "262144")[1]["native_candidates"]
    old = [*commands[0], "--spec-type", "ngram-simple"]
    timed = {"us_per_token": 13711, "holdout_us": 1133696, "ids": list(range(128)),
             "samples": [{"tokens": 16, "text": "same", "elapsed_us": 13711 * 16}]}
    record = tmp_path / "record.json"
    state = {"power": None, "thermal": None}
    admission.save(record, {"choice": "native", "native_cmd": old, "native": timed, "winner": timed},
                   signature="card", state=state, files={})
    assert admission.load(record, signature="card", files={})[0]["native_cmd"] == old
    probed = []
    monkeypatch.setattr(splice_cli, "probe_native", lambda core, cmd, timeout: probed.append(cmd) or timed)
    monkeypatch.setattr(splice_cli, "live_signature", lambda: "card")
    monkeypatch.setattr(admission, "run_state", lambda path: state)
    launch = Mock(core="core", args=argparse.Namespace(ready_wait=10), draft_candidates=[])
    launch.probe_door.return_value = None
    decision = splice_cli.conduct(launch, commands, record, {})
    assert decision["native_cmd"] == commands[0] and probed == commands
    assert "its native reference is no longer offered" in capsys.readouterr().err


def test_a_drafter_takes_no_layers_from_a_native_arm_that_loads_none(tmp_path, monkeypatch):
    """The same retest: 0.4 GB of drafter put full offload 169 MiB over the budget and moved two layers to the CPU."""
    draft = tmp_path / "dflash2.gguf"
    draft.write_bytes(b"\0" * 1024)
    seen = []
    real = splice_cli.gpu_budget.layers_for
    monkeypatch.setattr(splice_cli.gpu_budget, "file_size", lambda path: 431_124_512 if path else 0)
    monkeypatch.setattr(splice_cli.gpu_budget, "layers_for",
                        lambda p, **kw: seen.append(kw["draft_bytes"]) or real(p, **kw))
    doc = _dry_run(tmp_path, monkeypatch, "--n-ctx", "262144", candidates=[("draft-dflash2", str(draft))])[1]
    plain, = doc["native_candidates"]
    assert int(plain[plain.index("--n-gpu-layers") + 1]) >= 99
    assert seen[0] == 0


@pytest.mark.parametrize("vram, on_card", [(24 << 30, True), (600 << 20, False), (0, False)])
def test_a_full_card_gets_no_layers_not_all_of_them(tmp_path, monkeypatch, vram, on_card):
    """0 bytes left is a known answer. Read as "no figure", it planned all 99 layers on a card with no room."""
    doc = _dry_run(tmp_path, monkeypatch, "--n-ctx", "245760", vram=vram)[1]
    for argv in (doc["plan"]["stages"][0]["argv"], doc["native_candidates"][0]):
        assert (int(argv[argv.index("--n-gpu-layers") + 1]) > 0) == on_card


# This architecture keeps KV on 10 of its 40 layers. At 262,144 tokens that is 2.7 GiB in q8_0 and 5.0 GiB in f16,
# plus 2 GiB of headroom.
def test_zero_flag_context_follows_what_is_free_not_what_the_card_has(tmp_path, monkeypatch):
    assert _dry_run(tmp_path, monkeypatch, free_gib=4)[0] == 131072
    assert _dry_run(tmp_path, monkeypatch, free_gib=2)[0] == 8192


def test_zero_flag_context_counts_the_kv_precision_actually_served(tmp_path, monkeypatch):
    assert _dry_run(tmp_path, monkeypatch, free_gib=5)[0] == 262144
    assert _dry_run(tmp_path, monkeypatch, "--kv", "fp16", free_gib=5)[0] == 131072


@pytest.mark.parametrize("why,argv,options", [
    ("the user chose", ["--n-ctx", "4096"], {}),
    ("not IQ4_XS", [], {"file_type": 15}),
    ("no VRAM figure", [], {"free_gib": None}),
    ("a drafter's KV is not in the budget", [], {"candidates": [("draft-dflash2", "/nowhere/d.gguf")]}),
])
def test_zero_flag_context_is_left_alone_when(tmp_path, monkeypatch, why, argv, options):
    assert _dry_run(tmp_path, monkeypatch, *argv, **options)[0] == (4096 if argv else 8192), why


def test_zero_flag_context_is_left_alone_with_an_in_worker_drafter(tmp_path, monkeypatch):
    draft = _write_gguf(tmp_path / "head.gguf")
    assert _dry_run(tmp_path, monkeypatch, "--draft-spec", "draft-dflash2", "--draft-model", str(draft))[0] == 8192


def test_zero_flag_iq4_xs_serves_a_long_context_from_unified_memory(tmp_path, monkeypatch, capsys):
    """Apple Silicon Linux has no VRAM figure; the model used to stay at 8192 tokens."""
    monkeypatch.delenv("LS_ROOT_MAX_BYTES", raising=False)
    meminfo = f"MemTotal: {32 << 20} kB\nMemAvailable: {24 << 20} kB\n"
    context, doc = _dry_run(tmp_path, monkeypatch, free_gib=None, unified=meminfo)
    assert context == 262144
    assert doc["kv_cache"] == {"k": "q8_0", "v": "q8_0", "auto": True}
    assert "fits unified memory with room to park it" in capsys.readouterr().err
    assert _dry_run(tmp_path, monkeypatch, "--n-ctx", "4096", free_gib=None, unified=meminfo)[0] == 4096


def test_zero_flag_context_takes_the_240k_step(tmp_path, monkeypatch):
    # 2.56 GiB of q8_0 KV at 245,760 tokens and 2.73 at 262,144, plus 2 GiB of headroom.
    monkeypatch.setattr(splice_cli.gpu_budget, "HEADROOM_BYTES", (2 << 30) + (440 << 20))
    assert _dry_run(tmp_path, monkeypatch, free_gib=5)[0] == 245760
