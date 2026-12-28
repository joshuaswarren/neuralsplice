"""Tier-2 placement with a tiny local stand-in, no downloads or Apple runtime."""

import hashlib
import json
from dataclasses import replace
from importlib import metadata

import pytest

from hccomposer import cli, coreai
from hccomposer.hardware import Accelerator, HostInventory
from hccomposer.planner import Request

GPU = Accelerator("gpu", "apple", "Apple M4 Pro", "metal", unified_memory=True)
ANE = Accelerator("npu", "apple", "Apple Neural Engine", "coreml", unified_memory=True)
MAC = HostInventory("mac", "darwin", "26.0", "arm64", "Apple M4 Pro", 12, 48 << 30, (GPU, ANE), (), "now")
BACKEND = coreai.Backend("/bin/litert-lm", "/models/gemma.litertlm")
GB = 10**9


@pytest.fixture
def pack(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    directory = tmp_path / "models--KamilPyc--gemma-4-E4B-it-coreai/snapshots/revision"
    directory.mkdir(parents=True)
    path = directory / coreai.FILENAME
    path.write_bytes(b"test pack")
    monkeypatch.setattr(coreai, "SHA256", hashlib.sha256(b"test pack").hexdigest())
    monkeypatch.setattr(coreai.platform, "mac_ver", lambda: ("27.0", (), "arm64"))
    monkeypatch.setattr(coreai.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(coreai.metadata, "version", lambda name: "2.6.0.dev20261225")
    return path


def test_discovers_one_verified_pack_from_cache_or_path(pack):
    expected = coreai.Backend("/bin/litert-lm", str(pack))
    assert coreai.discover(MAC) == coreai.discover(MAC, pack.parent) == coreai.discover(MAC, pack) == expected
    pack.write_bytes(b"a different build without the assistant")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        coreai.discover(MAC)
    with pytest.raises(ValueError, match="not found"):
        coreai.discover(MAC, pack.with_suffix(".missing"))


@pytest.mark.parametrize("host", [replace(MAC, os="linux"), replace(MAC, machine="x86_64"),
                                  replace(MAC, accelerators=(GPU,))])
def test_apple_gpu_or_generic_ane_alone_is_not_coreai(host):
    with pytest.raises(ValueError, match="Apple silicon"):
        coreai.discover(host)


def test_requires_product_version_runtime_and_sdk(pack, monkeypatch):
    def missing(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(coreai.metadata, "version", missing)
    with pytest.raises(ValueError, match="apple-coreai"):
        coreai.discover(MAC, pack)
    monkeypatch.setattr(coreai.shutil, "which", lambda name: None)
    with pytest.raises(ValueError, match="litert-lm"):
        coreai.discover(MAC, pack)
    monkeypatch.setattr(coreai.platform, "mac_ver", lambda: ("26.9", (), "arm64"))
    with pytest.raises(ValueError, match="macOS 27"):
        coreai.discover(MAC, pack)


def test_gpu_reserve_wins_and_combined_ane_footprint_charged_once():
    assert coreai.budget(BACKEND, 23 * GB, 20 * GB) == coreai.Budget(23 * GB, 20 * GB, 3 * GB, 0)
    short = coreai.budget(BACKEND, 23 * GB - 1, 20 * GB)
    assert short.ane_bytes == 0 and short.remaining_bytes == 3 * GB - 1
    assert coreai.budget(None, 48 * GB, 20 * GB).remaining_bytes == 28 * GB
    with pytest.raises(ValueError, match="exceeds"):
        coreai.budget(BACKEND, 20 * GB - 1, 20 * GB)


@pytest.mark.parametrize("bad", [-1, True, 1.5])
def test_refuse_invalid_bytes(bad):
    with pytest.raises(ValueError, match="nonnegative"):
        coreai.budget(BACKEND, bad)
    with pytest.raises(ValueError, match="nonnegative"):
        coreai.budget(BACKEND, 48 * GB, bad)


@pytest.mark.parametrize("vision", [True, False])
def test_e4b_routes_text_to_ane_and_only_images_to_gpu(vision):
    memory = coreai.budget(BACKEND, 48 * GB, 2 * GB)
    plan = coreai.route(BACKEND, memory, Request(7936, 256), gpu_available=True, vision=vision)
    assert plan.model == coreai.MODEL and plan.decoder == "ane"
    assert plan.vision_encoder == ("gpu" if vision else None)
    assert plan.litert_argv == (BACKEND.runtime, "run", BACKEND.pack, "--backend=npu", "--vision-backend=gpu",
                                "--speculative-decoding=on", "--max-num-tokens=8192")


@pytest.mark.parametrize("model", ["primary-35B", "primary-12B", "other/gemma-4-E4B-it-coreai"])
def test_explicit_primary_never_downgrades_or_borrows_drafter(model):
    memory = coreai.budget(BACKEND, 48 * GB, 22 * GB)
    plan = coreai.route(BACKEND, memory, Request(128, 128), gpu_available=True, model=model)
    assert (plan.model, plan.decoder, plan.litert_argv) == (model, "gpu", ())
    assert memory.ane_bytes == 3 * GB and memory.remaining_bytes == 23 * GB


@pytest.mark.parametrize(("backend", "free", "prompt"), [
    (None, 48 * GB, 100), (BACKEND, None, 100), (BACKEND, 3 * GB - 1, 100), (BACKEND, 48 * GB, 7937),
])
def test_only_auto_falls_back(backend, free, prompt):
    memory = coreai.budget(backend, free)
    request = Request(prompt, 256)
    fallback = coreai.route(backend, memory, request, gpu_available=True)
    assert fallback.decoder == "gpu" and not fallback.litert_argv
    with pytest.raises(ValueError, match="no eligible route"):
        coreai.route(backend, memory, request, gpu_available=True, model=coreai.MODEL)
    with pytest.raises(ValueError, match="no eligible route"):
        coreai.route(backend, memory, request, gpu_available=False)


def test_no_silent_vision_or_reserve_downgrade():
    request = Request(100, 256)
    with pytest.raises(ValueError, match="GPU required"):
        coreai.route(BACKEND, coreai.budget(BACKEND, 48 * GB), request, gpu_available=False, vision=True)
    with pytest.raises(ValueError, match="cannot verify"):
        coreai.route(BACKEND, coreai.budget(BACKEND, None, GB), request, gpu_available=True)


def test_cli_reports_advisory_placement_not_a_measured_engine(pack, monkeypatch, capsys):
    monkeypatch.setattr(cli, "probe_host", lambda: MAC)
    monkeypatch.setattr(cli.hardware, "free_model_memory", lambda: 25 * GB)
    assert cli.main(["coreai-plan", "--gpu-reserve-bytes", str(22 * GB)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["backend"]["pack"] == str(pack)
    assert report["budget"]["remaining_bytes"] == 0
    assert report["route"]["decoder"] == "ane"
    profile = report["profile"]
    assert profile["tier"] == 2 and profile["co_packed"] and "q4_0" in profile["drafter"]
    assert profile["upstream_m4_pro"] == {"decode_tok_s": 35, "prefill_tok_s": 1530}
    pack.unlink()
    assert cli.main(["coreai-plan", "--model", coreai.MODEL]) == 1
    report = json.loads(capsys.readouterr().out)
    assert "not found" in report["unavailable"] and "route" not in report
