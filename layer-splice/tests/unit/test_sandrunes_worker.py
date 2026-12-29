import os

import pytest

from layersplice import auto_router


@pytest.mark.parametrize("abi, spawnable", [("1", True), ("2", False), ("", False)])
def test_sandrunes_requires_native_worker_abi(abi, spawnable, monkeypatch, tmp_path):
    worker = tmp_path / "ls-worker-sandrune"
    worker.write_text(f'#!/bin/sh\n[ "$1" = --sandrunes-abi ] || exit 1\nprintf "{abi}\\n"\n')
    worker.chmod(0o700)
    monkeypatch.setenv("LS_SANDRUNE_BIN", os.fspath(worker))
    worker_report = auto_router.probe_engines()["sandrune"]
    assert worker_report["spawnable"]  # Legacy workers still speak LSP1.
    assert worker_report["sandrunes_abi"] is spawnable


@pytest.mark.parametrize(("root", "abi_ok"), [(32 * 1024, True), (240 * 1024, True), (32 * 1024, False)])
def test_long_prefix_plan_uses_native_worker_and_preserves_context(root, abi_ok, monkeypatch, capsys, tmp_path):
    import json

    from layersplice import splice_cli

    # Context includes room for the suffix and generated tokens after the parked root.
    ctx = root + 1024
    model = tmp_path / "model.gguf"
    profile = auto_router.ModelProfile(str(model), "gguf", arch="llama", n_layers=8, hidden=64, vocab=256)
    monkeypatch.setattr(splice_cli, "find_splice_core", lambda: "splice-core")
    monkeypatch.setattr(auto_router, "profile_model", lambda _: profile)
    monkeypatch.setattr(auto_router, "discover_draft", lambda *_: "")
    monkeypatch.setattr(auto_router, "probe_engines", lambda: {
        "llamacpp": {"spawnable": True, "verify": True},
        "sandrune": {"spawnable": True, "verify": abi_ok, "sandrunes_abi": abi_ok},
    })
    monkeypatch.setattr(splice_cli.gpu_budget, "probe_vram_bytes", lambda: None)
    monkeypatch.delenv("LS_SANDRUNE_BIN", raising=False)
    status = splice_cli.main(["serve", "--model", str(model), "--gguf-backend", "sandrune",
                              "--require-sandrunes-abi", "--n-ctx", str(ctx), "--no-tokenizer", "--dry-run"])
    if not abi_ok:
        output = capsys.readouterr()
        assert status == 2 and "ABI 1" in output.err and not output.out
        return
    assert status == 0
    report = json.loads(capsys.readouterr().out)
    stage, = report["plan"]["stages"]
    assert stage["engine"] == "sandrune"
    assert stage["argv"][stage["argv"].index("--n-ctx") + 1] == str(ctx)
    assert report["door"][report["door"].index("--n-ctx") + 1] == str(ctx)
    assert report["plan"]["channels"][0]["shape"] == [1, ctx]
    assert report["native_candidates"] == []
