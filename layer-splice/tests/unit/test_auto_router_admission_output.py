"""The router must not publish launch artifacts for a refused route."""
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from layersplice import auto_router as ar


@pytest.fixture
def offline_router(monkeypatch):
    def profile(path):
        return ar.ModelProfile(path, "gguf", arch="qwen3", model_type="qwen3",
                               n_layers=8, hidden=128, vocab=256)

    caps = {"cut_points": dict.fromkeys(("embed", "layer_range", "lm_head",
                                        "draft_verify"), "supported")}
    engines = {"llamacpp": {"spawnable": True, "verify": True}}
    manifests = {"llamacpp": caps}
    monkeypatch.setattr(ar, "profile_model", profile)
    monkeypatch.setattr(ar, "probe_engines", lambda: engines)
    monkeypatch.setattr(ar, "discover_draft", lambda _profile, _roots, draft: draft)
    monkeypatch.setattr(ar, "manifests", lambda _root, _engines: manifests)
    worker = Mock(return_value=(["mock-worker", "--n-ctx", "0", "--n-gpu-layers", "99"], {}))
    monkeypatch.setattr(ar.adapters, "foreign_cmd", worker)
    return engines, manifests, worker


def test_no_spawnable_engine_is_not_a_success(tmp_path, capsys, offline_router):
    engines, _, worker = offline_router
    engines.clear()
    plan = tmp_path / "plan.json"
    receipt = tmp_path / "receipt.json"

    result = ar.main(["--model", "target.gguf", "--emit-plan", str(plan),
                      "--emit-receipt", str(receipt)])

    stdout = capsys.readouterr().out
    assert result == 1
    assert "no spawnable engines" in stdout
    assert "serve:" not in stdout and "plan:" not in stdout
    assert not plan.exists()
    payload = json.loads(receipt.read_text())
    assert payload["plan"] is None
    assert payload["route"]["manifest_ok"] is False
    assert not payload["route"]["serve"]
    worker.assert_not_called()


@pytest.mark.parametrize("rejected", ["target", "draft"])
@pytest.mark.parametrize("json_output", [False, True], ids=["text", "json"])
def test_rejected_manifest_cannot_publish_or_overwrite_plan(
    tmp_path, capsys, offline_router, rejected, json_output,
):
    engines, manifests, worker = offline_router
    plan = tmp_path / "plan.json"
    plan.write_text("previous admitted plan\n")
    receipt = tmp_path / "receipt.json"
    argv = ["--model", "target.gguf", "--emit-plan", str(plan),
            "--emit-receipt", str(receipt)]
    if json_output:
        argv.append("--json")
    if rejected == "target":
        manifests["llamacpp"]["cut_points"]["lm_head"] = "absent"
        refused_engine = "llamacpp"
    else:
        engines["llamacpp-cpu"] = {"spawnable": True, "verify": True}
        argv += ["--draft", "draft.gguf", "--spec-k", "2"]
        # Target passes validation, but the draft sidecar has no manifest.
        refused_engine = "llamacpp-cpu"

    assert ar.main(argv) == 1

    stdout = capsys.readouterr().out
    payload = json.loads(receipt.read_text())
    if json_output:
        assert payload == json.loads(stdout)
    else:
        assert "manifest check FAILED:" in stdout and refused_engine in stdout
        assert "serve:" not in stdout and "plan:" not in stdout
    assert payload["plan"] is None
    assert not payload["route"]["serve"]
    assert not payload["route"]["manifest_ok"]
    assert refused_engine in payload["route"]["manifest_error"]
    assert plan.read_text() == "previous admitted plan\n"
    worker.assert_not_called()


def test_admitted_route_still_writes_plan_and_prints_command(tmp_path, capsys, offline_router):
    _, _, worker = offline_router
    plan = tmp_path / "plan.json"
    receipt = tmp_path / "receipt.json"

    assert ar.main(["--model", "target.gguf", "--session", "admitted",
                    "--emit-plan", str(plan), "--emit-receipt", str(receipt)]) == 0

    stdout = capsys.readouterr().out
    assert "serve:  splice-core serve --session admitted --in drv2a --out b2drv" in stdout
    assert str(plan) in stdout
    payload = json.loads(receipt.read_text())
    assert payload["route"]["manifest_ok"]
    assert payload["route"]["serve"]["in"] == "drv2a"
    assert payload["plan"] == json.loads(plan.read_text())
    assert payload["plan"]["stages"][0]["engine"] == "llamacpp"
    worker.assert_called_once()
