import json
from datetime import UTC, datetime
from pathlib import Path
from subprocess import CompletedProcess
from urllib.error import HTTPError

import pytest

from hccomposer import cli, discovery, onboard

URL = "http://127.0.0.1:8080"
L0 = {
    "oecp_version": "1.0",
    "engine": {"name": "sandrune", "version": "0.10.3", "build_id": "0344df2"},
    "supported_levels": [0],
    "transports": {"uds_bin": {"supported": False, "version": 1}, "bulk_state": []},
    "models": [{"model_id": "local", "features": {"layer_span": "c_api"}}],
}


@pytest.mark.parametrize("native, legacy, expected", [
    ("/.well-known/oecp", False, "sandrune"),
    ("/v1/oecp/capabilities", False, "sandrune"),
    (None, True, "sandrune"),
    (None, False, "llamacpp"),
])
def test_discovery_distinguishes_main_legacy_and_stock(native, legacy, expected):
    # Both SandRunes revisions use the stock /v1/models ownership marker.
    props = {"default_generation_settings": {}}
    if legacy:
        props["sandrune_multipliers"] = {}
    responses = {"/v1/models": {"data": [{"id": "local", "owned_by": "llamacpp"}]}, "/props": props}
    if native:
        responses[native] = L0

    def get(url, _timeout):
        if (path := url.removeprefix(URL)) in responses:
            return responses[path]
        raise HTTPError(url, 404, "not found", {}, None)

    engine = discovery.probe_endpoint(URL, get=get, clock=lambda: 0, now=lambda: datetime.now(UTC))
    assert engine.family == expected
    if native:
        assert engine.capabilities["oecp"]["engine"] == L0["engine"]
        assert engine.capabilities["oecp"]["transports"]["uds_bin"]["supported"] is False
    else:
        assert not (engine.capabilities or {}).get("oecp")


def test_up_model_passes_sandrunes_and_long_context_to_supervisor(tmp_path, monkeypatch):
    weights = tmp_path / "model.gguf"
    weights.touch()
    monkeypatch.setattr(cli.shutil, "which", lambda name: name)
    monkeypatch.setattr(cli, "_native_dflash2_running", lambda _path: None)
    monkeypatch.setattr(cli, "_draft_args", lambda *_args: [])
    commands = []
    monkeypatch.setattr(cli, "_launch_door", lambda cmd: commands.append(cmd) or 0)
    assert cli.main(["up", "--gguf-backend", "sandrune", str(weights), "--n-ctx", "245760", "--dry-run"]) == 0
    assert commands[0][:4] == ["splice-door", "serve", "--model", str(weights)]
    assert commands[0][commands[0].index("--gguf-backend") + 1] == "sandrune"
    assert commands[0][commands[0].index("--n-ctx") + 1] == "245760"


def test_installed_from_sandrunes_layout_not_generic_llama_server(tmp_path, monkeypatch):
    root = tmp_path / "SandRunes"
    bin_dir = root / "build" / "bin"
    bin_dir.mkdir(parents=True)
    server = bin_dir / "llama-server"
    server.write_text("")
    server.chmod(0o700)
    (bin_dir / "libllama-server-impl.so").touch()
    def stock_only(name):
        return str(server) if name == "llama-server" else None

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert "sandrune" not in onboard.detect_installed(which=stock_only, env={}, build_dirs=[])
    assert "sandrune" in onboard.detect_installed(which=stock_only, env={"SANDRUNES_ROOT": str(root)}, build_dirs=[])


def test_windows_release_bin_dir_requires_a_launcher(tmp_path, monkeypatch):
    monkeypatch.setattr(onboard.sys, "platform", "win32")
    env = {"SANDRUNES_BIN_DIR": str(tmp_path), "SANDRUNES_ROOT": str(tmp_path)}
    (tmp_path / "llama-server.txt").touch()
    assert onboard.detect_installed(lambda _: None, env, []) == ()
    (tmp_path / "sandrunes.exe").touch()
    assert onboard.detect_installed(lambda _: None, env, []) == ("sandrune",)


@pytest.mark.parametrize("oecp", [{}, {**L0, "supported_levels": [False]}, {**L0, "supported_levels": [1]},
                                  {**L0, "oecp_version": "0.9"}, {**L0, "engine": {"name": "llamacpp"}}])
def test_server_without_valid_l0_remains_http(monkeypatch, oecp):
    route = {"engines": {"legacy": {"family": "sandrune", "model": "local", "url": URL,
                                    "capabilities": {"oecp": oecp}}}}
    monkeypatch.setattr(cli.discovery, "_get_json", lambda *_: pytest.fail("legacy engine entered native discovery"))
    model, why, *_ = cli._managed_model(route, "127.0.0.1")
    assert model is None and "slot save/restore" in why


def test_discovered_main_uses_its_worker_and_its_tokenizer(tmp_path, monkeypatch):
    weights = tmp_path / "model.gguf"
    weights.touch()
    route = {"engines": {"main": {"family": "sandrune", "model": "local", "url": URL,
                                  "capabilities": {"oecp": L0}}}}
    monkeypatch.setattr(cli.discovery, "_get_json", lambda *_: {"model_path": str(weights)})
    monkeypatch.setattr(cli.shutil, "which", lambda name: name)
    monkeypatch.setattr(cli.hardware, "free_model_memory", lambda: 1_000_000)
    calls = []
    monkeypatch.setattr(cli.subprocess, "run", lambda argv, **_: calls.append(argv) or CompletedProcess(argv, 0))
    model, why, uncovered, engine_args = cli._managed_model(route, "127.0.0.1", n_ctx=246784)
    assert (model, why, uncovered) == (weights, "", [])
    assert engine_args == ["--gguf-backend", "sandrune", "--require-sandrunes-abi", "--tokenizer-url", URL,
                           "--n-ctx", "246784"]
    assert calls == [["splice-door", "serve", "--model", str(weights), *engine_args, "--dry-run"]]


def test_bare_up_preserves_http_slot_route(tmp_path, monkeypatch):
    route = tmp_path / "route.json"
    route.write_text(json.dumps({"engines": {"legacy": {"family": "sandrune", "model": "local",
                                                         "url": URL, "slot_dir": str(tmp_path)}}}))
    monkeypatch.setattr(cli, "_prepare", lambda _: ({"route": route, "modes": [], "spec_candidates": []}, 0))
    monkeypatch.setattr(cli, "_engine_hint", lambda _: None)
    calls = []
    monkeypatch.setattr(cli, "_splice_serve", lambda args: calls.append(args.config) or 0)
    assert cli.main(["up", "--gguf-backend", "sandrune"]) == 0
    assert calls == [route]


def test_bare_up_passes_context_to_managed_worker(tmp_path, monkeypatch):
    route = tmp_path / "route.json"
    route.write_text("{}")
    weights = tmp_path / "model.gguf"
    monkeypatch.setattr(cli, "_prepare", lambda _: ({"route": route, "modes": [], "spec_candidates": []}, 0))
    monkeypatch.setattr(cli, "_engine_hint", lambda _: None)
    monkeypatch.setattr(cli, "_splice_core", lambda: "splice-core")
    calls = []

    def managed(_route, _bind, *, n_ctx):
        assert n_ctx == 246784
        return weights, "", [], ["--gguf-backend", "sandrune", "--n-ctx", str(n_ctx)]

    monkeypatch.setattr(cli, "_managed_model", managed)
    monkeypatch.setattr(cli, "_up_model", lambda args: calls.append(args) or 0)
    assert cli.main(["up", "--gguf-backend", "sandrune", "--n-ctx", "246784"]) == 0
    assert calls == [[str(weights), "--port", "18092", "--gguf-backend", "sandrune", "--n-ctx", "246784"]]


def test_health_probe_distinguishes_advertised_features_from_observed_reuse():
    features = {"prefill": "supported", "prefix_hash_dedup": "absent", "layer_span": "c_api"}
    cache = {"prefix_hits": 0, "prefix_tokens_reused": 4096}
    replies = {
        "/v1/models": {"data": [{"id": "local", "owned_by": "llamacpp"}]},
        "/props": {"default_generation_settings": {}},
        "/health": {"status": "ok", "native_speculation": True},
        "/.well-known/oecp": {**L0, "models": [
            {"model_id": "local", "features": {**features, "extra": "unknown", "state_import": True},
             "state_topology": {"kv_dtype": "f16"}, "exactness": {"rollback_exact": True}},
            {"model_id": "other", "features": [], "exactness": {"rollback_exact": "false"}},
        ]},
        "/v1/oecp/stats": {"oecp_version": "1.0", "cache": {**cache, "state_exports": 2}, "requests_total": 8},
    }
    calls = []

    def get(path, timeout):
        calls.append(path)
        if path not in replies:
            raise OSError("not served")
        return replies[path]

    engine = discovery.probe_endpoint("", get=get, clock=lambda: 0, now=lambda: datetime.now(UTC))
    assert engine.healthy and engine.family == "sandrune"
    assert engine.capabilities is not None
    assert engine.capabilities["delegation"]["delegate_speculation"] is True
    caps = engine.capabilities["oecp"]
    assert caps["models"][0]["features"] == features
    assert [m["kv_dtype"] for m in caps["models"]] == ["f16", "undeclared"]
    assert caps["models"][0]["rollback_exact"] is True
    assert caps["models"][1]["features"] == {}
    assert caps["models"][1]["rollback_exact"] is False
    assert caps["cache"] == cache
    assert calls.count("/.well-known/oecp") == calls.count("/v1/oecp/stats") == 1


@pytest.mark.parametrize("stats", [
    TimeoutError(), ValueError("not JSON"), {}, {"oecp_version": "1.0", "cache": []},
    {"oecp_version": "2.0", "cache": {"prefix_hits": 1}},
    {"oecp_version": "1.0", "cache": {"prefix_hits": True, "prefix_tokens_reused": -1}},
    {"oecp_version": "1.0", "cache": {"prefix_hits": 1.5, "prefix_tokens_reused": "12"}},
])
def test_optional_stats_cannot_break_health_or_invent_cache_counters(stats):
    def get(url, timeout):
        if url.endswith("/v1/models"):
            return {"data": [{"id": "local"}]}
        if url.endswith("/v1/oecp/capabilities"):
            return L0
        if url.endswith("/v1/oecp/stats"):
            if isinstance(stats, Exception):
                raise stats
            return stats
        raise OSError("not served")

    engine = discovery.probe_endpoint("", get=get, clock=lambda: 0, now=lambda: datetime.now(UTC))
    assert engine.healthy and engine.family == "sandrune"
    assert engine.capabilities is not None
    assert "cache" not in engine.capabilities["oecp"]
