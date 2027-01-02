"""Native Inkling-2-Mini DFlash2 + multi-row routing across the mlx-serve family engines.

Covers hccomposer.native_draft (capability probe + zero-conflict delegation),
discovery's per-endpoint attach, the router's SpecFabric delegation gate, the
`engines recommend` inkling rows, and `splice up`'s auto-probe. Unit tests
only: HTTP replies are stubbed mappings, except the auto-probe regression
which serves a real loopback endpoint so probe_endpoint runs unmocked.
"""

from __future__ import annotations

import json
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from hccomposer import cli, discovery, native_draft, recommend
from hccomposer.hardware import Accelerator, HostInventory
from hccomposer.native_draft import NativeDraftCapabilities
from hccomposer.planner import EngineCost


def _engine(family, url, models, caps=None):
    now = datetime.now(UTC).isoformat()
    cost = EngineCost(name="m", prefill_s=(0.01, 0.0, 0.0), decode_s=(0.02, 0.0), basis="measured")
    return discovery.DiscoveredEngine(
        url=url,
        family=family,
        models=models,
        healthy=True,
        latency_s=0.01,
        probed_at=now,
        cost=cost,
        capabilities=caps,
    )


NOW = "2026-12-20T00:00:00+00:00"


def _host(os="darwin", machine="arm64", cpu="Apple M4 Pro", accels=()):
    return HostInventory(
        hostname="t",
        os=os,
        os_release="x",
        machine=machine,
        cpu_model=cpu,
        cpu_count=12,
        ram_bytes=None,
        accelerators=tuple(accels),
        notes=(),
        probed_at=NOW,
    )


def _gpu(vendor, name, driver="x"):
    return Accelerator(kind="gpu", vendor=vendor, name=name, driver=driver)


def _plan_files(tmp_path, target_caps=None):
    """A plan + route file with one specfabric mode, mirroring test_router's Lab."""
    (tmp_path / "plan.json").write_text(
        json.dumps(
            {
                "engines": {
                    "target": {"prefill_s": [0.01, 0.0, 0.0], "decode_s": [0.02, 0.0], "basis": "measured"},
                    "draft": {"prefill_s": [0.005, 0.0, 0.0], "decode_s": [0.01, 0.0], "basis": "measured"},
                },
                "links": {"shm": {"rtt_s": 0.001, "Bps": 1_000_000_000}},
                "modes": [
                    {
                        "type": "specfabric",
                        "draft": "draft",
                        "target": "target",
                        "link": "shm",
                        "acceptance": 0.7,
                        "scoring": "batched",
                    }
                ],
            }
        )
    )
    target = {"url": "http://127.0.0.1:8080", "model": "Inkling-2-Mini-4bit", "family": "mlx-serve"}
    if target_caps is not None:
        target["capabilities"] = target_caps
    (tmp_path / "route.json").write_text(
        json.dumps(
            {
                "plan": "plan.json",
                "ledger": "ledger",
                "engines": {
                    "target": target,
                    "draft": {"url": "http://127.0.0.1:8090", "model": "draft", "family": "llamacpp"},
                },
                "specfabric_executor": True,
            }
        )
    )
    return tmp_path / "route.json"


# ---- probe: advertisement vs honest empty --------------------------------


def test_sandrune_models_advertisement_delegates_only_when_present():
    def no_health(url, timeout):
        raise OSError("no health endpoint")

    models = {"data": [{"id": "NemoChonk", "capabilities": {
        "native_speculation": True, "draft_sources": ["mtp"], "spec_mechanisms": ["draft-dflash2"]}}]}
    caps = native_draft.probe_capabilities("", family="sandrune", get_json=no_health, models_reply=models)
    assert caps.native_speculation and caps.draft_sources == ("mtp",)
    assert native_draft.delegation_from_mapping(caps.as_dict(), "sandrune").delegate_speculation
    silent = native_draft.probe_capabilities("", family="sandrune", get_json=no_health)
    assert not native_draft.delegation_policy(silent).delegate_speculation


def test_advertised_health_delegates():
    def get(url, t):
        return {"status": "ok", "native_speculation": True, "spec_mechanisms": ["dflash2"]}

    caps = native_draft.probe_capabilities("http://127.0.0.1:8085", family="omarchy-mlx", get_json=get)
    assert caps.native_speculation and caps.spec_mechanisms == ("dflash2",)
    policy = native_draft.delegation_policy(caps)
    assert policy.delegate_speculation
    assert "double-speculation" in policy.reasons[0]


def test_drafter_string_advertises_dflash2():
    def get(url, t):
        return {"status": "ok", "drafter": "draft-dflash2 (inkling-2-mini-speculator)"}

    caps = native_draft.probe_capabilities("http://127.0.0.1:8080", family="mlx-serve", get_json=get)
    assert caps.spec_mechanisms == ("dflash2",)
    assert native_draft.delegation_policy(caps).delegate_speculation


def test_stock_omarchy_health_advertises_nothing():
    """The real mlx-omarchy-serve /health shape: no draft fields, no delegation."""

    def get(url, t):
        return {
            "status": "ok",
            "model": "mlx-community/Inkling-2-Mini-4bit",
            "queue_depth": 0,
            "decode_tok_s_p50": 41.2,
            "samples": 17,
        }

    caps = native_draft.probe_capabilities("http://127.0.0.1:8085", family="omarchy-mlx", get_json=get)
    assert not caps.native_speculation and caps.spec_mechanisms == ()
    assert not native_draft.delegation_policy(caps).delegate_speculation


def test_dead_health_and_models_entry_markers():
    def get(url, t):
        raise OSError("refused")

    models = {"data": [{"id": "inkling-2-mini", "capabilities": {"dflash2": True}}]}
    caps = native_draft.probe_capabilities(
        "http://127.0.0.1:8085", family="omarchy-mlx", get_json=get, models_reply=models
    )
    assert caps.spec_mechanisms == ("dflash2",)  # models entry alone advertises

    caps = native_draft.probe_capabilities("http://127.0.0.1:8085", family="omarchy-mlx", get_json=get)
    assert caps.spec_mechanisms == () and not caps.native_speculation


def test_delegation_round_trip_and_family_gate():
    caps = NativeDraftCapabilities(family="mlx-serve", native_speculation=True, spec_mechanisms=("dflash2",))
    doc = {**caps.as_dict(), "delegation": native_draft.delegation_policy(caps).as_dict()}
    policy = native_draft.delegation_from_mapping(doc, "mlx-serve")
    assert policy is not None and policy.delegate_speculation
    # A foreign family never inherits this policy (tensorfold has its own module).
    assert native_draft.delegation_from_mapping(doc, "tensorfold") is None
    assert native_draft.delegation_from_mapping(None) is None


# ---- discovery attach + router gate --------------------------------------


def test_discovery_attaches_capabilities_for_mlx_families(monkeypatch):
    """Generic OpenAI-shaped mlx engines need the operator's family hint; the
    capability probe then runs under the final family (the delegation seam)."""
    replies = {
        "http://127.0.0.1:8085/v1/models": {"data": [{"id": "Inkling-2-Mini-4bit"}]},
        "http://127.0.0.1:8085/health": {"status": "ok", "native_speculation": True, "spec_mechanisms": ["dflash2"]},
    }

    def get(url, t):
        try:
            return replies[url]
        except KeyError:
            raise OSError(f"no stub for {url}") from None

    engine = discovery.probe_endpoint(
        "http://127.0.0.1:8085", get=get, clock=lambda: 0.0, now=lambda: datetime.now(UTC), family_hint="omarchy-mlx"
    )
    assert engine.family == "omarchy-mlx"
    assert engine.capabilities["spec_mechanisms"] == ["dflash2"]
    assert engine.capabilities["delegation"]["delegate_speculation"] is True
    # Without the hint the wire names no family — detect_family lands on
    # "openai", and the generic-endpoint probe still picks up the same
    # /health advertisement (this is the mlx-serve-on-the-wire case).
    engine = discovery.probe_endpoint(
        "http://127.0.0.1:8085", get=get, clock=lambda: 0.0, now=lambda: datetime.now(UTC)
    )
    assert engine.family == "openai"
    assert engine.capabilities["spec_mechanisms"] == ["dflash2"]
    assert engine.capabilities["delegation"]["delegate_speculation"] is True


def test_router_delegates_specfabric_to_native_dflash2_row(tmp_path):
    route = _plan_files(
        tmp_path,
        target_caps={
            "family": "mlx-serve",
            "spec_mechanisms": ["dflash2"],
            "delegation": {
                "delegate_speculation": True,
                "reasons": ["mlx-serve native speculation active (dflash2); delegating to prevent double-speculation"],
            },
        },
    )
    from hccomposer.router import load_router

    router = load_router(route)
    mode = next(iter(router.modes.values()))[0]
    gap = router._executor_gap(mode)
    assert gap and "double-speculation" in gap


def test_router_runs_specfabric_when_the_row_advertises_nothing(tmp_path):
    route = _plan_files(tmp_path)
    from hccomposer.router import load_router

    router = load_router(route)
    mode = next(iter(router.modes.values()))[0]
    assert router._executor_gap(mode) is None


# ---- engines recommend ---------------------------------------------------


def _mac_host():
    return recommend.HostInventory(
        chip="Apple M2 Max",
        memory_gb=96,
        cpu_cores=12,
        gpu_cores=38,
        unified_memory_gb=96,
        classifiers=("apple-silicon",),
    )


def test_recommend_ranks_the_native_dflash2_trio_for_inkling():
    mac = _host(
        accels=(
            _gpu("apple", "Apple M4 Pro"),
            Accelerator(kind="npu", vendor="apple", name="ANE", driver="coreml", unified_memory=True),
        )
    )
    ranked = recommend.recommendations(mac, ["llamacpp"], model_family="inkling")
    fams = [r.engine for r in ranked]
    assert "mlx-serve" in fams and "tensorfold" in fams
    assert fams.index("mlx-serve") < fams.index("tensorfold")


def test_recommend_linux_apple_ranks_omarchy_mlx_for_inkling():
    linux = _host(os="linux", cpu=None, accels=(_gpu("apple", "apple asahi GPU", driver="asahi"),))
    ranked = recommend.recommendations(linux, ["llamacpp"], model_family="inkling")
    assert ranked and ranked[0].engine == "omarchy-mlx"


def test_catalog_supports_inkling_on_mlx_serve():
    info = recommend.ENGINE_CATALOG["mlx-serve"]
    assert recommend._supports(info, "inkling")


# ---- splice up auto-probe ------------------------------------------------


def _door(tmp_path, monkeypatch, execs):
    supervisor = tmp_path / "splice-door"
    supervisor.write_text("#!/bin/sh\nexit 0\n")
    supervisor.chmod(0o755)
    monkeypatch.setattr(cli.os, "execv", lambda binary, cmd: execs.append(list(cmd)))
    monkeypatch.setattr(cli.shutil, "which", lambda name: str(supervisor) if name == "splice-door" else None)
    return supervisor


def test_up_skips_drafter_discovery_when_native_dflash2_is_live(tmp_path, monkeypatch, capsys):
    gguf = tmp_path / "Inkling-2-Mini-4bit.gguf"
    gguf.write_bytes(b"GGUF" + bytes(96))
    execs: list[list[str]] = []
    _door(tmp_path, monkeypatch, execs)
    monkeypatch.setattr(cli, "_native_dflash2_running", lambda w: "mlx-serve @ http://127.0.0.1:8080")
    monkeypatch.setattr(
        cli.drafters,
        "discover",
        lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("drafter discovery must not run when a native DFlash2 engine is live")
        ),
    )
    rc = cli.main(["up", str(gguf), "--port", "18120"])
    assert rc == 0
    assert execs and not any(flag == "--draft-candidate" for flag in execs[0])
    assert "natively drafts DFlash2" in capsys.readouterr().err


def test_up_warns_but_keeps_explicit_draft_flags(tmp_path, monkeypatch, capsys):
    gguf = tmp_path / "Inkling-2-Mini-4bit.gguf"
    gguf.write_bytes(b"GGUF" + bytes(96))
    draft = tmp_path / "draft.gguf"
    draft.write_bytes(b"GGUF" + bytes(96))
    execs: list[list[str]] = []
    _door(tmp_path, monkeypatch, execs)
    monkeypatch.setattr(cli, "_native_dflash2_running", lambda w: "omarchy-mlx @ http://127.0.0.1:8085")
    monkeypatch.setattr(cli.drafters, "discover", lambda *a, **k: [])
    rc = cli.main(["up", str(gguf), "--draft-spec", "draft-dflash2", "--draft-model", str(draft)])
    assert rc == 0
    assert "WARNING" in capsys.readouterr().err
    assert execs[0][execs[0].index("--draft-spec") :][:2] == ["--draft-spec", "draft-dflash2"]


def test_up_forwards_the_door_request_budget(tmp_path, monkeypatch):
    """The door's own default is 300 s; a 245,760-token prompt needs more to read before it answers."""
    gguf = tmp_path / "Inkling-2-Mini-4bit.gguf"
    gguf.write_bytes(b"GGUF" + bytes(96))
    draft = tmp_path / "draft.gguf"
    draft.write_bytes(b"GGUF" + bytes(96))
    execs: list[list[str]] = []
    _door(tmp_path, monkeypatch, execs)
    monkeypatch.setattr(cli, "_native_dflash2_running", lambda w: "")
    monkeypatch.setattr(cli.drafters, "discover", lambda *a, **k: [])
    assert cli.main(["up", str(gguf), "--draft-spec", "draft-dflash2", "--draft-model", str(draft),
                     "--timeout", "3600", "--ready-wait", "900"]) == 0
    assert execs[0][execs[0].index("--timeout") :][:2] == ["--timeout", "3600"]
    # A cold 19 GB load outlives the 120 s worker-ready default and fails as "stage0 never became ready".
    assert execs[0][execs[0].index("--ready-wait") :][:2] == ["--ready-wait", "900"]
    execs.clear()
    # Leaving it out keeps the door's own default rather than pinning one here.
    assert cli.main(["up", str(gguf), "--draft-spec", "draft-dflash2", "--draft-model", str(draft)]) == 0
    assert "--timeout" not in execs[0]


def test_up_probes_only_advertised_engines(tmp_path, monkeypatch):
    """A live engine serving the model with no advertisement keeps discovery on."""
    gguf = tmp_path / "inkling.gguf"
    gguf.write_bytes(b"GGUF" + bytes(96))
    weights = Path(gguf)
    stock = _engine("omarchy-mlx", "http://127.0.0.1:8085", ("Inkling-2-Mini-4bit",))
    advertized = _engine(
        "mlx-serve",
        "http://127.0.0.1:8080",
        ("inkling-2-mini",),
        caps={
            "family": "mlx-serve",
            "spec_mechanisms": ["dflash2"],
            "delegation": {"delegate_speculation": True, "reasons": ["r"]},
        },
    )
    foreign = _engine(
        "tensorfold",
        "http://127.0.0.1:8400",
        ("Inkling-2-Mini-4bit",),
        caps={
            "family": "tensorfold",
            "spec_mechanisms": ["mtp"],
            "delegation": {"delegate_speculation": True, "reasons": ["mtp only"]},
        },
    )
    monkeypatch.setattr(
        cli.discovery, "default_endpoint_urls", lambda *a, **k: (stock.url, advertized.url, foreign.url)
    )
    monkeypatch.setattr(
        cli.discovery,
        "probe_endpoint",
        lambda url, **k: {stock.url: stock, advertized.url: advertized, foreign.url: foreign}[url],
    )
    assert cli._native_dflash2_running(weights) == "mlx-serve @ http://127.0.0.1:8080"

    monkeypatch.setattr(
        cli.discovery, "probe_endpoint", lambda url, **k: {stock.url: stock}[url] if url in (stock.url,) else stock
    )
    monkeypatch.setattr(cli.discovery, "default_endpoint_urls", lambda *a, **k: (stock.url,))
    assert cli._native_dflash2_running(weights) is None


def _generic_openai_server(health: dict):
    """A real loopback endpoint with a pure OpenAI surface: /v1/models plus
    whatever /health the caller supplies; every other path 404s. Returns
    (url, server) — the caller shuts the server down."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/v1/models":
                reply = {"data": [{"id": "inkling-2-mini-4bit"}]}
            elif self.path == "/health":
                reply = health
            else:
                self.send_error(404)
                return
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}", server


def test_native_dflash2_running_probes_unmarked_openai_endpoints(tmp_path, monkeypatch):
    """Regression for the masked probe: an mlx-serve-style server exposes no
    family marker, so detect_family answers "openai". _native_dflash2_running
    must still find its /health DFlash2 advertisement through the real
    probe_endpoint — and a silent generic endpoint must not delegate."""
    weights = tmp_path / "Inkling-2-Mini.gguf"
    weights.write_bytes(b"GGUF" + bytes(96))
    advert_url, advert_server = _generic_openai_server(
        {"status": "ok", "native_speculation": True, "spec_mechanisms": ["dflash2"]}
    )
    stock_url, stock_server = _generic_openai_server({"status": "ok"})
    try:
        monkeypatch.setattr(
            cli.discovery, "default_endpoint_urls", lambda *a, **k: (advert_url,)
        )
        assert cli._native_dflash2_running(weights) == f"openai @ {advert_url}"

        monkeypatch.setattr(
            cli.discovery, "default_endpoint_urls", lambda *a, **k: (stock_url,)
        )
        assert cli._native_dflash2_running(weights) is None
    finally:
        advert_server.shutdown()
        stock_server.shutdown()


# ---- SandRunes main (PR #395+) L0 OECP + native-speculation delegation ----


def _sandrune_server(*, spec_mechanisms=(), draft_sources=(), include_multipliers=True):
    """Loopback stub matching KyaniteLabs/SandRunes main server-context.cpp."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/v1/models":
                entry = {"id": "Qwen4-35B-A3B", "owned_by": "llamacpp"}
                if spec_mechanisms:
                    entry["capabilities"] = {
                        "native_speculation": True,
                        "spec_mechanisms": list(spec_mechanisms),
                        "draft_sources": list(draft_sources),
                    }
                reply = {"data": [entry]}
            elif self.path == "/props":
                reply = {"default_generation_settings": {"n_predict": 128}}
                if include_multipliers:
                    reply["sandrune_multipliers"] = {"enabled_flags": {"radix_prefix": True}}
            elif self.path == "/health":
                reply = {"status": "ok"}
                if spec_mechanisms:
                    reply["native_speculation"] = True
                    reply["spec_mechanisms"] = list(spec_mechanisms)
                    reply["draft_sources"] = list(draft_sources)
            elif self.path == "/.well-known/oecp":
                reply = {
                    "oecp_version": "1.0",
                    "engine": {"name": "sandrune", "version": "0.10.3", "build_id": "test"},
                    "supported_levels": [0],
                    "models": [
                        {
                            "model_id": "Qwen4-35B-A3B",
                            "architecture": "qwen4exp",
                            "state_topology": {"kind": "hybrid_gdn"},
                            "exactness": {
                                "rollback_exact": False,
                                "rollback_strategy": "checkpoint_replay",
                            },
                        }
                    ],
                }
            else:
                self.send_error(404)
                return
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{server.server_address[1]}", server


def test_sandrune_detection_oecp_l0_and_zero_double_speculation(tmp_path, monkeypatch):
    url_spec, srv_spec = _sandrune_server(
        spec_mechanisms=("draft-dflash2",), draft_sources=("dflash",)
    )
    url_plain, srv_plain = _sandrune_server(include_multipliers=False)
    try:
        eng = discovery.probe_endpoint(
            url_spec, clock=lambda: 0.0, now=lambda: datetime.now(UTC)
        )
        assert eng.family == "sandrune"
        assert eng.capabilities is not None
        assert eng.capabilities["native_speculation"] is True
        assert eng.capabilities["spec_mechanisms"] == ["draft-dflash2"]
        assert eng.capabilities["draft_sources"] == ["dflash"]
        assert eng.capabilities["delegation"]["delegate_speculation"] is True
        assert eng.capabilities["oecp"]["engine"]["name"] == "sandrune"
        assert eng.capabilities["oecp"]["models"][0]["state_topology"] == "hybrid_gdn"

        # Without /props sandrune_multipliers, /.well-known/oecp still names sandrune,
        # and a plain server without native speculation does not delegate.
        plain = discovery.probe_endpoint(
            url_plain, clock=lambda: 0.0, now=lambda: datetime.now(UTC)
        )
        assert plain.family == "sandrune"
        assert plain.capabilities["delegation"]["delegate_speculation"] is False

        # splice up auto-probe recognizes SandRunes's "draft-dflash2" mechanism name.
        weights = tmp_path / "Qwen4-35B-A3B.gguf"
        weights.write_bytes(b"GGUF" + bytes(96))
        monkeypatch.setattr(cli.discovery, "default_endpoint_urls", lambda *a, **k: (url_spec,))
        assert cli._native_dflash2_running(weights) == f"sandrune @ {url_spec}"
        monkeypatch.setattr(cli.discovery, "default_endpoint_urls", lambda *a, **k: (url_plain,))
        assert cli._native_dflash2_running(weights) is None
    finally:
        srv_spec.shutdown()
        srv_plain.shutdown()


def test_sandrune_models_entry_alone_delegates_in_router(tmp_path):
    """/v1/models capabilities alone (even if /health fails) delegates in Router."""
    models = {
        "data": [
            {
                "id": "Qwen4-35B-A3B",
                "owned_by": "llamacpp",
                "capabilities": {
                    "native_speculation": True,
                    "spec_mechanisms": ["draft-mtp"],
                    "draft_sources": ["mtp"],
                },
            }
        ]
    }
    caps = native_draft.probe_capabilities(
        "http://127.0.0.1:1",
        family="sandrune",
        get_json=lambda _u, _t: (_ for _ in ()).throw(OSError("no health")),
        models_reply=models,
    )
    assert caps.native_speculation is True
    assert caps.spec_mechanisms == ("draft-mtp",)
    assert caps.draft_sources == ("mtp",)
    deleg = native_draft.delegation_policy(caps)
    assert deleg.delegate_speculation is True

    route = _plan_files(
        tmp_path,
        target_caps={**caps.as_dict(), "delegation": deleg.as_dict()},
    )
    doc = json.loads(route.read_text())
    doc["engines"]["target"]["family"] = "sandrune"
    route.write_text(json.dumps(doc))

    from hccomposer.router import load_router

    router = load_router(route)
    mode = next(iter(router.modes.values()))[0]
    gap = router._executor_gap(mode)
    assert gap and "double-speculation" in gap
