import contextlib
import json
import socketserver
import threading
import time
import unittest.mock
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from hccomposer import discovery
from hccomposer.cli import main
from hccomposer.hardware import Accelerator, HostInventory


def NOW() -> datetime:
    return datetime(2026, 12, 9, tzinfo=UTC)


HOST = HostInventory(
    hostname="test-host", os="linux", os_release="7.0", machine="aarch64",
    cpu_model="Test SoC", cpu_count=8, ram_bytes=32 << 30,
    accelerators=(Accelerator(kind="gpu", vendor="apple", name="Apple M1 Max", driver="asahi",
                              unified_memory=True, sources=("sysfs",)),
                  Accelerator(kind="npu", vendor="apple", name="Apple Neural Engine", driver="ane",
                              unified_memory=True, sources=("sysfs",))),
    notes=(), probed_at="2026-12-09T00:00:00+00:00",
)


def _server(models=("test-model",), props: dict | None = None, down: bool = False,
            owned_by: str | None = None, telemetry: dict | None = None,
            health: dict | None = None, alias_of: dict | None = None,
            system_info: dict | None = None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            reply: Any = None
            if down:
                self.send_error(500)
                return
            if self.path in ("/v1/models", "/api/v1/models"):
                entries = [{"id": m} for m in models]
                if owned_by is not None:
                    for e in entries:
                        e["owned_by"] = owned_by
                for e in entries:
                    if alias_of and e["id"] in alias_of:
                        e["alias_of"] = alias_of[e["id"]]
                reply = {"data": entries}
            elif self.path == "/props" and props is not None:
                reply = props
            elif self.path in ("/health", "/v1/health", "/api/v1/health") and health is not None:
                reply = health
            elif self.path == "/betelgeuse/telemetry" and telemetry is not None:
                reply = telemetry
            elif self.path in ("/v1/system-info", "/api/v1/system-info") and system_info is not None:
                reply = system_info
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
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def live():
    yield from _server()


@pytest.fixture
def llamacpp():
    yield from _server(props={"default_generation_settings": {"n_predict": 128}})


@pytest.fixture
def dead():
    yield from _server(down=True)


@pytest.fixture
def solospec():
    yield from _server(models=("nvidia/Qwen3.8-27B-SoloSpec",))

def test_probe_endpoint_healthy(live):
    engine = discovery.probe_endpoint(live, clock=__import__("time").perf_counter, now=NOW)
    assert engine.healthy and engine.models == ("test-model",) and engine.error is None
    assert engine.latency_s is not None and engine.latency_s >= 0


def test_probe_endpoint_dead(dead):
    engine = discovery.probe_endpoint(dead, clock=__import__("time").perf_counter, now=NOW)
    assert not engine.healthy and engine.error is not None


CUT = b'HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{"data"'
MODELS = b'HTTP/1.1 200 OK\r\nContent-Length: 30\r\n\r\n{"data":[{"id":"some-model"}]}'


@contextlib.contextmanager
def _raw_server(replies: dict[str, bytes], other: bytes):
    """Sends these bytes and hangs up, as an engine does that dies while it answers."""
    class Handler(socketserver.StreamRequestHandler):
        def handle(self) -> None:
            path = self.rfile.readline().split()[1].decode()
            while self.rfile.readline().strip():
                pass
            self.wfile.write(replies.get(path, other))

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{server.server_address[1]}"
        server.shutdown()


@pytest.mark.parametrize("reply", [CUT, b"SSH-2.0-OpenSSH_9.9\r\n"])
def test_probe_endpoint_reply_that_is_cut_or_not_http(reply):
    with _raw_server({}, reply) as url:
        engine = discovery.probe_endpoint(url, clock=time.perf_counter, now=NOW)
    assert not engine.healthy and engine.error is not None


def test_probe_endpoint_whose_optional_probes_are_cut():
    with _raw_server({"/v1/models": MODELS}, CUT) as url:
        engine = discovery.probe_endpoint(url, clock=time.perf_counter, now=NOW)
    assert engine.healthy and engine.models == ("some-model",)


def test_probe_endpoint_unreachable():
    engine = discovery.probe_endpoint("http://127.0.0.1:1/none",
                                      clock=__import__("time").perf_counter, now=NOW)
    assert not engine.healthy


def test_detect_family_llamacpp(llamacpp):
    engine = discovery.probe_endpoint(llamacpp, clock=__import__("time").perf_counter, now=NOW)
    assert engine.family == "llamacpp"


@pytest.fixture
def betelgeuse():
    yield from _server(
        props={"default_generation_settings": {"n_predict": 128}},
        telemetry={"schema_version": 1, "server": {"state": "idle", "version": "0.10.0"}},
    )


def test_detect_family_betelgeuse(betelgeuse):
    """Betelgeuse answers /props exactly like llama.cpp; only its
    /betelgeuse/telemetry endpoint separates the families."""
    engine = discovery.probe_endpoint(betelgeuse, clock=__import__("time").perf_counter, now=NOW)
    assert engine.family == "betelgeuse"


def test_betelgeuse_port_watched():
    assert "betelgeuse" in discovery.ENGINE_PORTS
    # :8080 is shared with llamacpp — identity comes from the probe, not the port
    assert 8080 in discovery.ENGINE_PORTS["betelgeuse"]


def test_detect_family_generic(live):
    engine = discovery.probe_endpoint(live, clock=__import__("time").perf_counter, now=NOW)
    assert engine.family == "openai"


@pytest.fixture
def mtplx():
    yield from _server(models=("inkling-2-mini-mtplx", "qwen3.8-flash-next"),
                       owned_by="mtplx")


def test_detect_family_mtplx(mtplx):
    """MTPLX stamps owned_by='mtplx' on every /v1/models entry (jit_router);
    that, not the shared :8000 port, is the identity."""
    engine = discovery.probe_endpoint(mtplx, clock=__import__("time").perf_counter, now=NOW)
    assert engine.family == "mtplx"
    assert engine.healthy and engine.models == ("inkling-2-mini-mtplx", "qwen3.8-flash-next")


def test_mtplx_port_watched():
    assert 8000 in discovery.ENGINE_PORTS["mtplx"]
    assert "http://127.0.0.1:8000" in discovery.default_endpoint_urls()
@pytest.fixture
def strata():
    """Strata answers /props exactly like llama.cpp, stamps service='strata'
    on /health and owned_by='strata' on its models, and declares the short
    alias with alias_of on the canonical entry."""
    yield from _server(
        models=("qwen4-35b-a3b-ud-iq4-xs", "qwen4-35b-a3b"),
        props={"default_generation_settings": {"n_predict": 128}},
        owned_by="strata",
        health={"status": "ok", "service": "strata"},
        alias_of={"qwen4-35b-a3b": "qwen4-35b-a3b-ud-iq4-xs"},
    )


def test_detect_family_strata_beats_llamacpp_props(strata):
    """Wiktor's launch blocker: a Strata whose /props matches the generic
    llama.cpp shape was labeled llamacpp. Its own markers must win."""
    engine = discovery.probe_endpoint(strata, clock=__import__("time").perf_counter, now=NOW)
    assert engine.family == "strata"


def test_probe_endpoint_keeps_the_alias_of_relationship(strata):
    engine = discovery.probe_endpoint(strata, clock=__import__("time").perf_counter, now=NOW)
    assert engine.models == ("qwen4-35b-a3b-ud-iq4-xs", "qwen4-35b-a3b")
    assert engine.model_aliases == {"qwen4-35b-a3b": "qwen4-35b-a3b-ud-iq4-xs"}


def test_probe_endpoint_alias_first_order_keeps_explicit_target():
    """Strata may list the short alias before the canonical entry — the
    alias_of marker, not the list order, names the wire id."""
    for url in _server(
        models=("qwen4-35b-a3b", "qwen4-35b-a3b-ud-iq4-xs"),
        owned_by="strata",
        alias_of={"qwen4-35b-a3b": "qwen4-35b-a3b-ud-iq4-xs"},
    ):
        engine = discovery.probe_endpoint(url, clock=__import__("time").perf_counter, now=NOW)
        assert engine.models == ("qwen4-35b-a3b", "qwen4-35b-a3b-ud-iq4-xs")
        assert engine.model_aliases == {"qwen4-35b-a3b": "qwen4-35b-a3b-ud-iq4-xs"}


def test_strata_port_watched():
    assert 8200 in discovery.ENGINE_PORTS["strata"]


@pytest.fixture
def strata_health_only():
    """The /health marker alone separates the families when owned_by is absent."""
    yield from _server(
        props={"default_generation_settings": {"n_predict": 128}},
        health={"status": "ok", "service": "strata"},
    )


def test_detect_family_strata_by_health_marker(strata_health_only):
    engine = discovery.probe_endpoint(strata_health_only, clock=__import__("time").perf_counter, now=NOW)
    assert engine.family == "strata"


def test_detect_family_strata_by_owned_by_without_props():
    """A Strata that does not answer /props at all still reads as strata."""
    for url in _server(owned_by="strata"):
        engine = discovery.probe_endpoint(url, clock=__import__("time").perf_counter, now=NOW)
        assert engine.family == "strata"


def test_detect_family_solospec(solospec):
    engine = discovery.probe_endpoint(solospec, clock=__import__("time").perf_counter, now=NOW)
    assert engine.family == "solospec"


def test_solospec_port_watched():
    assert discovery.ENGINE_PORTS["solospec"] == (30000,)


@pytest.mark.parametrize("model", ["nvidia/FuseSpec-Qwen3.8-27B", "nvidia/fusespec-gemma4-26b-a4b"])
def test_detect_family_fusespec(model):
    with contextlib.contextmanager(_server)(models=(model,)) as url:
        engine = discovery.probe_endpoint(url, clock=__import__("time").perf_counter, now=NOW)
    assert engine.family == "fusespec"


@pytest.fixture
def yasakani():
    yield from _server(
        models=("qwen4-35b-a3b",),
        health={"status": "ok", "loaded": True, "version": "0.7.8",
                "model": "qwen4-35b-a3b", "requests_total": 3,
                "cached_tokens_total": 512, "draft_accept_rate": 0.55,
                "max_context_tokens": 262144},
    )


def test_detect_family_yasakani(yasakani):
    """YASAKANI's /health schema (loaded+version+model+draft_accept_rate+
    cached_tokens_total) is the fingerprint; :8765 is only where it
    usually listens."""
    engine = discovery.probe_endpoint(yasakani, clock=__import__("time").perf_counter, now=NOW)
    assert engine.family == "yasakani"
    assert engine.healthy and engine.models == ("qwen4-35b-a3b",)
    # the probe stores caps + the delegation policy for the router gate
    assert engine.capabilities["draft_accept_rate"] == 0.55
    assert engine.capabilities["kv_format"] == "rotg4"
    assert engine.capabilities["delegation"]["delegate_speculation"] is True


def test_yasakani_port_watched():
    assert discovery.ENGINE_PORTS["yasakani"] == (8765,)
    assert "http://127.0.0.1:8765" in discovery.default_endpoint_urls()


@pytest.fixture
def lemonade():
    yield from _server(
        models=("Llama-3.2-1B-Instruct-Hybrid",),
        owned_by="lemonade",
        health={"status": "ok", "version": "2026.52.0",
                "model_loaded": "Llama-3.2-1B-Instruct-Hybrid",
                "all_models_loaded": ["Llama-3.2-1B-Instruct-Hybrid"]},
        system_info={
            "OS Version": "Windows-10-10.0.26100-SP0",
            "Processor": "AMD Ryzen AI 9 HX 375 w/ Radeon 890M",
            "Physical Memory": "32.0 GB",
            "devices": {
                "cpu": {"name": "AMD Ryzen AI 9 HX 375", "cores": 12,
                        "threads": 24, "available": True},
                "amd_gpu": [{"name": "AMD Radeon(TM) 890M Graphics", "vram_gb": 0.5,
                             "family": "gfx1150", "available": True}],
                "amd_npu": {"name": "AMD Ryzen AI NPU", "family": "XDNA2",
                            "power_mode": "Default", "available": True},
            },
            "recipes": {"oga": {"default_backend": "hybrid", "backends": {}}},
        },
    )


def test_detect_family_lemonade(lemonade):
    """Lemonade's owned_by model stamp is the primary fingerprint; the real
    /system-info inventory supplies GPU/NPU capability metadata."""
    engine = discovery.probe_endpoint(lemonade, clock=__import__("time").perf_counter, now=NOW)
    assert engine.family == "lemonade"
    assert engine.healthy and engine.models == ("Llama-3.2-1B-Instruct-Hybrid",)
    # the probe stores the declared GPU/NPU metadata + the conservative policy
    assert engine.capabilities["version"] == "2026.52.0"
    assert engine.capabilities["gpu"]["present"] is True
    assert engine.capabilities["npu"]["present"] is True
    assert engine.capabilities["npu"]["devices"][0]["type"] == "npu"
    assert engine.capabilities["npu"]["devices"][0]["metadata"]["family"] == "XDNA2"
    assert engine.capabilities["delegation"]["delegate_speculation"] is False


def test_lemonade_port_watched():
    assert discovery.ENGINE_PORTS["lemonade"] == (8000, 13305)
    urls = discovery.default_endpoint_urls()
    assert "http://127.0.0.1:8000" in urls
    assert "http://127.0.0.1:13305" in urls


def test_default_endpoints_cover_bus():
    urls = discovery.default_endpoint_urls()
    assert len(urls) >= 10 and all(u.startswith("http://127.0.0.1:") for u in urls)
    ports = {int(u.rsplit(":", 1)[1]) for u in urls}
    assert {8080, 8000} <= ports


def test_discover_mixed(live, dead):
    snap = discovery.discover([live, dead], clock=__import__("time").perf_counter,
                              nonce=lambda: "00", now=NOW, host=HOST)
    assert len(snap.engines) == 2 and len(snap.healthy_engines()) == 1
    assert snap.engine_health() == {live: True, dead: False}
    assert snap.host.hostname == "test-host"


def test_refresh_health_failover(live):
    snap = discovery.discover([live], clock=__import__("time").perf_counter,
                              nonce=lambda: "00", now=NOW, host=HOST)
    assert snap.healthy_engines()
    # The engine goes dark; refresh marks it unhealthy but keeps the listing.
    with unittest.mock.patch.object(discovery, "probe_endpoint") as probe:
        probe.return_value = discovery.DiscoveredEngine(
            live, "unknown", (), False, None, "2026-12-09T00:01:00+00:00", "URLError: refused")
        stale = discovery.refresh_health(snap, clock=__import__("time").perf_counter, now=NOW)
    assert stale.engine_health() == {live: False}
    assert not stale.healthy_engines()
    assert stale.engines[0].family == "openai"  # identity kept from the healthy probe


def test_discovery_and_refresh_overlap_probes_but_keep_input_order(monkeypatch):
    import time

    urls = ("http://127.0.0.1:1234", "http://127.0.0.1:8080")
    second = threading.Event()

    def probe(url, **kwargs):
        if url == urls[0]:
            assert second.wait(timeout=2), "second probe never started"
        else:
            second.set()
        return discovery.DiscoveredEngine(url, "openai", (url,), True, 0.1, NOW().isoformat())

    monkeypatch.setattr(discovery, "probe_endpoint", probe)
    snap = discovery.discover(urls, host=HOST, clock=time.perf_counter, nonce=lambda: "0")
    assert tuple(engine.url for engine in snap.engines) == urls
    second.clear()
    fresh = discovery.refresh_health(snap, clock=time.perf_counter)
    assert tuple(engine.url for engine in fresh.engines) == urls


def test_to_plan_dict(live):
    snap = discovery.discover([live], clock=__import__("time").perf_counter,
                            nonce=lambda: "00", now=NOW, host=HOST)
    plan = snap.to_plan_dict()
    assert "links" in plan and "engines" in plan
    # unmeasured engines are omitted, not guessed
    assert plan["engines"] == {}


def test_store_round_trip(tmp_path: Path, live):
    snap = discovery.discover([live], clock=__import__("time").perf_counter,
                            nonce=lambda: "00", now=NOW, host=HOST)
    store = discovery.TopologyStore(tmp_path / "topo/topology.json")
    store.save(snap)
    back = store.load()
    assert back.probed_at == snap.probed_at
    assert back.engine_health() == snap.engine_health()
    assert back.host.accelerators == snap.host.accelerators
    assert back.engines[0].models == ("test-model",)


def test_store_loads_a_state_file_with_literal_utf8(tmp_path: Path):
    """A hand-edited state file holding a non-ASCII name stays readable on
    hosts whose locale is not UTF-8 — JSON state files are UTF-8 by spec."""
    path = tmp_path / "topology.json"
    snap = discovery.TopologySnapshot(
        probed_at="t", host=HOST, links=(),
        engines=(discovery.DiscoveredEngine(
            url="http://e:1", family="llamacpp", models=("qwen-Αθήνα",),
            healthy=True, latency_s=0.1, probed_at="t"),))
    path.write_text(json.dumps(snap.as_dict(), ensure_ascii=False), encoding="utf-8")
    assert discovery.TopologyStore(path).load().engines[0].models == ("qwen-Αθήνα",)


def test_cli_discover(tmp_path: Path, live, capsys):
    state = tmp_path / "topology.json"
    rc = main(["discover", "--endpoints", live, "--state", str(state)])
    assert rc == 0 and state.exists()
    out = json.loads(capsys.readouterr().out)
    assert out["engines"][0]["healthy"] is True and out["engines"][0]["models"] == ["test-model"]


def test_cli_status(tmp_path: Path, live, capsys):
    state = tmp_path / "topology.json"
    main(["discover", "--endpoints", live, "--state", str(state)])
    capsys.readouterr()
    rc = main(["status", "--state", str(state)])
    assert rc == 0
    err = capsys.readouterr().err
    assert "1/1 engines healthy" in err


def test_cli_status_refresh(tmp_path: Path, dead, capsys):
    state = tmp_path / "topology.json"
    main(["discover", "--endpoints", dead, "--state", str(state)])
    capsys.readouterr()
    rc = main(["status", "--state", str(state), "--refresh"])
    assert rc == 1  # no healthy engines


def test_cli_status_allow_empty(tmp_path: Path, dead, capsys):
    state = tmp_path / "topology.json"
    main(["discover", "--endpoints", dead, "--state", str(state)])
    capsys.readouterr()
    assert main(["status", "--state", str(state), "--allow-empty"]) == 0


def test_probe_endpoint_empty_model_list(live_empty):
    engine = discovery.probe_endpoint(live_empty, clock=__import__("time").perf_counter, now=NOW)
    assert not engine.healthy and engine.error is not None


@pytest.fixture
def live_empty():
    yield from _server(models=())


@pytest.fixture
def malformed():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            reply = {"data": {"id": "not-a-list"}}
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
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_probe_endpoint_malformed_models_reply(malformed):
    engine = discovery.probe_endpoint(malformed, clock=__import__("time").perf_counter, now=NOW)
    assert not engine.healthy and "malformed" in (engine.error or "")


def test_probe_endpoint_missing_data_key():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            data = json.dumps({"models": [{"id": "x"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        engine = discovery.probe_endpoint(url, clock=__import__("time").perf_counter, now=NOW)
        assert not engine.healthy and "malformed" in (engine.error or "")
    finally:
        server.shutdown()
        server.server_close()


def test_cli_default_state_round_trip(tmp_path: Path, live, monkeypatch, capsys):
    state = tmp_path / "topology.json"
    monkeypatch.setattr(discovery, "DEFAULT_STATE", state)
    assert main(["discover", "--endpoints", live]) == 0 and state.exists()
    capsys.readouterr()
    assert main(["status"]) == 0
    err = capsys.readouterr().err
    assert "1/1 engines healthy" in err


def test_probe_endpoint_nonstring_model_ids_unhealthy(live_badids):
    engine = discovery.probe_endpoint(live_badids, clock=__import__("time").perf_counter, now=NOW)
    assert not engine.healthy and "no models" in (engine.error or "")


def test_probe_endpoint_filters_nonstring_model_ids(live_mixed):
    engine = discovery.probe_endpoint(live_mixed, clock=__import__("time").perf_counter, now=NOW)
    assert engine.healthy and engine.models == ("real-model",)


@pytest.fixture
def live_badids():
    yield from _server(models=(17, None, "", "   "))


@pytest.fixture
def live_mixed():
    yield from _server(models=("real-model", 17, None, ""))


def test_probe_endpoint_preserves_model_id_whitespace(live_spaced):
    engine = discovery.probe_endpoint(live_spaced, clock=__import__("time").perf_counter, now=NOW)
    assert engine.healthy and engine.models == (" local-model ",)


@pytest.fixture
def live_spaced():
    yield from _server(models=(" local-model ",))


def test_discover_family_hint_overrides_detection(live):
    snap = discovery.discover([live], clock=__import__("time").perf_counter,
                              nonce=lambda: "00", now=NOW, host=HOST,
                              families={live: "omarchy-mlx"})
    assert snap.engines[0].family == "omarchy-mlx"


def test_discover_family_hint_applies_to_dead_endpoint(dead):
    snap = discovery.discover([dead], clock=__import__("time").perf_counter,
                              nonce=lambda: "00", now=NOW, host=HOST,
                              families={dead: "strata"})
    assert snap.engines[0].family == "strata" and not snap.engines[0].healthy


def test_cli_discover_endpoint_family_hint(tmp_path: Path, live):
    state = tmp_path / "topo.json"
    rc = main(["discover", "--endpoints", f"{live}@omarchy-mlx", "--state", str(state)])
    assert rc == 0
    assert json.loads(state.read_text())["engines"][0]["family"] == "omarchy-mlx"


def test_cli_discover_unknown_family_rejected(tmp_path: Path, capsys):
    rc = main(["discover", "--endpoints", "http://127.0.0.1:9@bogus",
               "--state", str(tmp_path / "topo.json")])
    assert rc == 2 and "bogus" in capsys.readouterr().err


def test_probe_endpoint_threads_get_text_on_the_injection_seam():
    """The /metrics probe is text, not JSON: a caller that stubs HTTP JSON
    must also own the text probe, or the default urllib fetch reaches the
    network from under the stub and silently misprices capabilities."""
    seen: list[str] = []

    def fake_json(url: str, timeout_s: float):
        if url.endswith("/v1/models"):
            return {"data": [{"id": "qwen3-32b", "owned_by": "tensorfold"}]}
        raise OSError("stubbed: json endpoint absent")

    def fake_text(url: str, timeout_s: float) -> str:
        seen.append(url)
        return "# HELP tensorfold:prefix_cache_hits_total hits\n" \
               "tensorfold:prefix_cache_hits_total 7\n"

    engine = discovery.probe_endpoint(
        "http://127.0.0.1:9", get=fake_json, get_text=fake_text,
        clock=__import__("time").perf_counter, now=NOW)
    assert engine.family == "tensorfold" and engine.healthy
    assert any(url.endswith("/metrics") for url in seen)
    assert engine.capabilities is not None
    assert engine.capabilities["prefix_caching"] is True


def test_parallelism_discovery_is_per_model_and_does_not_change_health():
    tp = {"tp_size": 1, "vendors": ["amd"], "exactness_scope": "unverified"}

    def get(url, timeout):
        if url.endswith("/v1/models"):
            return {"data": [{"id": "one", "parallelism": tp}, {"id": "two", "parallelism": None}]}
        return {}

    engine = discovery.probe_endpoint("http://localhost:8080", get=get, clock=lambda: 0, now=NOW)
    assert engine.healthy and engine.models == ("one", "two")
    assert engine.capabilities == {"parallelism_by_model": {"one": tp}}


def _usage_broken_server():
    """A healthy /v1/models endpoint whose completions reply carries usage
    counts in a shape the bench cannot read (the pre-fix crash class)."""

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, body: Any) -> None:
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._reply({"data": [{"id": "m"}]})
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self._reply({"choices": [{"text": "x"}], "usage": {"prompt_tokens": "many"}})

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_discover_bench_records_a_bad_engine_without_losing_the_snapshot(tmp_path, capsys):
    """One engine whose bench reply is unusable must not crash the sweep:
    the snapshot still emits, the engine stays listed with its error."""
    for url in _usage_broken_server():
        rc = main(["discover", "--endpoints", url, "--bench", "--lengths", "16",
                   "--state", str(tmp_path / "topo.json")])
        snapshot = json.loads(capsys.readouterr().out)
    assert rc == 0
    engine = snapshot["engines"][0]
    assert engine["healthy"] and engine["models"] == ["m"]
    assert engine["error"].startswith("bench: ValueError:")
    assert "cost" not in engine
    assert json.loads((tmp_path / "topo.json").read_text())["engines"][0]["url"] == url


def test_get_json_refuses_json_that_is_not_an_object(monkeypatch):
    """A reply of `[]` or a bare string parses but is no endpoint answer."""
    import contextlib as cl

    class Reply:
        def __init__(self, body):
            self.body = body

        def read(self):
            return self.body

    for body in (b"[1, 2]", b'"just a string"', b"7"):
        @cl.contextmanager
        def fake_open(url, timeout_s, body=body):
            yield Reply(body)

        monkeypatch.setattr(discovery, "_open", fake_open)
        with pytest.raises(ValueError, match="not an object"):
            discovery._get_json("http://127.0.0.1:1/x", 1.0)


def test_llamacpp_kv_types_read_top_level_then_params_normalized():
    """cache_type_k/v come off /props: top level first, params as fallback,
    read case-insensitively and stripped."""
    assert discovery.probe_llamacpp_kv_types(None) == ("", "")
    assert discovery.probe_llamacpp_kv_types({}) == ("", "")
    assert discovery.probe_llamacpp_kv_types({"cache_type_k": " F16 "}) == ("f16", "")
    assert discovery.probe_llamacpp_kv_types(
        {"default_generation_settings": {"params": {"cache_type_k": " Q8_0 ", "cache_type_v": "q4_0"}}}
    ) == ("q8_0", "q4_0")
    # an empty top-level value falls through to params
    assert discovery.probe_llamacpp_kv_types(
        {"cache_type_k": "", "default_generation_settings": {"params": {"cache_type_k": "q8_0"}}}
    ) == ("q8_0", "")
    # a numeric hint is still named, as its text
    assert discovery.probe_llamacpp_kv_types({"cache_type_k": 8}) == ("8", "")


def test_vocab_probe_refuses_token_lists_that_are_not_ids(monkeypatch):
    """tokens that are absent, not a list, or carry a boolean inside cannot
    fingerprint an engine — the probe answers None, never a guess."""
    for reply in ({"no": 1}, {"tokens": "nope"}, {"tokens": {}}, {"tokens": [1, True]},
                  {"tokens": [1, "2"]}):
        monkeypatch.setattr(discovery, "post_json", lambda *a, **k: reply)
        assert discovery._probe_vocab("http://127.0.0.1:1", get=lambda *_: {"n_vocab": 8}) is None
    monkeypatch.setattr(discovery, "post_json",
                        unittest.mock.Mock(side_effect=OSError("down")))
    assert discovery._probe_vocab("http://127.0.0.1:1", get=lambda *_: {"n_vocab": 8}) is None


def test_vocab_probe_fingerprints_ids_and_reads_n_vocab_loosely(monkeypatch):
    import hashlib

    monkeypatch.setattr(discovery, "post_json",
                        lambda *a, **k: {"tokens": [5, 6, 7]})
    fingerprint = int.from_bytes(
        hashlib.sha256(json.dumps([5, 6, 7]).encode()).digest()[:8], "little")
    assert discovery._probe_vocab(
        "http://127.0.0.1:1", get=lambda *_: {"n_vocab": 128}) == (128, fingerprint)
    # a props reply with no usable n_vocab keeps the fingerprint at vocab 0
    assert discovery._probe_vocab(
        "http://127.0.0.1:1", get=lambda *_: {"n_vocab": "junk"}) == (0, fingerprint)
    # no /props at all
    assert discovery._probe_vocab(
        "http://127.0.0.1:1", get=lambda *_: (_ for _ in ()).throw(OSError("down"))) == (0, fingerprint)


def test_parallelism_hints_that_cannot_be_trusted_are_dropped_per_model():
    """Every malformed shape skips just its own model, health never moves."""

    def entry(mid, **group):
        return {"id": mid, "parallelism": group}

    good = {"tp_size": 2, "vendors": ["amd", "apple"], "exactness_scope": "engine"}
    assert discovery._parallelism_by_model([None, "x", {"parallelism": good}]) == {}
    assert discovery._parallelism_by_model([entry("m")]) == {}
    assert discovery._parallelism_by_model([{"id": "m", "parallelism": "flat"}]) == {}
    assert discovery._parallelism_by_model([{"id": " ", "parallelism": good}]) == {}
    assert discovery._parallelism_by_model([{"id": 7, "parallelism": good}]) == {}
    for bad in ({"tp_size": True}, {"tp_size": 0}, {"tp_size": "2"}, {}):
        assert discovery._parallelism_by_model([entry("m", **bad)]) == {}
    assert discovery._parallelism_by_model([entry("m", tp_size=2)]) == {}
    assert discovery._parallelism_by_model([entry("m", tp_size=2, vendors=["a"], exactness_scope="engine")]) == {
        "m": {"tp_size": 2, "vendors": ["a"], "exactness_scope": "engine"}}
    # vendors: not a list, empty, longer than tp_size, untrimmed, empty member
    for vendors in ("amd", [], ["a", "b", "c"], ["a "], ["a", ""], [1]):
        assert discovery._parallelism_by_model(
            [entry("m", tp_size=2, vendors=vendors, exactness_scope="engine")]) == {}, vendors
    # scope outside the two the plan knows
    assert discovery._parallelism_by_model(
        [entry("m", tp_size=2, vendors=["a"], exactness_scope="other")]) == {}
    # case-duplicated vendors
    assert discovery._parallelism_by_model(
        [entry("m", tp_size=2, vendors=["AMD", "amd"], exactness_scope="engine")]) == {}
    # one valid entry among dropped ones keeps exactly itself
    got = discovery._parallelism_by_model([entry("bad", tp_size=0), entry("ok", **good)])
    assert got == {"ok": good}


def test_bench_refuses_engines_that_cannot_be_measured():
    from dataclasses import replace

    dead = discovery.DiscoveredEngine("http://127.0.0.1:1", "openai", (), False, 0.1, NOW().isoformat())
    with pytest.raises(ValueError, match="unhealthy"):
        discovery.bench_engine(dead, [16], clock=lambda: 0, nonce=lambda: "n")
    empty = discovery.DiscoveredEngine("http://127.0.0.1:1", "openai", (), True, 0.1, NOW().isoformat())
    with pytest.raises(ValueError, match="no models"):
        discovery.bench_engine(empty, [16], clock=lambda: 0, nonce=lambda: "n")


def test_discover_keeps_the_snapshot_when_a_peer_cannot_be_probed(monkeypatch):
    """A dead peer is a finding, not a crash: engines stay, the link is not listed."""
    engines = (discovery.DiscoveredEngine("http://127.0.0.1:1", "openai", ("m",), True, 0.1,
                                          NOW().isoformat()),)
    monkeypatch.setattr(discovery, "probe_all", lambda urls, probe: engines)
    monkeypatch.setattr(discovery, "resolve_ip", lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    snapshot = discovery.discover(["http://127.0.0.1:1"], peers=["peer-host"], host=HOST,
                                  clock=lambda: 0, nonce=lambda: "n", now=NOW)
    assert tuple(snapshot.engines) == engines and snapshot.links == ()


def test_get_headers_lowercase_the_names(live):
    headers = discovery._get_headers(live + "/v1/models", 1.0)
    assert "content-type" in headers and all(name == name.lower() for name in headers)
def test_get_json_refuses_a_non_object_body_and_names_the_url(monkeypatch):
    """`_get_json` is the trust boundary for every probe reply: an array or a
    string body must be refused with the url named, so an operator can tell a
    misrouted port (HTML login page) from a lying JSON API."""
    class _Reply:
        def read(self):
            return b'["not", "an", "object"]'

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(
        discovery.urllib.request, "urlopen",
        lambda request, timeout: _Reply(), raising=True)
    with pytest.raises(ValueError, match=r"http://127\.0\.0\.1:9/v1/models answered JSON that is not an object"):
        discovery._get_json("http://127.0.0.1:9/v1/models", timeout_s=5.0)


def test_a_cut_reply_becomes_an_oserror_that_names_the_url(monkeypatch):
    """http.client.HTTPException (a cut or non-HTTP reply) is not an OSError
    family member upstream; `_open` must wrap it into an OSError that keeps
    the url, or the caller's `except OSError` gets to see nothing."""
    import http.client as _hc

    def boom(request, timeout):
        raise _hc.IncompleteRead(b"partial")

    monkeypatch.setattr(discovery.urllib.request, "urlopen", boom, raising=True)
    with pytest.raises(OSError, match=r"the reply from http://127\.0\.0\.1:9/metrics failed:"):
        discovery._get_json("http://127.0.0.1:9/metrics", timeout_s=5.0)
