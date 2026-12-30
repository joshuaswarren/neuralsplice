"""Unit + simulated multi-node TB4/10GbE failover tests for NeuralSplice Fleet Mesh.

Covers the M5 Max <-> 14-inch M2 Max (Thunderbolt 4 direct + 10GbE LAN) +
AMD RX 9070 eGPU topology:
- Topology validation, JSON round-trip, embedded route.json schema, TB4 asymmetry.
- Latency/bandwidth-aware link ranking, live RTT EWMA, exponential-backoff circuit
  breakers, OECP-1.0 L0 discovery, and port-refused isolation for eGPU endpoints.
- Bounded-LRU prompt prefix-affinity routing across multi-turn conversations.
- Concurrent chat spillover, priority steering (`X-Darkhorse-Priority`), and
  peer-only oversized model routing.
- Speculative drafter offloading to RX 9070 eGPU / M2 unified with fail-closed
  OECP vocab gating, native-speculation delegation, and SpecFabric break-even.
- Live simulated multi-node HTTP + SSE streaming failover across TB4 cable
  unplug, full M2 unplug -> M5 local fallback & recovery, RX 9070 eGPU unplug,
  concurrent spillover under load, and `splice mesh` / `splice serve` CLI flows.
"""

from __future__ import annotations

import hashlib
import json
import socket
import threading
import urllib.error
import urllib.request
from collections import UserDict
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPMessage
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from hccomposer import cli, fleet_mesh
from hccomposer.fleet_mesh import (
    SCHEMA,
    AcceleratorSlot,
    FleetMeshConfig,
    FleetMeshRouter,
    MeshEndpoint,
    MeshError,
    MeshLink,
    MeshPolicy,
    PeerHealthTracker,
    compute_prefix_hash,
    estimate_prompt_tokens,
    is_fleet_mesh_config,
    m5_m2_rx9070_topology,
    make_mesh_server,
    parse_priority,
)
from hccomposer.linkprobe import InterfaceInfo, LinkMeasurement
from hccomposer.planner import EngineCost


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def advance(self, seconds: float) -> None:
        self.t += seconds


def _free_port(bind_hosts: tuple[str, ...] = ("127.0.0.1",)) -> int:
    """Find a TCP port currently free across all requested loopback bind addresses."""
    sockets: list[socket.socket] = []
    try:
        first = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        first.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        first.bind((bind_hosts[0], 0))
        port = first.getsockname()[1]
        sockets.append(first)
        for host in bind_hosts[1:]:
            extra = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            extra.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            extra.bind((host, port))
            sockets.append(extra)
        return port
    finally:
        for sock in sockets:
            sock.close()


class StubEngineServer:
    """Loopback OpenAI + SandRunes OECP-1.0 L0 mock server for simulated mesh tests."""

    def __init__(
        self,
        tag: str,
        models: tuple[str, ...],
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        vocab_fingerprint: str | None = None,
        native_speculation: bool = False,
        spec_mechanisms: tuple[str, ...] = (),
        topology_kind: str = "hybrid_kv_recurrent",
        status_override: int | None = None,
        block_event: threading.Event | None = None,
        started_event: threading.Event | None = None,
    ) -> None:
        self.tag = tag
        self.models = models
        self.host = host
        self.vocab_fingerprint = vocab_fingerprint
        self.native_speculation = native_speculation
        self.spec_mechanisms = spec_mechanisms
        self.topology_kind = topology_kind
        self.status_override = status_override
        self.block_event = block_event
        self.started_event = started_event
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._running = False
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port = port
        self.start()

    def _make_handler(self):
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def _send_json(self, status: int, obj: dict[str, Any]) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    self._send_json(
                        200,
                        {"object": "list", "data": [{"id": m, "object": "model"} for m in stub.models]},
                    )
                    return
                if self.path == "/health":
                    body: dict[str, Any] = {"status": "ok", "slots_total": 4, "slots_busy": 0}
                    if stub.native_speculation:
                        body["native_speculation"] = True
                    if stub.spec_mechanisms:
                        body["spec_mechanisms"] = list(stub.spec_mechanisms)
                    self._send_json(200, body)
                    return
                if self.path in ("/.well-known/oecp", "/v1/oecp/capabilities"):
                    self._send_json(
                        200,
                        {
                            "oecp_version": "1.0",
                            "engine": {"name": "sandrune-stub", "version": "0.1"},
                            "supported_levels": [0],
                            "models": [
                                {
                                    "model_id": stub.models[0],
                                    "tokenizer": {"vocab_fingerprint": stub.vocab_fingerprint, "probe_version": 1},
                                    "state_topology": {"kind": stub.topology_kind},
                                    "features": {"native_drafters": list(stub.spec_mechanisms)},
                                }
                            ],
                        },
                    )
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                with stub._lock:
                    stub.requests.append({"path": self.path, "body": body, "headers": dict(self.headers.items())})
                if stub.started_event is not None:
                    stub.started_event.set()
                if stub.block_event is not None:
                    stub.block_event.wait(timeout=10.0)
                if stub.status_override is not None:
                    self._send_json(stub.status_override, {"error": f"forced {stub.status_override}"})
                    return
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    for text, last in ((f"[{stub.tag}] ", False), ("ok", True)):
                        choice: dict[str, Any] = {"index": 0}
                        if self.path == "/v1/chat/completions":
                            choice["delta"] = {"content": text}
                        else:
                            choice["text"] = text
                        if last:
                            choice["finish_reason"] = "stop"
                        chunk = {"id": f"cmpl-{stub.tag}", "choices": [choice]}
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                if self.path == "/v1/chat/completions":
                    reply = {
                        "id": f"chat-{stub.tag}",
                        "model": body.get("model"),
                        "choices": [{
                            "index": 0, "message": {"role": "assistant", "content": f"from:{stub.tag}"},
                            "finish_reason": "stop",
                        }],
                    }
                else:
                    reply = {
                        "id": f"cmpl-{stub.tag}",
                        "model": body.get("model"),
                        "choices": [{"index": 0, "text": f"from:{stub.tag}", "finish_reason": "stop"}],
                    }
                self._send_json(200, reply)

            def log_message(self, *args: object) -> None:
                pass

        return Handler

    def start(self) -> None:
        if self._running:
            return

        class ReuseServer(ThreadingHTTPServer):
            allow_reuse_address = True

        self._server = ReuseServer((self.host, self.port), self._make_handler())
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self._running = True

    def stop(self) -> None:
        if not self._running or self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._server = None
        self._thread = None
        self._running = False


def _http_json(
    url: str, *, method: str = "GET", body: dict[str, Any] | None = None, headers: dict[str, str] | None = None
):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_hdrs = dict(headers or {})
    if data is not None:
        req_hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return resp.status, dict(resp.headers.items()), json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers.items()), json.loads(exc.read())


def _http_sse(url: str, body: dict[str, Any], headers: dict[str, str] | None = None):
    data = json.dumps(body).encode("utf-8")
    req_hdrs = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=req_hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        raw = resp.read().decode("utf-8")
        return resp.status, dict(resp.headers.items()), raw


# --------------------------------------------------------------- config tests


def test_m5_m2_rx9070_topology_preset_and_roundtrip(tmp_path: Path):
    cfg = m5_m2_rx9070_topology(
        oversized_models=("Qwen4-122B-Q4_K_M",),
        rx9070_models=("Qwen4-14B-Q4_K_M",),
        vocab_fingerprint="sha256:abcdef0123456789",
    )
    assert cfg.schema == SCHEMA
    assert len(cfg.nodes) == 2
    m5 = cfg.node("m5max")
    m2 = cfg.node("m2max")
    assert m5.local is True and m5.role == "primary"
    assert m2.local is False and m2.role == "peer"

    # TB4 asymmetry: effective_Bps = min(up_Bps, down_Bps)
    tb4 = m2.link_by_name("tb4-direct")
    lan = m2.link_by_name("lan-10gbe")
    assert tb4 is not None and lan is not None
    assert tb4.effective_priority < lan.effective_priority
    assert tb4.up_Bps > tb4.down_Bps
    assert tb4.effective_Bps == tb4.down_Bps

    # RX 9070 eGPU endpoints carry PCI ID & external flag
    rx_chat = cfg.endpoint("m2-rx9070-chat")
    rx_draft = cfg.endpoint("m2-rx9070-draft")
    assert rx_chat.accelerator is not None and rx_chat.accelerator.external is True
    assert rx_chat.accelerator.pci_id == "1002:7550"
    assert rx_draft.accelerator is not None and rx_draft.accelerator.pci_id == "1002:7550"
    assert "oversized" in cfg.endpoint("m2-unified").roles

    # Standalone JSON round-trip
    out_file = cfg.save(tmp_path / "mesh.json")
    loaded = FleetMeshConfig.load(out_file)
    assert loaded.as_dict() == cfg.as_dict()
    assert is_fleet_mesh_config(json.loads(out_file.read_text()))

    # Embedded fleet_mesh block inside route.json
    wrapped = {"engines": {}, "fleet_mesh": cfg.as_dict()}
    assert is_fleet_mesh_config(wrapped)
    assert FleetMeshConfig.from_dict(wrapped).as_dict() == cfg.as_dict()
    assert not is_fleet_mesh_config({"engines": {"local": {"url": "http://127.0.0.1:8080"}}})


def test_mesh_link_from_measurement_classifies_tb4_and_10gbe():
    tb_meas = LinkMeasurement(
        peer="m2-tb4.example",
        rtt_min_us=180.0,
        rtt_p50_us=220.0,
        rtt_p99_us=340.0,
        up_Bps=2_100_000_000.0,
        up_streams=4,
        down_Bps=810_000_000.0,
        down_streams=4,
        interface=InterfaceInfo(
            name="thunderbolt0", kind="thunderbolt", driver="thunderbolt_net", negotiated_mbps=40000
        ),
        link_class="thunderbolt",
        measured_at="2026-12-26T00:00:00Z",
    )
    tb_link = MeshLink.from_measurement("tb4-direct", tb_meas, "m2-tb4.example")
    assert tb_link.kind == "thunderbolt"
    assert tb_link.interface == "thunderbolt0"
    assert tb_link.rtt_ms == pytest.approx(0.22)
    assert tb_link.effective_Bps == pytest.approx(810_000_000.0)

    gbe_meas = LinkMeasurement(
        peer="m2-lan.example",
        rtt_min_us=450.0,
        rtt_p50_us=510.0,
        rtt_p99_us=700.0,
        up_Bps=1_150_000_000.0,
        up_streams=4,
        down_Bps=1_140_000_000.0,
        down_streams=4,
        interface=InterfaceInfo(name="eth0", kind="ethernet", driver="atlantic", negotiated_mbps=10000),
        link_class="10gbe",
        measured_at="2026-12-26T00:00:00Z",
    )
    gbe_link = MeshLink.from_measurement("lan-10gbe", gbe_meas, "m2-lan.example")
    assert gbe_link.kind == "10gbe"
    assert gbe_link.effective_priority == 20


def test_config_validation_rejects_bad_configs():
    cfg = m5_m2_rx9070_topology().as_dict()

    bad_schema = {**cfg, "schema": "wrong.v9"}
    with pytest.raises(ValueError, match="unsupported fleet mesh schema"):
        FleetMeshConfig.from_dict(bad_schema)

    bad_ref = {**cfg, "endpoints": [{**cfg["endpoints"][0], "node_id": "ghost"}]}
    with pytest.raises(ValueError, match="unknown node"):
        FleetMeshConfig.from_dict(bad_ref)

    bad_policy = {**cfg, "policy": {"not_a_real_key": 1}}
    with pytest.raises(ValueError, match="unknown mesh policy keys"):
        FleetMeshConfig.from_dict(bad_policy)

    with pytest.raises(ValueError, match=r"link\.kind"):
        MeshLink("bad", "pigeon", "127.0.0.1", 1.0, 1e6, 1e6)  # type: ignore[arg-type]


# ------------------------------------------- health, circuits, & OECP L0 tests


def test_link_selection_circuit_breaker_and_half_open_recovery():
    clock = FakeClock()
    cfg = m5_m2_rx9070_topology(
        policy=MeshPolicy(circuit_base_ttl_s=10.0, circuit_max_ttl_s=40.0, circuit_fail_threshold=1),
    )
    tracker = PeerHealthTracker(cfg, clock=clock)

    assert tracker.best_link("m2max").name == "tb4-direct"  # type: ignore[union-attr]

    # TB4 fails -> circuit opens for 10s -> shifts immediately to 10GbE
    tracker.record_link_failure("m2max", "tb4-direct", "ETIMEDOUT")
    assert tracker.best_link("m2max").name == "lan-10gbe"  # type: ignore[union-attr]
    assert tracker.snapshot()["nodes"]["m2max"]["links"][0]["state"] == "open"

    # Second failure doubles backoff to 20s
    clock.advance(11.0)
    assert tracker.snapshot()["nodes"]["m2max"]["links"][0]["state"] == "half_open"
    # Closed healthy 10GbE still ranks ahead of half_open TB4 until TB4 proves healthy
    assert tracker.candidate_links("m2max")[0].name == "lan-10gbe"
    assert tracker.candidate_links("m2max")[1].name == "tb4-direct"

    # Successful TB4 probe closes circuit and restores TB4 precedence + EWMA RTT
    tracker.record_link_success("m2max", "tb4-direct", rtt_ms=0.19)
    assert tracker.best_link("m2max").name == "tb4-direct"  # type: ignore[union-attr]
    assert tracker.effective_link_rtt_ms("m2max", cfg.node("m2max").link_by_name("tb4-direct")) == pytest.approx(0.19)  # type: ignore[arg-type]


def test_single_link_still_obeys_offline_and_circuit_state():
    clock = FakeClock()
    cfg = m5_m2_rx9070_topology(policy=MeshPolicy(circuit_fail_threshold=1))
    tracker = PeerHealthTracker(cfg, clock=clock)
    tracker.set_link_offline("m5max", "loopback", True)
    assert tracker.candidate_links("m5max") == []
    tracker.set_link_offline("m5max", "loopback", False)
    tracker.record_link_failure("m5max", "loopback", "timeout")
    assert tracker.best_link("m5max") is None
    clock.advance(cfg.policy.circuit_base_ttl_s + 1)
    assert tracker.candidate_links("m5max") == list(cfg.node("m5max").links)


def test_oecp_l0_probe_captures_vocab_topology_and_native_spec():
    clock = FakeClock()
    cfg = m5_m2_rx9070_topology()

    def fake_get(url: str, timeout_s: float, headers: Any) -> dict[str, Any]:
        if "m2-tb4.example" in url and url.endswith("/v1/models"):
            return {"data": [{"id": "Qwen4-35B-A3B-4bit"}]}
        if "m2-tb4.example" in url and url.endswith("/.well-known/oecp"):
            return {
                "oecp_version": "1.0",
                "supported_levels": [0],
                "models": [
                    {
                        "model_id": "Qwen4-35B-A3B-4bit",
                        "tokenizer": {"vocab_fingerprint": "sha256:sandrunes1234", "probe_version": 1},
                        "state_topology": {"kind": "hybrid_kv_recurrent"},
                        "features": {"native_drafters": ["mtp"]},
                    }
                ],
            }
        if url.endswith("/health"):
            return {"status": "ok", "slots_total": 4, "slots_busy": 1}
        raise OSError("not mocked")

    tracker = PeerHealthTracker(cfg, get_json=fake_get, clock=clock)
    ok, link = tracker.probe_endpoint("m2-unified", force=True)
    assert ok is True and link is not None and link.name == "tb4-direct"
    rt = tracker.runtime("m2-unified")
    assert rt.vocab_fingerprint == "sha256:sandrunes1234"
    assert rt.oecp_topology_kind == "hybrid_kv_recurrent"
    assert rt.native_speculation is True
    assert "mtp" in rt.spec_mechanisms
    assert rt.oecp_levels == (0,)
    assert rt.slots_total == 4 and rt.slots_busy == 1


def test_mesh_egpu_health_gates_all_slots_until_the_hot_card_recovers():
    clock = FakeClock()
    cfg = m5_m2_rx9070_topology(rx9070_models=("chat",), policy=MeshPolicy(egpu_thermal_threshold=1))
    calls = []
    level = 2

    def get(url, timeout_s, headers):
        calls.append(url)
        assert url.endswith("/health")
        if ":18084/" in url:
            return {"thermal_throttle_level": 0, "available_vram_bytes": 1234}
        assert ":18085/" in url
        return {"thermal_throttle_level": level, "available_vram_bytes": 1024}

    tracker = PeerHealthTracker(cfg, get_json=get, clock=clock)
    devices = tracker.probe_egpu_pool()
    assert list(devices) == ["m2max/m2-rx9070"]  # chat and drafter share the same device
    assert devices["m2max/m2-rx9070"].thermal_throttle_level == 2
    assert devices["m2max/m2-rx9070"].available_vram_bytes == 1024
    with pytest.raises(MeshError, match="exceeds threshold 1") as exc:
        tracker.acquire_slot("m5-primary", 10)
    assert exc.value.status == 503
    assert tracker.runtime("m5-primary").inflight == tracker.runtime("m5-primary").inflight_tokens == 0
    assert len(calls) == 2
    level = 1
    clock.advance(cfg.policy.health_ttl_s)
    tracker.acquire_slot("m5-primary", 10)
    assert tracker.runtime("m5-primary").inflight == 1
    tracker.release_slot("m5-primary", 10)


def test_mesh_slot_admission_counts_only_busy_external_workers(capsys):
    tracker = PeerHealthTracker(m5_m2_rx9070_topology(rx9070_models=("chat",)))
    tracker.acquire_slot("m2-rx9070-chat", 10)
    tracker.acquire_slot("m5-primary", 10)
    tracker.release_slot("m2-rx9070-chat", 10)
    tracker.acquire_slot("m2-unified", 10)

    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert [(e["active_egpu_workers"], e["thermal_throttle_level"]) for e in events] == [(1, 0), (1, 0), (0, 0)]


def test_egpu_port_refused_does_not_poison_tb4_link_for_m2_unified():
    clock = FakeClock()
    cfg = m5_m2_rx9070_topology(rx9070_models=("Qwen4-35B-A3B-4bit",))

    def fake_get(url: str, timeout_s: float, headers: Any) -> dict[str, Any]:
        if ":18084" in url:
            raise urllib.error.URLError(ConnectionRefusedError("eGPU server stopped"))
        if ":18082" in url and url.endswith("/v1/models"):
            return {"data": [{"id": "Qwen4-35B-A3B-4bit"}]}
        raise OSError("skip optional")

    tracker = PeerHealthTracker(cfg, get_json=fake_get, clock=clock)
    ok_egpu, _ = tracker.probe_endpoint("m2-rx9070-chat", force=True)
    assert ok_egpu is False

    # RX 9070 endpoint circuit opened, BUT m2max TB4 link stays healthy for m2-unified!
    assert tracker.endpoint_available("m2-rx9070-chat")[0] is False
    ok_m2, link_m2, _ = tracker.endpoint_available("m2-unified")
    assert ok_m2 is True and link_m2 is not None and link_m2.name == "tb4-direct"


# ---------------------------------- prefix affinity, spillover, & priority ---


def test_prefix_hash_stable_across_multiturn_chat_and_priority_parsing():
    turn1 = {
        "model": "splice/assistant",
        "messages": [
            {"role": "system", "content": "You are a concise Rust engineer."},
            {"role": "user", "content": "Audit ggml-vulkan.cpp"},
        ],
    }
    turn2 = {
        "model": "splice/assistant",
        "messages": [
            *turn1["messages"],
            {"role": "assistant", "content": "Sure, reading now."},
            {"role": "user", "content": "Now check RDNA4 WMMA."},
        ],
    }
    different = {
        "model": "splice/assistant",
        "messages": [
            {"role": "system", "content": "Different system prompt."},
            {"role": "user", "content": "Audit ggml-vulkan.cpp"},
        ],
    }
    h1 = compute_prefix_hash(turn1)
    h2 = compute_prefix_hash(turn2)
    h3 = compute_prefix_hash(different)
    assert len(h1) == 16 and h1 == h2 and h1 != h3
    assert estimate_prompt_tokens(turn2) > estimate_prompt_tokens(turn1)

    assert parse_priority({"X-Darkhorse-Priority": "interactive"}) == 0
    assert parse_priority({"X-Darkhorse-Priority": "p0"}) == 0
    assert parse_priority({"X-Darkhorse-Priority": "normal"}) == 1
    assert parse_priority({"X-Darkhorse-Priority": "p2"}) == 2
    assert parse_priority({"X-Darkhorse-Priority": "background"}) == 3
    assert parse_priority(None, {"priority": "batch"}) == 3


def _anchor(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:16]


def test_chat_route_shares_serialization_but_preserves_distinct_bounds():
    router = FleetMeshRouter(m5_m2_rx9070_topology())
    system = "s" * 8200
    user = [{"type": "text", "text": "é" * 5000}]
    tools = [{"name": "lookup", "description": "x" * (1 << 19)}]
    body = {
        "messages": [
            UserDict(role=" SYSTEM ", content=system),
            {"role": "user", "content": user},
            None,
            {"role": "user", "content": "ignored by affinity"},
            {"role": "developer", "content": "late"},
            {"role": "assistant", "content": "a" * ((1 << 20) + 32)},
        ],
        "tools": tools,
    }
    text = json.dumps(user, sort_keys=True, separators=(",", ":"))
    schema = json.dumps(tools, sort_keys=True, separators=(",", ":"))
    expected = _anchor(f"sys:{system[:8192]}", f"u0:{text[:4096]}", "sys:late", f"tools:{schema[:16384]}")
    chars = len(system) + len(text) + len("ignored by affinity") + 4 + (1 << 20) + 5 * 16 + (1 << 19)
    with patch.object(fleet_mesh.json, "dumps", wraps=json.dumps) as dumps:
        plan = router.plan_route(body)
    assert dumps.call_count == 2  # one encoding each for the user content and tool schema
    assert plan.prefix_hash == compute_prefix_hash(body) == expected
    assert plan.prompt_tokens == estimate_prompt_tokens(body) == (chars + 3) // 4


def test_completion_affinity_is_bounded_but_admission_checks_the_entire_list():
    class Token(int):
        pass

    router = FleetMeshRouter(m5_m2_rx9070_topology())
    ids = [Token(7)] * 1024
    expected = _anchor("ids:" + ",".join(["7"] * 1024))
    for tail, tokens in [([8], 1025), ([False], 1), (["8"], 1)]:
        body = {"prompt": ids + tail}
        plan = router.plan_route(body)
        assert plan.prefix_hash == compute_prefix_hash(body) == expected
        assert plan.prompt_tokens == estimate_prompt_tokens(body) == tokens
    assert router.plan_route({"prompt": [True, -2, 3.5, 0]}).prefix_hash == _anchor("ids:-2,0")
    assert router.plan_route({"prompt": []}).prompt_tokens == 0


def test_route_metadata_mixed_inputs_fallbacks_and_overrides():
    router = FleetMeshRouter(m5_m2_rx9070_topology())
    body = {"messages": [{"role": "assistant", "content": {"b": 2, "a": 1}}], "prompt": [1, 2]}
    with patch.object(fleet_mesh.json, "dumps", wraps=json.dumps) as dumps:
        fallback = router.plan_route({"messages": body["messages"]})
    assert dumps.call_count == 1
    plan = router.plan_route(body)
    assert plan.prefix_hash == fallback.prefix_hash == _anchor('m0:{"a":1,"b":2}')
    assert plan.prompt_tokens == 2
    assert fallback.prompt_tokens == 8
    assert router.plan_route(body, prefix_hash="").prefix_hash == ""
    assert router.plan_route(body, prompt_tokens=0).prompt_tokens == 1
    empty = router.plan_route({"messages": [], "tools": "x" * 40}, headers={"X-Session-ID": " abc "})
    assert empty.prefix_hash == _anchor("sess:abc")
    assert empty.prompt_tokens == 10
    chat = {"messages": [{"role": "user", "content": "abc"}, {"role": "assistant", "content": [1]}]}
    with patch.object(fleet_mesh.json, "dumps", side_effect=AssertionError("unexpected history encoding")):
        assert router.plan_route(chat, prompt_tokens=42).prefix_hash == _anchor("u0:abc")
        assert compute_prefix_hash(chat) == _anchor("u0:abc")


def test_route_role_filter_keeps_draft_only_endpoints_out_of_chat():
    router = FleetMeshRouter(m5_m2_rx9070_topology())
    assert [ep.id for ep in router._matching_endpoints("auto")] == ["m5-primary", "m2-unified"]
    assert [ep.id for ep in router._matching_endpoints("auto", include_drafters=True)] == [
        "m5-primary", "m2-unified", "m2-rx9070-draft"
    ]


def test_routing_local_solo_spillover_priority_and_oversized_peer():
    clock = FakeClock()
    cfg = m5_m2_rx9070_topology(
        oversized_models=("Qwen4-122B-Q4_K_M",),
        rx9070_models=("Qwen4-35B-A3B-4bit",),
        m5_spillover_inflight=1,
        m5_spillover_tokens=40000,
    )
    router = FleetMeshRouter(cfg, clock=clock)
    req = {"model": "splice/assistant", "messages": [{"role": "user", "content": "hello"}]}

    # 1. Solo chat stays local on M5 Max
    plan_solo = router.plan_route(req)
    assert plan_solo.chosen.endpoint.id == "m5-primary"
    assert plan_solo.chosen.link.name == "loopback"
    assert plan_solo.chosen.is_spillover is False

    # 2. M5 Max holding 1 active chat -> concurrent chat spills over TB4 to M2/RX 9070
    router.health.acquire_slot("m5-primary", 4096)
    plan_spill = router.plan_route(req)
    assert plan_spill.chosen.node.id == "m2max"
    assert plan_spill.chosen.link.name == "tb4-direct"
    assert plan_spill.chosen.is_spillover is True

    # 3. Record prefix affinity on m2-unified -> follow-up sticks to m2-unified even after M5 frees
    router._record_prefix_endpoint(plan_spill.prefix_hash, "splice/assistant", "m2-unified")
    router.health.release_slot("m5-primary", 4096)
    plan_warm = router.plan_route(req)
    assert plan_warm.chosen.endpoint.id == "m2-unified"
    assert plan_warm.chosen.prefix_hit is True

    # 4. After prefix TTL expires, fresh turn returns to local M5 Max
    clock.advance(cfg.policy.prefix_affinity_ttl_s + 1.0)
    plan_expired = router.plan_route(req)
    assert plan_expired.chosen.endpoint.id == "m5-primary"
    assert plan_expired.chosen.prefix_hit is False

    # 5. Background priority steers to M2 when M5 Max has active work
    cfg_hi_spill = m5_m2_rx9070_topology(m5_spillover_inflight=3)
    router_prio = FleetMeshRouter(cfg_hi_spill, clock=clock)
    router_prio.health.acquire_slot("m5-primary", 1024)
    p_bg = router_prio.plan_route(req, headers={"X-Darkhorse-Priority": "background"})
    assert p_bg.chosen.node.id == "m2max"
    assert p_bg.chosen.is_spillover is True

    # 6. Peer-only oversized 122B model routes cleanly to M2 Max, fails closed 503 when M2 offline
    p_big = router.plan_route({"model": "Qwen4-122B-Q4_K_M", "messages": [{"role": "user", "content": "hi"}]})
    assert p_big.chosen.endpoint.id == "m2-unified"
    assert p_big.chosen.link.name == "tb4-direct"

    router.health.set_node_offline("m2max", True)
    with pytest.raises(MeshError) as exc_info:
        router.plan_route({"model": "Qwen4-122B-Q4_K_M", "messages": [{"role": "user", "content": "hi"}]})
    assert exc_info.value.status == 503

    # Unknown model fails closed 404
    with pytest.raises(MeshError) as exc_404:
        router.plan_route({"model": "nonexistent-model"})
    assert exc_404.value.status == 404


def test_long_chat_stays_on_warm_peer_after_slow_prefill_and_link_change():
    clock = FakeClock()
    cfg = m5_m2_rx9070_topology()
    router = FleetMeshRouter(cfg, clock=clock)
    messages = [{"role": "user", "content": "word" * 32768}]
    body = {"model": "splice/assistant", "messages": messages}
    reply: dict[str, Any] = {"choices": [{"message": {"content": "ok"}}]}

    def upstream(*args):
        clock.advance(20)
        return BytesIO(json.dumps(reply).encode())

    with patch.object(router, "_open_upstream", upstream):
        router.health.acquire_slot("m5-primary", 100)
        first, _ = router.complete_chat(body)
        router.health.release_slot("m5-primary", 100)
        assert first["splice_mesh"]["endpoint_id"] == "m2-unified"
        assert not first["splice_mesh"]["prefix_hit"]
        messages.extend([{"role": "assistant", "content": "ok"}, {"role": "user", "content": "continue"}])
        assert router.plan_route(body).chosen.endpoint.id == "m2-unified"
        assert router.plan_route(body).chosen.effective_rtt_ms == cfg.node("m2max").links[0].rtt_ms

        # Even a genuine increase in link latency needn't pay for another 32K prefill.
        router.health.set_link_offline("m2max", "tb4-direct", True)
        router.health.record_link_success("m2max", "lan-10gbe", rtt_ms=25)
        second, headers = router.complete_chat(body)
        assert headers["X-Splice-Mesh-Endpoint"] == "m2-unified"
        assert headers["X-Splice-Mesh-Link"] == "lan-10gbe"
        assert second["splice_mesh"]["prefix_hit"]
        assert router.stats()["mesh"]["prefix_hits"] == 1
        assert router.stats()["cache"]["prefix_hits"] == 0  # routing isn't proof of KV reuse

        reply["usage"] = {"prompt_tokens": 33000, "prompt_tokens_details": {"cached_tokens": 32768}}
        reply["timings"] = {"cache_n": 32768}
        router.complete_chat(body)
        stats = router.stats()
        assert stats["mesh"]["prefix_misses"] == 1
        assert stats["mesh"]["prefix_hits"] == 2
        assert stats["cache"]["prefix_hits"] == 1
        assert stats["cache"]["prefix_tokens_reused"] == 32768


def test_long_affinity_respects_busy_peer_context_limit_and_cache_opt_out():
    body = {"model": "splice/assistant", "prompt": [7] * 32768}
    router = FleetMeshRouter(m5_m2_rx9070_topology())
    router._record_prefix_endpoint(compute_prefix_hash(body), body["model"], "m2-unified")
    assert router.plan_route(body).chosen.prefix_hit
    assert not router.plan_route({**body, "cache_prompt": False}).prefix_hash
    assert not router.plan_route({**body, "model": "auto"}).chosen.prefix_hit
    assert router.plan_route(body, prompt_tokens=131072).chosen.prefix_hit
    assert not router.plan_route(body, prompt_tokens=131073).chosen.prefix_hit
    router.health.acquire_slot("m2-unified", 40000)
    assert router.plan_route(body).chosen.endpoint.id == "m5-primary"
    router.health.release_slot("m2-unified", 40000)
    assert router.plan_route(body).chosen.prefix_hit
    assert router.stats()["mesh"]["prefix_hits"] == 0  # dry runs

    router._record_prefix_endpoint(compute_prefix_hash(body), body["model"], "m5-primary")
    router.health.acquire_slot("m5-primary", 1)
    assert router.plan_route(body).chosen.endpoint.id == "m2-unified"


@pytest.mark.parametrize(("tokens", "bonus", "pinned"), [(4095, 1, False), (4096, 1, True), (4096, 0, False)])
def test_long_prefix_pin_threshold_and_disabled_bonus(tokens, bonus, pinned):
    router = FleetMeshRouter(m5_m2_rx9070_topology(policy=MeshPolicy(prefix_affinity_bonus=bonus)))
    body = {"model": "splice/assistant", "prompt": [7] * tokens}
    router._record_prefix_endpoint(compute_prefix_hash(body), body["model"], "m2-unified")
    assert router.plan_route(body).chosen.prefix_hit is pinned


@pytest.mark.parametrize("cached", [0, -1, True, "100", 101, None])
def test_unconfirmed_cache_reuse_is_not_a_hit(cached):
    router = FleetMeshRouter(m5_m2_rx9070_topology())
    reply = {"choices": [{"message": {}}], "usage": {"prompt_tokens": 100}, "timings": {"cache_n": cached}}
    with patch.object(router, "_open_upstream", return_value=BytesIO(json.dumps(reply).encode())):
        router.complete_chat({"messages": [{"role": "user", "content": "hello"}]})
    assert router.stats()["cache"]["prefix_hits"] == 0
    assert router.stats()["cache"]["prefix_tokens_reused"] == 0


def test_error_body_with_http_success_does_not_warm_completion_backend():
    router = FleetMeshRouter(m5_m2_rx9070_topology())
    body = {"prompt": [1, 2, 3]}
    with (
        patch.object(router, "_open_upstream", side_effect=lambda *_: BytesIO(b'{"error":"no KV slot"}')),
        pytest.raises(MeshError),
    ):
        router.complete_chat(body, endpoint_path="/v1/completions")
    assert router.stats()["mesh"]["prefix_affinity_entries"] == 0


class _SSE(BytesIO):
    def __init__(self, raw: bytes):
        super().__init__(raw)
        self.headers = HTTPMessage()
        self.headers["Content-Type"] = "text/event-stream"


def test_stream_learns_only_at_done_and_counts_upstream_reuse_once():
    router = FleetMeshRouter(m5_m2_rx9070_topology())
    body = {"messages": [{"role": "user", "content": "word" * 32768}]}
    frame = b'data: {"choices":[],"timings":{"cache_n":32000}}\n\n'
    done = b"data: [DONE]\n\n"
    raw = frame + frame + done
    error = frame + b'data: {"error":{"code":500}}\n\n' + done
    with patch.object(router, "_open_upstream", side_effect=[_SSE(frame), _SSE(error), _SSE(raw), _SSE(raw)]):
        _, broken = router.stream_chat(body)
        assert b"error" in b"".join(broken)
        _, failed = router.stream_chat(body)
        assert b"".join(failed) == error
        _, cancelled = router.stream_chat(body)
        assert next(cancelled) == frame
        cancelled.close()
        assert not router.plan_route(body).chosen.prefix_hit
        assert router.stats()["mesh"]["prefix_misses"] == 0
        assert router.stats()["cache"]["prefix_hits"] == 0

        _, events = router.stream_chat(body)
        assert b"".join(events) == raw
        assert router.plan_route(body).chosen.prefix_hit
        stats = router.stats()
        assert stats["mesh"]["prefix_misses"] == 1
        assert stats["cache"]["prefix_hits"] == 1
        assert stats["cache"]["prefix_tokens_reused"] == 32000


@pytest.mark.parametrize(("last_report", "expected"), [(b"", 1), (b'data: {"timings":{"cache_n":0}}\n\n', 0)])
def test_sse_uses_last_valid_cache_report_even_on_first_route(last_report, expected):
    router = FleetMeshRouter(m5_m2_rx9070_topology())
    raw = (
        b'data: {"choices":[]}\n\n'
        b'data: {"usage":{"prompt_tokens":1,"prompt_tokens_details":{"cached_tokens":1}}}\n\n'
        b'data: {"timings":{"cache_n":bad}}\n\n'
        + last_report + b'data: [DONE]\n\n'
    )
    with patch.object(router, "_open_upstream", return_value=_SSE(raw)):
        _, events = router.stream_chat({"prompt": [1]}, endpoint_path="/v1/completions")
        assert b"".join(events) == raw
    assert router.stats()["cache"]["prefix_tokens_reused"] == expected
    assert router.stats()["mesh"]["prefix_misses"] == 1


# ------------------------------------------- speculative drafter offloading ---


def test_drafter_offload_prefers_rx9070_egpu_and_gates_safely():
    clock = FakeClock()
    fp = "sha256:qwen4vocab999"
    fast_draft_cost = EngineCost("rx9070-draft", (0.002, 1e-6, 0.0), (0.0025, 0.0), "given")
    m2_draft_cost = EngineCost("m2-draft", (0.003, 1e-6, 0.0), (0.0035, 0.0), "given")
    target_cost = EngineCost("m5-target", (0.05, 1e-5, 0.0), (0.035, 0.0), "given")

    base = m5_m2_rx9070_topology(vocab_fingerprint=fp)
    eps = []
    for ep in base.endpoints:
        if ep.id == "m5-primary":
            eps.append(MeshEndpoint.from_dict({**ep.as_dict(), "cost": {
                "name": target_cost.name, "prefill_s": target_cost.prefill_s, "decode_s": target_cost.decode_s,
            }}))
        elif ep.id == "m2-rx9070-draft":
            eps.append(MeshEndpoint.from_dict({**ep.as_dict(), "cost": {
                "name": fast_draft_cost.name,
                "prefill_s": fast_draft_cost.prefill_s,
                "decode_s": fast_draft_cost.decode_s,
            }}))
        else:
            eps.append(ep)
    # Add a secondary M2 unified drafter to test eGPU preference + fallback
    eps.append(
        MeshEndpoint(
            id="m2-unified-draft",
            node_id="m2max",
            port=18086,
            models=("Qwen4-1.7B-Q4_K_M",),
            roles=frozenset({"drafter", "decode"}),
            accelerator=AcceleratorSlot(
                "m2-gpu", "Apple M2 Max GPU", "vulkan", 96 << 30, unified_memory=True, external=False
            ),
            vocab_fingerprint=fp,
            cost=m2_draft_cost,
        )
    )
    cfg = FleetMeshConfig(nodes=base.nodes, endpoints=tuple(eps), policy=base.policy)
    router = FleetMeshRouter(cfg, clock=clock)

    # 1. Both drafters healthy -> prefers RX 9070 eGPU over TB4 + computes SpecFabric break-even
    plan = router.plan_drafter_offload(prompt_tokens=2048, output_tokens=128)
    assert plan.active is True
    assert plan.draft_endpoint_id == "m2-rx9070-draft"
    assert plan.link_name == "tb4-direct"
    assert plan.break_even_acceptance is not None and plan.break_even_acceptance < 0.5

    # 2. RX 9070 eGPU unplugged -> automatically falls back to M2 unified drafter over TB4
    router.health.set_endpoint_offline("m2-rx9070-draft", True, reason="eGPU unplugged")
    plan_m2 = router.plan_drafter_offload(prompt_tokens=2048, output_tokens=128)
    assert plan_m2.active is True
    assert plan_m2.draft_endpoint_id == "m2-unified-draft"
    assert plan_m2.link_name == "tb4-direct"

    # 3. TB4 unplugged -> M2 drafter shifts seamlessly to 10GbE (0.55ms RTT still <= 2.5ms gate)
    router.health.set_link_offline("m2max", "tb4-direct", True, reason="TB4 cable unplugged")
    plan_10g = router.plan_drafter_offload(prompt_tokens=2048, output_tokens=128)
    assert plan_10g.active is True
    assert plan_10g.link_name == "lan-10gbe"

    # 4. Full M2 offline -> falls back cleanly to target-only
    router.health.set_node_offline("m2max", True, reason="M2 sleeping")
    plan_off = router.plan_drafter_offload()
    assert plan_off.active is False
    assert plan_off.fallback_mode == "target-only"
    assert plan_off.draft_endpoint_id is None


def test_drafter_offload_fail_closed_on_vocab_native_spec_and_high_rtt():
    clock = FakeClock()

    # Missing vocab fingerprint -> fail-closed
    cfg_no_fp = m5_m2_rx9070_topology(vocab_fingerprint=None)
    router_no_fp = FleetMeshRouter(cfg_no_fp, clock=clock)
    res_no_fp = router_no_fp.plan_drafter_offload()
    assert res_no_fp.active is False
    assert any("vocab_fingerprint" in r for r in res_no_fp.rejected)

    # Mismatched vocab fingerprint -> fail-closed
    cfg_mismatch = m5_m2_rx9070_topology(vocab_fingerprint="sha256:target-a")
    eps_mm = [
        ep if ep.id != "m2-rx9070-draft" else MeshEndpoint.from_dict({
            **ep.as_dict(), "vocab_fingerprint": "sha256:draft-b",
        })
        for ep in cfg_mismatch.endpoints
    ]
    router_mm = FleetMeshRouter(FleetMeshConfig(cfg_mismatch.nodes, tuple(eps_mm), cfg_mismatch.policy), clock=clock)
    res_mm = router_mm.plan_drafter_offload()
    assert res_mm.active is False
    assert any("vocab_mismatch" in r for r in res_mm.rejected)

    # Target runs native DFlash2/MTP speculation -> delegate cleanly (no double speculation)
    cfg_native = m5_m2_rx9070_topology(vocab_fingerprint="sha256:same")
    eps_nat = [
        ep if ep.id != "m5-primary" else MeshEndpoint.from_dict({
            **ep.as_dict(), "native_speculation": True, "spec_mechanisms": ["dflash2"],
        })
        for ep in cfg_native.endpoints
    ]
    router_nat = FleetMeshRouter(FleetMeshConfig(cfg_native.nodes, tuple(eps_nat), cfg_native.policy), clock=clock)
    res_nat = router_nat.plan_drafter_offload()
    assert res_nat.active is False
    assert "delegate_native_speculation" in res_nat.reason

    # RTT spike past max_draft_rtt_ms -> fail-closed
    cfg_rtt = m5_m2_rx9070_topology(vocab_fingerprint="sha256:same", tb4_rtt_ms=12.0, gbe10_rtt_ms=15.0)
    router_rtt = FleetMeshRouter(cfg_rtt, clock=clock)
    res_rtt = router_rtt.plan_drafter_offload()
    assert res_rtt.active is False
    assert any("exceeds max_draft_rtt_ms" in r for r in res_rtt.rejected)

    # Slow drafter failing SpecFabric break-even gate -> fail-closed
    cfg_slow = m5_m2_rx9070_topology(vocab_fingerprint="sha256:same")
    eps_slow = []
    for ep in cfg_slow.endpoints:
        if ep.id == "m5-primary":
            eps_slow.append(MeshEndpoint.from_dict({**ep.as_dict(), "cost": {
                "name": "t", "prefill_s": [0.05, 1e-5, 0.0], "decode_s": [0.030, 0.0],
            }}))
        elif ep.id == "m2-rx9070-draft":
            eps_slow.append(MeshEndpoint.from_dict({**ep.as_dict(), "cost": {
                "name": "d", "prefill_s": [0.003, 1e-6, 0.0], "decode_s": [0.006, 0.0],
            }}))
        else:
            eps_slow.append(ep)
    router_slow = FleetMeshRouter(FleetMeshConfig(cfg_slow.nodes, tuple(eps_slow), cfg_slow.policy), clock=clock)
    res_slow = router_slow.plan_drafter_offload(prompt_tokens=2048, output_tokens=128)
    assert res_slow.active is False
    assert any("break-even acceptance" in r for r in res_slow.rejected)


# ----------------------- live simulated multi-node TB4/10GbE HTTP/SSE tests --


def test_live_tb4_unplug_failover_to_10gbe_buffered_and_streaming():
    """Simulate a real TB4 cable unplug: `127.0.0.1` (TB4) drops while `127.0.0.2` (10GbE) stays live."""
    p_m5 = _free_port(("127.0.0.1",))
    p_m2 = _free_port(("127.0.0.1", "127.0.0.2"))

    m5_stub = StubEngineServer("m5-primary", ("Qwen4-35B-A3B-4bit",), host="127.0.0.1", port=p_m5)
    m2_tb4 = StubEngineServer("m2-tb4", ("Qwen4-35B-A3B-4bit", "Qwen4-122B-Q4_K_M"), host="127.0.0.1", port=p_m2)
    m2_10g = StubEngineServer("m2-10gbe", ("Qwen4-35B-A3B-4bit", "Qwen4-122B-Q4_K_M"), host="127.0.0.2", port=p_m2)

    cfg = m5_m2_rx9070_topology(
        m5_host="127.0.0.1",
        m5_port=p_m5,
        m2_tb4_host="127.0.0.1",
        m2_10gbe_host="127.0.0.2",
        m2_unified_port=p_m2,
        m2_rx9070_draft_port=None,
        oversized_models=("Qwen4-122B-Q4_K_M",),
        policy=MeshPolicy(circuit_base_ttl_s=30.0, probe_timeout_s=1.0),
    )
    router = FleetMeshRouter(cfg)
    mesh_srv = make_mesh_server(router, "127.0.0.1", 0)
    mesh_port = mesh_srv.server_address[1]
    t = threading.Thread(target=mesh_srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{mesh_port}"
        oversized_req = {
            "model": "Qwen4-122B-Q4_K_M",
            "messages": [{"role": "user", "content": "check tb4 link"}],
        }

        # 1. Both TB4 and 10GbE healthy -> hits TB4 direct
        code, hdrs, body = _http_json(f"{base}/v1/chat/completions", method="POST", body=oversized_req)
        assert code == 200
        assert body["choices"][0]["message"]["content"] == "from:m2-tb4"
        assert hdrs["X-Splice-Mesh-Link"] == "tb4-direct"
        assert body["splice_mesh"]["spec_decode_active"] is False
        assert body["splice_mesh"]["mode"] == "fleet-mesh"

        # 2. Unplug TB4 cable! Next buffered request fails over pre-first-byte to 10GbE
        m2_tb4.stop()
        code, hdrs, body = _http_json(f"{base}/v1/chat/completions", method="POST", body=oversized_req)
        assert code == 200
        assert body["choices"][0]["message"]["content"] == "from:m2-10gbe"
        assert hdrs["X-Splice-Mesh-Link"] == "lan-10gbe"
        assert "m2-unified@tb4-direct" in hdrs["X-Splice-Mesh-Failover"]

        # 3. TB4 circuit is now open -> SSE streaming goes straight to 10GbE with terminal [DONE]
        s_code, s_hdrs, sse_raw = _http_sse(
            f"{base}/v1/chat/completions",
            {**oversized_req, "stream": True},
        )
        assert s_code == 200
        assert s_hdrs["X-Splice-Mesh-Link"] == "lan-10gbe"
        assert "[m2-10gbe]" in sse_raw and "data: [DONE]" in sse_raw

        # 4. Honest stats & OECP L0 check
        _, _, stats = _http_json(f"{base}/v1/splice/stats")
        assert stats["mode"] == "fleet-mesh"
        assert stats["spec_decode_active"] is False
        assert stats["spec"] == {"offered": 0, "accepted": 0}
        assert stats["mesh"]["link_failovers"] == 1
        assert stats["mesh"]["node_failovers"] == 0
        assert stats["mesh"]["prefix_hits"] == 2
        assert stats["mesh"]["prefix_misses"] == 1
        assert stats["cache"]["prefix_hits"] == 0
        assert stats["requests"] == 3

        _, _, oecp = _http_json(f"{base}/.well-known/oecp")
        assert oecp["oecp_version"] == "1.0"
        assert oecp["supported_levels"] == [0]

        _, events = router.stream_chat({**oversized_req, "stream": True})
        parts = list(events)
        assert parts and all(isinstance(part, bytes) for part in parts)
        assert b"".join(parts).decode() == sse_raw
    finally:
        mesh_srv.shutdown()
        mesh_srv.server_close()
        t.join(timeout=5)
        m5_stub.stop()
        m2_tb4.stop()
        m2_10g.stop()


def test_live_full_m2_unplug_falls_back_to_m5_local_and_recovers():
    """Both TB4 and 10GbE die -> spillover/streaming falls back cleanly to M5 Max, then recovers."""
    clock = FakeClock()
    p_m5 = _free_port(("127.0.0.1",))
    p_m2 = _free_port(("127.0.0.1", "127.0.0.2"))

    m5_stub = StubEngineServer("m5-local", ("Qwen4-35B-A3B-4bit",), host="127.0.0.1", port=p_m5)
    m2_tb4 = StubEngineServer("m2-tb4", ("Qwen4-35B-A3B-4bit",), host="127.0.0.1", port=p_m2)
    m2_10g = StubEngineServer("m2-10gbe", ("Qwen4-35B-A3B-4bit",), host="127.0.0.2", port=p_m2)

    cfg = m5_m2_rx9070_topology(
        m5_host="127.0.0.1",
        m5_port=p_m5,
        m2_tb4_host="127.0.0.1",
        m2_10gbe_host="127.0.0.2",
        m2_unified_port=p_m2,
        m2_rx9070_draft_port=None,
        policy=MeshPolicy(circuit_base_ttl_s=15.0, probe_timeout_s=1.0),
    )
    router = FleetMeshRouter(cfg, clock=clock)
    mesh_srv = make_mesh_server(router, "127.0.0.1", 0)
    mesh_port = mesh_srv.server_address[1]
    t = threading.Thread(target=mesh_srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{mesh_port}"
        chat_req = {"model": "splice/assistant", "messages": [{"role": "user", "content": "stay alive"}]}

        # Force prefix affinity onto m2-unified, then kill BOTH M2 links (M2 completely unplugged)
        p_hash = compute_prefix_hash(chat_req)
        router._record_prefix_endpoint(p_hash, "splice/assistant", "m2-unified")
        m2_tb4.stop()
        m2_10g.stop()

        # Streaming request targeting warm M2 fails over pre-first-byte to local M5 Max!
        s_code, s_hdrs, sse_raw = _http_sse(f"{base}/v1/chat/completions", {**chat_req, "stream": True})
        assert s_code == 200
        assert s_hdrs["X-Splice-Mesh-Node"] == "m5max"
        assert s_hdrs["X-Splice-Mesh-Endpoint"] == "m5-primary"
        assert s_hdrs["X-Splice-Mesh-Link"] == "loopback"
        assert "[m5-local]" in sse_raw and "data: [DONE]" in sse_raw

        # /v1/splice/ready stays 200 because M5 Max is serving locally
        r_code, _, r_body = _http_json(f"{base}/v1/splice/ready")
        assert r_code == 200 and r_body["ready"] is True and "m5-primary" in r_body["endpoints_ready"]

        # Plug M2 back in + advance clock past circuit cooldown -> probe recovers TB4!
        m2_tb4.start()
        clock.advance(20.0)
        ok, link = router.health.probe_endpoint("m2-unified", force=True)
        assert ok is True and link is not None and link.name == "tb4-direct"
    finally:
        mesh_srv.shutdown()
        mesh_srv.server_close()
        t.join(timeout=5)
        m5_stub.stop()
        m2_tb4.stop()
        m2_10g.stop()


def test_live_concurrent_chat_spillover_and_rx9070_egpu_unplug():
    """Hold M5 Max busy so concurrent chats spill over TB4 to RX 9070 / M2 without blocking,
    then unplug RX 9070 eGPU and verify M2 unified keeps serving over TB4."""
    p_m5 = _free_port(("127.0.0.1",))
    p_m2 = _free_port(("127.0.0.1", "127.0.0.2"))
    p_rx = _free_port(("127.0.0.1", "127.0.0.2"))

    m5_started = threading.Event()
    m5_release = threading.Event()
    m5_stub = StubEngineServer(
        "m5-primary",
        ("Qwen4-35B-A3B-4bit",),
        host="127.0.0.1",
        port=p_m5,
        block_event=m5_release,
        started_event=m5_started,
    )
    m2_stub = StubEngineServer("m2-unified", ("Qwen4-35B-A3B-4bit",), host="127.0.0.1", port=p_m2)
    rx_stub = StubEngineServer("m2-rx9070", ("Qwen4-35B-A3B-4bit",), host="127.0.0.1", port=p_rx)

    cfg = m5_m2_rx9070_topology(
        m5_host="127.0.0.1",
        m5_port=p_m5,
        m2_tb4_host="127.0.0.1",
        m2_10gbe_host="127.0.0.2",
        m2_unified_port=p_m2,
        m2_rx9070_port=p_rx,
        m2_rx9070_draft_port=None,
        rx9070_models=("Qwen4-35B-A3B-4bit",),
        m5_spillover_inflight=1,
    )
    # Give RX 9070 a slight weight preference so spillover tries it first
    eps = [
        ep if ep.id != "m2-rx9070-chat" else MeshEndpoint.from_dict({**ep.as_dict(), "weight_preference": 5.0})
        for ep in cfg.endpoints
    ]
    router = FleetMeshRouter(FleetMeshConfig(cfg.nodes, tuple(eps), cfg.policy))
    mesh_srv = make_mesh_server(router, "127.0.0.1", 0)
    mesh_port = mesh_srv.server_address[1]
    t = threading.Thread(target=mesh_srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{mesh_port}"

        with ThreadPoolExecutor(max_workers=3) as pool:
            # Chat 1 occupies M5 Max
            f1 = pool.submit(
                _http_json,
                f"{base}/v1/chat/completions",
                method="POST",
                body={"model": "splice/assistant", "messages": [{"role": "user", "content": "slow chat 1"}]},
            )
            assert m5_started.wait(timeout=5.0)

            # Chat 2 arrives while M5 Max is busy -> spills over TB4 to RX 9070 eGPU immediately!
            code2, hdrs2, body2 = _http_json(
                f"{base}/v1/chat/completions",
                method="POST",
                body={"model": "splice/assistant", "messages": [{"role": "user", "content": "fast chat 2"}]},
            )
            assert code2 == 200
            assert hdrs2["X-Splice-Mesh-Endpoint"] == "m2-rx9070-chat"
            assert hdrs2["X-Splice-Mesh-Link"] == "tb4-direct"
            assert hdrs2["X-Splice-Mesh-Spillover"] == "1"
            assert body2["choices"][0]["message"]["content"] == "from:m2-rx9070"

            # Now unplug the RX 9070 eGPU while M5 Max is STILL busy -> chat 3 fails over cleanly to m2-unified on TB4!
            rx_stub.stop()
            code3, hdrs3, body3 = _http_json(
                f"{base}/v1/chat/completions",
                method="POST",
                body={"model": "splice/assistant", "messages": [{"role": "user", "content": "fast chat 3"}]},
            )
            assert code3 == 200
            assert hdrs3["X-Splice-Mesh-Endpoint"] == "m2-unified"
            assert hdrs3["X-Splice-Mesh-Link"] == "tb4-direct"
            assert body3["choices"][0]["message"]["content"] == "from:m2-unified"

            # Release chat 1 on M5 Max
            m5_release.set()
            code1, hdrs1, body1 = f1.result(timeout=5.0)
            assert code1 == 200
            assert hdrs1["X-Splice-Mesh-Endpoint"] == "m5-primary"
            assert body1["choices"][0]["message"]["content"] == "from:m5-primary"

        _, _, stats = _http_json(f"{base}/v1/splice/stats")
        assert stats["mesh"]["spillovers"] == 2
        assert stats["mesh"]["node_failovers"] >= 1
    finally:
        m5_release.set()
        mesh_srv.shutdown()
        mesh_srv.server_close()
        t.join(timeout=5)
        m5_stub.stop()
        m2_stub.stop()
        rx_stub.stop()


def test_http_503_skips_backup_link_for_same_endpoint():
    """An HTTP 503 from m2-unified over TB4 proves TB4 is up; fail straight over to m5-primary."""
    p_m5 = _free_port(("127.0.0.1",))
    p_m2 = _free_port(("127.0.0.1", "127.0.0.2"))

    m5_stub = StubEngineServer("m5-ok", ("Qwen4-35B-A3B-4bit",), host="127.0.0.1", port=p_m5)
    m2_tb4 = StubEngineServer("m2-503", ("Qwen4-35B-A3B-4bit",), host="127.0.0.1", port=p_m2, status_override=503)
    m2_10g = StubEngineServer("m2-10g-should-skip", ("Qwen4-35B-A3B-4bit",), host="127.0.0.2", port=p_m2)

    cfg = m5_m2_rx9070_topology(
        m5_host="127.0.0.1",
        m5_port=p_m5,
        m2_tb4_host="127.0.0.1",
        m2_10gbe_host="127.0.0.2",
        m2_unified_port=p_m2,
        m2_rx9070_draft_port=None,
    )
    router = FleetMeshRouter(cfg)
    req = {"model": "splice/assistant", "messages": [{"role": "user", "content": "503 test"}]}
    router._record_prefix_endpoint(compute_prefix_hash(req), "splice/assistant", "m2-unified")
    try:
        reply, hdrs = router.complete_chat(req)
        assert hdrs["X-Splice-Mesh-Endpoint"] == "m5-primary"
        assert reply["choices"][0]["message"]["content"] == "from:m5-ok"
        assert len(m2_10g.requests) == 0  # skipped backup link for same 503 endpoint!
        st = router.stats()["mesh"]
        assert st["link_failovers"] == 0
        assert st["node_failovers"] == 1
        assert st["prefix_hits"] == 0
        assert st["prefix_misses"] == 1
        assert router.plan_route(req).chosen.prefix_hit
    finally:
        m5_stub.stop()
        m2_tb4.stop()
        m2_10g.stop()


# ------------------------------------------------------- CLI integration tests


def test_cli_mesh_init_status_plan_and_splice_serve(tmp_path: Path, capsys):
    p_m5 = _free_port(("127.0.0.1",))
    p_m2 = _free_port(("127.0.0.1",))
    m5_stub = StubEngineServer("m5-cli", ("Qwen4-35B-A3B-4bit",), port=p_m5, vocab_fingerprint="sha256:cli123")
    m2_stub = StubEngineServer("m2-cli", ("Qwen4-35B-A3B-4bit",), port=p_m2, vocab_fingerprint="sha256:cli123")
    cfg_path = tmp_path / "m5-m2-mesh.json"
    try:
        # 1. `splice mesh init --out ...`
        rc = cli.main([
            "mesh", "init",
            "--m5-host", "127.0.0.1", "--m5-port", str(p_m5),
            "--m2-tb4-host", "127.0.0.1", "--m2-10gbe-host", "",
            "--m2-unified-port", str(p_m2),
            "--no-drafter",
            "--vocab-fingerprint", "sha256:cli123",
            "--out", str(cfg_path),
        ])
        assert rc == 0
        emitted = json.loads(capsys.readouterr().out)
        assert emitted["schema"] == SCHEMA
        assert cfg_path.is_file()

        # 2. `splice mesh status CONFIG` (live probe)
        rc_st = cli.main(["mesh", "status", str(cfg_path)])
        assert rc_st == 0
        st_out = json.loads(capsys.readouterr().out)
        assert st_out["mode"] == "fleet-mesh"
        assert st_out["spec_decode_active"] is False
        assert st_out["endpoints"]["m5-primary"]["available"] is True
        assert st_out["endpoints"]["m2-unified"]["available"] is True

        # 3. `splice mesh plan CONFIG --model splice/assistant --no-probe`
        rc_pl = cli.main(["mesh", "plan", str(cfg_path), "--model", "splice/assistant", "--no-probe"])
        assert rc_pl == 0
        pl_out = json.loads(capsys.readouterr().out)
        assert pl_out["route"]["chosen"]["endpoint_id"] == "m5-primary"

        # 4. `splice serve CONFIG --port ...` dispatches directly to Fleet Mesh server (no native door exec)
        serve_port = _free_port(("127.0.0.1",))
        served_cfg = fleet_mesh.FleetMeshConfig.load(cfg_path)
        srv = make_mesh_server(FleetMeshRouter(served_cfg), "127.0.0.1", serve_port)
        # Verify `_splice_serve` recognizes fleet_mesh config via monkeypatched server
        called: list[str] = []

        class FakeServerCtx:
            server_address = ("127.0.0.1", serve_port)

            def __enter__(self):
                called.append("enter")
                return self

            def __exit__(self, *exc):
                called.append("exit")

            def serve_forever(self):
                called.append("serve_forever")

        srv.server_close()
        orig_make = fleet_mesh.make_mesh_server
        fleet_mesh.make_mesh_server = lambda router, bind, port: FakeServerCtx()  # type: ignore[assignment]
        try:
            rc_serve = cli.main(["serve", str(cfg_path), "--port", str(serve_port)])
            assert rc_serve == 0
            assert called == ["enter", "serve_forever", "exit"]
            err_txt = capsys.readouterr().err
            assert "mode=fleet-mesh" in err_txt and "spec_decode_active=false" in err_txt
        finally:
            fleet_mesh.make_mesh_server = orig_make
    finally:
        m5_stub.stop()
        m2_stub.stop()
