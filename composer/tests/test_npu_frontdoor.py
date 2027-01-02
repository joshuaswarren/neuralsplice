"""End-to-end unit tests for all 5 Hailo-10H NPU inventions wired into FleetMeshRouter & make_mesh_server."""

from __future__ import annotations

import base64
import copy
import http.server
import json
import os
import socket
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hccomposer import fleet_mesh
from hccomposer.npu_control import (
    ARBITER_FEAT_DIM,
    ARBITER_FRAMES,
    ARBITER_OUT_DIM,
    ARBITER_SLOT,
    CODA_KV_FEAT_DIM,
    CODA_KV_PAGES,
    CODA_KV_SLOT,
    TREE_FEAT_DIM,
    TREE_MAX_BRANCHES,
    TREE_PRUNER_SLOT,
    NpuSparseKvCompactor,
    NpuStreamWatchdog,
    NpuTreePrunerClient,
    cpu_score_kv_features,
    is_greedy_request,
)
from hccomposer.npu_multimodal import NpuMultimodalPreSplice
from hccomposer.npu_router import (
    AUGUR_FEAT_DIM,
    CMD_INFER,
    CMD_LIST,
    REQ_HDR,
    RESP_HDR,
    NpuFleetRouter,
    augur_cost_reference,
    default_augur_weights,
    parse_npu_tier_endpoints,
)


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = conn.recv_into(view[got:])
        if r == 0:
            raise ConnectionError("closed")
        got += r
    return bytes(buf)


class _UnifiedMockHailoHub:
    """Unix-socket mock supporting augur_cost, coda_kv_scorer, draft_tree_pruner, and tier2_temporal_arbiter."""

    def __init__(self, sock_path: Path, *, arbiter_acute: bool = False) -> None:
        self.sock_path = sock_path
        self.arbiter_acute = arbiter_acute
        self.calls: list[tuple[str, int]] = []
        self._weights = default_augur_weights()
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if sock_path.exists():
            sock_path.unlink()
        self._srv.bind(os.fspath(sock_path))
        self._srv.listen(16)
        self._srv.settimeout(0.1)
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> _UnifiedMockHailoHub:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._srv.close()
        if self.sock_path.exists():
            self.sock_path.unlink()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(1.0)
            while not self._stop.is_set():
                try:
                    hdr = _recv_exact(conn, REQ_HDR.size)
                except (ConnectionError, TimeoutError, OSError):
                    break
                cmd, name_len, payload_len = REQ_HDR.unpack(hdr)
                slot = _recv_exact(conn, name_len).decode("utf-8")
                payload = _recv_exact(conn, payload_len)
                if cmd == CMD_LIST:
                    body = json.dumps({"slots": [slot]}).encode()
                    conn.sendall(RESP_HDR.pack(0, len(body), 10) + body)
                    continue
                if cmd != CMD_INFER:
                    err = b"bad cmd"
                    conn.sendall(RESP_HDR.pack(1, len(err), 0) + err)
                    continue
                self.calls.append((slot, payload_len))
                if slot == "augur_cost" and payload_len == AUGUR_FEAT_DIM * 4:
                    vec = np.frombuffer(payload, dtype="<f4")
                    out = augur_cost_reference(vec, self._weights).astype("<f4").tobytes()
                    conn.sendall(RESP_HDR.pack(0, len(out), 280) + out)
                elif slot == CODA_KV_SLOT and payload_len == CODA_KV_PAGES * CODA_KV_FEAT_DIM * 4:
                    arr = np.frombuffer(payload, dtype="<f4").reshape(CODA_KV_PAGES, CODA_KV_FEAT_DIM)
                    out = cpu_score_kv_features(arr).astype("<f4").tobytes()
                    conn.sendall(RESP_HDR.pack(0, len(out), 420) + out)
                elif slot == TREE_PRUNER_SLOT and payload_len == TREE_MAX_BRANCHES * TREE_FEAT_DIM * 4:
                    arr = np.frombuffer(payload, dtype="<f4").reshape(TREE_MAX_BRANCHES, TREE_FEAT_DIM)
                    scores = (1.5 * arr[:, 5] + 0.5 * arr[:, 17] - 0.2 * arr[:, 6]).astype("<f4")
                    conn.sendall(RESP_HDR.pack(0, len(scores.tobytes()), 950) + scores.tobytes())
                elif slot == ARBITER_SLOT and payload_len == ARBITER_FRAMES * ARBITER_FEAT_DIM * 4:
                    arr = np.frombuffer(payload, dtype="<f4").reshape(ARBITER_FRAMES, ARBITER_FEAT_DIM)
                    rec_norm = float(arr[-1, 57])
                    logits = np.zeros(ARBITER_OUT_DIM, dtype="<f4")
                    if self.arbiter_acute or rec_norm >= 0.45:
                        logits[8] = 2.4
                        logits[9] = 1.6
                        logits[10] = 1.8
                    else:
                        logits[8] = -2.0
                        logits[9] = -2.0
                        logits[10] = -1.5
                    conn.sendall(RESP_HDR.pack(0, len(logits.tobytes()), 610) + logits.tobytes())
                else:
                    err = f"bad slot/shape {slot}:{payload_len}".encode()
                    conn.sendall(RESP_HDR.pack(2, len(err), 0) + err)


@contextmanager
def _serve_http(handler_cls: type[http.server.BaseHTTPRequestHandler]):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield srv, srv.server_address[1]
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def _make_backend_handler(
    tag: str,
    seen: list[dict[str, Any]],
    *,
    spiral_unless_penalized: bool = False,
):
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            seen.append({"tag": tag, "body": req})
            penalized = float(req.get("frequency_penalty", 0.0) or 0.0) >= 0.35
            spiral = spiral_unless_penalized and not penalized

            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                chunks = (
                    ["loop alpha beta gamma delta " * 6 for _ in range(12)]
                    if spiral
                    else [f"clean-{tag}-part1 ", f"clean-{tag}-part2"]
                )
                for idx, txt in enumerate(chunks):
                    frame = {
                        "id": f"chatcmpl-{tag}",
                        "object": "chat.completion.chunk",
                        "model": req.get("model", tag),
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"role": "assistant", "content": txt} if idx == 0 else {"content": txt},
                                "finish_reason": None,
                            }
                        ],
                    }
                    try:
                        self.wfile.write(b"data: " + json.dumps(frame).encode() + b"\n\n")
                        self.wfile.flush()
                    except OSError:
                        return
                end_frame = {
                    "id": f"chatcmpl-{tag}",
                    "object": "chat.completion.chunk",
                    "model": req.get("model", tag),
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                try:
                    self.wfile.write(b"data: " + json.dumps(end_frame).encode() + b"\n\ndata: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    return
                return

            content = ("loop alpha beta gamma delta " * 25) if spiral else f"reply-from-{tag}"
            reply = {
                "id": f"chatcmpl-{tag}",
                "object": "chat.completion",
                "model": req.get("model", tag),
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
                ],
            }
            raw = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return _Handler


def _two_model_config(port_compact: int, port_flagship: int) -> fleet_mesh.FleetMeshConfig:
    return fleet_mesh.FleetMeshConfig(
        nodes=(
            fleet_mesh.MeshNode(
                id="local-node",
                role="primary",
                local=True,
                chip="Primary",
                ram_bytes=64 << 30,
                links=(
                    fleet_mesh.MeshLink(
                        name="lo", kind="loopback", host="127.0.0.1", rtt_ms=0.1, up_Bps=1e9, down_Bps=1e9
                    ),
                ),
            ),
            fleet_mesh.MeshNode(
                id="peer-node",
                role="peer",
                local=False,
                chip="Peer",
                ram_bytes=128 << 30,
                links=(
                    fleet_mesh.MeshLink(
                        name="lan", kind="10gbe", host="127.0.0.1", rtt_ms=0.5, up_Bps=1e9, down_Bps=1e9
                    ),
                ),
            ),
        ),
        endpoints=(
            fleet_mesh.MeshEndpoint(
                id="ep-compact",
                node_id="local-node",
                port=port_compact,
                models=("compact-4b",),
                roles=frozenset({"chat"}),
            ),
            fleet_mesh.MeshEndpoint(
                id="ep-flagship",
                node_id="peer-node",
                port=port_flagship,
                models=("flagship-35b",),
                roles=frozenset({"chat", "spillover"}),
            ),
        ),
    )


def _http_json(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    data = json.dumps(body).encode() if body is not None else None
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, {k: v for k, v in resp.headers.items()}, json.loads(resp.read().decode())
    except urllib.error.HTTPError as err:
        return err.code, {k: v for k, v in err.headers.items()}, json.loads(err.read().decode())


def test_zero_env_backward_compat_and_from_env_parsing(tmp_path: Path):
    cfg = _two_model_config(18001, 18002)
    mesh_default = fleet_mesh.FleetMeshRouter.from_env_defaults(cfg, env={})
    assert mesh_default.npu_router is None
    assert mesh_default.npu_tier_endpoints is None
    assert mesh_default.npu_multimodal is None
    assert mesh_default.npu_kv_compactor is None
    assert mesh_default.npu_tree_pruner is None
    assert mesh_default.npu_watchdog is None
    assert mesh_default.npu_thinking_budget is None
    assert mesh_default.npu_shield is None
    assert mesh_default.npu_egress_shield is None
    assert mesh_default.npu_cache is None
    assert mesh_default.npu_tool_pruner is None
    assert mesh_default.npu_turn_compactor is None
    assert mesh_default.npu_anti_spiral is None
    assert mesh_default.npu_status() == {
        "router": {"enabled": False},
        "multimodal": {"enabled": False},
        "kv_evict": {"enabled": False},
        "tree_pruner": {"enabled": False},
        "watchdog": {"enabled": False},
        "thinking_budget": {"enabled": False},
        "prompt_shield": {"enabled": False},
        "egress_shield": {"enabled": False},
        "semantic_cache": {"enabled": False},
        "tool_pruner": {"enabled": False},
        "turn_compactor": {"enabled": False},
        "anti_spiral": {"enabled": False},
    }

    assert NpuFleetRouter.from_env({}) is None
    assert parse_npu_tier_endpoints({}) is None
    assert parse_npu_tier_endpoints({"SPLICE_NPU_TIER_ENDPOINTS": "compact=ep1,coding=ep2,flagship=ep2"}) == {
        "compact": "ep1",
        "coding": "ep2",
        "flagship": "ep2",
    }
    assert parse_npu_tier_endpoints(
        {"SPLICE_NPU_TIER_ENDPOINTS": '{"compact":"ep-a","coding":"ep-b","flagship":"ep-c"}'}
    ) == {"compact": "ep-a", "coding": "ep-b", "flagship": "ep-c"}

    sock = os.fspath(tmp_path / "hub.sock")
    full_env = {
        "SPLICE_NPU_ROUTER": "1",
        "SPLICE_HAILO_HUB_SOCK": sock,
        "SPLICE_NPU_HUB_URL": "http://127.0.0.1:8895",
        "SPLICE_NPU_PREFIX_THRESHOLD": "0.80",
        "SPLICE_NPU_TIER_ENDPOINTS": "compact=ep-compact,coding=ep-flagship,flagship=ep-flagship",
        "SPLICE_NPU_MULTIMODAL_HUB": "http://127.0.0.1:8895",
        "SPLICE_NPU_KV_EVICT": "1",
        "SPLICE_NPU_KV_EVICT_MIN_CHARS": "4096",
        "SPLICE_NPU_KV_EVICT_KEEP_RATIO": "0.4",
        "SPLICE_NPU_KV_EVICT_SINK_PAGES": "2",
        "SPLICE_NPU_KV_EVICT_RECENT_PAGES": "3",
        "SPLICE_NPU_TREE_PRUNER": "true",
        "SPLICE_NPU_WATCHDOG": "yes",
        "SPLICE_NPU_THINKING_BUDGET": "1",
        "SPLICE_NPU_SHIELD": "1",
        "SPLICE_NPU_EGRESS_SHIELD": "1",
        "SPLICE_NPU_EGRESS_MODE": "block",
        "SPLICE_NPU_CACHE": "1",
        "SPLICE_NPU_TOOL_PRUNE": "1",
        "SPLICE_NPU_TURN_COMPACT": "1",
        "SPLICE_NPU_ANTI_SPIRAL": "1",
        "SPLICE_NPU_EMBED_MODEL": "siglip2",
    }
    mesh_all = fleet_mesh.FleetMeshRouter.from_env_defaults(cfg, env=full_env)
    assert mesh_all.npu_router is not None
    assert mesh_all.npu_router.hub_sock == sock
    assert mesh_all.npu_router.embed_model == "siglip2"
    assert mesh_all.npu_router.prefix_sim_threshold == pytest.approx(0.80)
    assert mesh_all.npu_tier_endpoints == {
        "compact": "ep-compact",
        "coding": "ep-flagship",
        "flagship": "ep-flagship",
    }
    assert mesh_all.npu_multimodal is not None and mesh_all.npu_multimodal.enabled is True
    assert mesh_all.npu_kv_compactor is not None and mesh_all.npu_kv_compactor.min_chars == 4096
    assert mesh_all.npu_kv_compactor.embed_model == "siglip2"
    assert mesh_all.npu_tree_pruner is not None and mesh_all.npu_tree_pruner.hub_sock == sock
    assert mesh_all.npu_watchdog is not None and mesh_all.npu_watchdog.hub_sock == sock
    assert mesh_all.npu_thinking_budget is not None and mesh_all.npu_thinking_budget.hub_sock == sock
    assert mesh_all.npu_shield is not None and mesh_all.npu_shield.hub_sock == sock
    assert (
        mesh_all.npu_egress_shield is not None
        and mesh_all.npu_egress_shield.hub_sock == sock
        and mesh_all.npu_egress_shield.mode == "block"
    )
    assert mesh_all.npu_cache is not None and mesh_all.npu_cache.embed_model == "siglip2"
    assert mesh_all.npu_tool_pruner is not None and mesh_all.npu_tool_pruner.enabled is True
    assert mesh_all.npu_turn_compactor is not None and mesh_all.npu_turn_compactor.enabled is True
    assert mesh_all.npu_anti_spiral is not None and mesh_all.npu_anti_spiral.enabled is True


@pytest.mark.parametrize("auto_model", ["auto", "splice/auto"])
def test_auto_model_heterogeneous_routing_and_bypass_header(tmp_path: Path, auto_model: str):
    seen: list[dict[str, Any]] = []
    sock_path = tmp_path / "hailo-hub.sock"
    with (
        _UnifiedMockHailoHub(sock_path) as hub,
        _serve_http(_make_backend_handler("compact", seen)) as (_, p_compact),
        _serve_http(_make_backend_handler("flagship", seen)) as (_, p_flagship),
    ):
        cfg = _two_model_config(p_compact, p_flagship)
        npu_router = NpuFleetRouter(
            hub_sock=os.fspath(sock_path),
            hub_http_url="http://127.0.0.1:1",
            tier_backends={"compact": "ep-compact", "coding": "ep-flagship", "flagship": "ep-flagship"},
        )
        mesh = fleet_mesh.FleetMeshRouter(
            cfg,
            npu_router=npu_router,
            npu_tier_endpoints={"compact": "ep-compact", "coding": "ep-flagship", "flagship": "ep-flagship"},
        )

        # Coding prompt with X-Splice-NPU-Router: 0 bypasses NPU and uses local preference (ep-compact -> compact-4b).
        coding_body = {
            "model": auto_model,
            "cache_prompt": False,
            "messages": [{"role": "user", "content": "Debug this Python traceback and write pytest unit tests."}],
        }
        snapshot = copy.deepcopy(coding_body)
        reply_bypass, hdrs_bypass = mesh.complete_chat(coding_body, headers={"X-Splice-NPU-Router": "0"})
        assert coding_body == snapshot
        assert hdrs_bypass["X-Splice-Mesh-Endpoint"] == "ep-compact"
        assert "X-Splice-NPU-Tier" not in hdrs_bypass
        assert seen[-1]["body"]["model"] == "compact-4b"
        assert reply_bypass["choices"][0]["message"]["content"] == "reply-from-compact"
        assert npu_router.telemetry()["requests"] == 0

        # Active NPU router routes coding prompt to ep-flagship and rewrites outgoing model to flagship-35b.
        reply, hdrs = mesh.complete_chat(coding_body)
        assert coding_body == snapshot
        assert hdrs["X-Splice-Mesh-Endpoint"] == "ep-flagship"
        assert hdrs["X-Splice-NPU-Tier"] == "coding"
        assert seen[-1]["body"]["model"] == "flagship-35b"
        assert reply["choices"][0]["message"]["content"] == "reply-from-flagship"
        assert any(slot == "augur_cost" for slot, _ in hub.calls)

        tele = npu_router.telemetry()
        assert tele["requests"] == 1
        assert tele["npu_calls"] == 1
        assert tele["tier_counts"]["coding"] == 1


def test_multimodal_presplice_and_kv_eviction_wired_with_bypass_headers(tmp_path: Path):
    seen: list[dict[str, Any]] = []
    sock_path = tmp_path / "hailo-hub.sock"

    class _MockMmHub(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
            if self.path == "/v1/audio/transcriptions":
                body = json.dumps({"text": "check the turbine pressure"}).encode()
            else:
                body = json.dumps({"error": "unexpected"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with (
        _UnifiedMockHailoHub(sock_path) as hub,
        _serve_http(_MockMmHub) as (_, p_mm),
        _serve_http(_make_backend_handler("compact", seen)) as (_, p_compact),
        _serve_http(_make_backend_handler("flagship", seen)) as (_, p_flagship),
    ):
        cfg = _two_model_config(p_compact, p_flagship)
        mm = NpuMultimodalPreSplice(hub_url=f"http://127.0.0.1:{p_mm}", enabled=True)
        kv = NpuSparseKvCompactor(
            hub_sock=os.fspath(sock_path),
            enabled=True,
            min_chars=8000,
            keep_ratio=0.35,
            sink_pages=2,
            recent_pages=4,
        )
        mesh = fleet_mesh.FleetMeshRouter(cfg, npu_multimodal=mm, npu_kv_compactor=kv)

        # 1. Invention #3: audio pre-splice rewrites payload + sets header; bypass header skips it.
        audio_b64 = base64.b64encode(b"RIFFmockwavbytes").decode("ascii")
        mm_body = {
            "model": "compact-4b",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Respond:"},
                        {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
                    ],
                }
            ],
        }
        reply, hdrs = mesh.complete_chat(mm_body)
        assert hdrs["X-Splice-NPU-Presplice"] == "1"
        assert "check the turbine pressure" in seen[-1]["body"]["messages"][0]["content"]
        assert reply["splice_mesh"]["npu_presplice"]["audio_parts"] == 1

        _r2, hdrs_mm_off = mesh.complete_chat(mm_body, headers={"X-Splice-NPU-Multimodal": "0"})
        assert "X-Splice-NPU-Presplice" not in hdrs_mm_off
        assert isinstance(seen[-1]["body"]["messages"][0]["content"], list)

        # 2. Invention #1: short prompt bypasses; long prompt compacts and preserves sink + needle + recent.
        short_body = {"model": "compact-4b", "messages": [{"role": "user", "content": "Short question."}]}
        _, hdrs_short = mesh.complete_chat(short_body)
        assert "X-Splice-NPU-KV-Evicted" not in hdrs_short

        filler_pages = [
            f"Paragraph {i}: routine archived telemetry log line discussing ordinary background weather patterns "
            + ("background filler text " * 14)
            for i in range(28)
        ]
        filler_pages[0] = "SINK_OPENING_SYSTEM_RULES: Always verify calibration constants before answering."
        filler_pages[12] = (
            "NEEDLE_FACT: The zephyr_quantum_valve target pressure is exactly 417.5 kPa under nominal load."
        )
        filler_pages[-1] = "RECENT_TAIL_CONTEXT: Please inspect the reading above."
        long_text = "\n\n".join(filler_pages)
        assert len(long_text) > 8000

        long_body = {
            "model": "compact-4b",
            "messages": [
                {"role": "system", "content": long_text},
                {"role": "user", "content": "What is the zephyr_quantum_valve target pressure?"},
            ],
        }
        orig_long = copy.deepcopy(long_body)
        reply_kv, hdrs_kv = mesh.complete_chat(long_body)
        assert long_body == orig_long  # caller body never mutated
        assert "X-Splice-NPU-KV-Evicted" in hdrs_kv
        sent_sys = seen[-1]["body"]["messages"][0]["content"]
        assert len(sent_sys) < len(long_text)
        assert "SINK_OPENING_SYSTEM_RULES" in sent_sys
        assert "RECENT_TAIL_CONTEXT" in sent_sys
        assert "zephyr_quantum_valve" in sent_sys
        assert reply_kv["splice_mesh"]["npu_kv_evict"]["backend"] == "hailo-hub"
        assert any(slot == CODA_KV_SLOT for slot, _ in hub.calls)

        # Bypass via X-Splice-Sparse-KV: 0 sends full uncompacted prompt.
        _, hdrs_kv_off = mesh.complete_chat(long_body, headers={"X-Splice-Sparse-KV": "0"})
        assert "X-Splice-NPU-KV-Evicted" not in hdrs_kv_off
        assert seen[-1]["body"]["messages"][0]["content"] == long_text

        # Force via X-Splice-Sparse-KV: 1 compacts even below min_chars.
        med_text = "\n\n".join(filler_pages[:10])
        assert len(med_text) < 8000
        med_body = {
            "model": "compact-4b",
            "messages": [{"role": "user", "content": med_text}],
        }
        _, hdrs_kv_force = mesh.complete_chat(med_body, headers={"X-Splice-Sparse-KV": "1"})
        assert "X-Splice-NPU-KV-Evicted" in hdrs_kv_force


def test_watchdog_greedy_guard_and_non_greedy_bounded_recovery(tmp_path: Path):
    seen: list[dict[str, Any]] = []
    sock_path = tmp_path / "hailo-hub.sock"
    with (
        _UnifiedMockHailoHub(sock_path) as hub,
        _serve_http(_make_backend_handler("compact", seen, spiral_unless_penalized=True)) as (_, p_compact),
        _serve_http(_make_backend_handler("flagship", seen, spiral_unless_penalized=False)) as (_, p_flagship),
    ):
        cfg = _two_model_config(p_compact, p_flagship)
        wd = NpuStreamWatchdog(hub_sock=os.fspath(sock_path), enabled=True, check_every=8, min_streak=2)
        mesh = fleet_mesh.FleetMeshRouter(cfg, npu_watchdog=wd)

        # 1. Strict 0-ULP greedy guard: temperature=0 (and omitted temp with top_p=0) NEVER aborts or retries.
        assert is_greedy_request({"temperature": 0}) is True
        assert is_greedy_request({"temperature": 0.0}) is True
        assert is_greedy_request({"top_p": 0}) is True
        assert is_greedy_request({"temperature": 0.7}) is False

        greedy_body = {"model": "compact-4b", "temperature": 0.0, "messages": [{"role": "user", "content": "Go"}]}
        seen_before = len(seen)
        g_reply, g_hdrs = mesh.complete_chat(greedy_body)
        assert "X-Splice-NPU-Watchdog-Recovered" not in g_hdrs
        assert len(seen) == seen_before + 1  # single call, no retry
        assert seen[-1]["body"]["stream"] is False
        assert "loop alpha beta" in g_reply["choices"][0]["message"]["content"]
        assert wd.telemetry()["greedy_bypassed"] == 1

        # 2. Bypass header X-Splice-NPU-Watchdog: 0 also leaves non-greedy untouched.
        sample_body = {"model": "compact-4b", "temperature": 0.7, "messages": [{"role": "user", "content": "Go"}]}
        seen_before = len(seen)
        _, off_hdrs = mesh.complete_chat(sample_body, headers={"X-Splice-NPU-Watchdog": "0"})
        assert "X-Splice-NPU-Watchdog-Recovered" not in off_hdrs
        assert len(seen) == seen_before + 1

        # 3. Non-greedy buffered complete_chat: catches spiral mid-stream on tier2_temporal_arbiter & recovers once!
        seen_before = len(seen)
        rec_reply, rec_hdrs = mesh.complete_chat(sample_body)
        assert rec_hdrs["X-Splice-NPU-Watchdog-Recovered"] == "1"
        assert rec_reply["choices"][0]["message"]["content"] == "reply-from-compact"
        assert rec_reply["splice_mesh"]["watchdog"]["recovered"] is True
        assert len(seen) == seen_before + 2  # initial spiraling stream + 1 bounded recovery retry
        assert seen[-1]["body"]["frequency_penalty"] >= 0.45
        assert seen[-1]["body"]["repetition_penalty"] >= 1.15
        assert any(slot == ARBITER_SLOT for slot, _ in hub.calls)

        # 4. Non-greedy stream_chat:
        #    (a) When the very first chunk triggers before any content was yielded, 1 bounded recovery runs cleanly.
        seen_before = len(seen)
        s_hdrs, gen = mesh.stream_chat({**sample_body, "stream": True})
        assert s_hdrs["X-Splice-Mesh-Endpoint"] == "ep-compact"
        assert s_hdrs["X-Splice-NPU-Watchdog"] == "active"
        streamed = b"".join(gen)
        assert b": splice-watchdog-recovered" in streamed
        assert b"clean-compact-part1" in streamed
        assert b"[DONE]" in streamed
        assert len(seen) == seen_before + 2

        wd_tele = wd.telemetry()
        assert wd_tele["npu_calls"] >= 2
        assert wd_tele["spirals_detected"] >= 2
        assert wd_tele["recoveries_succeeded"] >= 2


def test_review_regressions_all_seven_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # --- Fix #3: from_env_defaults with empty env succeeds even when numpy is unavailable ---
    cfg_stub = _two_model_config(18001, 18002)
    monkeypatch.setitem(__import__("sys").modules, "numpy", None)
    monkeypatch.delitem(__import__("sys").modules, "hccomposer.npu_router", raising=False)
    monkeypatch.delitem(__import__("sys").modules, "hccomposer.npu_control", raising=False)
    mesh_no_np = fleet_mesh.FleetMeshRouter.from_env_defaults(cfg_stub, env={})
    assert mesh_no_np.npu_router is None and mesh_no_np.npu_watchdog is None
    monkeypatch.undo()

    # --- Fix #6: Greedy guard catches top_k==1, do_sample=False, temperature<=0, top_p<=0 ---
    assert is_greedy_request({"top_k": 1, "temperature": 0.7}) is True
    assert is_greedy_request({"do_sample": False, "temperature": 0.7}) is True
    assert is_greedy_request({"temperature": -0.1}) is True
    assert is_greedy_request({"temperature": 0.7, "top_p": 0.0}) is True
    assert is_greedy_request({"top_p": -0.2}) is True
    assert is_greedy_request({"temperature": 0.7, "top_k": 40}) is False
    assert is_greedy_request({"temperature": 0.7, "top_k": 0}) is False

    # --- Fix #5: KV eviction NEVER deletes the final query page even when recent_pages=0 & keep_ratio=0.01 ---
    kv = NpuSparseKvCompactor(
        hub_sock=os.fspath(tmp_path / "absent.sock"),
        enabled=True,
        min_chars=100,
        keep_ratio=0.01,
        sink_pages=0,
        recent_pages=0,
    )
    pages = [f"Cold filler block {i} " + ("alpha beta gamma " * 20) for i in range(12)]
    pages[-1] = "FINAL_QUERY_SENTINEL: What is the exact calibration checksum?"
    prompt_body = {"model": "compact-4b", "prompt": "\n\n".join(pages)}
    rewritten, kv_stats = kv.compact_request(prompt_body)
    assert kv_stats["evicted"] is True
    assert "FINAL_QUERY_SENTINEL" in rewritten["prompt"]

    # Direct evict_pages() also unconditionally preserves the final query page (n_pages - 1).
    direct_feats = np.zeros((4, CODA_KV_FEAT_DIM), dtype=np.float32)
    direct_feats[0, 16] = 5.0
    direct_res = kv.evict_pages(direct_feats, keep_ratio=0.01, sink_pages=1, recent_pages=0)
    assert direct_res["keep_mask"] == [True, False, False, True]

    # --- Fix #7: Invalid tree candidate entries & overflowing ints (10**400) raise ValueError (HTTP 400) ---
    pruner = NpuTreePrunerClient(hub_sock=os.fspath(tmp_path / "absent.sock"))
    for bad in (
        [None],
        [123],
        ["bad"],
        [[1, 2]],
        [object()],
        [{"branch_id": True}],
        [{"branch_id": 0, "log_prob": 10**400}],
    ):
        with pytest.raises(ValueError):
            pruner.prune(bad, keep_k=2)

    # Also check emitted-output detection for tool_calls / function_call SSE frames.
    assert fleet_mesh._frame_has_output_payload(
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1"}]}}]}
    ) is True
    assert fleet_mesh._frame_has_output_payload(
        {"choices": [{"delta": {"function_call": {"name": "fn"}}}]}
    ) is True
    assert fleet_mesh._frame_has_output_payload({"choices": [{"delta": {"role": "assistant"}}]}) is False

    # --- Fix #4 (SSE assembler): _assemble_from_sse preserves tool_calls, reasoning_content, usage ---
    assembled = fleet_mesh._assemble_from_sse(
        [
            {
                "id": "chatcmpl-tc",
                "model": "compact-4b",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "reasoning_content": "thinking ",
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "lookup", "arguments": '{"k":'},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": "chatcmpl-tc",
                "model": "compact-4b",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [{"index": 0, "function": {"arguments": '"v"}'}}],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12},
            },
        ],
        "/v1/chat/completions",
        "compact-4b",
    )
    assert assembled["choices"][0]["message"]["reasoning_content"] == "thinking "
    assert assembled["choices"][0]["message"]["tool_calls"] == [
        {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": '{"k":"v"}'}}
    ]
    assert assembled["usage"]["total_tokens"] == 12

    # --- Fixes #1, #2, #4 (live HTTP router behavior) ---
    calls_primary: list[dict[str, Any]] = []
    calls_peer: list[dict[str, Any]] = []

    class _PrimaryHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            calls_primary.append(req)
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                # First chunk has normal prose (or tool_calls when requested) so it streams first;
                # subsequent chunks spiral.
                first_delta: dict[str, Any] = (
                    {
                        "role": "assistant",
                        "tool_calls": [{"index": 0, "id": "call_s1", "type": "function", "function": {"name": "go"}}],
                    }
                    if req.get("tools")
                    else {"role": "assistant", "content": "Normal opening words "}
                )
                chunks: list[dict[str, Any]] = [
                    first_delta,
                    {"content": "repeat one two three four repeat one two three four repeat one two three four "},
                    {"content": "repeat one two three four repeat one two three four repeat one two three four "},
                ]
                for delta in chunks:
                    frame = {
                        "id": "chatcmpl-stream-spiral",
                        "object": "chat.completion.chunk",
                        "model": req.get("model", "compact-4b"),
                        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                    }
                    try:
                        self.wfile.write(b"data: " + json.dumps(frame).encode() + b"\n\n")
                        self.wfile.flush()
                    except OSError:
                        return
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    return
                return

            # Buffered structured JSON response carrying tool_calls, logprobs, and n=2 choices.
            choices = [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {"id": "call_x", "type": "function", "function": {"name": "ping", "arguments": "{}"}}
                        ],
                    },
                    "logprobs": {"content": [{"token": "ok", "logprob": -0.01}]},
                    "finish_reason": "tool_calls",
                }
            ]
            if int(req.get("n", 1) or 1) > 1:
                choices.append(
                    {
                        "index": 1,
                        "message": {"role": "assistant", "content": "second choice"},
                        "finish_reason": "stop",
                    }
                )
            raw = json.dumps(
                {"id": "chatcmpl-native", "object": "chat.completion", "model": req["model"], "choices": choices}
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    class _FailingPeerHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            calls_peer.append(json.loads(self.rfile.read(n).decode("utf-8")))
            raw = b'{"error":"peer busy"}'
            self.send_response(503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    sock_path = tmp_path / "hailo-hub.sock"
    with (
        _UnifiedMockHailoHub(sock_path) as _hub,
        _serve_http(_PrimaryHandler) as (_, p_primary),
        _serve_http(_FailingPeerHandler) as (_, p_peer),
    ):
        cfg = fleet_mesh.FleetMeshConfig(
            nodes=(
                fleet_mesh.MeshNode(
                    id="local-node",
                    role="primary",
                    local=True,
                    chip="Primary",
                    ram_bytes=64 << 30,
                    links=(
                        fleet_mesh.MeshLink(
                            name="lo", kind="loopback", host="127.0.0.1", rtt_ms=0.1, up_Bps=1e9, down_Bps=1e9
                        ),
                    ),
                ),
                fleet_mesh.MeshNode(
                    id="peer-node",
                    role="peer",
                    local=False,
                    chip="Peer",
                    ram_bytes=128 << 30,
                    links=(
                        fleet_mesh.MeshLink(
                            name="tb4", kind="thunderbolt", host="127.0.0.1", rtt_ms=0.3, up_Bps=2e9, down_Bps=2e9
                        ),
                        fleet_mesh.MeshLink(
                            name="lan", kind="10gbe", host="127.0.0.1", rtt_ms=0.8, up_Bps=1e9, down_Bps=1e9
                        ),
                    ),
                ),
            ),
            endpoints=(
                fleet_mesh.MeshEndpoint(
                    id="ep-primary",
                    node_id="local-node",
                    port=p_primary,
                    models=("shared-model",),
                    roles=frozenset({"chat"}),
                ),
                fleet_mesh.MeshEndpoint(
                    id="ep-peer",
                    node_id="peer-node",
                    port=p_peer,
                    models=("shared-model",),
                    roles=frozenset({"chat", "spillover"}),
                ),
            ),
        )
        wd = NpuStreamWatchdog(hub_sock=os.fspath(sock_path), enabled=True, check_every=8, min_streak=2)
        mesh = fleet_mesh.FleetMeshRouter(cfg, npu_watchdog=wd)

        # Fix #1: Streaming spiral AFTER first content chunk emitted cleanly terminates (no second answer spliced!).
        calls_primary.clear()
        calls_peer.clear()
        _sh, gen = mesh.stream_chat(
            {
                "model": "shared-model",
                "temperature": 0.7,
                "stream": True,
                "messages": [{"role": "user", "content": "x"}],
            }
        )
        raw_sse = b"".join(gen)
        assert b"Normal opening words" in raw_sse
        assert b": splice-watchdog-aborted" in raw_sse
        assert b": splice-watchdog-recovered" not in raw_sse
        assert b'"finish_reason": "stop"' in raw_sse or b'"finish_reason":"stop"' in raw_sse
        assert raw_sse.rstrip().endswith(b"data: [DONE]")
        assert len(calls_primary) == 1
        assert len(calls_peer) == 0
        assert wd.telemetry()["aborted_streams"] == 1

        # Fix #1b: Streaming spiral AFTER a tool_calls chunk (zero text emitted) ALSO aborts cleanly (never splices!).
        calls_primary.clear()
        calls_peer.clear()
        _sh_tc, gen_tc = mesh.stream_chat(
            {
                "model": "shared-model",
                "temperature": 0.7,
                "stream": True,
                "tools": [{"type": "function", "function": {"name": "go"}}],
                "messages": [{"role": "user", "content": "x"}],
            }
        )
        raw_sse_tc = b"".join(gen_tc)
        assert b"call_s1" in raw_sse_tc
        assert b": splice-watchdog-aborted" in raw_sse_tc
        assert b": splice-watchdog-recovered" not in raw_sse_tc
        assert len(calls_primary) == 1
        assert len(calls_peer) == 0
        assert wd.telemetry()["aborted_streams"] == 2

        # Fix #4: Buffered tools / logprobs / n>1 bypass internal SSE and preserve native JSON fields untouched.
        for extra in (
            {"tools": [{"type": "function", "function": {"name": "ping"}}]},
            {"logprobs": True},
            {"n": 2},
        ):
            calls_primary.clear()
            reply, _ = mesh.complete_chat(
                {
                    "model": "shared-model",
                    "temperature": 0.7,
                    "messages": [{"role": "user", "content": "call ping"}],
                    **extra,
                }
            )
            assert len(calls_primary) == 1
            assert calls_primary[0]["stream"] is False
            assert reply["choices"][0]["message"]["tool_calls"][0]["id"] == "call_x"
            assert reply["choices"][0]["logprobs"]["content"][0]["token"] == "ok"
            if extra.get("n") == 2:
                assert len(reply["choices"]) == 2

        # Fix #2: Buffered watchdog recovery is strictly capped at 1 single attempt (even with 2 links + primary).
        calls_primary.clear()
        calls_peer.clear()
        with pytest.raises(fleet_mesh.MeshError) as exc_info:
            mesh.complete_chat(
                {"model": "shared-model", "temperature": 0.7, "messages": [{"role": "user", "content": "go"}]}
            )
        assert exc_info.value.status == 502
        assert len(calls_primary) == 1  # initial spiraling stream only
        assert len(calls_peer) == 1  # strictly 1 recovery attempt (not 2 links + primary retry)


def test_mesh_server_npu_endpoints_and_ready_healthcheck(tmp_path: Path):
    seen: list[dict[str, Any]] = []
    sock_path = tmp_path / "hailo-hub.sock"
    with (
        _UnifiedMockHailoHub(sock_path) as hub,
        _serve_http(_make_backend_handler("compact", seen)) as (_, p_compact),
        _serve_http(_make_backend_handler("flagship", seen)) as (_, p_flagship),
    ):
        cfg = _two_model_config(p_compact, p_flagship)
        mesh = fleet_mesh.FleetMeshRouter(
            cfg,
            npu_router=NpuFleetRouter(hub_sock=os.fspath(sock_path), hub_http_url="http://127.0.0.1:1"),
            npu_kv_compactor=NpuSparseKvCompactor(hub_sock=os.fspath(sock_path)),
            npu_tree_pruner=NpuTreePrunerClient(hub_sock=os.fspath(sock_path)),
            npu_watchdog=NpuStreamWatchdog(hub_sock=os.fspath(sock_path)),
        )
        with fleet_mesh.make_mesh_server(mesh, "127.0.0.1", 0) as server:
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{port}"
            try:
                # 1. /v1/splice/ready returns 200 when healthy endpoints exist.
                code, _, ready_doc = _http_json(f"{base}/v1/splice/ready")
                assert code == 200
                assert ready_doc["ready"] is True
                assert "ep-compact" in ready_doc["endpoints_ready"]

                # 2. POST /v1/npu/prune_tree runs draft_tree_pruner + parent-closure.
                candidates = [
                    {
                        "branch_id": 0, "parent_id": None, "token_id": 10,
                        "source": "mtp", "log_prob": -0.2, "depth": 0,
                    },
                    {
                        "branch_id": 1, "parent_id": None, "token_id": 11,
                        "source": "ngram", "log_prob": -2.5, "depth": 0,
                    },
                    {
                        "branch_id": 2,
                        "parent_id": 0,
                        "token_id": 12,
                        "source": "dflash2",
                        "log_prob": -0.1,
                        "depth": 1,
                        "parent_score": -0.2,
                    },
                    {
                        "branch_id": 3,
                        "parent_id": 2,
                        "token_id": 13,
                        "source": "convcache",
                        "log_prob": -0.05,
                        "depth": 2,
                        "parent_score": -0.3,
                    },
                    {
                        "branch_id": 4,
                        "parent_id": 1,
                        "token_id": 14,
                        "source": "ngram",
                        "log_prob": -3.0,
                        "depth": 1,
                        "parent_score": -2.5,
                    },
                ]
                code, _, prune_doc = _http_json(
                    f"{base}/v1/npu/prune_tree",
                    method="POST",
                    body={"candidates": candidates, "keep_k": 3, "context_entropy": 1.1, "accept_ema": 0.7},
                )
                assert code == 200
                assert prune_doc["backend"] == "hailo-hub"
                assert len(prune_doc["kept_ids"]) == 3
                kept_set = set(prune_doc["kept_ids"])
                for node in prune_doc["kept"]:
                    if node["parent_id"] is not None:
                        assert node["parent_id"] in kept_set
                assert any(slot == TREE_PRUNER_SLOT for slot, _ in hub.calls)

                # 3. POST /v1/npu/evict_kv runs coda_kv_scorer + sink/recent protection.
                rng = np.random.default_rng(99)
                feats = rng.uniform(0.0, 1.0, (24, CODA_KV_FEAT_DIM)).astype(np.float32)
                code, _, evict_doc = _http_json(
                    f"{base}/v1/npu/evict_kv",
                    method="POST",
                    body={"page_features": feats.tolist(), "keep_ratio": 0.5, "sink_pages": 2, "recent_pages": 4},
                )
                assert code == 200
                assert evict_doc["backend"] == "hailo-hub"
                assert evict_doc["n_pages"] == 24
                assert evict_doc["kept_pages"] == 12
                assert evict_doc["evicted_pages"] == 12
                assert all(idx in evict_doc["hot_indices"] for idx in (0, 1, 20, 21, 22, 23))

                # 4. Invalid candidates & overflowing ints on POST /v1/npu/prune_tree return HTTP 400 cleanly.
                code, _, _ = _http_json(
                    f"{base}/v1/npu/prune_tree",
                    method="POST",
                    body={"candidates": [None]},
                )
                assert code == 400
                code_ovf, _, _ = _http_json(
                    f"{base}/v1/npu/prune_tree",
                    method="POST",
                    body={"candidates": [{"branch_id": 0, "log_prob": 10**400}]},
                )
                assert code_ovf == 400

                # 5. GET /v1/npu/status returns live counters for all NPU inventions.
                code, _, status_doc = _http_json(f"{base}/v1/npu/status")
                assert code == 200
                assert set(status_doc) == {
                    "router",
                    "multimodal",
                    "kv_evict",
                    "tree_pruner",
                    "watchdog",
                    "thinking_budget",
                    "prompt_shield",
                    "egress_shield",
                    "semantic_cache",
                    "tool_pruner",
                    "turn_compactor",
                    "anti_spiral",
                }
                assert status_doc["tree_pruner"]["npu_calls"] == 1
                assert status_doc["kv_evict"]["npu_calls"] == 1
                assert status_doc["multimodal"] == {"enabled": False}
            finally:
                server.shutdown()
                t.join(timeout=2.0)


def test_frame_output_checks_all_choices_and_overflow_sampling_raises() -> None:
    assert fleet_mesh._frame_has_output_payload({"choices": [{"delta": {}}, {"delta": {"tool_calls": [{"index": 0}]}}]})
    assert not fleet_mesh._frame_has_output_payload({"choices": [{"delta": {}}, {"delta": {}}]})
    for key in ("temperature", "top_p", "top_k"):
        with pytest.raises(ValueError, match="finite"):
            is_greedy_request({key: 10**400})
    with pytest.raises(ValueError, match="finite"):
        is_greedy_request({"temperature": 0, "top_k": 10**400})
    with pytest.raises(ValueError, match="finite"):
        is_greedy_request({"greedy": True, "temperature": float("inf")})
    assert fleet_mesh._body_needs_native_buffered_json({"prompt": ["first", "second"]})
    assert not fleet_mesh._body_needs_native_buffered_json({"prompt": [1, 2, 3]})

