"""Unit and front-door wiring tests for Invention #6 (NpuThinkingBudgetPredictor)."""

from __future__ import annotations

import copy
import http.server
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hccomposer import fleet_mesh
from hccomposer.npu_router import CMD_INFER, REQ_HDR, RESP_HDR
from hccomposer.npu_thinking import (
    EFFORT_LEVELS,
    THINKING_BUDGET_SLOT,
    THINKING_FEAT_DIM,
    NpuThinkingBudgetPredictor,
    caller_set_thinking_budget,
    default_thinking_budget_weights,
    inject_thinking_decision,
    thinking_budget_mlp_forward,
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


class _MockThinkingHub:
    """Unix-socket mock speaking the 7-byte hailo-hub protocol for ``thinking_budget``."""

    def __init__(self, sock_path: Path, *, mode: str = "ok") -> None:
        self.sock_path = sock_path
        self.mode = mode
        self.calls: list[tuple[str, int]] = []
        self._weights = default_thinking_budget_weights()
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if sock_path.exists():
            sock_path.unlink()
        self._srv.bind(os.fspath(sock_path))
        self._srv.listen(8)
        self._srv.settimeout(0.1)
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> _MockThinkingHub:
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
                if cmd != CMD_INFER:
                    err = b"bad cmd"
                    conn.sendall(RESP_HDR.pack(1, len(err), 0) + err)
                    continue
                self.calls.append((slot, payload_len))
                if self.mode == "error":
                    err = b"hub fault"
                    conn.sendall(RESP_HDR.pack(2, len(err), 0) + err)
                    continue
                if self.mode == "nan":
                    bad = np.array([float("nan"), 0.0, 0.0, 0.0], dtype="<f4").tobytes()
                    conn.sendall(RESP_HDR.pack(0, len(bad), 100) + bad)
                    continue
                feat = np.frombuffer(payload, dtype="<f4").reshape(THINKING_FEAT_DIM)
                logits = thinking_budget_mlp_forward(feat, self._weights).astype("<f4").tobytes()
                conn.sendall(RESP_HDR.pack(0, len(logits), 390) + logits)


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


def _make_capture_backend(seen: list[dict[str, Any]]) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/health":
                data = json.dumps({"status": "ok"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            body = json.loads(raw.decode("utf-8"))
            seen.append({"path": self.path, "body": body})
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if self.path == "/v1/completions":
                    chunk = {
                        "id": "cmpl-1",
                        "object": "text_completion",
                        "model": body["model"],
                        "choices": [{"index": 0, "text": "Lisbon", "finish_reason": "stop"}],
                    }
                else:
                    chunk = {
                        "id": "chatcmpl-1",
                        "object": "chat.completion.chunk",
                        "model": body["model"],
                        "choices": [{"index": 0, "delta": {"content": "Lisbon"}, "finish_reason": "stop"}],
                    }
                self.wfile.write(b"data: " + json.dumps(chunk).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return
            if self.path == "/v1/completions":
                reply = {
                    "id": "cmpl-1",
                    "object": "text_completion",
                    "model": body["model"],
                    "choices": [{"index": 0, "text": "Lisbon", "finish_reason": "stop"}],
                }
            else:
                reply = {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "model": body["model"],
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": "Lisbon"}, "finish_reason": "stop"}
                    ],
                }
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            pass

    return Handler


def _single_endpoint_config(port: int) -> fleet_mesh.FleetMeshConfig:
    return fleet_mesh.FleetMeshConfig(
        nodes=(
            fleet_mesh.MeshNode(
                id="node-1",
                role="primary",
                local=True,
                chip="Primary",
                ram_bytes=128 << 30,
                links=(
                    fleet_mesh.MeshLink(
                        name="lo", kind="loopback", host="127.0.0.1", rtt_ms=0.1, up_Bps=1e9, down_Bps=1e9
                    ),
                ),
            ),
        ),
        endpoints=(
            fleet_mesh.MeshEndpoint(
                id="ep-reason",
                node_id="node-1",
                port=port,
                models=("reasoning-model",),
                roles=frozenset({"chat"}),
            ),
        ),
    )


def _http_json(url: str, *, payload: dict[str, Any] | None = None, headers: dict[str, str] | None = None):
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=req_headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return resp.status, {k: v for k, v in resp.headers.items()}, json.loads(resp.read().decode())


def test_from_env_and_no_numpy_guard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert NpuThinkingBudgetPredictor.from_env({}) is None
    assert NpuThinkingBudgetPredictor.from_env({"SPLICE_NPU_THINKING_BUDGET": "0"}) is None

    sock = os.fspath(tmp_path / "hub.sock")
    pred = NpuThinkingBudgetPredictor.from_env(
        {
            "SPLICE_NPU_THINKING_BUDGET": "1",
            "SPLICE_HAILO_HUB_SOCK": sock,
            "SPLICE_NPU_THINKING_TIMEOUT_MS": "150",
        }
    )
    assert pred is not None
    assert pred.hub_sock == sock
    assert pred.slot == THINKING_BUDGET_SLOT
    assert pred.timeout_s == pytest.approx(0.15)

    # Invalid / out-of-range timeout or oversized slot falls back safely to defaults (no OverflowError).
    for bad_timeout in ("1e33", "0", "-5", "nan", "not-a-number"):
        pred_fb = NpuThinkingBudgetPredictor.from_env(
            {"SPLICE_NPU_THINKING_BUDGET": "1", "SPLICE_NPU_THINKING_TIMEOUT_MS": bad_timeout}
        )
        assert pred_fb is not None
        assert pred_fb.timeout_s == pytest.approx(0.25)

    pred_huge_slot = NpuThinkingBudgetPredictor.from_env(
        {"SPLICE_NPU_THINKING_BUDGET": "1", "SPLICE_NPU_THINKING_SLOT": "x" * 65536}
    )
    assert pred_huge_slot is not None
    assert pred_huge_slot.slot == THINKING_BUDGET_SLOT

    # Direct constructor clamps oversized timeout and fails open on 65,536-byte slot without struct.error.
    pred_clamped = NpuThinkingBudgetPredictor(hub_sock=sock, timeout_s=1e33)
    assert pred_clamped.timeout_s == pytest.approx(60.0)
    dec_clamped = pred_clamped.predict("What is the capital of Portugal?")
    assert dec_clamped.source == "cpu" and dec_clamped.effort == "minimal"

    pred_bad_slot = NpuThinkingBudgetPredictor(hub_sock=sock, slot="x" * 65536)
    dec_bad_slot = pred_bad_slot.predict("What is the capital of Portugal?")
    assert dec_bad_slot.source == "cpu" and dec_bad_slot.effort == "minimal"

    # Consecutive newlines must not trigger quadratic regex backtracking (<50 ms for 8,000 newlines).
    from hccomposer.npu_thinking import featurize_thinking_prompt

    t0 = time.perf_counter()
    feat_nl = featurize_thinking_prompt("\n" * 8000)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert feat_nl.shape == (THINKING_FEAT_DIM,) and np.isfinite(feat_nl).all()
    assert elapsed_ms < 50.0, f"expected <50 ms for 8000 newlines, got {elapsed_ms:.2f} ms"

    # Pure stdlib guard: from_env_defaults with empty env never imports numpy or npu_thinking.
    cfg = _single_endpoint_config(18001)
    monkeypatch.setitem(sys.modules, "numpy", None)
    monkeypatch.delitem(sys.modules, "hccomposer.npu_thinking", raising=False)
    mesh = fleet_mesh.FleetMeshRouter.from_env_defaults(cfg, env={})
    assert mesh.npu_thinking_budget is None
    assert "hccomposer.npu_thinking" not in sys.modules


def test_apply_to_request_preserves_caller_fields_and_never_mutates(tmp_path: Path):
    sock_path = tmp_path / "hub.sock"
    with _MockThinkingHub(sock_path) as hub:
        pred = NpuThinkingBudgetPredictor(hub_sock=os.fspath(sock_path))

        # 1. Minimal prompt -> effort=minimal, enable_thinking=False, caller body untouched.
        body_min = {
            "model": "reasoning-model",
            "messages": [{"role": "user", "content": "What is the capital of Portugal?"}],
            "chat_template_kwargs": {"add_generation_prompt": True},
        }
        snap_min = copy.deepcopy(body_min)
        out_min, dec_min = pred.apply_to_request(body_min)
        assert body_min == snap_min
        assert dec_min is not None
        assert dec_min.source == "npu"
        assert dec_min.effort == "minimal"
        assert dec_min.enable_thinking is False
        assert out_min["reasoning_effort"] == "minimal"
        assert out_min["chat_template_kwargs"] == {
            "add_generation_prompt": True,
            "enable_thinking": False,
        }

        # 2. High prompt -> effort=high, enable_thinking=True.
        body_high = {
            "model": "reasoning-model",
            "messages": [
                {
                    "role": "user",
                    "content": "Prove by strong induction that every integer n >= 2 factors uniquely into primes.",
                }
            ],
        }
        out_high, dec_high = pred.apply_to_request(body_high)
        assert dec_high is not None and dec_high.effort == "high" and dec_high.enable_thinking is True
        assert out_high["reasoning_effort"] == "high"
        assert out_high["chat_template_kwargs"] == {"enable_thinking": True}
        assert "reasoning_effort" not in body_high

        # 3. Caller explicitly sets reasoning_effort -> preserved untouched, no NPU call.
        calls_before = len(hub.calls)
        body_caller_eff = {
            "model": "reasoning-model",
            "reasoning_effort": "high",
            "messages": [{"role": "user", "content": "What is the capital of Portugal?"}],
        }
        out_c1, dec_c1 = pred.apply_to_request(body_caller_eff)
        assert dec_c1 is None
        assert out_c1 is body_caller_eff
        assert len(hub.calls) == calls_before

        # 4. Caller explicitly sets chat_template_kwargs.enable_thinking -> preserved untouched.
        body_caller_ctk = {
            "model": "reasoning-model",
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "Prove Fermat little theorem by induction."}],
        }
        out_c2, dec_c2 = pred.apply_to_request(body_caller_ctk)
        assert dec_c2 is None
        assert out_c2 is body_caller_ctk
        assert len(hub.calls) == calls_before

        # 5. Optional None fields (OpenAI SDK defaults) are treated as unset, and overflowing ints never crash.
        assert caller_set_thinking_budget({"reasoning_effort": None, "chat_template_kwargs": None}) is False
        assert caller_set_thinking_budget({"reasoning_effort": "low"}) is True
        assert caller_set_thinking_budget({"chat_template_kwargs": {"enable_thinking": False}}) is True
        out_ovf, dec_ovf = pred.apply_to_request(
            {
                "model": "reasoning-model",
                "max_tokens": 10**400,
                "messages": [{"role": "user", "content": "What is the capital of Portugal?"}],
            }
        )
        assert dec_ovf is not None and dec_ovf.effort == "minimal"
        assert out_ovf["reasoning_effort"] == "minimal"

        tele = pred.telemetry()
        assert tele["requests"] == 3
        assert tele["npu_calls"] == 3
        assert tele["cpu_fallbacks"] == 0
        assert tele["caller_preserved"] == 2
        assert tele["effort_counts"]["minimal"] == 2
        assert tele["effort_counts"]["high"] == 1


def test_fail_open_cpu_fallback_on_hub_faults(tmp_path: Path):
    for mode in ("missing", "error", "nan"):
        if mode == "missing":
            pred = NpuThinkingBudgetPredictor(hub_sock=os.fspath(tmp_path / "absent.sock"))
            dec = pred.predict("Write a Python function to merge overlapping intervals with pytest unit tests.")
            assert dec.source == "cpu"
            assert dec.effort == "medium"
            assert dec.enable_thinking is True
            assert pred.telemetry()["cpu_fallbacks"] == 1
        else:
            sock = tmp_path / f"hub-{mode}.sock"
            with _MockThinkingHub(sock, mode=mode):
                pred = NpuThinkingBudgetPredictor(hub_sock=os.fspath(sock))
                dec = pred.predict("What is the capital of Portugal?")
                assert dec.source == "cpu"
                assert dec.effort == "minimal"
                assert pred.telemetry()["cpu_fallbacks"] == 1


def test_fleet_mesh_frontdoor_buffered_streaming_bypass_and_status(tmp_path: Path):
    seen: list[dict[str, Any]] = []
    sock_path = tmp_path / "hailo-hub.sock"
    with (
        _MockThinkingHub(sock_path) as hub,
        _serve_http(_make_capture_backend(seen)) as (_, backend_port),
    ):
        cfg = _single_endpoint_config(backend_port)
        predictor = NpuThinkingBudgetPredictor(hub_sock=os.fspath(sock_path))
        mesh = fleet_mesh.FleetMeshRouter(cfg, npu_thinking_budget=predictor)
        srv = fleet_mesh.make_mesh_server(mesh, bind="127.0.0.1", port=0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"

            # 1. Buffered chat: simple prompt -> minimal + enable_thinking=False + header.
            code, hdrs, reply = _http_json(
                f"{base}/v1/chat/completions",
                payload={
                    "model": "reasoning-model",
                    "messages": [{"role": "user", "content": "What is the capital of Portugal?"}],
                },
            )
            assert code == 200
            assert hdrs.get("X-Splice-NPU-Thinking-Budget") == "minimal"
            assert seen[-1]["body"]["reasoning_effort"] == "minimal"
            assert seen[-1]["body"]["chat_template_kwargs"] == {"enable_thinking": False}
            assert reply["splice_mesh"]["npu_thinking_budget"]["effort"] == "minimal"

            # 2. Streaming chat: hard proof prompt -> high + enable_thinking=True + header.
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "reasoning-model",
                        "stream": True,
                        "messages": [
                            {
                                "role": "user",
                                "content": (
                                    "Diagnose a linearizability violation in a Raft quorum under "
                                    "split-brain partitions."
                                ),
                            }
                        ],
                    }
                ).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                assert resp.status == 200
                assert resp.headers.get("X-Splice-NPU-Thinking-Budget") == "high"
                streamed = resp.read()
            assert b"[DONE]" in streamed
            assert seen[-1]["body"]["reasoning_effort"] == "high"
            assert seen[-1]["body"]["chat_template_kwargs"] == {"enable_thinking": True}

            # 3. Completions endpoint works identically.
            code, hdrs, _ = _http_json(
                f"{base}/v1/completions",
                payload={
                    "model": "reasoning-model",
                    "prompt": "Write a PostgreSQL window function query to rank orders by spend.",
                },
            )
            assert code == 200
            assert hdrs.get("X-Splice-NPU-Thinking-Budget") == "medium"
            assert seen[-1]["body"]["reasoning_effort"] == "medium"
            assert seen[-1]["body"]["chat_template_kwargs"] == {"enable_thinking": True}

            # 4. Bypass header X-Splice-NPU-Thinking-Budget: 0 skips injection completely.
            code, hdrs, _ = _http_json(
                f"{base}/v1/chat/completions",
                payload={
                    "model": "reasoning-model",
                    "messages": [{"role": "user", "content": "What is the capital of Portugal?"}],
                },
                headers={"X-Splice-NPU-Thinking-Budget": "0"},
            )
            assert code == 200
            assert "X-Splice-NPU-Thinking-Budget" not in hdrs
            assert "reasoning_effort" not in seen[-1]["body"]
            assert "chat_template_kwargs" not in seen[-1]["body"]

            # 5. Caller-supplied reasoning_effort is never overridden.
            code, hdrs, _ = _http_json(
                f"{base}/v1/chat/completions",
                payload={
                    "model": "reasoning-model",
                    "reasoning_effort": "high",
                    "messages": [{"role": "user", "content": "What is the capital of Portugal?"}],
                },
            )
            assert code == 200
            assert "X-Splice-NPU-Thinking-Budget" not in hdrs
            assert seen[-1]["body"]["reasoning_effort"] == "high"
            assert "chat_template_kwargs" not in seen[-1]["body"]

            # 6. GET /v1/npu/status includes thinking_budget counters.
            code, _, status_doc = _http_json(f"{base}/v1/npu/status")
            assert code == 200
            tb_stat = status_doc["thinking_budget"]
            assert tb_stat["enabled"] is True
            assert tb_stat["requests"] == 3
            assert tb_stat["npu_calls"] == 3
            assert tb_stat["caller_preserved"] == 1
            assert tb_stat["effort_counts"] == {"minimal": 1, "low": 0, "medium": 1, "high": 1}
            assert set(tb_stat["effort_counts"]) == set(EFFORT_LEVELS)
            assert len(hub.calls) == 3
        finally:
            srv.shutdown()
            srv.server_close()


def test_family_aware_thinking_injection_llamacpp_and_tensorfold(tmp_path: Path):
    seen_llama: list[dict[str, Any]] = []
    seen_tf: list[dict[str, Any]] = []
    sock_path = tmp_path / "hailo-hub.sock"
    with (
        _MockThinkingHub(sock_path) as hub,
        _serve_http(_make_capture_backend(seen_llama)) as (_, llama_port),
        _serve_http(_make_capture_backend(seen_tf)) as (_, tf_port),
    ):
        cfg = fleet_mesh.FleetMeshConfig(
            nodes=(
                fleet_mesh.MeshNode(
                    id="node-1",
                    role="primary",
                    local=True,
                    chip="Primary",
                    ram_bytes=128 << 30,
                    links=(
                        fleet_mesh.MeshLink(
                            name="lo", kind="loopback", host="127.0.0.1", rtt_ms=0.1, up_Bps=1e9, down_Bps=1e9
                        ),
                    ),
                ),
            ),
            endpoints=(
                fleet_mesh.MeshEndpoint(
                    id="ep-llama",
                    node_id="node-1",
                    port=llama_port,
                    family="llamacpp",
                    models=("flagship-model",),
                    roles=frozenset({"chat"}),
                ),
                fleet_mesh.MeshEndpoint(
                    id="ep-tf",
                    node_id="node-1",
                    port=tf_port,
                    family="tensorfold",
                    models=("compact-model",),
                    roles=frozenset({"chat"}),
                ),
            ),
        )
        predictor = NpuThinkingBudgetPredictor(hub_sock=os.fspath(sock_path))
        mesh = fleet_mesh.FleetMeshRouter(cfg, npu_thinking_budget=predictor)
        srv = fleet_mesh.make_mesh_server(mesh, bind="127.0.0.1", port=0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"

            # llamacpp + minimal -> enable_thinking=False, NO reasoning_effort (avoids Jinja 400/500).
            code, hdrs, _ = _http_json(
                f"{base}/v1/chat/completions",
                payload={
                    "model": "flagship-model",
                    "messages": [{"role": "user", "content": "What is the capital of France?"}],
                },
            )
            assert code == 200
            assert hdrs.get("X-Splice-NPU-Thinking-Budget") == "minimal"
            assert "reasoning_effort" not in seen_llama[-1]["body"]
            assert seen_llama[-1]["body"]["chat_template_kwargs"] == {"enable_thinking": False}

            # llamacpp + high -> enable_thinking=True, NO reasoning_effort.
            code, hdrs, _ = _http_json(
                f"{base}/v1/chat/completions",
                payload={
                    "model": "flagship-model",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Diagnose a linearizability violation in a Raft quorum under split-brain.",
                        }
                    ],
                },
            )
            assert code == 200
            assert hdrs.get("X-Splice-NPU-Thinking-Budget") == "high"
            assert "reasoning_effort" not in seen_llama[-1]["body"]
            assert seen_llama[-1]["body"]["chat_template_kwargs"] == {"enable_thinking": True}

            # tensorfold + minimal -> reasoning_effort="none" + enable_thinking=False.
            code, hdrs, _ = _http_json(
                f"{base}/v1/chat/completions",
                payload={
                    "model": "compact-model",
                    "messages": [{"role": "user", "content": "What is the capital of France?"}],
                },
            )
            assert code == 200
            assert hdrs.get("X-Splice-NPU-Thinking-Budget") == "minimal"
            assert seen_tf[-1]["body"]["reasoning_effort"] == "none"
            assert seen_tf[-1]["body"]["chat_template_kwargs"] == {"enable_thinking": False}

            # tensorfold + high -> reasoning_effort="high" + enable_thinking=True.
            code, hdrs, _ = _http_json(
                f"{base}/v1/chat/completions",
                payload={
                    "model": "compact-model",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Diagnose a linearizability violation in a Raft quorum under split-brain.",
                        }
                    ],
                },
            )
            assert code == 200
            assert hdrs.get("X-Splice-NPU-Thinking-Budget") == "high"
            assert seen_tf[-1]["body"]["reasoning_effort"] == "high"
            assert seen_tf[-1]["body"]["chat_template_kwargs"] == {"enable_thinking": True}

            # Direct unit check of inject_thinking_decision preserves caller body immutability
            # and strips unset reasoning_effort (None, "", whitespace) for llamacpp.
            for unset_val in (None, "", "   "):
                orig = {"model": "m", "reasoning_effort": unset_val, "messages": [{"role": "user", "content": "hi"}]}
                snap = copy.deepcopy(orig)
                dec = predictor.predict("What is the capital of France?")
                out_llama = inject_thinking_decision(orig, dec, endpoint_family="llamacpp")
                assert orig == snap
                assert "reasoning_effort" not in out_llama
                assert out_llama["chat_template_kwargs"] == {"enable_thinking": False}
            assert len(hub.calls) == 7
        finally:
            srv.shutdown()
            srv.server_close()


def test_family_aware_failover_tensorfold_to_llamacpp_no_leak(tmp_path: Path):
    """Failover from failing tensorfold to llamacpp strips reasoning_effort on llamacpp."""
    seen_tf: list[dict[str, Any]] = []
    seen_llama: list[dict[str, Any]] = []
    sock_path = tmp_path / "hailo-hub.sock"

    class _Always503(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            data = json.dumps({"status": "ok"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            seen_tf.append(json.loads(raw.decode("utf-8")))
            self.send_response(503)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            pass

    with (
        _MockThinkingHub(sock_path) as hub,
        _serve_http(_Always503) as (_, tf_port),
        _serve_http(_make_capture_backend(seen_llama)) as (_, llama_port),
    ):
        cfg = fleet_mesh.FleetMeshConfig(
            nodes=(
                fleet_mesh.MeshNode(
                    id="node-1",
                    role="primary",
                    local=True,
                    chip="Primary",
                    ram_bytes=128 << 30,
                    links=(
                        fleet_mesh.MeshLink(
                            name="lo", kind="loopback", host="127.0.0.1", rtt_ms=0.1, up_Bps=1e9, down_Bps=1e9
                        ),
                    ),
                ),
            ),
            endpoints=(
                fleet_mesh.MeshEndpoint(
                    id="ep-tf-primary",
                    node_id="node-1",
                    port=tf_port,
                    family="tensorfold",
                    models=("shared-model",),
                    roles=frozenset({"chat"}),
                    weight_preference=1,
                ),
                fleet_mesh.MeshEndpoint(
                    id="ep-llama-fallback",
                    node_id="node-1",
                    port=llama_port,
                    family="llamacpp",
                    models=("shared-model",),
                    roles=frozenset({"chat"}),
                ),
            ),
        )
        predictor = NpuThinkingBudgetPredictor(hub_sock=os.fspath(sock_path))
        mesh = fleet_mesh.FleetMeshRouter(cfg, npu_thinking_budget=predictor)
        srv = fleet_mesh.make_mesh_server(mesh, bind="127.0.0.1", port=0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            code, hdrs, _ = _http_json(
                f"{base}/v1/chat/completions",
                payload={
                    "model": "shared-model",
                    "reasoning_effort": "  ",
                    "messages": [{"role": "user", "content": "What is the capital of France?"}],
                },
            )
            assert code == 200
            assert len(seen_tf) == 1
            assert seen_tf[0]["reasoning_effort"] == "none"
            assert seen_tf[0]["chat_template_kwargs"] == {"enable_thinking": False}
            assert hdrs.get("X-Splice-Mesh-Endpoint") == "ep-llama-fallback"
            assert hdrs.get("X-Splice-Mesh-Failover") == "ep-tf-primary@lo:503"
            assert hdrs.get("X-Splice-NPU-Thinking-Budget") == "minimal"
            assert "reasoning_effort" not in seen_llama[-1]["body"]
            assert seen_llama[-1]["body"]["chat_template_kwargs"] == {"enable_thinking": False}
            assert len(hub.calls) == 1
        finally:
            srv.shutdown()
            srv.server_close()
