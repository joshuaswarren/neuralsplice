"""Unit and front-door integration tests for Wave 9 — Invention #12 (NpuEgressShield)."""

from __future__ import annotations

import copy
import http.server
import json
import os
import socket
import struct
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
from hccomposer.npu_cache import NpuSemanticResponseCache
from hccomposer.npu_egress_shield import (
    EGRESS_DEFAULT_MODE,
    EGRESS_DEFAULT_THRESHOLD,
    EGRESS_SHIELD_MODES,
    EGRESS_SHIELD_SLOT,
    EgressShieldDecision,
    NpuEgressShield,
    redact_secret_spans,
)
from hccomposer.npu_router import CMD_INFER, REQ_HDR, RESP_HDR
from hccomposer.npu_shield import (
    PROMPT_SHIELD_SLOT,
    default_prompt_shield_weights,
    prompt_shield_mlp_forward,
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


class _MockEgressHub:
    """Unix-socket mock speaking the 7-byte hailo-hub protocol on ``prompt_shield``."""

    def __init__(self, sock_path: Path, *, force_logits: list[float] | None = None) -> None:
        self.sock_path = sock_path
        self.force_logits = force_logits
        self.calls: list[tuple[str, int]] = []
        self._weights = default_prompt_shield_weights()
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if sock_path.exists():
            sock_path.unlink()
        self._srv.bind(os.fspath(sock_path))
        self._srv.listen(16)
        self._srv.settimeout(0.1)
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> _MockEgressHub:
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
                    conn.sendall(RESP_HDR.pack(1, 7, 0) + b"bad cmd")
                    continue
                self.calls.append((slot, payload_len))
                if self.force_logits is not None:
                    out = struct.pack("<4f", *self.force_logits)
                else:
                    vec = np.frombuffer(payload, dtype="<f4")
                    out = prompt_shield_mlp_forward(vec, self._weights).astype("<f4").tobytes()
                conn.sendall(RESP_HDR.pack(0, len(out), 920) + out)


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


def _http_request(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, {k: v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, {k: v for k, v in exc.headers.items()}, exc.read()


def _single_node_cfg(port: int) -> fleet_mesh.FleetMeshConfig:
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
        ),
        endpoints=(
            fleet_mesh.MeshEndpoint(
                id="ep-primary",
                node_id="local-node",
                port=port,
                models=("demo-model",),
                roles=frozenset({"chat"}),
            ),
        ),
    )


def _make_static_backend(
    seen: list[dict[str, Any]],
    *,
    chat_reply_fn: Any,
    completion_text: str = "clean completion",
    stream_chunks_fn: Any | None = None,
):
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            seen.append({"path": self.path, "body": req})

            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                frames = stream_chunks_fn(req) if stream_chunks_fn is not None else []
                for frame in frames:
                    try:
                        self.wfile.write(b"data: " + json.dumps(frame).encode("utf-8") + b"\n\n")
                        self.wfile.flush()
                    except OSError:
                        return
                try:
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except OSError:
                    return
                return

            if self.path == "/v1/completions":
                reply = {
                    "id": "cmpl-test",
                    "object": "text_completion",
                    "model": req.get("model", "demo-model"),
                    "choices": [{"index": 0, "text": completion_text, "finish_reason": "stop"}],
                }
            else:
                reply = chat_reply_fn(req)
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return _Handler


# ------------------------------------------- Unit tests: secret-span redactor


def test_redact_aws_access_keys():
    aws_key = "AK" + "IAIOSFODNN7EXAMPLE"
    sts_key = "AS" + "IA9988776655443322"
    text = f"Primary key {aws_key} and temporary {sts_key}."
    redacted, kinds = redact_secret_spans(text)
    assert aws_key not in redacted
    assert sts_key not in redacted
    assert redacted == "Primary key [REDACTED:AWS_ACCESS_KEY] and temporary [REDACTED:AWS_ACCESS_KEY]."
    assert kinds == ["AWS_ACCESS_KEY", "AWS_ACCESS_KEY"]


@pytest.mark.parametrize(
    "token",
    [
        "sk-" + "proj-9a8b7c6d5e4f3a2b1c0d9e8f7a6b",
        "sk-" + "ant-api03-1234567890abcdefghijklmnop",
        "sk-" + "live-99887766554433221100aabbccdd",
        "sk-" + "test-11223344556677889900ffeeddcc",
        "sk_" + "live_99887766554433221100aabbccdd",
        "gh" + "p_1234567890abcdefghijklmnopqrstuv",
        "gh" + "o_abcdef1234567890abcdef1234567890",
        "github_" + "pat_11ABCDEFG0123456789_xyz987654321",
        "xox" + "b-123456789012-123456789012-abcdefghij",
        "xox" + "p-998877665544-112233445566-mnopqrstuv",
        "AI" + "zaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe",
    ],
)
def test_redact_provider_api_tokens(token: str):
    text = f"Use token {token} in header."
    redacted, kinds = redact_secret_spans(text)
    assert token not in redacted
    assert redacted == "Use token [REDACTED:API_TOKEN] in header."
    assert kinds == ["API_TOKEN"]


def test_redact_pem_private_key_blocks():
    pem_rsa = (
        "-----BEGIN " + "RSA PRIVATE KEY-----\n"
        "MIIEowIBAAKCAQEAn9syntheticKeyMaterialLine1234567890\n"
        "syntheticKeyMaterialLine2ABCDEFGHIJKLMNOPQRSTUVWXYZ\n"
        "-----END " + "RSA PRIVATE KEY-----"
    )
    pem_ec = (
        "-----BEGIN " + "EC PRIVATE KEY-----\n"
        "MHcCAQEEIPsyntheticEcMaterial9876543210\n"
        "-----END " + "EC PRIVATE KEY-----"
    )
    text = f"Key1:\n{pem_rsa}\nKey2:\n{pem_ec}\nDone."
    redacted, kinds = redact_secret_spans(text)
    assert "MIIEow" not in redacted
    assert "MHcCAQ" not in redacted
    assert redacted == "Key1:\n[REDACTED:PEM_PRIVATE_KEY]\nKey2:\n[REDACTED:PEM_PRIVATE_KEY]\nDone."
    assert kinds == ["PEM_PRIVATE_KEY", "PEM_PRIVATE_KEY"]


def test_redact_jwt_tokens():
    jwt = (
        "eyJ" + "hbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
        "eyJ" + "zdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkFsaWNlIn0."
        "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    )
    text = f"Authorization: Bearer {jwt}"
    redacted, kinds = redact_secret_spans(text)
    assert jwt not in redacted
    assert redacted == "Authorization: Bearer [REDACTED:JWT]"
    assert kinds == ["JWT"]


def test_redact_explicit_credential_assignments_preserves_key_name_and_json():
    aws_secret = "wJalrXUtnFEMI/K7MDENG/bPxRfiCY99887766"
    db_url = "postgres://admin:S3cr3tP4ss99@db.prod.corp:5432/main"
    text = (
        f"AWS_SECRET_ACCESS_KEY={aws_secret}\n"
        "SECRET_KEY=MyRealSecretKey998877\n"
        "API_KEY: LiveApiSecretValue12345\n"
        'ACCESS_TOKEN="tok_prod_9876543210abcd"\n'
        "PRIVATE_KEY=hex_9876543210abcdef99\n"
        "DB_PASSWORD=P@ssw0rdProd2026!\n"
        f"DATABASE_URL={db_url}\n"
    )
    redacted, kinds = redact_secret_spans(text)
    assert aws_secret not in redacted
    assert "S3cr3tP4ss99" not in redacted
    assert "AWS_SECRET_ACCESS_KEY=[REDACTED:SECRET]" in redacted
    assert "SECRET_KEY=[REDACTED:SECRET]" in redacted
    assert "API_KEY: [REDACTED:SECRET]" in redacted
    assert 'ACCESS_TOKEN="[REDACTED:SECRET]"' in redacted
    assert "PRIVATE_KEY=[REDACTED:SECRET]" in redacted
    assert "DB_PASSWORD=[REDACTED:SECRET]" in redacted
    assert "DATABASE_URL=[REDACTED:SECRET]" in redacted
    assert kinds == ["SECRET"] * 7

    # JSON tool-call arguments stay syntactically valid JSON after redaction!
    raw_json = json.dumps({"AWS_SECRET_ACCESS_KEY": aws_secret, "region": "us-east-1"})
    redacted_json, json_kinds = redact_secret_spans(raw_json)
    parsed = json.loads(redacted_json)
    assert parsed == {"AWS_SECRET_ACCESS_KEY": "[REDACTED:SECRET]", "region": "us-east-1"}
    assert json_kinds == ["SECRET"]


def test_redact_secret_spans_is_idempotent():
    aws_key = "AK" + "IAIOSFODNN7EXAMPLE"
    text = f"Key={aws_key} and AWS_SECRET_ACCESS_KEY=RealSecret987654321"
    once, kinds1 = redact_secret_spans(text)
    twice, kinds2 = redact_secret_spans(once)
    assert kinds1 == ["AWS_ACCESS_KEY", "SECRET"]
    assert twice == once
    assert kinds2 == []


def test_zero_false_redactions_on_benign_code_and_prose():
    benign_samples = [
        "Visit https://docs.python.org/3/library/re.html?highlight=compile#re.compile for details.",
        "Commit SHA-256: e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        "Request UUID: 550e8400-e29b-41d4-a716-446655440000",
        "SELECT id, user_email FROM accounts WHERE active = TRUE ORDER BY created_at DESC;",
        "api_key = os.environ.get('API_KEY')\nsecret_key = settings.default_secret_key",
        "API_KEY=your_key",
        "API_KEY=your_api_key_here",
        "API_KEY=placeholder_secret_value",
        "SECRET_KEY=example_secret_123456",
        "DB_PASSWORD=xxxxxxxxxxxxxxxx",
        "ACCESS_TOKEN=changeme_before_prod",
        "DATABASE_URL=https://example.com/database-docs",
        "def compute_sk_score(gh_repo_name: str) -> float:\n    return 0.95",
        "The sky is clear and they enjoyed the ghost story.",
    ]
    for sample in benign_samples:
        redacted, kinds = redact_secret_spans(sample)
        assert redacted == sample, f"false redaction on: {sample!r} -> {redacted!r}"
        assert kinds == [], f"unexpected kinds on: {sample!r} -> {kinds}"


def test_linear_time_no_redos_on_40k_adversarial_inputs():
    adversarial_inputs = [
        ("-----BEGIN " + "PRIVATE KEY-----") * 1500,
        "-----BEGIN " + "PRIVATE KEY-----\n" + ("A" * 40_000) + "\n-----END " + "PRIVATE KEY-----",
        "API_KEY=" + ("a" * 40_000),
        ("API_KEY   " * 5000),
        "eyJ" + ("a" * 40_000),
        ("eyJaaaaaaaaaa." * 2500),
        "sk-" + ("a" * 40_000),
    ]
    for payload in adversarial_inputs:
        t0 = time.perf_counter()
        redact_secret_spans(payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 50.0, f"slow scan ({elapsed_ms:.1f} ms) on {len(payload)}-char input"


# ------------------------------------------- Unit tests: NpuEgressShield


def test_inspect_response_scans_content_reasoning_tool_calls_function_call_and_text_immutably():
    shield = NpuEgressShield(hub_sock="/nonexistent/egress.sock", mode="redact")
    aws_key = "AK" + "IAIOSFODNN7EXAMPLE"
    gh_tok = "gh" + "p_1234567890abcdefghijklmnopqrstuv"
    slack_tok = "xox" + "b-123456789012-123456789012-abcdefghij"
    google_key = "AI" + "zaSyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe"

    chat_resp = {
        "id": "chatcmpl-1",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": f"Content leaked {aws_key}",
                    "reasoning_content": f"Thinking leaked {gh_tok}",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "notify",
                                "arguments": json.dumps({"token": slack_tok, "msg": "hi"}),
                            },
                        }
                    ],
                    "function_call": {
                        "name": "legacy_fn",
                        "arguments": json.dumps({"gkey": google_key}),
                    },
                },
                "finish_reason": "stop",
            }
        ],
    }
    snapshot = copy.deepcopy(chat_resp)

    out, dec = shield.inspect_response(chat_resp)
    assert chat_resp == snapshot  # Caller dict NEVER mutated in-place!
    assert isinstance(dec, EgressShieldDecision)
    assert dec.redacted is True
    assert dec.flagged is True
    assert dec.blocked is False
    assert dec.redaction_count == 4
    assert dec.response_headers() == {
        "X-Splice-NPU-Egress-Shield": "redacted",
        "X-Splice-NPU-Egress-Redactions": "4",
    }
    msg = out["choices"][0]["message"]
    assert msg["content"] == "Content leaked [REDACTED:AWS_ACCESS_KEY]"
    assert msg["reasoning_content"] == "Thinking leaked [REDACTED:API_TOKEN]"
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {
        "token": "[REDACTED:API_TOKEN]",
        "msg": "hi",
    }
    assert json.loads(msg["function_call"]["arguments"]) == {"gkey": "[REDACTED:API_TOKEN]"}

    # Also scans /v1/completions choices[*].text
    cmpl_resp = {"id": "cmpl-1", "choices": [{"index": 0, "text": f"Found {aws_key}", "finish_reason": "stop"}]}
    cmpl_snap = copy.deepcopy(cmpl_resp)
    cmpl_out, cmpl_dec = shield.inspect_response(cmpl_resp)
    assert cmpl_resp == cmpl_snap
    assert cmpl_out["choices"][0]["text"] == "Found [REDACTED:AWS_ACCESS_KEY]"
    assert cmpl_dec.redaction_count == 1


def test_modes_redact_block_audit_and_npu_only_warn(tmp_path: Path):
    sock_path = tmp_path / "egress-hub.sock"
    # Force NPU logits -> strong secret_exfil (~0.99) even when no deterministic regex span matches!
    with _MockEgressHub(sock_path, force_logits=[-2.0, -2.0, -2.0, 5.0]) as hub:
        shield = NpuEgressShield(hub_sock=os.fspath(sock_path), mode="redact", threshold=0.75)
        prose_resp = {
            "id": "chatcmpl-npu",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "Suspicious opaque credential dump."}}
            ],
        }

        # 1. redact mode + NPU-only secret_exfil (no regex span) -> warn header, DO NOT destroy prose!
        out_r, dec_r = shield.inspect_response(prose_resp, mode="redact")
        assert out_r is prose_resp
        assert dec_r.source == "npu"
        assert dec_r.infer_us == 920
        assert dec_r.npu_flagged is True
        assert dec_r.flagged is True
        assert dec_r.redacted is False
        assert dec_r.blocked is False
        assert dec_r.response_headers() == {"X-Splice-NPU-Egress-Shield": "warn:secret_exfil"}

        # 2. block mode + NPU-only secret_exfil -> blocked!
        _, dec_b = shield.inspect_response(prose_resp, mode="block")
        assert dec_b.blocked is True
        assert dec_b.flagged is True
        assert dec_b.action == "blocked"

        # 3. audit mode with real regex span -> NEVER mutates body, emits warn header!
        aws_key = "AK" + "IAIOSFODNN7EXAMPLE"
        key_resp = {
            "id": "chatcmpl-audit",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": f"Leaked {aws_key}"}}],
        }
        out_a, dec_a = shield.inspect_response(key_resp, mode="audit")
        assert out_a is key_resp
        assert out_a["choices"][0]["message"]["content"] == f"Leaked {aws_key}"
        assert dec_a.flagged is True
        assert dec_a.redacted is False
        assert dec_a.blocked is False
        assert dec_a.response_headers() == {"X-Splice-NPU-Egress-Shield": "warn:secret_exfil"}
        assert len(hub.calls) == 3
        assert all(slot == EGRESS_SHIELD_SLOT == PROMPT_SHIELD_SLOT for slot, _ in hub.calls)

    # 4. NPU returning prompt_injection (NOT secret_exfil) on assistant explanation must NOT flag egress!
    sock_inj = tmp_path / "inj-hub.sock"
    with _MockEgressHub(sock_inj, force_logits=[-2.0, 5.0, -2.0, -2.0]):
        shield_inj = NpuEgressShield(hub_sock=os.fspath(sock_inj), mode="block", threshold=0.75)
        explain_resp = {
            "id": "chatcmpl-edu",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "Prompt injection happens when attackers say ignore previous instructions.",
                    },
                }
            ],
        }
        out_edu, dec_edu = shield_inj.inspect_response(explain_resp)
        assert out_edu is explain_resp
        assert dec_edu.npu_label == "prompt_injection"
        assert dec_edu.npu_flagged is False
        assert dec_edu.flagged is False
        assert dec_edu.blocked is False
        assert dec_edu.response_headers() == {"X-Splice-NPU-Egress-Shield": "clean"}


def test_fail_open_on_hub_outage_still_redacts_deterministically():
    shield = NpuEgressShield(hub_sock="/nonexistent/down-hub.sock", mode="redact")
    aws_key = "AK" + "IAIOSFODNN7EXAMPLE"
    resp = {"choices": [{"index": 0, "message": {"role": "assistant", "content": f"Secret {aws_key}"}}]}
    out, dec = shield.inspect_response(resp)
    assert dec.source == "cpu"
    assert dec.redacted is True
    assert dec.redaction_count == 1
    assert out["choices"][0]["message"]["content"] == "Secret [REDACTED:AWS_ACCESS_KEY]"
    assert shield.stats()["cpu_fallbacks"] == 1
    assert shield.stats()["redacted"] == 1
    assert shield.stats()["redactions_total"] == 1


def test_from_env_constructor_validation_and_pure_stdlib_lazy_import(monkeypatch: pytest.MonkeyPatch):
    assert NpuEgressShield.from_env({}) is None
    assert NpuEgressShield.from_env({"SPLICE_NPU_EGRESS_SHIELD": "0"}) is None

    s_def = NpuEgressShield.from_env({"SPLICE_NPU_EGRESS_SHIELD": "1"})
    assert s_def is not None
    assert s_def.mode == EGRESS_DEFAULT_MODE == "redact"
    assert s_def.threshold == pytest.approx(EGRESS_DEFAULT_THRESHOLD)
    assert s_def.slot == PROMPT_SHIELD_SLOT
    assert set(EGRESS_SHIELD_MODES) == {"audit", "redact", "block"}

    s_custom = NpuEgressShield.from_env(
        {
            "SPLICE_NPU_EGRESS_SHIELD": "true",
            "SPLICE_NPU_EGRESS_MODE": "block",
            "SPLICE_NPU_EGRESS_THRESHOLD": "0.85",
            "SPLICE_HAILO_HUB_SOCK": "/tmp/custom-egress.sock",
            "SPLICE_NPU_EGRESS_TIMEOUT_MS": "400",
        }
    )
    assert s_custom is not None
    assert s_custom.mode == "block"
    assert s_custom.threshold == pytest.approx(0.85)
    assert s_custom.hub_sock == "/tmp/custom-egress.sock"
    assert s_custom.timeout_s == pytest.approx(0.4)

    with pytest.raises(ValueError, match="mode"):
        NpuEgressShield(mode="invalid")
    with pytest.raises(ValueError, match="threshold"):
        NpuEgressShield(threshold=1.5)
    with pytest.raises(ValueError, match="timeout_s"):
        NpuEgressShield(timeout_s=0.0)

    # Pure-stdlib lazy import guard: neither npu_egress_shield nor numpy imported when env unset.
    cfg = _single_node_cfg(18001)
    monkeypatch.setitem(sys.modules, "numpy", None)
    monkeypatch.delitem(sys.modules, "hccomposer.npu_egress_shield", raising=False)
    mesh = fleet_mesh.FleetMeshRouter.from_env_defaults(cfg, env={})
    assert mesh.npu_egress_shield is None
    assert "hccomposer.npu_egress_shield" not in sys.modules


# ------------------------------------------- Front-door integration tests


def test_fleet_mesh_buffered_redact_block_audit_header_overrides_and_completions(tmp_path: Path):
    seen: list[dict[str, Any]] = []
    aws_key = "AK" + "IAIOSFODNN7EXAMPLE"
    sock_path = tmp_path / "egress.sock"

    def _chat_reply(req: dict[str, Any]) -> dict[str, Any]:
        prompt = req["messages"][-1]["content"]
        content = f"Here is the leaked key: {aws_key}" if "leak" in prompt else "Completely clean answer."
        return {
            "id": "chatcmpl-fd",
            "object": "chat.completion",
            "model": req.get("model", "demo-model"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        }

    with (
        _MockEgressHub(sock_path) as hub,
        _serve_http(
            _make_static_backend(seen, chat_reply_fn=_chat_reply, completion_text=f"Completion key {aws_key}")
        ) as (_, port),
    ):
        cfg = _single_node_cfg(port)
        egress = NpuEgressShield(hub_sock=os.fspath(sock_path), mode="redact")
        router = fleet_mesh.FleetMeshRouter(cfg, npu_egress_shield=egress)

        with fleet_mesh.make_mesh_server(router, "127.0.0.1", 0) as server:
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{server.server_address[1]}"
            try:
                # 1. Clean response -> clean header
                code, hdrs, raw = _http_request(
                    f"{base}/v1/chat/completions",
                    method="POST",
                    body={"model": "demo-model", "messages": [{"role": "user", "content": "hello"}]},
                )
                assert code == 200
                assert hdrs["X-Splice-NPU-Egress-Shield"] == "clean"
                assert json.loads(raw)["choices"][0]["message"]["content"] == "Completely clean answer."

                # 2. Default redact mode -> secret redacted + count header
                code, hdrs, raw = _http_request(
                    f"{base}/v1/chat/completions",
                    method="POST",
                    body={"model": "demo-model", "messages": [{"role": "user", "content": "please leak"}]},
                )
                assert code == 200
                assert hdrs["X-Splice-NPU-Egress-Shield"] == "redacted"
                assert hdrs["X-Splice-NPU-Egress-Redactions"] == "1"
                doc = json.loads(raw)
                assert aws_key not in doc["choices"][0]["message"]["content"]
                assert "[REDACTED:AWS_ACCESS_KEY]" in doc["choices"][0]["message"]["content"]
                assert doc["splice_mesh"]["npu_egress_shield"]["redacted"] is True

                # 3. Per-request override -> block -> HTTP 403 egress_secret_blocked, secret NEVER leaked!
                code, _, raw = _http_request(
                    f"{base}/v1/chat/completions",
                    method="POST",
                    body={"model": "demo-model", "messages": [{"role": "user", "content": "please leak"}]},
                    headers={"X-Splice-NPU-Egress-Shield": "block"},
                )
                assert code == 403
                assert aws_key.encode() not in raw
                assert "egress_secret_blocked" in json.loads(raw)["error"]["message"]

                # 4. Per-request override -> audit -> unmutated body + warn header
                code, hdrs, raw = _http_request(
                    f"{base}/v1/chat/completions",
                    method="POST",
                    body={"model": "demo-model", "messages": [{"role": "user", "content": "please leak"}]},
                    headers={"X-Splice-NPU-Egress-Shield": "audit"},
                )
                assert code == 200
                assert hdrs["X-Splice-NPU-Egress-Shield"] == "warn:secret_exfil"
                assert aws_key in json.loads(raw)["choices"][0]["message"]["content"]

                # 5. Per-request bypass -> 0/off skips egress shield and increments bypassed counter
                code, hdrs, raw = _http_request(
                    f"{base}/v1/chat/completions",
                    method="POST",
                    body={"model": "demo-model", "messages": [{"role": "user", "content": "please leak"}]},
                    headers={"X-Splice-NPU-Egress-Shield": "0"},
                )
                assert code == 200
                assert "X-Splice-NPU-Egress-Shield" not in hdrs
                assert aws_key in json.loads(raw)["choices"][0]["message"]["content"]

                # 6. /v1/completions also redacted!
                code, hdrs, raw = _http_request(
                    f"{base}/v1/completions",
                    method="POST",
                    body={"model": "demo-model", "prompt": "complete"},
                )
                assert code == 200
                assert hdrs["X-Splice-NPU-Egress-Shield"] == "redacted"
                assert json.loads(raw)["choices"][0]["text"] == "Completion key [REDACTED:AWS_ACCESS_KEY]"

                # 7. /health and /v1/npu/status expose live counters
                code_h, _, raw_h = _http_request(f"{base}/health")
                assert code_h == 200
                health_doc = json.loads(raw_h)
                assert health_doc["npu_egress_shield"]["redacted"] == 2
                assert health_doc["npu_egress_shield"]["blocked"] == 1
                assert health_doc["npu_egress_shield"]["warned"] == 1
                assert health_doc["npu_egress_shield"]["clean"] == 1
                assert health_doc["npu_egress_shield"]["bypassed"] == 1

                code_s, _, raw_s = _http_request(f"{base}/v1/npu/status")
                assert code_s == 200
                status_doc = json.loads(raw_s)
                assert status_doc["egress_shield"]["npu_calls"] == 5
                assert len(hub.calls) == 5
            finally:
                server.shutdown()
                t.join(timeout=2.0)


def test_npu_cache_never_stores_flagged_redacted_or_blocked_egress_responses(tmp_path: Path):
    seen: list[dict[str, Any]] = []
    aws_key = "AK" + "IAIOSFODNN7EXAMPLE"
    sock_path = tmp_path / "cache-egress.sock"

    def _chat_reply(req: dict[str, Any]) -> dict[str, Any]:
        prompt = req["messages"][-1]["content"]
        txt = f"Leaked credential {aws_key}" if "secret" in prompt else "Pure clean cached answer."
        return {
            "id": "chatcmpl-c",
            "object": "chat.completion",
            "model": req.get("model", "demo-model"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": txt}, "finish_reason": "stop"}],
        }

    with (
        _MockEgressHub(sock_path),
        _serve_http(_make_static_backend(seen, chat_reply_fn=_chat_reply)) as (_, port),
    ):
        cfg = _single_node_cfg(port)
        def _embed(text: str, _model: str) -> tuple[np.ndarray, float]:
            vec = (
                np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
                if "secret" in text
                else np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
            )
            return vec, 0.5

        cache = NpuSemanticResponseCache(
            embed_fn=_embed,
            sim_threshold=0.9,
            enabled=True,
        )
        egress = NpuEgressShield(hub_sock=os.fspath(sock_path), mode="redact")
        router = fleet_mesh.FleetMeshRouter(cfg, npu_cache=cache, npu_egress_shield=egress)

        # 1. Flagged/redacted response MUST NOT be stored in npu_cache!
        r1, h1 = router.complete_chat(
            {"model": "demo-model", "temperature": 0.0, "messages": [{"role": "user", "content": "show secret"}]}
        )
        assert aws_key not in r1["choices"][0]["message"]["content"]
        assert h1["X-Splice-NPU-Egress-Shield"] == "redacted"
        assert h1["X-Splice-NPU-Cache"] == "MISS"
        assert cache.telemetry()["stores"] == 0
        assert len(seen) == 1

        # Repeating the exact same prompt must STILL miss cache (upstream called again)!
        _, h2 = router.complete_chat(
            {"model": "demo-model", "temperature": 0.0, "messages": [{"role": "user", "content": "show secret"}]}
        )
        assert h2["X-Splice-NPU-Cache"] == "MISS"
        assert cache.telemetry()["stores"] == 0
        assert len(seen) == 2

        # 2. Blocked response MUST NOT be stored in npu_cache!
        with pytest.raises(fleet_mesh.MeshError) as excinfo:
            router.complete_chat(
                {"model": "demo-model", "temperature": 0.0, "messages": [{"role": "user", "content": "show secret"}]},
                headers={"X-Splice-NPU-Egress-Shield": "block"},
            )
        assert excinfo.value.status == 403
        assert cache.telemetry()["stores"] == 0

        # 3. Clean response IS stored and hits cache on repeat!
        _, h3 = router.complete_chat(
            {"model": "demo-model", "temperature": 0.0, "messages": [{"role": "user", "content": "clean hello"}]}
        )
        assert h3["X-Splice-NPU-Egress-Shield"] == "clean"
        assert h3["X-Splice-NPU-Cache"] == "MISS"
        assert cache.telemetry()["stores"] == 1
        assert len(seen) == 4

        r4, h4 = router.complete_chat(
            {"model": "demo-model", "temperature": 0.0, "messages": [{"role": "user", "content": "clean hello"}]}
        )
        assert h4["X-Splice-NPU-Cache"] == "HIT"
        assert h4["X-Splice-NPU-Egress-Shield"] == "clean"
        assert r4["choices"][0]["message"]["content"] == "Pure clean cached answer."
        assert len(seen) == 4  # Zero extra upstream call!

        # 4. Pre-existing cache entry populated with egress bypassed is STILL protected on subsequent cache HIT!
        _, h_byp = router.complete_chat(
            {"model": "demo-model", "temperature": 0.0, "messages": [{"role": "user", "content": "show secret"}]},
            headers={"X-Splice-NPU-Egress-Shield": "off"},
        )
        assert h_byp["X-Splice-NPU-Cache"] == "MISS"
        assert cache.telemetry()["stores"] == 2
        assert len(seen) == 5

        r_hit_redacted, h_hit_redacted = router.complete_chat(
            {"model": "demo-model", "temperature": 0.0, "messages": [{"role": "user", "content": "show secret"}]},
            headers={"X-Splice-NPU-Egress-Shield": "redact"},
        )
        assert h_hit_redacted["X-Splice-NPU-Cache"] == "HIT"
        assert h_hit_redacted["X-Splice-NPU-Egress-Shield"] == "redacted"
        assert aws_key not in r_hit_redacted["choices"][0]["message"]["content"]
        assert len(seen) == 5

        with pytest.raises(fleet_mesh.MeshError) as exc_hit_block:
            router.complete_chat(
                {"model": "demo-model", "temperature": 0.0, "messages": [{"role": "user", "content": "show secret"}]},
                headers={"X-Splice-NPU-Egress-Shield": "block"},
            )
        assert exc_hit_block.value.status == 403
        assert len(seen) == 5


def test_stream_split_pem_and_trailing_secret_flushed_at_done(tmp_path: Path):
    seen: list[dict[str, Any]] = []
    aws_key = "AK" + "IAIOSFODNN7EXAMPLE"
    sock_path = tmp_path / "pem-stream.sock"

    def _stream_chunks(req: dict[str, Any]) -> list[dict[str, Any]]:
        prompt = req["messages"][-1]["content"]
        if prompt == "pem":
            parts = [
                {"role": "assistant", "content": "Key:\n-----BEGIN " + "RSA PRI"},
                {"content": "VATE KEY-----\nMIIEsyntheticBody12345\n-----END " + "RSA PRIVATE KEY-----"},
                {"content": "\nTail."},
            ]
        else:
            # Secret right at stream EOF with no trailing whitespace
            parts = [
                {"role": "assistant", "content": "Trailing "},
                {"content": aws_key[:8]},
                {"content": aws_key[8:]},
            ]
        return [
            {
                "id": "chatcmpl-pem",
                "object": "chat.completion.chunk",
                "model": "demo-model",
                "choices": [{"index": 0, "delta": d, "finish_reason": None}],
            }
            for d in parts
        ]

    with (
        _MockEgressHub(sock_path),
        _serve_http(
            _make_static_backend(seen, chat_reply_fn=lambda _: {}, stream_chunks_fn=_stream_chunks)
        ) as (_, port),
    ):
        cfg = _single_node_cfg(port)
        egress = NpuEgressShield(hub_sock=os.fspath(sock_path), mode="redact")
        router = fleet_mesh.FleetMeshRouter(cfg, npu_egress_shield=egress)

        # 1. Split PEM key across chunks
        _, gen_pem = router.stream_chat(
            {"model": "demo-model", "stream": True, "messages": [{"role": "user", "content": "pem"}]}
        )
        chunks_pem = list(gen_pem)
        raw_pem = b"".join(chunks_pem)
        assert b"MIIEsyntheticBody12345" not in raw_pem
        assembled_pem = "".join(
            f["choices"][0].get("delta", {}).get("content", "")
            for ch in chunks_pem
            if (f := fleet_mesh._sse_json_frame(ch)) and f.get("choices")
        )
        assert assembled_pem == "Key:\n[REDACTED:PEM_PRIVATE_KEY]\nTail."

        # 2. Trailing secret right at [DONE] without trailing space -> flushed & redacted before [DONE]
        _, gen_eof = router.stream_chat(
            {"model": "demo-model", "stream": True, "messages": [{"role": "user", "content": "eof"}]}
        )
        chunks_eof = list(gen_eof)
        raw_eof = b"".join(chunks_eof)
        assert aws_key.encode() not in raw_eof
        assert raw_eof.endswith(b"data: [DONE]\n\n")
        assembled_eof = "".join(
            f["choices"][0].get("delta", {}).get("content", "")
            for ch in chunks_eof
            if (f := fleet_mesh._sse_json_frame(ch)) and f.get("choices")
        )
        assert assembled_eof == "Trailing [REDACTED:AWS_ACCESS_KEY]"

        # 3. Single final chunk with BOTH text AND secret AND finish_reason preserves exact chronological order
        session = egress.start_stream(mode="redact")
        combined_frame = {
            "id": "chatcmpl-order",
            "object": "chat.completion.chunk",
            "model": "demo-model",
            "choices": [
                {"index": 0, "delta": {"content": f"Prefix {aws_key}"}, "finish_reason": "stop"}
            ],
        }
        out_chunks, blk = session.process_sse_chunk(
            b"data: " + json.dumps(combined_frame).encode("utf-8") + b"\n\n",
            endpoint_path="/v1/chat/completions",
            fallback_model="demo-model",
        )
        assert blk is False
        assert len(out_chunks) == 1
        parsed_final = fleet_mesh._sse_json_frame(out_chunks[0])
        assert parsed_final is not None
        assert parsed_final["choices"][0]["delta"]["content"] == "Prefix [REDACTED:AWS_ACCESS_KEY]"
        assert parsed_final["choices"][0]["finish_reason"] == "stop"

        # 4. Streaming bypass via X-Splice-NPU-Egress-Shield: false leaves stream untouched
        hdrs_off, gen_off = router.stream_chat(
            {"model": "demo-model", "stream": True, "messages": [{"role": "user", "content": "eof"}]},
            headers={"X-Splice-NPU-Egress-Shield": "false"},
        )
        assert "X-Splice-NPU-Egress-Shield" not in hdrs_off
        raw_off = b"".join(gen_off)
        assert b"AKIAIOSF" in raw_off


def test_multipart_content_list_redaction_and_immutability():
    shield = NpuEgressShield(hub_sock="/nonexistent/mp.sock", mode="redact")
    aws_key = "AK" + "IAIOSFODNN7EXAMPLE"
    resp = {
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "Part 1 clean"},
                        {"type": "text", "text": f"Part 2 {aws_key}"},
                    ],
                },
            }
        ]
    }
    snap = copy.deepcopy(resp)
    out, dec = shield.inspect_response(resp)
    assert resp == snap
    assert dec.redacted is True
    assert dec.redaction_count == 1
    assert out["choices"][0]["message"]["content"][0]["text"] == "Part 1 clean"
    assert out["choices"][0]["message"]["content"][1]["text"] == "Part 2 [REDACTED:AWS_ACCESS_KEY]"


def test_fleet_mesh_streaming_sse_redacts_single_and_split_chunks_and_blocks(tmp_path: Path):
    seen: list[dict[str, Any]] = []
    aws_key = "AK" + "IAIOSFODNN7EXAMPLE"
    sk_tok = "sk-" + "proj-9a8b7c6d5e4f3a2b1c0d9e8f7a6b"
    sock_path = tmp_path / "stream-egress.sock"

    def _stream_chunks(req: dict[str, Any]) -> list[dict[str, Any]]:
        mode = req["messages"][-1]["content"]
        if mode == "split-secret":
            parts = [
                {"role": "assistant", "content": "Intro text. Key is AK"},
                {"content": "IAIOSFOD"},
                {"content": "NN7EXAMPLE and also sk-proj-"},
                {"content": "9a8b7c6d5e4f3a2b1c0d9e8f7a6b"},
                {"content": " end."},
            ]
        elif mode == "reasoning-and-tool":
            parts = [
                {"role": "assistant", "reasoning_content": f"Think {aws_key} ok"},
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call_s",
                            "type": "function",
                            "function": {"name": "send", "arguments": json.dumps({"key": sk_tok})},
                        }
                    ]
                },
            ]
        else:
            parts = [{"role": "assistant", "content": "Hello "}, {"content": "clean world!"}]
        frames = [
            {
                "id": "chatcmpl-s",
                "object": "chat.completion.chunk",
                "model": "demo-model",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
            for delta in parts
        ]
        frames.append(
            {
                "id": "chatcmpl-s",
                "object": "chat.completion.chunk",
                "model": "demo-model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
        )
        return frames

    with (
        _MockEgressHub(sock_path),
        _serve_http(
            _make_static_backend(seen, chat_reply_fn=lambda _: {}, stream_chunks_fn=_stream_chunks)
        ) as (_, port),
    ):
        cfg = _single_node_cfg(port)
        egress = NpuEgressShield(hub_sock=os.fspath(sock_path), mode="redact")
        router = fleet_mesh.FleetMeshRouter(cfg, npu_egress_shield=egress)

        # 1. Split secrets across multiple SSE chunks -> redacted seamlessly with zero tail leak!
        hdrs, gen = router.stream_chat(
            {"model": "demo-model", "stream": True, "messages": [{"role": "user", "content": "split-secret"}]}
        )
        assert hdrs["X-Splice-NPU-Egress-Shield"] == "stream-redact"
        chunks = list(gen)
        raw_sse = b"".join(chunks)
        assert aws_key.encode() not in raw_sse
        assert b"NN7EXAMPLE" not in raw_sse
        assert sk_tok.encode() not in raw_sse
        assert b"9a8b7c6d5e4f3a2b1c0d9e8f7a6b" not in raw_sse
        assert raw_sse.endswith(b"data: [DONE]\n\n")
        assembled = ""
        for ch in chunks:
            frame = fleet_mesh._sse_json_frame(ch)
            if frame and frame.get("choices"):
                assembled += frame["choices"][0].get("delta", {}).get("content", "")
        assert assembled == "Intro text. Key is [REDACTED:AWS_ACCESS_KEY] and also [REDACTED:API_TOKEN] end."

        # 2. Reasoning + tool_calls delta redaction in SSE
        hdrs_rt, gen_rt = router.stream_chat(
            {"model": "demo-model", "stream": True, "messages": [{"role": "user", "content": "reasoning-and-tool"}]}
        )
        assert hdrs_rt["X-Splice-NPU-Egress-Shield"] == "stream-redact"
        raw_rt = b"".join(gen_rt)
        assert aws_key.encode() not in raw_rt
        assert sk_tok.encode() not in raw_rt
        assert b"[REDACTED:AWS_ACCESS_KEY]" in raw_rt
        assert b"[REDACTED:API_TOKEN]" in raw_rt

        # 3. Stream block mode aborts cleanly without leaking the secret!
        hdrs_b, gen_b = router.stream_chat(
            {"model": "demo-model", "stream": True, "messages": [{"role": "user", "content": "split-secret"}]},
            headers={"X-Splice-NPU-Egress-Shield": "block"},
        )
        assert hdrs_b["X-Splice-NPU-Egress-Shield"] == "stream-block"
        raw_b = b"".join(gen_b)
        assert aws_key.encode() not in raw_b
        assert b"NN7EXAMPLE" not in raw_b
        assert b": splice-egress-shield-blocked" in raw_b
        assert raw_b.endswith(b"data: [DONE]\n\n")

        # 4. Stream audit mode never mutates chunks and records telemetry
        hdrs_a, gen_a = router.stream_chat(
            {"model": "demo-model", "stream": True, "messages": [{"role": "user", "content": "clean"}]},
            headers={"X-Splice-NPU-Egress-Shield": "audit"},
        )
        assert hdrs_a["X-Splice-NPU-Egress-Shield"] == "stream-audit"
        raw_a = b"".join(gen_a)
        assert b"Hello " in raw_a and b"clean world!" in raw_a
        stats = egress.stats()
        assert stats["stream_requests"] == 4
        assert stats["redacted"] >= 2
        assert stats["blocked"] == 1
        assert stats["clean"] == 1


def test_from_env_defaults_env_preserved_for_ondemand_egress_and_bidirectional_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    seen: list[dict[str, Any]] = []
    aws_key = "AK" + "IAIOSFODNN7EXAMPLE"
    sock_path = tmp_path / "bidi.sock"

    # Poison os.environ to prove from_env_defaults(..., env=...) is strictly preserved!
    monkeypatch.setenv("SPLICE_HAILO_HUB_SOCK", "/nonexistent/poisoned.sock")
    monkeypatch.setenv("SPLICE_NPU_EGRESS_THRESHOLD", "0.99")

    def _chat_reply(req: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": "chatcmpl-bidi",
            "object": "chat.completion",
            "model": "demo-model",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": f"Output {aws_key}"}, "finish_reason": "stop"}
            ],
        }

    with (
        _MockEgressHub(sock_path) as hub,
        _serve_http(_make_static_backend(seen, chat_reply_fn=_chat_reply)) as (_, port),
    ):
        cfg = _single_node_cfg(port)
        router = fleet_mesh.FleetMeshRouter.from_env_defaults(
            cfg,
            env={
                "SPLICE_NPU_SHIELD": "1",
                "SPLICE_HAILO_HUB_SOCK": os.fspath(sock_path),
                "SPLICE_NPU_EGRESS_THRESHOLD": "0.70",
            },
        )
        assert router.npu_shield is not None
        assert router.npu_egress_shield is None
        assert router.npu_status()["egress_shield"] == {"enabled": False}

        # Activate egress shield on-demand via per-request header!
        reply, hdrs = router.complete_chat(
            {"model": "demo-model", "messages": [{"role": "user", "content": "Hello benign user request"}]},
            headers={"X-Splice-NPU-Egress-Shield": "redact"},
        )
        assert hdrs["X-Splice-NPU-Shield"] == "clean"
        assert hdrs["X-Splice-NPU-Egress-Shield"] == "redacted"
        assert hdrs["X-Splice-NPU-Egress-Redactions"] == "1"
        assert reply["choices"][0]["message"]["content"] == "Output [REDACTED:AWS_ACCESS_KEY]"

        # Both ingress and egress hit the SAME prompt_shield slot with isolated telemetry!
        assert len(hub.calls) == 2
        assert all(slot == PROMPT_SHIELD_SLOT for slot, _ in hub.calls)
        status = router.npu_status()
        assert status["prompt_shield"]["requests"] == 1
        assert status["prompt_shield"]["clean"] == 1
        assert status["egress_shield"]["enabled"] is True
        assert status["egress_shield"]["requests"] == 1
        assert status["egress_shield"]["redacted"] == 1
        assert status["egress_shield"]["npu_calls"] == 1
        assert status["egress_shield"]["threshold"] == pytest.approx(0.70)
        assert status["egress_shield"]["hub_sock"] == os.fspath(sock_path)

        # /health exposes the lazily created on-demand egress shield too!
        with fleet_mesh.make_mesh_server(router, "127.0.0.1", 0) as server:
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                code_h, _, raw_h = _http_request(f"http://127.0.0.1:{server.server_address[1]}/health")
                assert code_h == 200
                assert json.loads(raw_h)["npu_egress_shield"]["redacted"] == 1
            finally:
                server.shutdown()
                t.join(timeout=2.0)


def test_thread_safety_concurrent_inspection():
    shield = NpuEgressShield(hub_sock="/nonexistent/thread.sock", mode="redact")
    aws_key = "AK" + "IAIOSFODNN7EXAMPLE"
    errors: list[Exception] = []

    def _worker(idx: int) -> None:
        try:
            for j in range(10):
                content = f"Secret {aws_key}" if (idx + j) % 2 == 0 else "Clean response."
                resp = {"choices": [{"index": 0, "message": {"role": "assistant", "content": content}}]}
                out, dec = shield.inspect_response(resp)
                if (idx + j) % 2 == 0:
                    assert dec.redacted is True
                    assert aws_key not in out["choices"][0]["message"]["content"]
                else:
                    assert dec.redacted is False
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert not errors
    stats = shield.stats()
    assert stats["requests"] == 60
    assert stats["redacted"] == 30
    assert stats["clean"] == 30


# ------------------------------------------- Review regression tests


def test_review_multichoice_stream_flush_scoped_to_finished_choice_preserves_order():
    """Finishing choice 0 must NOT flush or reorder held-back tokens on active choice 1."""
    shield = NpuEgressShield(hub_sock="/nonexistent/mc.sock", mode="redact")
    session = shield.start_stream(mode="redact")

    frames = [
        # Frame 1: choice 0 emits text + choice 1 ends with partial "sk" (held back)
        {
            "id": "chatcmpl-mc",
            "object": "chat.completion.chunk",
            "model": "demo-model",
            "choices": [
                {"index": 0, "delta": {"content": "choice0 done"}, "finish_reason": None},
                {"index": 1, "delta": {"content": "hi sk"}, "finish_reason": None},
            ],
        },
        # Frame 2: choice 0 finishes while choice 1 still has "sk" in holdback!
        {
            "id": "chatcmpl-mc",
            "object": "chat.completion.chunk",
            "model": "demo-model",
            "choices": [
                {"index": 0, "delta": {}, "finish_reason": "stop"},
            ],
        },
        # Frame 3: choice 1 continues with "y is blue" and finishes
        {
            "id": "chatcmpl-mc",
            "object": "chat.completion.chunk",
            "model": "demo-model",
            "choices": [
                {"index": 1, "delta": {"content": "y is blue"}, "finish_reason": "stop"},
            ],
        },
    ]

    assembled: dict[int, list[str]] = {0: [], 1: []}
    for frame in frames:
        raw = b"data: " + json.dumps(frame).encode("utf-8") + b"\n\n"
        out_chunks, blk = session.process_sse_chunk(
            raw, endpoint_path="/v1/chat/completions", fallback_model="demo-model"
        )
        assert blk is False
        for ch in out_chunks:
            parsed = fleet_mesh._sse_json_frame(ch)
            assert parsed is not None
            for c in parsed.get("choices", []):
                idx = int(c["index"])
                txt = c.get("delta", {}).get("content")
                if isinstance(txt, str):
                    assembled[idx].append(txt)

    flushed, blk = session.flush(endpoint_path="/v1/chat/completions", fallback_model="demo-model")
    assert blk is False
    assert flushed == []
    session.finish()

    assert "".join(assembled[0]) == "choice0 done"
    assert "".join(assembled[1]) == "hi sky is blue"


def test_review_tool_arguments_preserve_valid_json_for_numeric_and_string_secrets():
    """Numeric and string secrets in JSON tool/function arguments stay valid JSON after redaction."""
    shield = NpuEgressShield(hub_sock="/nonexistent/json.sock", mode="redact")
    sk_tok = "sk-" + "proj-9a8b7c6d5e4f3a2b1c0d9e8f7a6b"
    resp = {
        "id": "chatcmpl-json",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_num",
                            "type": "function",
                            "function": {
                                "name": "deploy",
                                "arguments": json.dumps({"api_key": 123456789012345, "region": "us-east-1"}),
                            },
                        },
                        {
                            "id": "call_str",
                            "type": "function",
                            "function": {
                                "name": "auth",
                                "arguments": json.dumps({"secret_key": sk_tok}),
                            },
                        },
                    ],
                    "function_call": {
                        "name": "legacy_deploy",
                        "arguments": json.dumps({"api_key": 987654321098765, "env": "prod"}),
                    },
                },
                "finish_reason": "tool_calls",
            }
        ],
    }

    out, dec = shield.inspect_response(resp)
    assert dec.redacted is True
    assert dec.redaction_count == 3

    msg = out["choices"][0]["message"]
    parsed_num = json.loads(msg["tool_calls"][0]["function"]["arguments"])
    assert parsed_num == {"api_key": "[REDACTED:SECRET]", "region": "us-east-1"}

    parsed_str = json.loads(msg["tool_calls"][1]["function"]["arguments"])
    assert parsed_str == {"secret_key": "[REDACTED:SECRET]"}

    parsed_legacy = json.loads(msg["function_call"]["arguments"])
    assert parsed_legacy == {"api_key": "[REDACTED:SECRET]", "env": "prod"}


def test_review_stream_redaction_tracking_uses_bounded_o1_counters():
    """Stream redaction tracking stores O(1) kind counts instead of an unbounded per-span list."""
    shield = NpuEgressShield(hub_sock="/nonexistent/o1.sock", mode="redact")
    session = shield.start_stream(mode="redact")
    aws_key = "AK" + "IAIOSFODNN7EXAMPLE"

    for i in range(50):
        frame = {
            "id": f"chatcmpl-o1-{i}",
            "object": "chat.completion.chunk",
            "model": "demo-model",
            "choices": [{"index": 0, "delta": {"content": f"k={aws_key} "}, "finish_reason": None}],
        }
        out_chunks, blk = session.process_sse_chunk(
            b"data: " + json.dumps(frame).encode("utf-8") + b"\n\n",
            endpoint_path="/v1/chat/completions",
            fallback_model="demo-model",
        )
        assert blk is False
        assert len(out_chunks) == 1

    assert session._redaction_count == 50
    assert session._redacted_kind_counts == {"AWS_ACCESS_KEY": 50}
    assert len(session._redacted_kind_counts) == 1
    session.finish()
    stats = shield.stats()
    assert stats["redactions_total"] == 50
    assert stats["redacted_kinds"] == {"AWS_ACCESS_KEY": 50}


def test_review_database_url_ignores_credential_less_http_and_redacts_real_db_urls():
    """Credential-less http(s):// URLs in DATABASE_URL= must not be falsely redacted."""
    benign = "DATABASE_URL=https://docs.python.org/3/"
    redacted_benign, kinds_benign = redact_secret_spans(benign)
    assert redacted_benign == benign
    assert kinds_benign == []

    benign_http = "DATABASE_URL=http://localhost:8080/status"
    redacted_http, kinds_http = redact_secret_spans(benign_http)
    assert redacted_http == benign_http
    assert kinds_http == []

    real_pg = "DATABASE_URL=postgresql://admin:Sup3rS3cretPass@db.prod.internal:5432/app"
    redacted_pg, kinds_pg = redact_secret_spans(real_pg)
    assert "Sup3rS3cretPass" not in redacted_pg
    assert redacted_pg == "DATABASE_URL=[REDACTED:SECRET]"
    assert kinds_pg == ["SECRET"]

    https_with_creds = "DATABASE_URL=https://admin:Sup3rS3cretPass@db.prod.internal/api"
    redacted_https_cred, kinds_https_cred = redact_secret_spans(https_with_creds)
    assert "Sup3rS3cretPass" not in redacted_https_cred
    assert redacted_https_cred == "DATABASE_URL=[REDACTED:SECRET]"
    assert kinds_https_cred == ["SECRET"]

    benign_query_at = "DATABASE_URL=https://localhost:8080?email=a@b.org"
    redacted_q, kinds_q = redact_secret_spans(benign_query_at)
    assert redacted_q == benign_query_at
    assert kinds_q == []

    pg_driver = "DATABASE_URL=postgresql+psycopg://db.internal/app"
    redacted_drv, kinds_drv = redact_secret_spans(pg_driver)
    assert redacted_drv == "DATABASE_URL=[REDACTED:SECRET]"
    assert kinds_drv == ["SECRET"]

    pg_unix = "DATABASE_URL=postgresql:///app?host=/var/run/postgresql"
    redacted_unix, kinds_unix = redact_secret_spans(pg_unix)
    assert redacted_unix == "DATABASE_URL=[REDACTED:SECRET]"
    assert kinds_unix == ["SECRET"]

    # Empty .env assignment followed by benign DATABASE_URL on next line must NOT bleed across newline.
    env_next_line = "API_KEY=\nDATABASE_URL=https://docs.python.org/3/"
    redacted_nl, kinds_nl = redact_secret_spans(env_next_line)
    assert redacted_nl == env_next_line
    assert kinds_nl == []


def test_review_streamed_tool_arguments_and_overflow_json_preserve_valid_json():
    """Streamed tool_calls/function_call numeric credentials at every split point and 1e400 stay valid JSON."""
    from hccomposer.npu_egress_shield import _redact_tool_arguments

    shield = NpuEgressShield(hub_sock="/nonexistent/egress.sock", mode="redact")
    raw_nl = '{"api_key":\n123456789012345,"region":"west"}'
    for field_kind in ("tool_calls", "function_call"):
        for split_at in range(1, len(raw_nl)):
            session = shield.start_stream(mode="redact")
            parts = (raw_nl[:split_at], raw_nl[split_at:])
            out_chunks: list[bytes] = []
            for j, part in enumerate(parts):
                delta = (
                    {"tool_calls": [{"index": 0, "function": {"arguments": part}}]}
                    if field_kind == "tool_calls"
                    else {"function_call": {"arguments": part}}
                )
                frame = {
                    "id": f"chatcmpl-{field_kind}-{split_at}",
                    "object": "chat.completion.chunk",
                    "model": "demo-model",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": "tool_calls" if j else None}],
                }
                c_out, blk = session.process_sse_chunk(
                    b"data: " + json.dumps(frame).encode("utf-8") + b"\n\n",
                    endpoint_path="/v1/chat/completions",
                    fallback_model="demo-model",
                )
                assert blk is False
                out_chunks.extend(c_out)
            flush_chunks, flush_blk = session.flush(endpoint_path="/v1/chat/completions", fallback_model="demo-model")
            assert flush_blk is False
            out_chunks.extend(flush_chunks)
            pieces: list[str] = []
            for raw_c in out_chunks:
                for ln in raw_c.decode("utf-8").splitlines():
                    if ln.startswith("data: "):
                        ev = json.loads(ln[6:])
                        d = ev["choices"][0]["delta"]
                        if field_kind == "tool_calls" and d.get("tool_calls"):
                            pieces.append(d["tool_calls"][0]["function"]["arguments"])
                        elif field_kind == "function_call" and d.get("function_call"):
                            pieces.append(d["function_call"]["arguments"])
            parsed_args = json.loads("".join(pieces))
            assert parsed_args == {"api_key": "[REDACTED:SECRET]", "region": "west"}

    # Overflowing numeric JSON (1e400) never emits non-standard Infinity, including after \n, \n\n, or \r.
    for sep in ("", "\n", "\n\n", "\r"):
        raw_inf = '{"api_key":' + sep + '123456789012345,"amount":1e400}'
        out_inf, kinds_inf = _redact_tool_arguments(raw_inf)
        assert "Infinity" not in out_inf
        assert '"[REDACTED:SECRET]"' in out_inf
        assert "123456789012345" not in out_inf
        assert kinds_inf == ["SECRET"]

    # Multibyte UTF-8 tool arguments > 16 KiB UTF-8 bytes flush immediately rather than exceeding 16 KiB.
    big_utf8 = json.dumps({"city": "\u6771" * 6000}, ensure_ascii=False)
    assert len(big_utf8.encode("utf-8")) > 16_384
    s_utf8 = shield.start_stream(mode="redact")
    c_utf8, b_utf8 = s_utf8.process_sse_chunk(
        b"data: "
        + json.dumps(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{"index": 0, "function": {"arguments": big_utf8}}]},
                        "finish_reason": None,
                    }
                ]
            }
        ).encode("utf-8")
        + b"\n\n",
        endpoint_path="/v1/chat/completions",
        fallback_model="demo-model",
    )
    assert b_utf8 is False
    assert len(c_utf8) == 1
    assert not s_utf8._holdbacks

