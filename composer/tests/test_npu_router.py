"""Unit tests for Invention #4: Learned Augur + Semantic Prefix NPU Fleet Router."""

from __future__ import annotations

import http.server
import json
import os
import socket
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from hccomposer import fleet_mesh
from hccomposer.npu_router import (
    AUGUR_DFC_MODEL_SCRIPT,
    AUGUR_FEAT_DIM,
    AUGUR_HIDDEN_DIM,
    AUGUR_OUT_DIM,
    AUGUR_OUTPUT_NAMES,
    CMD_INFER,
    CMD_LIST,
    CMD_LOAD,
    REQ_HDR,
    RESP_HDR,
    AugurWeights,
    HailoHubSocketClient,
    NpuFleetRouter,
    RouteDecision,
    SemanticPrefixCache,
    augur_cost_reference,
    compile_augur_cost_hef,
    default_augur_weights,
    export_augur_cost_onnx,
    featurize_prompt_for_augur,
    generate_augur_calibration,
    validate_augur_cost_onnx,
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


class _MockHailoHubSocketServer:
    """Minimal Unix-domain binary IPC server matching hailo_hub_core framing."""

    def __init__(self, sock_path: Path, weights: AugurWeights, *, fail_infer: bool = False, infer_us: int = 320):
        self.sock_path = sock_path
        self.weights = weights
        self.fail_infer = fail_infer
        self.infer_us = infer_us
        self.calls: list[tuple[int, str, int]] = []
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if sock_path.exists():
            sock_path.unlink()
        self._srv.bind(os.fspath(sock_path))
        self._srv.listen(8)
        self._srv.settimeout(0.2)
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> _MockHailoHubSocketServer:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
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
            threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()

    def _handle_conn(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(1.0)
            while not self._stop.is_set():
                try:
                    hdr = _recv_exact(conn, REQ_HDR.size)
                except (ConnectionError, TimeoutError, OSError):
                    break
                cmd, name_len, payload_len = REQ_HDR.unpack(hdr)
                name = _recv_exact(conn, name_len).decode("utf-8")
                payload = _recv_exact(conn, payload_len)
                self.calls.append((cmd, name, payload_len))
                if cmd == CMD_LIST:
                    body = json.dumps({"slots": {"augur_cost": {"in_bytes": 256, "out_bytes": 32}}}).encode()
                    conn.sendall(RESP_HDR.pack(0, len(body), 10) + body)
                elif cmd == CMD_INFER:
                    if self.fail_infer or name != "augur_cost":
                        err = b"slot not found"
                        conn.sendall(RESP_HDR.pack(2, len(err), 0) + err)
                    else:
                        vec = np.frombuffer(payload, dtype="<f4")
                        out = augur_cost_reference(vec, self.weights).astype("<f4").tobytes()
                        conn.sendall(RESP_HDR.pack(0, len(out), self.infer_us) + out)
                elif cmd == CMD_LOAD:
                    body = json.dumps({"loaded": name, "spec": payload.decode("utf-8")}).encode()
                    conn.sendall(RESP_HDR.pack(0, len(body), 500) + body)
                else:
                    err = b"unknown cmd"
                    conn.sendall(RESP_HDR.pack(1, len(err), 0) + err)


class _MockEmbeddingHTTPServer:
    """Minimal HTTP server implementing POST /v1/embeddings like hailo_hub_api.py."""

    def __init__(self, embed_map: dict[str, np.ndarray] | None = None, *, status: int = 200):
        self.embed_map = embed_map or {}
        self.status = status
        self.requests: list[str] = []

        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args) -> None:
                pass

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(n).decode("utf-8"))
                inp = body.get("input", "")
                text = inp[0] if isinstance(inp, list) else str(inp)
                outer.requests.append(text)
                if self.path != "/v1/embeddings" or outer.status != 200:
                    payload = json.dumps({"error": "unavailable"}).encode()
                    self.send_response(outer.status if self.path == "/v1/embeddings" else 404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                vec = outer.embed_map.get(text)
                if vec is None:
                    # Deterministic normalized hash embedding per text.
                    seed = abs(hash(text)) % (2**31 - 1)
                    rng = np.random.default_rng(seed)
                    vec = rng.normal(0.0, 1.0, 512).astype(np.float32)
                    vec /= np.linalg.norm(vec)
                payload = json.dumps({
                    "object": "list",
                    "model": "tinyclip_vit_40m_32_text_19m_laion400m_text_encoder",
                    "data": [{"object": "embedding", "index": 0, "embedding": vec.tolist()}],
                    "usage": {"prompt_tokens": 12, "total_tokens": 12},
                    "infer_ms": 14.5,
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}"
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def __enter__(self) -> _MockEmbeddingHTTPServer:
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._srv.shutdown()
        self._srv.server_close()
        self._thread.join(timeout=2.0)


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    v = np.random.default_rng(seed).normal(0.0, 1.0, dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_featurize_prompt_shape_bounds_and_signals():
    emb = _unit_vec(7)
    code_f = featurize_prompt_for_augur(
        "```python\ndef ring_push(buf, x):\n    return buf.append(x)\n```\nDebug the pytest traceback and fix the bug.",
        embedding=emb,
        prefix_sim=0.91,
        queue_depths={"compact": 0, "flagship": 3, "coding": 1},
        context_tokens=8192,
    )
    assert code_f.shape == (AUGUR_FEAT_DIM,)
    assert code_f.dtype == np.float32
    assert np.isfinite(code_f).all()
    assert code_f[3] > 0.0  # code fence detected
    assert code_f[4] > 0.0  # coding keywords detected
    assert code_f[32] == pytest.approx(0.91, abs=1e-5)  # prefix_sim preserved
    assert code_f[36] == 1.0  # embedding present flag
    assert code_f[38] == 1.0  # long context >= 2048
    assert code_f[63] == 1.0  # constant bias anchor

    # Without embedding, semantic dims are cleanly zeroed and causal.
    compact_f = featurize_prompt_for_augur("What is the capital of France?")
    assert compact_f.shape == (AUGUR_FEAT_DIM,)
    assert np.allclose(compact_f[16:32], 0.0)
    assert compact_f[36] == 0.0
    assert compact_f[7] > 0.0  # compact QA marker


def test_reference_mlp_and_calibration_shapes():
    weights = default_augur_weights()
    assert weights.w1.shape == (AUGUR_HIDDEN_DIM, AUGUR_FEAT_DIM, 1, 1)
    assert weights.b1.shape == (AUGUR_HIDDEN_DIM,)
    assert weights.w2.shape == (AUGUR_OUT_DIM, AUGUR_HIDDEN_DIM, 1, 1)
    assert weights.b2.shape == (AUGUR_OUT_DIM,)
    assert len(AUGUR_OUTPUT_NAMES) == AUGUR_OUT_DIM

    calib = generate_augur_calibration(n_samples=128)
    assert calib.shape == (128, 1, 1, AUGUR_FEAT_DIM)
    assert calib.dtype == np.float32
    assert np.isfinite(calib).all()

    single = augur_cost_reference(calib[0, 0, 0], weights)
    assert single.shape == (AUGUR_OUT_DIM,)
    batch = augur_cost_reference(calib, weights)
    assert batch.shape == (128, 1, 1, AUGUR_OUT_DIM)
    np.testing.assert_allclose(batch[0, 0, 0], single, atol=1e-6)


def test_onnx_export_parity_and_compile_contract(tmp_path: Path, monkeypatch):
    pytest.importorskip("onnx")
    weights = default_augur_weights()
    calib = generate_augur_calibration(n_samples=32)
    onnx_path = tmp_path / "augur_cost.onnx"
    export_augur_cost_onnx(onnx_path, weights)
    assert onnx_path.is_file()

    report = validate_augur_cost_onnx(onnx_path, weights, calib[:8])
    assert report["passed"] is True
    assert report["max_abs_err"] < 1e-4

    # Verify DFC compile contract uses hw_arch='hailo10h' and a16_w16 precision.
    sdk = MagicMock()
    runner = sdk.ClientRunner.return_value
    runner.compile.return_value = b"FAKE_HEF_BYTES"
    monkeypatch.setitem(sys.modules, "hailo_sdk_client", sdk)

    out_hef = tmp_path / "augur_cost.hef"
    info = compile_augur_cost_hef(onnx_path, calib, out_hef)
    assert out_hef.read_bytes() == b"FAKE_HEF_BYTES"
    sdk.ClientRunner.assert_called_once_with(hw_arch="hailo10h")
    script_arg = runner.load_model_script.call_args.args[0]
    assert "precision_mode=a16_w16" in script_arg
    assert AUGUR_DFC_MODEL_SCRIPT.strip() == script_arg.strip()
    opt_arr = runner.optimize.call_args.args[0]
    assert opt_arr.shape == (32, 1, 1, AUGUR_FEAT_DIM)
    assert opt_arr.dtype == np.float32
    assert info["precision"] == "a16_w16"
    assert info["hef_bytes"] == len(b"FAKE_HEF_BYTES")


def test_semantic_prefix_cache_affinity_and_lru_eviction():
    cache = SemanticPrefixCache(max_entries=3, similarity_threshold=0.80)
    v_coding = _unit_vec(101)
    v_coding_paraphrase = v_coding + 0.08 * _unit_vec(102)
    v_coding_paraphrase /= np.linalg.norm(v_coding_paraphrase)
    v_math = _unit_vec(201)
    v_chat = _unit_vec(301)
    v_extra = _unit_vec(401)

    cache.record("coding-gpu", v_coding, key="conv-1", prompt_tokens=4096)
    cache.record("flagship-gpu", v_math, key="conv-2", prompt_tokens=2048)
    cache.record("compact-gpu", v_chat, key="conv-3", prompt_tokens=128)

    # Semantically similar paraphrase (not byte-identical) hits warm coding-gpu.
    hit = cache.lookup(v_coding_paraphrase)
    assert hit is not None
    assert hit.backend == "coding-gpu"
    assert hit.similarity > 0.90
    assert hit.prompt_tokens == 4096

    # Because conv-1 was just touched by lookup, conv-2 is now the LRU entry.
    cache.record("extra-gpu", v_extra, key="conv-4", prompt_tokens=512)
    assert len(cache) == 3
    assert cache.stats()["evictions"] == 1
    assert cache.lookup(v_math) is None  # conv-2 evicted
    assert cache.lookup(v_coding_paraphrase) is not None  # conv-1 retained

    # Respects allowed_backends filter.
    filtered = cache.lookup(v_coding_paraphrase, allowed_backends={"compact-gpu"})
    assert filtered is None


def test_npu_fleet_router_mock_socket_and_http_with_semantic_stickiness(tmp_path: Path):
    weights = default_augur_weights()
    sock_path = tmp_path / "hailo-hub.sock"
    base_emb = _unit_vec(55)
    near_emb = base_emb + 0.06 * _unit_vec(56)
    near_emb /= np.linalg.norm(near_emb)

    p1 = "Analyze the trade-offs of Raft consensus and prove safety under network partitions."
    p2 = "Can you summarize how Raft handles split votes in one quick sentence?"

    with (
        _MockHailoHubSocketServer(sock_path, weights, infer_us=285) as srv,
        _MockEmbeddingHTTPServer({p1: base_emb, p2: near_emb}) as http_srv,
    ):
        router = NpuFleetRouter(
            hub_sock=os.fspath(sock_path),
            hub_http_url=http_srv.url,
            weights=weights,
            tier_backends={"compact": "ep-compact", "flagship": "ep-flagship", "coding": "ep-coding"},
        )

        d1 = router.route(p1, context_tokens=4096)
        assert isinstance(d1, RouteDecision)
        assert d1.source == "npu"
        assert d1.tier == "flagship"
        assert d1.target_backend == "ep-flagship"
        assert d1.dflash2_prefill is True
        assert d1.augur_us == pytest.approx(285.0)
        assert d1.embed_ms > 0.0

        # Follow-up paraphrase carries high semantic similarity -> sticks to warm ep-flagship!
        d2 = router.route(p2, context_tokens=4096)
        assert d2.source == "npu"
        assert d2.semantic_prefix_sim > 0.90
        assert d2.target_backend == "ep-flagship"
        assert d2.prefix_backend == "ep-flagship"
        assert len([c for c in srv.calls if c[0] == CMD_INFER and c[1] == "augur_cost"]) == 2
        assert len(http_srv.requests) == 2

        # Verify socket client list_slots & load_slot helpers against mock hub.
        client = HailoHubSocketClient(os.fspath(sock_path))
        assert "augur_cost" in client.list_slots()["slots"]
        loaded = client.load_slot("augur_cost", "/tmp/augur_cost.hef", "float32", "float32")
        assert loaded["loaded"] == "augur_cost"


def test_npu_fleet_router_fail_open_cpu_fallback(tmp_path: Path):
    missing_sock = os.fspath(tmp_path / "does-not-exist.sock")
    router = NpuFleetRouter(
        hub_sock=missing_sock,
        hub_http_url="http://127.0.0.1:1",  # unreachable port
        tier_backends={"compact": "compact-ep", "flagship": "flagship-ep", "coding": "coding-ep"},
        timeout_s=0.2,
    )
    decision = router.route("Write a Python pytest test and fix this git diff traceback.", context_tokens=1024)
    assert decision.source == "cpu-fallback"
    assert decision.tier == "coding"
    assert decision.target_backend == "coding-ep"
    assert decision.embed_ms == 0.0
    assert decision.augur_us >= 0.0
    assert decision.semantic_prefix_sim == 0.0


def test_routing_accuracy_across_compact_flagship_coding_prompts(tmp_path: Path):
    router = NpuFleetRouter(
        hub_sock=os.fspath(tmp_path / "absent.sock"),
        hub_http_url="http://127.0.0.1:1",
        timeout_s=0.1,
    )
    cases = [
        # Compact prompts
        ("What is the capital of France?", 32, "compact", "short"),
        ("Convert 72 degrees Fahrenheit to Celsius.", 24, "compact", "short"),
        ("Hi, give me a one sentence summary of what DNS does.", 40, "compact", "short"),
        ("List three quick dinner ideas with chicken and rice.", 36, "compact", "short"),
        # Flagship reasoning/architecture prompts
        (
            "Analyze the trade-offs of distributed consensus protocols and prove "
            "liveness under partial synchrony step by step.",
            2048,
            "flagship",
            "medium",
        ),
        (
            "Derive the mathematical proof for why gradient descent converges on "
            "convex Lipschitz objectives and compare step-size schedules in depth.",
            4096,
            "flagship",
            "long",
        ),
        (
            "Design a multi-region distributed system architecture comparing "
            "memory bandwidth, tail latency, and fault tolerance trade-offs.",
            1536,
            "flagship",
            "medium",
        ),
        (
            "Synthesize the root cause of cascading retries in service meshes and "
            "evaluate backpressure strategies step by step.",
            6144,
            "flagship",
            "long",
        ),
        # Coding prompts
        (
            "```python\ndef parse_frame(buf):\n    return buf[:4]\n```\n"
            "Debug this Python traceback and write pytest unit tests for edge cases.",
            1024,
            "coding",
            "medium",
        ),
        (
            "Implement a C++17 lock-free ring buffer and fix the race condition in the CUDA kernel unit test.",
            2048,
            "coding",
            "medium",
        ),
        (
            "Refactor this SQL migration script, inspect the git diff, and patch the failing CI check.",
            512,
            "coding",
            "medium",
        ),
        (
            "Write a Rust CLI parser using struct frames over Unix sockets and benchmark throughput with curl.",
            8192,
            "coding",
            "long",
        ),
    ]
    correct_tier = 0
    for prompt, ctx_tokens, expected_tier, expected_len in cases:
        d = router.route(prompt, context_tokens=ctx_tokens, record_prefix=False)
        if d.tier == expected_tier:
            correct_tier += 1
        assert d.tier == expected_tier, f"prompt={prompt!r} got={d.tier} expected={expected_tier} scores={d.scores}"
        if expected_len == "short":
            assert d.expected_length_bucket == "short"
        elif expected_len == "long":
            assert d.expected_length_bucket == "long"
            assert d.dflash2_prefill is True
    assert correct_tier == len(cases)


def test_fleet_mesh_choose_backend_with_npu_hook(tmp_path: Path):
    cfg = fleet_mesh.m5_m2_rx9070_topology(
        primary_model="Qwen4-35B-A3B-4bit",
        rx9070_models=("Qwen4-35B-A3B-4bit",),
    )
    mesh = fleet_mesh.FleetMeshRouter(cfg)
    body = {
        "model": "Qwen4-35B-A3B-4bit",
        "messages": [
            {"role": "user", "content": "Debug this Python traceback and write a pytest fix for the SQL bug."}
        ],
    }

    # Without npu_router, exact standard behavior is preserved.
    base_plan, none_decision = fleet_mesh.choose_backend_with_npu(mesh, body, npu_router=None)
    assert none_decision is None
    assert base_plan.chosen.endpoint.id == "m5-primary"

    # With npu_router mapping coding tier -> m2-rx9070-chat, promotes healthy peer endpoint.
    npu = NpuFleetRouter(
        hub_sock=os.fspath(tmp_path / "absent.sock"),
        hub_http_url="http://127.0.0.1:1",
        tier_backends={"compact": "m5-primary", "flagship": "m5-primary", "coding": "m2-rx9070-chat"},
        timeout_s=0.1,
    )
    npu_plan, decision = fleet_mesh.choose_backend_with_npu(mesh, body, npu_router=npu)
    assert decision is not None
    assert decision.tier == "coding"
    assert npu_plan.chosen.endpoint.id == "m2-rx9070-chat"
    # All fallback candidates remain intact.
    assert {c.endpoint.id for c in npu_plan.candidates} == {c.endpoint.id for c in base_plan.candidates}

    # Failing npu_router fails open cleanly to base FleetMesh plan.
    broken = MagicMock()
    broken.route.side_effect = RuntimeError("hub exploded")
    fb_plan, fb_decision = fleet_mesh.choose_backend_with_npu(mesh, body, npu_router=broken)
    assert fb_decision is None
    assert fb_plan.chosen.endpoint.id == base_plan.chosen.endpoint.id


def test_partial_hub_failure_and_queue_pressure(tmp_path: Path):
    weights = default_augur_weights()
    sock_path = tmp_path / "hailo-hub-partial.sock"
    emb = _unit_vec(77)
    prompt = "Analyze distributed consensus trade-offs and prove safety."

    # 1) Socket fails infer (missing slot) while HTTP embedder works -> cpu-fallback with live embedding.
    with (
        _MockHailoHubSocketServer(sock_path, weights, fail_infer=True),
        _MockEmbeddingHTTPServer({prompt: emb}) as http_srv,
    ):
        r1 = NpuFleetRouter(hub_sock=os.fspath(sock_path), hub_http_url=http_srv.url, weights=weights)
        d1 = r1.route(prompt, context_tokens=2048)
        assert d1.source == "cpu-fallback"
        assert d1.embed_ms > 0.0
        assert d1.tier == "flagship"

    # 2) HTTP embedder returns 503 while socket infer works -> npu augur with lexical features.
    with (
        _MockHailoHubSocketServer(sock_path, weights, infer_us=310),
        _MockEmbeddingHTTPServer({}, status=503) as http_srv,
    ):
        r2 = NpuFleetRouter(hub_sock=os.fspath(sock_path), hub_http_url=http_srv.url, weights=weights)
        d2 = r2.route(prompt, context_tokens=2048)
        assert d2.source == "npu"
        assert d2.embed_ms == 0.0
        assert d2.augur_us == pytest.approx(310.0)
        assert d2.tier == "flagship"

    # 3) Heavy queue saturation lowers kv_sticky_bonus compared to idle queue.
    f_idle = featurize_prompt_for_augur(
        prompt, embedding=emb, prefix_sim=0.90, queue_depths={"a": 0, "b": 0}, context_tokens=2048
    )
    f_busy = featurize_prompt_for_augur(
        prompt, embedding=emb, prefix_sim=0.90, queue_depths={"a": 8, "b": 8}, context_tokens=2048
    )
    s_idle = augur_cost_reference(f_idle, weights)
    s_busy = augur_cost_reference(f_busy, weights)
    assert s_idle[7] > s_busy[7]

