"""Tests for hybrid semantic (TinyCLIP) + coda_kv_scorer sparse-KV eviction and Unix-socket pooling."""

from __future__ import annotations

import copy
import http.server
import json
import os
import socket
import struct
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from hccomposer.npu_control import (
    CMD_INFER_BATCH,
    CODA_KV_FEAT_DIM,
    CODA_KV_PAGES,
    CODA_KV_SLOT,
    NpuSparseKvCompactor,
    _extract_query_text,
    _tail_query_from_text,
    cpu_score_kv_features,
    split_text_pages,
)
from hccomposer.npu_router import (
    CMD_INFER,
    REQ_HDR,
    RESP_HDR,
    HailoHubSocketClient,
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


class _ConfigurableMockHub:
    """Mock Hailo Unix-socket hub configurable for keep-alive vs 1-shot and CMD_INFER_BATCH support."""

    def __init__(
        self,
        sock_path: Path,
        *,
        one_shot: bool = False,
        support_batch: bool = True,
    ) -> None:
        self.sock_path = sock_path
        self.one_shot = one_shot
        self.support_batch = support_batch
        self.accept_count = 0
        self.cmds: list[tuple[int, str, int]] = []
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        if sock_path.exists():
            sock_path.unlink()
        self._srv.bind(os.fspath(sock_path))
        self._srv.listen(16)
        self._srv.settimeout(0.1)
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def __enter__(self) -> _ConfigurableMockHub:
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
            with self._lock:
                self.accept_count += 1
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _score_coda_chunk(self, chunk: bytes) -> bytes:
        arr = np.frombuffer(chunk, dtype="<f4").reshape(CODA_KV_PAGES, CODA_KV_FEAT_DIM)
        return cpu_score_kv_features(arr).astype("<f4").tobytes()

    def _handle(self, conn: socket.socket) -> None:
        item_bytes = CODA_KV_PAGES * CODA_KV_FEAT_DIM * 4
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
                with self._lock:
                    self.cmds.append((cmd, slot, payload_len))

                if cmd == CMD_INFER and slot == CODA_KV_SLOT and payload_len == item_bytes:
                    out = self._score_coda_chunk(payload)
                    conn.sendall(RESP_HDR.pack(0, len(out), 350) + out)
                elif cmd == CMD_INFER_BATCH and slot == CODA_KV_SLOT:
                    if not self.support_batch:
                        err = b"unknown cmd=5"
                        conn.sendall(RESP_HDR.pack(1, len(err), 0) + err)
                    else:
                        (count,) = struct.unpack("<I", payload[:4])
                        body = payload[4:]
                        assert len(body) == count * item_bytes
                        outs = [
                            self._score_coda_chunk(body[i * item_bytes : (i + 1) * item_bytes])
                            for i in range(count)
                        ]
                        out = b"".join(outs)
                        conn.sendall(RESP_HDR.pack(0, len(out), 350 * count) + out)
                else:
                    err = f"bad cmd/slot {cmd}:{slot}".encode()
                    conn.sendall(RESP_HDR.pack(1, len(err), 0) + err)

                if self.one_shot:
                    break


@contextmanager
def _serve_embeddings(
    embed_fn,
    *,
    reject_list_input: bool = False,
    raw_override: tuple[int, bytes] | None = None,
):
    requests_log: list[dict[str, Any]] = []
    lock = threading.Lock()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            raw_req = self.rfile.read(n)
            req_doc = json.loads(raw_req.decode("utf-8"))
            with lock:
                requests_log.append(req_doc)

            if raw_override is not None:
                code, payload = raw_override
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            inp = req_doc.get("input")
            if reject_list_input and isinstance(inp, list):
                err = json.dumps({"error": "only single string input supported"}).encode()
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return

            texts = [inp] if isinstance(inp, str) else list(inp)
            data = []
            for idx, txt in enumerate(texts):
                vec = np.asarray(embed_fn(txt), dtype=np.float32)
                data.append({"object": "embedding", "index": idx, "embedding": [float(x) for x in vec]})
            body = json.dumps(
                {
                    "object": "list",
                    "model": "tinyclip_mock",
                    "data": data,
                    "infer_ms": 1.5 * len(texts),
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}", requests_log
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def _make_long_doc_with_needles(*, n_pages: int = 28) -> tuple[str, str, str]:
    """Build a >16K-char prompt with a zero-keyword-overlap semantic needle and an exact-keyword needle."""
    filler_pages = [
        f"Archive entry {i:03d}: ordinary meteorological barometric humidity observation station log "
        + ("routine atmospheric pressure reading nominal baseline " * 9)
        for i in range(n_pages)
    ]
    filler_pages[0] = "SINK_HEADER_0: System calibration rules and safety verification directives."
    filler_pages[1] = "SINK_HEADER_1: Record every hardware parameter accurately."
    # Zero keyword overlap with query: "What cooling paste identifier did the manifold assembly require?"
    semantic_needle = (
        "THERMAL_SPEC_NOTE: Apply thermal grease compound KRYO-9921 thinly across bronze flange joints "
        "before torquing fasteners to 4.75 Newton-meters."
    )
    filler_pages[5] = semantic_needle
    # Exact keyword needle for a second check
    keyword_needle = (
        "AUXILIARY_LOG: The manifold assembly valve clearance tolerance is 0.14 millimeters under load."
    )
    filler_pages[10] = keyword_needle
    filler_pages[-1] = "RECENT_TAIL_FINAL: Summarize findings for engineering review."
    return "\n\n".join(filler_pages), semantic_needle, keyword_needle


def _topic_embed(text: str) -> np.ndarray:
    """Deterministic 8-D semantic space mapping cooling-paste query & thermal-grease needle together."""
    low = text.lower()
    if any(k in low for k in ("cooling paste", "thermal grease", "kryo-9921")):
        return np.array([0.96, 0.25, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    if "valve clearance" in low or "manifold" in low:
        return np.array([0.10, 0.10, 0.95, 0.20, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return np.array([0.0, 0.0, 0.05, 0.05, 0.95, 0.25, 0.10, 0.05], dtype=np.float32)


def test_zero_keyword_overlap_semantic_needle_kept_and_keyword_needle_preserved(tmp_path: Path):
    doc, semantic_needle, keyword_needle = _make_long_doc_with_needles(n_pages=28)
    query = "What cooling paste identifier did the manifold assembly require?"
    # Confirm literally zero word overlap between query and semantic_needle!
    q_words = set(query.lower().replace("?", "").split())
    n_words = set(semantic_needle.lower().replace(":", "").replace(".", "").split())
    assert q_words.isdisjoint(n_words)

    body = {
        "model": "compact-4b",
        "messages": [
            {"role": "system", "content": doc},
            {"role": "user", "content": query},
        ],
    }

    sock_path = tmp_path / "hub.sock"
    with _ConfigurableMockHub(sock_path) as _hub, _serve_embeddings(_topic_embed) as (hub_url, reqs):
        # 1. Baseline lexical-only compactor misses the zero-keyword-overlap semantic needle at page 5.
        lex_only = NpuSparseKvCompactor(
            hub_sock=os.fspath(sock_path),
            hub_http_url=None,
            min_chars=4000,
            keep_ratio=0.30,
            sink_pages=2,
            recent_pages=4,
        )
        lex_out, lex_stats = lex_only.compact_request(body)
        assert lex_stats["evicted"] is True
        assert lex_stats["semantic_used"] is False
        assert "KRYO-9921" not in lex_out["messages"][0]["content"]

        # 2. Hybrid semantic + coda_kv_scorer preserves BOTH the zero-overlap needle AND exact-keyword needle!
        hybrid = NpuSparseKvCompactor(
            hub_sock=os.fspath(sock_path),
            hub_http_url=hub_url,
            semantic_weight=0.55,
            min_chars=4000,
            keep_ratio=0.30,
            sink_pages=2,
            recent_pages=4,
        )
        orig_snapshot = copy.deepcopy(body)
        hyb_out, hyb_stats = hybrid.compact_request(body)
        assert body == orig_snapshot
        assert hyb_stats["evicted"] is True
        assert hyb_stats["semantic_used"] is True
        assert hyb_stats["backend"] == "hailo-hub"
        assert hyb_stats["pages_evicted"] >= 16
        compacted = hyb_out["messages"][0]["content"]
        assert "SINK_HEADER_0" in compacted
        assert "SINK_HEADER_1" in compacted
        assert "RECENT_TAIL_FINAL" in compacted
        assert "KRYO-9921" in compacted
        assert "valve clearance tolerance" in compacted
        assert len(reqs) == 1  # single batched POST /v1/embeddings for query + 22 middle pages

        tele = hybrid.telemetry()
        assert tele["semantic_calls"] == 1
        assert tele["embed_cache_hits"] == 0
        assert tele["embed_cache_misses"] > 0
        assert tele["semantic_ms_total"] >= 0.0
        assert keyword_needle in compacted


def test_embedding_lru_cache_hits_batching_and_single_string_fallback(tmp_path: Path):
    doc, _, _ = _make_long_doc_with_needles(n_pages=28)
    body = {
        "model": "compact-4b",
        "messages": [
            {"role": "system", "content": doc},
            {"role": "user", "content": "What cooling paste identifier did the manifold assembly require?"},
        ],
    }
    pages = split_text_pages(doc, target_chars=384, max_pages=256)
    n_middle = len(pages) - 2 - 4

    with _serve_embeddings(_topic_embed) as (hub_url, reqs):
        comp = NpuSparseKvCompactor(
            hub_sock=os.fspath(tmp_path / "absent.sock"),
            hub_http_url=hub_url,
            min_chars=4000,
            keep_ratio=0.30,
            sink_pages=2,
            recent_pages=4,
            embed_cache_max_entries=2048,
        )
        # Call 1: cold cache -> 1 batched HTTP call for query + all middle pages.
        _, s1 = comp.compact_request(body)
        assert s1["semantic_used"] is True
        assert len(reqs) == 1
        t1 = comp.telemetry()
        assert t1["semantic_calls"] == 1
        assert t1["embed_cache_hits"] == 0
        assert t1["embed_cache_misses"] == 1 + n_middle

        # Call 2: exact same prompt -> 0 HTTP calls, 100% cache hits!
        _, s2 = comp.compact_request(body)
        assert s2["semantic_used"] is True
        assert len(reqs) == 1  # zero new HTTP calls!
        t2 = comp.telemetry()
        assert t2["semantic_calls"] == 2
        assert t2["embed_cache_hits"] == 1 + n_middle
        assert t2["embed_cache_misses"] == 1 + n_middle

        # Call 3: new follow-up query over the same document -> only 1 new query text sent over HTTP!
        body_turn2 = {
            "model": "compact-4b",
            "messages": [
                {"role": "system", "content": doc},
                {"role": "user", "content": "Which flange compound was required for thermal transfer?"},
            ],
        }
        _, s3 = comp.compact_request(body_turn2)
        assert s3["semantic_used"] is True
        assert len(reqs) == 2
        assert isinstance(reqs[-1]["input"], str) or len(reqs[-1]["input"]) == 1
        t3 = comp.telemetry()
        assert t3["embed_cache_hits"] == 1 + 2 * n_middle
        assert t3["embed_cache_misses"] == 2 + n_middle

    # Verify batch chunking <= 32 texts per HTTP request on a 45-page document.
    big_doc, _, _ = _make_long_doc_with_needles(n_pages=46)
    big_body = {
        "model": "compact-4b",
        "messages": [
            {"role": "system", "content": big_doc},
            {"role": "user", "content": "What cooling paste identifier was needed?"},
        ],
    }
    with _serve_embeddings(_topic_embed) as (hub_url, reqs):
        comp_big = NpuSparseKvCompactor(
            hub_sock=os.fspath(tmp_path / "absent.sock"),
            hub_http_url=hub_url,
            min_chars=4000,
            keep_ratio=0.30,
            sink_pages=2,
            recent_pages=4,
        )
        out_big, stats_big = comp_big.compact_request(big_body)
        assert stats_big["semantic_used"] is True
        assert "KRYO-9921" in out_big["messages"][0]["content"]
        assert len(reqs) >= 2
        for r in reqs:
            inp = r["input"]
            assert (1 if isinstance(inp, str) else len(inp)) <= 32

    # Verify graceful sequential fallback when hub only accepts single-string `input`.
    with _serve_embeddings(_topic_embed, reject_list_input=True) as (hub_url, reqs):
        comp_seq = NpuSparseKvCompactor(
            hub_sock=os.fspath(tmp_path / "absent.sock"),
            hub_http_url=hub_url,
            min_chars=4000,
            keep_ratio=0.30,
            sink_pages=2,
            recent_pages=4,
            embed_cache_max_entries=8,
        )
        out_seq, stats_seq = comp_seq.compact_request(body)
        assert stats_seq["semantic_used"] is True
        assert "KRYO-9921" in out_seq["messages"][0]["content"]
        assert any(isinstance(r["input"], str) for r in reqs)
        # Bounded LRU capacity is strictly respected.
        assert comp_seq.telemetry()["embed_cache_entries"] == 8


@pytest.mark.parametrize(
    "case",
    [
        "unreachable",
        "http_500",
        "malformed_json",
        "deep_recursion",
        "bool_and_str",
        "overflow_int",
        "nan_value",
        "wrong_count",
        "zero_vector",
    ],
)
def test_semantic_http_failures_fail_open_cleanly(tmp_path: Path, case: str):
    doc, _, _ = _make_long_doc_with_needles(n_pages=28)
    body = {
        "model": "compact-4b",
        "messages": [
            {"role": "system", "content": doc},
            {"role": "user", "content": "What is the manifold assembly valve clearance tolerance?"},
        ],
    }
    sock_path = tmp_path / "hub.sock"

    raw_cases: dict[str, tuple[int, bytes]] = {
        "http_500": (500, b'{"error":"internal error"}'),
        "malformed_json": (200, b"{not valid json"),
        "deep_recursion": (200, (b"[" * 5000) + (b"]" * 5000)),
        "bool_and_str": (200, b'{"data":[{"index":0,"embedding":[true,"2"]}]}'),
        "overflow_int": (200, ('{"data":[{"index":0,"embedding":[' + ("1" + "0" * 400) + "]}").encode() + b"}"),
        "nan_value": (200, b'{"data":[{"index":0,"embedding":[NaN, 1.0]}]}'),
        "wrong_count": (200, b'{"data":[{"index":0,"embedding":[1.0, 0.0]}]}'),
        "zero_vector": (200, b'{"data":[{"index":0,"embedding":[0.0, 0.0, 0.0]}]}'),
    }

    with _ConfigurableMockHub(sock_path) as _hub:
        if case == "unreachable":
            comp = NpuSparseKvCompactor(
                hub_sock=os.fspath(sock_path),
                hub_http_url="http://127.0.0.1:1",
                min_chars=4000,
                keep_ratio=0.35,
                sink_pages=2,
                recent_pages=4,
                timeout_s=0.3,
            )
            out, stats = comp.compact_request(body)
        else:
            with _serve_embeddings(_topic_embed, raw_override=raw_cases[case]) as (hub_url, _):
                comp = NpuSparseKvCompactor(
                    hub_sock=os.fspath(sock_path),
                    hub_http_url=hub_url,
                    min_chars=4000,
                    keep_ratio=0.35,
                    sink_pages=2,
                    recent_pages=4,
                    timeout_s=0.5,
                )
                out, stats = comp.compact_request(body)

        assert stats["evicted"] is True
        assert stats["backend"] == "hailo-hub"
        assert stats["semantic_used"] is False
        assert "SINK_HEADER_0" in out["messages"][0]["content"]
        assert "RECENT_TAIL_FINAL" in out["messages"][0]["content"]
        assert "valve clearance tolerance" in out["messages"][0]["content"]
        assert comp.telemetry()["semantic_calls"] == 0


def test_persistent_socket_reuse_oneshot_reconnect_and_cmd_infer_batch_fallback(tmp_path: Path):
    rng = np.random.default_rng(12345)
    feats_small = rng.uniform(0.0, 1.0, (24, CODA_KV_FEAT_DIM)).astype(np.float32)
    feats_multi = rng.uniform(0.0, 1.0, (140, CODA_KV_FEAT_DIM)).astype(np.float32)  # 3 x 64-page batches

    # 1. Keep-alive hub with CMD_INFER_BATCH=5: single persistent socket reused across threads & calls!
    sock_ka = tmp_path / "ka.sock"
    with _ConfigurableMockHub(sock_ka, one_shot=False, support_batch=True) as hub:
        comp = NpuSparseKvCompactor(hub_sock=os.fspath(sock_ka), keep_ratio=0.4)
        # Run across separate threads to prove locked persistent pool reuses ONE socket across threads.
        results: list[dict[str, Any]] = []
        errors: list[Exception] = []

        def _worker() -> None:
            try:
                results.append(comp.evict_pages(feats_small))
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        assert not errors
        assert len(results) == 4
        assert all(r["backend"] == "hailo-hub" for r in results)
        assert hub.accept_count == 1  # single persistent Unix socket reused across all 4 threads!

        # Multi-batch (>64 pages) uses CMD_INFER_BATCH = 5 in ONE round-trip on the SAME socket!
        res_batch = comp.evict_pages(feats_multi, keep_ratio=0.35)
        assert res_batch["backend"] == "hailo-hub"
        assert res_batch["n_pages"] == 140
        assert hub.accept_count == 1
        assert any(cmd == CMD_INFER_BATCH and slot == CODA_KV_SLOT for cmd, slot, _ in hub.cmds)

        # Verify scores match CPU reference exactly.
        ref_comp = NpuSparseKvCompactor(hub_sock=os.fspath(tmp_path / "absent.sock"), keep_ratio=0.35)
        res_ref = ref_comp.evict_pages(feats_multi, keep_ratio=0.35)
        assert res_batch["keep_mask"] == res_ref["keep_mask"]

    # 2. 1-shot hub (closes socket after every single response): transparent 1-shot reconnect succeeds!
    sock_os = tmp_path / "oneshot.sock"
    with _ConfigurableMockHub(sock_os, one_shot=True, support_batch=False) as hub_os:
        comp_os = NpuSparseKvCompactor(hub_sock=os.fspath(sock_os), keep_ratio=0.4)
        for _ in range(3):
            r = comp_os.evict_pages(feats_small)
            assert r["backend"] == "hailo-hub"
        assert hub_os.accept_count == 3

    # 3. Older keep-alive hub rejecting CMD_INFER_BATCH (status=1): falls back cleanly to sequential CMD_INFER=1!
    sock_old = tmp_path / "old.sock"
    with _ConfigurableMockHub(sock_old, one_shot=False, support_batch=False) as hub_old:
        comp_old = NpuSparseKvCompactor(hub_sock=os.fspath(sock_old), keep_ratio=0.35)
        r1 = comp_old.evict_pages(feats_multi, keep_ratio=0.35)
        assert r1["backend"] == "hailo-hub"
        batch_attempts_1 = [c for c in hub_old.cmds if c[0] == CMD_INFER_BATCH]
        infer_calls_1 = [c for c in hub_old.cmds if c[0] == CMD_INFER]
        assert len(batch_attempts_1) == 1
        assert len(infer_calls_1) == 3  # 140 pages -> 3 batches of 64

        # Second multi-batch call remembers batch unsupported on this connection (no wasted CMD_INFER_BATCH).
        r2 = comp_old.evict_pages(feats_multi, keep_ratio=0.35)
        assert r2["backend"] == "hailo-hub"
        assert r2["keep_mask"] == r1["keep_mask"]
        assert len([c for c in hub_old.cmds if c[0] == CMD_INFER_BATCH]) == 1
        assert len([c for c in hub_old.cmds if c[0] == CMD_INFER]) == 6
        assert hub_old.accept_count == 1

    # Direct client close() is idempotent.
    client = HailoHubSocketClient(os.fspath(tmp_path / "absent.sock"))
    client.close()
    client.close()


def test_from_env_semantic_configuration_and_validation():
    assert NpuSparseKvCompactor.from_env({}) is None

    c_lex = NpuSparseKvCompactor.from_env({"SPLICE_NPU_KV_EVICT": "1"})
    assert c_lex is not None
    assert c_lex.hub_http_url is None

    c_sem = NpuSparseKvCompactor.from_env({"SPLICE_NPU_KV_EVICT": "1", "SPLICE_NPU_KV_SEMANTIC": "1"})
    assert c_sem is not None
    assert c_sem.hub_http_url == "http://127.0.0.1:8895"
    assert c_sem.semantic_weight == pytest.approx(0.55)

    c_url = NpuSparseKvCompactor.from_env(
        {"SPLICE_NPU_KV_EVICT": "1", "SPLICE_NPU_HUB_URL": "http://127.0.0.1:9911/"}
    )
    assert c_url is not None
    assert c_url.hub_http_url == "http://127.0.0.1:9911"

    c_off = NpuSparseKvCompactor.from_env(
        {
            "SPLICE_NPU_KV_EVICT": "1",
            "SPLICE_NPU_KV_SEMANTIC": "0",
            "SPLICE_NPU_HUB_URL": "http://127.0.0.1:9911",
        }
    )
    assert c_off is not None
    assert c_off.hub_http_url is None

    with pytest.raises(ValueError, match="semantic_weight"):
        NpuSparseKvCompactor(semantic_weight=1.5)
    with pytest.raises(ValueError, match="hub_http_url"):
        NpuSparseKvCompactor(hub_http_url="file:///etc/passwd")


def test_reused_socket_timeout_does_not_replay_and_transient_batch_error_preserves_batch(tmp_path: Path):
    item_bytes = CODA_KV_PAGES * CODA_KV_FEAT_DIM * 4
    sock_path = tmp_path / "flaky.sock"
    stop = threading.Event()
    received: list[tuple[int, str]] = []
    lock = threading.Lock()
    state = {"slow_next": False, "fail_batch_transient": True}

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(os.fspath(sock_path))
    srv.listen(8)
    srv.settimeout(0.1)

    def _serve() -> None:
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break

            def _handle(c: socket.socket) -> None:
                with c:
                    c.settimeout(1.0)
                    while not stop.is_set():
                        try:
                            hdr = _recv_exact(c, REQ_HDR.size)
                        except (ConnectionError, TimeoutError, OSError):
                            break
                        cmd, name_len, payload_len = REQ_HDR.unpack(hdr)
                        slot = _recv_exact(c, name_len).decode("utf-8")
                        payload = _recv_exact(c, payload_len)
                        with lock:
                            received.append((cmd, slot))
                            slow = state["slow_next"]
                            if slow:
                                state["slow_next"] = False
                            fail_transient = cmd == CMD_INFER_BATCH and state["fail_batch_transient"]
                            if fail_transient:
                                state["fail_batch_transient"] = False
                        if slow:
                            time.sleep(0.35)
                            break
                        if cmd == CMD_INFER:
                            out = np.zeros(CODA_KV_PAGES, dtype="<f4").tobytes()
                            c.sendall(RESP_HDR.pack(0, len(out), 100) + out)
                        elif cmd == CMD_INFER_BATCH:
                            if fail_transient:
                                err = b"hailo transient busy"
                                c.sendall(RESP_HDR.pack(4, len(err), 0) + err)
                            else:
                                (count,) = struct.unpack("<I", payload[:4])
                                out = np.zeros(CODA_KV_PAGES * count, dtype="<f4").tobytes()
                                c.sendall(RESP_HDR.pack(0, len(out), 100 * count) + out)

            threading.Thread(target=_handle, args=(conn,), daemon=True).start()

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    try:
        # 1. Timeout on a REUSED socket closes socket and raises immediately without replaying the call!
        client = HailoHubSocketClient(os.fspath(sock_path), timeout_s=0.1)
        payload = b"\x00" * item_bytes
        client.infer(CODA_KV_SLOT, payload)  # establishes persistent socket
        with lock:
            state["slow_next"] = True
            count_before = len(received)
        with pytest.raises(TimeoutError):
            client.infer(CODA_KV_SLOT, payload)
        with lock:
            assert len(received) == count_before + 1  # strictly 1 attempt, no replay on timeout!
        # Next call reconnects cleanly and succeeds.
        raw, _ = client.infer(CODA_KV_SLOT, payload)
        assert len(raw) == CODA_KV_PAGES * 4

        # 2. Transient status=4 on CMD_INFER_BATCH does NOT disable _batch_supported permanently!
        rng = np.random.default_rng(77)
        feats_multi = rng.uniform(0.0, 1.0, (130, CODA_KV_FEAT_DIM)).astype(np.float32)
        comp = NpuSparseKvCompactor(hub_sock=os.fspath(sock_path), keep_ratio=0.35, timeout_s=0.5)
        r_transient = comp.evict_pages(feats_multi)
        assert r_transient["backend"] == "cpu-fallback"  # failed open on transient status=4
        r_recovered = comp.evict_pages(feats_multi)
        assert r_recovered["backend"] == "hailo-hub"
        with lock:
            batch_cmds = [c for c in received if c[0] == CMD_INFER_BATCH]
            assert len(batch_cmds) == 2  # still used CMD_INFER_BATCH on second call!
    finally:
        stop.set()
        thread.join(timeout=2.0)
        srv.close()
        if sock_path.exists():
            sock_path.unlink()


def test_dimension_switch_clears_cache_without_contamination_and_zero_middle_budget_skips_http(tmp_path: Path):
    doc, _, _ = _make_long_doc_with_needles(n_pages=20)
    query1 = "What cooling paste identifier did the manifold assembly require?"
    query2 = "Which bronze flange compound was specified?"
    mode = {"dim": 8}

    def _dynamic_embed(text: str) -> np.ndarray:
        base = _topic_embed(text)
        if mode["dim"] == 8:
            return base
        return np.concatenate([base, base]).astype(np.float32)

    with _serve_embeddings(_dynamic_embed) as (hub_url, reqs):
        # 1. Protected pages (2 sink + 4 recent = 6) consume keep_k (ceil(20 * 0.25) = 5): skip HTTP completely!
        comp_tight = NpuSparseKvCompactor(
            hub_sock=os.fspath(tmp_path / "absent.sock"),
            hub_http_url=hub_url,
            min_chars=4000,
            keep_ratio=0.25,
            sink_pages=2,
            recent_pages=4,
        )
        body_tight = {
            "model": "compact-4b",
            "messages": [{"role": "system", "content": doc}, {"role": "user", "content": query1}],
        }
        _, stats_tight = comp_tight.compact_request(body_tight)
        assert stats_tight["evicted"] is True
        assert stats_tight["semantic_used"] is False
        assert len(reqs) == 0  # zero wasted HTTP calls when remaining_budget <= 0!
        assert comp_tight.telemetry()["semantic_calls"] == 0

        # 2. Dimension switch mid-process clears stale cache instead of mixing 8-D and 16-D vectors!
        comp = NpuSparseKvCompactor(
            hub_sock=os.fspath(tmp_path / "absent.sock"),
            hub_http_url=hub_url,
            min_chars=4000,
            keep_ratio=0.45,
            sink_pages=2,
            recent_pages=4,
        )
        body1 = {
            "model": "compact-4b",
            "messages": [{"role": "system", "content": doc}, {"role": "user", "content": query1}],
        }
        out1, s1 = comp.compact_request(body1)
        assert s1["semantic_used"] is True
        assert "KRYO-9921" in out1["messages"][0]["content"]
        assert comp.telemetry()["embed_cache_entries"] > 0

        # Hub switches to 16-D embeddings; new query triggers mismatch against cached 8-D pages.
        mode["dim"] = 16
        body2 = {
            "model": "compact-4b",
            "messages": [{"role": "system", "content": doc}, {"role": "user", "content": query2}],
        }
        _, s2 = comp.compact_request(body2)
        assert s2["semantic_used"] is False  # failed open cleanly
        assert comp.telemetry()["embed_cache_entries"] == 0  # stale 8-D cache evicted, zero mixed-dim contamination!

        # Next call repopulates cleanly at 16-D and succeeds!
        out3, s3 = comp.compact_request(body1)
        assert s3["semantic_used"] is True
        assert "KRYO-9921" in out3["messages"][0]["content"]
        assert comp.telemetry()["embed_cache_entries"] > 0


def test_multibatch_dimension_switch_clears_cache_and_oversized_response_does_not_replay(tmp_path: Path):
    # 1. Multi-batch dimension switch (batch 1 returns 8-D, batch 2 returns 16-D) clears existing cache!
    seed_doc, _, _ = _make_long_doc_with_needles(n_pages=20)
    # Build a distinct 50-page doc (>32 uncached middle pages -> strictly 2 HTTP batches).
    big_pages = [
        f"Distinct batch log {i:03d}: independent telemetry reading " + ("distinct payload text " * 14)
        for i in range(50)
    ]
    big_doc = "\n\n".join(big_pages)
    reqs_ref: list[dict[str, Any]] = []

    def _switch_on_third_http_batch(text: str) -> np.ndarray:
        base = _topic_embed(text)
        # HTTP req 1 = seed_doc (8-D); HTTP req 2 = big_doc batch 1 (8-D); HTTP req 3 = big_doc batch 2 (16-D).
        if len(reqs_ref) <= 2:
            return base
        return np.concatenate([base, base]).astype(np.float32)

    with _serve_embeddings(_switch_on_third_http_batch) as (hub_url, reqs):
        reqs_ref = reqs
        comp = NpuSparseKvCompactor(
            hub_sock=os.fspath(tmp_path / "absent.sock"),
            hub_http_url=hub_url,
            min_chars=4000,
            keep_ratio=0.45,
            sink_pages=2,
            recent_pages=4,
        )
        # Populate cache with 8-D entries.
        _, s_seed = comp.compact_request(
            {
                "model": "compact-4b",
                "messages": [{"role": "system", "content": seed_doc}, {"role": "user", "content": "seed query"}],
            }
        )
        assert s_seed["semantic_used"] is True
        assert comp.telemetry()["embed_cache_entries"] > 0
        assert len(reqs) == 1

        # Compact big_doc (>32 uncached pages): batch 1 is 8-D, batch 2 is 16-D -> fails open AND clears cache!
        _, s_big = comp.compact_request(
            {
                "model": "compact-4b",
                "messages": [{"role": "system", "content": big_doc}, {"role": "user", "content": "big query"}],
            }
        )
        assert len(reqs) == 3
        assert s_big["semantic_used"] is False
        assert comp.telemetry()["embed_cache_entries"] == 0

    # 2. Oversized (>64 MiB) response on a REUSED socket closes socket and raises ValueError with 0 replays!
    item_bytes = CODA_KV_PAGES * CODA_KV_FEAT_DIM * 4
    sock_path = tmp_path / "oversized.sock"
    stop = threading.Event()
    received: list[int] = []
    lock = threading.Lock()
    state = {"oversize_next": False}

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(os.fspath(sock_path))
    srv.listen(4)
    srv.settimeout(0.1)

    def _serve() -> None:
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break

            def _handle(c: socket.socket) -> None:
                with c:
                    c.settimeout(1.0)
                    while not stop.is_set():
                        try:
                            hdr = _recv_exact(c, REQ_HDR.size)
                        except (ConnectionError, TimeoutError, OSError):
                            break
                        cmd, name_len, payload_len = REQ_HDR.unpack(hdr)
                        _ = _recv_exact(c, name_len)
                        _ = _recv_exact(c, payload_len)
                        with lock:
                            received.append(cmd)
                            oversize = state["oversize_next"]
                            if oversize:
                                state["oversize_next"] = False
                        if oversize:
                            c.sendall(RESP_HDR.pack(0, (64 * 1024 * 1024) + 1, 10))
                            break
                        out = np.zeros(CODA_KV_PAGES, dtype="<f4").tobytes()
                        c.sendall(RESP_HDR.pack(0, len(out), 100) + out)

            threading.Thread(target=_handle, args=(conn,), daemon=True).start()

    thread = threading.Thread(target=_serve, daemon=True)
    thread.start()
    try:
        client = HailoHubSocketClient(os.fspath(sock_path), timeout_s=0.5)
        payload = b"\x00" * item_bytes
        client.infer(CODA_KV_SLOT, payload)  # establish persistent reused socket
        with lock:
            state["oversize_next"] = True
            before = len(received)
        with pytest.raises(ValueError, match="too large"):
            client.infer(CODA_KV_SLOT, payload)
        with lock:
            assert len(received) == before + 1  # strictly 1 send, never replayed!
        # Next call reconnects cleanly and succeeds.
        raw, _ = client.infer(CODA_KV_SLOT, payload)
        assert len(raw) == CODA_KV_PAGES * 4
    finally:
        stop.set()
        thread.join(timeout=2.0)
        srv.close()
        if sock_path.exists():
            sock_path.unlink()


class _FixedScoreMockHub(_ConfigurableMockHub):
    """Mock Hailo Unix-socket hub returning caller-specified coda_kv_scorer logits."""

    def __init__(self, sock_path: Path, fixed_scores: np.ndarray) -> None:
        super().__init__(sock_path, one_shot=False, support_batch=True)
        self._fixed_scores = np.asarray(fixed_scores, dtype="<f4")
        self._cursor = 0

    def _score_coda_chunk(self, chunk: bytes) -> bytes:
        out = np.zeros(CODA_KV_PAGES, dtype="<f4")
        with self._lock:
            remaining = len(self._fixed_scores) - self._cursor
            take = min(CODA_KV_PAGES, max(0, remaining))
            if take > 0:
                out[:take] = self._fixed_scores[self._cursor : self._cursor + take]
            self._cursor = (self._cursor + take) % max(1, len(self._fixed_scores))
        return out.tobytes()


@contextmanager
def _serve_hub_http(
    embed_fn,
    *,
    rerank_fn=None,
    rerank_raw_override: tuple[int, bytes] | None = None,
    embed_raw_override: tuple[int, bytes] | None = None,
    rerank_delay_s: float = 0.0,
):
    rerank_reqs: list[dict[str, Any]] = []
    embed_reqs: list[dict[str, Any]] = []
    lock = threading.Lock()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send(self, code: int, payload: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            raw_req = self.rfile.read(n)
            req_doc = json.loads(raw_req.decode("utf-8"))

            if self.path == "/v1/rerank":
                with lock:
                    rerank_reqs.append(req_doc)
                if rerank_delay_s > 0.0:
                    time.sleep(rerank_delay_s)
                if rerank_raw_override is not None:
                    self._send(*rerank_raw_override)
                    return
                docs = req_doc.get("documents", [])
                query = req_doc.get("query", "")
                scored = [
                    (idx, float(rerank_fn(query, doc)))
                    for idx, doc in enumerate(docs)
                ]
                scored.sort(key=lambda pair: (-pair[1], pair[0]))
                body = json.dumps(
                    {
                        "id": "rerank-mock",
                        "model": req_doc.get("model", "tinyclip-rerank"),
                        "results": [
                            {"index": idx, "relevance_score": score}
                            for idx, score in scored
                        ],
                    }
                ).encode("utf-8")
                self._send(200, body)
                return

            if self.path == "/v1/embeddings":
                with lock:
                    embed_reqs.append(req_doc)
                if embed_raw_override is not None:
                    self._send(*embed_raw_override)
                    return
                inp = req_doc.get("input")
                texts = [inp] if isinstance(inp, str) else list(inp)
                data = [
                    {
                        "object": "embedding",
                        "index": idx,
                        "embedding": [float(x) for x in np.asarray(embed_fn(txt), dtype=np.float32)],
                    }
                    for idx, txt in enumerate(texts)
                ]
                body = json.dumps({"object": "list", "model": req_doc.get("model", "tinyclip"), "data": data}).encode(
                    "utf-8"
                )
                self._send(200, body)
                return

            self._send(404, b'{"error":"not found"}')

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}", rerank_reqs, embed_reqs
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def test_zscore_normalization_keeps_needle_despite_large_negative_coda_logit(tmp_path: Path):
    """Regression: coda_kv_scorer=-3.0 on needle vs 0.0 on fillers must not drown out a +0.04 semantic margin."""
    n_pages = 28
    needle_idx = 5
    feats = np.zeros((n_pages, CODA_KV_FEAT_DIM), dtype=np.float32)
    feats[:, 31] = 1.0

    # coda_kv_scorer assigns a harsh -3.0 logit to the zero-overlap needle and 0.0 to every filler.
    coda_logits = np.zeros(n_pages, dtype=np.float32)
    coda_logits[needle_idx] = -3.0

    # Semantic cosine gives only a realistic +0.04 margin (0.59 vs 0.55) to the needle.
    sem_scores = np.full(n_pages, 0.55, dtype=np.float32)
    sem_scores[needle_idx] = 0.59

    sock_path = tmp_path / "fixed_coda.sock"
    with _FixedScoreMockHub(sock_path, coda_logits):
        comp = NpuSparseKvCompactor(
            hub_sock=os.fspath(sock_path),
            keep_ratio=0.30,  # target_keep = 9 -> 2 sink + 4 recent + 3 middle
            sink_pages=2,
            recent_pages=4,
            semantic_weight=0.55,
        )
        res = comp.evict_pages(feats, semantic_scores=sem_scores)
        assert res["backend"] == "hailo-hub"
        assert res["keep_mask"][needle_idx] is True

        # Verify large-N clamping ([-4, +4]) prevents extreme outliers from dominating and zero-std falls back cleanly.
        const_sem = np.full(n_pages, 0.55, dtype=np.float32)
        res_const_sem = comp.evict_pages(feats, semantic_scores=const_sem)
        assert res_const_sem["keep_mask"][needle_idx] is False


def test_rerank_mode_end_to_end_keeps_needle_and_tracks_telemetry(tmp_path: Path):
    doc, _, _ = _make_long_doc_with_needles(n_pages=28)
    query = "What cooling paste identifier did the manifold assembly require?"
    body = {
        "model": "compact-4b",
        "messages": [
            {"role": "system", "content": doc},
            {"role": "user", "content": query},
        ],
    }

    def _rerank_score(q: str, page: str) -> float:
        if "KRYO-9921" in page:
            return 0.94
        if "valve clearance" in page:
            return 0.78
        return 0.08

    sock_path = tmp_path / "hub.sock"
    with (
        _ConfigurableMockHub(sock_path),
        _serve_hub_http(_topic_embed, rerank_fn=_rerank_score) as (hub_url, rerank_reqs, embed_reqs),
    ):
        comp = NpuSparseKvCompactor.from_env(
            {
                "SPLICE_NPU_KV_EVICT": "1",
                "SPLICE_HAILO_HUB_SOCK": os.fspath(sock_path),
                "SPLICE_NPU_HUB_URL": hub_url,
                "SPLICE_NPU_KV_RERANK": "1",
                "SPLICE_NPU_KV_EVICT_MIN_CHARS": "4000",
                "SPLICE_NPU_KV_EVICT_KEEP_RATIO": "0.30",
                "SPLICE_NPU_KV_EVICT_SINK_PAGES": "2",
                "SPLICE_NPU_KV_EVICT_RECENT_PAGES": "4",
            }
        )
        assert comp is not None
        assert comp.use_rerank is True
        assert comp.rerank_model == "tinyclip-rerank"

        orig_snapshot = copy.deepcopy(body)
        out, stats = comp.compact_request(body)
        assert body == orig_snapshot
        assert stats["evicted"] is True
        assert stats["semantic_used"] is True
        assert stats["rerank_used"] is True
        assert stats["rerank_ms"] >= 0.0
        compacted = out["messages"][0]["content"]
        assert "KRYO-9921" in compacted
        assert "valve clearance tolerance" in compacted
        assert "SINK_HEADER_0" in compacted
        assert "RECENT_TAIL_FINAL" in compacted

        # Exactly one POST /v1/rerank call and zero /v1/embeddings calls.
        expected_middle = len(split_text_pages(doc, target_chars=384, max_pages=256)) - 2 - 4
        assert len(rerank_reqs) == 1
        assert len(embed_reqs) == 0
        req = rerank_reqs[0]
        assert req["model"] == "tinyclip-rerank"
        assert req["query"] == query
        assert req["return_documents"] is False
        assert isinstance(req["documents"], list) and len(req["documents"]) == expected_middle

        tele = comp.telemetry()
        assert tele["use_rerank"] is True
        assert tele["rerank_model"] == "tinyclip-rerank"
        assert tele["rerank_calls"] == 1
        assert tele["rerank_ms_total"] >= 0.0
        assert tele["rerank_fallbacks"] == 0
        assert tele["semantic_calls"] == 0


def test_rerank_chunks_over_256_evictable_pages(tmp_path: Path):
    pages = [
        f"Log entry {i:04d}: standard baseline sensor readout " + ("nominal reading " * 10)
        for i in range(275)
    ]
    pages[0] = "SINK_0: opening header."
    pages[1] = "SINK_1: calibration rules."
    pages[268] = "DEEP_NEEDLE: Apply thermal grease compound ORION-4470 to seal manifold."
    pages[-1] = "TAIL_END: final summary."
    doc = "\n\n".join(pages)
    body = {
        "model": "compact-4b",
        "messages": [
            {"role": "system", "content": doc},
            {"role": "user", "content": "Which thermal grease compound seals the manifold?"},
        ],
    }

    def _rerank_score(_q: str, page: str) -> float:
        return 0.97 if "ORION-4470" in page else 0.05

    with _serve_hub_http(_topic_embed, rerank_fn=_rerank_score) as (hub_url, rerank_reqs, embed_reqs):
        comp = NpuSparseKvCompactor(
            hub_sock=os.fspath(tmp_path / "absent.sock"),
            hub_http_url=hub_url,
            use_rerank=True,
            rerank_model="siglip2-rerank",
            min_chars=4000,
            keep_ratio=0.10,
            sink_pages=2,
            recent_pages=4,
            max_pages=300,
        )
        out, stats = comp.compact_request(body)
        assert stats["evicted"] is True
        assert stats["rerank_used"] is True
        assert "ORION-4470" in out["messages"][0]["content"]
        expected_middle = len(split_text_pages(doc, target_chars=384, max_pages=300)) - 2 - 4
        assert expected_middle > 256
        assert len(rerank_reqs) == 2
        assert len(rerank_reqs[0]["documents"]) == 256
        assert len(rerank_reqs[1]["documents"]) == expected_middle - 256
        assert all(r["model"] == "siglip2-rerank" for r in rerank_reqs)
        assert len(embed_reqs) == 0


@pytest.mark.parametrize(
    "case",
    [
        "http_404",
        "http_503",
        "timeout",
        "malformed_json",
        "missing_index",
        "duplicate_index",
        "out_of_range_index",
        "missing_score",
        "bool_score",
        "nan_score",
        "overflow_score",
        "wrong_count",
        "oversized_response",
    ],
)
def test_rerank_failures_fail_open_to_embeddings_and_coda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str):
    import hccomposer.npu_control as npu_control

    doc, _, _ = _make_long_doc_with_needles(n_pages=28)
    query = "What cooling paste identifier did the manifold assembly require?"
    body = {
        "model": "compact-4b",
        "messages": [
            {"role": "system", "content": doc},
            {"role": "user", "content": query},
        ],
    }

    n_mid = len(split_text_pages(doc, target_chars=384, max_pages=256)) - 2 - 4
    raw_cases: dict[str, tuple[int, bytes]] = {
        "http_404": (404, b'{"error":"not found"}'),
        "http_503": (503, b'{"error":"rerank unavailable"}'),
        "malformed_json": (200, b"{not valid json"),
        "missing_index": (
            200,
            json.dumps({"results": [{"relevance_score": 0.5} for _ in range(n_mid)]}).encode(),
        ),
        "duplicate_index": (
            200,
            json.dumps({"results": [{"index": 0, "relevance_score": 0.5} for _ in range(n_mid)]}).encode(),
        ),
        "out_of_range_index": (
            200,
            json.dumps(
                {"results": [{"index": i if i < n_mid - 1 else 99, "relevance_score": 0.5} for i in range(n_mid)]}
            ).encode(),
        ),
        "missing_score": (
            200,
            json.dumps({"results": [{"index": i} for i in range(n_mid)]}).encode(),
        ),
        "bool_score": (
            200,
            json.dumps({"results": [{"index": i, "relevance_score": True} for i in range(n_mid)]}).encode(),
        ),
        "nan_score": (
            200,
            b'{"results":['
            + b",".join(f'{{"index":{i},"relevance_score":NaN}}'.encode() for i in range(n_mid))
            + b"]}",
        ),
        "overflow_score": (
            200,
            json.dumps({"results": [{"index": i, "relevance_score": 1e308} for i in range(n_mid)]}).encode(),
        ),
        "wrong_count": (
            200,
            json.dumps({"results": [{"index": 0, "relevance_score": 0.9}]}).encode(),
        ),
        "oversized_response": (
            200,
            json.dumps({"results": [{"index": i, "relevance_score": 0.5} for i in range(n_mid)]}).encode(),
        ),
    }

    if case == "oversized_response":
        monkeypatch.setattr(npu_control, "_MAX_EMBED_HTTP_BYTES", 64)

    sock_path = tmp_path / "hub.sock"
    delay_s = 0.35 if case == "timeout" else 0.0
    override = None if case == "timeout" else raw_cases[case]

    with (
        _ConfigurableMockHub(sock_path),
        _serve_hub_http(
            _topic_embed,
            rerank_fn=lambda _q, _p: 0.5,
            rerank_raw_override=override,
            rerank_delay_s=delay_s,
        ) as (hub_url, rerank_reqs, embed_reqs),
    ):
        comp = NpuSparseKvCompactor(
            hub_sock=os.fspath(sock_path),
            hub_http_url=hub_url,
            use_rerank=True,
            min_chars=4000,
            keep_ratio=0.30,
            sink_pages=2,
            recent_pages=4,
            timeout_s=0.15 if case == "timeout" else 0.5,
        )
        out, stats = comp.compact_request(body)
        assert stats["evicted"] is True
        assert stats["backend"] == "hailo-hub"
        assert stats["rerank_used"] is False
        assert len(rerank_reqs) == 1

        tele = comp.telemetry()
        assert tele["rerank_calls"] == 0
        assert tele["rerank_fallbacks"] == 1

        if case == "oversized_response":
            # Both rerank and embeddings exceed the 64-byte test cap -> falls open all the way to coda_kv_scorer.
            assert stats["semantic_used"] is False
        else:
            # Fails open cleanly to /v1/embeddings + coda_kv_scorer and STILL preserves KRYO-9921!
            assert stats["semantic_used"] is True
            assert len(embed_reqs) == 1
            assert tele["semantic_calls"] == 1
            assert "KRYO-9921" in out["messages"][0]["content"]


def test_rerank_and_embeddings_both_down_falls_open_to_coda(tmp_path: Path):
    doc, _, _ = _make_long_doc_with_needles(n_pages=28)
    body = {
        "model": "compact-4b",
        "messages": [
            {"role": "system", "content": doc},
            {"role": "user", "content": "What is the manifold assembly valve clearance tolerance?"},
        ],
    }
    sock_path = tmp_path / "hub.sock"
    with (
        _ConfigurableMockHub(sock_path),
        _serve_hub_http(
            _topic_embed,
            rerank_raw_override=(503, b'{"error":"down"}'),
            embed_raw_override=(503, b'{"error":"down"}'),
        ) as (hub_url, rerank_reqs, embed_reqs),
    ):
        comp = NpuSparseKvCompactor(
            hub_sock=os.fspath(sock_path),
            hub_http_url=hub_url,
            use_rerank=True,
            min_chars=4000,
            keep_ratio=0.35,
            sink_pages=2,
            recent_pages=4,
        )
        out, stats = comp.compact_request(body)
        assert stats["evicted"] is True
        assert stats["backend"] == "hailo-hub"
        assert stats["rerank_used"] is False
        assert stats["semantic_used"] is False
        assert "valve clearance tolerance" in out["messages"][0]["content"]
        assert len(rerank_reqs) == 1
        assert len(embed_reqs) == 1
        tele = comp.telemetry()
        assert tele["rerank_calls"] == 0
        assert tele["rerank_fallbacks"] == 1
        assert tele["semantic_calls"] == 0


def test_from_env_rerank_configuration():
    c_default = NpuSparseKvCompactor.from_env({"SPLICE_NPU_KV_EVICT": "1"})
    assert c_default is not None
    assert c_default.use_rerank is False
    assert c_default.rerank_model == "tinyclip-rerank"
    assert c_default.telemetry()["use_rerank"] is False
    assert c_default.telemetry()["rerank_model"] == "tinyclip-rerank"

    c_rerank = NpuSparseKvCompactor.from_env({"SPLICE_NPU_KV_EVICT": "1", "SPLICE_NPU_KV_RERANK": "1"})
    assert c_rerank is not None
    assert c_rerank.use_rerank is True
    assert c_rerank.rerank_model == "tinyclip-rerank"
    assert c_rerank.hub_http_url == "http://127.0.0.1:8895"

    c_custom = NpuSparseKvCompactor.from_env(
        {
            "SPLICE_NPU_KV_EVICT": "1",
            "SPLICE_NPU_KV_RERANK": "true",
            "SPLICE_NPU_KV_RERANK_MODEL": "siglip2-rerank",
            "SPLICE_NPU_HUB_URL": "http://127.0.0.1:9911/",
        }
    )
    assert c_custom is not None
    assert c_custom.use_rerank is True
    assert c_custom.rerank_model == "siglip2-rerank"
    assert c_custom.hub_http_url == "http://127.0.0.1:9911"


def test_single_message_tail_query_extraction_and_zero_overlap_needle_preservation(tmp_path: Path):
    doc, _, _ = _make_long_doc_with_needles(n_pages=28)
    question = "Question: What cooling paste identifier did the manifold assembly require?"
    single_user_text = f"{doc}\n\n{question}"
    assert len(single_user_text) > 1024

    # Direct helper checks: clean trailing paragraph extraction + whitespace-only blank lines + code fence preservation.
    assert _tail_query_from_text(single_user_text) == question
    assert _tail_query_from_text(f"{doc}\n\n{question}\n\n   \n") == question
    assert _tail_query_from_text(f"{doc}\r\n\r\n{question}") == question

    # Whitespace-only blank line separator (\n   \n) still extracts the clean trailing question.
    ws_doc = "Reference section: " + ("baseline system configuration notes " * 35)
    assert len(ws_doc) > 1100
    assert _tail_query_from_text(f"{ws_doc}\n   \nQuestion: What is the reset token?") == (
        "Question: What is the reset token?"
    )

    # Trailing fenced code block must walk back to preserve the preceding question paragraph.
    code_fence = "```py\nprint(value)\n```"
    fenced_prompt = f"{ws_doc}\n\nWhy does this fail?\n\n{code_fence}"
    assert _tail_query_from_text(fenced_prompt) == f"Why does this fail?\n\n{code_fence}"

    # Multi-blank-line fenced code block stays atomic and keeps BOTH the preceding question and code body.
    multi_blank_fence = (
        "x" * 2000
        + "\n \t\nWhy does this fail?\n\n```py\nx = 1\n\nprint(missing_variable_that_is_not_defined)\n```"
    )
    extracted_multi = _tail_query_from_text(multi_blank_fence)
    assert "Why does this fail?" in extracted_multi
    assert "print(missing_variable_that_is_not_defined)" in extracted_multi
    assert extracted_multi == "Why does this fail?\n\n```py\nx = 1\n\nprint(missing_variable_that_is_not_defined)\n```"

    # Nested four-backtick fence containing a three-backtick example stays atomic and keeps the question.
    nested_fence_code = (
        "````markdown\n```py\nx = 1\n```\n\nExpected output:\n\n"
        "The program should print the number one.\n````"
    )
    nested_prompt = "doc " * 500 + "\n\nWhy does this fail?\n\n" + nested_fence_code
    assert _tail_query_from_text(nested_prompt) == f"Why does this fail?\n\n{nested_fence_code}"

    # Two consecutive fenced code blocks also walk back to keep the question.
    fence2 = "```py\nprint(other)\n```"
    two_fences = f"{ws_doc}\n\nWhy do these two snippets diverge?\n\n{code_fence}\n\n{fence2}"
    assert _tail_query_from_text(two_fences) == f"Why do these two snippets diverge?\n\n{code_fence}\n\n{fence2}"

    # Short non-question follow-up walks back to include the question; tiny tail after >512-char block falls back.
    assert _tail_query_from_text(f"{doc}\n\nWhat is the reset token?\n\nAnswer briefly.") == (
        "What is the reset token?\n\nAnswer briefly."
    )
    unbroken_doc = "word " * 300
    tiny_tail = f"{unbroken_doc}\n\nThanks."
    assert _tail_query_from_text(tiny_tail) == tiny_tail[-512:]

    # Fallback cases: short message (<=1024) or trailing paragraph >512 chars.
    short_msg = "Short doc.\n\nQuestion: What is the coolant?"
    assert _tail_query_from_text(short_msg) == short_msg[-512:]
    huge_tail = f"{doc}\n\n" + ("word " * 130)
    assert _tail_query_from_text(huge_tail) == huge_tail.rstrip()[-512:]

    single_user_body = {
        "model": "compact-4b",
        "messages": [{"role": "user", "content": single_user_text}],
    }
    assert _extract_query_text(single_user_body, single_user_text) == question
    assert _extract_query_text({"prompt": single_user_text}, single_user_text) == question

    # End-to-end single-user compaction under rerank mode AND z-score embedding mode:
    # rerank/embed query must be ONLY `question` (zero trailing filler noise), keeping KRYO-9921!
    def _strict_rerank_score(q: str, page: str) -> float:
        # Penalize if trailing filler leaked into `q`!
        if "RECENT_TAIL_FINAL" in q or "meteorological" in q:
            return 0.05
        if "cooling paste" in q.lower() and "KRYO-9921" in page:
            return 0.96
        return 0.05

    def _strict_embed(text: str) -> np.ndarray:
        # If trailing filler leaked into query, embed it as filler instead of cooling-paste!
        if "RECENT_TAIL_FINAL" in text and "cooling paste" in text.lower():
            return np.array([0.0, 0.0, 0.05, 0.05, 0.95, 0.25, 0.10, 0.05], dtype=np.float32)
        return _topic_embed(text)

    sock_path = tmp_path / "single_user.sock"
    with (
        _ConfigurableMockHub(sock_path),
        _serve_hub_http(_strict_embed, rerank_fn=_strict_rerank_score) as (hub_url, rerank_reqs, embed_reqs),
    ):
        # 1. Rerank mode
        comp_rerank = NpuSparseKvCompactor(
            hub_sock=os.fspath(sock_path),
            hub_http_url=hub_url,
            use_rerank=True,
            semantic_weight=0.75,
            min_chars=4000,
            keep_ratio=0.30,
            sink_pages=2,
            recent_pages=4,
        )
        out_r, stats_r = comp_rerank.compact_request(single_user_body)
        assert stats_r["evicted"] is True
        assert stats_r["rerank_used"] is True
        assert len(rerank_reqs) == 1
        assert rerank_reqs[0]["query"] == question
        assert "KRYO-9921" in out_r["messages"][0]["content"]
        assert question in out_r["messages"][0]["content"]

        # 2. Z-score embedding mode
        comp_embed = NpuSparseKvCompactor(
            hub_sock=os.fspath(sock_path),
            hub_http_url=hub_url,
            use_rerank=False,
            semantic_weight=0.75,
            min_chars=4000,
            keep_ratio=0.30,
            sink_pages=2,
            recent_pages=4,
        )
        out_e, stats_e = comp_embed.compact_request(single_user_body)
        assert stats_e["evicted"] is True
        assert stats_e["semantic_used"] is True
        assert len(embed_reqs) == 1
        first_inp = embed_reqs[0]["input"]
        assert (first_inp[0] if isinstance(first_inp, list) else first_inp) == question
        assert "KRYO-9921" in out_e["messages"][0]["content"]
        assert question in out_e["messages"][0]["content"]
