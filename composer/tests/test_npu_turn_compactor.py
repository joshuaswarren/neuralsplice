"""Unit and FleetMeshRouter integration tests for Invention #11 (NpuTurnCompactor)."""

from __future__ import annotations

import copy
import http.server
import itertools
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from typing import Any

import pytest

from hccomposer import fleet_mesh
from hccomposer.npu_tool_pruner import NpuToolSetPruner
from hccomposer.npu_turn_compactor import (
    DEFAULT_HUB_URL,
    DEFAULT_KEEP_RATIO,
    DEFAULT_MIN_CHARS,
    DEFAULT_MODEL,
    DEFAULT_RECENT_TURNS,
    DEFAULT_SINK_TURNS,
    DEFAULT_TIMEOUT_S,
    NpuTurnCompactor,
    format_turn_document,
    group_messages_into_turns,
)


def _make_filler(turn_idx: int, repeat: int = 8) -> str:
    return (
        f"Turn {turn_idx} routine telemetry check: inspecting standard cluster metrics and verifying "
        + ("background status logs nominal " * repeat)
    )


def _build_agentic_session(
    n_turns: int = 25,
    *,
    needle_turn: int = 3,
    needle_fact: str = "zephyr_quantum_valve target pressure is 417.5 kPa under nominal load",
    include_tools: bool = True,
) -> list[dict[str, Any]]:
    """Build a realistic multi-turn agentic session with tool calls and an early needle turn."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a precise infrastructure assistant."},
    ]
    for i in range(n_turns - 1):
        if i == 0:
            messages.append({"role": "user", "content": "Start a diagnostic audit of the turbine services."})
            messages.append(
                {
                    "role": "assistant",
                    "content": "Initial audit plan established for turbine diagnostics. " + _make_filler(i, 6),
                }
            )
        elif i == needle_turn:
            messages.append(
                {
                    "role": "user",
                    "content": "Query the calibration specification for zephyr_quantum_valve.",
                }
            )
            if include_tools:
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call_needle_{i}",
                                "type": "function",
                                "function": {
                                    "name": "sql_query_select",
                                    "arguments": '{"table":"valve_specs","valve":"zephyr_quantum_valve"}',
                                },
                            }
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": f"call_needle_{i}",
                        "name": "sql_query_select",
                        "content": json.dumps({"valve": "zephyr_quantum_valve", "pressure_kpa": 417.5}),
                    }
                )
            messages.append(
                {
                    "role": "assistant",
                    "content": f"Confirmed: {needle_fact}. " + _make_filler(i, 5),
                }
            )
        else:
            messages.append({"role": "user", "content": f"Run routine step {i}. " + _make_filler(i, 5)})
            if include_tools and i % 3 == 0:
                messages.append(
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": f"call_step_{i}",
                                "type": "function",
                                "function": {
                                    "name": "metrics_query_promql",
                                    "arguments": json.dumps({"step": i, "metric": "cpu_idle"}),
                                },
                            }
                        ],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": f"call_step_{i}",
                        "name": "metrics_query_promql",
                        "content": f'{{"step":{i},"status":"ok","notes":"{_make_filler(i, 4)}"}}',
                    }
                )
            messages.append({"role": "assistant", "content": f"Completed step {i}. " + _make_filler(i, 5)})

    messages.append(
        {
            "role": "user",
            "content": "What was the exact zephyr_quantum_valve target pressure we found earlier?",
        }
    )
    return messages


def _assert_tool_protocol_valid(messages: list[dict[str, Any]]) -> None:
    """Assert every assistant tool_call is paired with its tool result and zero orphaned tool_call_ids exist."""
    pending_ids: list[str] = []
    seen_declared: set[str] = set()
    for msg in messages:
        role = msg.get("role")
        if role == "assistant":
            assert not pending_ids, f"unresolved tool_calls before next assistant: {pending_ids}"
            for tc in msg.get("tool_calls") or []:
                tc_id = tc.get("id")
                assert tc_id, f"missing tool_call id in {tc}"
                pending_ids.append(tc_id)
                seen_declared.add(tc_id)
        elif role == "tool":
            tc_id = msg.get("tool_call_id")
            assert tc_id in seen_declared, f"orphaned tool_call_id: {tc_id}"
            assert tc_id in pending_ids, f"tool_call_id out of order or duplicate: {tc_id}"
            pending_ids.remove(tc_id)
        elif role == "user":
            assert not pending_ids, f"unresolved tool_calls before next user: {pending_ids}"
    assert not pending_ids, f"dangling tool_calls at end of messages: {pending_ids}"


def _keyword_score(query: str, doc: str) -> float:
    q_words = {
        w.strip(".,?!:;()[]\"'").lower()
        for w in query.replace("_", " ").replace("-", " ").split()
        if len(w.strip(".,?!:;()[]\"'")) >= 4
    }
    d_low = doc.lower().replace("_", " ")
    hits = sum(1 for w in q_words if w in d_low)
    return 0.05 + 0.3 * hits


@contextmanager
def _mock_rerank_hub(
    *,
    score_fn=None,
    raw_override: tuple[int, bytes] | None = None,
    delay_s: float = 0.0,
):
    reqs: list[dict[str, Any]] = []
    lock = threading.Lock()
    scorer = score_fn or _keyword_score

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
            req_doc = json.loads(self.rfile.read(n).decode("utf-8"))
            if self.path != "/v1/rerank":
                self._send(404, b'{"error":"not found"}')
                return
            with lock:
                reqs.append(req_doc)
            if delay_s > 0.0:
                time.sleep(delay_s)
            if raw_override is not None:
                self._send(*raw_override)
                return
            docs = req_doc.get("documents", [])
            query = req_doc.get("query", "")
            scored = [(idx, float(scorer(query, doc))) for idx, doc in enumerate(docs)]
            scored.sort(key=lambda pair: (-pair[1], pair[0]))
            payload = {
                "id": "rerank-turn-test",
                "model": req_doc.get("model", DEFAULT_MODEL),
                "results": [{"index": idx, "relevance_score": s} for idx, s in scored],
            }
            self._send(200, json.dumps(payload).encode("utf-8"))

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}", reqs
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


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


def _http_json(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, {k: v for k, v in resp.headers.items()}, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, {k: v for k, v in err.headers.items()}, json.loads(err.read().decode("utf-8"))


def _make_capture_backend(seen: list[dict[str, Any]]):
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            seen.append(req)
            if req.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                frame = {
                    "id": "chatcmpl-stream",
                    "object": "chat.completion.chunk",
                    "model": req.get("model", "test-model"),
                    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                }
                self.wfile.write(b"data: " + json.dumps(frame).encode() + b"\n\ndata: [DONE]\n\n")
                self.wfile.flush()
                return
            reply = {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "model": req.get("model", "test-model"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "done"}, "finish_reason": "stop"}],
            }
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return _Handler


def _single_node_cfg(port: int) -> fleet_mesh.FleetMeshConfig:
    return fleet_mesh.FleetMeshConfig(
        nodes=(
            fleet_mesh.MeshNode(
                id="local",
                role="primary",
                local=True,
                chip="Test",
                ram_bytes=32 << 30,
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
                node_id="local",
                port=port,
                models=("test-model",),
                roles=frozenset({"chat"}),
            ),
        ),
    )


def _fn_tool(name: str, description: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": {"x": {"type": "string"}}},
        },
    }


# ------------------------------------------------------------ config & fmt --


def test_from_env_defaults_validation_and_lazy_import(monkeypatch: pytest.MonkeyPatch):
    assert NpuTurnCompactor.from_env({}) is None
    assert NpuTurnCompactor.from_env({"SPLICE_NPU_TURN_COMPACT": "0"}) is None

    c_default = NpuTurnCompactor.from_env({"SPLICE_NPU_TURN_COMPACT": "true"})
    assert c_default is not None
    assert c_default.hub_url == DEFAULT_HUB_URL
    assert c_default.min_chars == DEFAULT_MIN_CHARS
    assert c_default.keep_ratio == pytest.approx(DEFAULT_KEEP_RATIO)
    assert c_default.sink_turns == DEFAULT_SINK_TURNS
    assert c_default.recent_turns == DEFAULT_RECENT_TURNS
    assert c_default.model == DEFAULT_MODEL
    assert DEFAULT_TIMEOUT_S == 2.0
    assert c_default.timeout_s == pytest.approx(DEFAULT_TIMEOUT_S)

    c_custom = NpuTurnCompactor.from_env(
        {
            "SPLICE_NPU_TURN_COMPACT": "1",
            "SPLICE_NPU_HUB_URL": "https://127.0.0.1:9922/",
            "SPLICE_NPU_TURN_COMPACT_MIN_CHARS": "2048",
            "SPLICE_NPU_TURN_COMPACT_KEEP_RATIO": "0.5",
            "SPLICE_NPU_TURN_COMPACT_SINK_TURNS": "2",
            "SPLICE_NPU_TURN_COMPACT_RECENT_TURNS": "4",
            "SPLICE_NPU_TURN_COMPACT_MODEL": "tinyclip-rerank",
            "SPLICE_NPU_TURN_COMPACT_TIMEOUT_S": "1.5",
        }
    )
    assert c_custom is not None
    assert c_custom.hub_url == "https://127.0.0.1:9922"
    assert c_custom.min_chars == 2048
    assert c_custom.keep_ratio == pytest.approx(0.5)
    assert c_custom.sink_turns == 2
    assert c_custom.recent_turns == 4
    assert c_custom.model == "tinyclip-rerank"
    assert c_custom.timeout_s == pytest.approx(1.5)

    # Validation errors on bad env values or constructor args.
    with pytest.raises(ValueError, match="hub_url"):
        NpuTurnCompactor(hub_url="ftp://127.0.0.1:8895")
    with pytest.raises(ValueError, match="MIN_CHARS"):
        NpuTurnCompactor.from_env({"SPLICE_NPU_TURN_COMPACT": "1", "SPLICE_NPU_TURN_COMPACT_MIN_CHARS": "256"})
    with pytest.raises(ValueError, match="KEEP_RATIO"):
        NpuTurnCompactor.from_env({"SPLICE_NPU_TURN_COMPACT": "1", "SPLICE_NPU_TURN_COMPACT_KEEP_RATIO": "0.0"})
    with pytest.raises(ValueError, match="KEEP_RATIO"):
        NpuTurnCompactor.from_env({"SPLICE_NPU_TURN_COMPACT": "1", "SPLICE_NPU_TURN_COMPACT_KEEP_RATIO": "1.5"})
    with pytest.raises(ValueError, match="SINK_TURNS"):
        NpuTurnCompactor.from_env({"SPLICE_NPU_TURN_COMPACT": "1", "SPLICE_NPU_TURN_COMPACT_SINK_TURNS": "-1"})
    with pytest.raises(ValueError, match="RECENT_TURNS"):
        NpuTurnCompactor.from_env({"SPLICE_NPU_TURN_COMPACT": "1", "SPLICE_NPU_TURN_COMPACT_RECENT_TURNS": "0"})
    with pytest.raises(ValueError, match="TIMEOUT_S"):
        NpuTurnCompactor.from_env({"SPLICE_NPU_TURN_COMPACT": "1", "SPLICE_NPU_TURN_COMPACT_TIMEOUT_S": "0"})
    with pytest.raises(ValueError, match="keep_ratio"):
        NpuTurnCompactor(keep_ratio=float("nan"))
    with pytest.raises(ValueError, match="min_chars"):
        NpuTurnCompactor(min_chars=True)  # type: ignore[arg-type]

    # Pure-stdlib lazy import guard: neither npu_turn_compactor nor numpy imported when env unset.
    cfg = _single_node_cfg(18001)
    monkeypatch.setitem(sys.modules, "numpy", None)
    monkeypatch.delitem(sys.modules, "hccomposer.npu_turn_compactor", raising=False)
    mesh = fleet_mesh.FleetMeshRouter.from_env_defaults(cfg, env={})
    assert mesh.npu_turn_compactor is None
    assert "hccomposer.npu_turn_compactor" not in sys.modules


def test_format_turn_document_compact_deterministic_and_preserves_tools_and_answer():
    turn = [
        {"role": "user", "content": "Inspect the database schema " + ("padding " * 80)},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "sql_describe_table", "arguments": "{}"}},
                {"id": "c2", "type": "function", "function": {"name": "fs_read_file", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "sql_describe_table", "content": '{"constraint":"chk_iso3"}'},
        {"role": "assistant", "content": "The billing_ledger table enforces chk_iso3."},
    ]
    doc1 = format_turn_document(turn)
    doc2 = format_turn_document(turn)
    assert doc1 == doc2
    assert len(doc1) <= 300
    assert "sql_describe_table" in doc1
    assert "fs_read_file" in doc1
    assert "billing_ledger" in doc1


# ------------------------------------------------------- core compaction --


def test_compacts_25_turn_agentic_session_recalls_turn3_needle_and_preserves_protocol():
    messages = _build_agentic_session(25, needle_turn=3, include_tools=True)
    body = {"model": "test-model", "messages": messages}
    body_snapshot = copy.deepcopy(body)

    with _mock_rerank_hub() as (hub_url, reqs):
        compactor = NpuTurnCompactor(hub_url=hub_url, min_chars=8000, keep_ratio=0.35, sink_turns=1, recent_turns=3)
        out_body, res = compactor.compact_request(body)

    # Caller input never mutated in-place.
    assert body == body_snapshot
    assert out_body is not body

    # 25 turns: 1 sink + 3 recent = 4 pinned; 21 candidates -> ceil(21 * 0.35) = 8 middle -> 12 kept, 13 dropped.
    assert res.compacted is True
    assert res.bypassed is False
    assert res.fail_open is False
    assert res.total_turns == 25
    assert res.kept_turns == 12
    assert res.dropped_turns == 13
    assert res.chars_after < res.chars_before
    assert res.elapsed_ms >= 0.0

    # Rerank request received exact 21 candidate turn documents with top_n=21.
    assert len(reqs) == 1
    assert reqs[0]["model"] == DEFAULT_MODEL
    assert reqs[0]["top_n"] == 21
    assert len(reqs[0]["documents"]) == 21
    assert all(len(d) <= 300 for d in reqs[0]["documents"])

    out_msgs = out_body["messages"]
    # Leading system message kept verbatim at index 0; zero mid-conversation system injection!
    assert out_msgs[0] == messages[0]
    assert sum(1 for m in out_msgs if m.get("role") == "system") == 1

    # Turn 0 (sink), Turn 3 (needle), and last 3 turns preserved in exact chronological order!
    joined = "\n".join(str(m.get("content") or "") for m in out_msgs)
    assert "Start a diagnostic audit of the turbine services." in joined
    assert "zephyr_quantum_valve target pressure is 417.5 kPa" in joined
    assert "Run routine step 22." in joined
    assert "Run routine step 23." in joined
    assert "What was the exact zephyr_quantum_valve target pressure we found earlier?" in joined

    # Chronological order preserved relative to original message list.
    orig_index = {id(m): idx for idx, m in enumerate(messages)}
    kept_positions = [orig_index[id(m)] for m in out_msgs]
    assert kept_positions == sorted(kept_positions)

    # Zero orphaned tool_call_ids and strict user->assistant alternation across turns!
    _assert_tool_protocol_valid(out_msgs)
    non_sys_non_tool_roles = [m["role"] for m in out_msgs[1:] if m["role"] in ("user", "assistant")]
    # Every user message is followed by assistant (except the final user prompt).
    for prev_r, next_r in itertools.pairwise(non_sys_non_tool_roles):
        assert not (prev_r == "user" and next_r == "user"), f"adjacent user roles: {non_sys_non_tool_roles}"

    st = compactor.stats()
    assert set(st) == {
        "enabled",
        "calls",
        "compacted_requests",
        "bypassed_requests",
        "fail_open_count",
        "total_turns_in",
        "total_turns_kept",
        "total_turns_dropped",
        "total_chars_before",
        "total_chars_after",
        "last_ms",
        "avg_ms",
        "min_chars",
        "keep_ratio",
        "sink_turns",
        "recent_turns",
        "model",
    }
    assert st["calls"] == 1
    assert st["compacted_requests"] == 1
    assert st["total_turns_in"] == 25
    assert st["total_turns_kept"] == 12
    assert st["total_turns_dropped"] == 13
    assert st["total_chars_after"] < st["total_chars_before"]


def test_multistep_tool_chain_inside_turn_stays_100_percent_atomic():
    chain_turn = [
        {"role": "user", "content": "Investigate multi-step billing_ledger deadlock across two tools."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "tc_chain_1", "type": "function", "function": {"name": "sql_active_locks", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "tc_chain_1", "name": "sql_active_locks", "content": '{"pid": 4242}'},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tc_chain_2",
                    "type": "function",
                    "function": {"name": "sql_explain_plan", "arguments": '{"pid":4242}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tc_chain_2", "name": "sql_explain_plan", "content": '{"scan":"seq_scan"}'},
        {"role": "assistant", "content": "Root cause: pid 4242 seq_scan deadlock on billing_ledger."},
    ]

    messages: list[dict[str, Any]] = [{"role": "system", "content": "System instructions."}]
    # Turn 0 (sink)
    messages.extend([{"role": "user", "content": "Begin session."}, {"role": "assistant", "content": "Ready."}])
    # Turn 1 (complex multi-step chain — should be kept when relevant, or dropped atomically when irrelevant)
    messages.extend(chain_turn)
    # Turns 2..8 (filler)
    for i in range(2, 9):
        messages.extend(
            [
                {"role": "user", "content": f"Routine filler {i} " + _make_filler(i, 6)},
                {"role": "assistant", "content": f"Done filler {i} " + _make_filler(i, 6)},
            ]
        )
    # Final turn
    messages.append({"role": "user", "content": "Summarize the billing_ledger deadlock root cause."})

    # Case A: relevant -> entire 6-message chain kept verbatim!
    with _mock_rerank_hub() as (hub_url, _):
        compactor = NpuTurnCompactor(hub_url=hub_url, min_chars=512, keep_ratio=0.25, sink_turns=1, recent_turns=2)
        out_keep, res_keep = compactor.compact_request({"model": "m", "messages": messages})
    assert res_keep.compacted is True
    _assert_tool_protocol_valid(out_keep["messages"])
    for m in chain_turn:
        assert m in out_keep["messages"]

    # Case B: irrelevant (force score 0.0 for chain turn, 1.0 for others) -> entire 6-message chain dropped cleanly!
    with _mock_rerank_hub(score_fn=lambda _q, d: 0.0 if "billing_ledger" in d else 1.0) as (hub_url, _):
        compactor = NpuTurnCompactor(hub_url=hub_url, min_chars=512, keep_ratio=0.25, sink_turns=1, recent_turns=2)
        out_drop, res_drop = compactor.compact_request({"model": "m", "messages": messages})
    assert res_drop.compacted is True
    _assert_tool_protocol_valid(out_drop["messages"])
    for m in chain_turn:
        assert m not in out_drop["messages"]


def test_cross_boundary_tool_call_span_merged_atomically():
    """Span merge keeps assistant(tool_calls) and tool(id) atomic even across an intervening message."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Lead system"},
        {"role": "user", "content": "Turn 0 sink"},
        {"role": "assistant", "content": "Ack 0"},
        # Interrupted tool call span: assistant declares tc_split -> user interrupt -> tool responds to tc_split
        {"role": "user", "content": "Start split tool call"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "tc_split", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
        },
        {"role": "user", "content": "Mid-flight user note while tool ran"},
        {"role": "tool", "tool_call_id": "tc_split", "name": "lookup", "content": "result_ok"},
        {"role": "assistant", "content": "Split tool call completed"},
        # Additional normal turns
        {"role": "user", "content": "Normal turn A"},
        {"role": "assistant", "content": "Normal reply A"},
        {"role": "user", "content": "Latest question"},
    ]
    leading, groups = group_messages_into_turns(messages)
    assert len(leading) == 1
    # Find which group holds assistant(tc_split) and tool(tc_split): MUST be the exact same group!
    asst_group = next(i for i, g in enumerate(groups) if 4 in g.indices)
    tool_group = next(i for i, g in enumerate(groups) if 6 in g.indices)
    assert asst_group == tool_group
    assert groups[asst_group].indices == (3, 4, 5, 6, 7)

    # Legacy function_call split across a developer message merges only its own span, not later unrelated turns.
    fc_msgs: list[dict[str, Any]] = [
        {"role": "user", "content": "Run legacy fn"},
        {"role": "assistant", "content": None, "function_call": {"name": "old_fn", "arguments": "{}"}},
        {"role": "developer", "content": "mid note"},
        {"role": "function", "name": "old_fn", "content": "ok"},
        {"role": "user", "content": "Unrelated next turn"},
        {"role": "assistant", "content": "Done"},
    ]
    _, fc_groups = group_messages_into_turns(fc_msgs)
    assert len(fc_groups) == 2
    assert fc_groups[0].indices == (0, 1, 2, 3)
    assert fc_groups[0].pinned is True  # inherited from merged developer message
    assert fc_groups[1].indices == (4, 5)
    assert fc_groups[1].pinned is False


def test_leading_and_mid_conversation_system_and_developer_messages_preserved():
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "Leading system prompt"},
        {"role": "developer", "content": "Leading developer rules"},
        {"role": "user", "content": "Sink turn user"},
        {"role": "assistant", "content": "Sink turn reply"},
    ]
    for i in range(1, 5):
        messages.append({"role": "user", "content": f"Filler A{i} " + _make_filler(i, 4)})
        messages.append({"role": "assistant", "content": f"Reply A{i} " + _make_filler(i, 4)})
    mid_dev = {"role": "developer", "content": "CRITICAL_MID_DEVELOPER_POLICY: never skip audit checks."}
    mid_sys = {"role": "system", "content": "CRITICAL_MID_SYSTEM_NOTICE: read-only mode enabled."}
    messages.append(mid_dev)
    messages.append(mid_sys)
    for i in range(5, 10):
        messages.append({"role": "user", "content": f"Filler B{i} " + _make_filler(i, 4)})
        messages.append({"role": "assistant", "content": f"Reply B{i} " + _make_filler(i, 4)})
    messages.append({"role": "user", "content": "Latest user request"})

    with _mock_rerank_hub(score_fn=lambda _q, _d: 0.5) as (hub_url, _):
        compactor = NpuTurnCompactor(hub_url=hub_url, min_chars=512, keep_ratio=0.25, sink_turns=1, recent_turns=2)
        out_body, res = compactor.compact_request({"model": "m", "messages": messages})

    assert res.compacted is True
    out_msgs = out_body["messages"]
    assert out_msgs[0] == messages[0]
    assert out_msgs[1] == messages[1]
    assert mid_dev in out_msgs
    assert mid_sys in out_msgs


def test_sink_zero_recent_window_and_deterministic_recency_tie_breaking():
    messages: list[dict[str, Any]] = []
    for i in range(8):
        messages.append({"role": "user", "content": f"TurnMarker_{i} " + _make_filler(i, 4)})
        messages.append({"role": "assistant", "content": f"ReplyMarker_{i} " + _make_filler(i, 4)})
    messages.append({"role": "user", "content": "Final question"})

    # All candidate scores identical -> ties break deterministically by recency!
    # 9 turns, sink=0, recent=2 -> 7 candidates (turns 0..6); keep_ratio=0.25 -> ceil(1.75)=2 -> turns 5 & 6!
    with _mock_rerank_hub(score_fn=lambda _q, _d: 0.5) as (hub_url, _):
        compactor = NpuTurnCompactor(hub_url=hub_url, min_chars=512, keep_ratio=0.25, sink_turns=0, recent_turns=2)
        out_body, res = compactor.compact_request({"model": "m", "messages": messages})

    assert res.compacted is True
    assert res.total_turns == 9
    assert res.kept_turns == 4  # 2 kept middle (turns 5, 6) + 2 recent (turns 7, 8)
    assert res.dropped_turns == 5
    text = "\n".join(m["content"] for m in out_body["messages"])
    assert "TurnMarker_5" in text
    assert "TurnMarker_6" in text
    assert "TurnMarker_7" in text
    assert "TurnMarker_0" not in text
    assert "TurnMarker_4" not in text


def test_mid_tool_loop_ending_with_tool_role_stays_intact():
    """Active agentic loop ending on role='tool' uses latest user message as query and pins the active tool chain."""
    messages = _build_agentic_session(12, needle_turn=2, include_tools=True)
    # Append an in-progress assistant(tool_calls) + tool result at the tail!
    messages.append(
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "call_tail_live", "type": "function", "function": {"name": "fs_read_file", "arguments": "{}"}}
            ],
        }
    )
    messages.append(
        {"role": "tool", "tool_call_id": "call_tail_live", "name": "fs_read_file", "content": "live_tail_output"}
    )

    with _mock_rerank_hub() as (hub_url, reqs):
        compactor = NpuTurnCompactor(hub_url=hub_url, min_chars=512, keep_ratio=0.35, sink_turns=1, recent_turns=2)
        out_body, res = compactor.compact_request({"model": "m", "messages": messages})

    assert res.compacted is True
    assert len(reqs) == 1
    assert "zephyr_quantum_valve" in reqs[0]["query"]
    _assert_tool_protocol_valid(out_body["messages"])
    assert out_body["messages"][-1]["tool_call_id"] == "call_tail_live"


def test_legacy_function_call_kept_atomic_and_multimodal_user_query_extracted():
    messages: list[dict[str, Any]] = [{"role": "system", "content": "sys"}]
    for i in range(10):
        messages.append({"role": "user", "content": f"Step {i} " + _make_filler(i, 4)})
        if i == 3:
            messages.append(
                {
                    "role": "assistant",
                    "content": None,
                    "function_call": {"name": "legacy_lookup", "arguments": '{"k":"v"}'},
                }
            )
            messages.append({"role": "function", "name": "legacy_lookup", "content": "legacy_secret_value_99"})
        messages.append({"role": "assistant", "content": f"Done {i} " + _make_filler(i, 4)})
    messages.append(
        {
            "role": "user",
            "content": [{"type": "text", "text": "Recall legacy_secret_value_99 from legacy_lookup."}],
        }
    )

    with _mock_rerank_hub() as (hub_url, _):
        compactor = NpuTurnCompactor(hub_url=hub_url, min_chars=512, keep_ratio=0.3, sink_turns=1, recent_turns=2)
        out_body, res = compactor.compact_request({"model": "m", "messages": messages})

    assert res.compacted is True
    joined = "\n".join(str(m.get("content") or "") for m in out_body["messages"])
    assert "legacy_secret_value_99" in joined
    assert any(isinstance(m.get("function_call"), dict) for m in out_body["messages"])


# ------------------------------------------------------ bypass invariants --


@pytest.mark.parametrize(
    "case,body,compactor_kwargs,force",
    [
        ("disabled_instance", {"messages": _build_agentic_session(10)}, {"enabled": False, "min_chars": 512}, None),
        ("force_false", {"messages": _build_agentic_session(10)}, {"enabled": True, "min_chars": 512}, False),
        ("missing_messages", {"model": "m"}, {"min_chars": 512}, None),
        ("non_list_messages", {"messages": "not a list"}, {"min_chars": 512}, None),
        ("empty_messages", {"messages": []}, {"min_chars": 512}, None),
        (
            "below_min_chars",
            {
                "messages": [
                    {"role": "user", "content": f"q{i}"}
                    for i in range(10)
                ]
            },
            {"min_chars": 12000},
            None,
        ),
        (
            "too_few_turns",
            {
                "messages": [
                    {"role": "user", "content": "u0 " + ("x" * 1000)},
                    {"role": "assistant", "content": "a0 " + ("x" * 1000)},
                    {"role": "user", "content": "u1 " + ("x" * 1000)},
                    {"role": "assistant", "content": "a1 " + ("x" * 1000)},
                    {"role": "user", "content": "u2 " + ("x" * 1000)},
                ]
            },
            {"min_chars": 512, "sink_turns": 1, "recent_turns": 2},
            None,
        ),
        (
            "one_candidate_turn_bypass",
            {
                "messages": [
                    {"role": "user", "content": "u0 " + ("x" * 500)},
                    {"role": "assistant", "content": "a0 " + ("x" * 500)},
                    {"role": "user", "content": "u1 " + ("x" * 500)},
                    {"role": "assistant", "content": "a1 " + ("x" * 500)},
                    {"role": "user", "content": "u2 " + ("x" * 500)},
                    {"role": "assistant", "content": "a2 " + ("x" * 500)},
                    {"role": "user", "content": "u3 " + ("x" * 500)},
                ]
            },
            {"min_chars": 512, "sink_turns": 1, "recent_turns": 2},
            None,
        ),
        (
            "empty_user_query",
            {
                "messages": [
                    {"role": "system", "content": "sys " + ("x" * 800)},
                    {"role": "assistant", "content": "a1 " + ("x" * 400)},
                    {"role": "user", "content": "   "},
                    {"role": "assistant", "content": "a2 " + ("x" * 400)},
                    {"role": "user", "content": ""},
                    {"role": "assistant", "content": "a3 " + ("x" * 400)},
                    {"role": "user", "content": "   "},
                    {"role": "assistant", "content": "a4 " + ("x" * 400)},
                    {"role": "user", "content": ""},
                ]
            },
            {"min_chars": 512, "sink_turns": 0, "recent_turns": 1},
            None,
        ),
        (
            "keep_ratio_1_all_within_budget",
            {"messages": _build_agentic_session(10)},
            {"min_chars": 512, "keep_ratio": 1.0, "sink_turns": 1, "recent_turns": 2},
            None,
        ),
    ],
)
def test_bypass_invariants_never_call_hub(
    case: str,
    body: dict[str, Any],
    compactor_kwargs: dict[str, Any],
    force: bool | None,
):
    with _mock_rerank_hub() as (hub_url, reqs):
        compactor = NpuTurnCompactor(hub_url=hub_url, **compactor_kwargs)
        out_body, res = compactor.compact_request(body, force=force)

    assert reqs == [], f"unexpected Hub call for {case}"
    assert out_body is body
    assert res.compacted is False
    assert res.bypassed is True
    assert res.fail_open is False
    assert compactor.stats()["bypassed_requests"] == 1


# ------------------------------------------------------ fail-open resilience --


def _full_rerank_override(doc_count: int, *, mutate_pos: int, entry: dict[str, Any]) -> tuple[int, bytes]:
    """Build a full-length ``/v1/rerank`` response with exactly one malformed entry at ``mutate_pos``."""
    results = [{"index": i, "relevance_score": 0.5} for i in range(doc_count)]
    results[mutate_pos] = entry
    return 200, json.dumps({"results": results}, allow_nan=True).encode("utf-8")


@pytest.mark.parametrize(
    "label,override",
    [
        ("http_500", (500, b'{"error":"internal"}')),
        ("malformed_json", (200, b"{bad json")),
        ("non_dict_json", (200, b"[1,2,3]")),
        ("empty_results", (200, b'{"results":[]}')),
        ("nan_score", _full_rerank_override(7, mutate_pos=3, entry={"index": 3, "relevance_score": float("nan")})),
        ("inf_score", _full_rerank_override(7, mutate_pos=3, entry={"index": 3, "relevance_score": float("inf")})),
        ("bool_score", _full_rerank_override(7, mutate_pos=3, entry={"index": 3, "relevance_score": True})),
        ("non_numeric_score", _full_rerank_override(7, mutate_pos=3, entry={"index": 3, "relevance_score": "0.9"})),
        ("bool_index", _full_rerank_override(7, mutate_pos=1, entry={"index": True, "relevance_score": 0.9})),
        ("neg_index", _full_rerank_override(7, mutate_pos=3, entry={"index": -1, "relevance_score": 0.9})),
        ("oob_index", _full_rerank_override(7, mutate_pos=3, entry={"index": 7, "relevance_score": 0.9})),
        ("duplicate_index", _full_rerank_override(7, mutate_pos=3, entry={"index": 2, "relevance_score": 0.9})),
        (
            "partial_coverage",
            (
                200,
                json.dumps(
                    {"results": [{"index": i, "relevance_score": 0.9 - i * 0.05} for i in range(4)]}
                ).encode("utf-8"),
            ),
        ),
    ],
)
def test_fail_open_on_bad_hub_responses(label: str, override: tuple[int, bytes]):
    body = {"model": "test-model", "messages": _build_agentic_session(10)}
    with _mock_rerank_hub(raw_override=override) as (hub_url, reqs):
        compactor = NpuTurnCompactor(hub_url=hub_url, min_chars=512, keep_ratio=0.35, sink_turns=1, recent_turns=2)
        out_body, res = compactor.compact_request(body)

    assert len(reqs) == 1
    assert len(reqs[0]["documents"]) == 7
    assert out_body is body, label
    assert res.compacted is False
    assert res.bypassed is False
    assert res.fail_open is True
    assert res.dropped_turns == 0
    assert res.kept_turns == res.total_turns
    assert compactor.stats()["fail_open_count"] == 1


def test_review_regressions_ambiguous_tools_mid_turn_developer_and_malformed_messages():
    # 1a. Duplicate tool_call_id across two assistant messages -> bypass cleanly ("ambiguous_tool_pairing").
    dup_tc_messages = _build_agentic_session(10, needle_turn=2, include_tools=False)
    dup_tc_messages.insert(
        4,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "dup_1", "type": "function", "function": {"name": "a", "arguments": "{}"}}],
        },
    )
    dup_tc_messages.insert(5, {"role": "tool", "tool_call_id": "dup_1", "name": "a", "content": "ok1"})
    dup_tc_messages.insert(
        8,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": "dup_1", "type": "function", "function": {"name": "b", "arguments": "{}"}}],
        },
    )
    dup_tc_messages.insert(9, {"role": "tool", "tool_call_id": "dup_1", "name": "b", "content": "ok2"})
    dup_body = {"model": "m", "messages": dup_tc_messages}

    # 1b. Unmatched role="tool" (no preceding assistant declaration) -> bypass cleanly.
    orphan_tool_messages = _build_agentic_session(10, needle_turn=2, include_tools=False)
    orphan_tool_messages.insert(4, {"role": "tool", "tool_call_id": "ghost_id", "name": "x", "content": "orphan"})
    orphan_body = {"model": "m", "messages": orphan_tool_messages}

    # 1c. Overlapping legacy function_call (second function_call before first is answered) -> bypass cleanly.
    overlap_fc_messages = _build_agentic_session(10, needle_turn=2, include_tools=False)
    overlap_fc_messages.insert(
        4, {"role": "assistant", "content": None, "function_call": {"name": "fn1", "arguments": "{}"}}
    )
    overlap_fc_messages.insert(
        7, {"role": "assistant", "content": None, "function_call": {"name": "fn2", "arguments": "{}"}}
    )
    overlap_fc_messages.insert(8, {"role": "function", "name": "fn2", "content": "res2"})
    overlap_fc_body = {"model": "m", "messages": overlap_fc_messages}

    # 1d. Unmatched role="function" without preceding function_call -> bypass cleanly.
    orphan_fn_messages = _build_agentic_session(10, needle_turn=2, include_tools=False)
    orphan_fn_messages.insert(4, {"role": "function", "name": "ghost_fn", "content": "res"})
    orphan_fn_body = {"model": "m", "messages": orphan_fn_messages}

    with _mock_rerank_hub() as (hub_url, reqs):
        compactor = NpuTurnCompactor(hub_url=hub_url, min_chars=512, keep_ratio=0.35, sink_turns=1, recent_turns=2)
        for bad_body in (dup_body, orphan_body, overlap_fc_body, orphan_fn_body):
            out_b, res_b = compactor.compact_request(bad_body)
            assert out_b is bad_body
            assert res_b.compacted is False
            assert res_b.bypassed is True
            assert res_b.reason == "ambiguous_tool_pairing"
        assert reqs == []

        # 2. Mid-conversation developer message inside a turn MUST keep [user, developer, assistant] atomic & pinned!
        mid_dev_messages: list[dict[str, Any]] = [
            {"role": "user", "content": "sink " + _make_filler(0, 4)},
            {"role": "assistant", "content": "sink_reply " + _make_filler(0, 4)},
            {"role": "user", "content": "q " + _make_filler(1, 4)},
            {"role": "assistant", "content": "q_reply " + _make_filler(1, 4)},
            {"role": "user", "content": "other " + _make_filler(2, 4)},
            {"role": "assistant", "content": "other_reply " + _make_filler(2, 4)},
            {"role": "user", "content": "real query"},
            {"role": "developer", "content": "policy"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "tail_1 " + _make_filler(4, 4)},
            {"role": "assistant", "content": "tail_1_reply " + _make_filler(4, 4)},
            {"role": "user", "content": "final_q"},
        ]
        comp_mid = NpuTurnCompactor(hub_url=hub_url, min_chars=512, keep_ratio=0.5, sink_turns=1, recent_turns=2)
        out_mid, res_mid = comp_mid.compact_request({"model": "m", "messages": mid_dev_messages})
        assert res_mid.compacted is True
        # The pinned mid-developer turn must NOT be sent as a droppable rerank candidate.
        assert len(reqs) == 1
        assert all("real query" not in doc and "policy" not in doc for doc in reqs[0]["documents"])
        kept_contents = [m["content"] for m in out_mid["messages"]]
        assert "real query" in kept_contents
        assert "policy" in kept_contents
        assert "answer" in kept_contents
        idx_real = kept_contents.index("real query")
        assert kept_contents[idx_real : idx_real + 3] == ["real query", "policy", "answer"]

        # 3. Malformed messages containing non-Mapping elements (None, str, int) bypass cleanly.
        for bad_elem in (None, "raw string", 42):
            malformed_body = {
                "model": "m",
                "messages": [*_build_agentic_session(6, include_tools=False), bad_elem],
            }
            out_m, res_m = compactor.compact_request(malformed_body)
            assert out_m is malformed_body
            assert res_m.compacted is False
            assert res_m.bypassed is True
            assert res_m.reason == "malformed_messages"


def test_fail_open_on_connection_refused_and_timeout():
    body = {"model": "test-model", "messages": _build_agentic_session(10)}

    comp_refused = NpuTurnCompactor(
        hub_url="http://127.0.0.1:1", min_chars=512, keep_ratio=0.35, sink_turns=1, recent_turns=2, timeout_s=0.2
    )
    out_ref, res_ref = comp_refused.compact_request(body)
    assert out_ref is body
    assert res_ref.fail_open is True
    assert comp_refused.stats()["fail_open_count"] == 1

    with _mock_rerank_hub(delay_s=0.25) as (hub_url, _reqs):
        comp_slow = NpuTurnCompactor(
            hub_url=hub_url, min_chars=512, keep_ratio=0.35, sink_turns=1, recent_turns=2, timeout_s=0.05
        )
        out_slow, res_slow = comp_slow.compact_request(body)
    assert out_slow is body
    assert res_slow.fail_open is True
    assert comp_slow.stats()["fail_open_count"] == 1


def test_thread_safety_concurrent_compaction():
    body = {"model": "test-model", "messages": _build_agentic_session(15)}
    with _mock_rerank_hub() as (hub_url, _reqs):
        compactor = NpuTurnCompactor(hub_url=hub_url, min_chars=512, keep_ratio=0.35, sink_turns=1, recent_turns=3)
        errors: list[Exception] = []

        def _worker() -> None:
            try:
                for _ in range(4):
                    out, res = compactor.compact_request(body)
                    assert res.compacted is True
                    _assert_tool_protocol_valid(out["messages"])
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_worker) for _ in range(6)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(timeout=5.0)

    assert errors == []
    st = compactor.stats()
    assert st["calls"] == 24
    assert st["compacted_requests"] == 24
    assert st["total_turns_in"] == 24 * 15
    assert st["total_turns_kept"] + st["total_turns_dropped"] == st["total_turns_in"]
    assert st["avg_ms"] >= 0.0


# ------------------------------------------- FleetMeshRouter integration --


class _SpyKvCompactor:
    def __init__(self, trace: list[str]) -> None:
        self.enabled = True
        self._trace = trace

    def compact_request(self, body: dict[str, Any], *, force=None):
        self._trace.append("kv_compactor")
        return body, {"evicted": False}

    def telemetry(self) -> dict[str, Any]:
        return {"enabled": True}


def test_fleet_mesh_end_to_end_turn_compaction_headers_streaming_health_and_tool_pruner_order():
    seen_upstream: list[dict[str, Any]] = []
    order_trace: list[str] = []

    def _traced_score(query: str, doc: str) -> float:
        stage = "tool_pruner" if "[params:" in doc or ": " in doc.split()[0] else "turn_compactor"
        if not order_trace or order_trace[-1] != stage:
            order_trace.append(stage)
        return _keyword_score(query, doc)

    tools = [_fn_tool(f"tool_{i:02d}", f"Utility tool number {i}") for i in range(18)]
    tools[0] = _fn_tool("sql_query_select", "Execute SQL query against calibration valve specs")
    tools[1] = _fn_tool("metrics_query_promql", "Query Prometheus cluster metrics")

    with (
        _mock_rerank_hub(score_fn=_traced_score) as (hub_url, rerank_reqs),
        _serve_http(_make_capture_backend(seen_upstream)) as (_, backend_port),
    ):
        cfg = _single_node_cfg(backend_port)
        tool_pruner = NpuToolSetPruner(hub_url=hub_url, top_k=6, min_tools=10)
        turn_compactor = NpuTurnCompactor(
            hub_url=hub_url, min_chars=4000, keep_ratio=0.35, sink_turns=1, recent_turns=3
        )
        router = fleet_mesh.FleetMeshRouter(
            cfg,
            npu_tool_pruner=tool_pruner,
            npu_turn_compactor=turn_compactor,
            npu_kv_compactor=_SpyKvCompactor(order_trace),
        )
        with fleet_mesh.make_mesh_server(router, "127.0.0.1", 0) as server:
            mesh_port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            base = f"http://127.0.0.1:{mesh_port}"
            try:
                chat_req = {
                    "model": "test-model",
                    "messages": _build_agentic_session(20, needle_turn=3, include_tools=True),
                    "tools": tools,
                }

                # 1. Buffered chat: turn_compactor -> tool_pruner -> kv_compactor!
                code, hdrs, doc = _http_json(f"{base}/v1/chat/completions", method="POST", body=chat_req)
                assert code == 200
                assert order_trace == ["turn_compactor", "tool_pruner", "kv_compactor"]
                assert len(seen_upstream) == 1
                assert len(seen_upstream[-1]["tools"]) == 6
                assert len(seen_upstream[-1]["messages"]) < len(chat_req["messages"])
                _assert_tool_protocol_valid(seen_upstream[-1]["messages"])
                # Tool used in kept needle turn must remain in pruned tools!
                kept_tool_names = {t_def["function"]["name"] for t_def in seen_upstream[-1]["tools"]}
                assert "sql_query_select" in kept_tool_names

                assert hdrs["X-NeuralSplice-NPU-Turns-Total"] == "20"
                assert int(hdrs["X-NeuralSplice-NPU-Turns-Dropped"]) > 0
                assert (
                    int(hdrs["X-NeuralSplice-NPU-Turns-Kept"]) + int(hdrs["X-NeuralSplice-NPU-Turns-Dropped"]) == 20
                )
                assert float(hdrs["X-NeuralSplice-NPU-Turn-Compact-Ms"]) >= 0.0
                assert doc["splice_mesh"]["npu_turn_compactor"]["compacted"] is True

                # 2. Per-request disable header X-NeuralSplice-NPU-Turn-Compact: 0 skips compaction.
                before_reranks = len(rerank_reqs)
                code2, hdrs2, _ = _http_json(
                    f"{base}/v1/chat/completions",
                    method="POST",
                    body={k: v for k, v in chat_req.items() if k != "tools"},
                    headers={"X-NeuralSplice-NPU-Turn-Compact": "0"},
                )
                assert code2 == 200
                assert len(rerank_reqs) == before_reranks
                assert len(seen_upstream[-1]["messages"]) == len(chat_req["messages"])
                assert "X-NeuralSplice-NPU-Turns-Dropped" not in hdrs2

                # 3. Streaming request ALSO compacts turns and emits response headers.
                req_sse = urllib.request.Request(
                    f"{base}/v1/chat/completions",
                    data=json.dumps({**chat_req, "stream": True}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req_sse, timeout=5.0) as resp:
                    sse_hdrs = {k: v for k, v in resp.headers.items()}
                    sse_body = resp.read()
                assert b"data: [DONE]" in sse_body
                assert int(sse_hdrs["X-NeuralSplice-NPU-Turns-Dropped"]) > 0
                _assert_tool_protocol_valid(seen_upstream[-1]["messages"])

                # 4. /health AND /v1/npu/status expose live turn compactor telemetry.
                code_h, _, health_doc = _http_json(f"{base}/health")
                assert code_h == 200
                assert health_doc["npu_turn_compactor"]["compacted_requests"] == 2
                assert health_doc["npu_turn_compactor"]["bypassed_requests"] == 1

                code_s, _, status_doc = _http_json(f"{base}/v1/npu/status")
                assert code_s == 200
                assert status_doc["turn_compactor"]["compacted_requests"] == 2
                assert status_doc["turn_compactor"]["bypassed_requests"] == 1
            finally:
                server.shutdown()
                t.join(timeout=2.0)


def test_from_env_defaults_env_preserved_for_ondemand_turn_compactor_and_status(
    monkeypatch: pytest.MonkeyPatch,
):
    seen_upstream: list[dict[str, Any]] = []
    # Poison process os.environ to prove from_env_defaults(..., env=...) is honored instead.
    monkeypatch.setenv("SPLICE_NPU_HUB_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("SPLICE_NPU_TURN_COMPACT_KEEP_RATIO", "0.9")

    with (
        _mock_rerank_hub() as (hub_url, reqs),
        _serve_http(_make_capture_backend(seen_upstream)) as (_, backend_port),
    ):
        cfg = _single_node_cfg(backend_port)
        router = fleet_mesh.FleetMeshRouter.from_env_defaults(
            cfg,
            env={
                "SPLICE_NPU_HUB_URL": hub_url,
                "SPLICE_NPU_TURN_COMPACT_MIN_CHARS": "50000",  # high threshold bypassed by force=True header
                "SPLICE_NPU_TURN_COMPACT_KEEP_RATIO": "0.25",
                "SPLICE_NPU_TURN_COMPACT_SINK_TURNS": "1",
                "SPLICE_NPU_TURN_COMPACT_RECENT_TURNS": "2",
            },
        )
        assert router.npu_turn_compactor is None
        assert router.npu_status()["turn_compactor"] == {"enabled": False}

        short_multi_turn = {
            "model": "test-model",
            "messages": [
                {"role": "system", "content": "sys"},
                *[
                    msg
                    for i in range(8)
                    for msg in (
                        {"role": "user", "content": f"short user question {i}"},
                        {"role": "assistant", "content": f"short answer {i}"},
                    )
                ],
                {"role": "user", "content": "final short question"},
            ],
        }
        _, hdrs = router.complete_chat(
            short_multi_turn,
            headers={"X-NeuralSplice-NPU-Turn-Compact": "1"},
        )
        assert len(reqs) == 1
        assert len(seen_upstream) == 1
        assert len(seen_upstream[0]["messages"]) < len(short_multi_turn["messages"])
        assert hdrs["X-NeuralSplice-NPU-Turns-Total"] == "9"
        assert int(hdrs["X-NeuralSplice-NPU-Turns-Dropped"]) > 0

        status = router.npu_status()
        assert status["turn_compactor"]["enabled"] is True
        assert status["turn_compactor"]["compacted_requests"] == 1
        assert status["turn_compactor"]["keep_ratio"] == pytest.approx(0.25)

        # /health also reflects the lazily activated on-demand turn compactor!
        with fleet_mesh.make_mesh_server(router, "127.0.0.1", 0) as server:
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                code_h, _, health_doc = _http_json(f"http://127.0.0.1:{server.server_address[1]}/health")
                assert code_h == 200
                assert health_doc["npu_turn_compactor"]["compacted_requests"] == 1
            finally:
                server.shutdown()
                t.join(timeout=2.0)


def test_semantic_cache_isolated_across_turn_compact_modes():
    import numpy as np

    from hccomposer.npu_cache import NpuSemanticResponseCache
    from hccomposer.npu_turn_compactor import TurnCompactResult

    seen_upstream: list[dict[str, Any]] = []

    class _ModeAwareBackend(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n).decode("utf-8"))
            seen_upstream.append(req)
            user_txt = req["messages"][-1]["content"]
            content = "turn-compacted-answer" if "[TURN_COMPACTED]" in user_txt else "full-history-answer"
            reply = {
                "id": f"chatcmpl-{len(seen_upstream)}",
                "object": "chat.completion",
                "model": req.get("model", "test-model"),
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}
                ],
            }
            raw = json.dumps(reply).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    class _FakeTurnCompactor:
        enabled = True

        def compact_request(self, body: dict[str, Any], *, force=None):
            if force is False:
                return body, TurnCompactResult(
                    compacted=False,
                    bypassed=True,
                    fail_open=False,
                    total_turns=1,
                    kept_turns=1,
                    dropped_turns=0,
                    chars_before=40,
                    chars_after=40,
                    elapsed_ms=0.0,
                    reason="disabled",
                )
            out = dict(body)
            msgs = [dict(m) for m in body["messages"]]
            msgs[-1]["content"] = "[TURN_COMPACTED] " + msgs[-1]["content"]
            out["messages"] = msgs
            return out, TurnCompactResult(
                compacted=True,
                bypassed=False,
                fail_open=False,
                total_turns=10,
                kept_turns=4,
                dropped_turns=6,
                chars_before=20000,
                chars_after=8000,
                elapsed_ms=4.2,
                reason="compacted",
            )

        def telemetry(self) -> dict[str, Any]:
            return {"enabled": True}

    cache = NpuSemanticResponseCache(
        hub_http_url="http://127.0.0.1:8895",
        embed_fn=lambda _text, _model: (np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32), 1.0),
    )
    req_body = {
        "model": "test-model",
        "temperature": 0.0,
        "messages": [{"role": "user", "content": "Explain the multi-turn compaction policy"}],
    }

    with _serve_http(_ModeAwareBackend) as (_, backend_port):
        router = fleet_mesh.FleetMeshRouter(
            _single_node_cfg(backend_port),
            npu_cache=cache,
            npu_turn_compactor=_FakeTurnCompactor(),
        )

        # 1. Forced turn compaction stores compacted reply under turn_compact="force".
        r1, h1 = router.complete_chat(req_body, headers={"X-NeuralSplice-NPU-Turn-Compact": "1"})
        assert r1["choices"][0]["message"]["content"] == "turn-compacted-answer"
        assert h1["X-Splice-NPU-Cache"] == "MISS"
        assert len(seen_upstream) == 1

        # 2. Opt-out X-NeuralSplice-NPU-Turn-Compact: 0 MUST NOT hit the compacted entry!
        r2, h2 = router.complete_chat(req_body, headers={"X-NeuralSplice-NPU-Turn-Compact": "0"})
        assert r2["choices"][0]["message"]["content"] == "full-history-answer"
        assert h2["X-Splice-NPU-Cache"] == "MISS"
        assert len(seen_upstream) == 2

        # 3. Default (auto) stores under turn_compact="auto" (distinct from both "force" and omitted).
        r_auto, h_auto = router.complete_chat(req_body)
        assert r_auto["choices"][0]["message"]["content"] == "turn-compacted-answer"
        assert h_auto["X-Splice-NPU-Cache"] == "MISS"
        assert len(seen_upstream) == 3

        # 4. Repeat X-NeuralSplice-NPU-Turn-Compact: 1 hits compacted partition cleanly.
        r3, h3 = router.complete_chat(req_body, headers={"X-NeuralSplice-NPU-Turn-Compact": "1"})
        assert r3["choices"][0]["message"]["content"] == "turn-compacted-answer"
        assert h3["X-Splice-NPU-Cache"] == "HIT"
        assert len(seen_upstream) == 3

        # 5. Repeat X-NeuralSplice-NPU-Turn-Compact: 0 hits uncompacted partition cleanly.
        r4, h4 = router.complete_chat(req_body, headers={"X-NeuralSplice-NPU-Turn-Compact": "0"})
        assert r4["choices"][0]["message"]["content"] == "full-history-answer"
        assert h4["X-Splice-NPU-Cache"] == "HIT"
        assert len(seen_upstream) == 3

        # 6. Repeat default (auto) hits auto partition cleanly.
        r5, h5 = router.complete_chat(req_body)
        assert r5["choices"][0]["message"]["content"] == "turn-compacted-answer"
        assert h5["X-Splice-NPU-Cache"] == "HIT"
        assert len(seen_upstream) == 3


def test_disabled_configured_compactor_overridden_by_force_header_and_leading_non_user():
    seen_upstream: list[dict[str, Any]] = []
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "sys"},
        {"role": "assistant", "content": "Initial greeting before first user turn."},
        *_build_agentic_session(12, needle_turn=2, include_tools=True)[1:],
    ]
    with (
        _mock_rerank_hub() as (hub_url, _reqs),
        _serve_http(_make_capture_backend(seen_upstream)) as (_, backend_port),
    ):
        cfg = _single_node_cfg(backend_port)
        disabled = NpuTurnCompactor(
            hub_url=hub_url, min_chars=512, keep_ratio=0.35, sink_turns=1, recent_turns=2, enabled=False
        )
        router = fleet_mesh.FleetMeshRouter(cfg, npu_turn_compactor=disabled)

        # Default request bypasses disabled compactor.
        _, h_off = router.complete_chat({"model": "test-model", "messages": messages})
        assert len(seen_upstream[-1]["messages"]) == len(messages)
        assert "X-NeuralSplice-NPU-Turns-Dropped" not in h_off

        # X-NeuralSplice-NPU-Turn-Compact: 1 overrides enabled=False and preserves leading non-user sink cleanly.
        _, h_on = router.complete_chat(
            {"model": "test-model", "messages": messages},
            headers={"X-NeuralSplice-NPU-Turn-Compact": "1"},
        )
        assert int(h_on["X-NeuralSplice-NPU-Turns-Dropped"]) > 0
        assert seen_upstream[-1]["messages"][1]["content"] == "Initial greeting before first user turn."
        _assert_tool_protocol_valid(seen_upstream[-1]["messages"])


def test_duplicate_tool_result_and_mismatched_legacy_function_name_bypass():
    with _mock_rerank_hub() as (hub_url, reqs):
        comp = NpuTurnCompactor(hub_url=hub_url, min_chars=512, recent_turns=2)

        # 1. Duplicate role=tool results for one declared tool_call_id bypass unchanged.
        dup_res_msgs = [{"role": "user", "content": f"Turn {i}"} for i in range(10)]
        dup_res_msgs[2:2] = [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "call_x", "type": "function", "function": {"name": "foo", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "call_x", "content": "ok-1"},
            {"role": "tool", "tool_call_id": "call_x", "content": "ok-2"},
        ]
        body1 = {"model": "test", "messages": dup_res_msgs}
        out1, res1 = comp.compact_request(body1, force=True)
        assert out1 is body1
        assert res1.bypassed is True
        assert res1.reason == "ambiguous_tool_pairing"

        # 2. Legacy role=function result with mismatched name bypasses unchanged.
        mismatch_fn_msgs = [{"role": "user", "content": f"Turn {i}"} for i in range(10)]
        mismatch_fn_msgs[2:2] = [
            {"role": "assistant", "content": None, "function_call": {"name": "foo", "arguments": "{}"}},
            {"role": "function", "name": "bar", "content": "ok"},
        ]
        body2 = {"model": "test", "messages": mismatch_fn_msgs}
        out2, res2 = comp.compact_request(body2, force=True)
        assert out2 is body2
        assert res2.bypassed is True
        assert res2.reason == "ambiguous_tool_pairing"
        assert len(reqs) == 0


def test_turn_compactor_runs_before_tool_pruner_so_dropped_turn_tools_are_not_pinned():
    seen_upstream: list[dict[str, Any]] = []
    tools = [_fn_tool(f"filler_tool_{i:02d}", f"Irrelevant filler utility {i}") for i in range(24)]
    tools[0] = _fn_tool("sql_query_select", "Execute SQL query against calibration valve specs")

    # Build 18 turns where each middle turn calls a different filler_tool_XX, except turn 2 (sql_query_select).
    msgs: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a precise assistant."},
        {"role": "user", "content": "Start system audit."},
        {"role": "assistant", "content": "Audit started."},
    ]
    for t in range(1, 17):
        cid = f"c_{t}"
        if t == 2:
            tname = "sql_query_select"
            ttext = "Calibration valve tolerance spec KRYO-9921 verified." + (" filler" * 40)
        else:
            tname = f"filler_tool_{t:02d}"
            ttext = f"Routine office catering step {t} nominal." + (" filler" * 40)
        msgs.append({"role": "user", "content": f"Run step {t}."})
        msgs.append(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": cid, "type": "function", "function": {"name": tname, "arguments": "{}"}}],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": cid, "name": tname, "content": ttext})
        msgs.append({"role": "assistant", "content": f"Done step {t}."})
    msgs.append({"role": "user", "content": "Check calibration valve tolerance spec KRYO-9921 via SQL."})

    with (
        _mock_rerank_hub(score_fn=_keyword_score) as (hub_url, _reqs),
        _serve_http(_make_capture_backend(seen_upstream)) as (_, backend_port),
    ):
        cfg = _single_node_cfg(backend_port)
        turn_compactor = NpuTurnCompactor(
            hub_url=hub_url, min_chars=2000, keep_ratio=0.25, sink_turns=1, recent_turns=2
        )
        tool_pruner = NpuToolSetPruner(hub_url=hub_url, top_k=6, min_tools=10)
        router = fleet_mesh.FleetMeshRouter(
            cfg, npu_turn_compactor=turn_compactor, npu_tool_pruner=tool_pruner
        )
        _, hdrs = router.complete_chat({"model": "test-model", "messages": msgs, "tools": tools})
        kept_tools = seen_upstream[-1]["tools"]
        kept_names = {t["function"]["name"] for t in kept_tools}
        # Because turn_compactor ran first, dropped filler turns' tools were NOT pinned:
        # without this order, 16 historical tools + 2 overflow = 18 tools would have been kept!
        assert len(kept_tools) < 12, f"expected <12 kept tools after turn compaction, got {len(kept_tools)}"
        assert "sql_query_select" in kept_names
        assert int(hdrs["X-NeuralSplice-NPU-Turns-Dropped"]) >= 8
        surviving_msgs = seen_upstream[-1]["messages"]
        _assert_tool_protocol_valid(surviving_msgs)
        surviving_called_tools = {
            tc["function"]["name"]
            for m in surviving_msgs
            if m.get("role") == "assistant"
            for tc in (m.get("tool_calls") or [])
        }
        assert surviving_called_tools.issubset(kept_names), (
            f"surviving tool calls missing from kept tools: {surviving_called_tools - kept_names}"
        )
