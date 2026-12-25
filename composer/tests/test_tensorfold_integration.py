"""TensorFold v1.4.7+ awareness, capability probing, and zero-conflict delegation tests."""

from __future__ import annotations

import json
import threading
import time
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from hccomposer import discovery, recommend, tensorfold
from hccomposer.hardware import Accelerator, HostInventory
from hccomposer.parity import ParityLedger
from hccomposer.planner import EngineCost, LinkCost, Single, SpecFabric
from hccomposer.router import AUTO, Endpoint, Router
from hccomposer.splice_server import Splice


def _now() -> datetime:
    return datetime(2026, 12, 20, tzinfo=UTC)


def _host() -> HostInventory:
    return HostInventory(
        hostname="tf-test",
        os="darwin",
        os_release="26.6",
        machine="arm64",
        cpu_model="Apple M5 Max",
        cpu_count=16,
        ram_bytes=128 << 30,
        accelerators=(
            Accelerator(
                kind="gpu",
                vendor="apple",
                name="Apple M5 Max",
                driver="metal",
                unified_memory=True,
                sources=("sysctl",),
            ),
        ),
        notes=(),
        probed_at="2026-12-20T00:00:00+00:00",
    )


def _mock_tensorfold_server(
    *,
    models_reply: dict[str, Any] | None = None,
    health: dict[str, Any] | None = None,
    status: dict[str, Any] | None = None,
    myelin: dict[str, Any] | None = None,
    metrics_text: str | None = None,
):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/v1/models" and models_reply is not None:
                body = json.dumps(models_reply).encode()
                ctype = "application/json"
            elif self.path == "/health" and health is not None:
                body = json.dumps(health).encode()
                ctype = "application/json"
            elif self.path == "/v1/status" and status is not None:
                body = json.dumps(status).encode()
                ctype = "application/json"
            elif self.path == "/v1/myelin/status" and myelin is not None:
                body = json.dumps(myelin).encode()
                ctype = "application/json"
            elif self.path == "/metrics" and metrics_text is not None:
                body = metrics_text.encode()
                ctype = "text/plain; version=0.0.4"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{srv.server_address[1]}"
    finally:
        srv.shutdown()
        srv.server_close()


@pytest.fixture
def tensorfold_full():
    metrics = "\n".join(
        [
            "tensorfold:lanes 8",
            "tensorfold:prefix_cache_queries_total 1200",
            "tensorfold:prefix_cache_hits_total 1080",
            "tensorfold:mtp_drafted_total 480",
            "tensorfold:mtp_accepted_total 384",
            "tensorfold:decode_rounds_total 120",
        ]
    )
    yield from _mock_tensorfold_server(
        models_reply={
            "object": "list",
            "data": [
                {
                    "id": "mistral-5-nemochonk",
                    "context_length": 131072,
                    "owned_by": "tensorfold",
                }
            ],
        },
        health={
            "status": "ok",
            "model": "mistral-5-nemochonk",
            "format": "LBF11",
            "max_batch_size": 8,
            "warming": False,
            "backend": "metal",
            "device": "Apple M5 Max",
            "version": "1.4.7",
            "exact": True,
            "drafter": "dflash2",
        },
        status={
            "autotune": {"enabled": True, "stage": "settled"},
            "roofline": {"decode_bw_pct": 84.2},
            "spec_arbiter": {"enabled": True, "active_strategy": "dflash2"},
            "tier_residency": {"active_bytes": 16106127360},
        },
        myelin={
            "enabled": True,
            "mode": "myelin-day0",
            "day0": True,
            "kernels_hot_swapped": 6,
        },
        metrics_text=metrics,
    )


@pytest.fixture
def tensorfold_keyed_minimal():
    yield from _mock_tensorfold_server(
        models_reply={
            "object": "list",
            "data": [{"id": "qwen3-32b", "owned_by": "tensorfold"}],
        },
        health={"status": "ok"},
    )


@pytest.fixture
def tensorfold_by_myelin_only():
    yield from _mock_tensorfold_server(
        models_reply={"object": "list", "data": [{"id": "qwen3.8-27b"}]},
        myelin={
            "enabled": False,
            "mode": "baseline",
            "message": "Start tensorfold serve with --myelin to enable the live TensorFold Myelin runtime.",
        },
    )


def test_detect_and_probe_full_tensorfold_v147(tensorfold_full):
    eng = discovery.probe_endpoint(tensorfold_full, clock=time.perf_counter, now=_now)
    assert eng.healthy is True
    assert eng.family == "tensorfold"
    assert eng.models == ("mistral-5-nemochonk",)
    assert eng.capabilities is not None

    caps = eng.capabilities
    assert caps["version"] == "1.4.7"
    assert caps["backend"] == "metal"
    assert caps["device"] == "Apple M5 Max"
    assert caps["format"] == "LBF11"
    assert caps["exact"] is True
    assert caps["lbf11"] is True
    assert caps["myelin"] is True
    assert caps["myelin_day0"] is True
    assert caps["native_speculation"] is True
    assert set(caps["spec_mechanisms"]) >= {"mtp", "dflash2", "spec_arbiter"}
    assert caps["prefix_caching"] is True
    assert caps["auto_serve_tuner"] is True
    assert caps["max_batch_size"] == 8

    deleg = caps["delegation"]
    assert deleg["delegate_speculation"] is True
    assert deleg["preserve_prefix_cache"] is True
    assert deleg["respect_auto_tuner"] is True
    assert any("double-speculation" in r for r in deleg["reasons"])


def test_detect_tensorfold_keyed_degrades_cleanly(tensorfold_keyed_minimal):
    eng = discovery.probe_endpoint(tensorfold_keyed_minimal, clock=time.perf_counter, now=_now)
    assert eng.healthy is True
    assert eng.family == "tensorfold"
    assert eng.capabilities is not None
    assert eng.capabilities["myelin"] is False
    assert eng.capabilities["native_speculation"] is False
    assert eng.capabilities["delegation"]["delegate_speculation"] is False


def test_detect_tensorfold_via_myelin_endpoint_when_owned_by_missing(tensorfold_by_myelin_only):
    eng = discovery.probe_endpoint(tensorfold_by_myelin_only, clock=time.perf_counter, now=_now)
    assert eng.healthy is True
    assert eng.family == "tensorfold"
    assert eng.capabilities is not None
    assert eng.capabilities["myelin"] is False
    assert eng.capabilities["myelin_mode"] == "baseline"


def test_topology_store_roundtrips_tensorfold_capabilities(tmp_path: Path, tensorfold_full):
    snap = discovery.discover(
        endpoints=(tensorfold_full,),
        clock=time.perf_counter,
        nonce=lambda: "n",
        now=_now,
        host=_host(),
    )
    store = discovery.TopologyStore(tmp_path / "topology.json")
    store.save(snap)
    loaded = store.load()
    assert len(loaded.engines) == 1
    eng = loaded.engines[0]
    assert eng.family == "tensorfold"
    assert eng.capabilities is not None
    assert eng.capabilities["myelin"] is True
    assert eng.capabilities["lbf11"] is True
    assert eng.capabilities["delegation"]["delegate_speculation"] is True


def test_router_delegates_speculation_to_tensorfold_without_double_speculating(tmp_path: Path):
    draft_cost = EngineCost("draft", prefill_s=(0.01, 1e-5, 0.0), decode_s=(0.004, 0.0), basis="measured")
    tf_cost = EngineCost("tf", prefill_s=(0.02, 2e-5, 0.0), decode_s=(0.025, 0.0), basis="measured")

    single_tf = Single(tf_cost)
    spec_tf = SpecFabric(
        draft_cost, tf_cost, LinkCost("loopback", rtt_s=0.0001, Bps=1e10),
        acceptance=0.85, scoring="batched", max_draft=4,
    )

    tf_caps = {
        **tensorfold.TensorFoldCapabilities(
            version="1.4.7",
            backend="metal",
            format="LBF11",
            myelin=True,
            lbf11=True,
            native_speculation=True,
            spec_mechanisms=("dflash2", "spec_arbiter"),
            prefix_caching=True,
            auto_serve_tuner=True,
        ).as_dict(),
        "delegation": tensorfold.delegation_policy(
            tensorfold.TensorFoldCapabilities(
                myelin=True,
                lbf11=True,
                native_speculation=True,
                spec_mechanisms=("dflash2", "spec_arbiter"),
                prefix_caching=True,
                auto_serve_tuner=True,
            )
        ).as_dict(),
    }

    ledger = ParityLedger(tmp_path / "ledger.jsonl")
    ledger.active_fingerprints = lambda: {"fp-tf"}  # type: ignore[method-assign]
    router = Router(
        modes=[(single_tf, None), (spec_tf, "fp-tf")],
        endpoints={
            "draft": Endpoint("http://127.0.0.1:18081", "draft-0.8b", family="llamacpp"),
            "tf": Endpoint(
                "http://127.0.0.1:8080",
                "mistral-5-nemochonk",
                family="tensorfold",
                capabilities=tf_caps,
            ),
        },
        ledger=ledger,
        specfabric_executor=True,
    )

    decision = router.decide(prompt_tokens=128, max_tokens=64, model=AUTO, healthy={"draft", "tf"})
    assert decision.mode == "single:tf"
    assert any(spec_tf.label in u and "double-speculation" in u for u in decision.unavailable)

    # Verify Splice.status() surfaces TensorFold family, capabilities, and gated reason.
    splice = Splice(router)
    splice._healthy = lambda: {"draft", "tf"}  # type: ignore[method-assign]
    st = splice.status()
    assert st["engines"]["tf"]["family"] == "tensorfold"
    assert st["engines"]["tf"]["capabilities"]["lbf11"] is True
    assert st["engines"]["tf"]["capabilities"]["delegation"]["delegate_speculation"] is True
    spec_mode_status = next(m for m in st["modes"] if m["mode"] == spec_tf.label)
    assert spec_mode_status["runnable"] is False
    assert "double-speculation" in spec_mode_status["reason"]


def test_router_allows_specfabric_when_tensorfold_native_speculation_is_off(tmp_path: Path):
    draft_cost = EngineCost("draft", prefill_s=(0.01, 1e-5, 0.0), decode_s=(0.004, 0.0), basis="measured")
    tf_cost = EngineCost("tf", prefill_s=(0.02, 2e-5, 0.0), decode_s=(0.030, 0.0), basis="measured")

    single_tf = Single(tf_cost)
    spec_tf = SpecFabric(
        draft_cost, tf_cost, LinkCost("loopback", rtt_s=0.0001, Bps=1e10),
        acceptance=0.85, scoring="batched", max_draft=4,
    )

    plain_caps = tensorfold.TensorFoldCapabilities(
        version="1.4.7",
        backend="cuda",
        native_speculation=False,
    ).as_dict()

    ledger = ParityLedger(tmp_path / "ledger.jsonl")
    ledger.active_fingerprints = lambda: {"fp-tf"}  # type: ignore[method-assign]
    router = Router(
        modes=[(single_tf, None), (spec_tf, "fp-tf")],
        endpoints={
            "draft": Endpoint("http://127.0.0.1:18081", "draft-0.8b", family="llamacpp"),
            "tf": Endpoint(
                "http://127.0.0.1:8080",
                "qwen3-32b",
                family="tensorfold",
                capabilities=plain_caps,
            ),
        },
        ledger=ledger,
        specfabric_executor=True,
    )

    decision = router.decide(prompt_tokens=128, max_tokens=64, model=AUTO, healthy={"draft", "tf"})
    assert decision.mode == spec_tf.label
    assert decision.gated == ()


def test_catalog_lists_tensorfold_v147():
    info = recommend.ENGINE_CATALOG["tensorfold"]
    assert info.license == "Apache-2.0"
    assert info.upstream == "ashhart/TensorFold"
    assert "--myelin" in info.note and "LBF11" in info.note and "spec_arbiter" in info.note


def test_probe_reports_dfly_mechanism_for_hy4_flash():
    """A TensorFold serving an hy4_flash pack with DFly2 speculation advertises
    dfly counters — the probe must surface it like mtp/dflash2."""
    pages = {
        "/health": {"status": "ok", "model": "hy4.1-flash-dfly2",
                    "version": "1.4.7", "exact": True, "drafter": "dfly"},
        "/v1/status": {"spec_arbiter": {"enabled": True, "active_strategy": "dfly"}},
        "/v1/myelin/status": {"enabled": False, "mode": "baseline"},
    }
    metrics = ("tensorfold:dfly_drafted_total 480\n"
               "tensorfold:dfly_accepted_total 384\n")

    def get_json(url, timeout_s):
        for path, body in pages.items():
            if url.endswith(path):
                return body
        raise OSError("404")

    caps = tensorfold.probe_capabilities(
        "http://127.0.0.1:18000/v1",
        get_json=get_json,
        get_text=lambda url, t: metrics,
    )
    mechs = set(caps.spec_mechanisms)
    assert {"dfly", "spec_arbiter"} <= mechs


def test_from_dict_refuses_a_scalar_spec_mechanisms():
    """A serialized capabilities block whose spec_mechanisms is a bare string
    used to iterate into ("d", "f", "l", ...) — a non-empty tuple that read
    as live native speculation, so the router delegated a SpecFabric route
    the engine never advertised. The field is refused, not fabricated."""
    for bad in ("mtp", "dflash2", {"arbiter": True}, 7):
        with pytest.raises(ValueError, match="spec_mechanisms"):
            tensorfold.TensorFoldCapabilities.from_dict({"spec_mechanisms": bad})


def test_from_dict_keeps_list_and_empty_semantics():
    caps = tensorfold.TensorFoldCapabilities(
        version="1.4.7", spec_mechanisms=("mtp", "dflash2"))
    back = tensorfold.TensorFoldCapabilities.from_dict(caps.as_dict())
    assert back == caps
    assert tensorfold.TensorFoldCapabilities.from_dict(
        {"spec_mechanisms": []}).spec_mechanisms == ()
    assert tensorfold.TensorFoldCapabilities.from_dict({}).spec_mechanisms == ()


def test_delegation_from_mapping_refuses_corrupt_caps_instead_of_delegating():
    """The router consults this at SpecFabric gate time: a malformed block
    must surface as a named refusal, not a fabricated delegation."""
    with pytest.raises(ValueError, match="spec_mechanisms"):
        tensorfold.delegation_from_mapping({"spec_mechanisms": "mtp"})
    # A well-formed block still delegates on real advertised mechanisms.
    deleg = tensorfold.delegation_from_mapping({"spec_mechanisms": ["mtp"]})
    assert deleg is not None and deleg.delegate_speculation is True
