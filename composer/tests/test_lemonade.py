"""Lemonade Server adapter: mock-endpoint discovery and GPU/NPU metadata.

Every test runs against a local ThreadingHTTPServer that answers the
Lemonade management surfaces (/v1/models, /api/v1/info, /api/v1/hw) with
static payloads — no real NPU, GPU or Lemonade install is involved.
"""

import json
import threading
import urllib.error
import urllib.request
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from hccomposer import discovery, lemonade


def NOW() -> datetime:
    return datetime(2026, 12, 30, tzinfo=UTC)


# Payloads shaped like lemonaide-ai/lemonade's answers (docs/api-server.md,
# router/hardware.py): version + config blocks on /api/v1/info, typed
# CPU/iGPU/dGPU/NPU devices on /api/v1/hw.
INFO = {
    "version": "8.1.2",
    "llm_config": {"main_gpu": "hybrid", "default_context_length": 4096},
    "stable_diffusion_config": {},
}
HW = {
    "devices": [
        {"id": "0", "type": "CPU", "hardware_ids": "AuthenticAMD family 25 model 116",
         "recommended_usage": "llm"},
        {"id": "1", "type": "iGPU", "hardware_ids": "VEN_1002, DEV_1506",
         "recommended_usage": "llm"},
        {"id": "2", "type": "NPU", "hardware_ids": "MSFT\\GenericAdapter\\NOHYPV",
         "recommended_usage": "llm"},
    ],
    "supported_features": {"hybrid": True, "prompt_lookup": False, "mcts": False},
}
MODELS = ("Llama-3.2-1B-Instruct-Hybrid",)


@pytest.fixture
def mock_lemonade():
    """A mock Lemonade Server: OpenAI /v1/models plus the management API."""
    yield from _lemonade_server()


def _lemonade_server(*, info: Any = INFO, hw: Any = HW,
                     models: tuple[str, ...] = MODELS):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            reply: Any = None
            if self.path == "/v1/models":
                reply = {"data": [{"id": m, "owned_by": "lemonade"} for m in models]}
            elif self.path == lemonade.INFO_PATH and info is not None:
                reply = info
            elif self.path == lemonade.HW_PATH and hw is not None:
                reply = hw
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


def _probe(url: str):
    import time
    return discovery.probe_endpoint(url, clock=time.perf_counter, now=NOW)


def test_detect_family_lemonade(mock_lemonade):
    """The /api/v1/info schema (version + llm_config) is the fingerprint;
    :8000 is only where it usually listens — the mock runs on an ephemeral
    port and must still classify as lemonade."""
    engine = _probe(mock_lemonade)
    assert engine.family == "lemonade"
    assert engine.healthy and engine.models == MODELS
    assert engine.error is None


def test_capabilities_report_gpu_and_npu_metadata(mock_lemonade):
    """The discovery probe attaches the declared GPU/NPU capability metadata:
    device type, hardware_ids and recommended_usage per device, plus the
    gpu/npu folds and supported_features."""
    engine = _probe(mock_lemonade)
    caps = engine.capabilities
    assert caps is not None and caps["probed"] is True
    assert caps["version"] == "8.1.2"

    gpu = caps["gpu"]
    assert gpu["present"] is True
    assert [d["type"] for d in gpu["devices"]] == ["igpu"]
    assert gpu["devices"][0]["hardware_ids"] == "VEN_1002, DEV_1506"
    assert gpu["devices"][0]["recommended_usage"] == "llm"

    npu = caps["npu"]
    assert npu["present"] is True
    assert [d["type"] for d in npu["devices"]] == ["npu"]
    assert npu["devices"][0]["id"] == "2"
    assert npu["devices"][0]["hardware_ids"] == "MSFT\\GenericAdapter\\NOHYPV"

    assert len(caps["devices"]) == 3
    assert caps["supported_features"] == {"hybrid": True, "prompt_lookup": False,
                                          "mcts": False}


def test_hybrid_device_counts_under_gpu_and_npu():
    """Lemonade's 'Hybrid' device is NPU+iGPU execution of one model, so the
    metadata fold reports it under both sides."""
    caps = lemonade.LemonadeCapabilities(
        probed=True,
        devices=(lemonade.LemonadeDevice("0", "hybrid", "VEN_1002", "llm"),),
    ).as_dict()
    assert caps["gpu"]["present"] and caps["npu"]["present"]
    assert caps["gpu"]["devices"] == caps["npu"]["devices"]


def test_delegation_keeps_speculation_with_the_composer(mock_lemonade):
    """Claim law: a supported_features flag is an advertisement, not
    offered/accepted telemetry — no managed-decode receipt means no
    delegation and no draft_verify claim in the capability report."""
    engine = _probe(mock_lemonade)
    caps = engine.capabilities
    assert caps["delegation"]["delegate_speculation"] is False
    assert caps["delegation"]["reasons"]
    assert "draft_verify" not in caps
    assert lemonade.delegation_policy(
        lemonade.LemonadeCapabilities(probed=False)
    ).delegate_speculation is False


def test_port_watched():
    """The bus watches Lemonade's default :8000 (shared with vllm); identity
    is decided per URL, never by the port."""
    assert discovery.ENGINE_PORTS["lemonade"] == (lemonade.DEFAULT_PORT,)
    assert discovery.ENGINE_PORTS["lemonade"] == (8000,)
    assert "http://127.0.0.1:8000" in discovery.default_endpoint_urls()


def test_info_fingerprint_rejects_generic_shapes():
    assert lemonade.is_lemonade_info_reply(INFO) is True
    # A bare version, config blocks without a version, empty/garbage replies
    # and non-mappings are not fingerprints.
    assert lemonade.is_lemonade_info_reply({"version": "1.0"}) is False
    assert lemonade.is_lemonade_info_reply({"llm_config": {}}) is False
    assert lemonade.is_lemonade_info_reply({"version": "", "llm_config": {}}) is False
    assert lemonade.is_lemonade_info_reply({"version": "  ", "llm_config": {}}) is False
    assert lemonade.is_lemonade_info_reply({}) is False
    assert lemonade.is_lemonade_info_reply(None) is False
    assert lemonade.is_lemonade_info_reply(["version"]) is False


def test_hw_fingerprint_rejects_untyped_or_empty_devices():
    assert lemonade.is_lemonade_hw_reply(HW) is True
    assert lemonade.is_lemonade_hw_reply({"devices": []}) is False
    assert lemonade.is_lemonade_hw_reply({"devices": [{"id": "1"}]}) is False
    assert lemonade.is_lemonade_hw_reply({"devices": ["gpu"]}) is False
    assert lemonade.is_lemonade_hw_reply({"supported_features": {}}) is False
    assert lemonade.is_lemonade_hw_reply(None) is False


def test_probe_capabilities_fail_open_on_missing_or_garbled_surfaces():
    """A Lemonade that answers only one surface, or garbage on /api/v1/hw,
    still yields capabilities — discovery never raises out of the probe."""
    base = "http://127.0.0.1:1"  # nothing listens here
    caps = lemonade.probe_capabilities(base, timeout_s=0.2)
    assert caps.probed is False and caps.devices == () and caps.version is None

    def garbled_hw(url: str, timeout_s: float):
        if url.endswith(lemonade.HW_PATH):
            raise ValueError("not JSON")
        return INFO

    caps = lemonade.probe_capabilities("http://mock", get_json=garbled_hw)
    assert caps.probed is True and caps.version == "8.1.2" and caps.devices == ()

    def info_only(url: str, timeout_s: float):
        if url.endswith(lemonade.INFO_PATH):
            return INFO
        raise urllib.error.URLError("404")

    caps = lemonade.probe_capabilities("http://mock", get_json=info_only)
    assert caps.probed is True and caps.version == "8.1.2" and caps.devices == ()

    def hw_only(url: str, timeout_s: float):
        if url.endswith(lemonade.HW_PATH):
            return HW
        raise urllib.error.URLError("404")

    caps = lemonade.probe_capabilities("http://mock", get_json=hw_only)
    assert caps.probed is True and caps.version is None
    assert caps.gpu_devices and caps.npu_devices


def test_untyped_device_entries_are_dropped_not_guessed():
    hw = {"devices": [{"id": "1"}, {"id": "2", "type": "NPU",
                                  "hardware_ids": "x", "recommended_usage": "llm"}]}
    caps = lemonade.probe_capabilities("http://mock", get_json=lambda url, t: hw)
    assert [d.type for d in caps.devices] == ["npu"]
    assert caps.probed is True


def test_detect_family_stays_off_plain_openai_surfaces():
    """A vLLM-shaped endpoint without /api/v1/* must not classify as lemonade
    even though Lemonade shares the :8000 default port."""
    def plain_openai(url: str, timeout_s: float):
        if url.endswith("/v1/models"):
            return {"data": [{"id": "m"}]}
        raise urllib.error.URLError("404")

    base = "http://127.0.0.1:8000"
    models_reply = plain_openai(f"{base}/v1/models", 2.0)
    family = discovery.detect_family(
        base, models_reply, get=plain_openai, timeout_s=2.0)
    assert family == "openai"
