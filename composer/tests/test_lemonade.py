"""Lemonade Server adapter: mock-endpoint discovery and GPU/NPU metadata.

Every test runs against a local ThreadingHTTPServer that answers the real
Lemonade surfaces (models, health and system-info) with static payloads — no
real NPU, GPU or Lemonade install is involved. Both upstream layouts are
covered: legacy /api/v1 (:8000 Python server) and current bare /v1 (also
registered by current lemond).
"""

import contextlib
import copy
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


# Payloads shaped like lemonade-sdk/lemonade v8.x (docs/server/server_spec.md
# and lemonade/tools/server/serve.py). The legacy server exposes these only
# below /api/v1.
HEALTH_LEGACY = {
    "status": "ok",
    "checkpoint_loaded": "amd/Llama-3.2-1B-Instruct-awq-g128-int4-asym-fp16-onnx-hybrid",
    "model_loaded": "Llama-3.2-1B-Instruct-Hybrid",
}
SYSTEM_INFO_LEGACY = {
    "OS Version": "Windows-10-10.0.26100-SP0",
    "Processor": "AMD Ryzen AI 9 HX 375 w/ Radeon 890M",
    "Physical Memory": "32.0 GB",
    "devices": {
        "cpu": {
            "name": "AMD Ryzen AI 9 HX 375 w/ Radeon 890M",
            "cores": 12,
            "threads": 24,
            "available": True,
        },
        "amd_igpu": {
            "name": "AMD Radeon(TM) 890M Graphics",
            "driver_version": "32.0.12010.10001",
            "available": True,
        },
        "amd_dgpu": [{"available": False, "error": "No AMD discrete GPU found"}],
        "npu": {
            "name": "AMD NPU",
            "driver_version": "32.0.203.257",
            "power_mode": "Default",
            "available": True,
        },
    },
}

# Current lemond health/system-info shape: version in health, amd_gpu list and
# amd_npu object in system-info, plus a recipes support matrix.
HEALTH_CURRENT = {
    "status": "ok",
    "version": "2026.52.0",
    "model_loaded": "Llama-3.2-1B-Instruct-Hybrid",
    "all_models_loaded": ["Llama-3.2-1B-Instruct-Hybrid"],
}
SYSTEM_INFO_CURRENT = {
    "OS Version": "Windows-10-10.0.26100-SP0",
    "Processor": "AMD Ryzen AI 9 HX 375 w/ Radeon 890M",
    "Physical Memory": "32.0 GB",
    "devices": {
        "cpu": {"name": "AMD Ryzen AI 9 HX 375", "cores": 12, "threads": 24, "available": True},
        "amd_gpu": [{
            "name": "AMD Radeon(TM) 890M Graphics",
            "vram_gb": 0.5,
            "family": "gfx1150",
            "available": True,
        }],
        "amd_npu": {
            "name": "AMD Ryzen AI NPU",
            "family": "XDNA2",
            "power_mode": "Default",
            "available": True,
        },
    },
    "recipes": {
        "oga": {
            "default_backend": "hybrid",
            "backends": {"hybrid": {"devices": ["amd_npu", "amd_gpu"], "state": "installed"}},
        }
    },
}
MODELS = ("Llama-3.2-1B-Instruct-Hybrid",)


@pytest.fixture
def mock_lemonade():
    """A mock legacy Lemonade Server: OpenAI models plus management API."""
    with _lemonade_server() as url:
        yield url


@contextlib.contextmanager
def _lemonade_server(*, health: Any = HEALTH_LEGACY, system_info: Any = SYSTEM_INFO_LEGACY,
                     models: tuple[str, ...] = MODELS, api_prefix: str = "/api/v1"):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            reply: Any = None
            if self.path == f"{api_prefix}/models":
                reply = {"object": "list", "data": [
                    {"id": m, "object": "model", "owned_by": "lemonade"} for m in models
                ]}
            elif self.path == f"{api_prefix}/health" and health is not None:
                reply = health
            elif self.path == f"{api_prefix}/system-info" and system_info is not None:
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
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def _probe(url: str):
    import time
    return discovery.probe_endpoint(url, clock=time.perf_counter, now=NOW)


def test_detect_family_legacy_lemonade_and_canonical_api_base(mock_lemonade):
    """Legacy v8-style Lemonade answers models only below /api/v1. Discovery
    falls back to that real prefix and stores /api as the OpenAI base so later
    completion requests use the same prefix."""
    engine = _probe(mock_lemonade)
    assert engine.family == "lemonade"
    assert engine.healthy and engine.models == MODELS
    assert engine.error is None
    assert engine.url == f"{mock_lemonade}/api"
    assert engine.capabilities["api_root"] == f"{mock_lemonade}/api/v1"


def test_detect_family_current_bare_v1_layout():
    """Current lemond also registers bare /v1; no legacy fallback or URL
    canonicalization is needed there."""
    with _lemonade_server(api_prefix="/v1", health=HEALTH_CURRENT,
                          system_info=SYSTEM_INFO_CURRENT) as url:
        engine = _probe(url)
    assert engine.family == "lemonade"
    assert engine.healthy and engine.models == MODELS
    assert engine.url == url
    assert engine.capabilities["version"] == "2026.52.0"
    assert engine.capabilities["api_root"] == f"{url}/v1"


def test_capabilities_report_legacy_gpu_and_npu_metadata(mock_lemonade):
    """The discovery probe attaches declared device metadata without inventing
    hardware_ids/recommended_usage fields Lemonade does not answer."""
    engine = _probe(mock_lemonade)
    caps = engine.capabilities
    assert caps is not None and caps["probed"] is True
    assert caps["version"] is None

    gpu = caps["gpu"]
    assert gpu["present"] is True
    assert [d["type"] for d in gpu["devices"]] == ["igpu"]
    assert gpu["devices"][0]["name"] == "AMD Radeon(TM) 890M Graphics"
    assert gpu["devices"][0]["available"] is True
    assert gpu["devices"][0]["metadata"]["driver_version"] == "32.0.12010.10001"

    npu = caps["npu"]
    assert npu["present"] is True
    assert [d["type"] for d in npu["devices"]] == ["npu"]
    assert npu["devices"][0]["name"] == "AMD NPU"
    assert npu["devices"][0]["metadata"]["driver_version"] == "32.0.203.257"
    assert npu["devices"][0]["metadata"]["power_mode"] == "Default"

    # cpu + igpu + npu; the error-only absent dGPU marker is not inventory.
    assert [d["type"] for d in caps["devices"]] == ["cpu", "igpu", "npu"]
    assert caps["supported_features"] == {}


def test_capabilities_report_current_gpu_npu_and_recipe_matrix():
    with _lemonade_server(api_prefix="/v1", health=HEALTH_CURRENT,
                          system_info=SYSTEM_INFO_CURRENT) as url:
        engine = _probe(url)
    caps = engine.capabilities
    assert caps["gpu"]["present"] is True
    assert [d["type"] for d in caps["gpu"]["devices"]] == ["gpu"]
    assert caps["gpu"]["devices"][0]["metadata"]["family"] == "gfx1150"
    assert caps["npu"]["present"] is True
    assert caps["npu"]["devices"][0]["metadata"]["family"] == "XDNA2"
    assert caps["supported_features"]["oga"]["backends"]["hybrid"]["devices"] == [
        "amd_npu", "amd_gpu"
    ]


def test_hybrid_device_counts_under_gpu_and_npu():
    """Hybrid execution is NPU+iGPU execution of one model, so a hybrid entry
    would fold under both sides (a metadata fold, not a performance claim)."""
    caps = lemonade.LemonadeCapabilities(
        probed=True,
        devices=(lemonade.LemonadeDevice("0", "hybrid", "Hybrid execution", True, {}),),
    ).as_dict()
    assert caps["gpu"]["present"] and caps["npu"]["present"]
    assert caps["gpu"]["devices"] == caps["npu"]["devices"]


def test_delegation_keeps_speculation_with_the_composer(mock_lemonade):
    """Claim law: a recipe/features flag is an advertisement, not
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


def test_legacy_and_current_ports_watched():
    """The bus watches v8's :8000 and current lemond's :13305; identity is
    decided per URL, never by the port."""
    assert lemonade.WATCHED_PORTS == (8000, 13305)
    assert discovery.ENGINE_PORTS["lemonade"] == lemonade.WATCHED_PORTS
    urls = discovery.default_endpoint_urls()
    assert "http://127.0.0.1:8000" in urls
    assert "http://127.0.0.1:13305" in urls


def test_fingerprints_reject_generic_shapes():
    assert lemonade.is_lemonade_models_reply(
        {"data": [{"id": "m", "owned_by": "lemonade"}]}
    ) is True
    assert lemonade.is_lemonade_models_reply({"data": [{"id": "m"}]}) is False
    assert lemonade.is_lemonade_models_reply({"data": []}) is False
    assert lemonade.is_lemonade_models_reply(None) is False

    assert lemonade.is_lemonade_health_reply(HEALTH_LEGACY) is True
    assert lemonade.is_lemonade_health_reply({"status": "ok"}) is False
    assert lemonade.is_lemonade_health_reply({"status": "error", "model_loaded": None}) is False

    assert lemonade.is_lemonade_system_info_reply(SYSTEM_INFO_LEGACY) is True
    assert lemonade.is_lemonade_system_info_reply({"devices": {}}) is False
    assert lemonade.is_lemonade_system_info_reply({"devices": {"cpu": {}}}) is False
    assert lemonade.is_lemonade_system_info_reply(None) is False


def test_probe_capabilities_fail_open_on_missing_or_garbled_surfaces():
    """A Lemonade that answers only one surface, or garbage on system-info,
    still yields capabilities — discovery never raises out of the probe."""
    base = "http://127.0.0.1:1"  # nothing listens here
    caps = lemonade.probe_capabilities(base, timeout_s=0.2)
    assert caps.probed is False and caps.devices == () and caps.version is None

    def garbled_system_info(url: str, timeout_s: float):
        if url.endswith("/system-info"):
            raise ValueError("not JSON")
        if url.endswith("/health"):
            return HEALTH_LEGACY
        raise urllib.error.URLError("404")

    caps = lemonade.probe_capabilities("http://mock", get_json=garbled_system_info)
    assert caps.probed is True and caps.devices == ()

    def health_only(url: str, timeout_s: float):
        if url.endswith("/health"):
            return HEALTH_CURRENT
        raise urllib.error.URLError("404")

    caps = lemonade.probe_capabilities("http://mock", get_json=health_only)
    assert caps.probed is True and caps.version == "2026.52.0" and caps.devices == ()

    def system_info_only(url: str, timeout_s: float):
        if url.endswith("/system-info"):
            return SYSTEM_INFO_LEGACY
        raise urllib.error.URLError("404")

    caps = lemonade.probe_capabilities("http://mock", get_json=system_info_only)
    assert caps.probed is True and caps.version is None
    assert caps.gpu_devices and caps.npu_devices
    assert caps.api_root == "http://mock/v1"


def test_error_only_device_entries_are_absence_markers_not_inventory():
    system_info = copy.deepcopy(SYSTEM_INFO_LEGACY)
    system_info["devices"]["amd_igpu"] = {"available": False, "error": "No AMD integrated GPU found"}
    system_info["devices"]["npu"] = {"available": False, "error": "No AMD NPU device found"}

    def surfaces(url: str, timeout_s: float):
        if url.endswith("/system-info"):
            return system_info
        raise urllib.error.URLError("404")

    caps = lemonade.probe_capabilities("http://mock", get_json=surfaces)
    assert caps.probed is True
    assert [d.type for d in caps.devices] == ["cpu"]
    assert not caps.gpu_devices and not caps.npu_devices


def test_explicit_legacy_openai_base_is_normalized(mock_lemonade):
    """An operator-supplied /api/v1 URL probes the same legacy endpoint and
    stores /api, the base OpenAICompletions can append /v1 back onto."""
    engine = _probe(f"{mock_lemonade}/api/v1")
    assert engine.healthy and engine.family == "lemonade"
    assert engine.url == f"{mock_lemonade}/api"


def test_detect_family_stays_off_plain_openai_surfaces():
    """A vLLM-shaped endpoint without Lemonade markers or system-info must not
    classify as lemonade even though legacy Lemonade shares the :8000 port."""
    def plain_openai(url: str, timeout_s: float):
        if url.endswith("/v1/models"):
            return {"data": [{"id": "m"}]}
        raise urllib.error.URLError("404")

    base = "http://127.0.0.1:8000"
    models_reply = plain_openai(f"{base}/v1/models", 2.0)
    family = discovery.detect_family(
        base, models_reply, get=plain_openai, timeout_s=2.0)
    assert family == "openai"
