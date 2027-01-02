"""Lemonade Server discovery + capability-metadata probes (G64).

Fixtures follow the pinned upstream spec (lemonade-sdk/lemonade @
de870365, docs/api/lemonade.md): /v1/system-info carries devices.amd_gpu
(gfx family, pci_bus_id, ROCr uuid, hip_index), devices.amd_npu (family
XDNA2 on Ryzen AI), and per-recipe backends whose vulkan/rocm entries
carry the per-host support state. Nothing here talks to the real fleet.
"""

import json
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from hccomposer import discovery, lemonade

NOW = datetime(2027, 1, 2, tzinfo=UTC)

RX9070 = {
    "available": True,
    "family": "gfx1201",
    "integrated": False,
    "name": "AMD Radeon RX 9070 (gfx1201)",
    "pci_bus_id": "0001:18:00.0",
    "uuid": "GPU-3f9d01c2af2b4a5e",
    "hip_index": 0,
    "virtual_mem_gb": 61.8,
    "vram_gb": 15.9,
}
RX7600 = {
    "available": True,
    "family": "gfx1100",
    "integrated": False,
    "name": "AMD Radeon RX 7600 (gfx1100)",
    "pci_bus_id": "0002:05:00.0",
    "uuid": "GPU-7a11c4d90e8b4f2a",
    "hip_index": 0,
    "virtual_mem_gb": 31.4,
    "vram_gb": 7.9,
}
STRIX_HALO_NPU = {
    "available": True,
    "family": "XDNA2",
    "name": "AMD RYZEN AI MAX+ 395 w/ Radeon 8060S",
    "power_mode": "DEFAULT",
    "tops_max_int": 58,
    "utilization": 0.0,
}
NO_NPU = {
    "available": False,
    "name": "",
    "error": "No AMD NPU found",
}

RECIPES = {
    "llamacpp": {
        "default_backend": "vulkan",
        "backends": {
            "vulkan": {"state": "installed", "devices": [{"device": "amd_gpu", "families": []}],
                       "version": "b6313", "tier": "core"},
            "rocm": {"state": "installable", "devices": [{"device": "amd_gpu", "families": ["gfx120X"]}],
                     "message": "ROCm runtime not installed", "tier": "core"},
            "cpu": {"state": "unsupported", "message": "Unsupported device", "tier": "guest"},
        },
    },
    "flm": {"backends": {"flm": {"state": "installed", "devices": [{"device": "amd_npu", "families": []}],
                                  "version": "1.8.0", "tier": "core"}}},
}

SYSTEM_INFO = {
    "OS Version": "Linux-7.1.12 (Omarchy)",
    "Processor": "AMD Radeon RX 9070 host",
    "model_storage": {"path": "~/.cache/huggingface/hub", "free_bytes": 1},
    "devices": {
        "cpu": {"available": True, "cores": 12, "threads": 24, "family": "x86_64",
                "name": "Apple M2 Max (Linux)"},
        "amd_gpu": [RX9070],
        "nvidia_gpu": [{"available": False, "error": "No NVIDIA discrete GPU found", "name": ""}],
        "amd_npu": NO_NPU,
    },
    "recipes": RECIPES,
    "cloud": {"providers": []},
    "unavailable_recipes": [],
    "no_fetch_executables": False,
}
STRIX_SYSTEM_INFO = dict(SYSTEM_INFO)
STRIX_SYSTEM_INFO["devices"] = dict(SYSTEM_INFO["devices"], amd_npu=STRIX_HALO_NPU)

HEALTH = {
    "status": "ok",
    "version": "2026.52.0-arch",
    "model_loaded": None,
    "all_models_loaded": [],
    "websocket_port": 9000,
}
STATS = {
    "cpu_percent": 3.5,
    "memory_gb": 96.0,
    "gpu_percent": 0.0,
    "vram_gb": 15.9,
    "primary_gpu_id": "amd:0001:18:00.0",
    "gpus": [{"id": "amd:0001:18:00.0", "vendor": "amd", "name": "AMD Radeon RX 9070",
              "memory_type": "dedicated", "gpu_percent": 0.0,
              "memory_total_gb": 15.9, "memory_used_gb": 0.4}],
    "npu_percent": None,
}
LEGACY_INFO = {"status": "ok", "endpoints": ["/api/v1/health", "/api/v1/models"]}
MODELS_REPLY = {"data": [{"id": "Qwen4-14B-GGUF", "owned_by": "lemonade"}]}


def _handler(replies: dict[str, Any], status_codes: dict[str, int] | None = None):
    status_codes = status_codes or {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            code = status_codes.get(self.path)
            if code is not None:
                self.send_error(code)
                return
            reply = replies.get(self.path)
            if reply is None:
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

    return Handler


def _server(replies: dict[str, Any], status_codes: dict[str, int] | None = None):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _handler(replies, status_codes))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def lemonade_server():
    yield from _server({
        "/v1/models": MODELS_REPLY,
        "/v1/health": HEALTH,
        "/v1/system-info": SYSTEM_INFO,
        "/v1/system-stats": STATS,
        "/api/v1/info": LEGACY_INFO,
    })


@pytest.fixture
def strix_server():
    yield from _server({
        "/v1/models": {"data": [{"id": "Llama-4-1B-Hybrid"}]},
        "/v1/health": dict(HEALTH, model_loaded="Llama-4-1B-Hybrid"),
        "/v1/system-info": STRIX_SYSTEM_INFO,
        "/v1/system-stats": dict(STATS, npu_percent=12.5,
                                 primary_gpu_id="amd:0000:c5:00.0"),
    })


@pytest.fixture
def legacy_server():
    yield from _server({
        "/v1/models": {"data": [{"id": "Llama-3.2-1B-Instruct-Hybrid"}]},
        "/api/v1/info": LEGACY_INFO,
        "/api/v1/health": {"status": "ok"},
    })


# ---------------------------------------------------------------- schema ----

def test_the_system_info_device_schema_names_lemonade():
    assert lemonade.is_lemonade_system_info(SYSTEM_INFO)
    assert lemonade.is_lemonade_system_info(STRIX_SYSTEM_INFO)


def test_a_llamacpp_props_reply_is_not_a_lemonade_system_info():
    assert not lemonade.is_lemonade_system_info({"default_generation_settings": {}})
    assert not lemonade.is_lemonade_system_info({"devices": {"cpu": {}}})


def test_health_needs_more_than_a_bare_status_ok():
    assert lemonade.is_lemonade_health(HEALTH)
    assert not lemonade.is_lemonade_health({"status": "ok"})
    # yasakani's /health shape (loaded/version/model/…, no all_models_loaded)
    assert not lemonade.is_lemonade_health(
        {"loaded": True, "version": "1.0", "model": "m", "draft_accept_rate": 0.7})


def test_legacy_api_v1_info_is_recognized():
    assert lemonade.is_lemonade_legacy_info(LEGACY_INFO)
    assert not lemonade.is_lemonade_legacy_info({"status": "ok"})


def test_owned_by_stamp_names_lemonade():
    assert lemonade.is_lemonade_models_reply(MODELS_REPLY)
    assert not lemonade.is_lemonade_models_reply({"data": [{"id": "m"}]})


def test_the_watched_port_is_lemonades_own():
    assert discovery.ENGINE_PORTS["lemonade"] == (lemonade.DEFAULT_PORT,)
    assert lemonade.DEFAULT_PORT == 13305


# ------------------------------------------------------------- detection ----

def test_detect_flavor_names_modern_and_legacy_and_leaves_others_alone(lemonade_server, legacy_server):
    assert lemonade.detect_flavor(lemonade_server) == "modern"
    assert lemonade.detect_flavor(legacy_server) == "legacy"
    assert lemonade.detect_flavor("http://127.0.0.1:1") is None


def test_discovery_families_the_endpoint_lemonade(lemonade_server):
    engine = discovery.probe_endpoint(lemonade_server, clock=lambda: 0.0, now=lambda: NOW)
    assert engine.family == "lemonade" and engine.healthy
    assert engine.models == ("Qwen4-14B-GGUF",)


def test_discovery_families_the_legacy_endpoint_lemonade(legacy_server):
    engine = discovery.probe_endpoint(legacy_server, clock=lambda: 0.0, now=lambda: NOW)
    assert engine.family == "lemonade" and engine.healthy


def test_the_props_server_stays_llamacpp():
    """Lemonade's llama.cpp-compat surface must not swallow a real llama.cpp:
    a /props server that answers nothing Lemonade-specific keeps its family."""
    server = next(_server({
        "/v1/models": {"data": [{"id": "m"}]},
        "/props": {"default_generation_settings": {"n_predict": 128}},
    }))
    engine = discovery.probe_endpoint(server, clock=lambda: 0.0, now=lambda: NOW)
    assert engine.family == "llamacpp" and engine.capabilities is None


# ------------------------------------------------------- capability probe ----

def test_gpus_report_the_radeon_capability_metadata(lemonade_server):
    caps = lemonade.probe_capabilities(lemonade_server)
    assert caps.gpus[0]["family"] == "gfx1201"
    assert caps.gpus[0]["pci_bus_id"] == "0001:18:00.0"
    assert caps.gpus[0]["uuid"] == "GPU-3f9d01c2af2b4a5e"
    assert caps.gpus[0]["hip_index"] == 0
    assert caps.radeon_targets() == ("gfx1201",)


def test_the_npu_entry_reports_xdna2_or_its_honest_absence(strix_server, lemonade_server):
    caps = lemonade.probe_capabilities(strix_server)
    assert caps.npu_family() == "XDNA2"
    assert caps.npu["tops_max_int"] == 58
    other = lemonade.probe_capabilities(lemonade_server)
    assert other.npu_family() is None
    assert other.npu["available"] is False and other.npu["error"] == "No AMD NPU found"


def test_radeon_backends_carry_the_per_host_vulkan_and_rocm_states(lemonade_server):
    caps = lemonade.probe_capabilities(lemonade_server)
    backends = caps.radeon_backends()
    assert backends["llamacpp:vulkan"]["state"] == "installed"
    assert backends["llamacpp:rocm"]["state"] == "installable"
    # cpu is not Radeon metadata and flm's npu backend is not a Radeon backend
    assert "llamacpp:cpu" not in backends and "flm:flm" not in backends


def test_health_models_and_stats_land_in_the_capabilities(strix_server):
    caps = lemonade.probe_capabilities(strix_server)
    assert caps.status == "ok" and caps.version == "2026.52.0-arch"
    assert caps.model_loaded == "Llama-4-1B-Hybrid"
    assert caps.stats["primary_gpu_id"] == "amd:0000:c5:00.0"
    assert caps.stats["npu_percent"] == 12.5
    assert caps.stats["gpus"][0]["memory_type"] == "dedicated"


def test_every_failed_probe_is_reported_never_raised():
    server = next(_server({}, status_codes={"/v1/health": 500, "/v1/system-info": 401,
                                            "/v1/system-stats": 404}))
    caps = lemonade.probe_capabilities(server)
    assert caps.gpus == () and caps.npu["available"] is False
    assert len(caps.errors) == 3
    assert all(path in error for error in caps.errors
               for path in [error.split(":", 1)[0]])


def test_discovery_attaches_the_capabilities_dict(lemonade_server):
    engine = discovery.probe_endpoint(lemonade_server, clock=lambda: 0.0, now=lambda: NOW)
    caps = engine.capabilities
    assert caps is not None and caps["flavor"] == "modern"
    assert caps["gpu"]["amd_gpus"][0]["family"] == "gfx1201"
    assert caps["gpu"]["radeon_backends"]["llamacpp:vulkan"]["state"] == "installed"
    assert caps["npu"]["available"] is False


# ---------------------------------------------------------------- receipt ----

def _receipt(lemonade_server, fetch_payload):
    return lemonade.verify_endpoint(
        lemonade_server, host_label="rx9070-test", get=lemonade._default_get_json,
        now=lambda: NOW, fetch_payload=fetch_payload, models_reply=MODELS_REPLY,
    )


def test_the_receipt_pins_what_the_server_actually_said(lemonade_server):
    fetch = lambda base, path, api_key=None, timeout_s=5.0: json.dumps(  # noqa: E731
        {"/v1/health": HEALTH, "/v1/system-info": SYSTEM_INFO,
         "/v1/system-stats": STATS}[path])
    receipt = _receipt(lemonade_server, fetch)
    assert receipt["kind"] == "lemonade-capability-metadata"
    assert receipt["goal"] == "G64"
    assert receipt["discovery"]["family"] == "lemonade"
    assert receipt["discovery"]["confirmed"] and receipt["healthy"]
    import hashlib
    pin = receipt["payload_sha256"]["/v1/system-info"]
    assert pin["sha256"] == hashlib.sha256(
        json.dumps(SYSTEM_INFO).encode()).hexdigest()
    assert receipt["capabilities"]["npu"].get("family") is None


def test_a_dead_endpoint_receipts_the_failure_without_raising():
    server = next(_server({}, status_codes={
        "/v1/health": 500, "/v1/system-info": 500, "/v1/system-stats": 500}))
    receipt = lemonade.verify_endpoint(
        server, host_label="dead", now=lambda: NOW,
        fetch_payload=lambda base, path, api_key=None, timeout_s=5.0: (_ for _ in ()).throw(
            OSError("refused")))
    assert not receipt["healthy"]
    assert receipt["discovery"]["confirmed"] is False
    assert len(receipt["probe"]["errors"]) == 3


def test_a_fresh_backend_with_no_weights_still_reports_its_capabilities():
    """An empty model catalog is not an empty capability set: a freshly
    installed Lemonade backend (no weights pulled) keeps its family and
    reports the GPU/NPU metadata discovery exists to surface."""
    server = next(_server({
        "/v1/models": {"data": []},
        "/v1/health": HEALTH,
        "/v1/system-info": SYSTEM_INFO,
        "/v1/system-stats": STATS,
    }))
    engine = discovery.probe_endpoint(server, clock=lambda: 0.0, now=lambda: NOW)
    assert engine.family == "lemonade"
    assert not engine.healthy and engine.models == ()
    assert engine.error == "/v1/models lists no models"
    caps = engine.capabilities
    assert caps is not None
    assert caps["health"]["status"] == "ok"
    assert caps["gpu"]["amd_gpus"][0]["family"] == "gfx1201"
    assert caps["gpu"]["radeon_backends"]["llamacpp:vulkan"]["state"] == "installed"
