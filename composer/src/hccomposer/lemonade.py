"""Lemonade Server (lemonade-sdk/lemonade, Apache-2.0) discovery adapter.

Lemonade Server is an OpenAI-compatible local inference server for AMD
Ryzen AI silicon. Its Python-server generations (including v8.x) listen on
127.0.0.1:8000 and expose the API only below ``/api/v1``; the current
``lemond`` server listens on 127.0.0.1:13305 and registers routes below both
``/v1`` and ``/api/v1``. The adapter therefore understands both layouts and
never uses the port alone as identity.

The management surfaces the composer uses are:

- ``GET .../models`` — OpenAI-compatible model entries stamp
  ``owned_by: "lemonade"``.
- ``GET .../health`` — server status plus, in current versions, ``version``.
- ``GET .../system-info`` — the hardware inventory. Legacy replies key devices
  as ``cpu``/``amd_igpu``/``amd_dgpu``/``npu``; current replies use
  ``cpu``/``amd_gpu``/``amd_npu`` and may add a ``recipes`` support matrix.

Discovery-only: the adapter reports the GPU/NPU capability metadata the
endpoint declares about its silicon. It never claims managed decode — that
needs offered/accepted counters plus lossless verify parity under receipts/
(ENGINE-MATRIX.md claim law), and a recipe/features flag is an advertisement,
not telemetry. Every probe fails open: a 404, a keyed endpoint or an older
build never raises out of discovery.
"""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

GetJson = Callable[[str, float], Mapping[str, Any]]

PROBE_TIMEOUT_S = 2.0
# 13305 is the current lemond default; 8000 is the Python-server/v8 default.
DEFAULT_PORT = 13305
LEGACY_PORT = 8000
WATCHED_PORTS = (LEGACY_PORT, DEFAULT_PORT)
HEALTH_PATH = "health"
SYSTEM_INFO_PATH = "system-info"

# Device types normalized by this adapter. "hybrid" is NPU+iGPU execution of
# one model, so it counts under both sides below — a metadata fold, never a
# performance claim.
GPU_DEVICE_TYPES = ("gpu", "igpu", "dgpu", "hybrid")
NPU_DEVICE_TYPES = ("npu", "hybrid")

_HEALTH_KEYS = ("version", "checkpoint_loaded", "model_loaded", "all_models_loaded", "max_models")
_HOST_KEYS = ("OS Version", "Processor", "Physical Memory")
_DEVICE_KEYS = ("cpu", "amd_igpu", "amd_dgpu", "amd_gpu", "npu", "amd_npu")


def _default_get_json(url: str, timeout_s: float) -> Mapping[str, Any]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read())
    except http.client.HTTPException as error:
        # A cut or non-HTTP reply raises http.client exceptions, which are not
        # OSError family members; discovery must still fail open.
        raise OSError(f"the reply from {url} failed: {error!r}") from error
    if not isinstance(body, Mapping):
        raise ValueError(f"{url} returned non-object JSON")
    return body


def api_roots(base: str) -> tuple[str, ...]:
    """Versioned OpenAI/Lemonade API roots for a server base URL.

    A base already pointing at Lemonade's legacy ``/api`` prefix probes only
    that layout. A host root probes the current bare ``/v1`` layout first and
    then the legacy ``/api/v1`` layout. Both are real upstream layouts; the
    order is a probe order, not an identity claim.
    """
    root = base.rstrip("/").removesuffix("/v1")
    if root.endswith("/api"):
        return (f"{root}/v1",)
    return (f"{root}/v1", f"{root}/api/v1")


def api_urls(base: str, path: str) -> tuple[str, ...]:
    """Candidate URLs for one unversioned Lemonade surface name."""
    return tuple(f"{root}/{path.lstrip('/')}" for root in api_roots(base))


def is_lemonade_models_reply(reply: Any) -> bool:
    """True when a models reply contains Lemonade's ``owned_by`` stamp."""
    if not isinstance(reply, Mapping) or not isinstance(reply.get("data"), list):
        return False
    return any(
        isinstance(entry, Mapping)
        and isinstance(entry.get("owned_by"), str)
        and entry["owned_by"].strip().lower() == "lemonade"
        for entry in reply["data"]
    )


def is_lemonade_health_reply(reply: Any) -> bool:
    """True when ``GET .../health`` carries Lemonade's status/model schema."""
    if not isinstance(reply, Mapping):
        return False
    status = reply.get("status")
    if not isinstance(status, str) or status.strip().lower() != "ok":
        return False
    return any(key in reply for key in _HEALTH_KEYS)


def is_lemonade_system_info_reply(reply: Any) -> bool:
    """True when ``GET .../system-info`` carries Lemonade's host inventory.

    The schema is much stronger than a bare ``status: ok``: host fields plus a
    devices object keyed by cpu and at least one AMD GPU/NPU inventory key.
    CPU-only or error entries still have those keys upstream, so a machine
    without usable acceleration remains detectable without inventing a device.
    """
    if not isinstance(reply, Mapping):
        return False
    if not any(isinstance(reply.get(key), str) for key in _HOST_KEYS):
        return False
    devices = reply.get("devices")
    if not isinstance(devices, Mapping) or not isinstance(devices.get("cpu"), Mapping):
        return False
    return any(key in devices for key in _DEVICE_KEYS[1:])


@dataclass(frozen=True)
class LemonadeDevice:
    """One normalized device from Lemonade's system-info inventory.

    ``type`` is cpu, gpu, igpu, dgpu, npu or hybrid. ``metadata`` preserves
    the endpoint's remaining declared fields verbatim (driver_version,
    memory/vram, family, inference_engines and similar version-dependent
    metadata) instead of renaming them into fields Lemonade did not answer.
    """

    id: str
    type: str
    name: str
    available: bool | None
    metadata: Mapping[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "name": self.name,
            "available": self.available,
            "metadata": dict(self.metadata),
        }


def _device(device_id: str, device_type: str, entry: Any) -> LemonadeDevice | None:
    """Parse one inventory entry; error-only absence markers are dropped."""
    if not isinstance(entry, Mapping):
        return None
    raw_name = entry.get("name")
    raw_available = entry.get("available")
    # Upstream uses {"available": false, "error": "No AMD ... found"} when a
    # device class is absent. That is an absence marker, not inventory.
    if raw_available is not True and not raw_name:
        return None
    available = raw_available if isinstance(raw_available, bool) else None
    metadata = {
        str(key): value
        for key, value in entry.items()
        if key not in ("name", "available")
    }
    return LemonadeDevice(
        id=device_id,
        type=device_type,
        name=str(raw_name) if raw_name is not None else "",
        available=available,
        metadata=metadata,
    )


def _inventory_devices(devices: Mapping[str, Any]) -> tuple[LemonadeDevice, ...]:
    """Normalize legacy and current Lemonade device-inventory shapes."""
    parsed: list[LemonadeDevice] = []
    device_types = (
        ("cpu", "cpu"),
        ("amd_igpu", "igpu"),
        ("amd_dgpu", "dgpu"),
        ("amd_gpu", "gpu"),
        ("npu", "npu"),
        ("amd_npu", "npu"),
    )
    for key, device_type in device_types:
        value = devices.get(key)
        entries = value if isinstance(value, list) else (value,)
        present = 0
        for entry in entries:
            device_id = key if present == 0 else f"{key}:{present}"
            device = _device(device_id, device_type, entry)
            if device is not None:
                parsed.append(device)
                present += 1
    return tuple(parsed)


@dataclass(frozen=True)
class LemonadeCapabilities:
    """Probed discovery metadata of a Lemonade Server endpoint.

    ``gpu``/``npu`` fold the inventory by normalized device type. These are
    the endpoint's declared capability metadata — measured performance and
    managed-decode claims need a bench or a receipt, never this probe.
    ``supported_features`` carries an explicit upstream feature map when one
    is present, otherwise the current server generation's ``recipes`` support
    matrix.
    """

    probed: bool
    version: str | None = None
    devices: tuple[LemonadeDevice, ...] = ()
    supported_features: Mapping[str, Any] | None = None
    api_root: str | None = None

    @property
    def gpu_devices(self) -> tuple[LemonadeDevice, ...]:
        return tuple(d for d in self.devices if d.type in GPU_DEVICE_TYPES)

    @property
    def npu_devices(self) -> tuple[LemonadeDevice, ...]:
        return tuple(d for d in self.devices if d.type in NPU_DEVICE_TYPES)

    def as_dict(self) -> dict[str, Any]:
        gpus = [d.as_dict() for d in self.gpu_devices]
        npus = [d.as_dict() for d in self.npu_devices]
        return {
            "probed": self.probed,
            "version": self.version,
            "api_root": self.api_root,
            "devices": [d.as_dict() for d in self.devices],
            "supported_features": dict(self.supported_features or {}),
            "gpu": {"present": bool(gpus), "devices": gpus},
            "npu": {"present": bool(npus), "devices": npus},
        }


@dataclass(frozen=True)
class LemonadeDelegationPolicy:
    """Router decisions for a discovered Lemonade endpoint.

    Discovery-only until a managed-decode receipt exists (claim law,
    ENGINE-MATRIX.md): speculation stays with the composer's own drafter
    and is never handed to a proxy-shaped endpoint."""

    delegate_speculation: bool
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "delegate_speculation": self.delegate_speculation,
            "reasons": list(self.reasons),
        }


def delegation_policy(caps: LemonadeCapabilities) -> LemonadeDelegationPolicy:
    """Lemonade is discovery/catalog only: no managed-decode receipt
    exists, so the composer keeps speculation in-house regardless of what
    supported_features advertises — a features flag is an advertisement,
    not offered/accepted telemetry."""
    return LemonadeDelegationPolicy(
        delegate_speculation=False,
        reasons=(
            "lemonade discovery/catalog only — no managed-decode receipt under "
            "receipts/, so speculation stays with the composer's own drafter; "
            "supported_features is an advertisement, not offered/accepted telemetry",
        ),
    )


def _get_surface(
    base: str,
    path: str,
    *,
    get_json: GetJson,
    timeout_s: float,
) -> tuple[Mapping[str, Any] | None, str | None]:
    """Fetch one surface across Lemonade's bare-/v1 and legacy-/api layouts."""
    for api_root in api_roots(base):
        url = f"{api_root}/{path}"
        try:
            reply = get_json(url, timeout_s)
        except (OSError, ValueError, urllib.error.URLError):
            continue
        if isinstance(reply, Mapping):
            return reply, api_root
    return None, None


def probe_capabilities(
    base: str,
    *,
    get_json: GetJson = _default_get_json,
    timeout_s: float = PROBE_TIMEOUT_S,
) -> LemonadeCapabilities:
    """Best-effort health + system-info probe of a Lemonade endpoint.

    Both surfaces are optional and fail open: a 404, a keyed endpoint or a
    garbled payload leaves the matching field empty instead of raising.
    ``probed`` is True only when at least one surface matched its schema.
    """
    probed = False
    version: str | None = None
    api_root: str | None = None

    health, health_root = _get_surface(
        base, HEALTH_PATH, get_json=get_json, timeout_s=timeout_s
    )
    if is_lemonade_health_reply(health):
        probed = True
        api_root = health_root
        raw_version = health.get("version") if isinstance(health, Mapping) else None
        if isinstance(raw_version, str) and raw_version.strip():
            version = raw_version.strip()

    devices: tuple[LemonadeDevice, ...] = ()
    features: dict[str, Any] | None = None
    system_info, system_root = _get_surface(
        base, SYSTEM_INFO_PATH, get_json=get_json, timeout_s=timeout_s
    )
    if is_lemonade_system_info_reply(system_info):
        probed = True
        api_root = system_root or api_root
        raw_devices = system_info.get("devices") if isinstance(system_info, Mapping) else None
        if isinstance(raw_devices, Mapping):
            devices = _inventory_devices(raw_devices)
        raw_features = None
        if isinstance(system_info, Mapping):
            raw_features = system_info.get("supported_features")
            if not isinstance(raw_features, Mapping):
                raw_features = system_info.get("recipes")
        if isinstance(raw_features, Mapping):
            features = dict(raw_features)

    return LemonadeCapabilities(
        probed=probed,
        version=version,
        devices=devices,
        supported_features=features,
        api_root=api_root,
    )
