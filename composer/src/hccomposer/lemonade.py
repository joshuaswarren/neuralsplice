"""Lemonade Server (lemonaide-ai/lemonade, Apache-2.0) discovery adapter.

Lemonade Server is an OpenAI-compatible local inference server for AMD
Ryzen AI silicon: it serves LLMs through ONNX Runtime GenAI on the NPU
and the iGPU/dGPU, optionally as one hybrid execution across NPU+iGPU,
with `lemonade-server serve` listening on 127.0.0.1:8000 by default — a
port it shares with vLLM, so per-URL identity comes from what the
endpoint answers, never the port.

Its management API adds two GET surfaces the composer uses:

- ``GET /api/v1/info`` answers ``{"version": ..., "llm_config": ...,
  "stable_diffusion_config": ...}`` — the identity fingerprint.
- ``GET /api/v1/hw`` answers the hardware inventory:
  ``{"devices": [{"id", "type", "hardware_ids", "recommended_usage"}],
  "supported_features": {...}}`` where device ``type`` is one of CPU,
  iGPU, dGPU, NPU, Hybrid.

Discovery-only: the adapter reports the GPU/NPU capability metadata the
endpoint declares about its silicon. It never claims managed decode —
that needs offered/accepted counters plus lossless verify parity under
receipts/ (ENGINE-MATRIX.md claim law), and a `supported_features` flag
is an advertisement, not telemetry. Every probe fails open: a 404, a
keyed endpoint or an older build never raises out of discovery.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

GetJson = Callable[[str, float], Mapping[str, Any]]

PROBE_TIMEOUT_S = 2.0
DEFAULT_PORT = 8000
INFO_PATH = "/api/v1/info"
HW_PATH = "/api/v1/hw"

# /api/v1/hw device `type` values, normalized lowercase. "hybrid" is
# NPU+iGPU execution of one model, so it counts under both sides below —
# a metadata fold, never a performance claim.
GPU_DEVICE_TYPES = ("igpu", "dgpu", "hybrid")
NPU_DEVICE_TYPES = ("npu", "hybrid")


def _default_get_json(url: str, timeout_s: float) -> Mapping[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read())
    if not isinstance(body, Mapping):
        raise ValueError(f"{url} returned non-object JSON")
    return body


def is_lemonade_info_reply(reply: Any) -> bool:
    """True when a ``GET /api/v1/info`` reply carries Lemonade's schema.

    The fingerprint is a non-empty ``version`` string plus one of the
    config blocks (``llm_config`` or ``stable_diffusion_config``). A bare
    ``{"version": ...}`` is not enough — several engines answer a /info
    surface, so a generic shape must not classify as lemonade."""
    if not isinstance(reply, Mapping):
        return False
    version = reply.get("version")
    if not isinstance(version, str) or not version.strip():
        return False
    return (
        isinstance(reply.get("llm_config"), Mapping)
        or isinstance(reply.get("stable_diffusion_config"), Mapping)
    )


def is_lemonade_hw_reply(reply: Any) -> bool:
    """True when a ``GET /api/v1/hw`` reply carries the inventory schema.

    At least one device entry, every entry typed — an empty ``devices``
    list is a shape, not a fingerprint."""
    if not isinstance(reply, Mapping):
        return False
    devices = reply.get("devices")
    if not isinstance(devices, list) or not devices:
        return False
    return all(
        isinstance(entry, Mapping)
        and isinstance(entry.get("type"), str)
        and entry["type"].strip()
        for entry in devices
    )


@dataclass(frozen=True)
class LemonadeDevice:
    """One /api/v1/hw inventory entry: the GPU/NPU/CPU metadata Lemonade
    answers about its silicon. `type` is the normalized lowercase token
    (cpu, igpu, dgpu, npu, hybrid); the other fields are verbatim."""

    id: str
    type: str
    hardware_ids: str
    recommended_usage: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "hardware_ids": self.hardware_ids,
            "recommended_usage": self.recommended_usage,
        }


def _device(entry: Any) -> LemonadeDevice | None:
    """Parse one devices[] entry; untyped entries are dropped, not guessed."""
    if not isinstance(entry, Mapping):
        return None
    dtype = entry.get("type")
    if not isinstance(dtype, str) or not dtype.strip():
        return None
    did = entry.get("id")
    hwids = entry.get("hardware_ids")
    usage = entry.get("recommended_usage")
    return LemonadeDevice(
        id=str(did) if did is not None else "",
        type=dtype.strip().lower(),
        hardware_ids=str(hwids) if hwids is not None else "",
        recommended_usage=str(usage) if usage is not None else "",
    )


@dataclass(frozen=True)
class LemonadeCapabilities:
    """Probed discovery metadata of a Lemonade Server endpoint.

    `gpu`/`npu` fold the inventory by device type (`hybrid` counts under
    both, see GPU_DEVICE_TYPES). These are the endpoint's declared
    capability metadata — measured performance and managed-decode claims
    need a bench or a receipt, never this probe."""

    probed: bool
    version: str | None = None
    devices: tuple[LemonadeDevice, ...] = ()
    supported_features: Mapping[str, Any] | None = None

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


def probe_capabilities(
    base: str,
    *,
    get_json: GetJson = _default_get_json,
    timeout_s: float = PROBE_TIMEOUT_S,
) -> LemonadeCapabilities:
    """Best-effort /api/v1/info + /api/v1/hw probe of a Lemonade endpoint.

    Both surfaces are optional and fail open: a 404, a keyed endpoint or
    a garbled payload leaves the matching field empty instead of raising.
    `probed` is True only when at least one surface matched its schema."""
    root = base.rstrip("/")
    probed = False
    version: str | None = None
    try:
        info = get_json(f"{root}{INFO_PATH}", timeout_s)
        if is_lemonade_info_reply(info):
            probed = True
            raw = info.get("version")
            if isinstance(raw, str) and raw.strip():
                version = raw.strip()
    except (OSError, ValueError, urllib.error.URLError):
        pass
    devices: list[LemonadeDevice] = []
    features: dict[str, Any] | None = None
    try:
        hw = get_json(f"{root}{HW_PATH}", timeout_s)
        if isinstance(hw, Mapping):
            raw_devices = hw.get("devices")
            entries = raw_devices if isinstance(raw_devices, list) else ()
            devices = [d for d in (_device(entry) for entry in entries) if d]
            raw_features = hw.get("supported_features")
            if isinstance(raw_features, Mapping):
                features = dict(raw_features)
            if devices:
                probed = True
    except (OSError, ValueError, urllib.error.URLError):
        pass
    return LemonadeCapabilities(
        probed=probed,
        version=version,
        devices=tuple(devices),
        supported_features=features,
    )
