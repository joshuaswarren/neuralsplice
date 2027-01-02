"""Lemonade Server (lemonade-sdk/lemonade, Apache-2.0) discovery and
live capability-metadata probes.

Lemonade is AMD's turnkey OpenAI-compatible server for Ryzen AI NPUs and
Radeon GPUs. The composer watches it the way it watches every other
engine family: a well-known loopback port plus per-URL identity from the
endpoint's own schema, never the port alone. The modern series (2026.5x)
listens on ``127.0.0.1:13305``; legacy builds answered ``/api/v1/*`` on
port 8000 beside vLLM/SGLang, so the shared probe decides.

The G64 capability surface this module verifies lives on three endpoints:

- ``GET /v1/health`` — liveness, ``version``, and the loaded models with
  the device each one runs on (``cpu``/``gpu``/``npu``, joined by ``|``).
- ``GET /v1/system-info`` — the capability metadata: ``devices.amd_gpu``
  (per-GPU ``family`` gfx target, ``pci_bus_id``, ROCr ``uuid``,
  ``hip_index``, VRAM), ``devices.amd_npu`` (``family`` such as
  ``XDNA2``, ``tops_max_int``, ``power_mode``) and the per-recipe
  ``backends`` map whose ``vulkan``/``rocm`` entries carry the per-host
  support ``state`` and the devices that back them.
- ``GET /v1/system-stats`` — live telemetry: ``primary_gpu_id``,
  ``npu_percent`` and the per-GPU utilization/memory table.

Every probe is optional and fails open: a 404, a keyed endpoint, or an
older build never raises out of discovery. The family fingerprint is the
``/v1/system-info`` device schema or the ``/v1/health`` status +
``all_models_loaded`` shape (legacy: ``/api/v1/info``), never the port.
A health answer alone is not unique — llama.cpp and friends also answer
``/health`` — so a guess that cannot be confirmed stays "openai".
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

GetJson = Callable[[str, float], Mapping[str, Any]]

FAMILY = "lemonade"
DEFAULT_PORT = 13305
LEGACY_PORT = 8000
MODELS_PATH = "/v1/models"
HEALTH_PATH = "/v1/health"
SYSTEM_INFO_PATH = "/v1/system-info"
SYSTEM_STATS_PATH = "/v1/system-stats"
LEGACY_INFO_PATH = "/api/v1/info"
LEGACY_HEALTH_PATH = "/api/v1/health"
PROBE_TIMEOUT_S = 2.0
# Backends whose per-host support state is Radeon capability metadata.
RADEON_BACKENDS = ("vulkan", "rocm", "hip", "ryzenai")

_ENGINE_MARKERS = ("lemonade",)


def _default_get_json(url: str, timeout_s: float) -> Mapping[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read())
    if not isinstance(body, Mapping):
        raise ValueError(f"{url} answered JSON that is not an object")
    return body


# ------------------------------------------------------------ detection ----


def _mapping_get(mapping: Mapping[str, Any], key: str) -> Any:
    target = key.casefold()
    for name, value in mapping.items():
        if str(name).casefold() == target:
            return value
    return None


def is_lemonade_system_info(reply: Any) -> bool:
    """True when a ``GET /v1/system-info`` reply carries Lemonade's device
    schema: a ``devices`` map holding ``amd_npu`` (always present, even
    when no NPU exists) plus a ``recipes`` support map. Nothing else on
    the engine bus answers this shape."""
    if not isinstance(reply, Mapping):
        return False
    devices = _mapping_get(reply, "devices")
    if not isinstance(devices, Mapping):
        return False
    if "amd_npu" not in {str(k).casefold() for k in devices}:
        return False
    return isinstance(_mapping_get(reply, "recipes"), Mapping)


def is_lemonade_health(reply: Any) -> bool:
    """True when a ``GET /v1/health`` reply carries Lemonade's schema:
    ``status: "ok"`` plus the ``all_models_loaded`` list. A bare
    ``status: ok`` alone is not enough — llama.cpp and Strata answer
    ``/health`` too."""
    if not isinstance(reply, Mapping):
        return False
    if str(_mapping_get(reply, "status") or "").lower() != "ok":
        return False
    return isinstance(_mapping_get(reply, "all_models_loaded"), list)


def is_lemonade_legacy_info(reply: Any) -> bool:
    """True when a legacy ``GET /api/v1/info`` reply carries Lemonade's
    shape (``status: ok`` plus an ``endpoints`` list)."""
    if not isinstance(reply, Mapping):
        return False
    if str(_mapping_get(reply, "status") or "").lower() != "ok":
        return False
    return isinstance(_mapping_get(reply, "endpoints"), list)


def is_lemonade_models_reply(models_reply: Any) -> bool:
    """True when ``/v1/models`` entries stamp ``owned_by``/``served_by``
    carrying a Lemonade marker."""
    data = _mapping_get(models_reply, "data") if isinstance(models_reply, Mapping) else None
    if not isinstance(data, list):
        return False
    for entry in data:
        if not isinstance(entry, Mapping):
            continue
        for key in ("owned_by", "served_by"):
            value = _mapping_get(entry, key)
            if value is not None and any(
                marker in str(value).casefold() for marker in _ENGINE_MARKERS
            ):
                return True
    return False


def detect_flavor(base: str, *, get_json: GetJson = _default_get_json,
                  timeout_s: float = PROBE_TIMEOUT_S) -> str | None:
    """Confirm a URL is Lemonade and name its API flavor, or return None.

    ``modern`` — the 2026.5x surface (``/v1/*``, default port 13305),
    confirmed by the ``/v1/system-info`` device schema or the ``/v1/health``
    status+``all_models_loaded`` schema. ``legacy`` — the pre-13305
    ``/api/v1/*`` surface, confirmed by ``/api/v1/info``. (The ``owned_by``
    stamp on ``/v1/models`` is a third marker; ``detect_family`` checks it
    separately from the models reply it already holds.) Only a schema match
    names the family; anything else stays None so the caller's generic
    OpenAI handling applies.
    """
    try:
        if is_lemonade_system_info(get_json(f"{base}{SYSTEM_INFO_PATH}", timeout_s)):
            return "modern"
    except (OSError, ValueError, urllib.error.URLError):
        pass
    try:
        if is_lemonade_health(get_json(f"{base}{HEALTH_PATH}", timeout_s)):
            return "modern"
    except (OSError, ValueError, urllib.error.URLError):
        pass
    try:
        if is_lemonade_legacy_info(get_json(f"{base}{LEGACY_INFO_PATH}", timeout_s)):
            return "legacy"
    except (OSError, ValueError, urllib.error.URLError):
        pass
    return None


# ------------------------------------------------- capability metadata ----


def _gpu_entry(raw: Any) -> dict[str, Any] | None:
    """One normalized ``devices.amd_gpu`` entry: gfx family, PCI bus id,
    ROCr uuid, HIP index, memory. Absent fields stay absent."""
    if not isinstance(raw, Mapping):
        return None
    entry: dict[str, Any] = {
        "available": bool(_mapping_get(raw, "available")),
    }
    for key in ("name", "family", "pci_bus_id", "uuid", "hip_index"):
        value = _mapping_get(raw, key)
        if value is not None:
            entry[key] = value
    for key in ("vram_gb", "virtual_mem_gb"):
        value = _mapping_get(raw, key)
        if isinstance(value, (int, float)):
            entry[key] = float(value)
    integrated = _mapping_get(raw, "integrated")
    if isinstance(integrated, bool):
        entry["integrated"] = integrated
    error = _mapping_get(raw, "error")
    if error:
        entry["error"] = str(error)
    return entry


def _npu_entry(raw: Any) -> dict[str, Any]:
    """The normalized ``devices.amd_npu`` entry. Lemonade always reports
    the key; ``available`` is false with the reason when the host has no
    Ryzen AI XDNA silicon or the driver refuses to open it."""
    entry: dict[str, Any] = {"available": False}
    if isinstance(raw, Mapping):
        entry["available"] = bool(_mapping_get(raw, "available"))
        for key in ("name", "family", "power_mode", "tops_max_int", "utilization"):
            value = _mapping_get(raw, key)
            if value is not None:
                entry[key] = value
        error = _mapping_get(raw, "error")
        if error:
            entry["error"] = str(error)
    return entry


def _recipe_backends(recipes: Any) -> dict[str, Any]:
    """Per recipe, the per-host backend support map, trimmed to what a
    stage planner reads: ``state``, the devices on this system that back
    it, the installed ``version`` and Radeon-relevant runtime devices."""
    out: dict[str, Any] = {}
    if not isinstance(recipes, Mapping):
        return out
    for recipe, body in recipes.items():
        if not isinstance(body, Mapping):
            continue
        backends = _mapping_get(body, "backends")
        if not isinstance(backends, Mapping):
            continue
        trimmed: dict[str, Any] = {}
        for name, backend in backends.items():
            if not isinstance(backend, Mapping):
                continue
            row: dict[str, Any] = {
                "state": str(_mapping_get(backend, "state") or "unknown"),
            }
            devices = _mapping_get(backend, "devices")
            if isinstance(devices, list) and devices:
                row["devices"] = devices
            runtime = _mapping_get(backend, "runtime_devices")
            if isinstance(runtime, list) and runtime:
                row["runtime_devices"] = runtime
            version = _mapping_get(backend, "version")
            if version:
                row["version"] = str(version)
            tier = _mapping_get(backend, "tier")
            if tier:
                row["tier"] = str(tier)
            trimmed[str(name)] = row
        if trimmed:
            out[str(recipe)] = trimmed
    return out


def _loaded_models(health: Any) -> tuple[dict[str, Any], ...]:
    """Loaded models with the device each runs on, healthiest-last."""
    rows: list[dict[str, Any]] = []
    loaded = _mapping_get(health, "all_models_loaded") if isinstance(health, Mapping) else None
    if not isinstance(loaded, list):
        return ()
    for entry in loaded:
        if not isinstance(entry, Mapping):
            continue
        row: dict[str, Any] = {}
        for key in ("model_name", "checkpoint", "device", "recipe", "status",
                    "backend_url", "loaded", "backend_alive", "backend_health"):
            value = _mapping_get(entry, key)
            if value is not None:
                row[key] = value
        if row:
            rows.append(row)
    return tuple(rows)


def _stats_summary(stats: Any) -> dict[str, Any]:
    """Live telemetry: primary GPU id, NPU utilization, per-GPU rows."""
    if not isinstance(stats, Mapping):
        return {}
    summary: dict[str, Any] = {}
    primary = _mapping_get(stats, "primary_gpu_id")
    if primary:
        summary["primary_gpu_id"] = str(primary)
    npu_percent = _mapping_get(stats, "npu_percent")
    if isinstance(npu_percent, (int, float)):
        summary["npu_percent"] = float(npu_percent)
    gpus = _mapping_get(stats, "gpus")
    if isinstance(gpus, list) and gpus:
        rows = []
        for gpu in gpus:
            if not isinstance(gpu, Mapping):
                continue
            row = {}
            for key in ("id", "vendor", "name", "memory_type", "gpu_percent",
                        "memory_total_gb", "memory_used_gb"):
                value = _mapping_get(gpu, key)
                if value is not None:
                    row[key] = value
            if row:
                rows.append(row)
        summary["gpus"] = rows
    return summary


@dataclass(frozen=True)
class LemonadeCapabilities:
    """Probed capability metadata of one Lemonade Server endpoint."""

    url: str
    flavor: str
    # /v1/health identity + loaded models
    version: str | None = None
    status: str | None = None
    model_loaded: str | None = None
    loaded_models: tuple[dict[str, Any], ...] = ()
    # /v1/system-info host + devices
    os_version: str | None = None
    processor: str | None = None
    gpus: tuple[dict[str, Any], ...] = ()
    npu: dict[str, Any] = field(default_factory=dict)
    nvidia: tuple[dict[str, Any], ...] = ()
    recipe_backends: dict[str, Any] = field(default_factory=dict)
    # /v1/system-stats live telemetry
    stats: dict[str, Any] = field(default_factory=dict)
    errors: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "flavor": self.flavor,
            "health": {
                "status": self.status,
                "version": self.version,
                "model_loaded": self.model_loaded,
                "loaded_models": [dict(row) for row in self.loaded_models],
            },
            "system": {
                "os_version": self.os_version,
                "processor": self.processor,
            },
            "gpu": {
                "amd_gpus": [dict(gpu) for gpu in self.gpus],
                "nvidia": [dict(gpu) for gpu in self.nvidia],
                # Radeon capability metadata a stage planner reads: the
                # gfx families present and the per-host state of every
                # Vulkan/ROCm backend of every recipe.
                "radeon_targets": self.radeon_targets(),
                "radeon_backends": self.radeon_backends(),
            },
            "npu": dict(self.npu),
            "stats": dict(self.stats),
            "errors": list(self.errors),
        }

    def radeon_targets(self) -> tuple[str, ...]:
        """Distinct gfx family targets of the available AMD GPUs, in the
        order the server listed them (``gfx1201`` for an RX 9070,
        ``gfx1100`` for an RX 7600)."""
        seen: list[str] = []
        for gpu in self.gpus:
            family = gpu.get("family")
            if family and family not in seen:
                seen.append(family)
        return tuple(seen)

    def radeon_backends(self) -> dict[str, Any]:
        """Vulkan/ROCm/HIP/RyzenAI backend support rows across recipes."""
        out: dict[str, Any] = {}
        for recipe, backends in self.recipe_backends.items():
            for name, row in backends.items():
                if name.lower() not in RADEON_BACKENDS:
                    continue
                out[f"{recipe}:{name}"] = row
        return out

    def npu_family(self) -> str | None:
        """The NPU ISA family the server reports (``XDNA2`` on Ryzen AI /
        Strix Halo), or None when absent or unavailable."""
        if not self.npu.get("available"):
            return None
        family = self.npu.get("family")
        return str(family) if family else None


def probe_capabilities(
    base: str, *, get_json: GetJson = _default_get_json,
    timeout_s: float = PROBE_TIMEOUT_S,
) -> LemonadeCapabilities:
    """Read the three capability endpoints; everything fails open."""
    errors: list[str] = []
    health: Mapping[str, Any] | None = None
    sysinfo: Mapping[str, Any] | None = None
    stats: Mapping[str, Any] | None = None

    try:
        health = get_json(f"{base}{HEALTH_PATH}", timeout_s)
    except (OSError, ValueError, urllib.error.URLError) as error:
        errors.append(f"{HEALTH_PATH}: {type(error).__name__}: {error}")
    try:
        sysinfo = get_json(f"{base}{SYSTEM_INFO_PATH}", timeout_s)
    except (OSError, ValueError, urllib.error.URLError) as error:
        errors.append(f"{SYSTEM_INFO_PATH}: {type(error).__name__}: {error}")
    try:
        stats = get_json(f"{base}{SYSTEM_STATS_PATH}", timeout_s)
    except (OSError, ValueError, urllib.error.URLError) as error:
        errors.append(f"{SYSTEM_STATS_PATH}: {type(error).__name__}: {error}")

    flavor = "modern"
    if sysinfo is None or not is_lemonade_system_info(sysinfo):
        # A modern server answers system-info; its absence means the
        # flavor was confirmed by health/models only (or is legacy).
        flavor = "modern-health-only" if health is not None else "legacy"

    devices = _mapping_get(sysinfo, "devices") if sysinfo else None
    devices = devices if isinstance(devices, Mapping) else {}

    gpus_raw = _mapping_get(devices, "amd_gpu")
    gpus = tuple(
        entry for entry in (
            _gpu_entry(item) for item in (gpus_raw if isinstance(gpus_raw, list) else [])
        ) if entry is not None
    )
    nvidia_raw = _mapping_get(devices, "nvidia_gpu")
    nvidia = tuple(
        _gpu_entry(item) for item in (nvidia_raw if isinstance(nvidia_raw, list) else [])
        if _gpu_entry(item) is not None
    )
    npu = _npu_entry(_mapping_get(devices, "amd_npu"))

    status = str(_mapping_get(health, "status")) if health else None
    version = _mapping_get(health, "version") if health else None
    model_loaded = _mapping_get(health, "model_loaded") if health else None

    def _text(key: str) -> str | None:
        value = _mapping_get(sysinfo, key) if sysinfo else None
        return str(value) if value else None

    return LemonadeCapabilities(
        url=base,
        flavor=flavor,
        version=str(version) if version else None,
        status=status,
        model_loaded=str(model_loaded) if model_loaded else None,
        loaded_models=_loaded_models(health),
        os_version=_text("OS Version"),
        processor=_text("Processor"),
        gpus=gpus,
        npu=npu,
        nvidia=nvidia,
        recipe_backends=_recipe_backends(_mapping_get(sysinfo, "recipes") if sysinfo else None),
        stats=_stats_summary(stats),
        errors=tuple(errors),
    )


# ---------------------------------------------------------------- verify ----


def _fetch_payload(base: str, path: str, *, api_key: str | None,
                   timeout_s: float) -> str:
    """Raw payload text of one endpoint, for the receipt's hash pins."""
    req = urllib.request.Request(f"{base}{path}", method="GET")
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", "replace")


def verify_endpoint(
    url: str, *, host_label: str = "", api_key: str | None = None,
    get: GetJson = _default_get_json,
    timeout_s: float = 5.0,
    now: Callable[[], datetime] | None = None,
    fetch_payload: Callable[..., str] | None = None,
    models_reply: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Discover, health-check, and receipt one Lemonade endpoint.

    Returns a JSON-shaped verification record: the discovery markers, the
    health answer, the normalized capability metadata (GPU + NPU), and
    SHA-256 pins of the raw payloads so the receipt can be re-checked
    against what the server actually said. Never claims more than the
    endpoint answered; every failed probe is listed in ``probe.errors``.
    """
    clock = now or (lambda: datetime.now(UTC))
    base = url.rstrip("/")
    markers = detect_flavor(base, get_json=get, timeout_s=timeout_s)
    caps = probe_capabilities(base, get_json=get, timeout_s=timeout_s)

    payload_fetch = fetch_payload or _fetch_payload
    payload_pins: dict[str, Any] = {}
    for path in (HEALTH_PATH, SYSTEM_INFO_PATH, SYSTEM_STATS_PATH):
        try:
            text = payload_fetch(base, path, api_key=api_key, timeout_s=timeout_s)
        except (OSError, ValueError, urllib.error.URLError) as error:
            payload_pins[path] = {"error": f"{type(error).__name__}: {error}"}
            continue
        payload_pins[path] = {
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "bytes": len(text.encode("utf-8")),
        }

    healthy = caps.status == "ok"
    return {
        "kind": "lemonade-capability-metadata",
        "receipt_version": 1,
        "goal": "G64",
        "probed_at": clock().isoformat(),
        "url": base,
        "host_label": host_label,
        "discovery": {
            "family": FAMILY if markers else "openai",
            "flavor": markers,
            "confirmed": bool(markers),
            "markers": {
                "system_info_schema": markers is not None,
                "models_owned_by": (
                    models_reply is not None and is_lemonade_models_reply(models_reply)
                ),
            },
        },
        "healthy": healthy,
        "capabilities": caps.as_dict(),
        "payload_sha256": payload_pins,
        "probe": {
            "endpoints": [HEALTH_PATH, SYSTEM_INFO_PATH, SYSTEM_STATS_PATH],
            "errors": list(caps.errors),
            "timeout_s": timeout_s,
        },
    }


def main(argv: list[str] | None = None) -> int:
    """CLI: verify one endpoint and write the receipt JSON."""
    parser = argparse.ArgumentParser(
        prog="hccomposer.lemonade",
        description="Verify a Lemonade Server endpoint's GPU/NPU capability metadata",
    )
    parser.add_argument("--url", required=True, help="e.g. http://127.0.0.1:13305")
    parser.add_argument("--label", default="", help="host label for the receipt")
    parser.add_argument("--out", default="-", help="receipt path, or - for stdout")
    parser.add_argument("--api-key", default=os.environ.get("LEMONADE_API_KEY"),
                        help="bearer key when the server sets LEMONADE_API_KEY")
    parser.add_argument("--timeout", type=float, default=5.0)
    args = parser.parse_args(argv)
    receipt = verify_endpoint(args.url, host_label=args.label,
                              api_key=args.api_key, timeout_s=args.timeout)
    text = json.dumps(receipt, indent=2, sort_keys=False)
    if args.out == "-":
        print(text)
    else:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
        print(f"wrote {args.out}")
    return 0 if receipt["healthy"] else 1


if __name__ == "__main__":
    sys.exit(main())
