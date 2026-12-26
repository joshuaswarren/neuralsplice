"""Plan files: engine costs, links and modes, inline or read from `bench` and `probe-link` receipts."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

from hccomposer import apple_gpu, hardware
from hccomposer.parity import fingerprint
from hccomposer.planner import (
    EngineCost, LinkCost, Mode, ModelShape, Single, SpecFabric, UnifiedMemoryKV, XKVBridge, mode_label,
)

_ENGINE_KEYS = {
    "single": ("engine",), "specfabric": ("draft", "target"),
    "xkv": ("prefill", "decode"), "unified-kv": ("prefill", "decode"),
}


def identity_fingerprint(path: Path) -> str:
    return fingerprint(json.loads(path.read_text(encoding="utf-8")))


def _engine(name: str, spec: Mapping[str, Any]) -> EngineCost:
    p0, p1, p2 = spec["prefill_s"]
    d0, d1 = spec["decode_s"]
    basis = spec.get("basis", "given")
    return EngineCost(name, (p0, p1, p2), (d0, d1), basis, spec.get("kv_export_Bps"), spec.get("kv_import_Bps"))


def _entry(config_path: Path, entry: str | Mapping[str, Any], key: str) -> Mapping[str, Any]:
    """A plan entry is inline numbers or the path of a `bench` or `probe-link` receipt, relative to the plan."""
    if not isinstance(entry, str):
        return entry
    return json.loads((config_path.parent / entry).read_text(encoding="utf-8"))[key]


@dataclass
class LoadedPlan:
    modes: list[tuple[Mode, str | None]]
    blocked_engines: dict[str, str]
    blocked_modes: dict[str, str]
    apple_gpu: apple_gpu.AppleGpu | None


def has_apple_gpu_routes(config_path: Path) -> bool:
    """The native model-ID door cannot enforce a plan's Apple GPU admission."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return isinstance(config, dict) and "apple_gpu" in config


def load_plan(config_path: Path, *, local_engines: Collection[str] | None = None) -> LoadedPlan:
    """Load the modes eligible for this machine, before any split parity decision.

    `splice plan` has no endpoint map and describes local candidate hardware.
    The live router additionally supplies its loopback endpoints: local GPU
    facts are not evidence about a remote engine.
    """
    config = json.loads(config_path.read_text(encoding="utf-8"))
    requirements = config.get("apple_gpu", {})
    if not isinstance(requirements, dict):
        raise ValueError("apple_gpu must map engine names to their local GPU requirements")
    parsed = {}
    for name, spec in requirements.items():
        if name not in config["engines"]:
            raise ValueError(f"apple_gpu names unknown engine {name!r}")
        try:
            parsed[name] = apple_gpu.Requirement.parse(spec)
        except (TypeError, ValueError) as error:
            raise ValueError(f"apple_gpu.{name}: {error}") from error
    gpu = apple_gpu.classify(hardware.probe_host()) if parsed else None
    blocked_engines = {}
    if gpu is not None:
        for name, req in parsed.items():
            if local_engines is not None and name not in local_engines:
                blocked_engines[name] = "Apple GPU candidates require a loopback endpoint on this host"
            elif (reason := req.blocked(gpu)) is not None:
                blocked_engines[name] = reason
    engines = config["engines"]
    links = config.get("links", {})

    @cache
    def engine_cost(name: str) -> EngineCost:
        return _engine(name, _entry(config_path, engines[name], "engine"))

    @cache
    def link_cost(name: str) -> LinkCost:
        receipt = _entry(config_path, links[name], "link")
        return LinkCost(name, receipt["rtt_s"], receipt["Bps"])

    modes: list[tuple[Mode, str | None]] = []
    blocked_modes: dict[str, str] = {}
    for spec in config["modes"]:
        kind = spec["type"]
        if kind not in _ENGINE_KEYS:
            raise ValueError(f"unknown mode type {kind!r}")
        names = tuple(spec[key] for key in _ENGINE_KEYS[kind])
        for name in names:
            if name not in engines:
                raise KeyError(name)
        link_name = spec["link"] if kind in ("xkv", "specfabric") else None
        if kind in ("xkv", "specfabric") and link_name not in links:
            raise KeyError(link_name)
        if kind == "unified-kv":
            link_name = "iosurface"
            if local_engines is not None:
                # A loopback HTTP peer is not an in-process IOSurface consumer.
                blocked_modes[mode_label(kind, names, link_name)] = "only the in-process KV runner can attach IOSurface"
                continue
        reasons = [f"{name}: {blocked_engines[name]}" for name in dict.fromkeys(names) if name in blocked_engines]
        if reasons:
            blocked_modes[mode_label(kind, names, link_name)] = "; ".join(reasons)
            continue

        # A plan can be reused across hosts with different measured variants.
        # Only a mode that can actually run needs its local cost receipts.
        mode: Mode
        if kind == "single":
            mode = Single(engine_cost(names[0]))
        elif kind == "unified-kv":
            mode = UnifiedMemoryKV(engine_cost(names[0]), engine_cost(names[1]), spec["attach_s"])
        else:
            first, second = (engine_cost(name) for name in names)
            link = link_cost(spec["link"])
            if kind == "specfabric":
                mode = SpecFabric(first, second, link, spec["acceptance"], spec["scoring"],
                                  round_overhead_s=float(spec.get("round_overhead_s", 0.0)))
            else:
                mode = XKVBridge(first, second, link, ModelShape(**config["model"]),
                                 spec["layer_pipelined"], spec["handoff_s"])
        identity = spec.get("identity")
        modes.append((mode, identity_fingerprint(config_path.parent / identity) if identity else None))
    return LoadedPlan(modes, blocked_engines, blocked_modes, gpu)


def load_modes(config_path: Path) -> list[tuple[Mode, str | None]]:
    """Locally eligible modes and each split's identity fingerprint."""
    return load_plan(config_path).modes
