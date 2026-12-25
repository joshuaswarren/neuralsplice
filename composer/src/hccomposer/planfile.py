"""Plan files: engine costs, links and modes, inline or read from `bench` and `probe-link` receipts."""

from __future__ import annotations

import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hccomposer import apple_gpu, hardware
from hccomposer.parity import fingerprint
from hccomposer.planner import EngineCost, LinkCost, Mode, ModelShape, Single, SpecFabric, XKVBridge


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
    engines = {name: _engine(name, _entry(config_path, e, "engine")) for name, e in config["engines"].items()}
    links = {
        name: LinkCost(name, spec["rtt_s"], spec["Bps"])
        for name, entry in config.get("links", {}).items()
        for spec in [_entry(config_path, entry, "link")]
    }
    modes: list[tuple[Mode, str | None]] = []
    blocked_modes: dict[str, str] = {}
    for spec in config["modes"]:
        mode: Mode
        names: tuple[str, ...]
        match spec["type"]:
            case "single":
                names = (spec["engine"],)
                mode = Single(engines[spec["engine"]])
            case "specfabric":
                names = (spec["draft"], spec["target"])
                mode = SpecFabric(
                    engines[spec["draft"]],
                    engines[spec["target"]],
                    links[spec["link"]],
                    spec["acceptance"],
                    spec["scoring"],
                    round_overhead_s=float(spec.get("round_overhead_s", 0.0)),
                )
            case "xkv":
                names = (spec["prefill"], spec["decode"])
                mode = XKVBridge(
                    engines[spec["prefill"]],
                    engines[spec["decode"]],
                    links[spec["link"]],
                    ModelShape(**config["model"]),
                    spec["layer_pipelined"],
                    spec["handoff_s"],
                )
            case other:
                raise ValueError(f"unknown mode type {other!r}")
        reasons = [f"{name}: {blocked_engines[name]}" for name in dict.fromkeys(names) if name in blocked_engines]
        if reasons:
            blocked_modes[mode.label] = "; ".join(reasons)
            continue
        identity = spec.get("identity")
        modes.append((mode, identity_fingerprint(config_path.parent / identity) if identity else None))
    return LoadedPlan(modes, blocked_engines, blocked_modes, gpu)


def load_modes(config_path: Path) -> list[tuple[Mode, str | None]]:
    """Locally eligible modes and each split's identity fingerprint."""
    return load_plan(config_path).modes
