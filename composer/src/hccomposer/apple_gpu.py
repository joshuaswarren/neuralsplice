"""WB #356: admission for locally measured Apple GPU route variants.

A regime scopes a candidate's costs; it never invents a latency, enables an
engine kernel, or certifies NAX runtime support from a chip name.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from hccomposer.hardware import HostInventory
from hccomposer.host_profile import chip_tier

WIRED_RESIDENCY_MIN_BYTES = 36 << 30


class Regime(StrEnum):
    static = "apple7-8-static"
    dynamic = "apple9-dynamic"
    narrow = "apple10+-narrow"
    wide = "apple10+-wide"


_PRESSURE = {
    Regime.static: "static register/threadgroup partitioning and occupancy step-cliffs",
    Regime.dynamic: "Dynamic Caching: register pressure competes with L1 and threadgroup SRAM",
    Regime.narrow: "narrow NAX generation: register footprint and per-core occupancy",
    Regime.wide: "wide NAX generation: dispatch and barriers before narrow occupancy tuning",
}


@dataclass(frozen=True)
class AppleGpu:
    chip: str | None
    cores: int | None
    ram_bytes: int | None
    regime: Regime | None

    @property
    def wired_residency_eligible(self) -> bool:
        # Necessary host capacity, not a claim about a working set actually
        # wired or a driver cap. Per-model fit/admission remains separate.
        return self.chip is not None and self.ram_bytes is not None and self.ram_bytes >= WIRED_RESIDENCY_MIN_BYTES

    def report(self) -> dict:
        return {
            "chip": self.chip,
            "cores": self.cores,
            "ram_bytes": self.ram_bytes,
            "regime": self.regime,
            "pressure": _PRESSURE.get(self.regime),
            "wired_residency_eligible": self.wired_residency_eligible,
        }


def classify(host: HostInventory) -> AppleGpu:
    ram = host.ram_bytes if type(host.ram_bytes) is int and host.ram_bytes > 0 else None
    matches = [a for a in host.accelerators if a.kind == "gpu" and a.vendor == "apple"
               and a.unified_memory is True]
    if len(matches) != 1:
        return AppleGpu(None, None, ram, None)
    gpu = matches[0]
    label_chip, _ = chip_tier(gpu.name)
    cpu_chip, _ = chip_tier(host.cpu_model)
    if label_chip and cpu_chip and label_chip.upper() != cpu_chip.upper():
        return AppleGpu(None, None, ram, None)
    chip = (label_chip or cpu_chip or "").upper()
    cores = gpu.cores if type(gpu.cores) is int and gpu.cores > 0 else None
    regime = None
    if chip in {"M1", "M2"}:
        regime = Regime.static
    elif chip in {"M3", "M4"}:
        regime = Regime.dynamic
    elif chip in {"M5", "M6"} and cores is not None:
        if 10 <= cores <= 12:
            regime = Regime.narrow
        elif 40 <= cores <= 80:
            regime = Regime.wide
    return AppleGpu(chip or None, cores, ram, regime)


@dataclass(frozen=True)
class Requirement:
    regime: Regime | None
    wired_residency: bool

    @classmethod
    def parse(cls, spec: object) -> Requirement:
        if not isinstance(spec, Mapping) or set(spec) - {"regime", "wired_residency"}:
            raise ValueError("expected an object with regime and/or wired_residency")
        regime = Regime(spec["regime"]) if "regime" in spec else None
        wired = spec.get("wired_residency", False)
        if type(wired) is not bool or (not wired and regime is None):
            raise ValueError("expected a regime or wired_residency: true (boolean)")
        return cls(regime, wired)

    def blocked(self, gpu: AppleGpu) -> str | None:
        if not gpu.chip:
            return "no unambiguous local Apple Silicon GPU was detected"
        if self.regime is not None and gpu.regime != self.regime:
            actual = gpu.regime or "unknown regime"
            cores = f"{gpu.cores} GPU cores" if gpu.cores is not None else "GPU core count unreported"
            return f"needs {self.regime}; detected {actual} ({gpu.chip}, {cores})"
        if self.wired_residency and not gpu.wired_residency_eligible:
            ram = f"{gpu.ram_bytes / 2**30:g} GiB" if gpu.ram_bytes is not None else "unreported"
            return f"wired-resident candidate needs at least 36 GiB of unified memory; detected {ram}"
        return None
