"""Per-device eGPU readings. Missing telemetry is not zero, or the card's installed VRAM."""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from hccomposer import host_profile
from hccomposer.hardware import _pci_address, _read, _vram_free_bytes
from hccomposer.system import CommandRunner, run_command

GPU_LIMIT_C = 85


@dataclass(frozen=True)
class DeviceHealth:
    thermal_throttle_level: int | None = None
    available_vram_bytes: int | None = None

    @classmethod
    def from_health(cls, doc: Mapping[str, Any]) -> DeviceHealth:
        """Optional worker /health fields, independent of the worker's liveness."""
        def reading(key: str) -> int | None:
            value = doc.get(key)
            return value if type(value) is int and value >= 0 else None

        return cls(reading("thermal_throttle_level"), reading("available_vram_bytes"))

    def combine(self, other: DeviceHealth) -> DeviceHealth:
        """Conservative observations when chat and drafter share the same card."""
        levels = (self.thermal_throttle_level, other.thermal_throttle_level)
        free = (self.available_vram_bytes, other.available_vram_bytes)
        return DeviceHealth(
            max((v for v in levels if v is not None), default=None),
            min((v for v in free if v is not None), default=None),
        )


def thermal_rejection(devices: Mapping[str, DeviceHealth], threshold: int | None) -> str | None:
    """The threshold is the highest allowed level, not a temperature in Celsius."""
    if threshold is not None:
        for name, device in devices.items():
            level = device.thermal_throttle_level
            if level is not None and level > threshold:
                return f"eGPU {name} thermal throttle level {level} exceeds threshold {threshold}"
    return None


def pci_bus(bus: str) -> str:
    address = _pci_address(bus)
    if address is None:
        raise ValueError(f"invalid accelerator PCI bus: {bus!r}")
    return "{:04x}:{:02x}:{:02x}.{:x}".format(*address)


def _sysfs_health(device: Path) -> DeviceHealth:
    # amdgpu's temp1 is edge temperature, not the hotter junction or memory sensor.
    temps = [_read(path) for path in device.glob("hwmon/hwmon*/temp1_input")]
    measured = [int(t) for t in temps if t and t.isdigit()]
    level = int(max(measured) >= GPU_LIMIT_C * 1000) if measured else None
    return DeviceHealth(level, _vram_free_bytes(device))


def probe_local_egpus(
    buses: set[str], *, root: Path = Path("/"), run: CommandRunner | None = None,
) -> dict[str, DeviceHealth]:
    """Only configured PCI devices. Local level 1 means OS throttling or the host's 85 C GPU limit."""
    devices = {bus: _sysfs_health(root / "sys/bus/pci/devices" / bus) for bus in map(pci_bus, buses)}
    if not devices:
        return devices
    query, fmt = host_profile.NVIDIA_THERMAL
    argv = ("nvidia-smi", f"{query},pci.bus_id,memory.free", fmt)
    try:
        text = run(argv) if run else run_command(argv, timeout=0.25)
    except (OSError, subprocess.SubprocessError):
        return devices
    for line in text.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 5 or _pci_address(fields[3]) is None:
            continue
        bus = pci_bus(fields[3])
        if bus not in devices:
            continue
        state = host_profile._nvidia_thermal_state(",".join(fields[:3]), GPU_LIMIT_C)
        level = None
        if state != host_profile.ThermalState.unknown:
            level = int(state == host_profile.ThermalState.throttled)
        free = int(fields[4]) * 2**20 if fields[4].isdigit() else None
        devices[bus] = devices[bus].combine(DeviceHealth(level, free))
    return devices
