"""The devices this machine can run a model on right now, asked of the machine.

`hardware.probe_host` asks the OS what is installed. llama.cpp's own device list says what the engine can drive,
through which backend (CUDA, ROCm, Vulkan, Metal, SYCL, ...) and with how much memory free. This module joins the
two and adds the bus each GPU hangs on, because KV state moved between two GPUs has to cross it.

There is no table of GPUs here, by name or by speed. A card that came out yesterday, or an eGPU plugged in a minute
ago, is listed as soon as the driver and the engine see it. What nothing reports stays unknown and is said so.
"""

from __future__ import annotations

import glob
import itertools
import os
import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from hccomposer.hardware import Accelerator, HostInventory, _pci_address, _read, card_name, probe_host
from hccomposer.onboard import BUILD_DIRS
from hccomposer.system import CommandRunner, run_command

MIB = 2**20
# `  CUDA0: NVIDIA GeForce RTX 3090 (24124 MiB, 23806 MiB free)`, from llama.cpp's common_print_available_devices.
_DEVICE_LINE = re.compile(r"\s+(\S+): (.*) \((\d+) MiB, (\d+) MiB free\)\s*")
_DEVICE_ROW = re.compile(r"\s+[A-Za-z][\w-]*\d+:")
_PCI_NAME = re.compile(r"[0-9a-f]{4,}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]")
_LINK_WIDTHS = frozenset({1, 2, 4, 8, 12, 16, 32})
# Backends that drive one vendor's GPUs only.
_BACKEND_VENDOR = {"CUDA": "nvidia", "ROCm": "amd"}


@dataclass(frozen=True)
class BusLink:
    """The PCIe path from host memory to a GPU. `Bps` is the slowest hop's line rate, so real copies are slower;
    None when the OS does not report it. `external`: the OS says a user can unplug the GPU (an eGPU)."""

    Bps: float | None
    detail: str
    external: bool | None = None


@dataclass(frozen=True)
class Device:
    """One device of one engine backend. A GPU that two backends can drive is listed once for each."""

    id: str  # what llama.cpp's --device takes: CUDA0, ROCm1, Vulkan0, MTL0
    backend: str
    name: str
    total_bytes: int
    free_bytes: int
    # Positions in the inventory this device can be: none when no name matched, several for identical cards.
    accelerators: tuple[int, ...] = ()
    unified_memory: bool | None = None
    link: BusLink | None = None


@dataclass(frozen=True)
class Discovery:
    inventory: HostInventory
    devices: tuple[Device, ...]
    undriven: tuple[str, ...]  # installed accelerators that this engine build cannot use
    notes: tuple[str, ...]


def same_hardware(a: Device, b: Device) -> bool | None:
    """Whether two engine devices are one physical GPU; None when that cannot be told."""
    if a.id == b.id:
        return True
    if a.backend == b.backend:  # a backend lists each GPU once
        return False
    if not a.accelerators or not b.accelerators:
        return None
    if not set(a.accelerators) & set(b.accelerators):
        return False
    return True if a.accelerators == b.accelerators and len(a.accelerators) == 1 else None


def _lane_Bps(gigatransfers: float) -> float:
    """Payload bytes per second of one PCIe lane, after the line code of its generation."""
    coding = 8 / 10 if gigatransfers < 8 else 128 / 130 if gigatransfers < 64 else 242 / 256
    return gigatransfers * 1e9 * coding / 8


def _link_speed(node: Path) -> float | None:
    """`16.0 GT/s PCIe` as 16.0. The maximum, because an idle GPU drops its current speed to save power."""
    match = re.match(r"(\d+(?:\.\d+)?) GT/s", _read(node / "max_link_speed") or "")
    return float(match[1]) if match else None


def bus_link(bus: str | None, root: Path = Path("/")) -> BusLink | None:
    """The PCIe path to the GPU at `bus`, from sysfs; None for a GPU that is not on PCI or an OS without sysfs."""
    address = _pci_address(bus)
    if address is None:
        return None
    node = (root / "sys/bus/pci/devices" / "{:04x}:{:02x}:{:02x}.{:x}".format(*address)).resolve()
    if not node.is_dir():
        return None
    path = [node, *(parent for parent in node.parents if _PCI_NAME.fullmatch(parent.name))]
    marks = {_read(step / "removable") for step in path}
    external = True if "removable" in marks else False if "fixed" in marks else None
    if len(path) == 1:
        return BusLink(None, "no PCIe link: part of the processor", external)
    hops = []
    for device, port in itertools.pairwise(path):
        width, speeds = _read(device / "current_link_width") or "", (_link_speed(device), _link_speed(port))
        if not width.isdigit() or int(width) not in _LINK_WIDTHS or None in speeds:
            return BusLink(None, "the OS does not report the PCIe link", external)
        hops.append((min(speeds) * int(width), min(speeds), int(width)))
    if external and any(speed <= 2.5 for _, speed, _ in hops):
        # A port that carries PCIe over USB4 or Thunderbolt always says 2.5 GT/s, whatever the cable moves.
        return BusLink(None, "USB4 or Thunderbolt tunnel: the OS does not report its rate", external)
    _, speed, width = min(hops, key=lambda hop: _lane_Bps(hop[1]) * hop[2])
    return BusLink(_lane_Bps(speed) * width, f"PCIe {speed:g} GT/s x{width}", external)


def _plain(name: str) -> str:
    name = " ".join(re.sub(r"\((?:r|tm|c)\)", " ", name.lower()).split())
    return re.sub(r"^(apple .+?) gpu(?= \(|$)", r"\1", name)


def _matches(device: Device, accelerators: tuple[Accelerator, ...]) -> tuple[int, ...]:
    """The GPUs a backend's device can be. Backends and tools word one card alike up to a suffix:
    `Apple M4 Max` and `Apple M4 Max GPU (40-core)`, `... 7900 XTX` and `... 7900 XTX (RADV NAVI31)`."""
    wanted = _plain(card_name(device.name))
    vendor = _BACKEND_VENDOR.get(device.backend)
    names = {i: _plain(card_name(a.name)) for i, a in enumerate(accelerators)
             if a.kind == "gpu" and (vendor is None or a.vendor in (vendor, "unknown"))}
    exact = tuple(i for i, name in names.items() if name == wanted)
    # `... RX 7600 (RADV NAVI33)` is the RX 7600. `... RX 7600 XT (RADV NAVI33)` starts the same and is another card.
    same = tuple(i for i, name in names.items()
                 if name.startswith(f"{wanted} (") or wanted.startswith(f"{name} ("))
    # sysfs alone knows the vendor and the driver, not the product.
    unnamed = tuple(i for i in names if vendor and accelerators[i].vendor == vendor
                    and accelerators[i].name == f"{vendor} {accelerators[i].driver} GPU")
    return exact or same or unnamed


def _device_rows(listing: str) -> tuple[list[Device], bool]:
    """Return the usable rows and whether any apparent device could not be read."""
    devices = []
    partial = False
    for line in listing.splitlines():
        match = _DEVICE_LINE.fullmatch(line)
        if match is None:
            partial |= _DEVICE_ROW.match(line) is not None
            continue
        selector, name, total_mib, free_mib = match.groups()
        total, free = int(total_mib), int(free_mib)
        if free > total:
            partial = True
            continue
        if total:  # CPU libraries such as BLAS report (0, 0), not GPU capacity.
            backend = re.match(r"[A-Za-z]*", selector)
            devices.append(Device(selector, backend[0] if backend else "", name, total * MIB, free * MIB))
    return devices, partial


def parse_devices(listing: str) -> list[Device]:
    """Devices with usable memory reports from llama.cpp's `--list-devices`."""
    return _device_rows(listing)[0]


def find_llama_bench(which: Callable[[str], str | None] = shutil.which) -> str | None:
    """llama-bench on PATH, beside llama-server, or in a build directory our own docs name."""
    if found := which("llama-bench"):
        return found
    server = which("llama-server")
    places = [os.path.dirname(os.path.realpath(server))] if server else []
    for pattern in BUILD_DIRS:
        places += sorted(glob.glob(os.path.expanduser(pattern)))
    return next((path for place in places if (path := shutil.which("llama-bench", path=place))), None)


def discover(
    *,
    inventory: HostInventory | None = None,
    bench: str | None = None,
    root: Path = Path("/"),
    run: CommandRunner = run_command,
) -> Discovery:
    """Everything this machine can compute on. `bench` is the llama-bench to ask; found when not given."""
    inventory = inventory or probe_host(root=root, run=run)
    notes = list(inventory.notes)
    bench = bench or find_llama_bench()
    found: list[Device] = []
    listed = False
    if bench is None:
        notes.append("llama-bench not found: only the OS inventory is known. It is built with llama.cpp")
    else:
        try:
            listing = run((bench, "--list-devices"))
        except (OSError, subprocess.SubprocessError) as error:
            notes.append(f"{bench} --list-devices failed: {type(error).__name__}")
        else:
            found, partial = _device_rows(listing)
            listed = bool(found) or any(line.strip() == "Available devices:" for line in listing.splitlines())
            if partial:
                # Keep good rows, but a partial listing does not prove a card is unsupported.
                listed = False
                notes.append(f"{bench} --list-devices returned an unreadable device row")
            elif not listed:
                notes.append(f"{bench} --list-devices returned no recognizable device list")
            elif not found:
                notes.append(f"{bench} was built without a GPU backend, or its driver shows no device")
    accelerators = inventory.accelerators
    links = [bus_link(a.bus, root) if a.kind == "gpu" else None for a in accelerators]
    devices = []
    for device in found:
        matches = _matches(device, accelerators)
        own = {links[i] for i in matches}
        unified = {accelerators[i].unified_memory for i in matches}
        link = own.pop() if len(own) == 1 else None
        if len(own) > 1:
            known = [entry.Bps for entry in own if entry]
            # Identical cards on unlike links: which is which is not known, so the slowest speaks for all.
            slowest = min(known) if len(known) == len(own) and None not in known else None
            link = BusLink(slowest, f"one of {len(matches)} identical GPUs on different links; the slowest is given")
        devices.append(Device(device.id, device.backend, device.name, device.total_bytes, device.free_bytes,
                              matches, unified.pop() if len(unified) == 1 else None, link))
    return Discovery(inventory, tuple(devices), _undriven(accelerators, devices) if listed else (), tuple(notes))


def _undriven(accelerators: tuple[Accelerator, ...], devices: list[Device]) -> tuple[str, ...]:
    """Installed accelerators no backend listed. Of identical cards it counts the missing ones."""
    left = []
    for name, installed in Counter(a.name for a in accelerators).items():
        same = {i for i, a in enumerate(accelerators) if a.name == name}
        matching = [d for d in devices if same & set(d.accelerators)]
        per_backend = Counter(d.backend for d in matching)
        identified = {d.accelerators[0] for d in matching if len(d.accelerators) == 1}
        driven = max(len(identified), max(per_backend.values(), default=0))
        left += [name] * (installed - min(installed, driven))
    return tuple(left)
