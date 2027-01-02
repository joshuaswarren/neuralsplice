from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import socket
import subprocess
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from hccomposer.system import CommandRunner, run_command

Vendor = Literal["apple", "nvidia", "amd", "intel", "qualcomm", "hailo", "unknown"]
Source = Literal["sysfs", "nvidia-smi", "vulkan", "system_profiler", "sysctl"]

PCI_VENDORS: dict[int, Vendor] = {
    0x10DE: "nvidia",
    0x1002: "amd",
    0x8086: "intel",
    0x106B: "apple",
    0x5143: "qualcomm",
    0x17CB: "qualcomm",
}
SOC_GPU_DRIVERS: dict[str, Vendor] = {"asahi": "apple", "aurora": "apple", "msm": "qualcomm"}
_ANE: tuple[Vendor, str, bool] = ("apple", "Apple Neural Engine", True)
NPU_DRIVERS: dict[str, tuple[Vendor, str, bool]] = {
    "ane": _ANE,
    "ane_t6021": _ANE,
    "ane_h15": _ANE,
    "ane_h16": _ANE,
    "amdxdna": ("amd", "AMD XDNA NPU", True),
    "intel_vpu": ("intel", "Intel NPU", True),
    "qaic": ("qualcomm", "Qualcomm Cloud AI 100", False),
}
VULKAN_UNIFIED = {"PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU": True, "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU": False}
NVIDIA_SMI_FREE = ("--query-gpu=memory.free", "--format=csv,noheader,nounits")
NVIDIA_SMI_QUERY = ("--query-gpu=pci.bus_id,name,memory.total,driver_version", "--format=csv,noheader,nounits")
# A separate query: a driver that cannot report compute_cap fails the whole query,
# and that must not cost the inventory the base fields above.
NVIDIA_SMI_CC = ("--query-gpu=pci.bus_id,compute_cap", "--format=csv,noheader,nounits")
MACOS_VENDORS: dict[str, Vendor] = {
    "apple": "apple",
    "nvidia": "nvidia",
    "amd": "amd",
    "radeon": "amd",
    "intel": "intel",
}


@dataclass(frozen=True)
class Accelerator:
    kind: Literal["gpu", "npu"]
    vendor: Vendor
    name: str
    driver: str
    driver_version: str | None = None
    dedicated_memory_bytes: int | None = None
    unified_memory: bool | None = None
    bus: str | None = None
    pci_id: str | None = None
    sources: tuple[Source, ...] = ()
    # CUDA compute capability ("12.0"), as nvidia-smi reports it. NVIDIA only.
    compute_capability: str | None = None
    # GPU core count, as system_profiler reports it. Apple only.
    cores: int | None = None
    # GPU instruction set ("gfx1201"), as the amdkfd driver reports it. AMD only.
    gfx_target: str | None = None

    @property
    def isa(self) -> str:
        """The instruction set the driver reports, as kernels are named for it ("sm_86", "gfx1201"), or ""."""
        if self.compute_capability:
            return "sm_" + self.compute_capability.replace(".", "")
        return self.gfx_target or ""


@dataclass(frozen=True)
class HostInventory:
    hostname: str
    os: str
    os_release: str
    machine: str
    cpu_model: str | None
    cpu_count: int
    ram_bytes: int | None
    accelerators: tuple[Accelerator, ...]
    notes: tuple[str, ...]
    probed_at: str


def _run_tool(run: CommandRunner, notes: list[str], *argv: str) -> str:
    try:
        return run(argv)
    except FileNotFoundError:
        notes.append(f"{argv[0]}: not installed")
    except subprocess.TimeoutExpired:
        notes.append(f"{argv[0]}: timed out")
    except subprocess.CalledProcessError as error:
        notes.append(f"{argv[0]}: exit {error.returncode}")
    except OSError as error:  # it is there and cannot start: no permission, or built for another CPU
        notes.append(f"{argv[0]}: {error.strerror}")
    return ""


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _hex(text: str | None) -> int | None:
    try:
        return int(text, 16) if text else None
    except ValueError:
        return None


def _pci_id(vendor: int | None, device: int | None) -> str | None:
    return f"{vendor:04x}:{device:04x}" if vendor and vendor <= 0xFFFF and device is not None else None


def _pci_address(bus: str | None) -> tuple[int, ...] | None:
    match = re.fullmatch(r"([0-9a-fA-F]+):([0-9a-fA-F]+):([0-9a-fA-F]+)\.([0-7])", bus or "")
    return tuple(int(part, 16) for part in match.groups()) if match else None


def _merge(accelerator: Accelerator, source: Source, **found: object) -> Accelerator:
    known = {field: value for field, value in found.items() if value is not None}
    return replace(accelerator, sources=(*accelerator.sources, source), **known)


def _upsert(gpus: list[Accelerator], index: int | None, fresh: Accelerator, source: Source, **found: object) -> None:
    if index is None:
        gpus.append(_merge(fresh, source, **found))
    else:
        gpus[index] = _merge(gpus[index], source, **found)


def _meminfo_ram(root: Path) -> int | None:
    for line in (_read(root / "proc/meminfo") or "").splitlines():
        if line.startswith("MemTotal:"):
            fields = line.split()
            return int(fields[1]) * 1024 if len(fields) > 1 and fields[1].isdigit() else None
    return None


def _cpu_model(root: Path) -> str | None:
    for line in (_read(root / "proc/cpuinfo") or "").splitlines():
        if line.startswith("model name") and ":" in line:
            return line.split(":", 1)[1].strip()
    model = _read(root / "sys/firmware/devicetree/base/model")
    return model.rstrip("\x00") if model else None


def _sysfs_device(node: Path) -> tuple[Path, str]:
    device = (node / "device").resolve()
    return device, (device / "driver").resolve().name


def _sysfs_gpus(root: Path) -> list[Accelerator]:
    gpus = []
    seen: set[Path] = set()
    for node in sorted((root / "sys/class/drm").glob("renderD*")):
        device, driver = _sysfs_device(node)
        if not device.is_dir():  # the render node's device may have disappeared during hot-unplug
            continue
        if device in seen:  # multiple DRM nodes can resolve to the same physical device
            continue
        seen.add(device)
        vendor_id, vram = _hex(_read(device / "vendor")), _read(device / "mem_info_vram_total")
        vendor = PCI_VENDORS.get(vendor_id or 0) or SOC_GPU_DRIVERS.get(driver, "unknown")
        gpus.append(
            Accelerator(
                kind="gpu",
                vendor=vendor,
                name=f"{vendor} {driver} GPU",
                driver=driver,
                dedicated_memory_bytes=int(vram) if vram and vram.isdigit() else None,
                unified_memory=True if driver in SOC_GPU_DRIVERS else None,
                bus=device.name,
                pci_id=_pci_id(vendor_id, _hex(_read(device / "device"))),
                sources=("sysfs",),
            )
        )
    return gpus


def _add_nvidia_smi(gpus: list[Accelerator], run: CommandRunner, notes: list[str]) -> None:
    for line in _run_tool(run, notes, "nvidia-smi", *NVIDIA_SMI_QUERY).splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) != 4:
            continue
        bus, name, memory_mib, version = fields
        address = _pci_address(bus)
        index = next((i for i, gpu in enumerate(gpus) if address and _pci_address(gpu.bus) == address), None)
        _upsert(
            gpus,
            index,
            Accelerator(kind="gpu", vendor="nvidia", name=name, driver="nvidia", bus=bus),
            "nvidia-smi",
            name=name,
            driver_version=version,
            dedicated_memory_bytes=int(memory_mib) * 2**20 if memory_mib.isdigit() else None,
        )
    if not any("nvidia-smi" in gpu.sources for gpu in gpus):
        return
    reported = _run_tool(run, [], "nvidia-smi", *NVIDIA_SMI_CC)
    if not reported:
        notes.append("nvidia-smi: compute capability unreported")
    for line in reported.splitlines():
        bus, _, capability = (field.strip() for field in line.partition(","))
        address = _pci_address(bus)
        index = next((i for i, gpu in enumerate(gpus) if address and _pci_address(gpu.bus) == address), None)
        if index is not None and re.fullmatch(r"\d+\.\d+", capability):
            gpus[index] = replace(gpus[index], compute_capability=capability)


def _add_kfd(gpus: list[Accelerator], root: Path) -> None:
    """The ROCm driver's own name for each AMD GPU's instruction set, matched by PCI address."""
    for node in sorted((root / "sys/class/kfd/kfd/topology/nodes").glob("*/properties")):
        # a key with a trailing space and no value ("domain ") splits into one part;
        # a half-written properties file must not crash the dict build
        fields = (line.split(maxsplit=1) for line in (_read(node) or "").splitlines())
        properties = dict(parts for parts in fields if len(parts) == 2)
        try:
            version, location, domain = (
                int(properties[key]) for key in ("gfx_target_version", "location_id", "domain")
            )
        except (KeyError, ValueError):
            continue
        if not version:  # a CPU node
            continue
        address = (domain, location >> 8, location >> 3 & 0x1F, location & 7)
        for index, gpu in enumerate(gpus):
            if _pci_address(gpu.bus) == address:
                # 120001 is gfx1201 and 90010 is gfx90a: the minor and the stepping are one hex digit each.
                target = f"gfx{version // 10000}{version // 100 % 100:x}{version % 100:x}"
                # Strix Halo has no separate VRAM pool. Keep amdgpu's own memory counter: it reports the BIOS
                # reservation, not the capacity of the unified pool, and GTT is not a capacity either.
                strix_halo = gpu.driver == "amdgpu" and gpu.pci_id == "1002:1586" and target == "gfx1151"
                gpus[index] = replace(
                    gpu, gfx_target=target, unified_memory=True if strix_halo else gpu.unified_memory
                )


def card_name(name: str) -> str:
    """The card itself: Mesa's Dozen, which runs Vulkan on Direct3D 12, says `Microsoft Direct3D12 (<card>)`."""
    layered = re.fullmatch(r"Microsoft Direct3D12 \((.+)\)", name)
    return layered[1] if layered else name


def _vulkan_devices(summary: str) -> list[dict[str, str]]:
    devices: list[dict[str, str]] = []
    for line in summary.partition("Devices:")[2].splitlines():
        if re.fullmatch(r"GPU\d+:", line):
            devices.append({})
        elif devices and line[:1] in (" ", "\t"):
            key, _, value = line.partition("=")
            devices[-1][key.strip()] = value.strip()
    # A block with no deviceName (a truncated summary, or keys that lost their
    # indentation) says nothing about a device: inventing one would put a nameless
    # GPU in the inventory, and in the hardware signature.
    return [device for device in devices if device.get("deviceName")]


def _add_vulkan(gpus: list[Accelerator], run: CommandRunner, notes: list[str]) -> None:
    apple = [i for i, gpu in enumerate(gpus) if gpu.vendor == "apple"]
    seen = set()
    listed = _vulkan_devices(_run_tool(run, notes, "vulkaninfo", "--summary"))
    # Dozen lists every card once, also one with a driver of its own. It goes last, when those are known, and adds
    # only the cards of a model that nothing else found.
    layered: Counter[str] = Counter()
    for device in sorted(listed, key=lambda device: card_name(device["deviceName"]) != device["deviceName"]):
        card = card_name(device["deviceName"])
        by_dozen = card != device["deviceName"]
        if by_dozen:
            layered[card] += 1
            if layered[card] <= sum(gpu.name == card for gpu in gpus):
                continue
        device_type = device.get("deviceType", "")
        if device_type == "PHYSICAL_DEVICE_TYPE_CPU":
            continue
        # A card is listed once for each driver that can run it: AMDVLK beside RADV, or a Mesa in /usr/local beside
        # the distribution's. Vulkan gives a device one UUID under every driver, and no two devices the same one.
        # Dozen does neither: it makes the UUID from the card's ids, so two equal cards have the same.
        uuid = device.get("deviceUUID", "")
        if uuid in seen and not by_dozen:
            continue
        if uuid.strip("0-"):  # all zeros is a driver that does not say
            seen.add(uuid)
        name = device.get("deviceName", "")
        vendor_id = _hex(device.get("vendorID"))
        pci_id = _pci_id(vendor_id, _hex(device.get("deviceID")))
        reported_vendor = PCI_VENDORS.get(vendor_id or 0)
        vendor = reported_vendor or ("apple" if name.startswith("Apple") else "unknown")
        unmerged = [i for i, gpu in enumerate(gpus) if "vulkan" not in gpu.sources]
        index = next((i for i in unmerged if pci_id and gpus[i].pci_id == pci_id), None)
        if index is None and vendor == "apple" and len(apple) == 1:
            if apple[0] not in unmerged:
                continue  # a chip has one GPU, and two versions of Mesa can hash its UUID differently
            index = apple[0]
        if index is None:  # Without sysfs, match names only when the reported vendors do not disagree.
            index = next((
                i for i in unmerged if gpus[i].pci_id is None and gpus[i].name == name
                and (vendor == "unknown" or gpus[i].vendor in ("unknown", vendor))
            ), None)
        _upsert(
            gpus,
            index,
            Accelerator(
                kind="gpu", vendor=vendor, name=name, driver=device.get("driverName", "unknown"), pci_id=pci_id
            ),
            "vulkan",
            name=name,
            vendor=reported_vendor,
            driver_version=device.get("driverInfo") or None,
            unified_memory=VULKAN_UNIFIED.get(device_type),
        )


def _sysfs_npus(root: Path) -> list[Accelerator]:
    npus = []
    for node in sorted((root / "sys/class/accel").glob("accel*")):
        device, driver = _sysfs_device(node)
        if not device.is_dir():  # the class entry can outlive the device on hot-unplug
            continue
        known = NPU_DRIVERS.get(driver)
        if known is None and driver.startswith("ane"):
            # Apple names the ANE driver per generation (`ane_h18` on the M6); this
            # table lags by design, and an unlisted ane* driver is still Apple's.
            known = _ANE
        vendor, name, unified = known or ("unknown", driver, None)
        # amdxdna is the one driver here with a `vbnv` label, and this is the one label the inventory
        # can vouch for; the read stays behind the driver so no other NPU touches the path.
        if driver == "amdxdna" and _read(device / "vbnv") == "NPU Strix Halo":
            name = "NPU Strix Halo"
        npus.append(
            Accelerator(
                kind="npu",
                vendor=vendor,
                name=name,
                driver=driver,
                unified_memory=unified,
                bus=device.name,
                sources=("sysfs",),
            )
        )
    return npus


HAILO_USB_IDS: frozenset[str] = frozenset({"0b05:1d6f"})


def _sysfs_usb_npus(root: Path) -> list[Accelerator]:
    npus = []
    for node in sorted((root / "sys/bus/usb/devices").glob("*")):
        if node.name.startswith("usb") or ":" in node.name:
            continue
        vid = (_read(node / "idVendor") or "").lower()
        pid = (_read(node / "idProduct") or "").lower()
        if not (vid and pid):
            continue
        vid_pid = f"{vid}:{pid}"
        product = _read(node / "product") or ""
        manufacturer = _read(node / "manufacturer") or ""
        label = f"{manufacturer} {product}".lower()
        if vid_pid not in HAILO_USB_IDS and "hailo" not in label and "ugen300" not in label:
            continue
        busnum, devnum = _read(node / "busnum"), _read(node / "devnum")
        if busnum and busnum.isdigit() and devnum and devnum.isdigit():
            bus = f"usb/{int(busnum):03d}:{int(devnum):03d}"
        else:
            bus = node.name
        loader = "loader" in product.lower()
        speed = _read(node / "speed")
        speed_tag = f" ({speed}M)" if speed and speed.replace(".", "", 1).isdigit() else ""
        if loader:
            driver = "hailo-usb-loader"
            name = f"Hailo-10H USB (loader){speed_tag}"
        else:
            driver = "hailo-usb"
            model = product or ("UGen300" if vid_pid == "0b05:1d6f" else "HAILO10H")
            name = f"Hailo-10H USB ({model}){speed_tag}"
        npus.append(
            Accelerator(
                kind="npu",
                vendor="hailo",
                name=name,
                driver=driver,
                unified_memory=False,
                bus=bus,
                pci_id=vid_pid,
                sources=("sysfs",),
            )
        )
    return npus


def _linux_accelerators(root: Path, run: CommandRunner, notes: list[str]) -> list[Accelerator]:
    gpus = _sysfs_gpus(root)
    _add_kfd(gpus, root)
    _add_nvidia_smi(gpus, run, notes)
    _add_vulkan(gpus, run, notes)
    return gpus + _sysfs_npus(root) + _sysfs_usb_npus(root)


def _macos_gpu(reported: dict[str, object]) -> Accelerator:
    entry = {key: str(value) for key, value in reported.items() if isinstance(value, (str, int))}
    model = entry.get("sppci_model") or entry.get("_name") or "GPU"
    labels = f"{entry.get('spdisplays_vendor', '')} {model}".lower()
    found: list[Vendor] = [v for word, v in MACOS_VENDORS.items() if word in labels]
    vendor: Vendor = found[0] if found else "unknown"
    metal = re.fullmatch(r"spdisplays_metal(\d+)", entry.get("spdisplays_mtlgpufamilysupport", ""))
    cores = entry.get("sppci_cores")
    return Accelerator(
        kind="gpu",
        vendor=vendor,
        name=f"{model} GPU" + (f" ({cores}-core)" if cores else ""),
        driver="metal",
        driver_version=f"Metal {metal[1]}" if metal else None,
        unified_memory=True if vendor == "apple" else None,
        sources=("system_profiler",),
        cores=int(cores) if cores and cores.isdigit() else None,
    )


def _macos_accelerators(run: CommandRunner, notes: list[str]) -> list[Accelerator]:
    accelerators = []
    if displays := _run_tool(run, notes, "system_profiler", "SPDisplaysDataType", "-json"):
        try:
            report = json.loads(displays)
        except ValueError:
            report = None
        entries = report.get("SPDisplaysDataType") if isinstance(report, dict) else None
        readable = [entry for entry in entries if isinstance(entry, dict)] if isinstance(entries, list) else []
        if not isinstance(entries, list) or len(readable) < len(entries):
            notes.append("system_profiler: unparseable output")
        accelerators = [_macos_gpu(entry) for entry in readable]
    if _run_tool(run, notes, "sysctl", "-n", "hw.optional.arm64").strip() == "1":
        accelerators.append(
            Accelerator(
                kind="npu",
                vendor="apple",
                name="Apple Neural Engine",
                driver="coreml",
                unified_memory=True,
                sources=("sysctl",),
            )
        )
    return accelerators


def accelerator_facts(accelerator: Accelerator) -> dict:
    """What an accelerator is: the facts that do not change while it is plugged in.

    `gfx_target` is left out on purpose. The name and memory already tell two AMD cards apart, and a new
    key here changes the signature of every host, which drops all the decisions measured on it.
    """
    return {
        "kind": accelerator.kind,
        "vendor": accelerator.vendor,
        "name": accelerator.name,
        "memory_bytes": accelerator.dedicated_memory_bytes,
        "unified_memory": accelerator.unified_memory,
        "compute_capability": accelerator.compute_capability,
        "cores": accelerator.cores,
    }


def hardware_signature(inventory: HostInventory) -> str:
    """What this machine is, as opposed to how it is running: the CPU, the RAM size
    and every accelerator with its memory, compute capability and core count.

    The Neural Conductor replays a launch decision only on the hardware it was
    measured on, so it reads this on every start: an eGPU plugged in, a GPU swapped
    or a new machine all change it. Power, thermal state and bandwidth are left out:
    they vary run to run on the same hardware.
    """
    identity = {
        "cpu": inventory.cpu_model,
        "ram_bytes": inventory.ram_bytes,
        "accelerators": sorted((accelerator_facts(a) for a in inventory.accelerators), key=json.dumps),
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]


def _vram_free_bytes(device: Path) -> int | None:
    total = _read(device / "mem_info_vram_total")
    used = _read(device / "mem_info_vram_used")
    if not (total and total.isdigit() and int(total) > 0 and used and used.isdigit()):
        return None
    return max(0, int(total) - int(used))


def _sysfs_vram_free(root: Path) -> int | None:
    """Free bytes in the roomiest dedicated-VRAM pool sysfs reports, or None.

    amdgpu (and xe/i915 on some kernels) publish mem_info_vram_total and
    mem_info_vram_used per device; the NVIDIA driver does not, so this stays
    None on pure-NVIDIA hosts and nvidia-smi stays the source there.
    """
    best = None
    for node in sorted((root / "sys/class/drm").glob("renderD*")):
        device = (node / "device").resolve()
        free = _vram_free_bytes(device)
        if free is None:
            continue
        best = free if best is None else max(best, free)
    return best


def _darwin_free_memory(run: CommandRunner) -> int | None:
    """macOS has no MemAvailable: free + inactive + speculative + purgeable
    pages, in hw.pagesize units, is the closest honest 'one more load'."""
    try:
        stats = run(("vm_stat",))
        page = int(run(("sysctl", "-n", "hw.pagesize")).strip())
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    if page <= 0:
        return None
    wanted = {"Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"}
    counts = {}
    for line in stats.splitlines():
        key, _, value = line.partition(":")
        key = key.strip()
        if key not in wanted:
            continue
        try:
            count = int(value.strip().removesuffix("."))
        except ValueError:
            return None
        if count < 0 or key in counts:
            return None
        counts[key] = count
    return sum(counts.values()) * page if counts.keys() == wanted else None


def _windows_memory() -> tuple[int | None, int | None]:
    """Total and available physical bytes from Win32 MEMORYSTATUSEX."""
    class MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
            ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
            ("pagefile_and_virtual", ctypes.c_uint64 * 5),
        ]

    status = MemoryStatusEx(ctypes.sizeof(MemoryStatusEx))
    try:
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return status.total, status.available
    except (AttributeError, OSError):
        pass
    return None, None


def free_model_memory(
    *, system: str | None = None, root: Path = Path("/"), run: CommandRunner = run_command
) -> int | None:
    """Bytes one more model load can take right now, or None when this host cannot say.

    Use the roomiest measured dedicated pool across nvidia-smi and sysfs.
    With no dedicated GPU memory (CPU only or unified-memory GPUs that print
    [N/A]): MemAvailable on Linux, available physical memory on Windows,
    reclaimable pages on macOS.
    """
    system = system or platform.system().lower()
    if system == "darwin":
        return _darwin_free_memory(run)
    if system not in ("linux", "windows"):
        return None
    sysfs = _sysfs_vram_free(root) if system == "linux" else None
    try:
        rows = run(("nvidia-smi", *NVIDIA_SMI_FREE)).split()
    except FileNotFoundError:
        rows = []
    except (OSError, subprocess.SubprocessError):
        return sysfs  # independent measurement; system RAM would still be a guess
    valid = all(row == "[N/A]" or row.isdigit() for row in rows)
    nvidia = max((int(row) * 2**20 for row in rows if row.isdigit()), default=None) if valid else None
    measured = max((pool for pool in (sysfs, nvidia) if pool is not None), default=None)
    if measured is not None:
        return measured
    if not valid:
        return None
    if system == "windows":
        return _windows_memory()[1]
    # Missing NVIDIA rows are not an explicit [N/A] report from a unified-memory GPU.
    if any(gpu.dedicated_memory_bytes or (gpu.vendor == "nvidia" and not rows)
           for gpu in _sysfs_gpus(root)):
        return None
    for line in (_read(root / "proc/meminfo") or "").splitlines():
        if line.startswith("MemAvailable:"):
            fields = line.split()
            return int(fields[1]) * 1024 if len(fields) > 1 and fields[1].isdigit() else None
    return None


def probe_host(
    *,
    system: str | None = None,
    root: Path = Path("/"),
    run: CommandRunner = run_command,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> HostInventory:
    system = system or platform.system().lower()
    notes: list[str] = []
    if system == "linux":
        cpu, ram, accelerators = _cpu_model(root), _meminfo_ram(root), _linux_accelerators(root, run, notes)
    elif system == "windows":
        cpu = platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER")
        ram, _ = _windows_memory()
        accelerators = []
        _add_nvidia_smi(accelerators, run, notes)
        _add_vulkan(accelerators, run, notes)
    elif system == "darwin":
        cpu = _run_tool(run, notes, "sysctl", "-n", "machdep.cpu.brand_string").strip() or None
        memsize = _run_tool(run, notes, "sysctl", "-n", "hw.memsize").strip()
        ram = int(memsize) if memsize.isdigit() else None
        accelerators = _macos_accelerators(run, notes)
    else:
        cpu, ram, accelerators = None, None, []
        notes.append(f"unsupported os: {system}")
    return HostInventory(
        hostname=socket.gethostname(),
        os=system,
        os_release=platform.release(),
        machine=platform.machine(),
        cpu_model=cpu,
        cpu_count=os.cpu_count() or 0,
        ram_bytes=ram,
        accelerators=tuple(sorted(accelerators, key=lambda a: (a.kind, a.vendor, a.bus or "", a.name))),
        notes=tuple(notes),
        probed_at=now().isoformat(),
    )
