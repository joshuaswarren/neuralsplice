import json
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

from hccomposer.hardware import (
    NVIDIA_SMI_QUERY,
    Accelerator,
    _cpu_model,
    _hex,
    _meminfo_ram,
    _run_tool,
    free_model_memory,
    hardware_signature,
    probe_host,
)
from hccomposer.system import run_command

NOW = "2026-12-07T00:00:00+00:00"


def fake_run(outputs: dict[tuple[str, ...], str]):
    def run(argv):
        key = tuple(argv)
        if key not in outputs:
            raise FileNotFoundError(argv[0])
        return outputs[key]

    return run


def make_pci_gpu(
    root: Path,
    addr: str,
    driver: str,
    vendor: str | None = None,
    device: str | None = None,
    vram: str | None = None,
    render: str = "renderD128",
) -> None:
    dev = root / f"sys/devices/pci0000:00/{addr}"
    (root / f"sys/bus/pci/drivers/{driver}").mkdir(parents=True)
    dev.mkdir(parents=True)
    (dev / "driver").symlink_to(root / f"sys/bus/pci/drivers/{driver}")
    if vendor:
        (dev / "vendor").write_text(f"{vendor}\n")
    if device:
        (dev / "device").write_text(f"{device}\n")
    if vram:
        (dev / "mem_info_vram_total").write_text(f"{vram}\n")
    node = root / f"sys/class/drm/{render}"
    node.mkdir(parents=True)
    (node / "device").symlink_to(dev)


def make_platform_gpu(root: Path, plat: str, driver: str) -> None:
    dev = root / f"sys/devices/platform/{plat}"
    (root / f"sys/bus/platform/drivers/{driver}").mkdir(parents=True)
    dev.mkdir(parents=True)
    (dev / "driver").symlink_to(root / f"sys/bus/platform/drivers/{driver}")
    render = root / "sys/class/drm/renderD129"
    render.mkdir(parents=True)
    (render / "device").symlink_to(dev)


def make_accel(root: Path, driver: str) -> None:
    dev = root / "sys/devices/platform/accel-dev"
    (root / f"sys/bus/platform/drivers/{driver}").mkdir(parents=True)
    dev.mkdir(parents=True)
    (dev / "driver").symlink_to(root / f"sys/bus/platform/drivers/{driver}")
    accel = root / "sys/class/accel/accel0"
    accel.mkdir(parents=True)
    (accel / "device").symlink_to(dev)


def make_linux_base(root: Path, cpu_model: str = "Test CPU 9000") -> None:
    (root / "proc").mkdir()
    (root / "proc/meminfo").write_text("MemTotal:       32614400 kB\nOther: 1\n")
    (root / "proc/cpuinfo").write_text(f"model name\t: {cpu_model}\nflags\t: fpu\n")


def probe(root: Path, outputs: dict[tuple[str, ...], str], system: str = "linux"):
    return probe_host(
        system=system,
        root=root,
        run=fake_run(outputs),
        now=lambda: datetime.fromisoformat(NOW),
    )


def test_an_unplugged_render_node_does_not_add_a_phantom_gpu(tmp_path):
    make_linux_base(tmp_path)
    make_pci_gpu(tmp_path, "0000:01:00.0", "amdgpu", vendor="0x1002")
    gone = tmp_path / "sys/class/drm/renderD129"
    gone.mkdir()
    (gone / "device").symlink_to(tmp_path / "sys/devices/unplugged")
    (gpu,) = probe(tmp_path, {}).accelerators
    assert gpu.bus == "0000:01:00.0"


def test_removed_accel_node_does_not_pollute_the_next_inventory(tmp_path):
    make_linux_base(tmp_path)
    make_pci_gpu(tmp_path, "0000:01:00.0", "amdgpu", vendor="0x1002")
    make_accel(tmp_path, "ane_t6021")

    def run(argv):
        if argv[0] == "nvidia-smi":
            raise subprocess.TimeoutExpired(argv, 2)
        raise FileNotFoundError(argv[0])

    def inventory():
        return probe_host(system="linux", root=tmp_path, run=run)

    before = inventory()
    assert [(dev.kind, dev.vendor) for dev in before.accelerators] == [
        ("gpu", "amd"), ("npu", "apple"),
    ]
    # During hot-unplug the class directory can outlive its device link target.
    device = tmp_path / "sys/devices/platform/accel-dev"
    (device / "driver").unlink()
    device.rmdir()
    after = inventory()
    assert after.accelerators == before.accelerators[:1]
    assert hardware_signature(after) != hardware_signature(before)

    node = tmp_path / "sys/class/accel/accel0"
    (node / "device").unlink()
    node.rmdir()
    assert hardware_signature(after) == hardware_signature(inventory())


def test_two_render_nodes_for_one_device_do_not_add_a_second_gpu(tmp_path):
    make_linux_base(tmp_path)
    make_pci_gpu(tmp_path, "0000:01:00.0", "amdgpu", vendor="0x1002", device="0x7550")
    alias = tmp_path / "sys/class/drm/renderD129"
    alias.mkdir()
    (alias / "device").symlink_to("../renderD128/device")
    make_pci_gpu(tmp_path, "0000:02:00.0", "amdgpu-alt", vendor="0x1002", device="0x7550", render="renderD130")
    gpus = probe(tmp_path, {}).accelerators
    assert [(gpu.bus, gpu.pci_id) for gpu in gpus] == [
        ("0000:01:00.0", "1002:7550"), ("0000:02:00.0", "1002:7550")]


def test_linux_apple_silicon_laptop(tmp_path: Path):
    root = tmp_path
    make_linux_base(root)
    # Apple SoC GPU under the Omarchy M kernel's DRM driver; Mesa reports a Khronos vendor id, not a PCI one
    make_platform_gpu(root, "406400000.gpu", "aurora")
    # Intel B60 eGPU matched by Vulkan PCI ids
    make_pci_gpu(root, "0000:01:00.0", "xe", vendor="0x8086", device="0xe211")
    # NVIDIA RTX 5060 Ti eGPU in domain 0001
    make_pci_gpu(root, "0001:09:00.0", "nvidia", vendor="0x10de", device="0x2f16", render="renderD130")
    # ANE
    make_accel(root, "ane_t6021")

    outputs = {
        ("nvidia-smi", "--query-gpu=pci.bus_id,name,memory.total,driver_version", "--format=csv,noheader,nounits"): (
            "00000001:09:00.0, NVIDIA GeForce RTX 5060 Ti, 16311, 580.105.08\n"
        ),
        ("nvidia-smi", "--query-gpu=pci.bus_id,compute_cap", "--format=csv,noheader,nounits"): (
            "00000001:09:00.0, 12.0\n"
        ),
        ("vulkaninfo", "--summary"): (
            "Devices:\n"
            "========\n"
            "GPU0:\n"
            "\tapiVersion         = 1.4.305\n"
            "\tdriverVersion      = 25.0.99\n"
            "\tvendorID           = 0x8086\n"
            "\tdeviceID           = 0xe211\n"
            "\tdeviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n"
            "\tdeviceName         = Intel(R) Graphics (BMG G21)\n"
            "\tdriverID           = DRIVER_ID_INTEL_OPEN_SOURCE_MESA\n"
            "\tdriverName         = Intel open-source Mesa driver\n"
            "\tdriverInfo         = Mesa 25.1.0-devel\n"
            "GPU1:\n"
            "\tvendorID           = 0x10005\n"
            "\tdeviceID           = 0x6001\n"
            "\tdeviceType         = PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU\n"
            "\tdeviceName         = Apple M1 Max (G13C C0)\n"
            "\tdriverName         = Borealis\n"
            "\tdriverInfo         = Mesa 26.3.0-devel, Borealis\n"
        ),
    }
    inv = probe(root, outputs)

    assert inv.cpu_model == "Test CPU 9000"
    assert inv.ram_bytes == 32614400 * 1024
    assert len(inv.accelerators) == 4

    apple, intel, nv, ane = inv.accelerators
    assert apple == Accelerator(
        kind="gpu",
        vendor="apple",
        name="Apple M1 Max (G13C C0)",
        driver="aurora",
        driver_version="Mesa 26.3.0-devel, Borealis",
        dedicated_memory_bytes=None,
        unified_memory=True,
        bus="406400000.gpu",
        sources=("sysfs", "vulkan"),
    )
    assert intel == Accelerator(
        kind="gpu",
        vendor="intel",
        name="Intel(R) Graphics (BMG G21)",
        driver="xe",
        driver_version="Mesa 25.1.0-devel",
        dedicated_memory_bytes=None,
        unified_memory=False,
        bus="0000:01:00.0",
        pci_id="8086:e211",
        sources=("sysfs", "vulkan"),
    )
    assert nv == Accelerator(
        kind="gpu",
        vendor="nvidia",
        name="NVIDIA GeForce RTX 5060 Ti",
        driver="nvidia",
        driver_version="580.105.08",
        dedicated_memory_bytes=16311 * 1024**2,
        unified_memory=None,
        bus="0001:09:00.0",
        pci_id="10de:2f16",
        sources=("sysfs", "nvidia-smi"),
        compute_capability="12.0",
    )
    assert ane == Accelerator(
        kind="npu",
        vendor="apple",
        name="Apple Neural Engine",
        driver="ane_t6021",
        unified_memory=True,
        bus="accel-dev",
        sources=("sysfs",),
    )
    assert inv.notes == ()


def test_linux_gb10_na_memory(tmp_path: Path):
    root = tmp_path
    make_linux_base(root)
    make_pci_gpu(root, "0000:01:00.0", "nvidia", vendor="0x10de", device="0x0000")
    outputs = {
        ("nvidia-smi", "--query-gpu=pci.bus_id,name,memory.total,driver_version", "--format=csv,noheader,nounits"): (
            "00000000:01:00.0, NVIDIA GB10, [N/A], 580.95.05\n"
        ),
        # GB10 reports 12.1 (read on a GB10 host, 2026-12-16).
        ("nvidia-smi", "--query-gpu=pci.bus_id,compute_cap", "--format=csv,noheader,nounits"): (
            "00000000:01:00.0, 12.1\n"
        ),
    }
    inv = probe(root, outputs)
    (gpu,) = inv.accelerators
    assert gpu.compute_capability == "12.1"
    assert gpu.name == "NVIDIA GB10"
    assert gpu.vendor == "nvidia"
    assert gpu.dedicated_memory_bytes is None
    assert gpu.unified_memory is None
    assert gpu.driver_version == "580.95.05"
    assert gpu.sources == ("sysfs", "nvidia-smi")


def test_linux_no_gpu_all_tools_missing(tmp_path: Path):
    root = tmp_path
    make_linux_base(root)
    inv = probe(root, {})
    assert inv.accelerators == ()
    assert inv.notes == ("nvidia-smi: not installed", "vulkaninfo: not installed")
    assert inv.cpu_model == "Test CPU 9000"
    assert inv.ram_bytes == 32614400 * 1024


def test_macos_apple_silicon(tmp_path: Path):
    outputs = {
        ("sysctl", "-n", "machdep.cpu.brand_string"): "Apple M1 Ultra\n",
        ("sysctl", "-n", "hw.memsize"): "107374182400\n",
        ("sysctl", "-n", "hw.optional.arm64"): "1\n",
        ("system_profiler", "SPDisplaysDataType", "-json"): json.dumps(
            {
                "SPDisplaysDataType": [
                    {
                        "_name": "Apple M1 Ultra",
                        "sppci_model": "Apple M1 Ultra",
                        "sppci_cores": "64",
                        "spdisplays_mtlgpufamilysupport": "spdisplays_metal3",
                        "spdisplays_vendor": "sppci_vendor_Apple",
                    }
                ]
            }
        ),
    }
    inv = probe(tmp_path, outputs, system="darwin")
    gpu, ane = inv.accelerators
    assert gpu == Accelerator(
        kind="gpu",
        vendor="apple",
        name="Apple M1 Ultra GPU (64-core)",
        driver="metal",
        driver_version="Metal 3",
        dedicated_memory_bytes=None,
        unified_memory=True,
        sources=("system_profiler",),
        cores=64,
    )
    assert ane == Accelerator(
        kind="npu",
        vendor="apple",
        name="Apple Neural Engine",
        driver="coreml",
        unified_memory=True,
        sources=("sysctl",),
    )
    assert inv.cpu_model == "Apple M1 Ultra"
    assert inv.ram_bytes == 107374182400
    assert inv.os == "darwin"


@pytest.mark.parametrize("report", [
    "not json", "[]", "null", "7", "{}", '{"SPDisplaysDataType": null}',
    '{"SPDisplaysDataType": {"sppci_model": "x"}}', '{"SPDisplaysDataType": ["x", null]}',
])
def test_a_macos_display_report_of_another_shape_is_a_note_and_the_rest_is_kept(tmp_path: Path, report):
    inv = probe(tmp_path, {
        ("sysctl", "-n", "machdep.cpu.brand_string"): "Apple M1 Ultra\n",
        ("sysctl", "-n", "hw.memsize"): "107374182400\n",
        ("sysctl", "-n", "hw.optional.arm64"): "1\n",
        ("system_profiler", "SPDisplaysDataType", "-json"): report,
    }, system="darwin")
    assert inv.notes == ("system_profiler: unparseable output",)
    assert [a.name for a in inv.accelerators] == ["Apple Neural Engine"] and inv.ram_bytes == 107374182400


def test_one_unreadable_macos_display_does_not_hide_the_others(tmp_path: Path):
    displays = ["x", {"sppci_model": "Apple M9 Max", "sppci_cores": 40, "spdisplays_vendor": None,
                      "spdisplays_mtlgpufamilysupport": ["spdisplays_metal4"]}]
    report = json.dumps({"SPDisplaysDataType": displays})
    inv = probe(tmp_path, {("system_profiler", "SPDisplaysDataType", "-json"): report}, "darwin")
    (gpu,) = inv.accelerators
    assert (gpu.name, gpu.vendor, gpu.cores, gpu.driver_version) == ("Apple M9 Max GPU (40-core)", "apple", 40, None)
    assert "system_profiler: unparseable output" in inv.notes


def test_a_driver_that_cannot_report_compute_capability_keeps_the_rest(tmp_path: Path):
    make_linux_base(tmp_path)
    make_pci_gpu(tmp_path, "0000:01:00.0", "nvidia", vendor="0x10de", device="0x2204")
    base = ("nvidia-smi", "--query-gpu=pci.bus_id,name,memory.total,driver_version", "--format=csv,noheader,nounits")
    inv = probe(tmp_path, {base: "00000000:01:00.0, NVIDIA GeForce RTX 3090, 24576, 470.256.02\n"})
    (gpu,) = inv.accelerators
    assert (gpu.dedicated_memory_bytes, gpu.compute_capability) == (24576 * 2**20, None)
    assert "nvidia-smi: compute capability unreported" in inv.notes


def test_unsupported_os(tmp_path: Path):
    inv = probe(tmp_path, {}, system="plan9")
    assert inv.accelerators == ()
    assert inv.notes == ("unsupported os: plan9",)
    assert inv.os == "plan9"


def test_run_command_missing_tool_raises():
    with pytest.raises(FileNotFoundError):
        run_command(["no-such-tool-xyz", "--version"])
    with pytest.raises(subprocess.CalledProcessError):
        run_command(["false"])


def test_run_command_reads_output_that_is_not_utf8():
    assert run_command(["printf", r"\256 GPU"]) == "\N{REPLACEMENT CHARACTER} GPU"


NVIDIA_FREE = ("nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits")
MEMINFO = "MemTotal:       32614400 kB\nMemFree:  100 kB\nMemAvailable:    8388608 kB\n"


def free_memory(root: Path, outputs, system: str = "linux", meminfo: str = MEMINFO):
    root.mkdir(exist_ok=True)
    make_linux_base(root)
    (root / "proc/meminfo").write_text(meminfo)
    return free_model_memory(system=system, root=root, run=fake_run(outputs))


def test_windows_inventory_and_free_memory(tmp_path, monkeypatch):
    import ctypes
    import platform
    from types import SimpleNamespace

    from hccomposer.hardware import NVIDIA_SMI_CC, NVIDIA_SMI_QUERY

    def memory_status(ptr):
        assert ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint32))[0] == 64
        fields = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint64))
        fields[1], fields[2] = 32 << 30, 13 << 30
        return 1

    kernel = SimpleNamespace(GlobalMemoryStatusEx=memory_status)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32=kernel), raising=False)
    monkeypatch.setattr(platform, "processor", lambda: "Ryzen")
    outputs = {
        ("nvidia-smi", *NVIDIA_SMI_QUERY): "00000000:01:00.0, NVIDIA GeForce RTX 4070 Ti, 12288, 576.02",
        ("nvidia-smi", *NVIDIA_SMI_CC): "00000000:01:00.0, 8.9",
        NVIDIA_FREE: "4096\n8192\n",
    }
    host = probe(tmp_path, outputs, "windows")
    assert host.cpu_model == "Ryzen" and host.ram_bytes == 32 << 30
    gpu, = host.accelerators
    assert gpu.name == "NVIDIA GeForce RTX 4070 Ti" and gpu.compute_capability == "8.9"
    assert gpu.dedicated_memory_bytes == 12 << 30
    assert free_model_memory(system="windows", run=fake_run(outputs)) == 8 << 30
    for rows in ({}, {NVIDIA_FREE: "[N/A]"}):
        assert free_model_memory(system="windows", run=fake_run(rows)) == 13 << 30

    assert free_model_memory(system="windows", run=fake_run({NVIDIA_FREE: "256 ERR"})) is None
    kernel.GlobalMemoryStatusEx = lambda ptr: 0
    monkeypatch.setattr(platform, "processor", lambda: "")
    monkeypatch.setenv("PROCESSOR_IDENTIFIER", "AMD64")
    fallback = probe(tmp_path, {}, "windows")
    assert fallback.ram_bytes is None and fallback.cpu_model == "AMD64"
    assert free_model_memory(system="windows", run=fake_run({})) is None


def test_free_memory_without_a_gpu_is_mem_available(tmp_path: Path):
    assert free_memory(tmp_path, {}) == 8388608 * 1024


def test_free_memory_on_nvidia_is_the_emptiest_gpu(tmp_path: Path):
    make_pci_gpu(tmp_path, "0000:01:00.0", "nvidia", vendor="0x10de", device="0x2b85")
    assert free_memory(tmp_path, {NVIDIA_FREE: "1200\n20000\n"}) == 20000 * 2**20


@pytest.mark.parametrize("rows", [None, " \n"], ids=["tool-missing", "empty-report"])
def test_no_nvidia_report_does_not_count_host_ram_as_gpu_memory(tmp_path, rows):
    # The NVIDIA driver does not publish mem_info_vram_total in DRM sysfs.
    make_pci_gpu(tmp_path, "0000:01:00.0", "nvidia", vendor="0x10de", device="0x2b85")
    assert free_memory(tmp_path, {} if rows is None else {NVIDIA_FREE: rows}) is None


@pytest.mark.parametrize("rows", ["[N/A]\n20000\n", "20000\n[N/A]\n"])
def test_unified_nvidia_does_not_hide_the_discrete_pool(tmp_path, rows):
    assert free_memory(tmp_path, {NVIDIA_FREE: rows}) == 20000 * 2**20


@pytest.mark.parametrize(("nvidia", "expected"), [(1024, 12), (16384, 16)])
def test_free_memory_compares_pools_across_vendors(tmp_path, nvidia, expected):
    addr = "0000:03:00.0"
    make_pci_gpu(tmp_path, addr, "amdgpu", vendor="0x1002", vram=str(16 << 30))
    (tmp_path / f"sys/devices/pci0000:00/{addr}/mem_info_vram_used").write_text(str(4 << 30))
    assert free_memory(tmp_path, {NVIDIA_FREE: str(nvidia)}) == expected << 30


def test_free_memory_on_unified_nvidia_is_mem_available(tmp_path: Path):
    # GB10 prints [N/A] for GPU memory: the model lands in system RAM.
    make_pci_gpu(tmp_path, "0000:01:00.0", "nvidia", vendor="0x10de", device="0x0000")
    assert free_memory(tmp_path, {NVIDIA_FREE: "[N/A]\n"}) == 8388608 * 1024


def test_free_memory_is_unknown_rather_than_guessed(tmp_path: Path):
    def failing(argv):
        raise subprocess.CalledProcessError(9, argv)

    make_linux_base(tmp_path)
    (tmp_path / "proc/meminfo").write_text(MEMINFO)
    assert free_model_memory(system="linux", root=tmp_path, run=failing) is None
    assert free_memory(tmp_path / "mac", {}, system="darwin") is None
    assert free_memory(tmp_path / "old", {}, meminfo="MemTotal: 1 kB\n") is None
    assert free_memory(tmp_path / "odd", {NVIDIA_FREE: "1200\nERR!\n"}) is None
    # AMD reports its own VRAM pool, which MemAvailable says nothing about.
    amd = tmp_path / "amd"
    make_pci_gpu(amd, "0000:03:00.0", "amdgpu", vendor="0x1002", device="0x7550", vram="17163091968")
    assert free_memory(amd, {}) is None


@pytest.mark.parametrize("broken", [
    PermissionError(13, "Permission denied"),
    OSError(8, "Exec format error"),  # a binary for another CPU
])
def test_a_tool_that_cannot_start_does_not_stop_the_probe(tmp_path: Path, broken):
    def run(argv):
        raise broken

    make_linux_base(tmp_path)
    (tmp_path / "proc/meminfo").write_text(MEMINFO)
    inv = probe_host(system="linux", root=tmp_path, run=run)
    assert inv.cpu_model == "Test CPU 9000"
    assert inv.notes == (f"nvidia-smi: {broken.strerror}", f"vulkaninfo: {broken.strerror}")
    # The tool is there, so a GPU may be too: host memory would be a guess.
    assert free_model_memory(system="linux", root=tmp_path, run=run) is None


def test_a_malformed_kfd_properties_file_does_not_stop_the_probe(tmp_path: Path):
    # A value-less key with a trailing space ("domain "), or a half-written
    # properties file, reads as no answer for that node, not as a crash.
    make_linux_base(tmp_path)
    make_pci_gpu(tmp_path, "0000:03:00.0", "amdgpu", vendor="0x1002", device="0x7550")
    nodes = tmp_path / "sys/class/kfd/kfd/topology/nodes/0"
    nodes.mkdir(parents=True)
    (nodes / "properties").write_text(
        "domain \nlocation_id  \n   \ngarbage \ndomain 0\ngfx_target_version 120001\nlocation_id 768\n"
    )
    inv = probe(tmp_path, {})
    (gpu,) = [a for a in inv.accelerators if a.kind == "gpu"]
    assert gpu.gfx_target == "gfx1201"
    assert gpu.bus == "0000:03:00.0"


def test_a_truncated_vulkan_block_invents_no_gpu(tmp_path: Path):
    # "GPU0:" with no facts under it is not a device; GPU1 beside it is kept whole.
    make_linux_base(tmp_path)
    summary = (
        "Devices:\n========\nGPU0:\nGPU1:\n"
        "\tvendorID = 0x8086\n\tdeviceID = 0xe211\n"
        "\tdeviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n"
        "\tdeviceName = Intel(R) Graphics (BMG G21)\n\tdriverName = d\n\tdriverInfo = Mesa 25.0\n"
    )
    inv = probe(tmp_path, {("vulkaninfo", "--summary"): summary})
    (intel,) = inv.accelerators
    assert intel.name == "Intel(R) Graphics (BMG G21)"
    assert intel.vendor == "intel"
    assert intel.sources == ("vulkan",)


def test_vulkan_keys_that_lost_their_tabs_are_still_read(tmp_path: Path):
    # vulkaninfo prints tabs; output that came back space-indented (a filter, a
    # relay) must not turn every GPU into a nameless phantom device.
    make_linux_base(tmp_path)
    summary = (
        "Devices:\n========\nGPU0:\n"
        "    vendorID = 0x8086\n    deviceID = 0xe211\n"
        "    deviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n"
        "    deviceName = Intel(R) Graphics (BMG G21)\n"
        "    driverName = d\n    driverInfo = Mesa 25.0\n"
    )
    inv = probe(tmp_path, {("vulkaninfo", "--summary"): summary})
    (intel,) = inv.accelerators
    assert intel.name == "Intel(R) Graphics (BMG G21)"
    assert intel.vendor == "intel"
    assert intel.driver_version == "Mesa 25.0"
    assert intel.unified_memory is False


def test_vulkan_pci_vendor_wins_over_the_device_name(tmp_path: Path):
    make_linux_base(tmp_path)
    name = "Apple Catalog Alias"
    outputs = {
        ("nvidia-smi", *NVIDIA_SMI_QUERY): f"0000:01:00.0, {name}, 1024, 580.1",
        ("vulkaninfo", "--summary"): (
            "Devices:\nGPU0:\n"
            f"\tdeviceName = {name}\n"
            "\tvendorID = 0x1002\n\tdeviceID = 0x7550\n"
            "\tdeviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n"
        ),
    }
    accelerators = probe(tmp_path, outputs).accelerators
    assert len(accelerators) == 2
    by_vendor = {gpu.vendor: gpu for gpu in accelerators}
    assert by_vendor["nvidia"].sources == ("nvidia-smi",)
    assert (by_vendor["amd"].sources, by_vendor["amd"].pci_id) == (("vulkan",), "1002:7550")


def test_a_malformed_meminfo_reads_unknown_rather_than_crashing(tmp_path: Path):
    # A truncated or non-numeric MemTotal/MemAvailable (a fake root, a chroot, a
    # container without procfs mounted) reads as unknown, like every other
    # unparseable input here; it must not crash the probe or the free-memory check.
    make_linux_base(tmp_path)
    (tmp_path / "proc/meminfo").write_text("MemTotal:\nMemAvailable:\n")
    inv = probe(tmp_path, {})
    assert inv.ram_bytes is None
    assert inv.accelerators == ()
    assert free_memory(tmp_path / "no-value", {}, meminfo="MemTotal: 32614400 kB\nMemAvailable:\n") is None
    assert free_memory(tmp_path / "not-a-number", {}, meminfo="MemTotal: lots kB\n") is None
    assert free_memory(tmp_path / "both", {}, meminfo="MemTotal:\nMemAvailable: eight kB\n") is None


def test_free_memory_on_amd_is_vram_total_minus_used(tmp_path: Path):
    amd = tmp_path / "amd"
    make_pci_gpu(amd, "0000:03:00.0", "amdgpu", vendor="0x1002", device="0x7550", vram="17163091968")
    dev = amd / "sys/devices/pci0000:00/0000:03:00.0"
    (dev / "mem_info_vram_used").write_text("8589934592\n")
    assert free_memory(amd, {}) == (17163091968 - 8589934592)


def test_free_memory_on_darwin_is_reclaimable_pages(tmp_path: Path):
    stats = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
             "Pages free:                              100.\n"
             "Pages active:                           900.\n"
             "Pages inactive:                         200.\n"
             "Pages speculative:                       50.\n"
             "Pages purgeable:                         25.\n"
             "Pages wired down:                      1000.\n")
    out = {("vm_stat",): stats, ("sysctl", "-n", "hw.pagesize"): "16384\n"}
    mac = tmp_path / "mac"
    mac.mkdir()
    assert free_model_memory(system="darwin", root=mac, run=fake_run(out)) == (100 + 200 + 50 + 25) * 16384
    # No vm_stat answer: unknown, never a guess.
    assert free_model_memory(system="darwin", root=mac, run=fake_run({})) is None


@pytest.mark.parametrize(("stats", "expected"), [
    ("", None),
    ("Pages free: 10.\nPages speculative: 50.\nPages purgeable: 25.\n", None),
    ("Pages free: 10.\nPages inactive: -1.\nPages speculative: 50.\nPages purgeable: 25.\n", None),
    ("Pages free: 10.\nPages inactive: ?.\nPages speculative: 50.\nPages purgeable: 25.\n", None),
    ("Pages free: 10.\nPages free: 10.\nPages inactive: 10.\nPages speculative: 50.\nPages purgeable: 25.\n", None),
    ("Pages free: 0.\nPages inactive: 0.\nPages speculative: 0.\nPages purgeable: 0.\n", 0),
], ids=["empty", "partial", "negative", "nonnumeric", "duplicate", "zero"])
def test_darwin_memory_requires_a_complete_measurement(stats, expected):
    run = fake_run({("vm_stat",): stats, ("sysctl", "-n", "hw.pagesize"): "16384\n"})
    assert free_model_memory(system="darwin", run=run) == expected


def test_m6_ane_driver_is_an_apple_npu(tmp_path: Path):
    # The M6 binds its Neural Engine to `ane_h18` (read from
    # /sys/class/accel/accel{0,1}/device/driver on the M6 mini, kernel
    # 7.3.0-m6-union+). A driver this table does not know is reported as an
    # unknown vendor, which makes has_ane False on the one machine the
    # conductor's ANE path exists for.
    make_linux_base(tmp_path)
    make_accel(tmp_path, "ane_h18")
    inv = probe(tmp_path, {})
    (ane,) = inv.accelerators
    assert ane.kind == "npu"
    assert ane.vendor == "apple"


def test_strix_halo_is_identified_without_inventing_a_memory_pool(tmp_path: Path):
    # Values from a Strix Halo Linux host: the iGPU and XDNA are headless, with no Vulkan report.
    make_linux_base(tmp_path)
    make_pci_gpu(tmp_path, "0000:c1:00.0", "amdgpu", "0x1002", "0x1586", vram="536870912")
    node = tmp_path / "sys/class/kfd/kfd/topology/nodes/0"
    node.mkdir(parents=True)
    (node / "properties").write_text("gfx_target_version 110501\nlocation_id 49408\ndomain 0\n")
    make_accel(tmp_path, "amdxdna")
    npu_device = tmp_path / "sys/devices/platform/accel-dev"
    (npu_device / "vbnv").write_text("NPU Strix Halo\n")
    (npu_device / "fw_version").write_text("1.1.2.65\n")  # firmware, not the driver version
    # GTT is explicitly not used as a capacity: it is a window into the unified pool, not another pool.
    (tmp_path / "sys/devices/pci0000:00/0000:c1:00.0/mem_info_gtt_total").write_text("137438953472\n")

    gpu, npu = probe(tmp_path, {}).accelerators
    assert gpu == Accelerator(
        kind="gpu", vendor="amd", name="amd amdgpu GPU", driver="amdgpu",
        dedicated_memory_bytes=536870912, unified_memory=True, bus="0000:c1:00.0",
        pci_id="1002:1586", sources=("sysfs",), gfx_target="gfx1151",
    )
    assert npu == Accelerator(
        kind="npu", vendor="amd", name="NPU Strix Halo", driver="amdxdna",
        unified_memory=True, bus="accel-dev", sources=("sysfs",),
    )
    assert npu.driver_version is None


@pytest.mark.parametrize("vbnv", [None, "NPU Strix Halo Pro", "NPU Phoenix", ""])
def test_an_unknown_xdna_label_keeps_the_generic_npu_name(tmp_path: Path, vbnv):
    make_linux_base(tmp_path)
    make_accel(tmp_path, "amdxdna")
    if vbnv is not None:
        (tmp_path / "sys/devices/platform/accel-dev/vbnv").write_text(f"{vbnv}\n")
    (npu,) = probe(tmp_path, {}).accelerators
    assert npu.name == "AMD XDNA NPU"
    assert npu.driver_version is None


@pytest.mark.parametrize(("device_id", "gfx_target_version", "gfx_target"), [
    ("0x7550", 120001, "gfx1201"),  # a discrete card: neither half of the match
    ("0x1586", 120001, "gfx1201"),  # the Strix Halo id alone, on another target
    ("0x7550", 110501, "gfx1151"),  # the Strix Halo target alone, on another id
], ids=["discrete-card", "id-only", "target-only"])
def test_an_unrelated_amd_gpu_is_not_marked_unified(tmp_path: Path, device_id, gfx_target_version, gfx_target):
    # The match is a conjunction: either half by itself must not mark a card unified.
    make_linux_base(tmp_path)
    make_pci_gpu(tmp_path, "0000:03:00.0", "amdgpu", "0x1002", device_id, vram=str(32 << 30))
    node = tmp_path / "sys/class/kfd/kfd/topology/nodes/0"
    node.mkdir(parents=True)
    (node / "properties").write_text(f"gfx_target_version {gfx_target_version}\nlocation_id 768\ndomain 0\n")
    (gpu,) = probe(tmp_path, {}).accelerators
    assert gpu.gfx_target == gfx_target
    assert gpu.unified_memory is None
    assert gpu.dedicated_memory_bytes == 32 << 30


def test_isa_comes_from_compute_capability_or_the_gfx_target():
    assert Accelerator(kind="gpu", vendor="nvidia", name="x", driver="nvidia", unified_memory=False,
                       sources=("pci",), compute_capability="8.6").isa == "sm_86"
    assert Accelerator(kind="gpu", vendor="amd", name="x", driver="amdgpu", unified_memory=False,
                       sources=("pci",), gfx_target="gfx1201").isa == "gfx1201"
    assert Accelerator(kind="gpu", vendor="intel", name="x", driver="i915",
                       unified_memory=False, sources=("pci",)).isa == ""


def test_run_tool_notes_a_timeout_and_an_exit_code_and_answers_empty():
    notes: list[str] = []

    def times_out(argv):
        raise subprocess.TimeoutExpired(argv[0], 5)

    assert _run_tool(times_out, notes, "nvidia-smi", "-x") == ""
    assert notes == ["nvidia-smi: timed out"]

    notes.clear()

    def exits(argv):
        raise subprocess.CalledProcessError(2, argv[0])

    assert _run_tool(exits, notes, "vulkaninfo", "--summary") == ""
    assert notes == ["vulkaninfo: exit 2"]


def test_hex_ids_that_cannot_be_read_name_no_pci_id():
    assert _hex("0x10DE") == 0x10DE
    assert _hex("nope") is None and _hex("") is None and _hex(None) is None


def test_a_meminfo_total_without_a_number_reads_unknown(tmp_path):
    proc = tmp_path / "proc"
    proc.mkdir()
    (proc / "meminfo").write_text("MemTotal: notanumber kB\n")
    assert _meminfo_ram(tmp_path) is None
    (proc / "meminfo").write_text("MemTotal:\n")
    assert _meminfo_ram(tmp_path) is None
    (proc / "meminfo").write_text("MemTotal: 2048 kB\n")
    assert _meminfo_ram(tmp_path) == 2048 * 1024


def test_cpu_model_falls_back_to_the_devicetree_and_strips_its_nul(tmp_path):
    dtree = tmp_path / "sys/firmware/devicetree/base"
    dtree.mkdir(parents=True)
    (dtree / "model").write_text("Acme single-board\x00")
    assert _cpu_model(tmp_path) == "Acme single-board"
    assert _cpu_model(tmp_path / "nowhere") is None


def test_a_ragged_nvidia_smi_row_and_a_vulkan_cpu_device_are_skipped(tmp_path):
    def run(argv):
        key = tuple(argv)
        if key == ("nvidia-smi", "--query-gpu=pci.bus_id,name,memory.total,driver_version",
                   "--format=csv,noheader,nounits"):
            return "00000000:01:00.0, Test GPU, 24576, 555.85\nragged row, only two, fields\n"
        if key == ("vulkaninfo", "--summary"):
            return json.dumps({"GPU": [
                {"deviceName": "Test GPU", "deviceType": "PHYSICAL_DEVICE_TYPE_DISCRETE_GPU",
                 "vendorID": 4318, "deviceID": 102},
                {"deviceName": "llvmpipe", "deviceType": "PHYSICAL_DEVICE_TYPE_CPU",
                 "vendorID": 4098, "deviceID": 1},
            ]})
        raise FileNotFoundError(argv[0])

    inv = probe_host(system="linux", root=tmp_path, run=run)
    assert [a.name for a in inv.accelerators] == ["Test GPU"]  # llvmpipe is software: no accelerator
    assert inv.accelerators[0].bus == "00000000:01:00.0"


def test_a_macos_system_profiler_that_cannot_be_parsed_names_it_and_keeps_the_ane(tmp_path):
    def run(argv):
        key = tuple(argv)
        if key == ("system_profiler", "SPDisplaysDataType", "-json"):
            return "{broken json"
        if key == ("sysctl", "-n", "hw.optional.arm64"):
            return "1\n"
        raise FileNotFoundError(argv[0])

    inv = probe_host(system="darwin", root=tmp_path, run=run)
    assert "system_profiler: unparseable output" in inv.notes
    assert [a.name for a in inv.accelerators] == ["Apple Neural Engine"]


def test_free_memory_on_an_unknown_system_and_unreadable_darwin_pages_is_none(tmp_path):
    mac = tmp_path / "mac"
    mac.mkdir()

    def broken_pagesize(argv):
        key = tuple(argv)
        if key == ("sysctl", "-n", "hw.pagesize"):
            return "0\n"
        raise FileNotFoundError(argv[0])

    assert free_model_memory(system="sunos", root=mac, run=broken_pagesize) is None
    assert free_model_memory(system="darwin", root=mac, run=broken_pagesize) is None


def make_usb_device(
    root: Path,
    port: str,
    *,
    vendor: str,
    product_id: str,
    busnum: str = "2",
    devnum: str = "5",
    speed: str = "10000",
    product: str | None = None,
) -> Path:
    dev = root / "sys/bus/usb/devices" / port
    dev.mkdir(parents=True, exist_ok=True)
    (dev / "idVendor").write_text(f"{vendor}\n")
    (dev / "idProduct").write_text(f"{product_id}\n")
    (dev / "busnum").write_text(f"{busnum}\n")
    (dev / "devnum").write_text(f"{devnum}\n")
    (dev / "speed").write_text(f"{speed}\n")
    if product is not None:
        (dev / "product").write_text(f"{product}\n")
    return dev


@pytest.mark.parametrize("arch", ["aarch64", "x86_64"])
def test_hailo_usb_npu_discovered_on_arm_and_x86_linux(tmp_path: Path, monkeypatch, arch: str):
    make_linux_base(tmp_path)
    monkeypatch.setattr("hccomposer.hardware.platform.machine", lambda: arch)
    # Root hub and unrelated USB device must be ignored.
    make_usb_device(tmp_path, "usb2", vendor="1d6b", product_id="0003", product="xHCI Host Controller")
    make_usb_device(tmp_path, "2-1", vendor="046d", product_id="c52b", product="USB Receiver")
    # Operational ASUS UGen300 (Hailo-10H USB) + interface child directory (ignored).
    make_usb_device(tmp_path, "2-3", vendor="0b05", product_id="1d6f", busnum="2", devnum="5",
                    speed="10000", product="UGen300")
    (tmp_path / "sys/bus/usb/devices/2-3:1.0").mkdir()

    inv = probe(tmp_path, {})
    assert inv.machine == arch
    (npu,) = [a for a in inv.accelerators if a.kind == "npu"]
    assert npu.vendor == "hailo"
    assert npu.driver == "hailo-usb"
    assert npu.bus == "usb/002:005"
    assert npu.pci_id == "0b05:1d6f"
    assert npu.unified_memory is False
    assert "HAILO10H" in npu.name or "Hailo-10H" in npu.name


def test_hailo_usb_distinguishes_loader_vs_operational_and_hot_unplug(tmp_path: Path):
    make_linux_base(tmp_path)
    dev = make_usb_device(tmp_path, "2-3", vendor="0b05", product_id="1d6f", busnum="2", devnum="5",
                          speed="5000", product="UGen300 USB Loader")
    inv_loader = probe(tmp_path, {})
    (loader,) = [a for a in inv_loader.accelerators if a.kind == "npu"]
    assert loader.vendor == "hailo"
    assert loader.driver == "hailo-usb-loader"

    (dev / "product").write_text("UGen300\n")
    inv_op = probe(tmp_path, {})
    (op,) = [a for a in inv_op.accelerators if a.kind == "npu"]
    assert op.driver == "hailo-usb"
    assert hardware_signature(inv_loader) != hardware_signature(inv_op)

    for child in dev.iterdir():
        child.unlink()
    dev.rmdir()
    inv_gone = probe(tmp_path, {})
    assert not [a for a in inv_gone.accelerators if a.kind == "npu"]
