"""Device discovery against a faked sysfs and faked tools. Nothing here touches a GPU."""

import json
import random
import subprocess
from functools import partial
from pathlib import Path

import pytest
from hccomposer import cli, devices
from hccomposer.devices import BusLink, Device, bus_link, discover, find_llama_bench, parse_devices, same_hardware
from hccomposer.hardware import Accelerator, HostInventory, hardware_signature
from hccomposer.recommend import recommendations
from test_hardware import fake_run, make_accel, make_linux_base, make_pci_gpu, probe

BENCH = "/opt/bench/llama-bench"
LIST = (BENCH, "--list-devices")
GEN3_LANE, GEN4_LANE = 8e9 * 128 / 130 / 8, 16e9 * 128 / 130 / 8


def link_step(node: Path, speed: str, width: str, removable: str | None = None) -> None:
    node.mkdir(parents=True, exist_ok=True)
    (node / "max_link_speed").write_text(f"{speed}\n")
    (node / "current_link_speed").write_text("2.5 GT/s PCIe\n")  # idle: must not be read as the link's rate
    (node / "current_link_width").write_text(f"{width}\n")
    if removable:
        (node / "removable").write_text(f"{removable}\n")


def pci_path(root: Path, *steps: tuple) -> str:
    """A chain of PCI devices from the root port down to the GPU, each (address, speed, width[, removable])."""
    node = root / "sys/devices/pci0000:00"
    for address, *facts in steps:
        node = node / address
        link_step(node, *facts)
    by_address = root / "sys/bus/pci/devices"
    by_address.mkdir(parents=True, exist_ok=True)
    (by_address / steps[-1][0]).symlink_to(node)
    return steps[-1][0]


def gpu(name: str, vendor: str = "nvidia", bus: str | None = None, **facts) -> Accelerator:
    return Accelerator("gpu", vendor, name, facts.pop("driver", "drv"), bus=bus, **facts)


def host(*accelerators: Accelerator, notes: tuple[str, ...] = ()) -> HostInventory:
    return HostInventory("h", "linux", "7", "x86_64", "CPU", 8, 64 << 30, accelerators, notes, "now")


def listing(*rows: tuple[str, str, int, int]) -> str:
    return "Available devices:\n" + "".join(f"  {i}: {n} ({t} MiB, {f} MiB free)\n" for i, n, t, f in rows)


def found(inventory: HostInventory, *rows, root: Path = Path("/nonexistent")):
    return discover(inventory=inventory, bench=BENCH, root=root, run=fake_run({LIST: listing(*rows)}))


# ---- what the engine lists ------------------------------------------------------------------------

def test_every_backend_line_is_read_and_a_cpu_library_is_not_a_device():
    got = parse_devices(listing(
        ("CUDA0", "NVIDIA GeForce RTX 3090", 24124, 23806),
        ("ROCm1", "AMD Radeon RX 7900 XTX", 24560, 24000),
        ("Vulkan0", "Intel(R) Arc(tm) B580 Graphics (BMG G21)", 12216, 11900),
        ("MTL0", "Apple M4 Max", 98304, 98000),
        ("BLAS", "OpenBLAS", 0, 0),
    ) + "ggml_vulkan: 1 device\n")
    assert [(d.id, d.backend) for d in got] == [
        ("CUDA0", "CUDA"), ("ROCm1", "ROCm"), ("Vulkan0", "Vulkan"), ("MTL0", "MTL")]
    assert got[2].name == "Intel(R) Arc(tm) B580 Graphics (BMG G21)"
    assert (got[0].total_bytes, got[0].free_bytes) == (24124 * 2**20, 23806 * 2**20)
    assert parse_devices("Available devices:\n  (none)\n") == []


def test_a_gpu_nobody_has_heard_of_is_found_like_any_other(tmp_path):
    """No list of GPUs decides what is used."""
    bus = pci_path(tmp_path, ("0000:00:01.0", "32.0 GT/s PCIe", "16"), ("0000:01:00.0", "32.0 GT/s PCIe", "16"))
    unheard = gpu("Zyx Photon 9900 QX", "unknown", bus)
    (device,) = found(host(unheard), ("Vulkan0", "Zyx Photon 9900 QX", 65536, 65000), root=tmp_path).devices
    assert device.accelerators == (0,) and device.free_bytes == 65000 * 2**20
    assert device.link.detail == "PCIe 32 GT/s x16"


def test_a_tool_that_is_missing_or_fails_is_a_note_and_not_a_crash(monkeypatch):
    card = host(gpu("NVIDIA GeForce RTX 3090"), notes=("vulkaninfo: not installed",))
    monkeypatch.setattr(devices, "find_llama_bench", lambda: None)
    out = discover(inventory=card)
    assert out.devices == () and out.undriven == ()  # nobody was asked, so nothing is called unusable
    assert out.notes[0] == "vulkaninfo: not installed" and "llama-bench not found" in out.notes[1]

    def failing(argv):
        raise subprocess.CalledProcessError(1, argv)

    out = discover(inventory=card, bench=BENCH, run=failing)
    assert "--list-devices failed: CalledProcessError" in out.notes[-1]
    assert out.undriven == ()  # a failed query establishes nothing
    out = discover(inventory=card, bench=BENCH, run=fake_run({LIST: "unexpected tool output\n"}))
    assert out.undriven == () and "no recognizable device list" in out.notes[-1]


@pytest.mark.parametrize("rows", [(), (("CUDA0", "A known GPU", 2048, 1900),)])
def test_an_unreadable_device_row_does_not_imply_a_gpu_is_undriven(rows):
    inventory = host(gpu("A known GPU"), gpu("A second GPU"))
    output = listing(*rows) + "  Vulkan1: A second GPU (memory report unavailable)\n"
    out = discover(inventory=inventory, bench=BENCH, run=fake_run({LIST: output}))
    assert [device.id for device in out.devices] == [row[0] for row in rows]
    assert out.undriven == ()
    assert "unreadable device row" in out.notes[-1]


@pytest.mark.parametrize("total,free", [(2048, 8192), (0, 512)])
def test_an_impossible_memory_row_does_not_admit_or_classify_a_device(total, free):
    inventory = host(gpu("A known GPU"), gpu("A second GPU"))
    output = listing(("CUDA0", "A known GPU", 4096, 3800),
                     ("Vulkan1", "A second GPU", total, free))
    out = discover(inventory=inventory, bench=BENCH, run=fake_run({LIST: output}))
    assert [device.id for device in out.devices] == ["CUDA0"]
    assert out.undriven == ()
    assert "unreadable device row" in out.notes[-1]


def test_a_successful_empty_device_list_reports_installed_accelerators_as_undriven():
    card = gpu("Future eGPU")
    ane = Accelerator("npu", "apple", "Apple Neural Engine", "ane")
    out = found(host(card, ane), ("BLAS", "OpenBLAS", 0, 0))
    assert out.devices == ()
    assert out.undriven == (card.name, ane.name)
    assert "without a GPU backend" in out.notes[-1]


def test_llama_bench_is_looked_for_beside_the_server(tmp_path, monkeypatch):
    build = tmp_path / "build"
    build.mkdir()
    for name in ("llama-server", "llama-bench"):
        (build / name).write_text("#!/bin/sh\n")
        (build / name).chmod(0o755)
    link = tmp_path / "llama-server"
    link.symlink_to(build / "llama-server")
    monkeypatch.setattr(devices, "BUILD_DIRS", ())
    assert find_llama_bench({"llama-server": str(link)}.get) == str(build / "llama-bench")
    assert find_llama_bench({"llama-bench": "/usr/bin/llama-bench"}.get) == "/usr/bin/llama-bench"
    assert find_llama_bench({}.get) is None
    monkeypatch.setattr(devices, "BUILD_DIRS", (str(tmp_path / "b*"),))
    assert find_llama_bench({}.get) == str(build / "llama-bench")


# ---- which GPU an engine device is -----------------------------------------------------------------

@pytest.mark.parametrize("installed, listed", [
    ("Apple M4 Max GPU (40-core)", "Apple M4 Max"),
    ("AMD Radeon RX 7900 XTX (RADV NAVI31)", "AMD Radeon RX 7900 XTX"),
    ("Intel(R) Graphics (BMG G21)", "Intel Graphics (BMG G21)"),
])
def test_one_card_worded_two_ways_is_one_card(installed, listed):
    (device,) = found(host(gpu("Something else"), gpu(installed)), ("X0", listed, 100, 90)).devices
    assert device.accelerators == (1,)


def test_a_name_that_starts_like_another_card_is_not_that_card():
    pair = host(gpu("NVIDIA GeForce RTX 5060"), gpu("NVIDIA GeForce RTX 5060 Ti"))
    out = found(pair, ("CUDA0", "NVIDIA GeForce RTX 5060 Ti", 16000, 1), ("CUDA1", "NVIDIA GeForce RTX 5060", 8000, 1))
    assert [d.accelerators for d in out.devices] == [(1,), (0,)]
    xt = host(gpu("AMD Radeon RX 7900 XTX (RADV NAVI31)", "amd"))
    assert found(xt, ("ROCm0", "AMD Radeon RX 7900 XT", 20000, 1)).devices[0].accelerators == ()


def test_a_card_is_told_from_its_bigger_sibling_when_the_tools_word_them_differently():
    pair = host(gpu("AMD Radeon RX 7600 XT (RADV NAVI33)", "amd"), gpu("AMD Radeon RX 7600 (RADV NAVI33)", "amd"))
    out = found(pair, ("ROCm0", "AMD Radeon RX 7600", 8176, 1))
    assert [d.accelerators for d in out.devices] == [(1,)]
    assert out.undriven == ("AMD Radeon RX 7600 XT (RADV NAVI33)",)
    # The other way round: the engine adds the suffix, and the inventory has none.
    bare = host(gpu("AMD Radeon RX 7600 XT", "amd"), gpu("AMD Radeon RX 7600", "amd"))
    assert found(bare, ("Vulkan0", "AMD Radeon RX 7600 (RADV NAVI33)", 8176, 1)).devices[0].accelerators == (1,)
    # Two products that the engine does not tell apart stay two candidates.
    intel = host(gpu("Intel(R) Graphics (BMG G21)", "intel"), gpu("Intel(R) Graphics (ADL GT2)", "intel"))
    assert found(intel, ("SYCL0", "Intel(R) Graphics", 12000, 1)).devices[0].accelerators == (0, 1)


@pytest.mark.parametrize("installed,listed", [
    ("AMD Radeon RX 7600 XT", "AMD Radeon RX 7600"),
    ("AMD Radeon RX 7600", "AMD Radeon RX 7600 XT"),
    ("NVIDIA GeForce RTX 4070", "NVIDIA GeForce RTX 4070 Laptop GPU"),
    ("Apple M4 Max GPU (40-core)", "Apple M4"),
])
def test_a_lone_card_is_not_matched_to_a_different_product_with_the_same_prefix(installed, listed):
    card = host(gpu(installed))
    out = found(card, ("Vulkan0", listed, 8176, 1))
    assert out.devices[0].accelerators == ()
    assert out.undriven == (installed,)
def test_vendor_specific_backends_disambiguate_identical_card_names():
    inventory = host(gpu("Graphics", "amd"), gpu("Graphics", "nvidia"))
    out = found(inventory, ("CUDA0", "Graphics", 8192, 4096),
                ("ROCm0", "Graphics", 8192, 4096))
    assert [device.accelerators for device in out.devices] == [(1,), (0,)]
    assert same_hardware(*out.devices) is False
    assert out.undriven == ()

    generic = found(inventory, ("Vulkan0", "Graphics", 8192, 4096))
    assert generic.devices[0].accelerators == (0, 1)
    assert generic.undriven == ("Graphics",)


def test_a_card_only_sysfs_knows_is_matched_by_the_backend_of_its_vendor():
    server = host(gpu("amd amdgpu GPU", "amd", driver="amdgpu"), gpu("nvidia nouveau GPU", driver="nouveau"))
    out = found(server, ("ROCm0", "AMD Instinct MI300X", 196000, 1), ("Vulkan0", "AMD Instinct MI300X", 196000, 1))
    assert [d.accelerators for d in out.devices] == [(0,), ()]  # Vulkan drives any vendor, so it says nothing


CARDS = ("NVIDIA GeForce RTX 3090", "NVIDIA GB10", "Tesla T4", "AMD Radeon RX 9070 XT", "AMD Instinct MI350X",
         "Intel(R) Arc(tm) B580 Graphics", "Apple M4 Max")
UNHEARD = ("Zyx Photon 9900", "Quux 1", "Card from next year", "GPU", "Blorp (rev 7) X", "0451", "Lumen Pro Max")


def test_a_gpu_name_only_joins_the_two_lists_on_any_mix_of_gpus(tmp_path):
    """Cards on sale today and cards nobody has heard of, with the same driver facts, are the same devices."""
    rng = random.Random(17082)
    buses = [pci_path(tmp_path, (f"0000:00:0{i}.0", "32.0 GT/s PCIe", "16"),
                      (f"0000:0{i}:00.0", f"{speed} GT/s PCIe", width))
             for i, (speed, width) in enumerate([("8.0", "4"), ("16.0", "8"), ("16.0", "16"), ("32.0", "16")], 1)]
    backends = {"nvidia": ("CUDA", "Vulkan"), "amd": ("ROCm", "Vulkan"), "intel": ("SYCL", "Vulkan")}

    def outcome(cards, driven, names):
        """What was found, with each name replaced by the number of the card model it stands for."""
        inventory = host(*(gpu(names[model], vendor, bus) for model, vendor, bus in cards))
        rows = [(id_, names[cards[i][0]], total, free) for id_, i, total, free in driven]
        out = found(inventory, *rows, root=tmp_path)
        return ([(d.id, d.backend, names.index(d.name), d.total_bytes, d.free_bytes, d.accelerators, d.link)
                 for d in out.devices], [names.index(name) for name in out.undriven], out.notes)

    joined = 0
    for _ in range(300):
        # The same model number twice is a pair of twins. A model has one vendor.
        vendors = rng.choices(tuple(backends), k=3)
        cards = [(model, vendors[model], bus) for bus in rng.sample(buses, rng.randint(1, 4))
                 for model in [rng.randrange(3)]]
        driven = []
        for backend in ("CUDA", "ROCm", "SYCL", "Vulkan"):
            can = [i for i, (_, vendor, _) in enumerate(cards) if backend in backends[vendor] and rng.random() < 0.8]
            driven += [(f"{backend}{n}", i, 24000, rng.randint(1, 24000)) for n, i in enumerate(can)]
        known, unheard = (outcome(cards, driven, rng.sample(names, 3)) for names in (CARDS, UNHEARD))
        assert known == unheard, (cards, driven)
        joined += sum(bool(device[5]) for device in known[0])
    assert joined > 300  # the hosts did have devices to join


def test_same_hardware_is_only_claimed_when_it_is_known():
    def device(id_, *accelerators):
        return Device(id_, id_.rstrip("0123456789"), "n", 1, 1, accelerators)

    assert same_hardware(device("CUDA0", 0), device("CUDA0", 0)) is True
    assert same_hardware(device("CUDA0", 0, 1), device("CUDA1", 0, 1)) is False  # a backend lists a GPU once
    assert same_hardware(device("CUDA0", 0), device("Vulkan0", 0)) is True
    assert same_hardware(device("CUDA0", 0), device("Vulkan1", 1)) is False
    assert same_hardware(device("CUDA0", 0, 1), device("Vulkan0", 0, 1)) is None  # one of two twins
    assert same_hardware(device("CUDA0", 0), device("Vulkan0")) is None


def test_what_the_engine_cannot_use_is_named():
    ane = Accelerator("npu", "apple", "Apple Neural Engine", "ane")
    inventory = host(gpu("Card A"), gpu("Twin"), gpu("Twin"), ane)
    out = found(inventory, ("CUDA0", "Twin", 10, 9), ("Vulkan0", "Twin", 10, 9))
    assert sorted(out.undriven) == ["Apple Neural Engine", "Card A", "Twin"]
    out = found(inventory, ("CUDA0", "Twin", 10, 9), ("CUDA1", "Twin", 10, 9), ("CUDA2", "Card A", 10, 9))
    assert out.undriven == ("Apple Neural Engine",)


# ---- the bus ---------------------------------------------------------------------------------------

def test_the_slowest_hop_sets_the_rate_and_an_idle_link_is_not_a_slow_one(tmp_path):
    bus = pci_path(tmp_path, ("0000:00:01.0", "16.0 GT/s PCIe", "4"), ("0000:03:00.0", "32.0 GT/s PCIe", "4"),
                   ("0000:04:00.0", "16.0 GT/s PCIe", "16"), ("0000:05:00.0", "16.0 GT/s PCIe", "16"))
    link = bus_link(bus, tmp_path)
    assert link.detail == "PCIe 16 GT/s x4" and link.Bps == pytest.approx(4 * GEN4_LANE)
    assert link.external is None  # no `removable` attribute: the OS does not say


def test_nvidia_smi_writes_the_same_address_with_a_longer_domain(tmp_path):
    pci_path(tmp_path, ("0000:00:01.0", "8.0 GT/s PCIe", "8"), ("0000:0a:00.0", "16.0 GT/s PCIe", "8"))
    assert bus_link("00000000:0A:00.0", tmp_path).Bps == pytest.approx(8 * GEN3_LANE)


def test_an_oculink_egpu_has_a_rate_and_a_thunderbolt_one_does_not(tmp_path):
    oculink = pci_path(tmp_path, ("0000:00:01.0", "16.0 GT/s PCIe", "4"),
                       ("0000:01:00.0", "16.0 GT/s PCIe", "4", "removable"))
    link = bus_link(oculink, tmp_path)
    assert link.Bps == pytest.approx(4 * GEN4_LANE) and link.external is True
    # The tunnel's own ports always say 2.5 GT/s. That is not the rate, so no rate is given.
    tunnel = pci_path(tmp_path, ("0000:00:07.0", "2.5 GT/s PCIe", "4", "fixed"),
                      ("0000:20:00.0", "2.5 GT/s PCIe", "4", "removable"),
                      ("0000:21:01.0", "8.0 GT/s PCIe", "4", "removable"),
                      ("0000:22:00.0", "16.0 GT/s PCIe", "4", "removable"))
    link = bus_link(tunnel, tmp_path)
    assert link.Bps is None and link.external is True and "tunnel" in link.detail


@pytest.mark.parametrize("speed, width", [("Unknown", "16"), ("16.0 GT/s PCIe", "0"), ("16.0 GT/s PCIe", "63")])
def test_a_link_the_os_cannot_read_has_no_rate(tmp_path, speed, width):
    """A sleeping GPU reads as width 63 and speed Unknown."""
    bus = pci_path(tmp_path, ("0000:00:01.0", "16.0 GT/s PCIe", "16", "fixed"), ("0000:01:00.0", speed, width))
    assert bus_link(bus, tmp_path) == BusLink(None, "the OS does not report the PCIe link", False)


def test_a_gpu_in_the_processor_or_off_pci_has_no_link(tmp_path):
    bus = pci_path(tmp_path, ("0000:00:02.0", "16.0 GT/s PCIe", "16"))
    assert "part of the processor" in bus_link(bus, tmp_path).detail
    for other in (None, "406400000.gpu", "0000:7f:00.0"):
        assert bus_link(other, tmp_path) is None


def test_twins_on_unlike_links_get_the_slower_rate(tmp_path):
    fast = pci_path(tmp_path, ("0000:00:01.0", "16.0 GT/s PCIe", "16"), ("0000:01:00.0", "16.0 GT/s PCIe", "16"))
    slow = pci_path(tmp_path, ("0000:00:02.0", "16.0 GT/s PCIe", "4"), ("0000:02:00.0", "16.0 GT/s PCIe", "4"))
    rows = (("CUDA0", "Twin", 24000, 1), ("CUDA1", "Twin", 24000, 1))
    out = found(host(gpu("Twin", bus=fast), gpu("Twin", bus=slow)), *rows, root=tmp_path)
    assert [d.link.Bps for d in out.devices] == pytest.approx([4 * GEN4_LANE] * 2)
    assert all("identical GPUs" in d.link.detail for d in out.devices)
    # One of them has no known rate, so neither has one.
    out = found(host(gpu("Twin", bus=fast), gpu("Twin")), *rows, root=tmp_path)
    assert {d.link.Bps for d in out.devices} == {None}


# ---- the OS inventory under it -----------------------------------------------------------------------

def vulkan_summary(*cards: tuple[str, str, str, str]) -> dict:
    """What `vulkaninfo --summary` prints for (vendor id, device id, name, device UUID) of each card."""
    return {("vulkaninfo", "--summary"): "Devices:\n========\n" + "".join(
        f"GPU{i}:\n\tvendorID           = {vendor}\n\tdeviceID           = {device}\n"
        f"\tdeviceType         = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n\tdeviceName         = {name}\n"
        f"\tdriverName         = radv\n\tdeviceUUID         = {uuid}\n"
        for i, (vendor, device, name, uuid) in enumerate(cards))}


RX7600 = ("0x1002", "0x7480", "AMD Radeon RX 7600 (RADV NAVI33)", "00000000-0300-0000-0000-000000000000")


def test_a_card_that_two_vulkan_drivers_list_is_one_card(tmp_path):
    """One RX 7600 with two Mesa installs, as in https://github.com/KhronosGroup/Vulkan-Tools/issues/1195"""
    make_linux_base(tmp_path)
    bus = pci_path(tmp_path, ("0000:00:01.0", "16.0 GT/s PCIe", "8"), ("0000:03:00.0", "16.0 GT/s PCIe", "8"))
    make_pci_gpu(tmp_path, bus, "amdgpu", RX7600[0], RX7600[1])
    once, twice = (probe(tmp_path, vulkan_summary(*[RX7600] * n)) for n in (1, 2))
    assert twice.accelerators == once.accelerators and len(once.accelerators) == 1
    assert hardware_signature(twice) == hardware_signature(once)
    # The second listing had no bus, so it hid the card's own rate, and it was called unusable.
    out = found(twice, ("Vulkan0", RX7600[2], 8176, 8000), root=tmp_path)
    assert out.undriven == () and out.devices[0].link.Bps == pytest.approx(8 * GEN4_LANE)


def test_two_cards_of_one_model_stay_two(tmp_path):
    make_linux_base(tmp_path)
    other = (*RX7600[:3], "00000000-0400-0000-0000-000000000000")
    silent = (*RX7600[:3], "00000000-0000-0000-0000-000000000000")  # a driver that gives no UUID
    for cards in ((RX7600, other), (silent, silent)):
        assert len(probe(tmp_path, vulkan_summary(*cards)).accelerators) == 2


@pytest.mark.parametrize("second", ["6d657361-0000-0000-0000-000000000001", "6d657361-0000-0000-0000-000000000002"])
def test_an_apple_gpu_with_two_mesa_installs_is_one_gpu(tmp_path, second):
    make_linux_base(tmp_path)
    render = tmp_path / "sys/class/drm/renderD128"
    device, driver = tmp_path / "sys/devices/platform/406400000.gpu", tmp_path / "sys/bus/platform/drivers/asahi"
    for folder in (render, device, driver):
        folder.mkdir(parents=True)
    (render / "device").symlink_to(device)
    (device / "driver").symlink_to(driver)
    card = ("0x10005", "0x0", "Apple M1 Max (G13C C0)", "6d657361-0000-0000-0000-000000000001")
    (apple,) = probe(tmp_path, vulkan_summary(card, (*card[:3], second))).accelerators
    assert (apple.name, apple.bus) == (card[2], "406400000.gpu")


def kfd_node(root: Path, number: int, **properties: int) -> None:
    node = root / f"sys/class/kfd/kfd/topology/nodes/{number}"
    node.mkdir(parents=True)
    (node / "properties").write_text("".join(f"{key} {value}\n" for key, value in properties.items()))


def test_the_rocm_driver_names_the_instruction_set_of_each_amd_gpu(tmp_path):
    make_linux_base(tmp_path)
    make_pci_gpu(tmp_path, "0000:03:00.0", "amdgpu", "0x1002", "0x7551", str(32 << 30))
    make_pci_gpu(tmp_path, "0000:c1:00.0", "amdgpu-igpu", "0x1002", "0x1586", render="renderD129")
    before = probe(tmp_path, {})
    kfd_node(tmp_path, 0, cpu_cores_count=32, gfx_target_version=0, location_id=0, domain=0)
    kfd_node(tmp_path, 1, gfx_target_version=120001, location_id=0x300, domain=0)
    kfd_node(tmp_path, 2, gfx_target_version=110501, location_id=0xC100, domain=0)
    kfd_node(tmp_path, 3, gfx_target_version=90010, location_id=0x100, domain=1)  # another domain: not installed here
    (tmp_path / "sys/class/kfd/kfd/topology/nodes/3/properties").write_text("garbage\n")
    after = probe(tmp_path, {})
    assert [a.gfx_target for a in before.accelerators] == [None, None]
    assert [a.gfx_target for a in after.accelerators] == ["gfx1201", "gfx1151"]
    # The probe names these cards by PCI id at best, so only the target can bring up the engine built for it.
    advice = [[r.engine for r in recommendations(inv, ["llamacpp"], "qwen4")] for inv in (before, after)]
    assert advice == [[], ["plasm"]]
    # Learned decisions are keyed by the signature, so a fact read for the first time must not change it.
    assert hardware_signature(after) == hardware_signature(before)


VULKAN = "Devices:\n========\n" + "".join(
    f"GPU{i}:\n\tvendorID = {vendor}\n\tdeviceID = {device}\n\tdeviceType = PHYSICAL_DEVICE_TYPE_{kind}_GPU\n"
    f"\tdeviceName = {name}\n\tdriverName = d\n"
    for i, (vendor, device, kind, name) in enumerate([
        ("0x10de", "0x2782", "DISCRETE", "NVIDIA GeForce RTX 4070 Ti"),
        ("0x1002", "0x744c", "DISCRETE", "AMD Radeon RX 7900 XTX"),
        ("0x8086", "0xa780", "INTEGRATED", "Intel(R) UHD Graphics 770"),
    ]))


def test_windows_sees_every_vendor_and_no_card_twice(tmp_path):
    from hccomposer.hardware import NVIDIA_SMI_QUERY

    out = probe(tmp_path, {
        ("nvidia-smi", *NVIDIA_SMI_QUERY): "00000000:01:00.0, NVIDIA GeForce RTX 4070 Ti, 12288, 576.02",
        ("vulkaninfo", "--summary"): VULKAN,
    }, "windows")
    assert [(a.vendor, a.name) for a in out.accelerators] == [
        ("amd", "AMD Radeon RX 7900 XTX"), ("intel", "Intel(R) UHD Graphics 770"),
        ("nvidia", "NVIDIA GeForce RTX 4070 Ti")]
    nvidia = out.accelerators[2]
    assert nvidia.sources == ("nvidia-smi", "vulkan") and nvidia.dedicated_memory_bytes == 12 << 30


RTX3090 = ("0x10de", "0x2204", "NVIDIA GeForce RTX 3090", "9d3a2c51-0000-0000-0000-000000000001")
# Mesa's Dozen runs Vulkan on Direct3D 12. It hashes the card's ids into a UUID of its own.
DOZEN = (*RTX3090[:2], "Microsoft Direct3D12 (NVIDIA GeForce RTX 3090)", "5e0c7d14-0000-0000-0000-000000000002")


def smi_3090() -> dict:
    from hccomposer.hardware import NVIDIA_SMI_QUERY

    return {("nvidia-smi", *NVIDIA_SMI_QUERY): "00000000:01:00.0, NVIDIA GeForce RTX 3090, 24576, 580.1"}


@pytest.mark.parametrize("smi", [True, False])
@pytest.mark.parametrize("cards", [(RTX3090, DOZEN), (DOZEN, RTX3090)])
def test_a_card_that_dozen_lists_again_is_one_card(tmp_path, cards, smi):
    tools = smi_3090() if smi else {}
    once = probe(tmp_path, {**tools, **vulkan_summary(RTX3090)}, "windows")
    both = probe(tmp_path, {**tools, **vulkan_summary(*cards)}, "windows")
    assert both.accelerators == once.accelerators and len(once.accelerators) == 1
    assert hardware_signature(both) == hardware_signature(once)


def test_in_wsl_the_card_that_only_dozen_drives_is_the_one_nvidia_smi_names(tmp_path):
    make_linux_base(tmp_path)
    inventory = probe(tmp_path, {**smi_3090(), **vulkan_summary(DOZEN)})
    (card,) = inventory.accelerators
    assert (card.name, card.dedicated_memory_bytes) == ("NVIDIA GeForce RTX 3090", 24 << 30)
    out = found(inventory, ("Vulkan0", DOZEN[2], 24400, 24000), root=tmp_path)
    assert out.devices[0].accelerators == (0,) and out.undriven == ()


@pytest.mark.parametrize("cards, count", [
    ((DOZEN, DOZEN), 2),  # two equal cards without a driver of their own
    ((RTX3090, DOZEN, DOZEN), 2),  # one of the two has one
    ((RTX3090, (*RTX3090[:3], "9d3a2c51-0000-0000-0000-000000000009"), DOZEN, DOZEN), 2),
    ((DOZEN, ("0x8086", "0x56a0", "Microsoft Direct3D12 (Intel(R) Arc(TM) A770 Graphics)",
              "5e0c7d14-0000-0000-0000-000000000003")), 2),
])
def test_a_card_that_only_dozen_sees_is_kept(tmp_path, cards, count):
    assert len(probe(tmp_path, vulkan_summary(*cards), "windows").accelerators) == count


# ---- the command --------------------------------------------------------------------------------------

def test_the_command_joins_a_linux_host_with_an_egpu_and_an_npu(tmp_path, monkeypatch, capsys):
    make_linux_base(tmp_path)
    make_pci_gpu(tmp_path, "0000:03:00.0", "xe", "0x8086", "0xe20b")
    make_accel(tmp_path, "amdxdna")
    name = "Intel(R) Arc(tm) B580 Graphics (BMG G21)"
    vulkan = ("Devices:\nGPU0:\n\tvendorID = 0x8086\n\tdeviceID = 0xe20b\n"
              f"\tdeviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n\tdeviceName = {name}\n")
    run = fake_run({("vulkaninfo", "--summary"): vulkan, LIST: listing(("Vulkan0", name, 12216, 11900))})
    inventory = probe(tmp_path, {("vulkaninfo", "--summary"): vulkan})
    monkeypatch.setattr(devices, "discover", partial(discover, inventory=inventory, root=tmp_path, run=run))
    assert cli.main(["devices", "--llama-bench", BENCH]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [(d["id"], d["accelerators"], d["unified_memory"]) for d in out["devices"]] == [("Vulkan0", [0], False)]
    assert out["undriven"] == ["AMD XDNA NPU"] and out["hardware_signature"] == hardware_signature(inventory)
    none = fake_run({LIST: "Available devices:\n  (none)\n"})
    monkeypatch.setattr(devices, "discover", partial(discover, inventory=inventory, root=tmp_path, run=none))
    assert cli.main(["devices", "--llama-bench", BENCH]) == 1
