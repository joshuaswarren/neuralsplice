"""Full-chain traces: the host probe, device discovery and the split plan, plus the snapshot store's durability.

Each test walks one realistic machine through `hardware.probe_host` -> `devices.discover` -> `autosplit.plan`
with a faked sysfs, faked tools and a stub llama-bench that records what it was asked to measure, and holds
the routing contract: only a device the engine listed, that reported room for the model and that answered
the bench is ever routed; twins under two backends never split with themselves; everything else is named,
never guessed. The store traces pin that a failed save leaves the last good snapshot in place.

No real commands, sysfs, accelerators or hardware: every tool answer comes from a dict, every device node
is a symlink farm under tmp_path, and the bench is a function.
"""

import json
import subprocess
from pathlib import Path

import pytest
from hccomposer import autosplit, devices, hardware
from hccomposer.devices import same_hardware
from hccomposer.hardware import HostInventory
from hccomposer.planner import Single, XKVBridge
from test_autosplit import Machine, Speed
from test_devices import link_step, listing, pci_path
from test_hardware import fake_run, make_accel, make_linux_base, make_pci_gpu, probe

BENCH = "/opt/bench/llama-bench"
LIST = (BENCH, "--list-devices")


def vulkan_summary(*uuids: str) -> str:
    """`vulkaninfo --summary` for the RX 7900 XTX listings, one block per driver instance."""
    return "Devices:\n========\n" + "".join(
        f"GPU{i}:\n\tvendorID = 0x1002\n\tdeviceID = 0x744c\n"
        f"\tdeviceType = PHYSICAL_DEVICE_TYPE_DISCRETE_GPU\n"
        f"\tdeviceName = AMD Radeon RX 7900 XTX (RADV NAVI31)\n\tdriverName = radv\n"
        f"\tdeviceUUID = {uuid}\n" for i, uuid in enumerate(uuids))


VULKAN_SUMMARY = vulkan_summary("00000000-0300-0000-0000-000000000000")
TWIN_SUMMARY = vulkan_summary("00000000-0300-0000-0000-000000000000",
                              "00000000-0400-0000-0000-000000000000")
KFD_GFX = {"gfx_target_version": 120001, "location_id": 0x300, "domain": 0}
GIB = 2**30
MODEL = Path("/opt/models/q.gguf")  # never read: the stub bench answers instead
FOOTPRINT = autosplit.Footprint(80, 22 * GIB, 1 << 15, 1 << 30)


def kfd_node(root: Path, number: int, **properties: int) -> None:
    node = root / f"sys/class/kfd/kfd/topology/nodes/{number}"
    node.mkdir(parents=True)
    (node / "properties").write_text("".join(f"{key} {value}\n" for key, value in properties.items()))


def second_card(root: Path, addr: str, render: str, speed: str, width: str) -> str:
    """Another amdgpu card on its own root port; the driver directory already exists."""
    dev = root / f"sys/devices/pci0000:00/{addr}"
    dev.mkdir(parents=True)
    (dev / "driver").symlink_to(root / "sys/bus/pci/drivers/amdgpu")
    (dev / "vendor").write_text("0x1002\n")
    (dev / "device").write_text("0x744c\n")
    link_step(dev, speed, width)
    node = root / f"sys/class/drm/{render}"
    node.mkdir(parents=True)
    (node / "device").symlink_to(dev)
    return addr


def planned(found: devices.Discovery, speeds: dict[str, Speed], fail: dict[str, Exception] | None = None):
    """Run the plan against a bench that answers `speeds`; returns the plan and the ids the bench timed."""
    machine = Machine(**speeds)
    real_call = machine.__call__
    timed: list[str] = []

    def run(argv):
        argv = tuple(argv)
        if argv[:2] == LIST:
            raise AssertionError("plan must never call --list-devices")
        if "-dev" not in argv:
            raise FileNotFoundError(argv[0])
        device = argv[argv.index("-dev") + 1]
        if fail and device in fail:  # raised before the bench ran: the device was refused, never timed
            raise fail[device]
        timed.append(device)
        return real_call(argv)

    plan = autosplit.plan(found.devices, MODEL, FOOTPRINT, bench=BENCH, context=8192,
                          output_tokens=256, run=run)
    return plan, set(timed)


# ---- the healthy chain ----------------------------------------------------------------------------


def test_a_healthy_amd_host_routes_only_its_measured_devices(tmp_path: Path):
    make_linux_base(tmp_path)
    bus = pci_path(tmp_path, ("0000:00:01.0", "16.0 GT/s PCIe", "16"), ("0000:03:00.0", "16.0 GT/s PCIe", "16"))
    make_pci_gpu(tmp_path, bus, "amdgpu", vendor="0x1002", device="0x744c", vram=str(24 * GIB))
    make_accel(tmp_path, "amdxdna")
    kfd_node(tmp_path, 0, **KFD_GFX)
    outputs = {LIST: listing(("ROCm0", "AMD Radeon RX 7900 XTX", 24576, 24000),
                             ("Vulkan0", "AMD Radeon RX 7900 XTX (RADV NAVI31)", 24576, 23900)),
               ("vulkaninfo", "--summary"): VULKAN_SUMMARY}
    inventory = probe(tmp_path, {("vulkaninfo", "--summary"): VULKAN_SUMMARY})
    assert [a.gfx_target for a in inventory.accelerators if a.kind == "gpu"] == ["gfx1201"]

    found = devices.discover(inventory=inventory, bench=BENCH, root=tmp_path, run=fake_run(outputs))
    rocm, vulkan = found.devices
    assert (rocm.id, rocm.accelerators, rocm.unified_memory) == ("ROCm0", (0,), False)
    assert (vulkan.id, vulkan.accelerators) == ("Vulkan0", (0,))
    assert same_hardware(rocm, vulkan) is True  # one card under two backends
    assert found.undriven == ("AMD XDNA NPU",)  # the NPU has no backend and is named, not routed

    speed = Speed(1000, 30)
    plan, timed = planned(found, {"ROCm0": speed, "Vulkan0": speed})
    assert [mode.label for mode in plan.modes] == ["single:ROCm0", "single:Vulkan0"]
    assert all(isinstance(mode, Single) for mode in plan.modes)  # one card is never split with itself
    assert timed == {"ROCm0", "Vulkan0"}  # exactly the routed devices were measured
    assert plan.left_out == {}
    # the plan is keyed to this hardware: re-probing the same machine must not change the signature
    assert hardware.hardware_signature(probe(tmp_path, {("vulkaninfo", "--summary"): VULKAN_SUMMARY})) == \
        hardware.hardware_signature(inventory)


def test_a_card_the_inventory_cannot_name_still_routes_and_the_unnamed_one_is_reported(tmp_path: Path):
    """The engine's own device list decides what routes; the OS card it cannot be joined with is reported."""
    make_linux_base(tmp_path)
    bus = pci_path(tmp_path, ("0000:00:01.0", "16.0 GT/s PCIe", "16"), ("0000:03:00.0", "16.0 GT/s PCIe", "16"))
    make_pci_gpu(tmp_path, bus, "amdgpu")  # no vendor file: sysfs can only say what the driver is
    make_accel(tmp_path, "amdxdna")
    inventory = probe(tmp_path, {})
    found = devices.discover(inventory=inventory, bench=BENCH, root=tmp_path, run=fake_run(
        {LIST: listing(("ROCm0", "AMD Radeon RX 7900 XTX", 24576, 24000))}))
    (rocm,) = found.devices
    assert rocm.accelerators == ()  # the join cannot say which card this is
    assert set(found.undriven) == {"unknown amdgpu GPU", "AMD XDNA NPU"}
    plan, timed = planned(found, {"ROCm0": Speed(1000, 30)})
    assert [mode.label for mode in plan.modes] == ["single:ROCm0"] and timed == {"ROCm0"}


# ---- failures along the chain -----------------------------------------------------------------------


def test_a_roomless_device_is_refused_unmeasured_while_the_roomy_one_routes(tmp_path: Path):
    make_linux_base(tmp_path)
    make_pci_gpu(tmp_path, "0000:03:00.0", "amdgpu", vendor="0x1002", device="0x744c")
    inventory = probe(tmp_path, {})
    found = devices.discover(inventory=inventory, bench=BENCH, root=tmp_path, run=fake_run(
        {LIST: listing(("ROCm0", "AMD Radeon RX 7900 XTX", 24576, 100),
                       ("Vulkan0", "AMD Radeon RX 7900 XTX (RADV NAVI31)", 24576, 23900))}))
    plan, timed = planned(found, {"Vulkan0": Speed(1000, 30)},
                          fail={"ROCm0": AssertionError("a roomless device must never be benched")})
    assert "ROCm0" not in timed  # refused before the bench, not after a failure
    assert "0.1 GiB free" in plan.left_out["ROCm0"]
    assert [mode.label for mode in plan.modes] == ["single:Vulkan0"]


def test_a_device_that_cannot_be_measured_leaves_the_others_routing(tmp_path: Path):
    make_linux_base(tmp_path)
    make_pci_gpu(tmp_path, "0000:03:00.0", "amdgpu", vendor="0x1002", device="0x744c")
    inventory = probe(tmp_path, {})
    found = devices.discover(inventory=inventory, bench=BENCH, root=tmp_path, run=fake_run(
        {LIST: listing(("ROCm0", "AMD Radeon RX 7900 XTX", 24576, 24000),
                       ("Vulkan0", "AMD Radeon RX 7900 XTX (RADV NAVI31)", 24576, 23900))}))
    boom = subprocess.CalledProcessError(1, (BENCH,), stderr="ggml_rocm: host malloc failed\n")
    plan, timed = planned(found, {"ROCm0": Speed(1000, 30)}, fail={"Vulkan0": boom})
    assert timed == {"ROCm0"}  # Vulkan0 never produced a timing; its attempt is what left_out reports
    assert "llama-bench exit 1" in plan.left_out["Vulkan0"]
    assert [mode.label for mode in plan.modes] == ["single:ROCm0"]
    assert all(isinstance(mode, Single) for mode in plan.modes)  # no split borrows the dead device


def test_a_dead_or_truncated_device_list_routes_nothing_and_names_what_is_installed(tmp_path: Path):
    make_linux_base(tmp_path)
    make_pci_gpu(tmp_path, "0000:03:00.0", "amdgpu", vendor="0x1002", device="0x744c")
    make_accel(tmp_path, "amdxdna")
    inventory = probe(tmp_path, {})

    def failing(argv):
        raise subprocess.CalledProcessError(1, argv)

    found = devices.discover(inventory=inventory, bench=BENCH, root=tmp_path, run=failing)
    assert found.devices == () and found.undriven == ()  # a failed query establishes nothing
    assert any("--list-devices failed: CalledProcessError" in note for note in found.notes)
    with pytest.raises(autosplit.NothingFits) as refusal:
        planned(found, {})
    assert refusal.value.reasons == {}

    cut = devices.discover(inventory=inventory, bench=BENCH, root=tmp_path, run=fake_run(
        {LIST: "Available devices:\n  ROCm0: AMD Radeon RX 7900 XTX (24"}))
    # A truncated row proves nothing about the omitted cards (#17082): keep
    # no devices and do not claim the installed accelerators are unsupported.
    assert cut.devices == () and cut.undriven == ()
    assert "returned an unreadable device row" in cut.notes[-1]
    with pytest.raises(autosplit.NothingFits):
        planned(cut, {})

    # A complete listing that drives only the GPU still names the NPU it
    # cannot use; that is where "names what is installed" now lives.
    cut = devices.discover(inventory=inventory, bench=BENCH, root=tmp_path, run=fake_run(
        {LIST: "Available devices:\n  ROCm0: AMD Radeon RX 7900 XTX (24576 MiB, 24000 MiB free)"}))
    assert cut.devices != () and cut.undriven == ("AMD XDNA NPU",)
    plan, timed = planned(cut, {"ROCm0": Speed(1000, 30)})
    assert [mode.label for mode in plan.modes] == ["single:ROCm0"]
    assert timed == {"ROCm0"}


def test_twins_under_two_backends_are_named_not_split(tmp_path: Path):
    """Four listings of two identical cards: every cross-backend pair refuses as maybe-one-GPU;
    the same-backend pairs are measured honestly and left out only when they never pay."""
    make_linux_base(tmp_path)
    fast = pci_path(tmp_path, ("0000:00:01.0", "16.0 GT/s PCIe", "16"), ("0000:03:00.0", "16.0 GT/s PCIe", "16"))
    make_pci_gpu(tmp_path, fast, "amdgpu", vendor="0x1002", device="0x744c", render="renderD128")
    slow = second_card(tmp_path, "0000:04:00.0", "renderD129", "16.0 GT/s PCIe", "4")
    inventory = probe(tmp_path, {("vulkaninfo", "--summary"): TWIN_SUMMARY})
    card = "AMD Radeon RX 7900 XTX (RADV NAVI31)"
    found = devices.discover(inventory=inventory, bench=BENCH, root=tmp_path, run=fake_run(
        {LIST: listing(("ROCm0", card.removesuffix(" (RADV NAVI31)"), 24576, 24000),
                       ("ROCm1", card.removesuffix(" (RADV NAVI31)"), 24576, 24000),
                       ("Vulkan0", card, 24576, 23900),
                       ("Vulkan1", card, 24576, 23900))}))
    assert [d.accelerators for d in found.devices] == [(0, 1)] * 4  # every listing could be either card
    assert found.undriven == ()

    speed = Speed(1000, 30)
    plan, timed = planned(found, {d.id: speed for d in found.devices})
    assert [mode.label for mode in plan.modes] == [f"single:{d.id}" for d in found.devices]
    assert timed == {d.id for d in found.devices}  # each twin measured under each backend
    twins = {f"{reader.id}->{writer.id}" for reader in found.devices for writer in found.devices
             if reader.backend != writer.backend}
    assert twins <= set(plan.left_out)
    assert all("one GPU under two backends" in plan.left_out[pair] for pair in twins)
    assert all(isinstance(mode, Single) for mode in plan.modes)
    assert not any(isinstance(mode, XKVBridge) for mode in plan.modes)


# ---- the snapshot store ------------------------------------------------------------------------------


def make_snapshot(seconds: str):
    from hccomposer import discovery
    return discovery.TopologySnapshot(
        probed_at=seconds,
        host=HostInventory("h", "linux", "7", "x86_64", "Test CPU 9000", 8, 64 << 30, (), (), seconds),
        engines=(), links=())


def test_concurrent_saves_and_a_concurrent_reader_never_see_a_half_snapshot(tmp_path: Path):
    """Two writers (`splice status --refresh` beside `splice discover`) share the state file;
    every read during the storm parses, and what is left on disk is one whole snapshot."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from hccomposer import discovery

    store = discovery.TopologyStore(tmp_path / "state" / "topology.json")
    snapshots = {tag: make_snapshot(tag) for tag in ("t1", "t2")}
    stop = threading.Event()
    read_failures: list[str] = []
    observed = threading.Event()

    def writer(tag: str) -> None:
        for _ in range(20):
            store.save(snapshots[tag])

    def reader() -> None:
        while not stop.is_set():
            try:
                snapshot = store.load()
                assert snapshot.probed_at == snapshot.host.probed_at
                observed.set()
            except FileNotFoundError:  # reads that start before the first save are simply cold
                continue
            except ValueError as error:
                read_failures.append(str(error))

    with ThreadPoolExecutor(max_workers=4) as pool:
        readers = [pool.submit(reader) for _ in range(2)]
        writers = [pool.submit(writer, tag) for tag in ("t1", "t2")]
        try:
            for job in writers:
                job.result(timeout=30)
            assert observed.wait(timeout=5)
        finally:
            stop.set()
        for job in readers:
            job.result(timeout=10)

    assert read_failures == []
    final = store.load()  # one of the two, whole: never a mix
    assert final.probed_at in ("t1", "t2")
    assert not [p for p in tmp_path.rglob("*") if p.name.endswith(".tmp")]


def test_a_corrupt_or_foreign_snapshot_is_refused_with_the_path_named(tmp_path: Path):
    from hccomposer import discovery

    for body in ('{"probed_at": "t1", "host": {"hos', "{}", "[1, 2]", "garbage"):
        path = tmp_path / "topology.json"
        path.write_text(body)
        with pytest.raises(ValueError, match="topology snapshot") as refusal:
            discovery.TopologyStore(path).load()
        assert str(path) in str(refusal.value)

    path = tmp_path / "cold.json"
    with pytest.raises(FileNotFoundError, match=r"no topology snapshot at .*cold\.json"):
        discovery.TopologyStore(path).load()


@pytest.mark.parametrize("wound", [
    pytest.param(lambda d: d["host"].__setitem__("accelerators", ["a bare string, not a card"]),
                 id="accelerator entry is not a card"),
    pytest.param(lambda d: d["host"].__setitem__("accelerators", [
        {"kind": "gpu", "vendor": "amd", "name": "n", "driver": "d", "sources": 7}]),
        id="accelerator sources is not a list"),
    pytest.param(lambda d: d.__setitem__("engines", ["http://127.0.0.1:9"]),
                 id="engine entry is not an engine"),
    pytest.param(lambda d: d.__setitem__("links", [["not", "a", "link"]]), id="link entry is not a link"),
])
def test_a_snapshot_with_a_wounded_entry_is_refused_whole(tmp_path: Path, wound):
    from hccomposer import discovery

    data = make_snapshot("t1").as_dict()
    wound(data)
    path = tmp_path / "topology.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="topology snapshot") as refusal:
        discovery.TopologyStore(path).load()
    assert str(path) in str(refusal.value)


def test_a_full_disk_during_a_save_keeps_the_last_good_snapshot(tmp_path: Path, monkeypatch):
    """An ENOSPC surfaces when the kernel forces the scratch bytes out, at fsync."""
    from hccomposer import discovery

    store = discovery.TopologyStore(tmp_path / "state" / "topology.json")
    store.save(make_snapshot("t1"))

    def full_disk(fd):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(discovery.os, "fsync", full_disk)
    with pytest.raises(OSError):
        store.save(make_snapshot("t2"))
    monkeypatch.undo()
    assert store.load().probed_at == "t1"
    assert json.loads((tmp_path / "state" / "topology.json").read_text())["probed_at"] == "t1"
    assert not [p for p in tmp_path.rglob("*") if p.name.endswith(".tmp")]  # nothing left behind


def test_a_cut_between_write_and_replace_keeps_the_last_good_snapshot(tmp_path: Path, monkeypatch):
    """A power cut after the scratch write: the snapshot on disk is still the old one, whole."""
    from hccomposer import discovery

    store = discovery.TopologyStore(tmp_path / "state" / "topology.json")
    store.save(make_snapshot("t1"))

    def power_cut(src, dst):
        raise OSError(5, "Input/output error")

    monkeypatch.setattr(discovery.os, "replace", power_cut)
    with pytest.raises(OSError):
        store.save(make_snapshot("t2"))
    monkeypatch.undo()
    assert store.load().probed_at == "t1"
    assert not [p for p in tmp_path.rglob("*") if p.name.endswith(".tmp")]
