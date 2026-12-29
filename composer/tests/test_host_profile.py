"""`hccomposer.host_profile`: the per-machine signals the Neural Conductor's
KV spill threshold reads. Every test runs with an injected command runner and
no hardware: a probe that cannot measure must report unmeasured, never hang
first boot and never invent a number."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from hccomposer import host_profile
from hccomposer.hardware import Accelerator, HostInventory, hardware_signature
from hccomposer.host_profile import (
    MACOS_THERMAL,
    PowerMode,
    SmeState,
    ThermalState,
    chip_tier,
    profile_host,
    sme_level,
)


def fake_run(outputs: dict[tuple[str, ...], str]):
    def run(argv):
        key = tuple(argv)
        if key not in outputs:
            raise FileNotFoundError(argv[0])
        return outputs[key]

    return run


def never(_argv):
    raise AssertionError("no probe may shell out when its inputs are injected")


# --- chip tier -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "family", "tier"),
    [
        ("Apple M1", "M1", "base"),
        ("Apple M1 Pro", "M1", "pro"),
        ("Apple M1 Max", "M1", "max"),
        ("Apple M1 Ultra", "M1", "ultra"),
        ("Apple M2 Ultra", "M2", "ultra"),
        ("Apple M3 Pro", "M3", "pro"),
        ("Apple M4", "M4", "base"),
        ("Apple M4 Max", "M4", "max"),
        ("Apple M5", "M5", "base"),
        ("Apple M6 Max", "M6", "max"),
        # system_profiler's GPU line carries the tier after the family.
        ("Apple M2 Max GPU (38-core)", "M2", "max"),
        ("Apple M3 (10-core)", "M3", "base"),
        # Linux's devicetree model and macOS's brand string agree on this form.
        ("Apple Silicon", None, None),
    ],
)
def test_chip_tier_names_family_and_tier(label, family, tier):
    assert chip_tier(label) == (family, tier)


def test_unknown_silicon_has_no_tier_rather_than_a_guess():
    assert chip_tier("AMD Ryzen 9 7950X") == (None, None)
    assert chip_tier("") == (None, None)
    assert chip_tier("Apple Watch") == (None, None)


def test_a_chip_nobody_has_shipped_yet_is_read_like_the_others():
    assert chip_tier("Apple M12 Max") == ("M12", "max")
    assert chip_tier("Apple Mac mini (M12)") == ("M12", "base")


# --- power mode ----------------------------------------------------------------


def test_power_mode_reads_macos_low_power_setting():
    # `pmset -g` prints "Lowpowermode: 1" when the user enabled Low Power Mode.
    run = fake_run({("pmset", "-g"): "Currently in use:\n lowpowermode      1\n"})
    assert host_profile.power_mode("darwin", run=run, root=Path("/nonexistent")) == PowerMode.low_power


def test_power_mode_is_performance_on_macos_when_low_power_is_off():
    run = fake_run({("pmset", "-g"): "Currently in use:\n lowpowermode      0\n"})
    assert host_profile.power_mode("darwin", run=run, root=Path("/nonexistent")) == PowerMode.performance


def test_power_mode_reads_linux_powerprofilesctl():
    run = fake_run({("powerprofilesctl", "get"): "power-saver\n"})
    assert host_profile.power_mode("linux", run=run, root=Path("/nonexistent")) == PowerMode.low_power
    run = fake_run({("powerprofilesctl", "get"): "performance\n"})
    assert host_profile.power_mode("linux", run=run, root=Path("/nonexistent")) == PowerMode.performance


def test_linux_balanced_profile_is_full_performance_when_plugged_in():
    # "balanced" is the everyday profile of an ordinary plugged-in Linux laptop and
    # limits nothing. Treating it as low power would have put every such machine
    # into the conservative spill mode.
    run = fake_run({("powerprofilesctl", "get"): "balanced\n"})
    assert host_profile.power_mode("linux", run=run, root=Path("/nonexistent")) == PowerMode.performance


def test_power_mode_on_linux_battery_overrides_a_performance_profile(tmp_path):
    # On battery the machine is power-limited whatever the profile claims.
    (tmp_path / "sys/class/power_supply/BAT0").mkdir(parents=True)
    (tmp_path / "sys/class/power_supply/BAT0/uevent").write_text("POWER_SUPPLY_STATUS=Discharging\n")
    run = fake_run({("powerprofilesctl", "get"): "performance\n"})
    assert host_profile.power_mode("linux", run=run, root=tmp_path) == PowerMode.low_power


def test_power_mode_is_unknown_when_the_os_gives_no_answer():
    # Unknown changes no decision: an unprofiled host is priced exactly as before.
    assert host_profile.power_mode("darwin", run=fake_run({}), root=Path("/nonexistent")) == PowerMode.unknown
    assert host_profile.power_mode("linux", run=fake_run({}), root=Path("/nonexistent")) == PowerMode.unknown
    assert host_profile.power_mode("freebsd", run=never, root=Path("/nonexistent")) == PowerMode.unknown


# --- the whole profile ---------------------------------------------------------


def test_profile_reports_every_signal_the_brief_names(tmp_path):
    run = fake_run(
        {
            ("sysctl", "-n", "machdep.cpu.brand_string"): "Apple M3 Max\n",
            ("sysctl", "-n", "hw.memsize"): "34359738368\n",
            ("sysctl", "-n", "hw.optional.arm64"): "1\n",
            ("system_profiler", "SPDisplaysDataType", "-json"): json.dumps(
                {"SPDisplaysDataType": [{"sppci_model": "Apple M3 Max", "sppci_cores": "30"}]}
            ),
            ("pmset", "-g"): "Currently in use:\n lowpowermode      0\n",
        }
    )
    profile = profile_host(
        system="darwin",
        run=run,
        root=tmp_path,
        ram_read_Bps=lambda: 80.0e9,
        ssd_read_Bps=lambda: 7.0e9,
        ssd_random_read_Bps=lambda: 400.0e6,
    )
    assert profile.chip_family == "M3" and profile.chip_tier == "max"
    assert profile.ram_read_Bps == 80.0e9
    assert profile.ssd_seq_read_Bps == 7.0e9
    assert profile.ssd_random_read_Bps == 400.0e6
    assert profile.power == PowerMode.performance
    # The accelerator classes the conductor routes between.
    assert profile.has_ane is True
    assert "gpu" in profile.accelerator_kinds


def test_nax_is_reported_as_undetectable_rather_than_omitted():
    # The brief names NAX (the M6 neural accelerator). Nothing in this repo has
    # ever detected, probed or routed to one, so this build cannot report it as
    # present. Saying so is the honest answer; a name match with nothing behind
    # it would be a fabricated capability.
    run = fake_run(
        {
            ("sysctl", "-n", "machdep.cpu.brand_string"): "Apple M6 Max\n",
            ("sysctl", "-n", "hw.memsize"): "34359738368\n",
            ("sysctl", "-n", "hw.optional.arm64"): "1\n",
        }
    )
    profile = profile_host(system="darwin", run=run, root=Path("/nonexistent"))
    assert profile.chip_family == "M6"
    assert profile.nax == "undetectable"
    assert any("nax" in note.lower() for note in profile.notes)
    # And it is not mistaken for the ANE, which is a different accelerator.
    assert "nax" not in profile.accelerator_kinds

def test_sme_level_reads_sme2_from_linux_cpuinfo(tmp_path):
    (tmp_path / "proc").mkdir()
    (tmp_path / "proc" / "cpuinfo").write_text(
        "Processor\t: 0\nFeatures\t: fp asimd aes sme sme2 smef16f32\n"
    )
    assert sme_level(system="linux", root=tmp_path) == SmeState.sme2


def test_sme_level_distinguishes_plain_sme_from_none(tmp_path):
    (tmp_path / "proc").mkdir()
    (tmp_path / "proc" / "cpuinfo").write_text("Features\t: fp asimd aes pmull sha2\n")
    assert sme_level(system="linux", root=tmp_path) == SmeState.none
    (tmp_path / "proc" / "cpuinfo").write_text("Features\t: fp asimd aes sme smef32f32\n")
    assert sme_level(system="linux", root=tmp_path) == SmeState.sme


def test_sme_level_is_undetectable_without_a_features_line(tmp_path):
    (tmp_path / "proc").mkdir()
    assert sme_level(system="linux", root=tmp_path) == SmeState.undetectable


def test_sme_level_reads_a_darwin_sysctl_when_the_os_answers():
    run = fake_run({("sysctl", "-n", "hw.optional.arm.FEAT_SME2"): "1\n"})
    assert sme_level(system="darwin", run=run) == SmeState.sme2


def test_darwin_without_an_sme_answer_is_undetectable_not_a_guess():
    run = fake_run({})
    assert sme_level(system="darwin", run=run) == SmeState.undetectable


def test_profile_round_trip_carries_the_sme_state(tmp_path):
    (tmp_path / "proc").mkdir()
    (tmp_path / "proc" / "cpuinfo").write_text("Features\t: fp asimd aes sme sme2\n")
    profile = profile_host(system="linux", root=tmp_path, ram_read_Bps=lambda: 1.0e9)
    assert profile.sme == SmeState.sme2
    path = tmp_path / "profile.json"
    host_profile.save(profile, path)
    assert host_profile.load(path).sme == SmeState.sme2


def test_unmeasured_bandwidth_is_zero_and_flagged_not_estimated(tmp_path):
    def unavailable():
        raise TimeoutError("the probe could not run on this host")

    run = fake_run(
        {
            ("sysctl", "-n", "machdep.cpu.brand_string"): "Apple M2\n",
            ("sysctl", "-n", "hw.memsize"): "17179869184\n",
            ("sysctl", "-n", "hw.optional.arm64"): "1\n",
        }
    )
    profile = profile_host(
        system="darwin",
        run=run,
        root=tmp_path,
        ram_read_Bps=unavailable,
        ssd_read_Bps=unavailable,
        ssd_random_read_Bps=unavailable,
    )
    assert profile.ram_read_Bps == 0
    assert profile.ssd_seq_read_Bps == 0
    assert profile.ssd_random_read_Bps == 0
    # Each unmeasured fact is named, so a reader can see it was not estimated.
    assert "ram bandwidth: unmeasured" in profile.notes
    assert "ssd sequential read: unmeasured" in profile.notes


def test_profile_json_round_trips_and_carries_a_version(tmp_path):
    run = fake_run({("pmset", "-g"): " lowpowermode      1\n"})
    profile = profile_host(
        system="darwin",
        run=run,
        root=tmp_path,
        ram_read_Bps=lambda: 50e9,
        ssd_read_Bps=lambda: 2e9,
        ssd_random_read_Bps=lambda: 100e6,
    )
    path = tmp_path / "host-profile.json"
    host_profile.save(profile, path)
    data = json.loads(path.read_text())
    assert data["version"] == host_profile.VERSION
    assert data["chip"] == {"family": None, "tier": None}
    assert data["ram_read_Bps"] == 50e9
    assert data["power"] == "low_power"
    # What a file must preserve is every fact a decision reads. The inventory is
    # context gathered at probe time, not part of the profile's identity.
    restored = host_profile.load(path)
    for field in ("chip_family", "chip_tier", "power", "ram_read_Bps", "ssd_seq_read_Bps", "ssd_random_read_Bps"):
        assert getattr(restored, field) == getattr(profile, field), field


# --- thermal state and hardware signature ---------------------------------------

NVIDIA_THERMAL = ("nvidia-smi", *host_profile.NVIDIA_THERMAL)


@pytest.mark.parametrize(
    ("system", "outputs", "state"),
    [
        # What macOS prints on a machine that has never been limited (read on an M1 Ultra, 2026-12-16).
        ("darwin", {("pmset", "-g", "therm"): "Note: No thermal warning level has been recorded\n"
                    "Note: No performance warning level has been recorded\n"
                    "Note: No CPU power status has been recorded\n"}, ThermalState.nominal),
        ("darwin", {("pmset", "-g", "therm"): "CPU_Scheduler_Limit \t= 100\nCPU_Speed_Limit \t= 100\n"},
         ThermalState.nominal),
        ("darwin", {("pmset", "-g", "therm"): "CPU_Scheduler_Limit \t= 100\nCPU_Speed_Limit \t= 63\n"},
         ThermalState.throttled),
        ("darwin", {MACOS_THERMAL: "0\n"}, ThermalState.nominal),
        ("darwin", {MACOS_THERMAL: "1\n"}, ThermalState.nominal),
        ("darwin", {MACOS_THERMAL: "2\n"}, ThermalState.throttled),
        ("darwin", {MACOS_THERMAL: "3\n"}, ThermalState.throttled),
        ("darwin", {MACOS_THERMAL: "4\n"}, ThermalState.unknown),
        ("darwin", {MACOS_THERMAL: "2\n", ("pmset", "-g", "therm"): "CPU_Speed_Limit = 100"}, ThermalState.throttled),
        ("darwin", {MACOS_THERMAL: "0\n", ("pmset", "-g", "therm"): "CPU_Speed_Limit = 63"}, ThermalState.throttled),
        ("linux", {NVIDIA_THERMAL: "Not Active, Not Active\n"}, ThermalState.nominal),
        ("linux", {NVIDIA_THERMAL: "Not Active, Not Active, 88\n"}, ThermalState.nominal),
        ("linux", {NVIDIA_THERMAL: "[N/A], Active, [N/A]\n"}, ThermalState.throttled),
        ("linux", {NVIDIA_THERMAL: "Not Active, Not Active\nNot Active, Active\n"}, ThermalState.throttled),
        ("linux", {NVIDIA_THERMAL: "[N/A], [N/A]\n"}, ThermalState.unknown),
        ("linux", {}, ThermalState.unknown),
        ("darwin", {}, ThermalState.unknown),
        ("windows", {}, ThermalState.unknown),
    ],
)
def test_thermal_state_is_the_os_answer_or_unknown(system, outputs, state):
    assert host_profile.thermal_state(system, run=fake_run(outputs)) == state


def test_thermal_cpu_zone_without_nvidia_ignores_unrelated_sensors(tmp_path):
    sysfs = tmp_path / "sys/class"
    disk = sysfs / "hwmon/hwmon0"
    disk.mkdir(parents=True)
    (disk / "name").write_text("nvme\n")
    (disk / "temp1_input").write_text("99000\n")
    zone = sysfs / "thermal/thermal_zone0"
    zone.mkdir(parents=True)
    (zone / "type").write_text("x86_pkg_temp\n")
    (zone / "temp").write_text("91000\n")
    run = fake_run({})
    assert host_profile.thermal_state("linux", root=tmp_path, run=run) == ThermalState.unknown
    assert host_profile.thermal_state("linux", root=tmp_path, run=run, cpu_limit_c=90) == ThermalState.throttled
    (zone / "temp").unlink()
    assert host_profile.thermal_state("linux", root=tmp_path, run=run, cpu_limit_c=90) == ThermalState.unknown


def _with(*accelerators, ram=64 * 2**30):
    inventory = HostInventory("h", "linux", "", "x86_64", "cpu", 8, ram, tuple(accelerators), (), "")
    return host_profile.HostProfile(chip_family=None, chip_tier=None, power=PowerMode.performance,
                                    ram_read_Bps=50e9, inventory=inventory)


def test_the_hardware_signature_changes_with_the_hardware_and_not_with_the_run():
    gpu = Accelerator("gpu", "nvidia", "NVIDIA GeForce RTX 3090", "nvidia", dedicated_memory_bytes=24 * 2**30,
                      compute_capability="8.6")
    base = hardware_signature(_with(gpu).inventory)
    egpu = Accelerator("gpu", "nvidia", "NVIDIA GeForce RTX 5060 Ti", "nvidia", dedicated_memory_bytes=16 * 2**30,
                       compute_capability="12.0")
    assert hardware_signature(_with(gpu, egpu).inventory) != base
    assert hardware_signature(_with(gpu, ram=128 * 2**30).inventory) != base
    # Measured bandwidth, power and thermal state vary run to run on the same machine.
    busy = replace(_with(gpu), ram_read_Bps=20e9, power=PowerMode.low_power, thermal=ThermalState.throttled)
    assert hardware_signature(busy.inventory) == base


def test_a_saved_profile_keeps_the_signature_and_every_accelerator_fact(tmp_path):
    gpu = Accelerator("gpu", "nvidia", "NVIDIA GB10", "nvidia", compute_capability="12.1")
    profile = _with(gpu)
    path = tmp_path / "host-profile.json"
    host_profile.save(profile, path)
    data = json.loads(path.read_text())
    assert data["accelerator_detail"] == [{"kind": "gpu", "vendor": "nvidia", "name": "NVIDIA GB10",
                                           "memory_bytes": None, "unified_memory": None,
                                           "compute_capability": "12.1", "cores": None}]
    assert data["thermal"] == "unknown" and data["ram_bytes"] == 64 * 2**30
    assert data["hardware_signature"] == hardware_signature(profile.inventory)
    # Read back and written again, the machine is still the same machine.
    assert host_profile.to_json(host_profile.load(path))["hardware_signature"] == data["hardware_signature"]


def test_load_refuses_a_future_version_rather_than_misreading_it(tmp_path):
    path = tmp_path / "host-profile.json"
    path.write_text(json.dumps({"version": host_profile.VERSION + 1, "power": "performance"}))
    with pytest.raises(host_profile.UnsupportedProfile):
        host_profile.load(path)


@pytest.mark.parametrize(
    ("label", "family", "tier"),
    [
        # Linux devicetree `model`, read verbatim from the two lab hosts:
        # /sys/firmware/devicetree/base/model. The M6's /proc/cpuinfo carries no
        # `model name` line, so this string is the only chip label it has, and
        # the "Apple <M-number>" form the other probes print never appears in it.
        ("Apple Mac mini (M6)", "M6", "base"),
        ("Apple MacBook Pro (13-inch, M1, 2020)", "M1", "base"),
        ("Apple MacBook Pro (16-inch, M1 Max, 2021)", "M1", "max"),
    ],
)
def test_chip_tier_reads_the_devicetree_model_form(label, family, tier):
    assert chip_tier(label) == (family, tier)


def _m6_shaped_root(root: Path) -> None:
    """The M6 mini's neural hardware as this host actually reports it: two accel
    devices bound to `ane_h18`, both `apple,t8152-ane` in the devicetree. No NAX
    node exists anywhere in the tree (checked across /sys/firmware/devicetree/base)."""
    (root / "proc").mkdir(parents=True)
    (root / "proc/meminfo").write_text("MemTotal:       32614400 kB\n")
    (root / "proc/cpuinfo").write_text("processor\t: 0\nCPU implementer\t: 0x61\n")
    for index in (0, 1):
        dev = root / f"sys/devices/platform/accel{index}-dev"
        (root / "sys/bus/platform/drivers/ane_h18").mkdir(parents=True, exist_ok=True)
        dev.mkdir(parents=True)
        (dev / "driver").symlink_to(root / "sys/bus/platform/drivers/ane_h18")
        (dev / "of_node").mkdir()
        (dev / "of_node/compatible").write_bytes(b"apple,t8152-ane\x00")
        accel = root / f"sys/class/accel/accel{index}"
        accel.mkdir(parents=True)
        (accel / "device").symlink_to(dev)
    base = root / "sys/firmware/devicetree/base"
    base.mkdir(parents=True)
    (base / "model").write_bytes(b"Apple Mac mini (M6)\x00")


def test_nax_probe_reports_absent_on_a_host_that_has_none(tmp_path):
    # The probe can run here, so "no NAX node" is a fact it can state, not a
    # guess: the M6's only neural device is the ANE.
    _m6_shaped_root(tmp_path)
    assert host_profile.nax_state(system="linux", root=tmp_path) == "absent"


def test_nax_probe_reports_undetectable_where_it_cannot_look():
    assert host_profile.nax_state(system="darwin", root=Path("/nonexistent")) == "undetectable"
    assert host_profile.nax_state(system="linux", root=Path("/nonexistent")) == "undetectable"


def test_nax_probe_would_report_present_if_a_node_existed(tmp_path):
    # The probe is not hardcoded to a verdict: a host that does expose a NAX node
    # is reported as having one. The node sits where the ANE's does, in the
    # devicetree, carrying its own compatible string.
    _m6_shaped_root(tmp_path)
    node = tmp_path / "sys/firmware/devicetree/base/nax"
    node.mkdir(parents=True)
    (node / "compatible").write_bytes(b"apple,t8152-nax\x00")
    assert host_profile.nax_state(system="linux", root=tmp_path) == "present"


def test_a_saved_profile_with_an_unknown_nax_state_is_refused(tmp_path):
    # The field carries one of three states now, so a file naming a fourth is
    # not silently loaded as fact.
    profile = profile_host(system="darwin", run=fake_run({}), root=Path("/nonexistent"))
    path = tmp_path / "host.json"
    host_profile.save(profile, path)
    data = json.loads(path.read_text())
    data["nax"] = "maybe"
    path.write_text(json.dumps(data))
    with pytest.raises(host_profile.UnsupportedProfile):
        host_profile.load(path)
