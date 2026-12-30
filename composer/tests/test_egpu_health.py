import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest

from hccomposer import host_profile, router_pool
from hccomposer.egpu_health import DeviceHealth, probe_local_egpus
from hccomposer.router_pool import ChatAdmissionGate, EgpuThermalError, EgpuWorkers


def test_probe_matches_per_device_throttle_and_free_vram_by_pci_address(tmp_path):
    amd = tmp_path / "sys/bus/pci/devices/0001:03:00.0"
    sensor = amd / "hwmon/hwmon4"
    sensor.mkdir(parents=True)
    (sensor / "temp1_input").write_text("84000")
    (amd / "mem_info_vram_total").write_text(str(16 << 30))
    (amd / "mem_info_vram_used").write_text(str(6 << 30))
    run = Mock(return_value=(
        "Not Active, Active, 72, 00000000:0B:00.0, 512\n"
        "Active, Not Active, 90, 00000000:04:00.0, 8000\n"  # not in pool
        "Not Active, Not Active, 70, 00000000:0A:00.0, 0\n"
        "[N/A], [N/A], [N/A], 00000000:0C:00.0, [N/A]\n"
    ))
    buses = {"0001:03:00.0", "0000:0b:00.0", "0000:0a:00.0", "0000:0c:00.0"}
    assert probe_local_egpus(buses, root=tmp_path, run=run) == {
        "0001:03:00.0": DeviceHealth(0, 10 << 30),
        "0000:0b:00.0": DeviceHealth(1, 512 << 20),
        "0000:0a:00.0": DeviceHealth(0, 0),
        "0000:0c:00.0": DeviceHealth(None, None),
    }
    run.assert_called_once()
    assert "pci.bus_id,memory.free" in run.call_args.args[0][1]
    (sensor / "temp1_input").write_text("85000")
    run.side_effect = FileNotFoundError
    assert probe_local_egpus(buses, root=tmp_path, run=run)["0001:03:00.0"] == DeviceHealth(1, 10 << 30)


@pytest.mark.parametrize("threshold", [-1, True, 0.5, "1"])
def test_bad_threshold_is_not_silently_coerced(threshold):
    with pytest.raises(ValueError, match="egpu_thermal_threshold"):
        EgpuWorkers({}, thermal_threshold=threshold)


def test_hot_idle_peer_rejects_new_and_queued_slots_without_revoking_lease(monkeypatch, capsys):
    monkeypatch.setattr(host_profile, "thermal_state", Mock(return_value=host_profile.ThermalState.nominal))
    readings = {"a": DeviceHealth(0, 100), "b": DeviceHealth(1, 200)}
    monkeypatch.setattr(router_pool, "_worker_health", readings.__getitem__)
    workers = EgpuWorkers({"gpu1": "a", "gpu2": "b"}, thermal_threshold=1)
    gate = ChatAdmissionGate(max_inflight=2, max_inflight_tokens=10, egpu_workers=workers, engine="gpu1")
    with ThreadPoolExecutor(1) as pool, gate.admit(10):
        pending = pool.submit(gate.acquire, 1, timeout_s=3)
        deadline = time.monotonic() + 1
        while not gate.stats()["queued"] and time.monotonic() < deadline:
            time.sleep(0.001)
        assert gate.stats()["queued"] == 1
        readings["b"] = DeviceHealth(2, 200)
        gate.tick()
        with pytest.raises(EgpuThermalError, match=r"gpu2.*2 exceeds threshold 1"):
            pending.result(timeout=1)
        assert gate.stats()["queued"] == 0
        assert gate.stats()["active_inflight"] == workers.active == 1
    with pytest.raises(EgpuThermalError):
        gate.acquire(1, prefix_key="cold", timeout_s=0)
    assert workers.active == gate.stats()["active_tokens"] == 0
    assert gate.stats()["admitted_total"] == 1
    assert len(capsys.readouterr().err.splitlines()) == 1
    readings["b"] = DeviceHealth(1, 0)
    gate.tick()
    with gate.admit(1, prefix_key="cold", timeout_s=0):
        assert gate.stats()["prefix_waits_total"] == 0
        assert gate.stats()["admitted_total"] == 2
