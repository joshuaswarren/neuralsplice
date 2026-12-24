"""The advertised accelerator kind comes from the tool that answered, not from the product name."""

import subprocess
from types import SimpleNamespace

import pytest

from oecp import discover


@pytest.mark.parametrize("line, name", [
    ("Tesla T4, 15360 MiB", "Tesla T4"),
    ("Quadro P4000, 8192 MiB", "Quadro P4000"),
    ("NVIDIA GeForce RTX 3090, 24576 MiB", "NVIDIA GeForce RTX 3090"),
])
def test_whatever_nvidia_smi_lists_is_cuda(monkeypatch, line, name):
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: SimpleNamespace(stdout=line + "\n"))
    got = discover._gpu_summary()
    assert (got["accelerator_kind"], got["device_name"]) == ("cuda", name)
    assert got["memory_total_bytes"] == int(line.split()[-2]) * 2**20


@pytest.mark.parametrize("listing", ["Small, 8192 MiB\nLarge, 32768 MiB", "Large, 32768 MiB\nSmall, 8192 MiB"])
def test_the_gpu_with_the_most_memory_is_reported_whatever_slot_it_is_in(monkeypatch, listing):
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: SimpleNamespace(stdout=listing + "\n"))
    got = discover._gpu_summary()
    assert (got["device_name"], got["memory_total_bytes"]) == ("Large", 32 << 30)


def test_without_nvidia_smi_the_kind_is_unknown(monkeypatch):
    def missing(*_a, **_kw):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", missing)
    assert discover._gpu_summary()["accelerator_kind"] == "unknown"


@pytest.mark.parametrize("error", [
    pytest.param(subprocess.CalledProcessError(1, "nvidia-smi"), id="nonzero exit"),
    pytest.param(subprocess.TimeoutExpired("nvidia-smi", 5), id="timeout"),
])
def test_a_failing_nvidia_smi_is_unknown_just_like_a_missing_one(monkeypatch, error):
    def broken(*_a, **_kw):
        raise error

    monkeypatch.setattr(subprocess, "run", broken)
    got = discover._gpu_summary()
    assert got["accelerator_kind"] == "unknown"


def test_an_nvidia_smi_that_prints_nothing_is_unknown(monkeypatch):
    monkeypatch.setattr(subprocess, "run",
                        lambda *_a, **_kw: SimpleNamespace(stdout="   \n"))
    assert discover._gpu_summary()["accelerator_kind"] == "unknown"


def test_a_row_without_a_readable_memory_still_names_the_device(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *_a, **_kw: SimpleNamespace(
        stdout="NVIDIA GeForce RTX 3090, [Not Available]\n"))
    got = discover._gpu_summary()
    assert (got["accelerator_kind"], got["device_name"]) == ("cuda", "NVIDIA GeForce RTX 3090")
    assert "memory_total_bytes" not in got
