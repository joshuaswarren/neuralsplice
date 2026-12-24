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
