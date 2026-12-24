"""Exercise the native VERIFY probe with fake logits; no model or device runtime."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("c++") is None, reason="requires a host C++ compiler")
def test_native_verify_rows(tmp_path):
    native = Path(__file__).resolve().parents[2] / "native"
    binary = tmp_path / "test_verify_rows"
    build = subprocess.run(["c++", "-std=c++17", "-O2", str(native / "test_verify_rows.cpp"),
                            "-o", str(binary)], capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stdout + run.stderr
    assert "PASS verify rows" in run.stdout
