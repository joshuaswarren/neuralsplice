"""Exercise native VERIFY admission and Q4 dispatch without a model or device runtime."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("c++") is None, reason="requires a host C++ compiler")
@pytest.mark.parametrize(("case", "message"), [
    ("verify_rows", "PASS verify rows"),
    ("qualia_q4_verify", "PASS Qualia Q4 dispatch and layout"),
])
def test_native_verify_rows(tmp_path, case, message):
    native = Path(__file__).resolve().parents[2] / "native"
    binary = tmp_path / f"test_{case}"
    build = subprocess.run(["c++", "-std=c++17", "-O2", str(native / f"test_{case}.cpp"),
                            "-o", str(binary)], capture_output=True, text=True, timeout=120)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stdout + run.stderr
    assert message in run.stdout
