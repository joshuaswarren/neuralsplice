"""Run the native managed VERIFY and rollback contracts in the offline pytest lane."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

NATIVE = Path(__file__).resolve().parents[2] / "native"
CC = os.environ.get("CC") or shutil.which("cc")
CXX = os.environ.get("CXX") or shutil.which("c++")


@pytest.mark.skipif(os.name != "posix" or not CC or not CXX, reason="needs POSIX and C/C++ compilers")
def test_native_managed_verify(tmp_path):
    lsp1 = tmp_path / "lsp1.o"
    exe = tmp_path / "test_managed"
    subprocess.run([CC, "-std=c11", "-O2", "-c", NATIVE / "lsp1.c", "-o", lsp1], check=True, timeout=60)
    subprocess.run([CXX, "-std=c++17", "-O2", NATIVE / "test_managed.cpp", lsp1,
                    "-pthread", "-o", exe], check=True, timeout=60)
    subprocess.run([exe], check=True, timeout=60)


@pytest.mark.skipif(not CXX, reason="needs a C++ compiler")
@pytest.mark.parametrize("name", ["test_verify_limit", "test_verify_rows"])
def test_cpu_verify_calibration_contract(tmp_path, name):
    exe = tmp_path / name
    subprocess.run([CXX, "-std=c++17", "-O2", NATIVE / f"{name}.cpp", "-o", exe], check=True, timeout=60)
    subprocess.run([exe], check=True, timeout=60)
