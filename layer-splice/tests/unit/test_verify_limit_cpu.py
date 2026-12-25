"""Compile the native VERIFY limit and rollback admission policy without llama.cpp."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(os.name != "posix", reason="needs a POSIX C++ toolchain")
def test_native_verify_limit_and_q4_rollback_widths(tmp_path):
    cxx = os.environ.get("CXX") or shutil.which("c++")
    if not cxx:
        pytest.skip("needs a C++ compiler")
    source = Path(__file__).resolve().parents[2] / "native" / "test_verify_limit.cpp"
    binary = tmp_path / "verify-limit"
    subprocess.run([cxx, "-std=c++17", "-O2", source, "-o", binary], check=True, timeout=60)
    subprocess.run([binary], check=True, timeout=30)
