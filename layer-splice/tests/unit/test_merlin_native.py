"""Run Merlin's native argmax parity tests in the offline pytest gate."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

NATIVE = Path(__file__).resolve().parents[2] / "native"
CXX = os.environ.get("CXX") or shutil.which("c++")


@pytest.mark.skipif(not CXX, reason="needs a C++17 compiler")
def test_merlin_exact_argmax(tmp_path):
    exe = tmp_path / "test_merlin_head"
    subprocess.run(
        [CXX, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
         NATIVE / "test_merlin_head.cpp", "-o", exe],
        check=True, timeout=60,
    )
    subprocess.run([exe], check=True, timeout=60)
