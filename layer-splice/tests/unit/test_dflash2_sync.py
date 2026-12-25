"""Exercise the production DFlash2 drafter against a CPU-only llama.cpp API double."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

NATIVE = Path(__file__).resolve().parents[2] / "native"
CXX = os.environ.get("CXX") or shutil.which("c++")


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    if not CXX:
        pytest.skip("needs a C++ compiler")
    exe = tmp_path_factory.mktemp("dflash2-sync") / "test_dflash2_sync"
    subprocess.run([CXX, "-std=c++17", "-O2", "-Wall", "-Wextra",
                    "-I", NATIVE / "test_doubles" / "dflash2",
                    NATIVE / "test_dflash2_sync.cpp", "-o", exe], check=True, timeout=60)
    return exe


@pytest.mark.parametrize("scenario", [
    "load", "no-trim", "init", "draft-trim", "overwrite-trim", "process", "gap", "reject-and-continue",
])
def test_dflash2_sync(driver, scenario):
    subprocess.run([driver, scenario], check=True, timeout=10)
