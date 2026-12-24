"""Where ls-worker-llamacpp cuts a recurrent model's prompt. CI never runs `make -C native test`, so this does."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

NATIVE = Path(__file__).resolve().parents[2] / "native"
CXX = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")


@pytest.mark.skipif(not CXX, reason="needs a C++17 compiler")
def test_a_rooted_prompt_is_cut_like_an_ordinary_one(tmp_path):
    exe = tmp_path / "test_prompt_cuts"
    subprocess.run([CXX, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(exe),
                    str(NATIVE / "test_prompt_cuts.cpp")], check=True)
    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True, timeout=60).stdout
    assert out == "PASS prompt cuts\n"
