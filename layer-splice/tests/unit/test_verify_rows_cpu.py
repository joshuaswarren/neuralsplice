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


@pytest.mark.skipif(
    shutil.which("cmake") is None or shutil.which("nvcc") is None,
    reason="requires CMake and a CUDA toolkit; does not require a GPU",
)
def test_qualia_sm80_target_compiles(tmp_path):
    native = Path(__file__).resolve().parents[2] / "native"
    configure = subprocess.run(
        ["cmake", "-S", str(native), "-B", str(tmp_path), "-DLS_QUALIA_Q4=ON",
         "-DCMAKE_CUDA_ARCHITECTURES=80-real", f"-DCMAKE_CUDA_COMPILER={shutil.which('nvcc')}"],
        capture_output=True, text=True, timeout=120,
    )
    assert configure.returncode == 0, configure.stdout + configure.stderr
    build = subprocess.run(
        ["cmake", "--build", str(tmp_path), "--target", "ls_qualia_q4_verify", "--parallel", "1"],
        capture_output=True, text=True, timeout=120,
    )
    assert build.returncode == 0, build.stdout + build.stderr
