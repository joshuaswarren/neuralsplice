"""Suite-wide fixtures.

The SHM-mailbox tests load ``native/liblsp1.so`` through ctypes. On a fresh
checkout that file does not exist until ``make -C native`` runs, and the
failure surfaces as an opaque OSError mid-test. Build it here once per
session so ``pytest`` works before a manual make; hosts without a C
toolchain still fail the dependent tests honestly.
"""

import os
import shutil
import subprocess

import pytest

# Set before test collection imports NumPy; children inherit the same budget.
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")

# Unit tests must never read or write the operator's real per-box state
# (~/.local/state/neuralsplice). Persistence tests opt back in explicitly.
os.environ.setdefault("SPLICE_NO_PERSIST", "1")

_HERE = os.path.dirname(os.path.abspath(__file__))
_NATIVE = os.path.normpath(os.path.join(_HERE, os.pardir, "native"))
_LIB = os.path.join(_NATIVE, "liblsp1.so")


@pytest.fixture(scope="session", autouse=True)
def _liblsp1_built():
    if os.environ.get("LSP1_LIB"):
        return
    if not (shutil.which("make") and (shutil.which("cc") or shutil.which("gcc"))):
        return
    # Let make check timestamps: a pre-existing liblsp1.so can be stale.
    subprocess.run(
        ["make", "-C", _NATIVE, "liblsp1.so"],
        check=True, capture_output=True, text=True)


@pytest.fixture
def private_shm(tmp_path, monkeypatch):
    """A mailbox directory of this test's own, for liblsp1, mailbox.py and child processes.

    Under /dev/shm a session name is shared by every pytest worker and every run on the host,
    so tests that reuse a name delete or answer each other's channels.
    """
    from layersplice import mailbox

    monkeypatch.setenv("LSP1_SHM_DIR", str(tmp_path))
    monkeypatch.setattr(mailbox, "_SHM_DIR", str(tmp_path))


# Live gates (test_*_live.py) need real hardware, pinned model checkouts and
# engine sources; several of them fail loudly at import or first fixture when
# those inputs are absent, which used to abort the whole collection. A bare
# `pytest` skips them; run one deliberately by path, or set SPLICE_RUN_LIVE=1
# to include them in a directory run. Explicit file arguments bypass this
# ignore, so `pytest tests/test_x_live.py` always reaches the gate.
import os as _os

if not _os.environ.get("SPLICE_RUN_LIVE"):
    collect_ignore_glob = ["*_live.py"]
