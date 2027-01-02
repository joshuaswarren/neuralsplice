"""ls-worker-strata-q4 --slots N: every slot's greedy IDs equal the lone --slots 1 run.

Runs the worker's real serve loops over the fake engine of native/test_q4_slots.cpp.
bench_strata_q4_slots.py makes the same comparison on a GPU with the real worker.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parents[1]
NATIVE = TESTS.parent / "native"
sys.path.insert(0, str(TESTS))
import bench_strata_q4_slots as q4  # noqa: E402

GEN = 24
PROMPTS = [[(7 * p + 3 * i + 1) % 997 for i in range(n)] for p, n in enumerate((3, 17, 5, 40, 1, 9, 64, 12))]


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    cxx = os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")
    cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
    if not cxx or not cc:
        pytest.skip("C/C++ compiler unavailable")
    out = tmp_path_factory.mktemp("q4slots")
    subprocess.run([cc, "-O2", "-std=c99", "-I", NATIVE, "-c", NATIVE / "lsp1.c", "-o", out / "lsp1.o"], check=True)

    def compile_worker(name: str, *defines: str) -> str:
        subprocess.run([cxx, "-O2", "-Wall", "-Wextra", "-Werror", "-std=c++17", *defines, "-I", NATIVE,
                        NATIVE / "test_q4_slots.cpp", out / "lsp1.o", "-o", out / name, "-lpthread"], check=True)
        return str(out / name)

    return {"worker": compile_worker("worker"), "planted": compile_worker("planted", "-DLS_Q4_PLANT_SLOT_MIXUP")}


@pytest.fixture(scope="module")
def lone(build):
    return q4.lone_runs(build["worker"], [], PROMPTS, GEN)


@pytest.mark.parametrize("slots", q4.SLOT_COUNTS)
def test_slots_match_the_lone_run(build, lone, slots):
    with q4.Worker(build["worker"], slots, []) as w:
        assert q4.mismatches(w, PROMPTS, lone, GEN) == []


@pytest.mark.parametrize("slots", q4.SLOT_COUNTS[1:])
def test_planted_kv_mixup_is_caught(build, lone, slots):
    with q4.Worker(build["planted"], slots, []) as w:
        assert q4.mismatches(w, PROMPTS, lone, GEN)


@pytest.mark.parametrize("words,shape,flags,reason", [
    ([5, 6], (1, 2, 0), 0, "LSP1_SLOTS records only"),
    ([0, 5, 1, 6], (2, 2, 0), q4.mb.FLAG_SLOTS, "empty slot"),
    ([2, 5], (1, 2, 0), q4.mb.FLAG_SLOTS, "slot out of range"),
    ([0, 5, 6, 1, 7, 8], (2, 3, 0), q4.mb.FLAG_SLOTS, "invalid slot record shape"),
    ([q4.NO_SLOT, 2], (1, 2, 0), q4.RESET | q4.mb.FLAG_SLOTS, "invalid slot reset"),
])
def test_bad_records_are_refused(build, words, shape, flags, reason):
    with q4.Worker(build["worker"], 2, []) as w:
        w.send(words, shape, flags)
        with pytest.raises(RuntimeError, match=reason):
            w.recv()


def test_a_slot_twice_in_one_step_is_refused(build):
    with q4.Worker(build["worker"], 2, []) as w:
        w.prefill(0, [1, 2, 3])
        with pytest.raises(RuntimeError, match="a slot twice"):
            w.step([0, 0], [4, 5])


def test_live_slot_refuses_a_second_prompt(build):
    with q4.Worker(build["worker"], 2, []) as w:
        w.prefill(0, [1, 2, 3])
        with pytest.raises(RuntimeError, match="slot 0 is live"):
            w.prefill(0, [4, 5, 6])
