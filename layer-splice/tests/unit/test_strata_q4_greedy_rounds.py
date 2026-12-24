"""Greedy parity of the Strata Q4 managed round across every draft-width schedule.

Neural Reflex mixes K=0 rounds into managed decode. On an RTX 3090 a request that opened with
them replayed its first tokens (7/24 short requests matched plain decode; 24/24 with
LS_MANAGED_REFLEX=0). These tests compile the SDK functions out of the tracked patches, so they
run the shipped source, without CUDA.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SERIES = ROOT / "receipts/2026-12-19-rtx3090-strata-e2e-managed/strata-rtx3090-e2e-defaults.diff"
FIX = ROOT / "layer-splice/native/strata-q4-greedy-plain-step.patch"
MODEL = ROOT / "layer-splice/tests/fixtures/q4_greedy_rounds.cpp"
RUNNER = "engine/src/q4lite/q4_dflash2_bw.cu"
# The most plain rounds one request can hand to the next (ManagedReflex.beginRequest).
CARRY = int(re.search(r"pub const cool_first: u32 = (\d+);",
                      (ROOT / "layer-splice/native/splice-core/src/driver.zig").read_text())[1])

CXX = shutil.which("g++") or shutil.which("clang++")
pytestmark = pytest.mark.skipif(CXX is None, reason="needs a C++ compiler")


def _build(tmp: Path, *, fixed: bool) -> Path:
    # The series adds these functions whole, so the patch itself holds their full source.
    post = "".join(line[1:] for line in SERIES.read_text().splitlines(keepends=True)
                   if line[:1] in "+ " and not line.startswith("+++"))
    body = re.search(r"^void Q4Dflash2Runner::reset_greedy\(\) \{\n.*?(?=^bool Q4Dflash2Runner::decode_sampled\()",
                     post, re.S | re.M)
    state = re.search(r"struct GreedyState \{.*?\} gs_;", post, re.S)
    assert body and state
    source = tmp / RUNNER
    source.parent.mkdir(parents=True)
    source.write_text(body[0])
    if fixed:
        subprocess.run(["git", "apply", str(FIX)], cwd=tmp, check=True)
        assert source.read_text() != body[0]
    host = re.sub(r"<<<.*?>>>", "", source.read_text())  # kernel launch -> plain call
    inc = tmp / "rounds.inc"
    inc.write_text(f"#ifdef Q4_GREEDY_STATE\n{state[0]}\n#else\n{host}\n#endif\n")
    exe = tmp / "rounds"
    subprocess.run([CXX, "-std=c++17", "-O1", f'-DQ4_GREEDY_ROUNDS_INC="{inc}"', str(MODEL), "-o", str(exe)],
                   check=True)
    return exe


def _run(exe: Path, *args: str) -> list[list[int]]:
    out = subprocess.run([str(exe), *args], check=True, capture_output=True, text=True, timeout=120).stdout
    return [[int(t) for t in line.split()] for line in out.splitlines()]


@pytest.fixture(scope="module")
def fixed(tmp_path_factory) -> Path:
    return _build(tmp_path_factory.mktemp("fixed"), fixed=True)


def test_every_width_schedule_matches_plain_decode(fixed):
    [[runs, diverged, desynced]] = _run(fixed, "sweep")
    assert (runs, diverged, desynced) == (2048, 0, 0)


def test_rounds_that_do_not_fit_the_window_match_plain_decode(fixed):
    # The runner turns a drafted round into a plain one when its rows would not fit. The model aborts if one
    # is launched anyway. Every round here asks for a draft up to the last row of the context.
    [[runs, diverged, desynced]] = _run(fixed, "window")
    assert (runs, diverged, desynced) == (2048, 0, 0)


def test_a_resident_worker_decodes_each_request_as_a_new_one_would(fixed):
    [[runs, diverged, desynced]] = _run(fixed, "resident")
    assert (runs, diverged, desynced) == (32768, 0, 0)


def test_cooldown_carried_into_a_request_matches_plain_decode(fixed):
    plain, managed = _run(fixed, ",".join(["0"] * CARRY + ["7"]))
    assert managed == plain


def _first_difference(exe: Path, carry: int) -> int | None:
    plain, managed = _run(exe, ",".join(["0"] * carry + ["7"]))
    assert len(plain) == len(managed)
    return next((i for i, (p, m) in enumerate(zip(plain, managed, strict=True)) if p != m), None)


@pytest.mark.parametrize("carry", range(CARRY + 1))
def test_no_carry_changes_a_token(fixed, carry):
    assert _first_difference(fixed, carry) is None


def test_model_reproduces_the_reported_replay_without_the_fix(tmp_path):
    exe = _build(tmp_path, fixed=False)
    # The first wrong token names the carry. All 18 short misses on the RTX 3090 were at token 5: a carry of 4.
    assert [_first_difference(exe, carry) for carry in range(5)] == [None, 2, 3, 4, 5]
    [[runs, diverged, _]] = _run(exe, "sweep")
    assert 0 < diverged < runs
    plain, managed = _run(exe, "0,0,0,0,7", "1")
    # The report: [8160, A, B, C, D, A, B, C, D, ...] where plain decode has [8160, A, B, C, D, ...].
    assert managed[:5] == plain[:5]
    assert managed[5:9] == plain[1:5] != plain[5:9]
    # LS_MANAGED_REFLEX=0 never runs a plain round ahead of the prepared draft.
    plain, managed = _run(exe, "7")
    assert managed == plain
