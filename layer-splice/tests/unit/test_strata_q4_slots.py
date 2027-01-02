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

    return {
        "worker": compile_worker("worker"),
        "planted": compile_worker("planted", "-DLS_Q4_PLANT_SLOT_MIXUP"),
        "cxx": cxx,
        "lsp1_o": out / "lsp1.o",
        "dir": out,
    }


@pytest.fixture(scope="module")
def lone(build):
    return q4.lone_runs(build["worker"], [], PROMPTS, GEN)


def _reference_tokens(prompt: list[int], gen: int) -> list[int]:
    """Direct FNV-1a token sequence matching FakeEngine::push without the serve loop."""
    kv = list(prompt)
    out: list[int] = []
    for _ in range(gen):
        x = 1469598103934665603
        for tok in kv:
            x = ((x ^ (tok & 0xFFFFFFFF)) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
        nxt = (x >> 20) % 50000
        out.append(nxt)
        kv.append(nxt)
    return out


def test_slots_1_matches_pre_change_reference(lone):
    for prompt, got in zip(PROMPTS, lone, strict=True):
        assert got == _reference_tokens(prompt, GEN)


@pytest.mark.parametrize("slots", q4.SLOT_COUNTS)
def test_slots_match_the_lone_run(build, lone, slots):
    with q4.Worker(build["worker"], slots, []) as w:
        assert q4.mismatches(w, PROMPTS, lone, GEN) == []


@pytest.mark.parametrize("slots", q4.SLOT_COUNTS[1:])
def test_planted_kv_mixup_is_caught(build, lone, slots):
    with q4.Worker(build["planted"], slots, []) as w:
        assert q4.mismatches(w, PROMPTS, lone, GEN)


def test_mid_decode_admission_and_retirement_preserve_other_slots(build, lone):
    """Admitting new requests, retiring active slots early via RESET, and reusing a
    retired slot mid-decode must not alter any token of the other live slots."""
    with q4.Worker(build["worker"], 4, []) as w:
        # Start slots 0 and 2 and decode 5 batched steps.
        active: dict[int, tuple[int, list[int]]] = {}
        for slot, prompt_idx in ((0, 0), (2, 2)):
            w.reset(slot)
            active[slot] = (prompt_idx, [w.prefill(slot, PROMPTS[prompt_idx])])

        def step_all(n_steps: int) -> None:
            for _ in range(n_steps):
                order = sorted(active, reverse=True)
                got = w.step(order, [active[s][1][-1] for s in order])
                for s, tok in zip(order, got, strict=True):
                    active[s][1].append(tok)

        step_all(5)

        # Admit slot 1 mid-decode while slots 0 and 2 are active.
        w.reset(1)
        active[1] = (1, [w.prefill(1, PROMPTS[1])])
        step_all(4)

        # Retire slot 0 early (before GEN) mid-decode; slots 1 and 2 continue.
        retired_0_idx, retired_0_toks = active.pop(0)
        assert len(retired_0_toks) < GEN
        assert retired_0_toks == lone[retired_0_idx][: len(retired_0_toks)]
        w.reset(0)
        step_all(4)

        # Reuse retired slot 0 with a different prompt and admit slot 3 mid-decode.
        active[0] = (3, [w.prefill(0, PROMPTS[3])])
        w.reset(3)
        active[3] = (4, [w.prefill(3, PROMPTS[4])])
        step_all(3)

        # Retire slot 2 early mid-decode; slots 0, 1, and 3 finish independently.
        retired_2_idx, retired_2_toks = active.pop(2)
        assert len(retired_2_toks) < GEN
        assert retired_2_toks == lone[retired_2_idx][: len(retired_2_toks)]
        w.reset(2)

        completed: dict[int, tuple[int, list[int]]] = {}
        while active:
            order = sorted(active, reverse=True)
            got = w.step(order, [active[s][1][-1] for s in order])
            for s, tok in zip(order, got, strict=True):
                active[s][1].append(tok)
                if len(active[s][1]) == GEN:
                    completed[s] = active.pop(s)

        for slot in (0, 1, 3):
            prompt_idx, toks = completed[slot]
            assert toks == lone[prompt_idx]


@pytest.mark.parametrize("words,shape,flags", [
    ([q4.NO_SLOT, 0], (1, 2, 0), q4.RESET | q4.mb.FLAG_SLOTS),
    ([0, 10, 20, 30], (1, 4, 0), q4.mb.FLAG_SLOTS),
    ([0, 10, 1, 20], (2, 2, 0), q4.mb.FLAG_SLOTS),
], ids=["slot-reset", "slot-prefill", "slot-step"])
def test_slots_1_refuses_slot_records(build, words, shape, flags):
    with q4.Worker(build["worker"], 1, []) as w:
        w.send(words, shape, flags)
        with pytest.raises(RuntimeError, match="LSP1_SLOTS requires --slots > 1"):
            w.recv()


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


def test_capabilities_slots_gates_on_batch_exact_patch(build):
    """cap=slots reports stub without SDK, requires-strata-q4-batch-exact.patch on an
    unpatched SDK, and supported only when Q4LITE_BATCH_EXACT_ROWS is defined."""
    sys.path.insert(0, str(TESTS.parent / "tools"))
    import validate_capabilities as vc  # noqa: E402

    # 1. Real protocol-only ls_worker_strata_q4.cpp binary emits cap=slots stub even if
    #    Q4LITE_BATCH_EXACT_ROWS is defined on the compiler command line.
    for tag, defines in (("proto", ()), ("proto_macro", ("-DQ4LITE_BATCH_EXACT_ROWS=4",))):
        bin_path = build["dir"] / f"ls_worker_strata_q4_{tag}"
        subprocess.run(
            [build["cxx"], "-O2", "-std=c++17", *defines, "-I", NATIVE,
             NATIVE / "ls_worker_strata_q4.cpp", build["lsp1_o"], "-lpthread", "-o", bin_path],
            check=True,
        )
        res = subprocess.run([str(bin_path), "--capabilities"], capture_output=True, text=True, check=True)
        caps = vc.parse_cap_lines(res.stdout)
        assert caps["slots"] == "stub"
        assert vc.norm_state(caps["slots"])[0] == vc.STATE_STUB

    # 2. All four (has_engine, has_batch_exact) states of ls_q4_slots_cap.
    probe_src = build["dir"] / "probe_slots_cap.cpp"
    probe_bin = build["dir"] / "probe_slots_cap"
    probe_src.write_text(
        '#include "ls_q4_slots.h"\n'
        '#include <cstdio>\n'
        'int main() {\n'
        '    for (int e = 0; e <= 1; ++e)\n'
        '        for (int b = 0; b <= 1; ++b)\n'
        '            printf("%d,%d=%s\\n", e, b, ls_q4_slots_cap(e != 0, b != 0));\n'
        '    return 0;\n'
        '}\n',
        encoding="utf-8",
    )
    subprocess.run(
        [build["cxx"], "-O2", "-Wall", "-Wextra", "-Werror", "-std=c++17", "-I", NATIVE,
         probe_src, build["lsp1_o"], "-lpthread", "-o", probe_bin],
        check=True,
    )
    out = subprocess.run([str(probe_bin)], capture_output=True, text=True, check=True).stdout
    states = dict(line.split("=", 1) for line in out.strip().splitlines())
    assert states["0,0"] == "stub"
    assert states["0,1"] == "stub"
    assert states["1,0"] == "requires-strata-q4-batch-exact.patch"
    assert states["1,1"] == "supported (--slots 2..16: greedy, no drafter, no prefix cache)"
    assert vc.norm_state(states["1,0"])[0] == vc.STATE_PATCH
    assert vc.norm_state(states["1,1"])[0] == vc.STATE_OK

    # 3. Verify print_capabilities wires Q4LITE_BATCH_EXACT_ROWS into ls_q4_slots_cap.
    worker_src = (NATIVE / "ls_worker_strata_q4.cpp").read_text(encoding="utf-8")
    cap_fn = worker_src.split("static void print_capabilities()", 1)[1].split("\n}\n", 1)[0]
    assert "#ifdef Q4LITE_BATCH_EXACT_ROWS" in cap_fn
    assert "ls_q4_slots_cap(eng, batch_exact)" in cap_fn
