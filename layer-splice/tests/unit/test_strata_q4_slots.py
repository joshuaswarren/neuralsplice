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


def test_bare_eos_finish_exits_cleanly(build):
    """mailbox.ChannelWriter.finish() publishes bare END_OF_SESSION without touching shape;
    a --slots > 1 worker must treat it as clean shutdown both when idle and after a prefill."""
    for prefill_first in (False, True):
        with q4.Worker(build["worker"], 2, []) as w:
            if prefill_first:
                w.prefill(0, [1, 2, 3])
            w.tx.finish()
            rc = w.proc.wait(timeout=10)
            assert rc == 0, w.tail()


def test_undersized_channel_reset_and_wrong_dtype_are_refused(build, tmp_path):
    """A 1-word u32 channel declaring a 2-word slot RESET must fail closed without OOB read,
    and non-u32 channels must be refused at loop entry."""
    import struct
    import time
    import uuid

    # 1. 1-word u32 input channel: a 2-word RESET header must be rejected cleanly.
    sess = f"q4tiny-{uuid.uuid4().hex[:12]}"
    tx = q4.mb.ChannelWriter.create(sess, "in", (1, 1), "u32")
    out = q4.mb.ChannelWriter.create(sess, "out", (1, 16), "u32")
    ready = tmp_path / "ready_tiny"
    log = tmp_path / "log_tiny"
    try:
        with log.open("w+") as lf:
            proc = subprocess.Popen(
                [build["worker"], "--session", sess, "--chan-in", "in", "--chan-out", "out",
                 "--ready-file", str(ready), "--slots", "2"],
                stdout=lf, stderr=subprocess.STDOUT,
            )
            deadline = time.monotonic() + 10.0
            while not ready.exists() and proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.02)
            assert ready.exists(), log.read_text()
            # Stamp a 2-word RESET shape onto the 1-word channel directly.
            tx._v.payload[:4] = struct.pack("=I", q4.NO_SLOT)
            struct.pack_into("<III", tx._v.mv, q4.mb._OFF_SHAPE, 1, 2, 0)
            tx._v.put_u32(q4.mb._OFF_NDIM, 2)
            tx._v.put_u32(q4.mb._OFF_FLAGS, q4.RESET | q4.mb.FLAG_SLOTS)
            tx._seq = (tx._v.load_acq(q4.mb._OFF_WRITE_SEQ) + 1) & 0xFFFFFFFF
            tx._v.publish_and_wake(q4.mb._OFF_WRITE_SEQ, tx._seq)
            rc = proc.wait(timeout=10)
            assert rc != 0
            assert "invalid slot reset" in log.read_text()
    finally:
        tx.close()
        out.close()
        q4.mb.destroy(sess)

    # 2. Non-u32 channel dtype on either in or out must fail closed at loop entry.
    for in_dt, out_dt in (("fp16", "u32"), ("u32", "fp16")):
        sess = f"q4dt-{uuid.uuid4().hex[:12]}"
        tx = q4.mb.ChannelWriter.create(sess, "in", (1, 16), in_dt)
        out = q4.mb.ChannelWriter.create(sess, "out", (1, 16), out_dt)
        ready = tmp_path / f"ready_{in_dt}_{out_dt}"
        log = tmp_path / f"log_{in_dt}_{out_dt}"
        try:
            with log.open("w+") as lf:
                proc = subprocess.Popen(
                    [build["worker"], "--session", sess, "--chan-in", "in", "--chan-out", "out",
                     "--ready-file", str(ready), "--slots", "2"],
                    stdout=lf, stderr=subprocess.STDOUT,
                )
                rc = proc.wait(timeout=10)
                assert rc != 0
                assert "slot channels must be u32" in log.read_text()
        finally:
            tx.close()
            out.close()
            q4.mb.destroy(sess)


@pytest.mark.parametrize("raw,ok,val", [
    ("1", True, 1),
    ("2", True, 2),
    ("16", True, 16),
    ("0", False, -1),
    ("17", False, -1),
    ("-1", False, -1),
    ("+2", False, -1),
    (" 2", False, -1),
    ("2 ", False, -1),
    ("2junk", False, -1),
    ("", False, -1),
    ("99999999999999999999999999", False, -1),
])
def test_parse_slots_rejects_malformed_counts(build, raw, ok, val):
    probe_bin = build["dir"] / "probe_parse_slots"
    if not probe_bin.exists():
        probe_src = build["dir"] / "probe_parse_slots.cpp"
        probe_src.write_text(
            '#include "ls_q4_slots.h"\n'
            '#include <cstdio>\n'
            'int main(int argc, char ** argv) {\n'
            '    int v = -1;\n'
            '    bool ok = ls_q4_parse_slots(argc > 1 ? argv[1] : nullptr, v);\n'
            '    printf("%d %d\\n", ok ? 1 : 0, v);\n'
            '    return 0;\n'
            '}\n',
            encoding="utf-8",
        )
        subprocess.run(
            [build["cxx"], "-O2", "-Wall", "-Wextra", "-Werror", "-std=c++17", "-I", NATIVE,
             probe_src, build["lsp1_o"], "-lpthread", "-o", probe_bin],
            check=True,
        )
    out = subprocess.run([str(probe_bin), raw], capture_output=True, text=True, check=True).stdout.strip()
    got_ok, got_val = (int(x) for x in out.split())
    assert bool(got_ok) is ok
    if ok:
        assert got_val == val
    else:
        # Also verify the CLI rejects malformed --slots with nonzero exit.
        res = subprocess.run([build["worker"], "--session", "dummy", "--slots", raw], capture_output=True)
        assert res.returncode == 2


def test_slot_batch_limit_respects_max_tokens(build):
    """Batched passes and warmup must cap at min(kExactRows, eng.opt.max_tokens) with floor 1."""
    probe_src = build["dir"] / "probe_batch_limit.cpp"
    probe_bin = build["dir"] / "probe_batch_limit"
    probe_src.write_text(
        '#include "ls_q4_slots.h"\n'
        '#include <cstdio>\n'
        'int main() {\n'
        '    const int cases[][2] = {{4, 1024}, {4, 4}, {4, 2}, {4, 1}, {4, 0}, {4, -3}, {1, 1024}};\n'
        '    for (const auto & c : cases)\n'
        '        printf("%d,%d=%d\\n", c[0], c[1], ls_q4_slot_batch_limit(c[0], c[1]));\n'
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
    got = {k: int(v) for k, v in (line.split("=", 1) for line in out.strip().splitlines())}
    assert got == {"4,1024": 4, "4,4": 4, "4,2": 2, "4,1": 1, "4,0": 1, "4,-3": 1, "1,1024": 1}

    worker_src = (NATIVE / "ls_worker_strata_q4.cpp").read_text(encoding="utf-8")
    adapter = worker_src.split("struct Q4LiteSlotAdapter", 1)[1].split("static bool parse_opts_and_run", 1)[0]
    assert "ls_q4_slot_batch_limit(kExactRows, eng.opt.max_tokens)" in adapter
    assert "const int cap = batch_limit();" in adapter
    assert "std::min(slots(), batch_limit())" in adapter


def test_bench_mismatches_enforces_staggered_min_gen_and_catches_shared_prefix_swap(build):
    """gen below min_gen_for_slots(n) / MIN_GEN is refused; at MIN_GEN, staggered parity
    catches both a corrupted multi-row worker and the one-shot planted swap on the
    committed GB10 parity.json workload (whose prompts share leading <think> IDs)."""
    import json

    for bad_gen in (1, 2, 6, q4.MIN_GEN - 1):
        res = subprocess.run(
            [sys.executable, str(TESTS / "bench_strata_q4_slots.py"),
             "--worker", "unused", "--tokenizer", "unused", "--text", "unused", "--gen", str(bad_gen)],
            capture_output=True, text=True,
        )
        assert res.returncode == 2
        assert f"--gen must be at least {q4.MIN_GEN}" in res.stderr

    # Per-slot minimum boundary: gen < min_gen_for_slots(n) raises ValueError;
    # gen == min_gen_for_slots(n) passes on the normal worker and catches the real planted build.
    for slots in q4.SLOT_COUNTS[1:]:
        need = q4.min_gen_for_slots(slots)
        ref_need = [_reference_tokens(p, need) for p in PROMPTS]
        with q4.Worker(build["worker"], slots, []) as w:
            with pytest.raises(ValueError, match=f"at least {need}"):
                q4.mismatches(w, PROMPTS, ref_need, gen=need - 1)
            assert q4.mismatches(w, PROMPTS, ref_need, gen=need) == []
        with q4.Worker(build["planted"], slots, []) as w:
            assert q4.mismatches(w, PROMPTS, ref_need, gen=need)

    # Replay the committed GB10 parity.json sequences (shared leading tokens 248068/248069
    # and 248068/760/1156) with the exact one-shot swap at batched_steps == 2.
    parity_path = TESTS.parents[1] / "receipts/2027-01-02-gb10-strata-q4-slots/parity.json"
    parity = json.loads(parity_path.read_text(encoding="utf-8"))
    lone_gpu = [seq[: q4.MIN_GEN] for seq in parity["lone_ids"]]
    fake_prompts = [[1000 + i] for i in range(len(lone_gpu))]

    class ReceiptReplayWorker:
        def __init__(self, slots: int, plant_swap: bool):
            self.slots = slots
            self.plant_swap = plant_swap
            self.state: dict[int, tuple[int, int, bool]] = {}  # slot -> (prompt_idx, pos, poisoned)
            self.batched_steps = 0

        def reset(self, slot: int) -> None:
            self.state.pop(slot, None)

        def prefill(self, slot: int, ids: list[int]) -> int:
            idx = ids[0] - 1000
            self.state[slot] = (idx, 1, False)
            return lone_gpu[idx][0]

        def step(self, slots: list[int], ids: list[int]) -> list[int]:
            targets = list(slots)
            if self.plant_swap and len(slots) > 1 and self.batched_steps == 2:
                targets[0], targets[1] = targets[1], targets[0]
            out = []
            for target_slot, tok in zip(targets, ids, strict=True):
                idx, pos, poisoned = self.state[target_slot]
                expected_in = lone_gpu[idx][pos - 1]
                if tok != expected_in:
                    poisoned = True
                nxt = (lone_gpu[idx][pos] ^ 1) if poisoned else lone_gpu[idx][pos]
                self.state[target_slot] = (idx, pos + 1, poisoned)
                out.append(nxt)
            if len(slots) > 1:
                self.batched_steps += 1
            return out

    for slots in q4.SLOT_COUNTS[1:]:
        assert q4.mismatches(ReceiptReplayWorker(slots, False), fake_prompts, lone_gpu, gen=q4.MIN_GEN) == []
        caught = q4.mismatches(ReceiptReplayWorker(slots, True), fake_prompts, lone_gpu, gen=q4.MIN_GEN)
        assert caught, f"planted swap not caught on parity.json replay at slots={slots}"


def test_failed_worker_launch_leaves_no_shm_files(private_shm, tmp_path, monkeypatch):
    """Failed Popen or ChannelWriter.create mmap failure closes raw fds and removes session files."""
    import errno

    del private_shm
    assert q4.mb._SHM_DIR == str(tmp_path)

    # 1. Ordinary Popen failure removes created channels and session dir from the real SHM root.
    with pytest.raises(FileNotFoundError):
        q4.Worker(str(tmp_path / "no-such-worker"), 2, [])
    assert list(tmp_path.glob("layersplice-*")) == []

    # 2. Failed mmap() inside ChannelWriter.create closes its raw fd so cleanup removes the partial session.
    opened: list[int] = []
    closed: list[int] = []
    real_open = q4.mb.os.open
    real_close = q4.mb.os.close

    def track_open(path, flags, mode=0o777):
        fd = real_open(path, flags, mode)
        opened.append(fd)
        return fd

    def track_close(fd):
        closed.append(fd)
        return real_close(fd)

    def fail_mmap(*_a, **_kw):
        raise OSError(errno.EMFILE, "too many open files")

    monkeypatch.setattr(q4.mb.os, "open", track_open)
    monkeypatch.setattr(q4.mb.os, "close", track_close)
    monkeypatch.setattr(q4.mb.mmap, "mmap", fail_mmap)
    with pytest.raises(OSError, match="too many open files"):
        q4.Worker(str(tmp_path / "unused"), 2, [])
    assert opened and set(opened).issubset(set(closed))
    assert list(tmp_path.glob("layersplice-*")) == []

    # 3. Real RLIMIT_NOFILE exhaustion (0 and 1 free fd slots) in a child process:
    #    the original EMFILE propagates unmasked and no layersplice-* dir remains.
    if sys.platform.startswith("linux"):
        script = (
            "import errno, os, resource, sys\n"
            f"sys.path.insert(0, {str(TESTS)!r})\n"
            "import bench_strata_q4_slots as q4\n"
            "free = int(sys.argv[1])\n"
            "soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)\n"
            "max_fd = max(int(n) for n in os.listdir('/proc/self/fd'))\n"
            "target = max_fd + 1 + free\n"
            "held = []\n"
            "resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))\n"
            "while True:\n"
            "    try:\n"
            "        held.append(os.open('/dev/null', os.O_RDONLY))\n"
            "    except OSError:\n"
            "        break\n"
            "for _ in range(free):\n"
            "    os.close(held.pop())\n"
            "try:\n"
            "    q4.Worker('/nonexistent/worker', 2, [])\n"
            "except OSError as exc:\n"
            "    assert exc.errno == errno.EMFILE, repr(exc)\n"
            "else:\n"
            "    raise SystemExit('expected EMFILE')\n"
            "finally:\n"
            "    for fd in held:\n"
            "        os.close(fd)\n"
            "    resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))\n"
        )
        for free_fds in (0, 1):
            env = dict(os.environ, LSP1_SHM_DIR=str(tmp_path), PYTHONPATH=str(TESTS.parent))
            res = subprocess.run([sys.executable, "-c", script, str(free_fds)], env=env, capture_output=True, text=True)
            assert res.returncode == 0, f"free_fds={free_fds}: {res.stdout}\n{res.stderr}"
            assert list(tmp_path.glob("layersplice-*")) == []
