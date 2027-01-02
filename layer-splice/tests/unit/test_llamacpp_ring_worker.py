"""Batched VERIFY on Qwen3.5 / 3.8 hybrids: the real ls-worker-llamacpp over a fake llama.cpp.

No model and no GPU. native/fake_llama hashes tokens into a toy recurrent state and changes the result wherever a GPU
may round differently: another ubatch shape, another padded KV length. Its rollback follows llama.cpp's. So a wrong
batch cut, trim or snapshot in the worker changes the tokens here. It says nothing about real kernels: the startup
calibration and a live run on the card do that.
"""
import os
import re
import shutil
import subprocess
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

NATIVE = Path(__file__).resolve().parents[2] / "native"
sys.path.insert(0, str(NATIVE))
from test_managed_live import RESET, Worker  # noqa: E402

from layersplice import mailbox as mb  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX build")
DRAFT = ("--draft-spec", "fake", "--draft-n-max", "7")
PROMPT = [(37 * i + 11) % 512 for i in range(1040)]


@pytest.fixture(scope="module")
def build(tmp_path_factory):
    cc, cxx = (os.environ.get(var) or shutil.which(name) for var, name in (("CC", "cc"), ("CXX", "c++")))
    if not cc or not cxx:
        pytest.skip("needs a C and a C++ compiler")
    out = tmp_path_factory.mktemp("ring")
    subprocess.run([cc, "-O1", "-std=c11", "-c", NATIVE / "lsp1.c", "-o", out / "lsp1.o"], check=True)

    def compile_(name, *flags):
        subprocess.run([cxx, "-O1", "-std=c++17", *flags, "-I", NATIVE, NATIVE / f"{name}.cpp", out / "lsp1.o",
                        "-lpthread", "-o", out / name], check=True)
        return out / name

    return compile_


@pytest.fixture(scope="module")
def binary(build):
    flags = [f"-DHAVE_LLAMA_{name}" for name in ("STATE_SEQ", "RS_SEQ", "TOP2", "COMMON")]
    return build("ls_worker_llamacpp", *flags, "-I", NATIVE / "fake_llama")


@pytest.fixture
def start(binary, tmp_path, monkeypatch):
    for name in ("LS_Q4_SPLIT_VERIFY", "LS_CUDA_VERIFY", "LS_SNAP_STATE", "LS_SNAP_ON_DEVICE", "LS_LCP", "LS_DEBUG"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LS_ECON_OFF", "1")  # it times rounds, so it would make the draft lengths depend on the host

    @contextmanager
    def run(*extra, arch="qwen35", n_ctx=8192, **env):
        trace = tmp_path / f"{uuid.uuid4().hex}.trace"
        args = SimpleNamespace(binary=str(binary), target=str(tmp_path / f"{arch}.gguf"), n_ctx=n_ctx,
                               n_gpu_layers=99, worker=[])
        with monkeypatch.context() as patch:
            for name, value in {"FAKE_LLAMA_TRACE": trace, **env}.items():
                patch.setenv(name, str(value))
            worker = Worker("ring-" + uuid.uuid4().hex[:12], args, extra)
        worker.batches = lambda: [[int(n) for n in line.split(",")] for line in trace.read_text().splitlines()]
        try:
            yield worker
            assert worker.proc.poll() is None, worker.text()
        finally:
            worker.close()

    return run


def limit(worker):
    return int(re.search(r"verify_limit=(\d+)", worker.text())[1])


def plain(start, prompt, n, **kwargs):
    with start(**kwargs) as worker:
        return worker.plain(prompt, n)


@pytest.mark.parametrize("opts, expected", [
    # rows, projected rows, FA disabled, SWA cache: the CPU comparison flags force
    # swa_full=false (a stock llama-server's default) over the library's true
    ((), "100 100 0 1"),
    (("--cpu-last-logits",), "100 1 0 0"),
    (("--cpu-last-logits", "--cpu-no-fa"), "100 1 1 0"),
])
def test_cpu_comparison_controls_apply_to_prefill_not_verify(start, tmp_path, opts, expected):
    trace = tmp_path / "outputs"
    with start("--n-gpu-layers", "0", *opts, arch="qwen3", FAKE_LLAMA_OUTPUT_TRACE=trace) as worker:
        worker.start(PROMPT[:100])
        worker.send(PROMPT[100:103], mb.FLAG_VERIFY)
        worker.recv()
        rows = trace.read_text().splitlines()
        assert rows[0] == expected  # prompt length, projected rows, FA disabled
        assert sum(int(line.split()[1]) for line in rows[1:]) == 3


@pytest.mark.parametrize("opts, message", [
    (("--cpu-last-logits",), "CPU comparison flags require"),
    (("--n-gpu-layers", "0", "--kv-int8", "--cpu-no-fa"), "conflicts with the selected KV type"),
])
def test_cpu_comparison_rejects_incompatible_worker(binary, opts, message):
    run = subprocess.run([binary, "--model", "fake", "--layers", "0:-1", "--first", "--last",
                          "--session", "refuse", "--n-gpu-layers", "99", *opts],
                         capture_output=True, text=True, timeout=5)
    assert run.returncode != 0 and message in run.stderr


@pytest.mark.parametrize("miss", [0, 1, 2, 5])
@pytest.mark.parametrize("arch", ["qwen35", "qwen35moe"])
def test_batched_rounds_give_the_tokens_of_plain_decode(start, arch, miss):
    want = plain(start, PROMPT[:100], 700, arch=arch)
    with start(*DRAFT, arch=arch, FAKE_DRAFT_MISS=miss) as worker:
        for k in (7, 4, 1):
            first = worker.start(PROMPT[:100])
            before = len(worker.batches())
            out, trace = first, []
            while len(out) < 700:
                tokens, stats = worker.round(out[-1], min(k, 699 - len(out)) if len(out) < 699 else 0)
                out = out + tokens
                trace.append(stats[:3])
            assert out == want
            # One target pass per round: a rejection replays nothing.
            assert len(worker.batches()) - before == len(trace)
            assert all(rows == offered + 1 <= 8 for offered, _, rows in trace)
            rejected = [accepted < offered for offered, accepted, _ in trace]
            assert any(rejected) == bool(miss)
            if miss != 1:
                assert len(trace) < 699
            if k == 7 and not miss:
                assert len(trace) < 699 / 7
        assert limit(worker) == 8
        assert "hybrid GDN split VERIFY calibration rows=0 rollbacks=0 (0 = exact) -> on" in worker.text()


@pytest.mark.parametrize("extra, env, tried", [
    ((), {"FAKE_LLAMA_FAULT": "stock"}, False),
    (("--kv-int8",), {}, False),
    ((), {"LS_Q4_SPLIT_VERIFY": "0"}, False),
    ((), {"FAKE_LLAMA_FAULT": "wide"}, True),
    ((), {"FAKE_LLAMA_FAULT": "wide", "n_ctx": 900}, True),
    ((), {"FAKE_LLAMA_FAULT": "deep"}, True),
    ((), {"FAKE_LLAMA_FAULT": "after"}, True),
    ((), {"FAKE_LLAMA_FAULT": "replay"}, True),
    ((), {"FAKE_LLAMA_FAULT": "refuse"}, True),
], ids=["unpatched llama.cpp", "int8 KV", "opted out", "5 rows round differently",
        "the same in a context too short for the deep check", "rows differ past 4096 cells",
        "a batch leaves another state", "a trim replays wrong rows", "trims refused"])
def test_a_target_that_fails_the_check_keeps_one_row_per_pass(start, extra, env, tried):
    want = plain(start, PROMPT[:300], 60)
    with start(*DRAFT, *extra, FAKE_DRAFT_MISS=3, **env) as worker:
        out, stats, _ = worker.managed(PROMPT[:300], 60, 7)
        assert out == want and stats[1] > 0
        assert limit(worker) == 1
        assert ("-> off, snapshot path" in worker.text()) == tried


@pytest.mark.parametrize("arch", ["qwen35", "qwen4exp"])
def test_a_ring_reads_every_prompt_in_the_batches_of_plain_decode(start, arch):
    """An 8-row ring made 1029 tokens run as 505+8+512+4 instead of 512+1+512+4."""
    lengths = [4, 5, 516, 517, 1028, 1029, 1032, 1035, 1036]
    with start(arch=arch) as serial, start(arch=arch, LS_Q4_SPLIT_VERIFY="1") as ring:
        for worker in (serial, ring):
            worker.start([0])  # answered once the startup check is over
        for n in lengths:
            got = []
            for worker in (serial, ring):
                before = len(worker.batches())
                worker.start([n % 512, *PROMPT[1:n]])  # another first token than the last prompt: nothing is reused
                got.append([rows for batch in worker.batches()[before:] for rows in batch])
            assert got[0] == got[1] and sum(got[0]) == n
        assert limit(ring) == 8 and limit(serial) == 1


@pytest.mark.parametrize("on_device", ["1", "0"])
def test_a_wire_verify_over_two_submits_can_be_trimmed_without_reading_the_prompt_again(start, on_device):
    want = plain(start, PROMPT[:300], 260)
    with start(*DRAFT, LS_SNAP_ON_DEVICE=on_device) as worker:
        out = worker.start(PROMPT[:300])
        before = seen = len(worker.batches())
        while len(out) < 240:
            # Eight rows at any offset, so some cross a 256-cell pad block. Proposal number `good` is wrong.
            good = len(out) % 7
            guess = want[len(out):len(out) + 7]
            guess[good] ^= 1
            worker.send([out[-1], *guess], mb.FLAG_VERIFY)
            got = worker.recv()[0][:8]
            assert got[:good + 1] == want[len(out):len(out) + good + 1]
            out += got[:good + 1]
            worker.send([7 - good], mb.FLAG_COMMIT)
            # At most the last trim's replay of eight rows and this VERIFY's two submits: a trim closes its snapshot.
            seen, last = len(worker.batches()), seen
            assert seen - last <= 10
        assert out == want[:len(out)]
        batches = worker.batches()[before:]
        assert max(map(sum, batches)) <= 8 and any(sum(b) < 8 for b in batches)


REQUESTS = [PROMPT[:700], [*PROMPT[:700], 9, 8, 7], PROMPT[:300], PROMPT[:700]]


def test_a_rewind_after_a_round_keeps_the_tokens(start):
    """The ring allows one trim per batch. A second one, from the wire, has to rebuild the state.

    Prompt reuse is off: a rebuild reads the prompt from row 0, in other batches than a resumed prompt had."""
    want = [plain(start, prompt, 80) for prompt in REQUESTS]
    with start(*DRAFT, FAKE_DRAFT_MISS=3, LS_LCP="0") as worker:
        for prompt, tokens in zip(REQUESTS, want, strict=True):
            assert worker.managed(prompt, 80, 7, rollback=True)[0] == tokens
        assert limit(worker) == 8 and "replaying history" in worker.text()


def test_recurrent_cache_reuses_only_matching_prefill_cuts(start):
    """Both a restored ring and a cold fallback must match plain decode."""
    original, extended, shortened, _ = REQUESTS
    edited = [*original[:200], original[200] ^ 1, *original[201:]]
    # The fake's 512-row ubatch gives 184+512+4 for 700 tokens, and
    # 187+512+4 for 703. Shared tokens alone do not prove a compatible state.
    cases = [
        (original, 700),    # cold prompt
        (original, 4),      # same schedule: restore up to the final four rows
        (edited, 516),      # same schedule, only the first cut precedes the edit
        (original, 516),    # same schedule, edit undone
        (extended, 703),    # common prefix, different first cut: reread everything
        (extended, 4),      # new schedule is reusable on the next request
        (shortened, 300),   # first cut changes again
    ]
    with start(LS_LCP="0") as worker:
        want = [worker.plain(prompt, 80) for prompt, _ in cases]
    with start(*DRAFT, FAKE_DRAFT_MISS=3) as worker:
        worker.start([0])  # finish calibration without caching a prefix of the first case
        for (prompt, prefill_rows), tokens in zip(cases, want, strict=True):
            before = len(worker.batches())
            out = worker.start(prompt)
            assert sum(map(sum, worker.batches()[before:])) == prefill_rows
            while len(out) < len(tokens):
                emitted, _ = worker.round(out[-1], min(7, len(tokens) - len(out) - 1))
                out += emitted
            assert out == tokens
        assert limit(worker) == 8


@pytest.mark.parametrize("exact", ["0", "1"])
def test_a_root_image_survives_later_device_snapshots(start, exact):
    prompt = PROMPT[:700]
    # Match the worker's 184+512+4 prefill cuts for the unsplit prompt.
    root, tail = prompt[:184], prompt[184:]
    want = plain(start, prompt, 1)
    with start(LS_LCP="0", LS_SNAP_ON_DEVICE="1", LS_SNAP_EXACT_KV=exact,
               FAKE_LLAMA_FAULT="stock", LS_DEBUG="1") as worker:
        worker.send([*RESET, len(prompt)], mb.FLAG_COMMIT | mb.FLAG_RESET)
        worker.send(root)
        worker.recv()
        worker.send([0], 0x20000)  # LSP1_ROOT_SNAP
        assert worker.recv()[0] == [0, len(root)]
        worker.send(tail)
        assert worker.recv()[0][:1] == want

        worker.send(want, mb.FLAG_VERIFY)
        worker.recv()
        assert re.search(r"SNAP .* bytes=8\b", worker.text()), worker.text()

        worker.send([0], 0x40000)  # LSP1_ROOT_RESTORE
        assert worker.recv()[0] == [0, len(root)]
        worker.send(tail)
        assert worker.recv()[0][:1] == want


def test_draft_chain_stops_at_a_pad_block(start):
    """A chained round that met a short pad block ended the worker."""
    want = plain(start, PROMPT[:250], 60)
    with start("--draft-spec", "fake", "--draft-n-max", "16", "--draft-chain", FAKE_DRAFT_MISS=4) as worker:
        out, stats, _ = worker.managed(PROMPT[:250], 60, 16)
        assert out == want and stats[1] < stats[0]
        worker.send(RESET, mb.FLAG_COMMIT | mb.FLAG_RESET)


def test_a_broken_logit_reaches_the_door_as_one(start):
    """The door refuses a row with NaN or Inf in it. As the largest finite number, the token would win the sample."""
    with start(FAKE_LLAMA_FAULT="nonfinite") as worker:
        worker.send(RESET, mb.FLAG_COMMIT | mb.FLAG_RESET)
        worker.send(PROMPT[:5], mb.FLAG_SEND_LOGITS)
        worker.recv()  # the argmax comes first
        words, shape, _ = worker.recv()
    assert shape == (1, 1, 512)
    row = np.array(words, np.uint32).view(np.float16)[:512]
    assert np.isnan(row[3]) and row[4] == np.inf and row[5] == -np.inf
    assert np.isfinite(np.delete(row, [3, 4, 5])).all()


@pytest.mark.parametrize("name", ["test_verify_limit", "test_verify_rows", "test_managed", "test_strata_worker"])
def test_native_verify_rules(build, name):
    """`make test` runs these too, but CI does not run `make test`."""
    subprocess.run([build(name)], check=True, timeout=60)


def test_the_patch_batches_every_architecture_the_worker_tries():
    """The worker asks for batches; llama-cuda-verify.patch has to run them row by row for the same models."""
    patch = (NATIVE / "llama-cuda-verify.patch").read_text(encoding="utf-8")
    gate = next(line for line in patch.splitlines() if line.startswith("+") and "n_tokens_all <= 9" in line)
    tried = set(re.findall(r'!strcmp\(arch, "(\w+)"\)', (NATIVE / "verify_limit.h").read_text(encoding="utf-8")))
    assert tried == {"qwen4exp", "qwen35", "qwen35moe"}
    assert {name.lower() for name in re.findall(r"LLM_ARCH_(\w+)", gate)} == tried
