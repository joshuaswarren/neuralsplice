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
    ((), {"FAKE_LLAMA_FAULT": "wide", "n_ctx": 500}, True),
    ((), {"FAKE_LLAMA_FAULT": "deep"}, True),
    ((), {"FAKE_LLAMA_FAULT": "deep", "n_ctx": 4200}, True),
    ((), {"FAKE_LLAMA_FAULT": "deeper", "n_ctx": 32768}, True),
    ((), {"FAKE_LLAMA_FAULT": "deeper", "n_ctx": 8400}, True),
    ((), {"FAKE_LLAMA_FAULT": "wide", "n_ctx": 900}, True),
    ((), {"FAKE_LLAMA_FAULT": "after"}, True),
    ((), {"FAKE_LLAMA_FAULT": "replay"}, True),
    ((), {"FAKE_LLAMA_FAULT": "refuse"}, True),
], ids=["unpatched llama.cpp", "int8 KV", "opted out", "5 rows round differently",
        "the same in a context too short for the deep check", "rows differ past 4096 cells",
        "the same in a context that ends just past them", "rows differ past 8192 cells",
        "the same in a context that ends just past those", "a wide batch still under the deep checks",
        "a batch leaves another state", "a trim replays wrong rows", "trims refused"])
def test_a_target_that_fails_the_check_keeps_one_row_per_pass(start, extra, env, tried):
    want = plain(start, PROMPT[:300], 60)
    with start(*DRAFT, *extra, FAKE_DRAFT_MISS=3, **env) as worker:
        out, stats, _ = worker.managed(PROMPT[:300], 60, 7)
        assert out == want and stats[1] > 0
        assert limit(worker) == 1
        assert ("-> off, snapshot path" in worker.text()) == tried


def test_the_startup_check_reads_each_deep_prompt_once(start):
    with start(*DRAFT, n_ctx=32768) as worker:
        worker.start([0])  # answered once the startup check is over
        assert limit(worker) == 8
        long_reads = [sum(batch) for batch in worker.batches() if sum(batch) > 255]
        assert long_reads == [4088, 8184, 16376]


@pytest.mark.parametrize("fault, n_ctx, prefixes, caught, width", [
    pytest.param("deep", 4096, [4087], 4087, 2, id="inclusive-4096"),
    pytest.param("deeper", 8192, [4088, 8183], 8183, 2, id="inclusive-8192"),
    pytest.param("deep", 3842, [3840], 3840, 2, id="short-terminal"),
    pytest.param("first8", 3848, [3840], 3840, 8, id="first-band-eight-terminal"),
    pytest.param("second8", 7944, [4088, 7936], 7936, 8, id="second-band-eight-terminal"),
    pytest.param("deep", 4200, [4088, 4191], 4088, 2, id="past-4096"),
    pytest.param("deeper", 8400, [4088, 8184, 8391], 8184, 2, id="past-8192"),
    pytest.param("deep8", 8200, [4088, 8184, 8192], 8192, 8, id="deep-eight-terminal"),
    pytest.param("deep8", 8400, [4088, 8184, 8391], 8391, 8, id="deep-eight-with-continuation"),
])
def test_hybrid_startup_checks_whole_batches_in_the_changed_kernel_band(start, fault, n_ctx, prefixes, caught, width):
    """Catch faults at the inclusive padded lengths, and faults that require all eight rows in one submit."""
    want = plain(start, PROMPT[:300], 60, n_ctx=n_ctx)
    for inject in (False, True):
        env = {"FAKE_LLAMA_FAULT": fault} if inject else {}
        with start(*DRAFT, n_ctx=n_ctx, **env) as worker:
            worker.start([0])  # answered once the startup check is over
            expected = prefixes[:prefixes.index(caught) + 1] if inject else prefixes
            assert [sum(batch) for batch in worker.batches() if sum(batch) > 255] == expected
            out, _, _ = worker.managed(PROMPT[:300], 60, 7)
            assert out == want
            rows, rolls = (int(n) for n in re.search(r"calibration rows=(\d+) rollbacks=(\d+)", worker.text()).groups())
            assert rolls == 0
            assert (rows > 0) if inject else rows == 0
            assert limit(worker) == (1 if inject else 8)
            assert ("-> off, snapshot path" in worker.text()) == inject
            assert (f"FAIL prefix={caught} width={width} " in worker.text()) == inject


@pytest.mark.parametrize("fault, reads, admitted", [
    ("image_half", 1, True),
    ("image_quarter", 8, True),
    ("image_huge", 8, True),
    ("image_alloc", 8, True),
    ("image_restore", 1, False),
    ("image_partial", 1, False),
])
def test_prefix_image_failures_preserve_calibration_or_refuse_admission(start, fault, reads, admitted):
    want = plain(start, PROMPT[:300], 60)
    with start(*DRAFT, n_ctx=1024, FAKE_LLAMA_FAULT=fault) as worker:
        worker.start([0])
        assert [sum(batch) for batch in worker.batches() if sum(batch) > 255] == [1015] * reads
        assert limit(worker) == (8 if admitted else 1)
        assert ("calibration rows=0 rollbacks=0 (0 = exact) -> on" in worker.text()) == admitted
        assert ("calibration rows=-1 rollbacks=0 (0 = exact) -> off, snapshot path" in worker.text()) == (not admitted)
        out, _, _ = worker.managed(PROMPT[:300], 60, 7)
        assert out == want


def test_a_refused_trim_replays_the_request(start):
    """The startup check passes, then llama.cpp refuses every trim. A managed round keeps no snapshot to go back to."""
    want = plain(start, PROMPT[:600], 60)
    with start(*DRAFT, FAKE_DRAFT_MISS=3, FAKE_LLAMA_FAULT="refuse_late") as worker:
        worker.start([0])  # answered once the startup check is over
        before = len(worker.batches())
        out, stats, _ = worker.managed(PROMPT[:600], 60, 7)
        assert out == want and stats[1] < stats[0]
        assert limit(worker) == 8 and "refused at pos" in worker.text()
        # Every replay reads the prompt in the batches it was first read in.
        reads = [sum(batch) for batch in worker.batches()[before:]]
        cuts = reads[:reads.index(4) + 1]
        assert sum(cuts) == 600
        starts = [i for i, rows in enumerate(reads) if rows == cuts[0]]
        assert len(starts) > 1 and all(reads[i:i + len(cuts)] == cuts for i in starts)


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


@pytest.mark.parametrize("reuse", ["0", "1"], ids=["prompts read afresh", "prompts resumed from the cache"])
def test_a_rewind_after_a_round_keeps_the_tokens(start, reuse):
    """The ring allows one trim per batch. A second one, from the wire, has to rebuild the state."""
    want = []
    with start(LS_LCP=reuse) as worker:
        for prompt in REQUESTS:
            worker.start(prompt)
            want.append(worker.plain(prompt, 80))
    with start(*DRAFT, FAKE_DRAFT_MISS=3, LS_LCP=reuse) as worker:
        worker.start(REQUESTS[0])
        for prompt, tokens in zip(REQUESTS, want, strict=True):
            worker.start(prompt)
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
    # Nine rows were only ever measured on Qwen4. The startup check covers CUDA_VERIFY_ROWS.
    checked = re.search(r"CUDA_VERIFY_ROWS = (\d+);", (NATIVE / "cuda_verify.h").read_text(encoding="utf-8"))[1]
    assert f"(n_tokens_all <= {checked} || model.arch == LLM_ARCH_QWEN4EXP)" in patch
    tried = set(re.findall(r'!strcmp\(arch, "(\w+)"\)', (NATIVE / "verify_limit.h").read_text(encoding="utf-8")))
    assert tried == {"qwen4exp", "qwen35", "qwen35moe"}
    assert {name.lower() for name in re.findall(r"LLM_ARCH_(\w+)", gate)} == tried
