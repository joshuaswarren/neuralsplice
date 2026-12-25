"""The spark_*_parity.py harnesses, without a GPU or an engine.

The workers are real ls_worker_gpu processes on real mailboxes. They run the
smoke engine, so only the harness itself is under test. What each script asks
of its own engine is checked against stubs.
"""

import functools
import importlib.util
import json
import os
import runpy
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import ModuleType, SimpleNamespace

import pytest

resource = pytest.importorskip("resource")  # POSIX only, like the harnesses
lsp1py = pytest.importorskip("layersplice.lsp1py")
from layersplice import engines  # noqa: E402
from layersplice.engines import smoke  # noqa: E402

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HARNESSES = ["vllm", "sglang", "emmy"]
PROMPT = [3, 5, 7]


def _script(name):
    return os.path.join(TESTS, f"spark_{name}parity.py")


def _load(name):
    spec = importlib.util.spec_from_file_location(
        f"spark_{name}parity", _script(name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def parity(tmp_path, monkeypatch):
    """The shared module, as the scripts import it."""
    monkeypatch.setenv("LOGDIR", str(tmp_path))
    shm = tmp_path / "mailboxes"
    shm.mkdir()
    monkeypatch.setenv("LSP1_SHM_DIR", str(shm))
    monkeypatch.setattr(sys, "path", list(sys.path))
    mod = _load("")
    monkeypatch.setitem(sys.modules, "spark_parity", mod)
    soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
    resource.setrlimit(resource.RLIMIT_CORE, (0, hard))
    yield mod
    resource.setrlimit(resource.RLIMIT_CORE, (soft, hard))


def _smoke_tokens(steps, prompt=PROMPT):
    a, b = (smoke.load("smoke", lo, lo + 4, "all") for lo in (0, 4))
    ids, toks = prompt, []
    for _ in range(steps):
        wire = a.encode_hidden(a.forward(a.embed_tokens(ids)))
        h = b.forward(b.decode_hidden(wire, (1, len(ids), b.n_embd)))
        toks.append(b.argmax_last(h)[0])
        ids = toks[-1:]
    return toks


def _worker_logs(err):
    """The two dumped logs, by worker name."""
    a, b = err.split("===== worker A")[1].split("===== worker B")
    return {"A": a, "B": b}


# ---- the split and its failure reports --------------------------------------


@pytest.fixture(params=HARNESSES)
def waiting(request, run_script, parity, tmp_path, monkeypatch):
    """Run each script's split with loaded workers that never get a token.

    Calls on_wait(workers) once both of them are past loading. From then on
    main is on their stack, whichever call they have reached.
    """
    monkeypatch.setattr(lsp1py.Channel, "produce", lambda *a, **kw: 1)
    next_record = functools.partial(
        parity.next_record, timeout_s=0.5, poll_s=0.1)

    def run(on_wait):
        def hooked(chan, workers, last):
            deadline = time.monotonic() + 60
            logdir, = tmp_path.glob("spark-parity-*")
            while not all("n_embd=" in (logdir / f"w{name}.log").read_text()
                          for name in workers):
                assert time.monotonic() < deadline, "workers did not load"
                time.sleep(0.02)
            on_wait(workers)
            return next_record(chan, workers, last)
        monkeypatch.setattr(parity, "next_record", hooked)
        run_script(request.param, "--split-only")
    return run


def test_stalled_workers_log_their_python_stack(waiting, capfd):
    with pytest.raises(SystemExit, match=r"no token within 0\.5s"):
        waiting(lambda workers: None)
    for log in _worker_logs(capfd.readouterr().err).values():
        assert "Aborted" in log and "in main" in log


def test_native_crash_logs_the_python_stack(waiting, capfd):
    def crash(workers):
        workers["B"].send_signal(signal.SIGSEGV)
        # On a busy machine it can outlive the 0.5s that `waiting` allows.
        workers["B"].wait(timeout=60)

    with pytest.raises(SystemExit, match="worker B exited with code -11"):
        waiting(crash)
    log = _worker_logs(capfd.readouterr().err)["B"]
    assert "Segmentation fault" in log and "in main" in log


def test_interrupted_run_stops_the_workers_and_prints_their_logs(
        waiting, capfd):
    seen = {}

    def interrupt(workers):
        seen.update(workers)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        waiting(interrupt)
    assert [proc.poll() for proc in seen.values()] == [-signal.SIGABRT] * 2
    _worker_logs(capfd.readouterr().err)


def test_unkillable_worker_does_not_hang_the_harness(parity, capfd):
    waits, signals = [], []

    def wait(timeout=None):
        assert timeout is not None, "wait without a limit"
        waits.append(timeout)
        raise subprocess.TimeoutExpired("worker", timeout)

    proc = SimpleNamespace(
        pid=7, poll=lambda: None, wait=wait, send_signal=signals.append,
        kill=lambda: signals.append(signal.SIGKILL))
    parity.stop_workers({"A": proc}, finished=False)
    assert signals == [signal.SIGABRT, signal.SIGKILL]
    assert len(waits) == 2
    assert "worker A (pid 7) survived SIGKILL" in capfd.readouterr().err


@pytest.mark.parametrize(("codes", "last", "record", "failure"), [
    ((0, 0), True, b"tok", None),  # both finished; their last token is waiting
    ((0, -11), True, b"tok", None),  # the record is valid even if the worker's run failed
    ((0, None), False, None, "worker A exited with code 0"),
    ((None, -11), True, None, "worker B exited with code -11"),
    ((0, 0), True, None, "both workers exited"),
])
def test_next_record_after_a_worker_exits(parity, codes, last, record, failure):
    workers = {name: SimpleNamespace(poll=lambda code=code: code)
               for name, code in zip("AB", codes, strict=True)}
    chan = SimpleNamespace(consume=lambda timeout_s: record)
    if failure is None:
        assert parity.next_record(chan, workers, last) == record
    else:
        with pytest.raises(parity.WorkerFailure, match=failure):
            parity.next_record(chan, workers, last)


def test_dead_worker_uses_one_status_per_process(parity):
    codes = iter([None, -11])
    workers = {"A": SimpleNamespace(poll=lambda: 0), "B": SimpleNamespace(poll=lambda: next(codes))}
    assert parity.dead_worker(workers, last=True) is None
    assert parity.dead_worker(workers, last=True) == "worker B exited with code -11"


def test_a_single_clean_last_exit_is_named(parity):
    assert parity.dead_worker({"B": SimpleNamespace(poll=lambda: 0)}, last=True) == "worker B exited with code 0"


def test_no_workers_is_not_both_workers_exited(parity):
    """`all()` over nothing is true, so an empty split used to report two exits that never happened."""
    chan = SimpleNamespace(consume=lambda timeout_s: None)
    with pytest.raises(parity.WorkerFailure, match="no workers were started"):
        parity.next_record(chan, {}, last=False)


def test_a_timeout_names_the_worker_that_already_exited(parity):
    """A clean exit on the last step is not a failure, so the timeout has to say who is gone."""
    workers = {
        "A": SimpleNamespace(poll=lambda: 0),  # handed on its record and exited
        "B": SimpleNamespace(poll=lambda: None),  # alive, and never produces
    }
    chan = SimpleNamespace(consume=lambda timeout_s: None)
    with pytest.raises(parity.WorkerFailure) as failed:
        parity.next_record(chan, workers, last=True, timeout_s=0.05, poll_s=0.01)
    message = str(failed.value)
    assert "no token within 0.05s" in message
    assert "worker A already exited with code 0" in message
    assert "worker B still running" in message


def test_next_record_caps_the_last_poll_at_the_remaining_budget(parity, monkeypatch):
    now, waits = [0.0], []
    monkeypatch.setattr(parity.time, "monotonic", lambda: now[0])

    def consume(timeout_s):
        waits.append(timeout_s)
        now[0] += timeout_s

    with pytest.raises(parity.WorkerFailure, match="no token within 0.25s"):
        parity.next_record(SimpleNamespace(consume=consume), {"A": SimpleNamespace(poll=lambda: None)},
                           last=False, timeout_s=0.25, poll_s=0.1)
    assert waits == pytest.approx([0.1, 0.1, 0.05])
    assert now[0] == pytest.approx(0.25)


def test_next_record_only_drains_the_mailbox_after_a_worker_dies(parity):
    waits = []

    def consume(timeout_s):
        waits.append(timeout_s)
        return b"buffered"

    workers = {"B": SimpleNamespace(poll=lambda: -11)}
    assert parity.next_record(SimpleNamespace(consume=consume), workers, last=True) == b"buffered"
    assert waits == [0.0]


def test_dump_logs_names_a_missing_log_and_still_dumps_the_other(
        parity, tmp_path, capfd):
    """A dump that raised would hide the failure that asked for it, and lose the logs after the bad one."""
    gone, kept = tmp_path / "wA.log", tmp_path / "wB.log"
    kept.write_text("worker B said something\n")
    parity.dump_logs({"A": str(gone), "B": str(kept)})
    err = capfd.readouterr().err
    assert f"===== worker A: no log at {gone}" in err
    assert "worker B said something" in err
    assert "===== end of worker B =====" in err


def test_dump_logs_says_how_each_worker_ended(parity, tmp_path, capfd):
    log = tmp_path / "wA.log"
    log.write_text("a line\n")
    parity.dump_logs({"A": str(log)}, {"A": SimpleNamespace(poll=lambda: -11)})
    assert "(exited with code -11)" in capfd.readouterr().err
    parity.dump_logs({"A": str(log)}, {"A": SimpleNamespace(poll=lambda: None)})
    assert "(still running)" in capfd.readouterr().err


def test_the_harness_prints_its_stack_on_a_native_crash():
    """The workers get PYTHONFAULTHANDLER; the harness itself needs the same."""
    code = f"""
import sys
sys.path.insert(0, {TESTS!r})
import faulthandler
import spark_parity
print(faulthandler.is_enabled())
"""
    done = subprocess.run([sys.executable, "-c", code], text=True,
                          capture_output=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "True"


# ---- time limit of the reference and --inproc runs --------------------------


def test_time_limit_leaves_a_finished_run_alone(parity):
    before = signal.getsignal(signal.SIGALRM)
    with parity.time_limit(60, "the run"):
        pass
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)
    assert signal.getsignal(signal.SIGALRM) == before


def test_time_limit_ends_a_native_call_that_never_returns(tmp_path):
    # lsp1_wait goes back to sleep after a signal, so nothing can be raised.
    code = f"""
import sys
sys.path.insert(0, {TESTS!r})
import spark_parity as parity
chan = parity.lsp1py.Channel.create(
    {str(tmp_path / "x.shm")!r}, "x", 64, parity.lsp1py.LSP1_DTYPE_U32, 1)
with parity.time_limit(0.1, "the run", grace_s=0.4):
    chan.consume(120.0)
"""
    t0 = time.monotonic()
    done = subprocess.run([sys.executable, "-c", code], text=True,
                          capture_output=True, timeout=110)
    assert time.monotonic() - t0 < 100
    assert done.returncode == 1
    assert "Timeout" in done.stderr and "in consume" in done.stderr


# ---- each script's command line ---------------------------------------------


@pytest.fixture
def run_script(parity, tmp_path, monkeypatch):
    """Run a script's command line on the smoke engine.

    "smoke" is the model directory here and the engine's built-in 8-layer
    model in the workers.
    """
    (tmp_path / "smoke").mkdir()
    monkeypatch.chdir(tmp_path)
    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = SimpleNamespace(
        from_pretrained=lambda model: lambda text, **kw: {"input_ids": PROMPT})
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    main = parity.main

    def run(name, *flags, reference=None, inproc=None, n_layers=8):
        (tmp_path / "smoke" / "config.json").write_text(json.dumps(
            {"num_hidden_layers": n_layers, "architectures": ["Smoke"]}))
        calls = []
        monkeypatch.setattr(
            parity, "main", lambda *args, **kw: calls.append((args, kw)))
        runpy.run_path(_script(f"{name}_"), run_name="__main__")
        [((doc, engine, _, _), kw)] = calls
        assert engine == name
        monkeypatch.setattr(sys, "argv", ["harness", "smoke", *flags])
        main(doc, "smoke", reference, inproc, **kw)
    return run


@pytest.mark.parametrize("name", HARNESSES)
def test_split_is_compared_with_the_reference(run_script, parity, capfd, name):
    toks = _smoke_tokens(parity.NSTEPS)

    def reference(*args):
        assert args == ("smoke", 8, PROMPT)
        return toks

    with pytest.raises(SystemExit) as done:
        run_script(name, reference=reference)
    assert done.value.code == 0
    assert "PARITY 12/12 steps compared, mismatches=[]" in capfd.readouterr().out

    toks[3] += 1
    with pytest.raises(SystemExit) as done:
        run_script(name, reference=reference)
    assert done.value.code == 1
    assert "mismatches=[3]" in capfd.readouterr().out


@pytest.mark.parametrize(("codes", "failure"), [
    ((0, 0), None),
    ((0, 1), "worker B exited with code 1"),
    ((-11, 0), "worker A exited with code -11"),
    ((0, None), "worker B did not exit"),
])
def test_a_final_record_is_not_a_successful_worker_shutdown(parity, monkeypatch, capfd, codes, failure):
    """The last token may be waiting before wait() reveals a crash or hang."""
    monkeypatch.setattr(parity, "NSTEPS", 1)
    channel = SimpleNamespace(produce=lambda *a, **k: None, close=lambda: None,
                              consume=lambda _: (b"\x2a\0\0\0", (1, 1, 0), lsp1py.LSP1_END_OF_SESSION))
    monkeypatch.setattr(parity.lsp1py.Channel, "create", lambda *a, **k: channel)

    exits = iter(codes)

    def spawn(*_, stdout, **__):
        code = next(exits)
        state = SimpleNamespace(returncode=None)
        stdout.write("fixture worker log\n")

        def wait(timeout):
            if code is None:
                raise subprocess.TimeoutExpired("fixture worker", timeout)
            state.returncode = code
            return code

        state.poll = lambda: state.returncode
        state.wait = wait
        state.kill = lambda: None
        state.pid = 123
        return state

    monkeypatch.setattr(parity.subprocess, "Popen", spawn)
    if failure is None:
        assert parity.run_split("fixture", "fixture", 2, [1]) == [42]
        assert "fixture worker log" not in capfd.readouterr().err
    else:
        with pytest.raises(SystemExit, match=f"split failed after final record: {failure}"):
            parity.run_split("fixture", "fixture", 2, [1])
        assert capfd.readouterr().err.count("fixture worker log") == 2


@pytest.mark.parametrize("count", [0, 11, 13], ids=["empty", "short", "extra"])
@pytest.mark.parametrize("name", HARNESSES)
def test_matching_incomplete_runs_do_not_pass(run_script, parity, monkeypatch, capfd, name, count):
    tokens = [7] * count
    monkeypatch.setattr(parity, "run_split", lambda *args: tokens)
    with pytest.raises(SystemExit) as done:
        run_script(name, reference=lambda *args: tokens)
    assert done.value.code == 1
    assert f"expected {parity.NSTEPS} tokens" in capfd.readouterr().out


@pytest.mark.parametrize("record,steps,reason", [
    ((b"\x07", (1, 1, 0), 1), 1, "invalid token record"),
    ((b"\x07" * 8, (1, 1, 0), 1), 1, "invalid token record"),
    ((b"\x07" * 4, (1, 2, 0), 1), 1, "invalid token record"),
    ((b"\x07" * 4, (1, 1, 0), 1), 2, "unexpected end of session"),
    ((b"\x07" * 4, (1, 1, 0), 0), 1, "missing end of session"),
    ((b"\x07" * 4, (1, 1, 0), 1 | lsp1py.LSP1_SEND_LOGITS), 1, "unexpected record flags"),
], ids=["short", "extra", "shape", "early-end", "missing-end", "flags"])
@pytest.mark.parametrize("name", HARNESSES)
def test_bad_mailbox_reply_fails_and_reaps_both_workers(
        run_script, parity, monkeypatch, capfd, name, record, steps, reason):
    pending, signalled, waited = [], [], []

    def popen(*args, **kwargs):
        proc = SimpleNamespace(
            poll=lambda: None, send_signal=signalled.append,
            wait=lambda timeout: waited.append(timeout))
        pending.append(proc)
        return proc

    monkeypatch.setattr(parity.subprocess, "Popen", popen)
    monkeypatch.setattr(lsp1py.Channel, "produce", lambda *args, **kwargs: 1)
    monkeypatch.setattr(parity, "next_record", lambda *args: record)
    parity.NSTEPS = steps
    with pytest.raises(SystemExit, match=f"split failed at step 0: {reason}"):
        run_script(name, "--split-only")
    assert len(pending) == len(waited) == 2
    assert signalled == [signal.SIGABRT, signal.SIGABRT]
    _worker_logs(capfd.readouterr().err)


def test_successive_splits_do_not_share_mailboxes_or_logs(parity, monkeypatch):
    monkeypatch.setattr(parity, "NSTEPS", 1)
    paths, closes, launches = [], [], []

    def create(path, *args):
        paths.append(path)
        return SimpleNamespace(
            produce=lambda *a, **k: None,
            consume=lambda _: (b"\x2a\0\0\0", (1, 1, 0), lsp1py.LSP1_END_OF_SESSION),
            close=lambda: closes.append(path),
        )

    def spawn(argv, *, stdout, **kwargs):
        session = argv[argv.index("--session") + 1]
        launches.append((session, stdout.name))
        stdout.write(f"worker for {session}\n")
        return SimpleNamespace(poll=lambda: 0, wait=lambda timeout: 0)

    monkeypatch.setattr(parity.lsp1py.Channel, "create", create)
    monkeypatch.setattr(parity.subprocess, "Popen", spawn)
    assert parity.run_split("vllm", "fixture", 2, [1]) == [42]
    assert parity.run_split("sglang", "fixture", 2, [1]) == [42]

    first, second = launches[0][0], launches[2][0]
    assert first != second
    assert [session for session, _ in launches] == [first, first, second, second]
    assert len({log for _, log in launches}) == 4
    for session, log in launches:
        with open(log) as stream:
            assert stream.read() == f"worker for {session}\n"
    assert len(set(paths)) == len(closes) == 6
    assert all(not os.path.isdir(os.path.dirname(path)) for path in paths)


def test_parallel_splits_keep_their_worker_pairs_separate(parity, tmp_path, monkeypatch):
    # Both controller threads reach worker A's spawn before either launches.
    # This leaves both mailbox sets live together, even on a slow CPU worker.
    barrier = Barrier(2, timeout=30)
    popen = subprocess.Popen
    sessions = []

    def spawn(argv, **kwargs):
        if "--first" in argv:
            sessions.append(argv[argv.index("--session") + 1])
            barrier.wait()
            assert len(set(sessions)) == 2
        return popen(argv, **kwargs)

    monkeypatch.setattr(parity.subprocess, "Popen", spawn)
    monkeypatch.setattr(parity, "NSTEPS", 2)
    legacy = tmp_path / "mailboxes" / "layersplice-p1"
    legacy.mkdir()
    marker = legacy / "other-session"
    marker.write_text("do not remove")
    prompts = ([3, 5, 7], [11, 13, 17])
    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = [pool.submit(parity.run_split, "smoke", "smoke", 8, prompt) for prompt in prompts]
        for run, prompt in zip(runs, prompts, strict=True):
            assert run.result(timeout=60) == _smoke_tokens(2, prompt)
    assert marker.read_text() == "do not remove"
    assert list(legacy.parent.iterdir()) == [legacy]
    assert len(list(tmp_path.glob("spark-parity-*/wA.log"))) == 2
    assert len(list(tmp_path.glob("spark-parity-*/wB.log"))) == 2


def test_split_setup_failure_closes_the_first_mailbox(parity, monkeypatch):
    created, closed = [], []

    def create(path, *args):
        created.append(path)
        if len(created) == 2:
            raise OSError("no output mailbox")
        return SimpleNamespace(close=lambda: closed.append(path))

    monkeypatch.setattr(parity.lsp1py.Channel, "create", create)
    with pytest.raises(OSError, match="no output mailbox"):
        parity.run_split("emmy", "fixture", 2, [1])
    assert closed == created[:1]
    assert not os.path.isdir(os.path.dirname(created[0]))


@pytest.mark.parametrize("name", HARNESSES)
def test_worker_that_fails_to_load_is_reported(run_script, capfd, name):
    # The smoke model has 8 layers, so worker B cannot load 5:10.
    with pytest.raises(SystemExit, match="step 0: worker B exited with code 1"):
        run_script(name, "--split-only", n_layers=10)
    assert "AssertionError" in _worker_logs(capfd.readouterr().err)["B"]


@pytest.mark.parametrize("name", HARNESSES)
def test_reference_that_never_ends_is_stopped(run_script, parity, capfd, name):
    def reference(*args):
        while True:
            pass

    parity.REF_TIMEOUT_S = 0.2
    with pytest.raises(TimeoutError, match=r"reference run .* within 0\.2s"):
        run_script(name, reference=reference)
    # emmy's reference is known not to finish, so its split comes first.
    assert ("split   :" in capfd.readouterr().out) == (name == "emmy")


@pytest.mark.parametrize("name", HARNESSES)
def test_workers_get_the_engine_options(run_script, parity, monkeypatch, name):
    argvs = []
    popen = subprocess.Popen

    def spawn(argv, **kw):
        argvs.append(argv)
        return popen(argv, **kw)

    monkeypatch.setattr(parity.subprocess, "Popen", spawn)
    run_script(name, "--split-only")
    options = [f"dtype={parity.DTYPE}"]
    if name == "sglang":
        options.append(f"mem_frac={os.environ.get('MEM_FRAC', '0.25')}")
    for argv in argvs:
        assert [argv[i + 1] for i, arg in enumerate(argv)
                if arg == "--engine-arg"] == options
        # vLLM and SGLang refuse more than the model has; TinyLlama has 2048.
        assert int(argv[argv.index("--n-ctx") + 1]) <= 2048
    assert len(argvs) == 2


@pytest.mark.parametrize("name", HARNESSES)
def test_script_without_a_model_prints_its_usage(monkeypatch, parity, name):
    monkeypatch.setattr(sys, "argv", ["harness"])
    with pytest.raises(SystemExit) as done:
        runpy.run_path(_script(f"{name}_"), run_name="__main__")
    assert f"tests/spark_{name}_parity.py /hf" in done.value.code
    assert "--split-only" in done.value.code


# ---- what each script asks of its engine ------------------------------------


class _Hidden:
    """The tensor operations run_inproc uses."""

    def __init__(self, values):
        self.values, self.shape = values, (1, len(values), 1)

    def float(self):
        return self

    def __sub__(self, other):
        return _Hidden([a - b for a, b in zip(self.values, other.values)])

    def abs(self):
        return _Hidden([abs(a) for a in self.values])

    def __gt__(self, x):
        return _Hidden([a > x for a in self.values])

    def max(self):
        return SimpleNamespace(item=lambda: max(self.values))

    def sum(self):
        return SimpleNamespace(item=lambda: sum(self.values))


class _AddLayers:
    """Stage that adds one per layer, plus `skew` when it owns the tail."""

    n_embd = 1

    def __init__(self, add):
        self.add, self.runner = add, object()

    def embed_tokens(self, ids):
        return _Hidden(list(ids))

    def forward(self, h):
        return _Hidden([x + self.add for x in h.values])

    def encode_hidden(self, h):
        return json.dumps(h.values).encode()

    def decode_hidden(self, buf, shape):
        h = _Hidden(json.loads(buf))
        assert h.shape == tuple(shape)
        return h

    def argmax_last(self, h):
        return h.values[-1] % 32, b""


@pytest.mark.parametrize("skew", [0, 1])
@pytest.mark.parametrize("name", HARNESSES)
def test_inproc_compares_both_halves_with_the_whole(
        parity, monkeypatch, name, skew):
    loads = []

    def load(model, lo, hi, parts, runner=None, **kw):
        assert (model, parts) == ("model", "all")
        assert (kw["n_ctx"], kw["dtype"]) == (parity.N_CTX, parity.DTYPE)
        stage = _AddLayers(hi - lo + (skew if lo else 0))
        loads.append((lo, hi, runner, stage))
        return stage

    def load_backend(engine):
        assert engine == name
        return SimpleNamespace(load=load)

    monkeypatch.setattr(engines, "load_backend", load_backend)
    assert _load(f"{name}_").run_inproc("model", 8, PROMPT) == (skew == 0)
    assert [load[:2] for load in loads] == [(0, 8), (0, 4), (4, 8)]
    # SGLang can start only one runner per process.
    shared = loads[0][3].runner if name == "sglang" else None
    assert [load[2] for load in loads] == [None, shared, shared]


def test_vllm_reference_does_not_stop_at_eos(parity, monkeypatch):
    llm_args = {}

    class LLM:
        def __init__(self, **kw):
            llm_args.update(kw)

        def generate(self, prompts, sp):
            assert prompts == [{"prompt_token_ids": PROMPT}]
            # vLLM ends a request at EOS (here token 2) unless ignore_eos.
            ids = [9, 2] + [9] * (sp["max_tokens"] - 2)
            if not sp.get("ignore_eos"):
                ids = ids[:2]
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=ids)])]

    vllm = ModuleType("vllm")
    vllm.LLM, vllm.SamplingParams = LLM, dict
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    toks = _load("vllm_").run_reference("model", 8, PROMPT)
    assert len(toks) == parity.NSTEPS
    assert (llm_args["model"], llm_args["max_model_len"]) == (
        "model", parity.N_CTX)


def test_sglang_reference_decodes_every_step(parity, monkeypatch):
    runner = SimpleNamespace(init_cuda_graphs=lambda **kw: None)

    def load(model, lo, hi, parts, **kw):
        assert (model, lo, hi, parts) == ("model", 0, 8, "all")
        assert kw["n_ctx"] == parity.N_CTX
        return SimpleNamespace(runner=runner)

    def prepare(n, length, custom_inputs, output_len):
        assert (n, length, custom_inputs) == (1, len(PROMPT), [PROMPT])
        assert output_len == parity.NSTEPS
        return "reqs"

    one_batch = ModuleType("sglang.benchmark.one_batch")
    one_batch.prepare_synthetic_inputs_for_latency_test = prepare
    one_batch.extend = lambda reqs, r: ([10], None, "batch")
    one_batch.decode = lambda ids, batch, r: ([ids[0] + 1], None)
    for mod in (ModuleType("sglang"), ModuleType("sglang.benchmark"), one_batch):
        monkeypatch.setitem(sys.modules, mod.__name__, mod)
    monkeypatch.setattr(
        engines, "load_backend", lambda engine: SimpleNamespace(load=load))
    toks = _load("sglang_").run_reference("model", 8, PROMPT)
    assert toks == list(range(10, 10 + parity.NSTEPS))


def test_emmy_reference_samples_the_largest_logit(parity, monkeypatch):
    pytest.importorskip("numpy")

    def generate(logits, ids, max_new_tokens, eos_ids, sampler):
        assert (ids, eos_ids) == (PROMPT, None)
        return [sampler(logits(ids))] * max_new_tokens

    def create(model, seq_len):
        assert model == "model" and seq_len >= len(PROMPT) + parity.NSTEPS
        return SimpleNamespace(logits=lambda ids: [0.0, 2.0, 1.0])

    mod = ModuleType("emmy.commands.generate")
    mod._CompiledLM, mod.generate = SimpleNamespace(create=create), generate
    for m in (ModuleType("emmy"), ModuleType("emmy.commands"), mod):
        monkeypatch.setitem(sys.modules, m.__name__, m)
    toks = _load("emmy_").run_reference("model", 8, PROMPT)
    assert toks == [1] * parity.NSTEPS
