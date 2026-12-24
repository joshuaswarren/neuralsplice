"""run_split of spark_vllm_parity.py with real workers, without a GPU.

The workers are real ls_worker_gpu processes on real mailboxes. They run the
smoke engine instead of vLLM, so only the harness itself is under test.
"""

import functools
import importlib.util
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace

import pytest

resource = pytest.importorskip("resource")  # POSIX only, like the harness
lsp1py = pytest.importorskip("layersplice.lsp1py")
from layersplice.engines import smoke  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
HARNESS = os.path.join(os.path.dirname(HERE), "spark_vllm_parity.py")
CFG = {"n_layer": 8, "n_embd": 8, "n_vocab": 32, "seed": 4242}
PROMPT = [3, 5, 7]


@pytest.fixture
def harness(tmp_path, monkeypatch):
    monkeypatch.setenv("LOGDIR", str(tmp_path))
    spec = importlib.util.spec_from_file_location("spark_vllm_parity", HARNESS)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ENGINE = "smoke"
    mod.SID = f"vllm-parity-{os.getpid()}"
    mod.MODEL = str(tmp_path / "smoke.json")
    soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
    resource.setrlimit(resource.RLIMIT_CORE, (0, hard))
    yield mod
    resource.setrlimit(resource.RLIMIT_CORE, (soft, hard))
    shutil.rmtree(os.path.dirname(mod.chan_path("x")), ignore_errors=True)


@pytest.fixture
def waiting(harness, tmp_path, monkeypatch):
    """Run the split with loaded workers that never get a token.

    Calls on_wait(workers) once both of them are past loading. From then on
    main is on their stack, whichever call they have reached.
    """
    with open(harness.MODEL, "w") as f:
        json.dump(CFG, f)
    monkeypatch.setattr(lsp1py.Channel, "produce", lambda *a, **kw: 1)
    next_record = functools.partial(
        harness.next_record, timeout_s=0.5, poll_s=0.1)

    def run(on_wait):
        def hooked(chan, workers, last):
            deadline = time.monotonic() + 60
            while not all("n_embd=" in (tmp_path / f"w{name}.log").read_text()
                          for name in workers):
                assert time.monotonic() < deadline, "workers did not load"
                time.sleep(0.02)
            on_wait(workers)
            return next_record(chan, workers, last)
        monkeypatch.setattr(harness, "next_record", hooked)
        harness.run_split(8, PROMPT)
    return run


def _reference(steps):
    a, b = (smoke.Stage(dict(CFG), lo, lo + 4, "all") for lo in (0, 4))
    ids, toks = PROMPT, []
    for _ in range(steps):
        wire = a.encode_hidden(a.forward(a.embed_tokens(ids)))
        h = b.forward(b.decode_hidden(wire, (1, len(ids), CFG["n_embd"])))
        toks.append(b.argmax_last(h)[0])
        ids = toks[-1:]
    return toks


def test_split_returns_every_token(harness):
    with open(harness.MODEL, "w") as f:
        json.dump(CFG, f)
    assert harness.run_split(8, PROMPT) == _reference(harness.NSTEPS)


def test_crashed_worker_fails_the_run_and_prints_its_traceback(harness, capfd):
    # No model file, so the workers die while loading.
    with pytest.raises(SystemExit, match=r"step 0: worker [AB] exited with code 1"):
        harness.run_split(8, PROMPT)
    err = capfd.readouterr().err
    assert "===== worker A" in err and "===== worker B" in err
    assert "FileNotFoundError" in err


def _worker_logs(err):
    """The two dumped logs, by worker name."""
    a, b = err.split("===== worker A")[1].split("===== worker B")
    return {"A": a, "B": b}


def test_stalled_workers_log_their_python_stack(waiting, capfd):
    with pytest.raises(SystemExit, match=r"no token within 0\.5s"):
        waiting(lambda workers: None)
    for log in _worker_logs(capfd.readouterr().err).values():
        assert "Aborted" in log and "in main" in log


def test_native_crash_logs_the_python_stack(waiting, capfd):
    with pytest.raises(SystemExit, match="worker B exited with code -11"):
        waiting(lambda workers: workers["B"].send_signal(signal.SIGSEGV))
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


def test_unkillable_worker_does_not_hang_the_harness(harness, capfd):
    waits, signals = [], []

    def wait(timeout=None):
        assert timeout is not None, "wait without a limit"
        waits.append(timeout)
        raise subprocess.TimeoutExpired("worker", timeout)

    proc = SimpleNamespace(
        pid=7, poll=lambda: None, wait=wait, send_signal=signals.append,
        kill=lambda: signals.append(signal.SIGKILL))
    harness.stop_workers({"A": proc}, finished=False)
    assert signals == [signal.SIGABRT, signal.SIGKILL]
    assert len(waits) == 2
    assert "worker A (pid 7) survived SIGKILL" in capfd.readouterr().err


def test_split_and_reference_use_a_context_tinyllama_accepts(
        harness, monkeypatch):
    # vLLM raises for a max_model_len above max_position_embeddings.
    argvs, llm_args = [], {}
    popen = subprocess.Popen

    def spawn(argv, **kw):
        argvs.append(argv)
        return popen(argv, **kw)

    class LLM:
        def __init__(self, **kw):
            llm_args.update(kw)

        def generate(self, prompts, sp):
            # vLLM ends a request at EOS (here token 2) unless ignore_eos.
            ids = [9, 2] + [9] * (sp["max_tokens"] - 2)
            if not sp.get("ignore_eos"):
                ids = ids[:2]
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=ids)])]

    vllm = ModuleType("vllm")
    vllm.LLM, vllm.SamplingParams = LLM, dict
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setattr(harness.subprocess, "Popen", spawn)
    with open(harness.MODEL, "w") as f:
        json.dump(CFG, f)

    split, ref = harness.run_split(8, PROMPT), harness.run_baseline(PROMPT)
    assert len(split) == len(ref) == harness.NSTEPS
    lengths = [int(argv[argv.index("--n-ctx") + 1]) for argv in argvs]
    assert lengths == [llm_args["max_model_len"]] * 2
    assert max(lengths) <= 2048


@pytest.mark.parametrize(("codes", "last", "record", "failure"), [
    ((0, 0), True, b"tok", None),  # both finished; their last token is waiting
    ((0, None), False, None, "worker A exited with code 0"),
    ((None, -11), True, None, "worker B exited with code -11"),
    ((0, 0), True, None, "both workers exited"),
])
def test_next_record_after_a_worker_exits(harness, codes, last, record, failure):
    workers = {name: SimpleNamespace(poll=lambda code=code: code)
               for name, code in zip("AB", codes, strict=True)}
    chan = SimpleNamespace(consume=lambda timeout_s: record)
    if failure is None:
        assert harness.next_record(chan, workers, last) == record
    else:
        with pytest.raises(harness.WorkerFailure, match=failure):
            harness.next_record(chan, workers, last)
