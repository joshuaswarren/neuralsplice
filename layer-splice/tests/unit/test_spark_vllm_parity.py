"""run_split of spark_vllm_parity.py with real workers, without a GPU.

The workers are real ls_worker_gpu processes on real mailboxes. They run the
smoke engine instead of vLLM, so only the harness itself is under test.
"""

import functools
import importlib.util
import json
import os
import shutil
from types import SimpleNamespace

import pytest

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
    yield mod
    shutil.rmtree(os.path.dirname(mod.chan_path("x")), ignore_errors=True)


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


def test_stalled_workers_are_stopped_and_logged(harness, capfd):
    os.mkfifo(harness.MODEL)  # opening it blocks until someone writes
    harness.next_record = functools.partial(
        harness.next_record, timeout_s=0.5, poll_s=0.1)
    with pytest.raises(SystemExit, match=r"no token within 0\.5s"):
        harness.run_split(8, PROMPT)
    err = capfd.readouterr().err
    assert "===== worker A" in err and "===== worker B" in err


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
