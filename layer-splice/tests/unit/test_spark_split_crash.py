"""The split that the SGLang and emmy parity harnesses share, without a GPU."""

import importlib
import json
import os
import re
import subprocess
import sys

import pytest

pytest.importorskip("layersplice.lsp1py")

TESTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOKENIZER = """class AutoTokenizer:
    @staticmethod
    def from_pretrained(model):
        return lambda text, **kw: {"input_ids": [3, 5, 7]}
"""


@pytest.mark.parametrize("engine", ["sglang", "emmy"])
def test_dead_workers_end_the_run_with_their_logs(engine, tmp_path):
    # Run as a user runs it. Neither engine can load a model without weights.
    (tmp_path / "config.json").write_text(
        json.dumps({"num_hidden_layers": 8, "architectures": ["None"]}))
    (tmp_path / "transformers.py").write_text(TOKENIZER)
    # Its own mailboxes: the harness first deletes the directory of its session.
    env = dict(os.environ, PYTHONPATH=str(tmp_path), LOGDIR=str(tmp_path),
               LSP1_SHM_DIR=str(tmp_path), CUDA_VISIBLE_DEVICES="")
    run = subprocess.run(
        [sys.executable, os.path.join(TESTS, f"spark_{engine}_parity.py"),
         str(tmp_path), "--split-only"],
        env=env, capture_output=True, text=True, timeout=120)
    assert run.returncode == 1
    assert re.search(r"split failed at step 0: worker [AB] exited with code 1",
                     run.stderr)
    assert f"{engine}_backend.py" in run.stderr


def test_both_workers_get_the_engine_and_its_arguments(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(TESTS)
    monkeypatch.setenv("LOGDIR", str(tmp_path))
    monkeypatch.setenv("LSP1_SHM_DIR", str(tmp_path))
    harness = importlib.import_module("spark_vllm_parity")
    monkeypatch.setattr(harness, "MODEL", "smoke")
    argvs, popen = [], subprocess.Popen

    def spawn(argv, **kw):
        argvs.append(argv)
        return popen(argv, **kw)

    monkeypatch.setattr(harness.subprocess, "Popen", spawn)
    toks = harness.run_split(
        2, [3, 5, 7], "smoke", ["--engine-arg", "mem_frac=0.25"])
    assert len(toks) == harness.NSTEPS
    assert ["mem_frac=0.25" in argv for argv in argvs] == [True, True]
