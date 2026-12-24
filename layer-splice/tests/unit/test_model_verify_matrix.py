"""model_verify_matrix harness: ref/split/floor arms over real mailboxes
on the smoke backend — parity + fallback verdict on any host, no GPU."""

import json
import os
import subprocess
import sys

import pytest

pytest.importorskip("layersplice.lsp1py")

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
TOOL = os.path.join(SRC, "tools", "model_verify_matrix.py")

CFG = {"n_layer": 8, "n_embd": 8, "n_vocab": 32, "seed": 4242}


def _run(tmp_path, *argv):
    env = dict(os.environ, PYTHONPATH=SRC)
    return subprocess.run(
        [sys.executable, TOOL, *argv], cwd=SRC, env=env,
        capture_output=True, text=True, timeout=180)


def test_smoke_family_three_arm_parity(tmp_path):
    model = tmp_path / "m.json"
    model.write_text(json.dumps(CFG))
    receipt = tmp_path / "r" / "receipt.json"
    r = _run(tmp_path, "--engine", "smoke", "--model", str(model),
             "--family", "smokefam", "--layers", "8",
             "--prompt-ids", "3,5,7", "--steps", "4",
             "--receipt", str(receipt))
    assert r.returncode == 0, r.stdout + r.stderr
    out = json.loads(receipt.read_text())
    f = out["families"][0]
    assert out["ok"] and f["parity"] and f["floor_ok"]
    assert f["split_parity"]
    assert f["winner"] in ("split", "floor")
    for arm in ("ref", "split", "floor"):
        assert len(f["arms"][arm]["tokens"][0]) == 4
        assert f["arms"][arm]["ms"] > 0
    # all arms agree bitwise, including the in-process ref
    assert f["arms"]["ref"]["tokens"] == f["arms"]["split"]["tokens"] \
        == f["arms"]["floor"]["tokens"]


@pytest.mark.parametrize("rows", [[], [{"family": "missing", "engine": "smoke",
                                       "model": "/missing", "layers": 4, "ids": "1,2"}]])
def test_no_measured_rows_cannot_pass(tmp_path, rows):
    matrix = tmp_path / "mx.json"
    matrix.write_text(json.dumps(rows))
    receipt = tmp_path / "receipt.json"
    result = _run(tmp_path, "--matrix", str(matrix), "--timeout", "1", "--receipt", str(receipt))
    assert result.returncode == 1
    assert not json.loads(receipt.read_text())["ok"]


def test_invalid_or_crashed_row_is_not_an_optional_skip(tmp_path):
    model = tmp_path / "model.json"
    model.write_text(json.dumps(CFG))
    row = dict(family="ok", engine="smoke", model=str(model), layers=8, ids="1,2", steps=2)
    matrix = tmp_path / "mx.json"
    # Requesting a stage beyond the model's eight layers kills the real worker.
    matrix.write_text(json.dumps([row, dict(row, family="empty", steps=0),
                                  dict(row, family="broken", layers=10)]))
    receipt = tmp_path / "receipt.json"
    # The default --timeout: a short one can end before a busy host has started the worker that is to crash.
    result = _run(tmp_path, "--matrix", str(matrix), "--receipt", str(receipt))
    out = json.loads(receipt.read_text())
    assert out["families"][0]["parity"]
    assert out["families"][0]["floor_kind"] == "uncut_lsp1_worker"
    assert all("error" in f for f in out["families"][1:])
    assert "exited before ready" in out["families"][2]["error"]
    assert result.returncode == 1 and not out["ok"]


def test_truncated_graph_cannot_claim_a_winner(tmp_path):
    model = tmp_path / "m.json"
    model.write_text(json.dumps(CFG))
    receipt = tmp_path / "r.json"
    r = _run(tmp_path, "--engine", "smoke", "--model", str(model),
             "--layers", "2", "--prompt-ids", "3,5,7", "--receipt", str(receipt))
    row = json.loads(receipt.read_text())["families"][0]
    assert r.returncode == 1 and not row["parity"] and row["winner"] is None


def test_matrix_file_skips_missing_engine(tmp_path):
    model = tmp_path / "m.json"
    model.write_text(json.dumps(CFG))
    matrix = tmp_path / "mx.json"
    matrix.write_text(json.dumps([
        {"family": "smokefam", "engine": "smoke", "model": str(model),
         "layers": 8, "ids": "3,5,7", "steps": 3},
        {"family": "ghost", "engine": "no-such-engine",
         "model": str(model), "layers": 8, "ids": "1,2", "steps": 2},
    ]))
    receipt = tmp_path / "r" / "receipt.json"
    r = _run(tmp_path, "--matrix", str(matrix), "--receipt", str(receipt))
    out = json.loads(receipt.read_text())
    fams = {f["family"]: f for f in out["families"]}
    assert fams["smokefam"]["parity"]
    assert "skipped" in fams["ghost"]
    assert out["ok"]  # skipped rows don't fail the matrix
    assert r.returncode == 0
