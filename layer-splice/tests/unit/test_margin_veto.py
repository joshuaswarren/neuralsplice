"""The Tier-2 margin veto's learned weights: what the trainer saves, the gate loads after a restart."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from layersplice.ls_bench import MarginVeto

TOOLS = Path(__file__).resolve().parents[2] / "tools"


@pytest.fixture(scope="module")
def trainer():
    spec = importlib.util.spec_from_file_location("train_margin_veto", TOOLS / "train_margin_veto.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _rounds(path, n=40):
    """Rounds where a low rolling match rate (feature 1) loses: the veto has one thing to learn."""
    with open(path, "w") as out:
        for i in range(n):
            lose = i % 2 == 0
            feats = [1.0, 0.1 if lose else 0.9, 2.0 if lose else 0.0, 0.0 if lose else 3.0, 0.0, 0.0, 0.0, 0.0]
            out.write(json.dumps({"feats": feats, "t_round_ms": 30.0, "emitted": 1 if lose else 4,
                                  "offered": 3, "matched": 0 if lose else 3}) + "\n")


def _train(trainer, monkeypatch, rounds, out):
    monkeypatch.setattr(sys, "argv", ["train_margin_veto.py", "--rounds", str(rounds), "--mono-ms", "10",
                                      "--label", "wallclock", "--out", str(out)])
    trainer.main()


def test_trained_weights_survive_a_restart(trainer, tmp_path, monkeypatch):
    rounds, out = tmp_path / "rounds.jsonl", tmp_path / "veto.json"
    _rounds(rounds)
    _train(trainer, monkeypatch, rounds, out)
    saved = json.loads(out.read_text())
    assert saved["version"] == 1 and saved["type"] == "margin-veto-logreg" and saved["feats"] == MarginVeto.FEATS
    # A fresh process: the same decisions from the file alone.
    veto = MarginVeto.load(out)
    losing = [1.0, 0.1, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    winning = [1.0, 0.9, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0]
    assert veto.decide(losing) and not veto.decide(winning)
    assert (veto.w, veto.b, veto.thr) == (saved["w"], saved["b"], saved["thr"])
    assert not list(tmp_path.glob("*.tmp"))


def test_a_failed_save_keeps_the_previous_weights(trainer, tmp_path, monkeypatch):
    rounds, out = tmp_path / "rounds.jsonl", tmp_path / "veto.json"
    _rounds(rounds)
    _train(trainer, monkeypatch, rounds, out)
    before = out.read_text()

    def torn(obj, handle, **kwargs):
        handle.write('{"type": "margin-veto-logreg", "w": [0.1,')
        raise OSError("disk full")

    monkeypatch.setattr(trainer.json, "dump", torn)
    with pytest.raises(OSError):
        _train(trainer, monkeypatch, rounds, out)
    assert out.read_text() == before
    MarginVeto.load(out)


def test_weights_from_before_the_version_field_still_load(tmp_path):
    # The committed Gap-2 artifact predates "version"; it is schema 1.
    old = Path(__file__).resolve().parents[2] / "receipts/2026-12-14-gap2-tier2-veto-artifact.json"
    veto = MarginVeto.load(old)
    assert len(veto.w) == len(MarginVeto.FEATS)


@pytest.mark.parametrize("change, why", [
    ({"version": 2}, "version"),
    ({"type": "other-gate"}, "type"),
    ({"feats": MarginVeto.FEATS[::-1]}, "feature"),
    ({"w": [0.0] * 7}, "weights"),
    ({"w": [float("nan")] + [0.0] * 7}, "finite"),
    ({"thr": float("inf")}, "finite"),
    ({"b": "0.5"}, "finite"),
    # A whole number past the float range overflows math.isfinite itself;
    # the gate must still refuse by name, not traceback.
    ({"w": [10 ** 400] + [0.0] * 7}, "finite"),
    ({"b": 10 ** 400}, "finite"),
    ({"thr": 10 ** 400}, "finite"),
])
def test_weights_this_build_cannot_trust_are_refused_by_name(tmp_path, change, why):
    good = {"version": 1, "type": "margin-veto-logreg", "feats": MarginVeto.FEATS, "w": [0.0] * 8, "b": 0.0, "thr": 0.0}
    path = tmp_path / "veto.json"
    path.write_text(json.dumps(good | change))
    with pytest.raises(ValueError, match=why):
        MarginVeto.load(path)


def test_a_truncated_file_is_refused(tmp_path):
    path = tmp_path / "veto.json"
    path.write_text('{"version": 1, "type": "margin-veto-logreg", "w": [0.1,')
    with pytest.raises(ValueError):
        MarginVeto.load(path)


def _train_files(trainer, monkeypatch, tmp_path, files):
    """files: one list of (feats, emitted) per calibration prompt; every round costs 30 ms, a plain step 10 ms."""
    paths = []
    for i, rounds in enumerate(files):
        path = tmp_path / f"rounds-{i}.jsonl"
        path.write_text("".join(json.dumps({"feats": f, "t_round_ms": 30.0, "emitted": e, "offered": 3,
                                            "matched": e - 1}) + "\n" for f, e in rounds))
        paths.append(str(path))
    out = tmp_path / "veto.json"
    monkeypatch.setattr(sys, "argv", ["train_margin_veto.py", "--rounds", *paths, "--mono-ms", "10",
                                      "--label", "wallclock", "--out", str(out)])
    trainer.main()
    return MarginVeto.load(out), json.loads(out.read_text())["calib"]


def test_a_gate_whose_rounds_all_pay_never_vetoes(trainer, tmp_path, monkeypatch):
    # #100's sweep always kept a threshold, so it vetoed at least 2 % of rounds that every one paid.
    files = [[([1.0, 0.1 * (i % 9), 0, 0, 0, i % 7, 0, 0], 4) for i in range(30)] for _ in range(2)]
    veto, calib = _train_files(trainer, monkeypatch, tmp_path, files)
    assert not any(veto.decide(f) for rounds in files for f, _ in rounds)
    assert calib["pred_veto_rate"] == 0


def test_a_loss_only_one_prompt_shows_is_not_learned(trainer, tmp_path, monkeypatch):
    # Prompt 0 loses every round, the others win every round, and a margin feature tells the prompts apart.
    # Fitted on all four the gate would veto prompt 0; held out, prompt 0 is never predicted, so no veto ships.
    files = [[([1.0, 0.5, 0, 0, 0.5, 5.0 * k + 0.01 * i, 1.0, 0], 1 if k == 0 else 4) for i in range(20)]
             for k in range(4)]
    veto, calib = _train_files(trainer, monkeypatch, tmp_path, files)
    assert not any(veto.decide(f) for rounds in files for f, _ in rounds)
    assert calib["threshold_from"] == "out-of-fold"


def test_a_loss_every_prompt_shows_is_still_vetoed(trainer, tmp_path, monkeypatch):
    # Low rolling match rate loses in every prompt: held out or not, the gate vetoes those rounds and only those.
    files = [[([1.0, 0.1 if i % 2 else 0.9, 0, 0, 0, 0, 0, 0], 1 if i % 2 else 4) for i in range(20)]
             for _ in range(4)]
    veto, _calib = _train_files(trainer, monkeypatch, tmp_path, files)
    assert all(veto.decide(f) == (e == 1) for rounds in files for f, e in rounds)
