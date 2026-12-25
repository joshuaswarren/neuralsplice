"""Recovery from corrupt on-disk admission state, with no live probes."""
import json
from argparse import Namespace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from layersplice import admission, splice_cli

COMMANDS = [["native-a"], ["native-b"]]
SIGNATURE = "fixture-host"
STATE = {"power": "performance", "thermal": "nominal"}
FILES = {"weights": [1024, 123]}


def _profile(us):
    return {"us_per_token": us, "ids": list(range(128)), "holdout_us": 128 * us,
            "samples": [{"tokens": 16, "text": "same", "elapsed_us": 16 * us}]}


def _baseline():
    return {"choice": "door", "native_cmd": COMMANDS[0], "native": _profile(100), "winner": _profile(80)}


def _save(path):
    admission.save(path, _baseline(), signature=SIGNATURE, state=STATE, files=FILES)


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def _strict(path):
    def refuse(constant):
        raise ValueError(f"non-finite value carried into the new record: {constant}")

    return json.loads(path.read_text(), parse_constant=refuse)


@pytest.fixture
def run(monkeypatch):
    probe_native = Mock(side_effect=lambda _core, cmd, _timeout: _profile(100 if cmd == COMMANDS[0] else 130))
    launch = SimpleNamespace(args=Namespace(ready_wait=10, host_profile="fixture.json"), core="splice-core",
                             draft_candidates=[], probe_door=Mock(return_value=_profile(75)))
    monkeypatch.setattr(splice_cli, "live_signature", lambda: SIGNATURE)
    monkeypatch.setattr(admission, "run_state", lambda _path: STATE)
    monkeypatch.setattr(splice_cli, "probe_native", probe_native)

    def conduct(path):
        probe_native.reset_mock()
        launch.probe_door.reset_mock()
        decision = splice_cli.conduct(launch, COMMANDS, path, FILES)
        return decision, [call.args[1] for call in probe_native.call_args_list]

    return conduct


@pytest.mark.parametrize("damage", [
    {"native": "older-writer-layout"}, {"winner": [80]}, {"native": 100},
    {"winner": {**_profile(80), "us_per_token": float("nan")}},
    {"winner": {**_profile(80), "us_per_token": float("inf")}},
    {"winner": {**_profile(80), "us_per_token": 10**400}},
])
def test_corrupt_active_record_is_remeasured_and_not_archived_as_evidence(tmp_path, run, damage):
    path = tmp_path / "conductor.json"
    _save(path)
    _save(path)  # one clean historical record, independently worth keeping
    clean_history = _strict(path)["history"]
    _write(path, _strict(path) | damage)
    assert admission.load(path, signature=SIGNATURE, files=FILES) == (None, "unreadable record")

    decision, probed = run(path)
    assert decision["choice"] == "door" and decision["complete"] and probed == COMMANDS
    renewed = _strict(path)
    assert renewed["history"] == clean_history
    assert renewed["winner"]["us_per_token"] == 75

    decision, probed = run(path)
    assert decision["choice"] == "door" and probed == COMMANDS[:1]  # repaired record replays normally
    assert _strict(path) == renewed


def test_decoder_recursion_failure_is_a_cold_start_not_a_crash(tmp_path, run, monkeypatch):
    path = tmp_path / "conductor.json"
    damaged = f'{{"version": {admission.VERSION}, "history": ' + "[" * 100 + "0" + "]" * 100 + "}"
    path.write_text(damaged, encoding="utf-8")
    decode = json.loads

    def decode_with_depth_limit(text, **options):
        # The JSON decoder's recursion limit can differ from Python's
        # recursion limit, so model this specific error without assuming either.
        if text == damaged:
            raise RecursionError("JSON nesting limit")
        return decode(text, **options)

    monkeypatch.setattr(admission.json, "loads", decode_with_depth_limit)
    assert admission.load(path, signature=SIGNATURE, files=FILES) == (None, "unreadable record")
    decision, probed = run(path)
    assert decision["choice"] == "door" and probed == COMMANDS
    assert _strict(path)["history"] == []


def test_retire_can_discard_a_corrupt_current_record_without_losing_valid_history(tmp_path):
    path = tmp_path / "conductor.json"
    _save(path)
    _save(path)
    original = _strict(path)
    _write(path, original | {"winner": "broken between load and retire"})
    admission.retire(path, "could not replay")
    assert _strict(path) == {"version": admission.VERSION, "choice": None, "history": original["history"]}
    assert admission.load(path, signature=SIGNATURE, files=FILES) == (None, "no decision recorded")


def test_rewrite_filters_bad_history_and_preserves_genuine_retirement(tmp_path):
    path = tmp_path / "conductor.json"
    _save(path)
    _save(path)
    current = _strict(path)
    first, = current["history"]
    _write(path, current | {"history": [first, first | {"winner_us_per_token": float("nan")},
                                       first | {"measured_at": []}, "broken", {"choice": "managed"}]})
    admission.retire(path, "token parity regressed")
    before, after = _strict(path)["history"]
    assert before == first
    assert after["reason"] == "token parity regressed" and after["winner_us_per_token"] == 80
    _save(path)
    assert _strict(path)["history"] == [before, after]


def test_current_receipt_remains_valid_despite_bad_history(tmp_path, run):
    path = tmp_path / "conductor.json"
    _save(path)
    _write(path, _strict(path) | {"history": {"garbage": 10}})
    decision, probed = run(path)
    assert decision["choice"] == "door" and probed == COMMANDS[:1]
