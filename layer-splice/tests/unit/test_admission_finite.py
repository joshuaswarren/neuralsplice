"""The Conductor's replay validator must refuse non-finite numbers: a recorded
winner.us_per_token of Infinity can never look regressed (x > inf is never
true), so the stale decision would replay forever. json.loads accepts the
Infinity literal, so a record file really can carry it. Host-only; nothing
runs."""

import json
import math

import pytest

from layersplice import admission

IDS = [100, 101, 102]


def _profile(us, *, samples=None):
    if samples is None:
        samples = [{"tokens": 4, "text": "same", "elapsed_us": us * 4}]
    return {"us_per_token": us, "ids": IDS, "holdout_us": us * 8, "samples": samples}


def _record(**winner):
    return {
        "version": admission.VERSION,
        "choice": "native",
        "native": _profile(100.0),
        "winner": _profile(80.0, **{}) | winner,
        "native_cmd": ["ls-worker", "m.gguf"],
        "measured_at": "2026-12-25T00:00:00+00:00",
        "hardware_signature": "hw-a",
        "identity": {"m.gguf": [100, 42]},
    }


def test_json_round_trip_carries_infinity_into_the_record(tmp_path):
    """The file really can hold it: Python's json accepts the Infinity literal."""
    path = tmp_path / "conductor-x.json"
    data = _record(us_per_token=math.inf)
    path.write_text(json.dumps(data))
    assert "Infinity" in path.read_text()
    assert admission.load(path, signature="hw-a",
                          files={"m.gguf": [100, 42]}) == (None, "unreadable record")


def test_non_finite_speeds_fail_profile_validation():
    for bad in (math.inf, -math.inf, math.nan):
        assert not admission._profile_ok(_profile(bad))
        assert not admission._profile_ok(_profile(80.0) | {"holdout_us": bad})
        bad_samples = [{"tokens": 4, "text": "same", "elapsed_us": bad}]
        assert not admission._profile_ok(_profile(80.0, samples=bad_samples))


def test_finite_numbers_still_pass():
    assert admission._profile_ok(_profile(80.0))
    assert admission._profile_ok(_profile(0.0) | {"us_per_token": 0.5})


def test_an_inf_recorded_winner_could_never_regress():
    """The path the guard closes: inf * 1.1 is inf, and x > inf is never true."""
    winner = _profile(math.inf)
    measured = _profile(1e12)  # any finite replay, however slow
    assert not measured["us_per_token"] > winner["us_per_token"] * (1 + admission.REGRESSION_TOLERANCE)
    assert not admission._profile_ok(winner)  # now refused before it can persist
