"""Host-only checks for freshly measured Conductor profiles."""
import argparse
import json
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from layersplice import splice_cli

IDS = list(range(128))


def timing(us):
    return {
        "us_per_token": us,
        "samples": [{"tokens": 16, "elapsed_us": us * 16, "text": "same"}],
    }


@pytest.mark.parametrize("invalid", [
    None,
    [],
    {"samples": timing(100)["samples"]},
    timing(100) | {"samples": []},
    timing(100) | {"samples": [{"tokens": 16, "text": "same"}]},
    timing(100) | {"samples": [{"tokens": True, "text": "same", "elapsed_us": 1600}]},
    timing(100) | {"samples": [{"tokens": 0, "text": "same", "elapsed_us": 1600}]},
    timing(100) | {"samples": [{"tokens": 16, "text": None, "elapsed_us": 1600}]},
    timing(100) | {"samples": [{"tokens": 16, "text": "same", "elapsed_us": math.nan}]},
    timing(100) | {"samples": [{"tokens": 16, "text": "same", "elapsed_us": 0}]},
    *(timing(100) | {"us_per_token": us} for us in (
        True, "100", 0, -1, math.nan, math.inf, -math.inf, 10**400,
    )),
])
def test_malformed_profile_fails_before_requesting_the_holdout(monkeypatch, invalid):
    monkeypatch.setattr(splice_cli.subprocess, "check_output", Mock(return_value=json.dumps(invalid)))
    parity = Mock()
    monkeypatch.setattr(splice_cli, "parity_ids", parity)

    with pytest.raises(ValueError, match="invalid profile-http timing receipt"):
        splice_cli.profile_http("core", 8000, 10, "probe")
    parity.assert_not_called()


@pytest.mark.parametrize("invalid", [
    *({"us_per_token": us} for us in (0, -1, math.nan, -math.inf, 10**400)),
    *({"holdout_us": us} for us in (None, -1, math.nan, 10**400)),
    {"samples": []},
])
def test_matching_tokens_do_not_justify_invalid_speed_measurements(invalid):
    native = timing(100) | {"ids": IDS, "holdout_us": 12800}
    candidate = timing(80) | {"ids": IDS, "holdout_us": 10240}
    assert splice_cli.splice_wins(native, candidate)
    assert not splice_cli.splice_wins(native, candidate | invalid)
    assert not splice_cli.splice_wins(native | invalid, candidate)


def test_plain_native_timing_still_works_without_token_ids(monkeypatch):
    monkeypatch.setattr(splice_cli.subprocess, "check_output", Mock(return_value=json.dumps(timing(100))))
    monkeypatch.setattr(splice_cli, "parity_ids", Mock(side_effect=ValueError("no token IDs")))

    measured = splice_cli.profile_http("core", 8000, 10, "native", native=True)
    assert measured == timing(100) | {"ids": None}
    assert not splice_cli.splice_wins(measured, timing(80) | {"ids": IDS, "holdout_us": 10240})


@pytest.mark.parametrize(("plain_ids", "spec_ids", "spec_wins", "incomplete"), [
    (IDS, IDS, True, False),
    (IDS, [*IDS[:-1], 500], False, False),
    (None, IDS, False, True),
    (IDS, None, False, True),
])
def test_native_spec_requires_two_holdouts_to_finish_its_comparison(
    monkeypatch, plain_ids, spec_ids, spec_wins, incomplete
):
    plain = ["server"]
    spec = [*plain, "--spec-type", "ngram-simple"]
    base = timing(100) | {"ids": plain_ids, "holdout_us": 12800}
    alternative = timing(80) | {"ids": spec_ids, "holdout_us": 10240}
    monkeypatch.setattr(splice_cli, "probe_native", Mock(side_effect=[base, alternative]))

    failed = []
    _, chosen = splice_cli.fastest_native("core", [plain, spec], 10, failed)
    assert chosen == (spec if spec_wins else plain)
    assert failed == ([spec] if incomplete else [])


def test_invalid_fresh_probe_does_not_win_or_pin_a_decision(tmp_path, monkeypatch):
    args = argparse.Namespace(ready_wait=10, mc_state="", host_profile="")
    launch = splice_cli.Launch("core", args, None, SimpleNamespace(mode="door"),
                               {"session": "test-profile-receipt", "stages": []},
                               ["core", "serve", "--listen", "127.0.0.1:8080"], {}, (0, "", ""), [])
    commands = [["bad-native"], ["good-native"]]
    children = Mock()
    children.spawn.return_value.poll.return_value = None
    monkeypatch.setattr(splice_cli, "Children", Mock(return_value=children))
    monkeypatch.setattr(splice_cli, "http_ok", Mock(return_value=True))
    monkeypatch.setattr(splice_cli, "probe_port", Mock(return_value=8000))
    monkeypatch.setattr(splice_cli, "_run_log_dir", Mock(return_value=str(tmp_path)))
    monkeypatch.setattr(splice_cli.time, "sleep", Mock())
    monkeypatch.setattr(splice_cli, "live_signature", Mock(return_value="hw-a"))
    replies = Mock(side_effect=[
        json.dumps(timing(120) | {"us_per_token": math.nan}),
        json.dumps(timing(100)),
        json.dumps(timing(80) | {"us_per_token": 0}),
        json.dumps(timing(120)),
        json.dumps(timing(100)),
        json.dumps(timing(80)),
    ])
    monkeypatch.setattr(splice_cli.subprocess, "check_output", replies)
    parity = Mock(side_effect=[(IDS, 12800), (IDS, 15360), (IDS, 12800), (IDS, 10240)])
    monkeypatch.setattr(splice_cli, "parity_ids", parity)
    record = tmp_path / "conductor.json"

    decision = splice_cli.conduct(launch, commands, record, {})
    assert decision["choice"] == "native" and decision["native_cmd"] == commands[1]
    assert not decision["complete"] and not record.exists()
    assert children.stop_all.call_count == 3

    decision = splice_cli.conduct(launch, commands, record, {})
    assert decision["choice"] == "door" and decision["native_cmd"] == commands[1]
    assert decision["complete"] and json.loads(record.read_text())["winner"]["us_per_token"] == 80
    assert children.stop_all.call_count == replies.call_count == 6
    assert parity.call_count == 4
