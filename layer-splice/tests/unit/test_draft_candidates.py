"""Exercise candidate selection through the server supervisor and its persisted decisions."""

from argparse import Namespace
from unittest.mock import Mock

import pytest
from test_managed_auto_arm import BASE, FAST, IDS, NATIVE, _profile

from layersplice import admission, splice_cli


def _candidates(monkeypatch, pairs, **flags):
    monkeypatch.delenv("LS_DFLASH2_DRAFT", raising=False)
    args = Namespace(draft_candidate=pairs, draft="", alt_target="", draft_spec="", draft_model="")
    vars(args).update(flags)
    return splice_cli.collect_draft_candidates(args, [], "inkling2loop")


def test_hub_blob_keeps_snapshot_filename(tmp_path, monkeypatch):
    blob = tmp_path / "blob"
    blob.write_bytes(b"GGUF")
    link = tmp_path / "draft.gguf"
    link.symlink_to(blob)
    pair = ("draft-eagle3", str(link))
    assert _candidates(monkeypatch, [pair, pair]) == [pair]
    assert not _candidates(monkeypatch, [pair], draft_spec="draft-mtp")
    assert not _candidates(monkeypatch, [pair], draft_model="manual.gguf")


@pytest.mark.parametrize("spec, path", [
    ("invalid", "d.gguf"), ("draft-eagle3", "file.txt"), ("draft-dflash2", "missing.gguf"),
])
def test_invalid_candidate_never_reaches_server(tmp_path, monkeypatch, spec, path):
    (tmp_path / "d.gguf").touch()
    (tmp_path / "file.txt").touch()
    with pytest.raises(ValueError, match="candidate"):
        _candidates(monkeypatch, [(spec, str(tmp_path / path))])


def _launch(monkeypatch, profiles):
    launch = Mock(core="core", args=Namespace(ready_wait=10), draft_candidates=list(profiles))

    def managed(spec, path, conductor=False):
        if not conductor:
            return spec, path
        key = spec, path, "conductor"
        return key if key in profiles else None

    launch.managed.side_effect = managed
    launch.probe_managed.side_effect = profiles.get
    launch.probe_door.return_value = BASE
    monkeypatch.setattr(splice_cli, "probe_native", lambda *_: BASE)
    return launch


def test_fastest_verified_wins_and_replays_only_while_offered(tmp_path, monkeypatch):
    winner = ("draft-eagle3", "e.gguf")
    profiles = {("draft-dflash2", "a.gguf"): FAST, winner: _profile(70),
                ("draft-dflash2", "b.gguf"): _profile(50, ids=[*IDS[:-1], 7]),
                ("draft-eagle3", "c.gguf"): {**_profile(55), "holdout_us": BASE["holdout_us"]}}
    launch = _launch(monkeypatch, profiles)
    decision = splice_cli.admit(launch, [NATIVE])
    assert decision["choice"] == "managed" and decision["complete"]
    assert decision["managed"] == {"spec": "draft-eagle3", "path": "e.gguf"}
    path = tmp_path / "record.json"
    admission.save(path, decision, signature="device", state={"power": "high", "thermal": "nominal"}, files={})
    saved, reason = admission.load(path, signature="device", files={})
    assert not reason
    replayed, reason = splice_cli.replay(launch, saved, [NATIVE])
    assert not reason and replayed is not None and replayed["managed"] == decision["managed"]
    launch.draft_candidates.remove(winner)
    assert splice_cli.replay(launch, saved, [NATIVE]) == (None, "its managed arm is no longer offered")


def test_conductor_replays_only_with_the_admitted_drafter(tmp_path, monkeypatch):
    pair = ("draft-dflash2", "d.gguf")
    profiles = {pair: FAST}
    launch = _launch(monkeypatch, profiles)
    profiles[(*pair, "conductor")] = _profile(68)
    decision = splice_cli.admit(launch, [NATIVE])
    assert decision["managed"] == {"spec": pair[0], "path": pair[1], "conductor": True}
    path = tmp_path / "record.json"
    admission.save(path, decision, signature="device", state=admission.run_state(""), files={})
    saved, reason = admission.load(path, signature="device", files={})
    assert not reason
    replayed, reason = splice_cli.replay(launch, saved, [NATIVE])
    assert not reason and replayed["winner"]["us_per_token"] == 68
    profiles[pair] = _profile(65)
    assert splice_cli.replay(launch, saved, [NATIVE]) == (None, "Conductor lost its margin over native or Reflex")
    del profiles[(*pair, "conductor")]
    assert splice_cli.replay(launch, saved, [NATIVE]) == (None, "its managed arm is no longer offered")


def test_failed_probe_does_not_pin_an_incomplete_winner(monkeypatch):
    launch = _launch(monkeypatch, {("draft-eagle3", "e.gguf"): None, ("draft-dflash2", "d.gguf"): FAST})
    decision = splice_cli.admit(launch, [NATIVE])
    assert decision["managed"]["path"] == "d.gguf"
    assert not decision["complete"]
