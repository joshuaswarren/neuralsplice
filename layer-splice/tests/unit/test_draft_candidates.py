"""Exercise candidate selection through the server supervisor and its persisted decisions."""

from argparse import Namespace
from unittest.mock import Mock

import pytest
from test_auto_router import _mk_gguf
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
    launch.managed.side_effect = lambda spec, path, _k: (spec, path)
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


def test_a_recorded_dspark_depth_replays_until_another_is_pinned(tmp_path, monkeypatch):
    path = str(tmp_path / "dspark.gguf")
    _mk_gguf(path, arch="dflash", n_layers=5, extra=[("dflash.block_size", 4, 5)])
    launch = _launch(monkeypatch, {("draft-dspark", path): None})
    launch.managed.side_effect = lambda _spec, _path, k: k
    launch.probe_managed.side_effect = {2: _profile(80), 4: _profile(70), 5: _profile(75)}.get
    decision = splice_cli.admit(launch, [NATIVE])
    assert decision["managed"] == {"spec": "draft-dspark", "path": path, "k": 4}
    record = tmp_path / "record.json"
    admission.save(record, decision, signature="device", state={"power": "high", "thermal": "nominal"}, files={})
    saved, _ = admission.load(record, signature="device", files={})
    replayed, reason = splice_cli.replay(launch, saved, [NATIVE])
    assert not reason and replayed is not None and replayed["managed"] == decision["managed"]
    launch.args.spec_k = 3
    assert splice_cli.replay(launch, saved, [NATIVE]) == (None, "its managed arm is no longer offered")


@pytest.mark.parametrize("unmeasured", [None, _profile(70, ids=None)])
def test_failed_probe_does_not_pin_an_incomplete_winner(monkeypatch, unmeasured):
    launch = _launch(monkeypatch, {("draft-eagle3", "e.gguf"): unmeasured, ("draft-dflash2", "d.gguf"): FAST})
    decision = splice_cli.admit(launch, [NATIVE])
    assert decision["managed"]["path"] == "d.gguf"
    assert not decision["complete"]
