"""The Neural Conductor keeps `splice serve`'s measured launch decision per machine
and model. A restart measures only the recorded native reference and the
recorded arm, and replays the arm while both are token-identical to the record,
the arm clears the speed margin over native and is not slower than recorded; anything else
rolls the decision back and every arm is measured again."""
import json
import shlex
import socket
import sys
from types import SimpleNamespace

import pytest
from test_auto_router import _mk_gguf

from layersplice import admission, splice_cli

TOKENS = [("tokenizer.ggml.tokens", 9, (b"a", b"b", b"c"))]
IDS = list(range(100, 228))


def _profile(us, ids=IDS, text="same"):
    samples = [{"tokens": 32, "text": text, "elapsed_us": us * 32}]
    return {"us_per_token": us, "ids": ids, "holdout_us": us * 128, "samples": samples}


@pytest.fixture
def conductor(tmp_path, monkeypatch):
    """serve() with every process boundary recorded and persistence on."""
    model = tmp_path / "model.gguf"
    _mk_gguf(model, arch="qwen4exp", n_layers=40, vocab=3, extra=TOKENS)
    for key in ("SPLICE_CORE_BIN", "LS_LLAMACPP_BIN", "LS_LLAMA_SERVER_BIN"):
        monkeypatch.setenv(key, sys.executable)
    monkeypatch.delenv("LS_DFLASH2_DRAFT", raising=False)
    # Free RAM picks the KV type, and with it the record. Two runs must not see it change.
    monkeypatch.setenv("LS_ROOT_MAX_BYTES", str(8 << 30))
    monkeypatch.delenv("SPLICE_NO_PERSIST", raising=False)
    state = tmp_path / "state"
    monkeypatch.setenv("SPLICE_STATE_DIR", str(state))
    host = {"signature": "hw-a"}

    def probe_host(path):
        state.mkdir(exist_ok=True)
        with open(path, "w") as out:
            json.dump({"version": 1, "power": "performance", "thermal": "nominal",
                       "hardware_signature": host["signature"]}, out)
        return "measured"

    # The real probe runs every engine installed on this host. None of these tests depends on the answer.
    monkeypatch.setattr(splice_cli.auto_router, "probe_engines", lambda: {
        "llamacpp": {"spawnable": True, "kind": "bin", "verify": True, "kv_precisions": ("fp16", "int8")}})
    monkeypatch.setattr(splice_cli, "_probe_host_profile", probe_host)
    monkeypatch.setattr(splice_cli.gpu_budget, "probe_vram_bytes", lambda: None)
    monkeypatch.setattr(splice_cli, "_doors_reading", lambda _path: [])
    monkeypatch.setattr(splice_cli, "live_signature", lambda: host["signature"])
    world = {"native": _profile(100), "door": _profile(80)}
    calls = {}

    def fastest_native(_core, commands, _timeout, failed=None):
        calls["full"] += 1
        return world["native"] and (world["native"], commands[0])

    def probe_native(_core, cmd, _timeout):
        calls["native_probes"].append(cmd)
        return world["native"]

    def run_plan(_args, _p, _r, _plan, door_cmd, _env, _tok_port, _tok_bin, _tok_kind, probe=0):
        if probe:
            calls["door_probes"] += 1
            return world["door"]
        calls["served"].append(door_cmd)
        return 0

    monkeypatch.setattr(splice_cli, "fastest_native", fastest_native)
    monkeypatch.setattr(splice_cli, "probe_native", probe_native)
    monkeypatch.setattr(splice_cli, "run_plan", run_plan)
    monkeypatch.setattr(splice_cli, "exec_native", lambda cmd, _port: calls["native"].append(cmd) or 0)

    def run(*extra, cmd="serve"):
        calls.update(full=0, native_probes=[], door_probes=0, served=[], native=[])
        if cmd == "tune":
            argv = ["tune", "--model", str(model)]
        else:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            argv = ["serve", "--model", str(model), "--port", str(port), *extra]
        return splice_cli.main(argv), dict(calls)

    def record():
        (path,) = state.glob("conductor-*.json")
        return json.loads(path.read_text())

    return run, world, host, record, model


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_the_first_start_measures_every_arm_and_the_next_replays_only_native_and_the_winner(conductor):
    run, _, _, record, _ = conductor
    assert splice_cli.main(["tune"]) == 0  # a profiled host: its run state is kept beside the decision
    rc, first = run()
    assert rc == 0 and first["full"] == 1 and first["door_probes"] == 1
    kept = record()
    assert kept["choice"] == "door" and kept["hardware_signature"] == "hw-a" and kept["native"]["ids"] == IDS
    assert (kept["power"], kept["thermal"]) == ("performance", "nominal")

    rc, second = run()
    assert rc == 0 and second["full"] == 0 and second["door_probes"] == 1
    assert second["native_probes"] == [kept["native_cmd"]]
    (door,) = second["served"]
    # The door still hands back to native when it falls behind native as measured now.
    assert _flag(door, "--native-us-per-token") == "100"
    assert record()["measured_at"] == kept["measured_at"]


@pytest.mark.parametrize("context", [(), ("--n-ctx", "245760"), ("--n-ctx", "262144")])
def test_recurrent_iq4_starts_on_the_same_plain_reference_without_a_timing_race(
        conductor, monkeypatch, context):
    run, world, _, record, model = conductor
    _mk_gguf(model, arch="qwen4exp", n_layers=48, vocab=3, extra=[
        *TOKENS, ("general.file_type", 4, 30), ("qwen4exp.context_length", 4, 262144)])
    # Exercise both layer planners, not just the admission result. The
    # automatic context requires full offload; explicit windows can spill.
    with model.open("r+b") as f:
        f.truncate(18 << 30)
    budget = splice_cli.gpu_budget
    p = splice_cli.auto_router.profile_model(str(model))
    available = 24 << 30
    if context:
        available = budget.gpu_bytes_for(p, 42, int(context[-1]), "q8_0", "q8_0") + budget.HEADROOM_BYTES
    monkeypatch.setattr(budget, "probe_vram_bytes", lambda: available)
    monkeypatch.setattr(budget, "probe_free_vram_bytes", lambda: available)

    # A short cold holdout can look perfect and still miss on turn two.
    # Even a saved winning door must not change the default serving path.
    assert run(*context, "--retune")[0] == 0 and record()["choice"] == "door"
    for extra, native, door in [
        ((), _profile(17299), _profile(17156)),
        ((), _profile(17299), _profile(12000)),
        (("--no-persist-state",), None, _profile(12000)),
    ]:
        world.update(native=native, door=door)
        rc, calls = run(*context, *extra)
        assert rc == 0 and not calls["served"]
        assert not calls["native_probes"] and calls["full"] == calls["door_probes"] == 0
        cmd, = calls["native"]
        assert cmd == record()["native_cmd"]
        assert _flag(cmd, "--n-gpu-layers") == ("42" if context else "99")
        assert _flag(cmd, "--ctx-size") == (context[-1] if context else "262144")
        assert _flag(cmd, "--cache-type-k") == _flag(cmd, "--cache-type-v") == "q8_0"
        assert _flag(cmd, "--flash-attn") == "on" and "--spec-type" not in cmd

    rc, forced = run(*context, "--splice-only")
    assert rc == 0 and forced["served"] and not forced["native"]
    worker = shlex.split(_flag(forced["served"][0], "--worker-cmd"))
    for flag in ("--n-gpu-layers", "--cache-type-k", "--cache-type-v"):
        assert _flag(worker, flag) == _flag(cmd, flag)
    assert _flag(worker, "--n-ctx") == _flag(cmd, "--ctx-size")


def test_long_recurrent_chat_keeps_the_pinned_reference_ahead_of_path(conductor, monkeypatch, tmp_path):
    run, _, _, _, _ = conductor
    other = tmp_path / "llama-server"
    other.touch(mode=0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    rc, calls = run("--n-ctx", "262144")
    assert rc == 0 and not calls["full"] and not calls["served"]
    assert calls["native"][0][0] == sys.executable


def test_3090_near_tie_keeps_direct_across_starts(conductor):
    run, world, _, record, _ = conductor
    world.update(native=_profile(17299), door=_profile(17156))

    rc, first = run()
    assert rc == 0 and len(first["native"]) == 1 and not first["served"]
    assert first["full"] == first["door_probes"] == 1
    assert record()["choice"] == "native"

    rc, replay = run()
    assert rc == 0 and len(replay["native"]) == 1
    assert replay["full"] == replay["door_probes"] == 0
    # Reversing the timing noise on an explicit retune still selects direct.
    world.update(native=_profile(17156), door=_profile(17299))
    assert len(run("--retune")[1]["native"]) == 1
    assert record()["choice"] == "native"


@pytest.mark.parametrize(("door_us", "choice"), [(95, "door"), (96, "native")])
def test_door_requires_at_least_five_percent_lower_decode_latency(conductor, door_us, choice):
    run, world, _, record, _ = conductor
    world["door"] = _profile(door_us)

    assert run()[0] == 0
    assert record()["choice"] == choice
    rc, again = run()
    assert rc == 0 and again["full"] == 0 and again["door_probes"] == int(choice == "door")


@pytest.mark.parametrize(("native_us", "managed_us", "choice"), [
    (100, 95, "managed"),
    (100, 96, "native"),
    (17299, 17156, "native"),
])
def test_in_worker_managed_arm_must_clear_the_same_admission_margin(monkeypatch, native_us, managed_us, choice):
    native = _profile(native_us)
    measured = _profile(managed_us)
    cmd = ["llama-server"]
    spec, path = "draft-dflash2", "fixture.gguf"
    calls = []

    def probe_managed(arm):
        assert arm == (spec, path, 0)
        calls.append("managed")
        return measured

    def probe_door():
        calls.append("door")
        return _profile(native_us + 1)

    launch = SimpleNamespace(core="unused", args=SimpleNamespace(ready_wait=1),
                             draft_candidates=[(spec, path)], managed=lambda *pair: pair,
                             probe_managed=probe_managed, probe_door=probe_door)
    monkeypatch.setattr(splice_cli, "fastest_native", lambda *_: (native, cmd))
    decision = splice_cli.admit(launch, [cmd])
    assert decision["choice"] == choice and decision["complete"]
    if choice == "managed":
        assert calls == ["managed"] and decision["winner"] is measured
        assert decision["managed"] == {"spec": spec, "path": path}
    else:
        assert calls == ["managed", "door"] and decision["winner"] is native
        assert "managed" not in decision


def test_a_recorded_door_falls_back_when_its_lead_becomes_noise(conductor):
    run, world, _, record, _ = conductor
    world.update(native=_profile(17299), door=_profile(16000))
    assert run()[0] == 0 and record()["choice"] == "door"

    world["door"] = _profile(17156)
    rc, fallback = run()
    assert rc == 0 and fallback["full"] == 1 and len(fallback["native"]) == 1
    assert not fallback["served"] and record()["choice"] == "native"


def test_a_replay_that_changes_one_token_is_rolled_back_and_every_arm_is_measured(conductor):
    run, world, _, record, _ = conductor
    run()
    world["door"] = _profile(70, ids=[*IDS[:-1], 7])
    rc, calls = run()
    # The lossy replay never serves: the fresh measurement rejects the same door and native serves.
    assert rc == 0 and calls["full"] == 1 and calls["served"] == [] and len(calls["native"]) == 1
    kept = record()
    assert kept["choice"] == "native"
    (rolled_back,) = kept["history"]
    assert rolled_back["choice"] == "door" and rolled_back["winner_us_per_token"] == 80
    assert rolled_back["reason"] == "it lost 100% token parity with the recorded native reference"


def test_a_door_that_no_longer_beats_native_measured_now_is_rolled_back(conductor):
    run, world, _, record, _ = conductor
    run()  # recorded on battery: native 100, door 80
    world["native"] = _profile(50)  # on mains native is twice as fast; the door is not
    rc, calls = run()
    assert rc == 0 and calls["full"] == 1 and calls["served"] == [] and len(calls["native"]) == 1
    assert "no longer clears the 5% decode margin" in record()["history"][0]["reason"]


def test_a_replay_slower_than_its_record_is_a_regression_and_is_rolled_back(conductor):
    run, world, _, record, _ = conductor
    run()
    world["door"] = _profile(90)  # still beats native, but 12.5% slower than the recorded 80
    rc, calls = run()
    assert rc == 0 and calls["full"] == 1
    assert record()["history"][0]["reason"] == "it regressed: 90 us/token against 80 recorded"
    world["door"] = _profile(87)  # within 10% of the new record: replayed
    rc, calls = run()
    assert rc == 0 and calls["full"] == 0 and len(calls["served"]) == 1


def test_new_hardware_or_a_changed_binary_measures_again_without_splice_tune(conductor):
    run, _, host, record, model = conductor
    run()
    host["signature"] = "hw-b"  # a GPU added; nobody ran `splice tune`
    rc, calls = run()
    assert rc == 0 and calls["full"] == 1 and record()["hardware_signature"] == "hw-b"
    model.write_bytes(model.read_bytes() + b"\0")
    rc, calls = run()
    assert rc == 0 and calls["full"] == 1


def test_unreadable_hardware_never_replays_and_never_records(conductor, tmp_path):
    run, _, host, _, _ = conductor
    host["signature"] = ""
    assert run()[1]["full"] == 1
    assert not list((tmp_path / "state").glob("conductor-*.json"))
    assert run()[1]["full"] == 1


def test_a_recorded_native_choice_replays_only_that_native_server(conductor):
    run, world, _, record, _ = conductor
    world["door"] = _profile(130)
    run()
    assert record()["choice"] == "native"
    rc, calls = run()
    assert rc == 0 and calls["full"] == 0 and calls["door_probes"] == 0
    assert calls["native_probes"] == calls["native"] == [record()["native_cmd"]]
    world["native"] = _profile(100, text="other")  # the engine now answers differently
    rc, calls = run()
    assert calls["full"] == 1


def test_a_door_probe_that_fails_once_is_served_around_but_never_recorded(conductor, tmp_path):
    run, world, _, record, _ = conductor
    world["door"] = 1  # the probe exited before measuring
    rc, calls = run()
    assert rc == 0 and calls["native"] and not list((tmp_path / "state").glob("conductor-*.json"))
    world["door"] = _profile(80)
    rc, calls = run()
    assert calls["full"] == 1 and record()["choice"] == "door"


@pytest.mark.parametrize("arm", ["native", "door"])
def test_missing_holdout_does_not_pin_a_timing_only_decision(conductor, tmp_path, arm):
    run, world, _, record, _ = conductor
    measured = world[arm]
    world[arm] = {k: v for k, v in measured.items() if k != "holdout_us"} | {"ids": None}

    rc, first = run()
    assert rc == 0 and first["full"] == first["door_probes"] == 1
    assert first["native"] and not first["served"]
    assert not list((tmp_path / "state").glob("conductor-*.json"))

    world[arm] = measured
    rc, second = run()
    assert rc == 0 and second["full"] == second["door_probes"] == 1
    assert second["served"] and record()["choice"] == "door"
    assert run()[1]["full"] == 0


def test_a_complete_token_mismatch_can_still_record_native(conductor):
    run, world, _, record, _ = conductor
    world["door"] = _profile(80, ids=[*IDS[:-1], 7])
    rc, first = run()
    assert rc == 0 and first["native"] and record()["choice"] == "native"
    world["door"] = _profile(80)
    assert run()[1]["door_probes"] == 0  # a measured mismatch is not a failed probe


def test_old_native_decisions_cannot_pin_a_faster_door(conductor, tmp_path):
    run, world, _, record, _ = conductor
    world["door"] = _profile(130)
    assert run()[0] == 0
    (path,) = (tmp_path / "state").glob("conductor-*.json")
    path.write_text(json.dumps(record() | {"version": 2}))
    world["door"] = _profile(80)

    rc, calls = run()
    assert rc == 0 and calls["full"] == calls["door_probes"] == 1
    assert calls["served"] and record()["choice"] == "door"


def test_an_unwritable_state_dir_costs_the_record_not_the_serve(conductor, monkeypatch):
    run, *_ = conductor
    monkeypatch.setattr(admission, "_write", lambda *_: (_ for _ in ()).throw(OSError(30, "Read-only file system")))
    rc, calls = run()
    assert rc == 0 and len(calls["served"]) == 1


@pytest.mark.parametrize("damage", [
    {"measured_at": None}, {"identity": "x"}, {"history": 5},
    {"native": {**_profile(100), "samples": [1]}},
    {"winner": {k: v for k, v in _profile(80).items() if k != "holdout_us"}},
])
def test_a_wrongly_typed_record_is_measured_again_not_a_crash(conductor, tmp_path, damage):
    run, *_ = conductor
    run()
    (path,) = (tmp_path / "state").glob("conductor-*.json")
    path.write_text(json.dumps({**json.loads(path.read_text()), **damage}))
    rc, calls = run()
    assert rc == 0 and calls["full"] == (0 if damage == {"history": 5} else 1)


def test_retune_and_a_corrupt_record_both_measure_every_arm(conductor, tmp_path):
    run, *_ = conductor
    run()
    assert run("--retune")[1]["full"] == 1
    (path,) = (tmp_path / "state").glob("conductor-*.json")
    path.write_text("{not json")
    assert run()[1]["full"] == 1


def test_tune_with_a_model_records_the_decision_splice_up_replays(conductor, capsys):
    run, _, _, record, _ = conductor
    rc, calls = run(cmd="tune")
    assert rc == 0 and calls["full"] == 1 and calls["served"] == [] and calls["native"] == []
    assert record()["choice"] == "door"
    said = capsys.readouterr().out
    assert "door arm" in said and "1.25x native, token-identical" in said
    rc, calls = run(cmd="tune")  # tune always measures: it is how a decision is refreshed by hand
    assert calls["full"] == 1
    # `splice up MODEL` serves with the online controller: it replays what tune recorded.
    rc, calls = run("--metacontroller", "online")
    assert rc == 0 and calls["full"] == 0 and len(calls["served"]) == 1


def test_tune_names_decisions_measured_on_other_hardware(conductor, capsys):
    run, _, host, _, _ = conductor
    run()
    host["signature"] = "hw-b"
    assert splice_cli.main(["tune"]) == 0
    assert "1 recorded launch decision measured on other hardware" in capsys.readouterr().out


def test_no_record_is_written_when_persistence_is_off(conductor, monkeypatch, tmp_path):
    run, *_ = conductor
    monkeypatch.setenv("SPLICE_NO_PERSIST", "1")
    assert run()[0] == 0
    assert not list((tmp_path / "state").glob("conductor-*.json"))
    assert run()[1]["full"] == 1


def test_history_is_bounded_and_a_retired_decision_replays_nothing(tmp_path):
    path = tmp_path / "conductor-x.json"
    decision = {"choice": "door", "native_cmd": ["n"], "native": _profile(100), "winner": _profile(80)}
    for _ in range(admission.HISTORY + 3):
        admission.save(path, decision, signature="s", state={"power": "", "thermal": ""}, files={})
    assert len(json.loads(path.read_text())["history"]) == admission.HISTORY
    admission.retire(path, "why")
    assert admission.load(path, signature="s", files={}) == (None, "no decision recorded")
    assert [p.name for p in tmp_path.iterdir()] == ["conductor-x.json"]  # no temporary file left behind
