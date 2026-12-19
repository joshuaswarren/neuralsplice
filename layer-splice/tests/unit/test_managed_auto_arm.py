"""`splice-door serve MODEL` on a qwen4exp target with a DFlash2 drafter on disk:
managed decode (the drafter in the target worker, one MANAGED record per round)
is measured against the fastest native llama-server arm and serves only when it
is token-identical and faster. Otherwise nothing about the door changes."""
import socket
import sys

import pytest
from test_auto_router import _mk_gguf

from layersplice import splice_cli

TOKENS = [("tokenizer.ggml.tokens", 9, (b"a", b"b", b"c"))]
NATIVE = ["llama-server", "--model", "t.gguf"]
IDS = list(range(100, 228))


def _profile(us, ids=IDS):
    samples = [{"tokens": 32, "text": "same", "elapsed_us": us * 32}]
    return {"us_per_token": us, "ids": ids, "holdout_us": us * 128, "samples": samples}


BASE, FAST, SLOW = _profile(100), _profile(80), _profile(120)


@pytest.fixture
def served(tmp_path, monkeypatch):
    """Run serve() with the process boundary recorded: which door runs, which native execs."""
    model = tmp_path / "qwen4exp.gguf"
    _mk_gguf(model, arch="qwen4exp", n_layers=40, vocab=3, extra=TOKENS)
    drafter = tmp_path / "dflash2-Q8_0.gguf"
    drafter.write_bytes(b"GGUF")
    for key in ("SPLICE_CORE_BIN", "LS_LLAMACPP_BIN", "LS_LLAMA_SERVER_BIN"):
        monkeypatch.setenv(key, sys.executable)
    monkeypatch.delenv("LS_DFLASH2_DRAFT", raising=False)
    calls = {"probes": [], "served": [], "native": []}

    monkeypatch.delenv("LS_CONDUCTOR", raising=False)

    def run(native=BASE, managed=FAST, online=SLOW, conductor=SLOW):
        monkeypatch.setattr(splice_cli, "fastest_native", lambda *_: native and (native, NATIVE))

        def run_plan(_args, _p, _r, plan, door_cmd, _env, _tok_port, _tok_bin, _tok_kind, probe=0):
            argv = plan["stages"][0]["argv"]
            kind = "managed" if "--managed-decode" in door_cmd else "online"
            if kind == "managed" and plan["stages"][0]["env"]["LS_CONDUCTOR"] == "1":
                assert _env["LS_CONDUCTOR"] == "1"
                kind = "conductor"
            if probe:
                calls["probes"].append(kind)
                return {"managed": managed, "conductor": conductor, "online": online}[kind]
            calls["served"].append((kind, door_cmd, argv))
            return 0

        monkeypatch.setattr(splice_cli, "run_plan", run_plan)
        monkeypatch.setattr(splice_cli, "exec_native", lambda cmd, _port: calls["native"].append(cmd) or 0)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        assert splice_cli.main(["serve", "--model", str(model), "--port", str(port)]) == 0
        return calls

    return run, str(drafter)


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_a_faster_token_identical_managed_arm_serves(served):
    serve, drafter = served
    calls = serve()
    assert calls["probes"] == ["managed", "conductor"]
    ((kind, door, argv),) = calls["served"]
    assert kind == "managed" and calls["native"] == []
    assert (_flag(argv, "--draft-spec"), _flag(argv, "--draft-model")) == ("draft-dflash2", drafter)
    assert _flag(door, "--metacontroller") == "off"
    # The respawned worker keeps its drafter, and the door still hands off to native when it falls behind.
    assert f"--draft-model {drafter}" in _flag(door, "--worker-cmd")
    assert _flag(door, "--native-us-per-token") == "100"


def test_a_managed_arm_that_changes_a_token_never_serves(served):
    calls = served[0](managed=_profile(50, ids=[*IDS[:-1], 7]))
    assert calls["probes"] == ["managed", "conductor", "online"]
    assert calls["served"] == [] and calls["native"] == [NATIVE]


def test_a_slower_managed_arm_leaves_the_existing_choice(served):
    calls = served[0](managed=_profile(110), online=_profile(90))
    assert calls["probes"] == ["managed", "conductor", "online"]
    ((kind, door, argv),) = calls["served"]
    assert kind == "online" and "--draft-spec" not in argv
    assert _flag(door, "--metacontroller") == "on"


def test_conductor_must_beat_native_and_reflex_with_identical_ids(served):
    calls = served[0](conductor=_profile(70))
    ((kind, door, argv),) = calls["served"]
    assert kind == "conductor" and _flag(door, "--spec-k") == "7"
    assert _flag(argv, "--draft-n-max") == "7"


@pytest.mark.parametrize("candidate", [_profile(79), _profile(69, [*IDS[:-1], 1]), None])
def test_conductor_cannot_displace_reflex_on_noise_drift_or_failed_measurement(served, candidate):
    calls = served[0](conductor=candidate)
    assert calls["served"][0][0] == "managed"


def test_explicit_opt_out_never_launches_the_sidecar(served, monkeypatch):
    monkeypatch.setenv("LS_CONDUCTOR", "0")
    calls = served[0](conductor=_profile(50))
    assert calls["probes"] == ["managed"]
    assert calls["served"][0][0] == "managed"


def test_without_a_native_baseline_managed_decode_is_not_started_unmeasured(served):
    calls = served[0](native=None)
    assert calls["probes"] == []
    ((kind, _, argv),) = calls["served"]
    assert kind == "online" and "--draft-spec" not in argv
