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
    _mk_gguf(drafter, arch="dflash", n_layers=5, vocab=3, extra=[("dflash.target_layers", 4, [0, 30])])
    for key in ("SPLICE_CORE_BIN", "LS_LLAMACPP_BIN", "LS_LLAMA_SERVER_BIN"):
        monkeypatch.setenv(key, sys.executable)
    monkeypatch.delenv("LS_DFLASH2_DRAFT", raising=False)
    calls = {"probes": [], "served": [], "native": []}

    def run(*flags, native=BASE, managed=FAST, online=SLOW):
        monkeypatch.setattr(splice_cli, "fastest_native", lambda *_: native and (native, NATIVE))

        def run_plan(_args, _p, _r, plan, door_cmd, _env, _tok_port, _tok_bin, _tok_kind, probe=0):
            argv = plan["stages"][0]["argv"]
            kind = "managed" if "--managed-decode" in door_cmd else "online"
            if probe:
                calls["probes"].append(kind)
                return online if kind == "online" else managed(door_cmd) if callable(managed) else managed
            calls["served"].append((kind, door_cmd, argv))
            return 0

        monkeypatch.setattr(splice_cli, "run_plan", run_plan)
        monkeypatch.setattr(splice_cli, "exec_native", lambda cmd, _port: calls["native"].append(cmd) or 0)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        assert splice_cli.main(["serve", "--model", str(model), "--port", str(port), *flags]) == 0
        return calls

    return run, str(drafter)


def _flag(cmd, name):
    return cmd[cmd.index(name) + 1]


def test_a_faster_token_identical_managed_arm_serves(served):
    serve, drafter = served
    calls = serve()
    assert calls["probes"] == ["managed"]
    ((kind, door, argv),) = calls["served"]
    assert kind == "managed" and calls["native"] == []
    assert (_flag(argv, "--draft-spec"), _flag(argv, "--draft-model")) == ("draft-dflash2", drafter)
    assert _flag(door, "--metacontroller") == "off"
    # The respawned worker keeps its drafter, and the door still hands off to native when it falls behind.
    assert f"--draft-model {drafter}" in _flag(door, "--worker-cmd")
    assert _flag(door, "--native-us-per-token") == "100"


@pytest.mark.parametrize("extra, measured, kept", [((), ["2", "4", "7"], "4"), (("--spec-k", "3"), ["3"], "3")])
def test_the_fastest_dspark_depth_serves_on_the_whole_trained_block(served, tmp_path, extra, measured, kept):
    path = tmp_path / "dspark.gguf"
    _mk_gguf(path, arch="dflash", n_layers=5, vocab=3,
             extra=[("dflash.block_size", 4, 15), ("dflash.target_layers", 4, [4, 8, 12, 16, 20])])
    depths = []

    def probe(door):
        depths.append(_flag(door, "--spec-k"))
        return _profile({"2": 80, "3": 75, "4": 70, "7": 110}[depths[-1]])

    calls = served[0]("--draft-candidate", "draft-dspark", str(path), *extra, managed=probe)
    ((kind, door, argv),) = calls["served"]
    assert depths == measured
    assert kind == "managed" and _flag(door, "--spec-k") == kept
    assert (_flag(argv, "--draft-spec"), _flag(argv, "--draft-model")) == ("draft-dspark", str(path))
    assert _flag(argv, "--draft-n-max") == "15"


def test_a_managed_arm_that_changes_a_token_never_serves(served):
    calls = served[0](managed=_profile(50, ids=[*IDS[:-1], 7]))
    assert calls["probes"] == ["managed", "online"]
    assert calls["served"] == [] and calls["native"] == [NATIVE]


def test_a_slower_managed_arm_leaves_the_existing_choice(served):
    calls = served[0](managed=_profile(110), online=_profile(90))
    assert calls["probes"] == ["managed", "online"]
    ((kind, door, argv),) = calls["served"]
    assert kind == "online" and "--draft-spec" not in argv
    assert _flag(door, "--metacontroller") == "on"


def test_without_a_native_baseline_managed_decode_is_not_started_unmeasured(served):
    calls = served[0](native=None)
    assert calls["probes"] == []
    ((kind, _, argv),) = calls["served"]
    assert kind == "online" and "--draft-spec" not in argv
