import hashlib
import itertools
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from hccomposer.cli import main
from hccomposer.parity import DEFAULT_PROMPTS

XKV = "xkv:spark->studio via 100g"


def _completion(prompt: str, max_tokens: int, salt: str) -> dict:
    tokens = [hashlib.sha256(f"{salt}{prompt}{i}".encode()).hexdigest()[:4] for i in range(max_tokens)]
    return {
        "choices": [{"text": "".join(tokens), "logprobs": {"tokens": tokens, "token_logprobs": [-0.5] * max_tokens}}],
        "usage": {"prompt_tokens": len(prompt.split()), "completion_tokens": max_tokens},
    }


SLOT_FAULTS = {"error-reply": {"error": {"code": 500, "message": "Unable to save slot"}}, "non-object": []}


def _engine(salt_for: dict[str, str], *, slots: str = "refuse") -> Iterator[str]:
    """A loopback completion endpoint; `salt_for` maps a prompt to a salt that changes its output. llama.cpp slot
    actions are refused by default, as llama-server does without --slot-save-path; `slots="save"` saves and
    restores the last prompt's state, and a SLOT_FAULTS key answers them with that body and status 200."""
    last_prompt_tokens = [0]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reply: Any
            if self.path.startswith("/slots/") and slots == "refuse":
                self.send_error(501, "This server does not support slots action")
                return
            if self.path.startswith("/slots/") and slots in SLOT_FAULTS:
                reply = SLOT_FAULTS[slots]
            elif self.path.startswith("/slots/"):
                saved = self.path.endswith("=save")
                reply = {"n_saved" if saved else "n_restored": last_prompt_tokens[0]}
                reply["n_written" if saved else "n_read"] = 4096
            else:
                reply = _completion(body["prompt"], body["max_tokens"], salt_for.get(body["prompt"], ""))
                last_prompt_tokens[0] = reply["usage"]["prompt_tokens"]
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


@pytest.fixture
def reference():
    yield from _engine({})


@pytest.fixture
def exact():
    yield from _engine({})


@pytest.fixture
def drifting():
    yield from _engine({DEFAULT_PROMPTS[3]: "drift"})


@pytest.fixture(params=["save", "refuse", *SLOT_FAULTS])
def bench_server(request):
    for url in _engine({}, slots=request.param):
        yield url, request.param


@pytest.fixture
def plan_file(tmp_path):
    (tmp_path / "xkv-identity.json").write_text(json.dumps({"prefill": "spark llama.cpp b6000", "wire": "xkv/1"}))
    config = {
        "model": {"n_layers": 32, "n_heads": 32, "n_kv_heads": 8, "head_dim": 128, "kv_bytes_per_elem": 2},
        "engines": {
            "studio": {"prefill_s": [0.02, 2e-4, 0], "decode_s": [0.02, 1e-7]},
            "spark": {"prefill_s": [0.02, 2e-5, 0], "decode_s": [0.05, 1e-7]},
        },
        "links": {"100g": {"rtt_s": 5e-5, "Bps": 1.1e10}},
        "modes": [
            {"type": "single", "engine": "studio"},
            {"type": "single", "engine": "spark"},
            {
                "type": "xkv",
                "prefill": "spark",
                "decode": "studio",
                "link": "100g",
                "layer_pipelined": True,
                "handoff_s": 0.01,
                "identity": "xkv-identity.json",
            },
        ],
    }
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(config))
    return path


def run(capsys, *argv: str) -> tuple[int, dict]:
    code = main(list(argv))
    return code, json.loads(capsys.readouterr().out)


def parity(capsys, reference: str, candidate: str, plan_file, ledger) -> tuple[int, dict]:
    return run(
        capsys,
        "parity",
        *("--reference", reference, "--reference-model", "m", "--candidate", candidate, "--candidate-model", "m"),
        *("--mode", XKV, "--identity", str(plan_file.parent / "xkv-identity.json"), "--ledger", str(ledger)),
        *("--max-new-tokens", "8"),
    )


def winners(report: dict) -> set[str]:
    return {segment["winner"] for segment in report["segments"]}


def test_a_split_mode_activates_only_after_its_latest_parity_run_passes(
    capsys, tmp_path, plan_file, reference, exact, drifting
):
    ledger = tmp_path / "ledger"
    plan = ("plan", str(plan_file), "--ledger", str(ledger), "--prompt", "8192")

    _, report = run(capsys, *plan)
    assert report["gated"] == [XKV] and XKV not in winners(report)
    assert report["plan"]["chosen"]["label"] == "single:studio"

    code, receipt = parity(capsys, reference, drifting, plan_file, ledger)
    assert code == 1 and receipt["reasons"] == ["prompt 3: candidate diverges at token 0"]
    assert run(capsys, *plan)[1]["gated"] == [XKV]

    code, receipt = parity(capsys, reference, exact, plan_file, ledger)
    assert code == 0 and receipt["passed"]
    _, report = run(capsys, *plan)
    assert report["gated"] == []
    assert winners(report) == {"single:studio", XKV}
    assert report["plan"]["chosen"]["label"] == XKV


def test_assume_active_shows_crossovers_without_a_ledger(capsys, plan_file):
    _, report = run(capsys, "plan", str(plan_file), "--assume-active")
    assert report["gated"] == []
    assert [s["winner"] for s in report["segments"]] == ["single:studio", XKV]
    assert "plan" not in report


def test_plan_entries_can_be_bench_and_probe_receipts(capsys, plan_file):
    config = json.loads(plan_file.read_text())
    for engine in config["engines"].values():
        engine.update(kv_export_Bps=4e9, kv_import_Bps=8e9)
    inline_file = plan_file.parent / "inline.json"
    inline_file.write_text(json.dumps(config))
    receipts = plan_file.parent / "receipts"
    receipts.mkdir()
    for name, engine in config["engines"].items():
        bench = {"engine": {"name": name, **engine, "basis": "measured"}, "points": []}
        (receipts / f"{name}.json").write_text(json.dumps(bench))
        config["engines"][name] = f"receipts/{name}.json"
    probe = {"measurement": {}, "link": {"name": "100g", **config["links"]["100g"]}}
    (receipts / "link.json").write_text(json.dumps(probe))
    config["links"]["100g"] = "receipts/link.json"
    by_reference = plan_file.parent / "by-reference.json"
    by_reference.write_text(json.dumps(config))
    inline = run(capsys, "plan", str(inline_file), "--assume-active", "--prompt", "8192")[1]
    assert run(capsys, "plan", str(by_reference), "--assume-active", "--prompt", "8192")[1] == inline
    xkv = next(e for e in inline["plan"]["estimates"] if e["label"] == XKV)
    assert "unmeasured" not in xkv["detail"]


def test_bench_records_the_kv_handoff_or_why_it_failed(capsys, monkeypatch, bench_server):
    url, slots = bench_server
    ticks = itertools.count()
    # Each timed interval is longer than the last, so every fitted cost comes out positive.
    monkeypatch.setattr("hccomposer.cli.time.perf_counter", lambda: next(ticks) ** 2 * 1e-6)
    code, receipt = run(
        capsys, "bench", url, "m", "--name", "e", "--lengths", "16,32", "--kv-file", "kv.bin", "--kv-tokens", "32"
    )
    assert code == 0 and len(receipt["points"]) == 2
    engine = receipt["engine"]
    if slots == "save":
        kv = receipt["kv"]
        assert (kv["export_bytes"], kv["import_bytes"]) == (4096, 4096)
        assert engine["kv_export_Bps"] == pytest.approx(kv["export_bytes"] / kv["export_s"])
        assert engine["kv_import_Bps"] == pytest.approx(kv["import_bytes"] / kv["import_s"])
        return
    assert "kv" not in receipt
    expected = {"refuse": "501", "error-reply": "no positive n_saved", "non-object": "not an object"}[slots]
    assert expected in receipt["kv_error"]
    assert engine["kv_export_Bps"] is engine["kv_import_Bps"] is None


@pytest.fixture
def baseline():
    yield from _engine({})


def test_bench_compares_against_a_named_baseline(capsys, monkeypatch, reference, baseline):
    ticks = itertools.count()
    monkeypatch.setattr("hccomposer.cli.time.perf_counter", lambda: next(ticks) ** 2 * 1e-6)
    code = main(["bench", reference, "m", "--name", "e", "--lengths", "16,32", "--baseline", baseline])
    cap = capsys.readouterr()
    receipt = json.loads(cap.out)
    assert code == 0
    rows = receipt["vs_baseline"]
    assert len(rows) == 2 and receipt["baseline"]["url"] == baseline
    row = rows[0]
    assert row["prefill_s"] > 0 and row["baseline_prefill_s"] > 0
    assert row["prefill_speedup"] == pytest.approx(row["baseline_prefill_s"] / row["prefill_s"])
    assert row["decode_speedup"] == pytest.approx(
        row["baseline_decode_s_per_token"] / row["decode_s_per_token"])
    assert "decode_tok/s" in cap.err and "prefill_x" in cap.err


def test_bench_baseline_sends_the_same_nonce_sequence(capsys, monkeypatch, reference, baseline):
    """Proxy and baseline legs must send byte-identical prompts: one nonce
    sequence is drawn and each bench() gets a fresh iterator over it, so the
    two engines report the same prompt_tokens for the same --lengths entry."""
    from hccomposer import cli
    ticks = itertools.count()
    monkeypatch.setattr("hccomposer.cli.time.perf_counter", lambda: next(ticks) ** 2 * 1e-6)
    real_bench = cli.bench
    sequences = []

    def spy(engine, lengths, **kwargs):
        nonce = kwargs["nonce"]
        seq = []

        def recording():
            value = nonce()
            seq.append(value)
            return value

        kwargs["nonce"] = recording
        sequences.append(seq)
        return real_bench(engine, lengths, **kwargs)

    monkeypatch.setattr(cli, "bench", spy)
    code = main(["bench", reference, "m", "--name", "e", "--lengths", "16,32",
                 "--baseline", baseline])
    assert code == 0
    assert len(sequences) == 2
    assert sequences[0] == sequences[1]
    # still one fresh nonce per request: no prefix cache can apply
    assert len(sequences[0]) == len(set(sequences[0])) == 1 + 2 * 2


def test_bench_baseline_auto_picks_another_healthy_engine(capsys, monkeypatch, reference, baseline):
    from datetime import UTC, datetime

    import hccomposer.discovery as discovery
    from hccomposer import cli
    ticks = itertools.count()
    monkeypatch.setattr("hccomposer.cli.time.perf_counter", lambda: next(ticks) ** 2 * 1e-6)
    live = discovery.DiscoveredEngine(
        url=baseline, family="omlx", models=("m",), healthy=True, latency_s=0.01,
        probed_at=datetime.now(UTC).isoformat())
    monkeypatch.setattr(discovery, "probe_all", lambda urls, probe: (live,))
    monkeypatch.setattr(cli.discovery, "probe_all", lambda urls, probe: (live,))
    code, receipt = run(capsys, "bench", reference, "m", "--name", "e",
                        "--lengths", "16", "--baseline", "auto")
    assert code == 0 and receipt["baseline"]["url"] == baseline


def test_bench_baseline_auto_says_when_nothing_else_answers(capsys, monkeypatch, reference):
    from hccomposer import cli
    ticks = itertools.count()
    monkeypatch.setattr("hccomposer.cli.time.perf_counter", lambda: next(ticks) ** 2 * 1e-6)
    monkeypatch.setattr(cli.discovery, "probe_all", lambda urls, probe: ())
    code = main(["bench", reference, "m", "--name", "e", "--lengths", "16", "--baseline", "auto"])
    cap = capsys.readouterr()
    assert code == 0 and "baseline" not in json.loads(cap.out)
    assert "no other healthy engine" in cap.err


@pytest.mark.parametrize(
    "error", [ValueError("the engine's usage block has no prompt_tokens count: {}"), OSError("refused")]
)
def test_bench_failure_is_a_clean_error_not_a_traceback(capsys, monkeypatch, error):
    from hccomposer import cli

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(cli, "bench", fail)
    code = main(["bench", "http://127.0.0.1:9", "m", "--name", "e", "--lengths", "16"])
    cap = capsys.readouterr()
    assert code == 1
    assert "splice bench:" in cap.err and cap.out == ""


def test_bench_baseline_failure_keeps_the_primary_receipt(capsys, monkeypatch, reference):
    from hccomposer import cli

    ticks = itertools.count()
    monkeypatch.setattr("hccomposer.cli.time.perf_counter", lambda: next(ticks) ** 2 * 1e-6)
    real_bench = cli.bench

    def selective(engine, lengths, **kwargs):
        if engine.root == reference:
            return real_bench(engine, lengths, **kwargs)
        raise ValueError("the engine's usage block has no prompt_tokens count: {}")

    monkeypatch.setattr(cli, "bench", selective)
    code = main(["bench", reference, "m", "--name", "e", "--lengths", "16",
                 "--baseline", "http://127.0.0.1:9"])
    cap = capsys.readouterr()
    receipt = json.loads(cap.out)
    assert code == 0 and len(receipt["points"]) == 1
    assert "baseline" not in receipt and "vs_baseline" not in receipt
    assert "usage block" in receipt["baseline_error"]
    assert "baseline http://127.0.0.1:9 failed" in cap.err


def test_baseline_url_auto_returns_the_discovered_model(monkeypatch):
    from datetime import UTC, datetime

    import hccomposer.discovery as discovery
    from hccomposer import cli

    live = discovery.DiscoveredEngine(
        url="http://127.0.0.1:12345", family="omlx", models=("mlx-community/x-4bit",),
        healthy=True, latency_s=0.01, probed_at=datetime.now(UTC).isoformat())
    monkeypatch.setattr(cli.discovery, "probe_all", lambda urls, probe: (live,))
    assert cli._baseline_url("auto", "http://127.0.0.1:9999") == (
        "http://127.0.0.1:12345", "mlx-community/x-4bit")


def test_baseline_url_auto_with_no_models_keeps_empty_model(monkeypatch):
    from datetime import UTC, datetime

    import hccomposer.discovery as discovery
    from hccomposer import cli

    live = discovery.DiscoveredEngine(
        url="http://127.0.0.1:12345", family="unknown", models=(),
        healthy=True, latency_s=0.01, probed_at=datetime.now(UTC).isoformat())
    monkeypatch.setattr(cli.discovery, "probe_all", lambda urls, probe: (live,))
    assert cli._baseline_url("auto", "http://127.0.0.1:9999") == (
        "http://127.0.0.1:12345", "")


def test_bench_table_tolerates_zero_and_negative_timings(capsys):
    from hccomposer import cli
    from hccomposer.engine import BenchPoint

    points = [
        BenchPoint(prompt_tokens=16, prefill_s=0.0, decode_context=16.0,
                   decode_s_per_token=0.0, decode_clock="client"),
        BenchPoint(prompt_tokens=32, prefill_s=-1.0, decode_context=32.0,
                   decode_s_per_token=-0.5, decode_clock="client"),
    ]
    baseline = {"points": [
        {"prefill_s": 1.0, "decode_s_per_token": 0.1},
        {"prefill_s": 2.0, "decode_s_per_token": 0.0},
    ]}
    cli._bench_table("e", points, baseline)
    err = capsys.readouterr().err
    assert "n/a" in err and "Traceback" not in err


def test_doctor_dead_door_names_running_engines_and_the_next_command(monkeypatch, capsys, tmp_path):
    import hccomposer.service as svc
    from hccomposer import cli
    monkeypatch.setattr(svc, "readiness",
                        lambda url, timeout_s=3.0: (False, {"error": "OSError: connection refused"}))
    monkeypatch.setattr(cli.onboard, "detect_engines", lambda *a, **k: {"llamacpp": "running"})
    assert main(["doctor", "--state", str(tmp_path / "none.json")]) == 1
    cap = capsys.readouterr()
    body = json.loads(cap.out)
    assert body["engines_detected"] == {"llamacpp": "running"}
    assert body["next"].endswith("`splice up`")
    assert "llamacpp answering" in cap.err


def test_doctor_dead_door_names_an_installed_engine_its_launch_command(monkeypatch, capsys, tmp_path):
    import hccomposer.service as svc
    from hccomposer import cli
    monkeypatch.setattr(svc, "readiness",
                        lambda url, timeout_s=3.0: (False, {"error": "OSError: connection refused"}))
    monkeypatch.setattr(cli.onboard, "detect_engines", lambda *a, **k: {"llamacpp": "installed"})
    assert main(["doctor", "--state", str(tmp_path / "none.json")]) == 1
    cap = capsys.readouterr()
    assert "llama-server -m MODEL.gguf" in cap.err and "splice up" in cap.err
    assert "`llama-server -m MODEL.gguf --port 8080`" in json.loads(cap.out)["next"]


def test_doctor_door_up_not_ready_points_at_the_model_not_init(monkeypatch, capsys, tmp_path):
    import hccomposer.service as svc
    from hccomposer import cli
    monkeypatch.setattr(svc, "readiness",
                        lambda url, timeout_s=3.0: (False, {"ready": False, "status": "worker loading"}))
    monkeypatch.setattr(cli.onboard, "detect_engines", lambda *a, **k: {})
    assert main(["doctor", "--state", str(tmp_path / "none.json")]) == 1
    cap = capsys.readouterr()
    assert "worker loading" in cap.err and "splice up MODEL" in cap.err
    assert json.loads(cap.out)["engines_detected"] == {}


def test_doctor_json_lists_detected_engines_sorted(monkeypatch, capsys, tmp_path):
    """The doctor body is deterministic: detection order (PATH, port order)
    never leaks into the JSON key order."""
    import hccomposer.service as svc
    from hccomposer import cli
    monkeypatch.setattr(svc, "readiness",
                        lambda url, timeout_s=3.0: (False, {"error": "OSError: connection refused"}))
    monkeypatch.setattr(cli.onboard, "detect_engines",
                        lambda *a, **k: {"vllm": "installed", "llamacpp": "running"})
    assert main(["doctor", "--state", str(tmp_path / "none.json")]) == 1
    body = json.loads(capsys.readouterr().out)
    assert list(body["engines_detected"]) == ["llamacpp", "vllm"]


def test_up_names_installed_engines_when_no_port_answers(tmp_path, monkeypatch, capsys):
    import hccomposer.discovery as discovery
    from hccomposer import cli
    host = discovery.probe_host()

    def empty_discover(urls=None, **kw):
        return discovery.TopologySnapshot(
            probed_at="", host=host, engines=(), links=())

    monkeypatch.setattr(discovery, "discover", empty_discover)
    monkeypatch.setattr(cli.discovery, "discover", empty_discover)
    monkeypatch.setattr(cli.onboard, "detect_installed", lambda *a, **k: ("llamacpp",))
    rc = cli.main(["up", "--state", str(tmp_path / "t.json"), "--out", str(tmp_path / "svc")])
    assert rc == 1
    err = capsys.readouterr().err
    assert "llamacpp installed" in err and "llama-server -m MODEL.gguf" in err
    assert "splice up" in err


def test_misspelled_specfabric_scoring_is_rejected(tmp_path):
    engine = {"prefill_s": [0.0, 1e-4, 0.0], "decode_s": [0.01, 0.0]}
    mode = {"type": "specfabric", "draft": "a", "target": "b", "link": "l", "acceptance": 0.8, "scoring": "batcehd"}
    path = tmp_path / "plan.json"
    plan = {"engines": {"a": engine, "b": engine}, "links": {"l": {"rtt_s": 1e-4, "Bps": 1e9}}, "modes": [mode]}
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="scoring must be one of"):
        main(["plan", str(path)])


def test_unknown_mode_type_is_rejected(tmp_path):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps({"engines": {}, "modes": [{"type": "ring"}]}))
    with pytest.raises(ValueError, match="unknown mode type 'ring'"):
        main(["plan", str(path)])


def test_bare_engines_recommends_without_args(capsys):
    # `splice engines` with no subcommand defaults to recommend (rc 0)
    from hccomposer.cli import main
    assert main(["engines"]) == 0
    out = capsys.readouterr().out
    assert "recommendations" in out


def test_up_never_probes_its_own_port(tmp_path, monkeypatch):
    # splice up --port 8080 must not probe 127.0.0.1:8080 (its own bind)
    from datetime import UTC, datetime

    import hccomposer.discovery as discovery
    from hccomposer import cli
    probed: list[str] = []
    host = discovery.probe_host()

    def fake_discover(urls=None, **kw):
        probed.extend(urls or ())
        from hccomposer.planner import EngineCost
        cost = EngineCost(name="m", prefill_s=(0.01, 0.0, 0.0),
                          decode_s=(0.02, 0.0), basis="measured")
        live = discovery.DiscoveredEngine(
            url="http://127.0.0.1:18080", family="llamacpp", models=("m",),
            healthy=True, latency_s=0.01,
            probed_at=datetime.now(UTC).isoformat(), cost=cost)
        return discovery.TopologySnapshot(
            probed_at=live.probed_at, host=host, engines=(live,), links=())

    monkeypatch.setattr(discovery, "discover", fake_discover)
    monkeypatch.setattr(cli.discovery, "discover", fake_discover)
    rc = cli.main(["up", "--state", str(tmp_path / "t.json"),
                   "--out", str(tmp_path / "svc"), "--port", "8080", "--dry-run"])
    assert rc == 0
    assert not [u for u in probed if u.endswith(":8080")], probed


def test_zig_found_in_common_locations(monkeypatch, tmp_path):
    import hccomposer.cli as cli
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    opt_zig = tmp_path / "opt" / "zig0.17.1" / "zig"
    opt_zig.parent.mkdir(parents=True)
    opt_zig.write_text("#!/bin/sh\n")
    opt_zig.chmod(0o755)
    monkeypatch.setattr(Path, "glob",
                        lambda self, pat: [opt_zig] if str(self) == "/opt" else [])
    found = cli._zig_from_common_locations()
    assert found == str(opt_zig)


def test_missing_zig_hint_is_actionable(tmp_path, monkeypatch):
    import hccomposer.cli as cli
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    monkeypatch.setattr(cli, "_zig_from_common_locations", lambda: None)
    # a source checkout with the door source but no zig: the hint names the fix
    src = tmp_path / "layer-splice/native/splice-core/src/engine_door.zig"
    src.parent.mkdir(parents=True)
    src.write_text("pub fn main() void {}\n")
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "composer/src/hccomposer/cli.py"))
    with pytest.raises(FileNotFoundError, match=r"zig 0\.17\.1 not found"):
        cli._engine_door()


def test_splice_needs_router_flags_only_stateful_configs():
    from hccomposer.cli import _splice_needs_router

    plain = {"engines": {"a": {"url": "http://127.0.0.1:1", "model": "m"}}}
    assert not _splice_needs_router(plain)
    assert not _splice_needs_router({"engines": {"a": {"url": "u", "model": "m", "roles": ["decode"]}}})
    for key in ("xkv", "prefill_node", "slot_dir", "relay", "prefix_tokens", "offload_proof"):
        route = {"engines": {"a": {"url": "u", "model": "m", key: "v"}}}
        assert _splice_needs_router(route), key
    assert _splice_needs_router({"engines": {}, "specfabric_executor": True})
    assert not _splice_needs_router({"engines": "nope"})
    assert not _splice_needs_router(None)


def _serve_args(config: Path, port: int = 0):
    import argparse
    return argparse.Namespace(spec_url=None, config=config, bind="127.0.0.1", port=port)


def test_windows_checkout_executables(tmp_path, monkeypatch):
    import hccomposer.cli as cli

    bindir = tmp_path / "layer-splice/native/splice-core/zig-out/bin"
    bindir.mkdir(parents=True)
    for name in ("splice-core.exe", "splice-engine-door.exe"):
        (bindir / name).touch()
    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "composer/src/hccomposer/cli.py"))
    monkeypatch.delenv("SPLICE_CORE_BIN", raising=False)
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    assert cli._splice_core() == str(bindir / "splice-core.exe")
    assert cli._engine_door() == str(bindir / "splice-engine-door.exe")


@pytest.fixture
def windows_runner(monkeypatch):
    from unittest.mock import Mock

    import hccomposer.cli as cli

    monkeypatch.setattr(cli.sys, "platform", "win32")
    # A first urlopen under the win32 mock makes ssl read the Windows cert store, which POSIX Python lacks.
    monkeypatch.setattr(cli, "_live_http_llamacpp_url", lambda: None)
    monkeypatch.setattr(cli, "_native_dflash2_running", lambda weights: None)
    monkeypatch.setattr(cli.os, "execv", lambda *a: pytest.fail("POSIX exec on Windows"))
    run = Mock()
    run.return_value.returncode = 17
    monkeypatch.setattr(cli.subprocess, "run", run)
    return run


def test_windows_runs_native_door_and_returns_exit_code(tmp_path, monkeypatch, capsys, windows_runner):
    import hccomposer.cli as cli

    config = tmp_path / "my route.json"
    config.write_text(json.dumps({"engines": {"a": {"url": "http://localhost:1", "model": "m"}}}))
    binary = str(tmp_path / "Program Files/splice-engine-door.exe")
    monkeypatch.setattr(cli.shutil, "which", lambda name: binary if name == "splice-engine-door.exe" else None)
    assert cli._splice_serve(_serve_args(config, 9)) == 17
    windows_runner.assert_called_once_with([binary, str(config), "127.0.0.1", "9"])
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "composer/src/hccomposer/cli.py"))
    monkeypatch.setattr(cli.shutil, "which", lambda name: None)
    assert cli._splice_serve(_serve_args(config)) == 1
    assert "Install splice-engine-door" in capsys.readouterr().err


def test_windows_supervisor_commands_also_wait_for_exit(tmp_path, monkeypatch, windows_runner):
    import hccomposer.cli as cli

    model = tmp_path / "my model.gguf"
    model.touch()
    monkeypatch.setattr(cli.shutil, "which", lambda name: "splice-door.exe" if name == "splice-door" else None)
    # sys.platform is process-global: a real urllib opener built under the
    # win32 mock makes ssl load the Windows cert store (enum_certificates,
    # absent on Linux, Python 3.12+). This test is about exit-code plumbing,
    # not endpoint discovery.
    monkeypatch.setattr(cli, "_live_http_llamacpp_url", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_native_dflash2_running", lambda weights: None)
    assert main(["tune"]) == 17
    windows_runner.assert_called_once_with(["splice-door.exe", "tune"])
    assert main(["up", str(model), "--no-auto-draft"]) == 17
    assert windows_runner.call_args.args[0][:4] == ["splice-door.exe", "serve", "--model", str(model)]


def test_splice_serve_engine_only_route_still_execs_the_door(tmp_path, monkeypatch):
    import hccomposer.cli as cli
    monkeypatch.setattr(cli.sys, "platform", "linux")
    config = tmp_path / "route.json"
    config.write_text(json.dumps({"engines": {"a": {"url": "http://127.0.0.1:1", "model": "m"}}}))
    calls = []
    monkeypatch.setattr(cli.os, "execv", lambda binary, argv: calls.append((binary, argv)))
    monkeypatch.setattr(cli, "_engine_door", lambda: "/fake/splice-engine-door")
    assert cli._splice_serve(_serve_args(config, 9)) == 0
    assert calls == [("/fake/splice-engine-door",
                      ["/fake/splice-engine-door", str(config), "127.0.0.1", "9"])]


def test_splice_serve_says_the_engine_door_only_routes(tmp_path, monkeypatch, capsys):
    """A first user read the engine door as acceleration: it forwards requests
    unchanged. The terminal has to say so and name the command that does speculate."""
    import hccomposer.cli as cli
    config = tmp_path / "route.json"
    config.write_text(json.dumps({"engines": {"a": {"url": "http://127.0.0.1:1", "model": "m"}}}))
    monkeypatch.setattr(cli.sys, "platform", "linux")
    monkeypatch.setattr(cli.os, "execv", lambda binary, argv: None)
    monkeypatch.setattr(cli, "_engine_door", lambda: "/fake/splice-engine-door")
    assert cli._splice_serve(_serve_args(config, 9)) == 0
    said = capsys.readouterr().err
    assert "Routing only" in said and "no speedup" in said
    assert "splice up MODEL" in said


def test_splice_serve_stateful_route_uses_router_executor(tmp_path, monkeypatch):
    import hccomposer.cli as cli
    (tmp_path / "plan.json").write_text(json.dumps({
        "engines": {"a": {"prefill_s": [0, 0.001, 0], "decode_s": [0.01, 0]}},
        "links": {},
        "modes": [{"type": "single", "engine": "a"}],
    }))
    (tmp_path / "ledger").mkdir()
    config = tmp_path / "route.json"
    config.write_text(json.dumps({
        "plan": "plan.json",
        "ledger": "ledger",
        "engines": {"a": {"url": "http://127.0.0.1:1", "model": "m",
                          "slot_dir": str(tmp_path / "slots")}},
    }))
    served = []

    class FakeServer:
        server_address = ("127.0.0.1", 0)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def serve_forever(self):
            served.append(True)

    monkeypatch.setattr(cli, "make_server", lambda router, bind, port: FakeServer())
    monkeypatch.setattr(cli.os, "execv",
                        lambda *a: pytest.fail("engine-door exec on a stateful route"))
    monkeypatch.setattr(cli, "_engine_door",
                        lambda: pytest.fail("engine-door build on a stateful route"))
    assert cli._splice_serve(_serve_args(config)) == 0
    assert served == [True]


# --- bare `splice up` starts managed decode on the model its engine serves ---

@pytest.fixture
def gguf(tmp_path):
    path = tmp_path / "models" / "qwen.gguf"
    path.parent.mkdir()
    path.write_bytes(b"GGUF" + bytes(996))
    return path


def _llama_server(props: dict | None) -> Iterator[str]:
    """A loopback engine answering llama.cpp's GET /props; None answers 404 like a non-llama.cpp server."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if props is None or self.path != "/props":
                self.send_error(404)
                return
            data = json.dumps(props).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _engines(*props: dict | None) -> Iterator[list[str]]:
    """Several live loopback engines at once; `_llama_server` alone dies on exhaustion."""
    gens = [_llama_server(p) for p in props]
    try:
        yield [next(g) for g in gens]
    finally:
        for g in gens:
            g.close()


def _up(tmp_path, monkeypatch, capsys, urls, *argv, door="exit 0", free=2**40, core="/fake/splice-core"):
    """Run bare `splice up` over already-measured engines; return (rc, what it exec'd, stderr, stdout).
    `door` is the body of the installed splice-door, which `up` asks for a plan with --dry-run."""
    from datetime import UTC, datetime

    import hccomposer.discovery as discovery
    from hccomposer import cli
    from hccomposer.planner import EngineCost

    host = discovery.probe_host()

    def fake_discover(*args, **kwargs):
        now = datetime.now(UTC).isoformat()
        cost = EngineCost(name="m", prefill_s=(0.01, 0.0, 0.0), decode_s=(0.02, 0.0), basis="measured")
        engines = tuple(
            discovery.DiscoveredEngine(url=url, family="llamacpp", models=(f"m{i}",), healthy=True,
                                       latency_s=0.01, probed_at=now, cost=cost)
            for i, url in enumerate(urls)
        )
        return discovery.TopologySnapshot(probed_at=now, host=host, engines=engines, links=())

    execs: list[list[str]] = []
    supervisor = tmp_path / "splice-door"
    supervisor.write_text(f"#!/bin/sh\n{door}\n")
    supervisor.chmod(0o755)
    monkeypatch.setattr(cli.sys, "platform", "linux")
    monkeypatch.setattr(cli.discovery, "discover", fake_discover)
    monkeypatch.setattr(cli.os, "execv", lambda binary, cmd: execs.append(list(cmd)))
    monkeypatch.setattr(cli, "_engine_door", lambda: "/fake/splice-engine-door")
    monkeypatch.setattr(cli, "_splice_core", lambda: core)
    monkeypatch.setattr(cli.shutil, "which", lambda name: str(supervisor) if door and name == "splice-door" else None)
    monkeypatch.setattr(cli.hardware, "free_model_memory", lambda: free)
    rc = cli.main(["up", "--state", str(tmp_path / "t.json"), "--out", str(tmp_path / "svc"), *argv])
    said = capsys.readouterr()
    return rc, execs, said.err, said.out


def test_second_copy_counts_supervisor_split_footprint(tmp_path, monkeypatch, capsys, gguf):
    # Shard one alone would be admitted by the legacy 1.2x check.
    door = """echo '{"memory":{"live_bytes":2000}}'"""
    for url in _llama_server({"model_path": str(gguf)}):
        rc, _, _, out = _up(tmp_path, monkeypatch, capsys, [url], "--dry-run", free=1999, door=door)
        assert rc == 0 and "second copy" in json.loads(out)["managed_decode"]["why_not"]


def test_up_pins_sandrune_worker(monkeypatch, gguf):
    from hccomposer import cli

    calls = []
    monkeypatch.setattr(cli.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(cli, "_native_dflash2_running", lambda weights: None)
    monkeypatch.setattr(cli, "_launch_door", lambda cmd: calls.append(cmd) or 0)
    assert cli.main(["up", str(gguf), "--dry-run", "--no-auto-draft", "--gguf-backend", "sandrune"]) == 0
    cmd, = calls
    assert cmd[cmd.index("--gguf-backend") + 1] == "sandrune"


def test_up_starts_managed_decode_on_the_model_its_engine_serves(tmp_path, monkeypatch, capsys, gguf):
    for url in _llama_server({"model_path": str(gguf)}):
        rc, execs, err, _ = _up(tmp_path, monkeypatch, capsys, [url], "--port", "18111")
    assert rc == 0
    assert execs == [[str(tmp_path / "splice-door"), "serve", "--model", str(gguf), "--port", "18111",
                      "--metacontroller", "online"]]
    assert f"managed decode on {gguf}" in err


@pytest.mark.parametrize(("case", "why"), [
    ("no-props", "does not report a model file"),
    ("relative", "does not report a model file"),
    ("missing-file", "is not a file on this host"),
    ("no-supervisor", "splice-door is not installed"),
    ("no-plan", "splice-door has no plan for it: route failed: no spawnable engines"),
    ("no-core", "needs the splice-core binary"),
    ("unmeasured", "free memory cannot be measured"),
    ("no-room", "0.0 GiB is free"),
    ("bind", "listens on 127.0.0.1 only"),
])
def test_up_keeps_the_routing_door_and_says_why_when_it_cannot_manage(tmp_path, monkeypatch, capsys, gguf, case, why):
    props = {"model_path": str(gguf)}
    argv, kwargs = [], {}
    if case == "no-props":
        props = None
    elif case == "relative":
        props = {"model_path": "models/qwen.gguf"}
        monkeypatch.chdir(tmp_path)  # the relative path exists from here; it is the engine's cwd that counts
    elif case == "missing-file":
        props = {"model_path": str(gguf) + ".gone"}
    elif case == "no-supervisor":
        kwargs["door"] = None
    elif case == "no-plan":
        kwargs["door"] = f'test "$*" = "serve --model {gguf} --dry-run" || exit 0\n'
        kwargs["door"] += "echo '[splice] probing' >&2; echo 'route failed: no spawnable engines' >&2; exit 1"
    elif case == "no-core":
        kwargs["core"] = None
    elif case == "unmeasured":
        kwargs["free"] = None
    elif case == "no-room":
        kwargs["free"] = 1199  # the 1000-byte model needs 1200 with its context
    elif case == "bind":
        argv = ["--bind", "0.0.0.0"]
    for url in _llama_server(props):
        rc, execs, err, _ = _up(tmp_path, monkeypatch, capsys, [url], *argv, **kwargs)
    assert rc == 0
    (cmd,) = execs
    assert cmd[0] == "/fake/splice-engine-door"
    assert "managed decode not started" in err and why in err


def test_up_starts_managed_decode_beside_a_second_engine(tmp_path, monkeypatch, capsys, gguf):
    """Two served engines must not disable managed decode: the first one it can
    accelerate becomes the target; the other keeps running and is named."""
    for urls in _engines({"model_path": str(gguf)}, {"model_path": str(gguf)}):
        rc, execs, err, _ = _up(tmp_path, monkeypatch, capsys, urls, "--port", "18111")
    assert rc == 0
    assert execs == [[str(tmp_path / "splice-door"), "serve", "--model", str(gguf), "--port", "18111",
                      "--metacontroller", "online"]]
    assert f"managed decode on {gguf}" in err
    assert "keep running at their own URLs" in err


def test_up_picks_the_manageable_engine_when_the_first_cannot_be(tmp_path, monkeypatch, capsys, gguf):
    """A partner engine that cannot report a GGUF does not block managed decode
    on the llama.cpp engine beside it."""
    for urls in _engines(None, {"model_path": str(gguf)}):
        rc, execs, err, _ = _up(tmp_path, monkeypatch, capsys, urls, "--port", "18111")
    assert rc == 0
    assert execs[0][:3] == [str(tmp_path / "splice-door"), "serve", "--model"]
    assert f"managed decode on {gguf}" in err


def test_up_admits_a_model_that_exactly_fits(tmp_path, monkeypatch, capsys, gguf):
    for url in _llama_server({"model_path": str(gguf)}):
        _, execs, _, _ = _up(tmp_path, monkeypatch, capsys, [url], free=1200)
    assert execs[0][0] == str(tmp_path / "splice-door")


def test_up_dry_run_reports_the_mode_and_starts_nothing(tmp_path, monkeypatch, capsys, gguf):
    for url in _llama_server({"model_path": str(gguf)}):
        rc, execs, _, out = _up(tmp_path, monkeypatch, capsys, [url], "--dry-run")
        assert (rc, execs) == (0, [])
        assert json.loads(out)["managed_decode"] == {"model": str(gguf), "why_not": "", "uncovered_engines": []}
        rc, execs, _, out = _up(tmp_path, monkeypatch, capsys, [url], "--dry-run", free=None)
        assert (rc, execs) == (0, [])
        assert json.loads(out)["managed_decode"] == {
            "model": None, "why_not": "free memory cannot be measured on this host", "uncovered_engines": []}


def test_managed_model_never_asks_an_engine_on_another_host():
    from hccomposer.cli import _managed_model

    route = {"engines": {"spark": {"url": "http://spark.example:8080", "model": "m"},
                         "down": {"url": "http://127.0.0.1:1", "model": ""}}}
    assert _managed_model(route, "127.0.0.1") == (None, "the engine is on another host (spark.example)", [], [])


@pytest.mark.parametrize("family", ["strata", "omlx", "mlx-serve", "engine"])
def test_managed_model_names_the_engine_it_cannot_manage_and_the_command_that_can(family):
    # A Strata or oMLX user gets the routing door; say which engine, and how to get managed decode.
    from hccomposer.cli import _managed_model

    for url in _llama_server(None):
        port = url.rsplit(":", 1)[1]
        model, why, _, _ = _managed_model({"engines": {f"{family}-127.0.0.1-{port}": {"url": url, "model": "m"}}},
                                        "127.0.0.1")
    assert model is None
    assert why == (f"{family} on :{port} does not report its model file (only llama.cpp's /props does): "
                   "for managed decode, serve its weights with `splice up MODEL` instead")


def test_managed_model_leaves_router_only_routes_alone():
    from hccomposer.cli import _managed_model

    route = {"engines": {"a": {"url": "http://127.0.0.1:1", "model": "m", "slot_dir": "/s"}}}
    assert _managed_model(route, "127.0.0.1") == (
        None, "the route needs the Router executor (stateful or xkv keys)", [], [])


@pytest.mark.parametrize("argv", [
    ["up", "--port", "99999"],
    ["up", "--port", "0"],
    ["serve", "route.json", "--port", "70000"],
    ["up", "model.gguf", "--port", "99999"],
])
def test_a_port_outside_1_to_65535_stops_before_anything_starts(argv, tmp_path, monkeypatch, capsys):
    """`splice up --port 99999` discovered, printed `OpenAI base URL: http://127.0.0.1:99999/v1`
    and then served on 18092, the port the door fell back to."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    from hccomposer import cli
    monkeypatch.setattr(cli.discovery, "discover", lambda *a, **k: pytest.fail("discovery ran"))
    monkeypatch.setattr(cli.os, "execv", lambda *a: pytest.fail("a door started"))
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 2
    assert "to 65535" in capsys.readouterr().err


def test_is_model_detects_strata_magic(tmp_path):
    from hccomposer.cli import _is_model

    pack = tmp_path / "Qwen4-35B-A3B-Compact.strata"
    pack.write_bytes(b"STRATA\x00\x01" + b"\x00" * 16)
    assert _is_model(pack) is True
    bad = tmp_path / "not-a-model.bin"
    bad.write_bytes(b"NOTAMODEL")
    assert _is_model(bad) is False


def test_splice_version_smoke(capsys):
    import re

    code = main(["--version"])
    out = capsys.readouterr().out
    assert code == 0
    assert re.fullmatch(r"splice \d+\.\d+\.\d+\n?", out), out


def _subcommand_names() -> list[str]:
    from hccomposer.cli import _parser

    subparsers = next(action for action in _parser()._actions if getattr(action, "choices", None))
    return sorted(subparsers.choices)


def test_every_subcommands_help_parses_and_exits_zero(capsys):
    """`--help` on each command must parse: a rename that breaks a parser, a required arg added before
    the subcommand's own, or a bad help string breaks a user's first contact with the CLI."""
    for name in _subcommand_names():
        if name == "verify-pr":  # delegated to tools/splice_verify_pr.py before argparse sees it
            continue
        with pytest.raises(SystemExit) as exit_info:
            main([name, "--help"])
        assert exit_info.value.code == 0, name
        assert "usage: splice" in capsys.readouterr().out, name


def test_the_top_level_help_names_every_subcommand(capsys):
    with pytest.raises(SystemExit) as exit_info:
        main(["--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    for name in _subcommand_names():
        assert name in out, name


def test_verify_pr_delegates_to_the_checkout_tool(monkeypatch):
    import sys

    import hccomposer.cli as cli_mod

    called = {}
    monkeypatch.setattr(cli_mod.subprocess, "call",
                        lambda argv, *a, **k: called.update(argv=argv) or 0)
    assert main(["verify-pr", "--diff", "d.patch", "--seam", "kv"]) == 0
    argv = called["argv"]
    assert argv[0] == sys.executable and argv[1] == "-I"
    assert argv[2].endswith("splice_verify_pr.py")
    assert argv[3:5] == ["--diff", "d.patch"] and argv[-2:] == ["--seam", "kv"]


def test_verify_pr_without_a_checkout_names_what_is_missing(monkeypatch, capsys):
    import hccomposer.cli as cli_mod

    monkeypatch.setattr(cli_mod.subprocess, "call",
                        lambda argv, *a, **k: pytest.fail("must not run a foreign tool"))
    monkeypatch.setattr("pathlib.Path.is_file", lambda self: False)
    assert main(["verify-pr", "--diff", "d.patch", "--seam", "kv"]) == 2
    assert "requires a NeuralSplice checkout" in capsys.readouterr().err


def test_peer_port_must_be_a_real_port():
    for argv in (
        ["discover", "--peer-port", "0"],
        ["discover", "--peer-port", "99999"],
        ["discover", "--peer-port", "abc"],
        ["up", "--peer-port", "-1"],
        ["install", "--peer-port", "65536"],
    ):
        with pytest.raises(SystemExit) as exit_info:
            main(argv)
        assert exit_info.value.code == 2
