"""G29: simulated readings and a clocked loopback door, never hardware figures."""
import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_sandrunes_thermal as thermal
from bench_sandrunes_thermal import Band, Chat, bench
from hccomposer.sandrunes import SlotTelemetry

COOL = {"cpu_c": 60, "gpu_c": 50, "fan_rpm": 1000, "nvidia_fan_pct": 30}
HOT = {"cpu_c": 78, "gpu_c": 85, "fan_rpm": 1900, "nvidia_fan_pct": 70}
IDLE = {"concurrent_agent_slots": 0, "slot_admissions_total": 0, "completion_tokens_total": 0}


def test_fan_rpm_is_not_a_pwm_or_an_estimate(tmp_path):
    root = tmp_path / "hwmon0"
    root.mkdir()
    (root / "fan1_input").write_text("not available")
    (root / "fan2_input").write_text("-1")
    (root / "pwm1").write_text("255")
    assert bench.fan_rpm(tmp_path) is None
    (root / "fan3_input").write_text("0")
    assert bench.fan_rpm(tmp_path) == 0
    (root / "fan4_input").write_text("2184\n")
    assert bench.fan_rpm(tmp_path) == 2184


def test_gpu_fan_and_temperature_are_independent(monkeypatch):
    lines = "84, [N/A]\n72, 56\n82, 0\nnan, 101\ninf, -1\n"
    run = Mock(return_value=subprocess.CompletedProcess([], 0, lines))
    monkeypatch.setattr(bench.subprocess, "run", run)
    assert bench.gpu_telemetry() == (bench.Reading(84, "nvidia-smi"), 56)
    assert "--query-gpu=temperature.gpu,fan.speed" in run.call_args.args[0]


@pytest.mark.parametrize("hot_tokens,status", [(89, "pass"), (90, "fail"), (101, "fail")])
def test_compare_same_width_excludes_transition_drain_and_recovery(hot_tokens, status):
    bands = [Band(False, 0, 8, 4), Band(True, 9, 17, 2), Band(False, 18, 30, 4)]
    chats = [Chat(0, 6, 100), Chat(6, 10, 300), Chat(10, 16, hot_tokens), Chat(16, 19, 2),
             Chat(19, 29, 700), Chat(29, 39, 3)]
    result = thermal.compare(bands, [chats] * 4)
    assert result["cool"]["tokens"] == 400
    assert result["hot"]["slot_seconds"] == 24
    assert result["hot_to_cool"] == pytest.approx(hot_tokens / 100)
    assert result["status"] == status


def test_no_claim_without_width_and_sustained_measurements_from_every_agent():
    chats = [Chat(0, 6, 100), Chat(10, 16, 50)]
    cool, hot = Band(False, 0, 8, 4), Band(True, 9, 17, 4)
    assert thermal.compare([cool], [chats] * 4)["status"] == "inconclusive"
    assert thermal.compare([cool, hot], [chats] * 3 + [chats[:1]])["status"] == "inconclusive"
    cool.peak_active = 2
    assert thermal.compare([cool, hot], [chats] * 4)["status"] == "inconclusive"


def test_whole_sweep_over_http(monkeypatch, tmp_path):
    # Hold each group of real HTTP chats until the sampler observes every grant.
    # Three chats per agent: 6s cool, 6s crossing (discard), 12s hot. Virtual
    # time controls the expected ratio; scheduler latency cannot make it pass.
    slots = SlotTelemetry()
    clock = SimpleNamespace(now=0, released=0, waiting=0)
    cv = threading.Condition()

    class Door(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["model"] == "test-model" and body["stream"] is False
            with slots.admit("test") as usage, cv:
                start = clock.now
                clock.waiting += 1
                cv.notify_all()
                assert cv.wait_for(lambda: clock.released > start, timeout=5)
                usage.tokens = 60
            self.reply({"usage": {"completion_tokens": 60}})

        def do_GET(self):
            assert self.path == "/v1/telemetry"
            with cv:
                snapshot = slots.snapshot()
                clock.released = clock.now
                clock.waiting = 0
                cv.notify_all()
            self.reply(snapshot)

        def reply(self, payload):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())

        def log_message(self, *args):
            pass

    run_step = thermal.run_step

    def clocked_step(args, step, limits):
        clock.now = 0
        ticks = iter([0, 6, 12, 24])

        def probe():
            tick = next(ticks, None)
            if tick:
                with cv:
                    assert cv.wait_for(lambda: clock.waiting == step["slots"], timeout=5)
                    clock.now = tick
            return HOT if clock.now >= 12 else COOL

        monkeypatch.setattr(thermal, "sensors", probe)
        return run_step(args, step, limits)

    monkeypatch.setattr(thermal, "run_step", clocked_step)
    monkeypatch.setattr(thermal, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(thermal, "POLL_S", 0.01)
    monkeypatch.setattr(ThreadingHTTPServer, "request_queue_size", 64)
    out = tmp_path / "report.json"
    with ThreadingHTTPServer(("127.0.0.1", 0), Door) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            code = thermal.main(["--door", f"http://127.0.0.1:{server.server_port}", "--model", "test-model",
                                 "--out", str(out), "--seconds", "24"])
        finally:
            server.shutdown()
            thread.join()
    result = json.loads(out.read_text())
    assert code == 0 and result["status"] == "pass"
    assert [s["slots"] for s in result["steps"]] == [4, 8, 16]
    for step in result["steps"]:
        assert step["admissions"] == step["chats"] == step["slots"] * 3
        assert step["hot_to_cool"] == 0.5
        assert step["cool"]["peak_active"] == step["slots"]
        assert step["peak_gpu_c"] == 85 and step["peak_cpu_c"] == 78
        assert step["peak_fan_rpm"] == 1900 and step["peak_nvidia_fan_pct"] == 70


@pytest.mark.parametrize("reading,reason", [
    ({**COOL, "fan_rpm": None, "nvidia_fan_pct": None}, "no hwmon fan"),
    ({**COOL, "cpu_c": None, "gpu_c": None}, "no CPU or GPU"),
    ({**COOL, "cpu_c": 95}, "safety stop"),
    ({**COOL, "gpu_c": 90}, "safety stop"),
])
def test_preflight_refuses_unsafe_or_unmeasured_load(monkeypatch, tmp_path, reading, reason):
    post = Mock()
    monkeypatch.setattr(bench, "_post", post)
    monkeypatch.setattr(thermal, "sensors", lambda: reading)
    out = tmp_path / "report.json"
    assert thermal.main(["--model", "test-model", "--out", str(out)]) == 1
    assert reason in json.loads(out.read_text())["steps"][0]["error"]
    post.assert_not_called()


@pytest.mark.parametrize("fault", ["lost sensor", "overheat", "no usage", "reset", "counter mismatch"])
def test_unsafe_step_aborts_before_next_width(monkeypatch, tmp_path, fault):
    started = threading.Event()
    release = threading.Event()

    def post(*args):
        started.set()
        if fault == "reset":
            raise ConnectionResetError("test reset")
        if fault == "no usage":
            return {"choices": [{"message": {"content": "not a measured token"}}]}
        assert release.wait(5)
        time.sleep(0.01)
        return {"usage": {"completion_tokens": 10}}

    def probe():
        if started.is_set():
            release.set()
            if fault == "overheat":
                return {**HOT, "cpu_c": 96}
            if fault == "lost sensor":
                return {**HOT, "fan_rpm": None}
        return COOL

    monkeypatch.setattr(bench, "_post", post)
    monkeypatch.setattr(thermal, "telemetry", lambda door: IDLE)
    monkeypatch.setattr(thermal, "sensors", probe)
    monkeypatch.setattr(thermal, "POLL_S", 0.01)
    out = tmp_path / "report.json"
    assert thermal.main(["--model", "test-model", "--seconds", "1", "--out", str(out)]) == 1
    result = json.loads(out.read_text())
    assert started.is_set() and result["status"] == "aborted" and len(result["steps"]) == 1
    error = result["steps"][0]["error"]
    assert {"lost sensor": "lost fan_rpm", "overheat": "safety stop", "no usage": "output tokens",
            "reset": "test reset", "counter mismatch": "counters disagree"}[fault] in error


@pytest.mark.parametrize("status", ["fail", "inconclusive"])
def test_one_unproven_width_cannot_pass_the_sweep(monkeypatch, tmp_path, status):
    def run(args, step, limits):
        step["status"] = status if step["slots"] == 8 else "pass"

    monkeypatch.setattr(thermal, "run_step", run)
    out = tmp_path / "report.json"
    assert thermal.main(["--model", "test-model", "--out", str(out)]) == 1
    result = json.loads(out.read_text())
    assert result["status"] == status and len(result["steps"]) == 3


def test_hot_start_waits_without_submitting_work(monkeypatch, tmp_path):
    monkeypatch.setattr(thermal, "sensors", lambda: HOT)
    monkeypatch.setattr(bench, "COOLDOWN_CAP_S", 0)
    post = Mock()
    monkeypatch.setattr(bench, "_post", post)
    out = tmp_path / "report.json"
    assert thermal.main(["--model", "test-model", "--out", str(out)]) == 1
    assert "still hot" in json.loads(out.read_text())["steps"][0]["error"]
    post.assert_not_called()
