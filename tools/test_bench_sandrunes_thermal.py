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


def test_sustained_gate_records_per_slot_peak_temps_and_passes_at_or_above_90pct():
    limits = {"cpu_c": 90, "gpu_c": 85}
    samples = [
        thermal.Sample(0.0, 58.0, 48.0, 1100, 30.0, "nominal"),
        thermal.Sample(60.0, 60.0, 50.0, 1200, 35.0, "nominal"),
        thermal.Sample(180.0, 74.0, 68.0, 1600, 50.0, "nominal"),
        thermal.Sample(290.0, 82.0, 79.0, 1800, 60.0, "nominal"),
    ]
    # Slots 0..2 stay at 95%; slot 3 hits exact 90.0% at peak temp and must still pass.
    healthy = [Chat(0, 100, 1000), Chat(100, 200, 950), Chat(200, 300, 950)]
    boundary = [Chat(0, 100, 1000), Chat(100, 200, 950), Chat(200, 300, 900)]
    result = thermal.evaluate_sustained_slots(
        samples, [healthy, healthy, healthy, boundary], limits, deadline=300.0, peak_active=4
    )
    assert result["status"] == "pass"
    assert result["throttled_slots"] == []
    assert result["degraded_slots"] == []
    assert len(result["per_slot"]) == 4
    for idx, slot in enumerate(result["per_slot"]):
        assert slot["slot"] == idx
        assert slot["peak_cpu_c"] == 82.0
        assert slot["peak_gpu_c"] == 79.0
        assert slot["min_cpu_c"] == 58.0
        assert slot["min_gpu_c"] == 48.0
        assert slot["baseline_tokens_per_second"] == pytest.approx(10.0)
        assert slot["throttle_exceeded"] is False
        assert slot["status"] == "pass"
        assert slot["failures"] == []
    assert result["per_slot"][3]["min_throughput_ratio"] == pytest.approx(0.90)


def test_sustained_gate_fails_when_any_slot_drops_below_90pct_of_lowest_temp_baseline():
    limits = {"cpu_c": 90, "gpu_c": 85}
    samples = [
        thermal.Sample(0.0, 58.0, 48.0, None, None, "nominal"),
        thermal.Sample(120.0, 59.0, 49.0, None, None, "nominal"),
        thermal.Sample(250.0, 78.0, 74.0, None, None, "nominal"),
    ]
    # Even though slot 3 ran 240s cool at 10 tok/s (so overall avg is 9.78 tok/s > 90%),
    # its peak-temp window drops to 8.9 tok/s (<90% of lowest-temp baseline) and must fail.
    steady = [Chat(0, 120, 1200), Chat(120, 240, 1200), Chat(240, 300, 600)]
    degraded = [Chat(0, 120, 1200), Chat(120, 240, 1200), Chat(240, 300, 534)]
    result = thermal.evaluate_sustained_slots(
        samples, [steady, steady, steady, degraded], limits, deadline=300.0, peak_active=4
    )
    assert result["status"] == "fail"
    assert result["throttled_slots"] == []
    assert result["degraded_slots"] == [3]
    assert result["per_slot"][3]["status"] == "fail"
    assert result["per_slot"][3]["failures"] == ["throughput_below_90pct_baseline"]
    assert result["per_slot"][3]["min_throughput_ratio"] == pytest.approx(0.89)
    assert all(s["status"] == "pass" for s in result["per_slot"][:3])


@pytest.mark.parametrize(
    "hot_sample",
    [
        thermal.Sample(250.0, 90.0, 70.0, None, None, "nominal"),
        thermal.Sample(250.0, 75.0, 85.0, None, None, "nominal"),
        thermal.Sample(250.0, 72.0, 68.0, None, None, "throttled"),
    ],
)
def test_sustained_gate_fails_when_any_slot_exceeds_thermal_throttle_level(hot_sample):
    limits = {"cpu_c": 90, "gpu_c": 85}
    samples = [
        thermal.Sample(0.0, 58.0, 48.0, None, None, "nominal"),
        thermal.Sample(150.0, 65.0, 60.0, None, None, "nominal"),
        hot_sample,
    ]
    # Slot 0 finishes before the hot sample; slot 1 runs across the hot sample at 100% speed.
    early = [Chat(0, 100, 1000), Chat(100, 200, 1000)]
    spanning = [Chat(0, 150, 1500), Chat(150, 300, 1500)]
    result = thermal.evaluate_sustained_slots(
        samples, [early, spanning], limits, deadline=300.0, peak_active=2
    )
    assert result["status"] == "fail"
    assert result["throttled_slots"] == [1]
    assert result["per_slot"][0]["throttle_exceeded"] is False
    assert result["per_slot"][1]["throttle_exceeded"] is True
    assert "thermal_throttle_exceeded" in result["per_slot"][1]["failures"]


def test_sustained_gate_handles_skewed_cpu_and_gpu_minima():
    limits = {"cpu_c": 90, "gpu_c": 85}
    samples = [
        thermal.Sample(10.0, 55.0, 60.0, None, None, "nominal"),
        thermal.Sample(110.0, 76.0, 55.0, None, None, "nominal"),
    ]
    chats = [Chat(0, 100, 1000), Chat(100, 200, 950)]
    result = thermal.evaluate_sustained_slots(samples, [chats], limits, deadline=200.0, peak_active=1)
    assert result["status"] == "pass"
    assert result["per_slot"][0]["baseline_tokens_per_second"] == pytest.approx(10.0)


def test_sustained_gate_300s_sweep_over_http_and_render(monkeypatch, tmp_path):
    slots = SlotTelemetry()
    clock = SimpleNamespace(now=0.0, released=0.0, waiting=0)
    cv = threading.Condition()

    class Door(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/chat/completions"
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["model"] == "sandrunes-test" and body["stream"] is False
            with slots.admit("sandrunes") as usage, cv:
                start = clock.now
                clock.waiting += 1
                cv.notify_all()
                assert cv.wait_for(lambda: clock.released > start, timeout=5)
                usage.tokens = 1000
            self.reply({"usage": {"completion_tokens": 1000}})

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
        clock.now = 0.0
        ticks = iter([0.0, 100.0, 200.0, 300.0])

        def probe():
            tick = next(ticks, None)
            if tick:
                with cv:
                    assert cv.wait_for(lambda: clock.waiting == step["slots"], timeout=5)
                    clock.now = tick
            # Temperature rises below throttle (90/85), fan sensors absent.
            temp_delta = 18.0 if clock.now >= 200.0 else 0.0
            return {"cpu_c": 58.0 + temp_delta, "gpu_c": 48.0 + temp_delta, "fan_rpm": None, "nvidia_fan_pct": None}

        monkeypatch.setattr(thermal, "sensors", probe)
        return run_step(args, step, limits)

    monkeypatch.setattr(thermal, "run_step", clocked_step)
    monkeypatch.setattr(thermal, "device_thermal_state", lambda: "nominal")
    monkeypatch.setattr(thermal, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(thermal, "POLL_S", 0.01)
    monkeypatch.setattr(ThreadingHTTPServer, "request_queue_size", 64)
    out = tmp_path / "sustained.json"
    with ThreadingHTTPServer(("127.0.0.1", 0), Door) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            code = thermal.main([
                "--mode", "sustained-gate",
                "--door", f"http://127.0.0.1:{server.server_port}",
                "--model", "sandrunes-test",
                "--slots", "4,8,16",
                "--seconds", "300",
                "--out", str(out),
            ])
        finally:
            server.shutdown()
            thread.join()
    result = json.loads(out.read_text())
    assert code == 0 and result["status"] == "pass"
    assert result["mode"] == "sustained-gate"
    assert result["seconds"] == 300
    assert [s["slots"] for s in result["steps"]] == [4, 8, 16]
    for step in result["steps"]:
        assert step["status"] == "pass"
        assert step["admissions"] == step["chats"] == step["slots"] * 3
        assert step["reported_tokens"] == step["tokens"]
        assert len(step["per_slot"]) == step["slots"]
        assert all(s["peak_cpu_c"] == 76.0 and s["peak_gpu_c"] == 66.0 for s in step["per_slot"])
        assert all(s["min_throughput_ratio"] == pytest.approx(1.0) for s in step["per_slot"])
    markdown = thermal.render(result)
    assert "sustained-gate" in markdown and "PASS" in markdown and "76.0" in markdown and "66.0" in markdown
    assert thermal.main(["--render", str(out)]) == 0


def test_sustained_gate_http_exits_nonzero_on_throttle_breach(monkeypatch, tmp_path):
    slots = SlotTelemetry()
    clock = SimpleNamespace(now=0.0, released=0.0, waiting=0)
    cv = threading.Condition()

    class Door(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            with slots.admit("sandrunes") as usage, cv:
                start = clock.now
                clock.waiting += 1
                cv.notify_all()
                assert cv.wait_for(lambda: clock.released > start, timeout=5)
                usage.tokens = 500
            self.reply({"usage": {"completion_tokens": 500}})

        def do_GET(self):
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
        clock.now = 0.0
        ticks = iter([0.0, 150.0, 300.0])

        def probe():
            tick = next(ticks, None)
            if tick:
                with cv:
                    assert cv.wait_for(lambda: clock.waiting == step["slots"], timeout=5)
                    clock.now = tick
            # Second half breaches GPU throttle threshold (85 C) while staying below 90 C safety stop.
            return {"cpu_c": 75.0, "gpu_c": 85.0 if clock.now >= 150.0 else 55.0, "fan_rpm": None, "nvidia_fan_pct": None}

        monkeypatch.setattr(thermal, "sensors", probe)
        return run_step(args, step, limits)

    monkeypatch.setattr(thermal, "run_step", clocked_step)
    monkeypatch.setattr(thermal, "device_thermal_state", lambda: "nominal")
    monkeypatch.setattr(thermal, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(thermal, "POLL_S", 0.01)
    out = tmp_path / "throttled.json"
    with ThreadingHTTPServer(("127.0.0.1", 0), Door) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            code = thermal.main([
                "--mode", "sustained-gate",
                "--door", f"http://127.0.0.1:{server.server_port}",
                "--model", "sandrunes-test",
                "--slots", "4",
                "--seconds", "300",
                "--out", str(out),
            ])
        finally:
            server.shutdown()
            thread.join()
    result = json.loads(out.read_text())
    assert code == 1 and result["status"] == "fail"
    assert result["steps"][0]["throttled_slots"] == [0, 1, 2, 3]


def test_workflow_wires_300s_sandrunes_thermal_gate():
    workflow = (bench.REPO / ".github" / "workflows" / "slot-throughput-bench.yaml").read_text(encoding="utf-8")
    assert "sandrunes-thermal:" in workflow
    assert "--mode sustained-gate" in workflow
    assert 'default: "300"' in workflow
    assert "4,8,16" in workflow
    assert "tools/bench_sandrunes_thermal.py" in workflow


def test_sustained_gate_inconclusive_on_low_concurrency_and_fails_on_drain_only_slot():
    limits = {"cpu_c": 90, "gpu_c": 85}
    samples = [thermal.Sample(0.0, 60.0, 50.0, None, None, "nominal")]
    chats = [Chat(0, 100, 1000)]
    inconclusive = thermal.evaluate_sustained_slots(samples, [chats, chats], limits, deadline=100.0, peak_active=1)
    assert inconclusive["status"] == "inconclusive"
    assert "insufficient_concurrency" in inconclusive["failures"]
    drain_only = thermal.evaluate_sustained_slots(samples, [chats, [Chat(0, 150, 1000)]], limits, deadline=100.0, peak_active=2)
    assert drain_only["status"] == "fail"
    assert drain_only["per_slot"][1]["failures"] == ["no_in_window_chats"]


@pytest.mark.parametrize("bad_args", [["--slots", "0", "--model", "m", "--out", "x.json"], ["--slots", "abc", "--model", "m", "--out", "x.json"]])
def test_invalid_slots_argument_is_rejected(bad_args):
    with pytest.raises(SystemExit) as exc:
        thermal.main(bad_args)
    assert exc.value.code == 2
