"""tools/bench_slot_throughput.py: its arithmetic, its sensors, and the whole sweep over loopback.

The end-to-end cases run the tool against a stand-in engine that answers in
OpenAI's shape, so the sweep is exercised through real HTTP and real threads.
Nothing here claims a GPU or a temperature: the fake host has neither, and the
tests assert that the tool reports that absence rather than inventing a number.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from unittest.mock import Mock, call

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bench_slot_throughput as bench

# --- throughput arithmetic ---------------------------------------------------


def test_throughput_is_the_sum_across_slots_over_the_wall_time():
    # 4 slots each returning 25 tokens in 2 s is 100 tokens / 2 s, not 25/2.
    assert bench.tokens_per_second(100, 2.0) == 50.0


@pytest.mark.parametrize("tokens, seconds", [(0, 1.0), (10, 0.0), (10, -1.0), (-1, 2.0)])
def test_throughput_is_none_rather_than_a_number_it_cannot_compute(tokens: int, seconds: float):
    assert bench.tokens_per_second(tokens, seconds) is None


def test_peak_throughput_wins_and_a_slower_step_marks_the_saturation_point():
    steps = [
        {"slots": 4, "tokens_per_second": 40.0},
        {"slots": 8, "tokens_per_second": 70.0},
        {"slots": 16, "tokens_per_second": 61.0},
    ]
    assert bench.verdict(steps) == {
        "best_slots": 8, "best_tokens_per_second": 70.0, "saturates_at": 16, "steps_measured": 3,
    }


def test_a_sweep_that_keeps_scaling_names_no_saturation_point():
    steps = [{"slots": 4, "tokens_per_second": 10.0}, {"slots": 8, "tokens_per_second": 20.0},
             {"slots": 16, "tokens_per_second": 30.0}]
    summary = bench.verdict(steps)
    assert summary["saturates_at"] is None and summary["best_slots"] == 16


def test_equal_throughput_is_not_called_saturation():
    # Plateau is not regression: 8 matching 4 must not be reported as "slower than 4".
    steps = [{"slots": 4, "tokens_per_second": 30.0}, {"slots": 8, "tokens_per_second": 30.0}]
    assert bench.verdict(steps)["saturates_at"] is None


def test_a_sweep_that_measured_nothing_claims_nothing():
    steps = [{"slots": 4, "tokens_per_second": None, "ok": 0}, {"slots": 8, "tokens_per_second": None, "ok": 0}]
    assert bench.verdict(steps) == {
        "best_slots": None, "best_tokens_per_second": None, "saturates_at": None, "steps_measured": 0,
    }


# --- sensors -----------------------------------------------------------------


def _hwmon(root: Path, name: str, temps: dict[str, int]) -> None:
    driver = root / f"hwmon{len(list(root.glob('hwmon*')))}"
    driver.mkdir(parents=True)
    (driver / "name").write_text(f"{name}\n", encoding="utf-8")
    for entry, milli in temps.items():
        (driver / entry).write_text(f"{milli}\n", encoding="utf-8")


def test_the_cpu_reading_is_the_hottest_cpu_die_and_ignores_a_nvme(tmp_path: Path):
    """The NVMe sits in the same hwmon tree and must never be reported as the CPU."""
    _hwmon(tmp_path, "nvme", {"temp1_input": 92_000})
    _hwmon(tmp_path, "k10temp", {"temp1_input": 41_500, "temp3_input": 47_250})
    reading = bench.cpu_sensor(tmp_path)
    assert reading.celsius == 47.25 and reading.source == "hwmon:k10temp"


def test_no_cpu_sensor_is_absent_rather_than_zero(tmp_path: Path):
    _hwmon(tmp_path, "nvme", {"temp1_input": 50_000})
    reading = bench.cpu_sensor(tmp_path)
    assert reading.celsius is None and reading.source == "unavailable"


def test_a_driver_reporting_zero_for_an_absent_die_is_not_a_reading(tmp_path: Path):
    _hwmon(tmp_path, "k10temp", {"temp1_input": 0, "temp3_input": 55_000})
    assert bench.cpu_sensor(tmp_path).celsius == 55.0


def test_a_malformed_temp_entry_does_not_become_a_number(tmp_path: Path):
    _hwmon(tmp_path, "coretemp", {"temp1_input": 61_000})
    (tmp_path / "hwmon0" / "temp2_input").write_text("not a number\n", encoding="utf-8")
    assert bench.cpu_sensor(tmp_path).celsius == 61.0


def test_a_failing_probe_is_recorded_as_absent_instead_of_raising():
    def broken() -> bench.Reading:
        raise OSError("sensor went away")

    assert bench.sample(broken) == bench.Reading(None, "unavailable")


def test_a_gpu_peak_is_the_hottest_of_several_cards(monkeypatch: pytest.MonkeyPatch):
    done = subprocess.CompletedProcess(args=[], returncode=0, stdout="48\n71\n", stderr="")

    def fake_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return done

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    assert bench.gpu_sensor() == bench.Reading(71.0, "nvidia-smi")


def test_no_nvidia_smi_means_no_gpu_reading(monkeypatch: pytest.MonkeyPatch):
    def fake_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    assert bench.gpu_sensor() == bench.Reading(None, "unavailable")


def test_a_failed_nvidia_smi_invocation_is_not_a_zero_degree_gpu(monkeypatch: pytest.MonkeyPatch):
    done = subprocess.CompletedProcess(args=[], returncode=9, stdout="0\n", stderr="driver mismatch")

    def fake_run(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return done

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    assert bench.gpu_sensor().celsius is None


# --- cooling between steps ---------------------------------------------------


def test_a_die_at_or_below_its_baseline_does_not_wait():
    slept: list[float] = []
    assert bench.cooled_to(50.0, lambda: bench.Reading(49.0, "hwmon:k10temp"),
                           sleep=slept.append) == "cool"
    assert slept == []


def test_a_die_within_the_margin_counts_as_cooled():
    slept: list[float] = []
    assert bench.cooled_to(50.0, lambda: bench.Reading(51.5, "hwmon:k10temp"),
                           sleep=slept.append) == "cool"
    assert slept == []


def test_a_hot_die_is_waited_on_until_it_sheds_the_last_steps_heat():
    """70 -> 66 -> 55 are all more than 2 C over the 50 C baseline; 51 is inside it."""
    readings = iter([70.0, 66.0, 55.0, 51.0])
    slept: list[float] = []
    verdict_word = bench.cooled_to(50.0, lambda: bench.Reading(next(readings), "hwmon:k10temp"),
                                   sleep=slept.append, poll_s=0.5)
    assert verdict_word == "cooled in 1.5s", "the run recorded a wait it did not do"
    assert len(slept) == 3


def test_a_die_that_never_sheds_heat_is_bounded_and_says_so():
    slept: list[float] = []
    word = bench.cooled_to(40.0, lambda: bench.Reading(90.0, "hwmon:k10temp"),
                           sleep=slept.append, poll_s=0.5, cap_s=2.0)
    assert word == "still warm after 2s"
    assert len(slept) == 4


def test_no_cpu_sensor_never_invents_a_wait():
    slept: list[float] = []
    assert bench.cooled_to(None, lambda: bench.Reading(None, "unavailable"),
                           sleep=slept.append) == "no-sensor"
    assert slept == []


@pytest.mark.parametrize("cooldown, waits", [(0.5, [call.sleep(0.5)]), (0, [])])
def test_slot_count_waits_once_before_capturing_thermal_state(
    monkeypatch: pytest.MonkeyPatch, cooldown: float, waits: list,
):
    timeline = Mock()
    timeline.cooled_to.return_value = "no-sensor"
    timeline.throttle_state.return_value = "nominal"
    monkeypatch.setattr(bench.time, "sleep", timeline.sleep)
    monkeypatch.setattr(bench, "cooled_to", timeline.cooled_to)
    monkeypatch.setattr(bench, "throttle_state", timeline.throttle_state)
    monkeypatch.setattr(bench, "_post", Mock(return_value={"usage": {"completion_tokens": 2}}))

    def sensor() -> bench.Reading:
        return bench.Reading(None, "unavailable")

    step = bench.run_slot_count(
        "http://127.0.0.1", "model", slots=1, requests=1,
        max_tokens=2, timeout=1, cooldown=cooldown, cpu=sensor, gpu=sensor,
    )

    assert timeline.mock_calls == [*waits, call.cooled_to(None, sensor), call.throttle_state()]
    assert (step["cooling"], step["thermal_state_at_start"]) == ("no-sensor", "nominal")


def test_each_step_records_the_thermal_state_it_actually_began_in(engine: str, tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bench, "throttle_state", lambda: "nominal")
    out = tmp_path / "r.json"
    assert bench.main(["--door", engine, "--slots", "4,8", "--requests", "4", "--max-tokens", "2",
                       "--cooldown", "0", "--out", str(out)]) == 0
    steps = json.loads(out.read_text(encoding="utf-8"))["steps"]
    assert [step["thermal_state_at_start"] for step in steps] == ["nominal", "nominal"]
    assert all("cooling" in step for step in steps)


# --- the sweep over real HTTP ------------------------------------------------


class _Engine(BaseHTTPRequestHandler):
    """A stand-in chat engine: `tokens_per_chat` completion tokens, and it counts calls."""

    tokens_per_chat = 5
    calls = 0
    lock = threading.Lock()
    in_flight = 0
    peak = 0

    def do_GET(self) -> None:
        self._reply({"data": [{"id": "stand-in/model"}]})

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        with self.lock:
            type(self).calls += 1
            type(self).in_flight += 1
            type(self).peak = max(type(self).peak, type(self).in_flight)
        try:
            # Hold briefly so concurrent slots really overlap.
            time.sleep(0.02)
            self._reply({
                "choices": [{"message": {"role": "assistant", "content": "x" * self.tokens_per_chat}}],
                "usage": {"completion_tokens": body.get("max_tokens", self.tokens_per_chat)},
            })
        finally:
            with self.lock:
                type(self).in_flight -= 1

    def _reply(self, payload: dict[str, Any]) -> None:
        data = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def engine():
    _Engine.calls, _Engine.in_flight, _Engine.peak = 0, 0, 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Engine)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_the_sweep_runs_every_slot_count_and_attributes_tokens_by_usage(engine: str, tmp_path: Path):
    out = tmp_path / "slot-throughput.json"
    code = bench.main(["--door", engine, "--slots", "4,8", "--requests", "8", "--max-tokens", "7",
                       "--cooldown", "0", "--out", str(out)])
    assert code == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert [step["slots"] for step in result["steps"]] == [4, 8]
    # 8 chats x 7 tokens per step, counted from usage, not from the stub's text.
    assert [step["tokens"] for step in result["steps"]] == [56, 56]
    assert all(step["ok"] == 8 and step["failed"] == 0 for step in result["steps"])
    assert all(step["tokens_per_second"] > 0 for step in result["steps"])
    assert result["model"] == "stand-in/model"
    assert _Engine.calls == 16


def test_the_sweep_actually_runs_slots_concurrently(engine: str, tmp_path: Path):
    """The point of the tool: N slots in flight at once, not N requests in a row."""
    code = bench.main(["--door", engine, "--slots", "8", "--requests", "8", "--max-tokens", "2",
                       "--cooldown", "0", "--out", str(tmp_path / "r.json")])
    assert code == 0
    assert _Engine.peak >= 2, "the sweep serialized its slots"


def test_a_host_with_no_sensors_reports_null_peaks_not_zero(engine: str, tmp_path: Path):
    out = tmp_path / "r.json"
    code = bench.main(["--door", engine, "--slots", "4", "--requests", "4", "--max-tokens", "2",
                       "--cooldown", "0", "--out", str(out)])
    result = json.loads(out.read_text(encoding="utf-8"))
    step = result["steps"][0]
    if result["temperatures"]["cpu"]["source"] == "unavailable":
        assert step["peak_cpu_c"] is None
    if result["temperatures"]["gpu"]["source"] == "unavailable":
        assert step["peak_gpu_c"] is None
    assert code == 0


def test_a_warm_host_refuses_to_call_itself_a_cool_baseline(engine: str, monkeypatch, tmp_path: Path):
    monkeypatch.setattr(bench, "throttle_state", lambda: "throttled")
    out = tmp_path / "r.json"
    assert bench.main(["--door", engine, "--slots", "4", "--requests", "2", "--cooldown", "0",
                       "--out", str(out)]) == 2
    assert not out.exists()


def test_allow_warm_records_the_state_it_ran_at(engine: str, monkeypatch, tmp_path: Path):
    monkeypatch.setattr(bench, "throttle_state", lambda: "throttled")
    out = tmp_path / "r.json"
    assert bench.main(["--door", engine, "--slots", "4", "--requests", "2", "--max-tokens", "2",
                       "--cooldown", "0", "--allow-warm", "--out", str(out)]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["thermal_state_at_start"] == "throttled" and result["require_cool"] is False


def test_a_dead_door_fails_instead_of_reporting_zero_throughput(tmp_path: Path):
    assert bench.main(["--door", "http://127.0.0.1:9", "--slots", "4", "--requests", "1",
                       "--cooldown", "0", "--out", str(tmp_path / "r.json")]) == 1


def test_an_engine_that_rejects_every_chat_is_a_failed_step(engine: str, monkeypatch, tmp_path: Path):
    def refuse(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise OSError("connection reset")

    monkeypatch.setattr(bench, "_post", refuse)
    out = tmp_path / "r.json"
    code = bench.main(["--door", engine, "--slots", "4", "--requests", "4", "--cooldown", "0",
                       "--out", str(out)])
    assert code == 1
    step = json.loads(out.read_text(encoding="utf-8"))["steps"][0]
    assert step["ok"] == 0 and step["failed"] == 4 and step["tokens_per_second"] is None


def test_the_render_never_prints_an_empty_saturation_point(tmp_path: Path):
    """A sweep that kept scaling must say so; "stopped at None slots" is not a sentence."""
    result = {
        "host": {"system": "Linux", "machine": "x86_64"}, "door": "http://127.0.0.1:1",
        "model": "m", "requests": 4, "max_tokens": 8, "thermal_state_at_start": "nominal",
        "require_cool": True, "commit": "0" * 40, "created_at": "2026-12-29T00:00:00+00:00",
        "temperatures": {"cpu": {"source": "hwmon:k10temp", "at_start_c": 40.0},
                         "gpu": {"source": "unavailable", "at_start_c": None}},
        "summary": bench.verdict([{"slots": 4, "tokens_per_second": 10.0},
                                  {"slots": 8, "tokens_per_second": 20.0}]),
        "steps": [{"slots": 4, "tokens": 40, "wall_s": 4.0, "tokens_per_second": 10.0,
                   "peak_cpu_c": 41.0, "peak_gpu_c": None, "failed": 0},
                  {"slots": 8, "tokens": 80, "wall_s": 4.0, "tokens_per_second": 20.0,
                   "peak_cpu_c": 42.0, "peak_gpu_c": None, "failed": 0}],
        "notes": [],
    }
    text = bench.render(result)
    assert "None slots" not in text
    assert "still rising" in text and "20.00 tokens/s at 8 slots" in text


def test_the_render_makes_an_absent_sensor_obvious(engine: str, tmp_path: Path):
    out = tmp_path / "r.json"
    bench.main(["--door", engine, "--slots", "4", "--requests", "4", "--max-tokens", "2",
                "--cooldown", "0", "--out", str(out)])
    text = bench.render(json.loads(out.read_text(encoding="utf-8")))
    assert "| Slots | Tokens |" in text and "| 4 |" in text
    if "unavailable" in text:
        assert "not cool" in text
    assert "not a product guarantee" in text
