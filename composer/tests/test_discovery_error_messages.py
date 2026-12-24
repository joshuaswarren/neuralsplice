"""The lines a person reads when discovery or the host probe fails.

Every case here is a message the code already writes and no test held: the cold-start snapshot line, the two
refusals of `bench_engine`, a peer that cannot be reached, a reply that is not an object or not HTTP at all, and
the notes a host probe leaves when a tool times out, exits non-zero or answers something unparseable.

No hardware: a fake `get`, a fake command runner, a fake `urlopen`, and one loopback port that is closed. Nothing
here reads a GPU, a driver or a network beyond 127.0.0.1.
"""
import http.client
import socket
import subprocess
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

import pytest

from hccomposer import discovery, hardware
from hccomposer.hardware import HostInventory

NOW = lambda: datetime(2026, 12, 24, tzinfo=UTC)  # noqa: E731
HOST = HostInventory(
    hostname="test-host", os="linux", os_release="7.0", machine="aarch64", cpu_model="Test SoC",
    cpu_count=8, ram_bytes=32 << 30, accelerators=(), notes=(), probed_at="2026-12-24T00:00:00+00:00",
)
ENGINE = discovery.DiscoveredEngine(
    "http://127.0.0.1:9", "openai", ("m",), True, 0.01, "2026-12-24T00:00:00+00:00")


class _Reply:
    def __init__(self, body: bytes):
        self._body = body
        self.headers: dict[str, str] = {}

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_Reply":
        return self

    def __exit__(self, *exc: object) -> bool:
        return False


def _models_only(url: str, timeout_s: float) -> dict:
    if url.endswith("/v1/models"):
        return {"data": [{"id": "m"}]}
    raise OSError(f"no such endpoint: {url}")


def _closed_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_a_cold_reader_is_told_where_the_snapshot_should_be_and_how_to_make_one(tmp_path: Path):
    path = tmp_path / "topology.json"
    with pytest.raises(FileNotFoundError) as failed:
        discovery.TopologyStore(path).load()
    message = str(failed.value)
    assert str(path) in message
    assert "`splice up`" in message and "`splice discover`" in message
    assert failed.value.__cause__ is None and failed.value.__suppress_context__, "no inner traceback to read"


def test_bench_refuses_an_unhealthy_engine_and_names_it():
    dead = discovery.DiscoveredEngine(
        ENGINE.url, "openai", ("m",), False, None, "2026-12-24T00:00:00+00:00", "URLError: refused")
    with pytest.raises(ValueError) as failed:
        discovery.bench_engine(dead, (128,), clock=time.perf_counter, nonce=lambda: "0")
    assert str(failed.value) == f"cannot bench unhealthy engine {ENGINE.url}"


def test_bench_refuses_an_engine_that_advertises_no_models_and_names_it():
    empty = discovery.DiscoveredEngine(ENGINE.url, "openai", (), True, 0.01, "2026-12-24T00:00:00+00:00")
    with pytest.raises(ValueError) as failed:
        discovery.bench_engine(empty, (128,), clock=time.perf_counter, nonce=lambda: "0")
    assert str(failed.value) == f"{ENGINE.url} advertises no models to bench"


def test_a_peer_that_cannot_be_reached_costs_its_link_and_nothing_else():
    snapshot = discovery.discover(
        (ENGINE.url,), peers=("127.0.0.1",), peer_port=_closed_port(), get=_models_only,
        clock=time.perf_counter, nonce=lambda: "0", now=NOW, host=HOST)
    assert snapshot.links == (), "a dead peer must not become a link"
    assert [engine.url for engine in snapshot.engines] == [ENGINE.url], "the engine that answered stays"
    assert snapshot.healthy_engines(), "a dead peer must not take the engines down with it"


def test_a_json_reply_that_is_not_an_object_names_the_url(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", lambda request, timeout: _Reply(b"[1, 2]"))
    with pytest.raises(ValueError) as failed:
        discovery._get_json("http://127.0.0.1:9/v1/models", 1.0)
    assert str(failed.value) == "http://127.0.0.1:9/v1/models answered JSON that is not an object"


def test_a_reply_that_is_not_http_names_the_url(monkeypatch):
    def cut(request, timeout):
        raise http.client.HTTPException("bad status line")

    monkeypatch.setattr(urllib.request, "urlopen", cut)
    with pytest.raises(OSError) as failed:
        discovery._get_json("http://127.0.0.1:9/v1/models", 1.0)
    assert str(failed.value).startswith("the reply from http://127.0.0.1:9/v1/models failed: ")
    assert isinstance(failed.value.__cause__, http.client.HTTPException)


def _runner(behaviour: dict):
    def run(argv):
        action = behaviour[argv[0]]
        if action == "timeout":
            raise subprocess.TimeoutExpired(argv, 5.0)
        if action == "exit":
            raise subprocess.CalledProcessError(9, argv)
        raise FileNotFoundError(argv[0])

    return run


def test_a_tool_that_times_out_or_exits_nonzero_is_a_note(tmp_path: Path):
    inventory = hardware.probe_host(
        system="linux", root=tmp_path,
        run=_runner({"nvidia-smi": "timeout", "vulkaninfo": "exit"}))
    assert "nvidia-smi: timed out" in inventory.notes
    assert "vulkaninfo: exit 9" in inventory.notes
    assert inventory.accelerators == ()


def test_a_ledger_that_never_stops_losing_files_to_another_process_gives_up(tmp_path: Path, monkeypatch):
    """The parity ledger retries a mid-scan prune ten times and then raises: a pass must never be shown for a
    failure that another process deleted while it was being read."""
    from hccomposer import parity

    directory = tmp_path / "receipts"
    directory.mkdir()
    (directory / ("0" * 64 + ".json")).write_bytes(b"{}")
    attempts = []

    def pruned(self):
        attempts.append(self)
        raise FileNotFoundError(self)

    monkeypatch.setattr(Path, "read_bytes", pruned)
    with pytest.raises(FileNotFoundError):
        parity.ParityLedger(directory).load()
    assert len(attempts) == 10, "ten tries, then the loss is reported instead of hidden"


def test_unparseable_system_profiler_output_is_a_note(tmp_path: Path):
    def run(argv):
        if argv[0] == "system_profiler":
            return "not json at all"
        raise FileNotFoundError(argv[0])

    inventory = hardware.probe_host(system="darwin", root=tmp_path, run=run)
    assert "system_profiler: unparseable output" in inventory.notes
    assert inventory.accelerators == ()


