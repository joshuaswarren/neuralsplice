"""Compact startup deadlines on fixture files and a virtual clock, no engine or GPU."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from layersplice import splice_cli

GIB = 1 << 30
COMPACT_PLE_BYTES = int(20.27 * GIB)


def sparse(path, size):
    # Only the reported length matters for the readiness policy; allocate no data blocks.
    with path.open("wb") as out:
        out.truncate(size)
    return path


@pytest.fixture
def compact(tmp_path, monkeypatch):
    pack = tmp_path / "Qwen4-35B-A3B-Compact.strata"
    pack.write_bytes(b"STRATA\0\1" + bytes(64))
    monkeypatch.setenv("SPLICE_CORE_BIN", sys.executable)
    monkeypatch.setenv("SPLICE_NO_PERSIST", "1")
    monkeypatch.delenv("LS_STRATA_PLE_GGUF", raising=False)
    monkeypatch.delenv("LS_PLE_PREWARM", raising=False)
    monkeypatch.setattr(splice_cli.auto_router, "probe_engines", lambda: {
        "strata-q4": {"spawnable": True, "verify": True, "binary": sys.executable},
    })
    monkeypatch.setattr(splice_cli.gpu_budget, "probe_vram_bytes", lambda: None)
    return pack


def dry_run(capsys, pack, *args):
    assert splice_cli.main(["serve", "--model", str(pack), "--no-tokenizer", "--dry-run", *args]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["plan"]["stages"][0]["engine"] == "strata-q4"
    door = result["door"]
    return float(door[door.index("--respawn-wait") + 1]), result.get("worker_ready_wait")


def test_compact_cold_start_and_replacement_share_the_extended_defaults(compact, capsys):
    sparse(compact.with_name("ple-q8_0.gguf"), COMPACT_PLE_BYTES)
    assert dry_run(capsys, compact) == (300, 300)


def test_cold_expert_load_has_a_floor_even_without_a_visible_sidecar(compact, capsys):
    assert dry_run(capsys, compact) == (300, 300)


def test_cold_experts_and_ple_consume_the_same_deadline(compact, capsys):
    with compact.open("r+b") as pack:
        pack.truncate(16 * GIB)
    sparse(compact.with_name("ple-q8_0.gguf"), COMPACT_PLE_BYTES)
    # 120 s + ceil((16 + 20.27) GiB / 128 MiB/s), including respawn.
    assert dry_run(capsys, compact) == (411, 411)


def test_ple_size_scales_the_budget_and_the_worker_sibling_priority_is_used(compact, capsys):
    # The native worker searches for q8_0 before q8, not by file size or label order.
    sparse(compact.with_name("a-ple-q8.gguf"), 96 * GIB)
    sparse(compact.with_name("z-PLE-Q8_0.GGUF"), 64 * GIB)
    assert dry_run(capsys, compact) == (633, 633)  # 64 GiB plus the pack header, rounded up


def test_automatic_budget_is_bounded(compact, capsys):
    sparse(compact.with_name("ple-q8_0.gguf"), 256 * GIB)
    assert dry_run(capsys, compact) == (1800, 1800)


def test_environment_ple_path_takes_priority_over_siblings(compact, capsys, monkeypatch, tmp_path):
    sparse(compact.with_name("ple-q8_0.gguf"), 64 * GIB)
    chosen = sparse(tmp_path / "selected PLE table.gguf", 32 * GIB)
    monkeypatch.setenv("LS_STRATA_PLE_GGUF", str(chosen))
    assert dry_run(capsys, compact) == (377, 377)


@pytest.mark.parametrize("mode,expected", [("ram", 32 * GIB), ("mmap", 32 * GIB), ("direct", 0)])
def test_worker_args_take_priority_and_direct_io_does_not_prefault(compact, monkeypatch, tmp_path, mode, expected):
    sparse(compact.with_name("ple-q8_0.gguf"), 64 * GIB)
    inherited = sparse(tmp_path / "inherited.gguf", 16 * GIB)
    configured = sparse(tmp_path / "configured.gguf", 32 * GIB)
    monkeypatch.setenv("LS_STRATA_PLE_GGUF", str(inherited))
    stage = {"engine": "strata-q4", "model": str(compact),
             "argv": ["stub", "--ple-gguf", str(configured), "--ple-io", mode]}
    assert splice_cli._strata_ple_bytes(stage) == expected


@pytest.mark.parametrize("flags,expected", [
    (["--ready-wait", "90"], (90, 90)),
    (["--respawn-wait", "45"], (45, 300)),
    (["--ready-wait", "400", "--respawn-wait", "45"], (45, 400)),
])
def test_operator_overrides_win_independently(compact, capsys, flags, expected):
    sparse(compact.with_name("ple-q8_0.gguf"), COMPACT_PLE_BYTES)
    assert dry_run(capsys, compact, *flags) == expected


@pytest.mark.parametrize("outcome,exit_code", [("ready", None), ("crash", -11), ("exit", 0), ("stall", None)])
def test_extended_startup_still_observes_exit_and_has_a_deadline(
        compact, tmp_path, capsys, monkeypatch, outcome, exit_code):
    sparse(compact.with_name("ple-q8_0.gguf"), COMPACT_PLE_BYTES)
    _, wait = dry_run(capsys, compact)
    assert wait == 300
    ready = tmp_path / "stage0.ready"
    events = iter([135, 185] if outcome == "ready" else [2] if exit_code is not None else [135, 300])
    clock = SimpleNamespace(now=0)
    cleaned = []

    def advance(seconds):
        if clock.now == 0:  # the launcher gives the door a short startup delay
            clock.now += seconds
            return
        elapsed = next(events)
        clock.now = 0.5 + elapsed
        if outcome == "ready" and elapsed == 185:
            ready.touch()  # the actual readiness marker comes after the page-in

    class Worker:
        pid = 42
        returncode = None

        def poll(self):
            if exit_code is not None and clock.now >= 2.5:
                self.returncode = exit_code
            return self.returncode

    def spawn(kids, name, _argv, _env=None, *, ready_file="", **_kwargs):
        proc = Worker() if name == "stage0" else SimpleNamespace(poll=lambda: None)
        kids.procs[name] = proc
        kids.ready[name] = ready_file
        return proc

    def profile(_core, _probe, timeout, _mode):
        assert timeout == 120  # only worker readiness gets a larger budget
        return "profile ran"

    monkeypatch.setattr(splice_cli, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=advance))
    monkeypatch.setattr(splice_cli.Children, "spawn", spawn)
    monkeypatch.setattr(splice_cli.Children, "stop_all", lambda kids: cleaned.append(list(kids.procs)))
    monkeypatch.setattr(splice_cli, "_run_log_dir", lambda _session: str(tmp_path))
    monkeypatch.setattr(splice_cli, "profile_http", profile)
    plan = {"session": f"compact-fixture-{outcome}-{tmp_path.name}", "stages": [
        {"model": str(compact), "engine": "strata-q4", "argv": ["stub"], "ready_file": str(ready)},
    ]}
    args = SimpleNamespace(ready_wait=120, worker_ready_wait=wait)
    result = splice_cli.run_plan(args, None, SimpleNamespace(mode="monolith"), plan, ["stub"], {},
                                 None, None, None, probe=1)
    assert cleaned == [["door", "stage0"]]
    if outcome == "ready":
        assert result == "profile ran" and clock.now == 185.5
    elif outcome == "stall":
        assert result == 1 and clock.now == 300.5
        assert "stage0 never became ready" in capsys.readouterr().err
    else:
        assert result == 1 and clock.now == 2.5
        assert f"stage0 exited rc={exit_code} before ready" in capsys.readouterr().err
