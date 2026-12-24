"""`splice engines recommend`/`install` end to end: a probed host on Linux,
macOS or Windows classifies, ranks and resolves an install plan; a missing
tool or a failed install prints one clean line, never a traceback."""

import io
import json
import platform
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from hccomposer import cli, onboard, recommend
from hccomposer.hardware import Accelerator, HostInventory, NVIDIA_SMI_CC, NVIDIA_SMI_QUERY
from test_hardware import make_linux_base, make_pci_gpu, probe

NOW = "2026-12-20T00:00:00+00:00"

NVIDIA_SMI_ROWS = {
    ("nvidia-smi", *NVIDIA_SMI_QUERY):
        "00000000:01:00.0, NVIDIA GeForce RTX 3090, 24576, 535.104.05\n",
    ("nvidia-smi", *NVIDIA_SMI_CC): "00000000:01:00.0, 8.6\n",
}

DARWIN_PROFILER = json.dumps(
    {
        "SPDisplaysDataType": [
            {
                "_name": "Apple M4 Max",
                "sppci_model": "Apple M4 Max",
                "sppci_cores": "40",
                "spdisplays_mtlgpufamilysupport": "spdisplays_metal4",
                "spdisplays_vendor": "sppci_vendor_Apple",
            }
        ]
    }
)


def darwin_outputs(memsize: int) -> dict:
    return {
        ("sysctl", "-n", "machdep.cpu.brand_string"): "Apple M4 Max\n",
        ("sysctl", "-n", "hw.memsize"): f"{memsize}\n",
        ("sysctl", "-n", "hw.optional.arm64"): "1\n",
        ("system_profiler", "SPDisplaysDataType", "-json"): DARWIN_PROFILER,
    }


def probe_windows(tmp_path: Path, monkeypatch, outputs: dict) -> HostInventory:
    """A Windows inventory on a Linux test host: Win32 memory via a stubbed
    kernel32, the rest through the same fake command runner."""
    import ctypes

    def memory_status(ptr):
        fields = ctypes.cast(ptr, ctypes.POINTER(ctypes.c_uint64))
        fields[1], fields[2] = 64 << 30, 32 << 30
        return 1

    monkeypatch.setattr(
        ctypes, "windll",
        SimpleNamespace(kernel32=SimpleNamespace(GlobalMemoryStatusEx=memory_status)),
        raising=False,
    )
    monkeypatch.setattr(platform, "processor", lambda: "AMD Ryzen")
    return probe(tmp_path, outputs, "windows")


# ------------------------------------------------- probe -> classify -> rank ---

def test_linux_nvidia_probe_flows_into_a_resolvable_plan(tmp_path):
    make_linux_base(tmp_path)
    make_pci_gpu(tmp_path, "0000:01:00.0", "nvidia", vendor="0x10de", device="0x2204")
    inv = probe(tmp_path, dict(NVIDIA_SMI_ROWS))

    hw = recommend.classify_host(inv)
    assert (hw.cls, hw.isa) == ("nvidia-cuda", "sm_86")

    recs = recommend.recommendations(inv, [], "*")
    assert [r.engine for r in recs] == ["vllm", "sglang", "llamacpp"]
    for rec in recs:
        plan = recommend.plan_install(rec.engine)
        assert plan is not None and plan["engine"] == rec.engine


def test_windows_nvidia_probe_flows_into_the_same_cuda_plan(tmp_path, monkeypatch):
    inv = probe_windows(tmp_path, monkeypatch, dict(NVIDIA_SMI_ROWS))
    assert inv.os == "windows" and inv.ram_bytes == 64 << 30

    hw = recommend.classify_host(inv)
    assert hw.cls == "nvidia-cuda"

    recs = recommend.recommendations(inv, [], "*")
    # Linux-only engines (vLLM/SGLang) are OS-filtered on Windows: an
    # engine that cannot serve on this OS is never recommended.
    assert [r.engine for r in recs] == ["llamacpp"]
    assert all(recommend.plan_install(r.engine) is not None for r in recs)


def test_windows_cpu_only_still_gets_the_portable_baseline(tmp_path, monkeypatch):
    inv = probe_windows(tmp_path, monkeypatch, {})
    hw = recommend.classify_host(inv)
    assert hw.cls == "cpu"

    recs = recommend.recommendations(inv, [], "*")
    assert [r.engine for r in recs] == ["llamacpp"]
    plan = recommend.plan_install("llamacpp")
    assert plan["kind"] == "brew" and plan["verify_port"] == 8080


@pytest.mark.parametrize("gib,expected", [
    (16, ["llamacpp"]),
    (256, ["llamacpp"]),
    (384, ["omlx", "llamacpp"]),
    (512, ["mlx-serve", "omlx", "llamacpp"]),
])
def test_macos_unified_memory_tiers_gate_huge_pack_rows(tmp_path, gib, expected):
    """Memory tier gates only the rows whose workload cannot fit: the ~477 GB
    DeepSeek-V4.1 pack is off the table under 500 GB, its Engram-offload row
    needs ~320 GB resident, and the portable baseline always answers."""
    inv = probe(tmp_path, darwin_outputs(gib << 30), system="darwin")
    assert inv.ram_bytes == gib << 30

    hw = recommend.classify_host(inv)
    assert hw.cls == "apple-silicon"

    recs = recommend.recommendations(inv, [], "deepseek_v41")
    assert [r.engine for r in recs] == expected
    if gib >= 500:
        assert recommend.plan_install("mlx-serve")["kind"] == "brew"


def test_high_memory_macos_matches_low_memory_macos(tmp_path):
    small = probe(tmp_path / "s", darwin_outputs(64 << 30), system="darwin")
    large = probe(tmp_path / "l", darwin_outputs(512 << 30), system="darwin")
    assert [r.engine for r in recommend.recommendations(small, [], "*")] == [
        r.engine for r in recommend.recommendations(large, [], "*")
    ]


# --------------------------------------------------------- engine discovery ---

def _unhealthy(url):
    return onboard.discovery.DiscoveredEngine(url, "unknown", (), False, 0.0, NOW)


def test_detect_engines_finds_a_windows_binary_off_path(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    bindir = tmp_path / "llama.cpp" / "build" / "bin"
    bindir.mkdir(parents=True)
    (bindir / "llama-server.exe").write_text("MZ")

    found = onboard.detect_engines(
        lambda name: None, _unhealthy, env={}, build_dirs=(str(bindir),))
    assert found == {"llamacpp": "installed"}


def test_detect_engines_ignores_a_posix_name_on_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    bindir = tmp_path / "llama.cpp" / "build" / "bin"
    bindir.mkdir(parents=True)
    (bindir / "llama-server").write_text("ELF")  # no .exe/.cmd/.bat suffix on Windows

    found = onboard.detect_engines(
        lambda name: None, _unhealthy, env={}, build_dirs=(str(bindir),))
    assert found == {}


def test_detect_engines_windows_path_hit_wins_over_off_path(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    found = onboard.detect_engines(
        lambda name: r"C:\tools\llama-server.exe" if name == "llama-server" else None,
        _unhealthy, env={}, build_dirs=())
    assert found == {"llamacpp": "installed"}


# ------------------------------------------------------- install error text ---

def test_missing_install_tool_names_the_tool_and_the_rerun():
    err = io.StringIO()

    def missing(argv, timeout_s):
        raise FileNotFoundError(argv[0])

    plan, rc = recommend.run_install("vllm", auto=True, dry_run=False, run=missing, err=err)
    assert rc == 3 and plan["engine"] == "vllm"
    text = err.getvalue()
    assert "'pipx' not found" in text
    assert "splice engines install vllm" in text


def test_timed_out_install_says_retry_or_check_the_network():
    err = io.StringIO()

    def slow(argv, timeout_s):
        raise subprocess.TimeoutExpired(list(argv), timeout_s)

    _plan, rc = recommend.run_install("vllm", auto=True, dry_run=False, run=slow, err=err,
                                      which=lambda tool: f"/usr/bin/{tool}")
    assert rc == 4
    assert "timed out" in err.getvalue() and "retry" in err.getvalue()


def test_manual_engine_prints_numbered_steps_and_refuses():
    err = io.StringIO()
    plan, rc = recommend.run_install("tqllm", auto=True, dry_run=False, err=err)
    assert rc == 2 and plan["manual"] is True
    text = err.getvalue()
    assert "turbo-tan/tqllm" in text and "tqllm serve" in text
    steps = [line for line in text.splitlines() if line.strip().startswith(("1.", "2.", "3."))]
    assert len(steps) == 3


def test_engines_install_without_a_name_and_no_recommendation_is_clean(
        monkeypatch, capsys):
    bare = HostInventory(
        hostname="t", os="linux", os_release="x", machine="x86_64", cpu_model="x",
        cpu_count=8, ram_bytes=None, accelerators=(), notes=(), probed_at=NOW)
    monkeypatch.setattr(cli, "probe_host", lambda: bare)
    monkeypatch.setattr(recommend, "recommendations", lambda *a, **k: [])
    assert cli.main(["engines", "install"]) == 1
    captured = capsys.readouterr()
    assert "no engine is recommended" in captured.err
    assert "Traceback" not in captured.err


def test_init_install_reports_a_failed_command_without_a_traceback(
        monkeypatch, capsys):
    mac = HostInventory(
        hostname="t", os="darwin", os_release="x", machine="arm64",
        cpu_model="Apple M4 Pro", cpu_count=14, ram_bytes=48 << 30,
        accelerators=(
            Accelerator(kind="gpu", vendor="apple", name="Apple M4 Pro GPU",
                        driver="metal", unified_memory=True),
            Accelerator(kind="npu", vendor="apple", name="Apple Neural Engine",
                        driver="coreml", unified_memory=True),
        ),
        notes=(), probed_at=NOW)
    monkeypatch.setattr(onboard, "probe_host", lambda: mac)
    monkeypatch.setattr(onboard, "detect_engines", lambda *a, **k: {})
    monkeypatch.setattr("shutil.which", lambda n: "/opt/homebrew/bin/brew" if n == "brew" else None)

    def boom(argv, timeout_s):
        raise RuntimeError(f"{' '.join(argv)} exited 1: download failed")

    monkeypatch.setattr(recommend, "_default_runner", boom)
    assert cli.main(["init", "--install", "--yes"]) == 1
    captured = capsys.readouterr()
    # run_install reports the failed command itself and returns an exit
    # code; init keeps the rest of the plan instead of crashing.
    assert "splice engines install:" in captured.err and "failed" in captured.err
    assert "Traceback" not in captured.err
    assert "NeuralSplice first run" in captured.out


def _bare_host():
    return HostInventory(
        hostname="t", os="linux", os_release="x", machine="x86_64", cpu_model="x",
        cpu_count=8, ram_bytes=None, accelerators=(), notes=(), probed_at=NOW)


def _rec(engine, installable=True):
    return SimpleNamespace(engine=engine, installable=installable)


def test_engines_install_auto_walks_installable_candidates(monkeypatch, capsys):
    """`install --auto` picks from the auto-installable
    recommendations — no name, no prompt — and moves to the next
    candidate when one cannot install."""
    monkeypatch.setattr(cli, "probe_host", _bare_host)
    monkeypatch.setattr(
        recommend, "recommendations",
        lambda *a, **k: [_rec("vllm"), _rec("tqllm", installable=False), _rec("llamacpp")])
    tried = []

    def fake_install(engine, *, auto, dry_run, **_kw):
        tried.append((engine, auto))
        return ({"engine": engine, "commands": []}, 0 if engine == "llamacpp" else 5)

    monkeypatch.setattr(recommend, "run_install", fake_install)
    assert cli.main(["engines", "install", "--auto"]) == 0
    # tqllm has no automated path on this platform so it is skipped, and
    # vllm's failure falls through to llamacpp
    assert tried == [("vllm", True), ("llamacpp", True)]
    err = capsys.readouterr().err
    assert "trying the next recommendation" in err


def test_engines_install_auto_reports_the_last_failure(monkeypatch, capsys):
    monkeypatch.setattr(cli, "probe_host", _bare_host)
    monkeypatch.setattr(recommend, "recommendations",
                        lambda *a, **k: [_rec("vllm"), _rec("llamacpp")])
    tried = []

    def fake_install(engine, *, auto, dry_run, **_kw):
        tried.append(engine)
        return ({"engine": engine, "commands": []}, 5)

    monkeypatch.setattr(recommend, "run_install", fake_install)
    assert cli.main(["engines", "install", "--auto"]) == 5
    assert tried == ["vllm", "llamacpp"]


def test_engines_install_auto_uses_top_pick_when_nothing_installable(
        monkeypatch, capsys):
    monkeypatch.setattr(cli, "probe_host", _bare_host)
    monkeypatch.setattr(recommend, "recommendations",
                        lambda *a, **k: [_rec("tqllm", installable=False)])
    tried = []

    def fake_install(engine, *, auto, dry_run, **_kw):
        tried.append(engine)
        return ({"engine": engine, "manual": True}, 2)

    monkeypatch.setattr(recommend, "run_install", fake_install)
    assert cli.main(["engines", "install", "--auto"]) == 2
    assert tried == ["tqllm"]


def test_engines_install_auto_named_engine_still_skips_the_prompt(monkeypatch):
    monkeypatch.setattr(cli, "probe_host", _bare_host)

    def must_not_ask(*a, **k):
        raise AssertionError("--auto asked for recommendations anyway")

    monkeypatch.setattr(recommend, "recommendations", must_not_ask)
    seen = []

    def fake_install(engine, *, auto, dry_run, **_kw):
        seen.append((engine, auto))
        return ({"engine": engine, "commands": []}, 0)

    monkeypatch.setattr(recommend, "run_install", fake_install)
    assert cli.main(["engines", "install", "vllm", "--auto"]) == 0
    assert seen == [("vllm", True)]


def test_engines_install_auto_no_recommendation_is_clean(monkeypatch, capsys):
    monkeypatch.setattr(cli, "probe_host", _bare_host)
    monkeypatch.setattr(recommend, "recommendations", lambda *a, **k: [])
    assert cli.main(["engines", "install", "--auto"]) == 1
    captured = capsys.readouterr()
    assert "no engine is recommended" in captured.err
    assert "Traceback" not in captured.err
