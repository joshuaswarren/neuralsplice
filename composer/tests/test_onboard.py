"""`splice init`: every hardware tier gets two engines, no dead end, and no speed claim without a receipt."""

import json
import random
import re
from dataclasses import replace
from pathlib import Path

import pytest

from hccomposer import onboard, recommend
from hccomposer.cli import main
from hccomposer.hardware import Accelerator, HostInventory

NOW = "2026-12-17T00:00:00+00:00"
REPO = Path(__file__).resolve().parents[2]


def host(os="linux", machine="x86_64", cpu="x", accels=()):
    return HostInventory(
        hostname="t", os=os, os_release="x", machine=machine, cpu_model=cpu, cpu_count=8,
        ram_bytes=None, accelerators=tuple(accels), notes=(), probed_at=NOW)


def gpu(vendor, name, **facts):
    return Accelerator(kind="gpu", vendor=vendor, name=name, driver="x", **facts)


ANE = Accelerator(kind="npu", vendor="apple", name="Apple Neural Engine", driver="coreml", unified_memory=True)

HOSTS = {
    "nvidia-ampere": host(accels=(gpu("nvidia", "NVIDIA GeForce RTX 3090", compute_capability="8.6"),)),
    "nvidia-blackwell": host(accels=(gpu("nvidia", "NVIDIA GeForce RTX 5090", compute_capability="12.0"),)),
    "macos-apple-silicon": host("darwin", "arm64", "Apple M4 Pro", (gpu("apple", "Apple M4 Pro"), ANE)),
    "linux-apple-silicon": host(machine="aarch64", cpu="Apple M1 Max", accels=(gpu("apple", "Apple M1 Max"),)),
    "amd-rdna4": host(accels=(gpu("amd", "AMD Radeon RX 9070", gfx_target="gfx1201"),)),
    "amd-rdna3": host(accels=(gpu("amd", "AMD Radeon RX 7900 XTX", gfx_target="gfx1100"),)),
    "intel-xe2": host(accels=(gpu("intel", "Intel Arc B580"),)),
    "cpu-only": host(),
}
# the engine pair per tier for a model nobody named
DEFAULT_PAIR = {
    "nvidia-ampere": ("llamacpp", "tensorfold"),
    "nvidia-blackwell": ("llamacpp", "tensorfold"),
    "macos-apple-silicon": ("llamacpp", "omlx"),
    "linux-apple-silicon": ("llamacpp", "omarchy-mlx"),
    "amd-rdna4": ("llamacpp", "tensorfold"),
    "amd-rdna3": ("llamacpp", "omarchy-mlx"),
    "intel-xe2": ("llamacpp", "omarchy-mlx"),
}


@pytest.fixture(autouse=True)
def no_build_dirs(monkeypatch):
    """A developer's own ~/llama.cpp must not change what these tests see."""
    monkeypatch.setattr(onboard, "BUILD_DIRS", ())


@pytest.fixture
def no_tools(monkeypatch):
    """A fresh machine: no engine on PATH, no Homebrew, nothing serving."""
    monkeypatch.setattr("shutil.which", lambda name: None)
    monkeypatch.delenv("LS_LLAMA_SERVER_BIN", raising=False)


def plan_for(name, found=None, model="", which=lambda n: None, partner=""):
    return onboard.build_plan(HOSTS[name], found or {}, model=model, which=which, partner=partner)


# ------------------------------------------------------------- every tier ---

@pytest.mark.parametrize("tier", sorted(DEFAULT_PAIR))
def test_every_tier_gets_two_distinct_catalogued_engines(tier):
    plan = plan_for(tier)
    managed, partner = DEFAULT_PAIR[tier]
    assert plan["pair"]["managed"] == managed and plan["pair"]["partner"] == partner
    assert [e["family"] for e in plan["engines"]] == [managed, partner]
    assert len({e["family"] for e in plan["engines"]}) == 2
    assert all(e["family"] in recommend.ENGINE_CATALOG for e in plan["engines"])
    assert plan["ready"] is False


@pytest.mark.parametrize("tier", sorted(DEFAULT_PAIR))
def test_no_dead_end_on_a_fresh_machine(tier):
    """A missing engine always carries a runnable command or numbered steps, never a bare 'not found'."""
    for e in plan_for(tier)["engines"]:
        got = e["get"]
        assert got and (got["commands"] or got["steps"]), e["family"]
        assert got["kind"] in ("brew", "pip", "manual")
        if not got["commands"]:
            assert all(isinstance(step, str) and step for step in got["steps"])


def test_cpu_only_has_no_pair_and_says_why():
    plan = plan_for("cpu-only")
    assert plan["pair"] is None and plan["ready"] is False
    assert "llama.cpp alone" in plan["no_pair"]
    assert plan["engines"][0]["get"]["steps"], "llama.cpp must still come with build steps"


def test_hardware_class_and_instruction_set_per_tier():
    got = {name: onboard.build_plan(h, {})["hardware"] for name, h in HOSTS.items()}
    assert got["nvidia-ampere"]["class"] == "nvidia-cuda" and got["nvidia-ampere"]["isa"] == "sm_86"
    assert got["nvidia-blackwell"]["isa"] == "sm_120"
    assert got["macos-apple-silicon"]["class"] == "apple-silicon"
    assert got["linux-apple-silicon"]["class"] == "apple-silicon-linux"
    assert got["amd-rdna4"]["isa"] == "gfx1201" and got["intel-xe2"]["class"] == "intel-xe"
    assert got["cpu-only"]["class"] == "cpu"


# ------------------------------------------------------ model-aware picks ---

def test_nvidia_qwen4_moe_pairs_with_strata_and_unknown_model_does_not():
    assert plan_for("nvidia-ampere", model="Qwen4-35B-A3B")["pair"]["partner"] == "strata"
    assert plan_for("nvidia-ampere")["pair"]["partner"] == "tensorfold"
    alts = {a["partner"]: a for a in plan_for("nvidia-ampere")["alternatives"]}
    assert alts["strata"]["fits_this_model"] is False and alts["vllm"]["fits_this_model"] is True


def test_nvidia_ternary_weights_pair_prism_with_tqllm(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "weights.PTQ1_0").write_bytes(b"x")
    plan = plan_for("nvidia-ampere", model=str(d))
    assert plan["pair"]["managed"] == "prism" and plan["pair"]["partner"] == "tqllm"
    assert plan["model"]["weight_format"] == "ptq1-ternary"


def test_ternary_on_amd_has_one_engine_and_says_so(tmp_path):
    d = tmp_path / "m"
    d.mkdir()
    (d / "weights.PTQ1_0").write_bytes(b"x")
    plan = plan_for("amd-rdna4", model=str(d))
    assert plan["pair"] is None and "PrismML" in plan["no_pair"]
    assert [e["family"] for e in plan["engines"]] == ["prism"]


def test_macos_deepseek_pairs_with_mlx_serve_and_amd_rdna4_lists_plasm():
    assert plan_for("macos-apple-silicon", model="DeepSeek-V4.1-flash")["pair"]["partner"] == "mlx-serve"
    alts = plan_for("amd-rdna4", model="Qwen3-14B-Q4")["alternatives"]
    assert [(a["partner"], a["fits_this_model"]) for a in alts] == [
        ("omarchy-mlx", True), ("plasm", True), ("yasakani", False)]


# ----------------------------------------------------- install, no hunting ---

def test_llamacpp_without_homebrew_builds_with_the_backend_for_this_card():
    steps = lambda t: " ".join(plan_for(t)["engines"][0]["get"]["steps"])  # noqa: E731
    assert "-DGGML_CUDA=ON" in steps("nvidia-ampere")
    assert "-DGGML_VULKAN=ON" in steps("amd-rdna4") and "-DGGML_VULKAN=ON" in steps("intel-xe2")
    assert "-DGGML_VULKAN=ON" in steps("linux-apple-silicon")
    assert "GGML_" not in steps("macos-apple-silicon")  # Metal is the default backend


def test_llamacpp_with_homebrew_is_one_automated_command():
    plan = plan_for("macos-apple-silicon", which=lambda n: f"/bin/{n}")
    got = plan["engines"][0]["get"]
    assert got["kind"] == "brew" and got["commands"] == [["brew", "install", "llama.cpp"]]


def test_pip_engine_without_pipx_says_how_to_get_pipx_first():
    got = plan_for("nvidia-ampere", partner="vllm")["engines"][1]["get"]
    assert got["kind"] == "manual" and "pipx" in got["steps"][0]
    assert "pipx install vllm" in got["steps"][1]


def test_brew_engine_without_brew_prints_every_command_in_order():
    # oMLX ships no PyPI package: Homebrew tap + install. The manual fallback
    # must show both commands, not just the first.
    got = plan_for("macos-apple-silicon")["engines"][1]["get"]  # oMLX installs through Homebrew
    assert got["kind"] == "manual" and "Homebrew" in got["steps"][0]
    assert "brew tap jundot/omlx https://github.com/jundot/omlx" in got["steps"][1]
    assert "brew install jundot/omlx/omlx" in got["steps"][1]


def test_manual_engines_carry_pinned_upstream_steps():
    got = plan_for("linux-apple-silicon")["engines"][1]["get"]
    assert any("install.sh" in s and "SHA256SUMS" in s for s in got["steps"])
    assert "MLX_OMARCHY_ALLOW_NON_APPLE" in " ".join(plan_for("amd-rdna3")["engines"][1]["get"]["steps"])


def test_detect_installed_needs_no_ports(monkeypatch):
    """The binary half of detection, for callers that already know the
    watched ports are silent."""
    which = lambda n: "/bin/x" if n in ("llama-server", "omlx") else None  # noqa: E731
    assert onboard.detect_installed(which, env={}, build_dirs=[]) == ("llamacpp", "omlx")
    assert onboard.detect_installed(lambda n: None, env={"LS_LLAMA_SERVER_BIN": "/opt/llama-server"},
                                    build_dirs=[]) == ("llamacpp",)
    assert onboard.detect_installed(lambda n: None, env={}, build_dirs=[]) == ()


def test_detect_engines_reads_path_env_and_running_servers():
    which = lambda n: "/bin/x" if n in ("llama-server", "strata") else None  # noqa: E731
    probe = lambda url: type("E", (), {"healthy": url.endswith(":8002"), "family": "omlx"})()  # noqa: E731
    found = onboard.detect_engines(which, probe, env={})
    assert found == {"llamacpp": "installed", "strata": "installed", "omlx": "running"}
    assert onboard.detect_engines(lambda n: None, lambda u: type("E", (), {"healthy": False, "family": "x"})(),
                                  env={"LS_LLAMA_SERVER_BIN": "/opt/llama-server"}) == {"llamacpp": "installed"}


def test_detect_engines_probes_concurrently_in_endpoint_order(monkeypatch):
    from threading import Event

    urls = ("http://127.0.0.1:8080", "http://127.0.0.1:8002", "http://127.0.0.1:8003")
    second = Event()

    def probe(url, **kwargs):
        if url == urls[0]:
            assert second.wait(timeout=2), "second probe never started"
            family = "llamacpp"
        elif url == urls[1]:
            second.set()
            family = "omlx"
        else:
            family = "unknown"
        return onboard.discovery.DiscoveredEngine(url, family, (), True, 0.1, NOW)

    monkeypatch.setattr(onboard.discovery, "default_endpoint_urls", lambda: urls)
    monkeypatch.setattr(onboard.discovery, "probe_endpoint", probe)
    found = onboard.detect_engines(lambda name: None, env={}, build_dirs=[])
    assert list(found.items()) == [("llamacpp", "running"), ("omlx", "running")]


def test_running_beats_installed():
    probe = lambda url: type("E", (), {"healthy": url.endswith(":8080"), "family": "llamacpp"})()  # noqa: E731
    assert onboard.detect_engines(lambda n: "/bin/x" if n == "llama-server" else None, probe, env={}) == {
        "llamacpp": "running"}


# ----------------------------------------------------- no claim without proof ---

def _pins():
    path = REPO / "paper" / "verified_receipts.json"
    return json.loads(path.read_text()) if path.is_file() else None


ALL_MEASURED = sorted({m for rows in onboard.PAIRS.values() for r in rows for m in r.measured}, key=lambda m: m.pin)


@pytest.mark.skipif(_pins() is None, reason="needs a NeuralSplice checkout (paper/verified_receipts.json)")
@pytest.mark.parametrize("m", ALL_MEASURED, ids=lambda m: m.pin)
def test_every_printed_number_is_in_its_pinned_receipt(m):
    pin = _pins()[m.pin]
    assert (REPO / m.receipt).is_file(), m.receipt
    assert pin["path"] == m.receipt or m.pin == "STRATAK1"  # K1 pins the panel log, the README states the ratio
    text = json.dumps(pin) + (REPO / m.receipt).read_text(errors="replace")[:20000]
    if m.ratio is not None:
        assert f"{m.ratio:g}" in text or f"{m.ratio:.3f}" in text or f"{m.ratio:.2f}" in text, (m.pin, m.ratio)


@pytest.mark.parametrize("tier", sorted(DEFAULT_PAIR))
def test_no_tier_claims_the_partner_is_faster(tier):
    plan = plan_for(tier)
    text = onboard.render(plan).lower()
    disclaimer = "no pair is claimed faster than a single engine until"
    assert plan["partner_speed_under_neuralsplice"] == "not measured"
    assert "not measured" in text and disclaimer in text
    assert not re.search(r"\b(proven|guaranteed|always faster|faster than)\b", text.replace(disclaimer, ""))


def test_strata_own_speculation_is_labelled_as_not_neuralsplice():
    text = onboard.render(plan_for("nvidia-ampere", model="Qwen4-35B-A3B"))
    assert re.search(
        r"Strata, RTX 5060 Ti, .*1\.42x plain \(the engine's own speculation, no NeuralSplice worker\)", text)
    assert "Apple M1 Max" not in text


def test_a_measured_loss_is_shown_next_to_the_win():
    text = onboard.render(plan_for("linux-apple-silicon"))
    assert "1.141x plain" in text and "0.84x plain" in text


def test_parity_only_receipts_print_no_speed():
    text = onboard.render(plan_for("macos-apple-silicon"))
    assert "workers, parity only: no speed claim" in text and "x plain" not in text


# ------------------------------------------------------------- first-run ---

def test_first_run_output_names_hardware_pair_and_next_step():
    text = onboard.render(plan_for("nvidia-ampere", model="Qwen4-35B-A3B"))
    for needle in ("NeuralSplice first run", "NVIDIA GeForce RTX 3090 (sm_86)", "Pair      llama.cpp + Strata",
                   "Qwen4-35B-A3B (qwen4exp family)", "install.sh",
                   "To finish the pair:", "Strata  (Niko1221/Strata)", "run `splice init` again to check the pair"):
        assert needle in text, needle
    assert "Strata reads its own .strata packs" in text


def test_ready_pair_prints_launch_and_splice_up():
    plan = plan_for("macos-apple-silicon", {"llamacpp": "installed", "omlx": "installed"})
    text = onboard.render(plan)
    assert plan["ready"] and "llama-server -m MODEL.gguf --port 8080" in text
    assert "omlx serve --model MODEL --port 8234" in text and "splice up MODEL.gguf" in text
    assert "To finish" not in text


# --------------------------------------------------------- through the CLI ---

def _cli(monkeypatch, tier, found, argv):
    monkeypatch.setattr(onboard, "probe_host", lambda: HOSTS[tier])
    monkeypatch.setattr(onboard, "detect_engines", lambda *a, **k: dict(found))
    return main(["init", *argv])


@pytest.mark.parametrize("tier", sorted(DEFAULT_PAIR))
def test_init_incomplete_pair_exits_1_with_steps(monkeypatch, capsys, no_tools, tier):
    assert _cli(monkeypatch, tier, {}, []) == 1
    out = capsys.readouterr().out
    assert "NeuralSplice first run" in out and ("run: " in out or "1. " in out)


@pytest.mark.parametrize("tier", sorted(DEFAULT_PAIR))
def test_init_complete_pair_exits_0(monkeypatch, capsys, tier):
    found = {e: "running" for e in DEFAULT_PAIR[tier]}
    assert _cli(monkeypatch, tier, found, []) == 0
    assert "splice up" in capsys.readouterr().out


def test_init_distinguishes_metadata_from_local_trials(monkeypatch, capsys, tmp_path, no_tools):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    snapshot = tmp_path / "models--test--draft/snapshots/pinned"
    snapshot.mkdir(parents=True)
    (snapshot / "README.md").write_text(
        "---\nbase_model_relation: drafter\nbase_model: test/base\ntags: [dflash2]\n---\n"
    )
    args = ["--model", "test/base"]
    _cli(monkeypatch, "amd-rdna4", {}, args)
    text = capsys.readouterr().out
    assert "test/draft" in text and "needs GGUF" in text
    (snapshot / "draft.gguf").touch()
    _cli(monkeypatch, "amd-rdna4", {}, [*args, "--json"])
    row, = json.loads(capsys.readouterr().out)["drafters"]
    assert row["state"] == "pending probe" and row["gguf"] == str(snapshot / "draft.gguf")


def test_init_json_is_the_plan(monkeypatch, capsys, no_tools):
    assert _cli(monkeypatch, "amd-rdna4", {}, ["--json"]) == 1
    plan = json.loads(capsys.readouterr().out)
    assert plan["pair"]["partner"] == "tensorfold" and plan["pair"]["basis"] == "upstream"
    assert plan["hardware"]["isa"] == "gfx1201"


def test_install_yes_runs_the_automated_command_then_reports_the_rest(monkeypatch, capsys):
    ran = []
    monkeypatch.setattr("shutil.which", lambda n: f"/bin/{n}" if n in ("brew", "pipx") else None)
    monkeypatch.setattr(recommend, "_default_runner", lambda argv, timeout_s: ran.append(list(argv)))
    code = _cli(monkeypatch, "macos-apple-silicon", {}, ["--install", "--yes"])
    assert ran == [["brew", "install", "llama.cpp"],
                   ["brew", "tap", "jundot/omlx", "https://github.com/jundot/omlx"],
                   ["brew", "install", "jundot/omlx/omlx"]]
    assert code == 0
    assert "Both engines are present" in capsys.readouterr().out


def test_install_without_yes_and_without_a_tty_refuses(monkeypatch, capsys):
    ran = []
    monkeypatch.setattr("shutil.which", lambda n: f"/bin/{n}" if n in ("brew", "pipx") else None)
    monkeypatch.setattr(recommend, "_default_runner", lambda argv, timeout_s: ran.append(list(argv)))
    monkeypatch.setattr("sys.stdin", type("NoTty", (), {"isatty": lambda self: False})())
    assert _cli(monkeypatch, "macos-apple-silicon", {}, ["--install"]) == 1
    assert ran == []
    assert "refusing without --auto-install" in capsys.readouterr().err


def test_install_leaves_manual_engines_to_their_steps(monkeypatch, capsys):
    ran = []
    monkeypatch.setattr("shutil.which", lambda n: "/bin/brew" if n == "brew" else None)
    monkeypatch.setattr(recommend, "_default_runner", lambda argv, timeout_s: ran.append(list(argv)))
    code = _cli(monkeypatch, "linux-apple-silicon", {}, ["--install", "--yes"])
    assert ran == [["brew", "install", "llama.cpp"]]  # omarchy-mlx has no automated path: nothing else runs
    assert code == 1 and "install.sh" in capsys.readouterr().out


def test_failed_install_does_not_mark_the_engine_present(monkeypatch, capsys):
    """A nonzero `brew install` returns an exit code — it must not crash
    `splice init`, and the engine stays 'missing' in the report."""
    def boom(argv, timeout_s):
        raise RuntimeError("exit 1")
    monkeypatch.setattr("shutil.which", lambda n: "/bin/brew" if n == "brew" else None)
    monkeypatch.setattr(recommend, "_default_runner", boom)
    assert _cli(monkeypatch, "macos-apple-silicon", {}, ["--install", "--yes"]) == 1
    captured = capsys.readouterr()
    # run_install catches the runner's RuntimeError and reports rc 5 itself —
    # init continues and the engine stays missing.
    assert "splice engines install: exit 1" in captured.err
    assert "llama.cpp: missing" in captured.out and "oMLX: missing" in captured.out


# -------------------------------------------- other commands point here ---

def test_doctor_not_ready_points_a_new_user_at_init(monkeypatch, capsys, tmp_path):
    import hccomposer.service as svc
    from hccomposer import cli
    monkeypatch.setattr(svc, "readiness",
                        lambda url, timeout_s=2.0: (False, {"error": "OSError: connection refused"}))
    monkeypatch.setattr(cli.onboard, "detect_engines", lambda *a, **k: {})
    assert main(["doctor", "--state", str(tmp_path / "none.json")]) == 1
    cap = capsys.readouterr()
    assert json.loads(cap.out)["next"].startswith("no engine detected")
    assert "`splice init`" in cap.err


def test_doctor_ready_stays_quiet_about_init(monkeypatch, capsys, tmp_path):
    import hccomposer.service as svc
    monkeypatch.setattr(svc, "readiness", lambda url, timeout_s=2.0: (True, {"ready": True}))
    assert main(["doctor", "--state", str(tmp_path / "none.json")]) == 0
    assert "splice init" not in capsys.readouterr().err


# ------------------------------------------------------------ TensorFold ---

TF_TIERS = ("nvidia-ampere", "nvidia-blackwell", "macos-apple-silicon", "linux-apple-silicon", "amd-rdna4")
TF_BASIS = {"linux-apple-silicon": "dev"}


@pytest.mark.parametrize("tier", TF_TIERS)
def test_tensorfold_is_a_first_class_row_on_every_tier_its_docs_support(tier):
    plan = plan_for(tier, partner="tensorfold")
    assert plan["pair"]["managed"] == "llamacpp" and plan["pair"]["partner"] == "tensorfold"
    assert plan["pair"]["basis"] == TF_BASIS.get(tier, "upstream")
    assert [e["family"] for e in plan["engines"]] == ["llamacpp", "tensorfold"]
    assert plan["engines"][1]["get"]["steps"] or plan["engines"][1]["get"]["commands"]
    listed = [plan["pair"]["partner"]] + [a["partner"] for a in plan["alternatives"]]
    assert listed.count("tensorfold") == 1, "chosen once, never also listed as an alternative"


@pytest.mark.parametrize("tier", ("amd-rdna3", "intel-xe2", "cpu-only"))
def test_tensorfold_is_not_offered_where_its_docs_do_not_list_the_hardware(tier):
    with pytest.raises(ValueError, match="not listed"):
        plan_for(tier, partner="tensorfold")
    assert "tensorfold" not in {a["partner"] for a in plan_for(tier)["alternatives"]}
    assert plan_for(tier)["pair"] is None or plan_for(tier)["pair"]["partner"] != "tensorfold"


def test_tensorfold_installs_with_one_homebrew_command_on_a_mac_and_by_archive_elsewhere():
    mac = plan_for("macos-apple-silicon", partner="tensorfold", which=lambda n: f"/bin/{n}")["engines"][1]["get"]
    assert mac["commands"] == [["brew", "install", "ashhart/tensorfold/tensorfold"]] and mac["kind"] == "brew"
    nvidia = plan_for("nvidia-ampere")["engines"][1]["get"]
    text = " ".join(nvidia["steps"])
    assert nvidia["commands"] == [] and "checksum-verified release archive" in text and "TENSORFOLD_API_KEY" in text
    assert "R580" in text, "the driver floor is stated before the user installs"


def test_tensorfold_without_homebrew_on_a_mac_says_how_to_get_homebrew_first():
    got = plan_for("macos-apple-silicon", partner="tensorfold")["engines"][1]["get"]
    assert got["kind"] == "manual" and "brew.sh" in got["steps"][0]


def test_tensorfold_never_carries_a_speed_claim():
    assert all(m.engine != "tensorfold" for m in ALL_MEASURED)
    for tier in TF_TIERS:
        plan = plan_for(tier, partner="tensorfold")
        assert plan["partner_speed_under_neuralsplice"] == "not measured"
        assert all(m["engine"] != "tensorfold" for m in plan["measured"])


def test_tensorfold_catalog_record_matches_upstream_docs():
    info = recommend.ENGINE_CATALOG["tensorfold"]
    assert (info.license, info.upstream) == ("Apache-2.0", "ashhart/TensorFold")
    assert info.install.verify_port == 8080 and info.model_families == ("*",)
    assert "refuses drafts" in info.note, "the unmeasured in-repo worker limit stays stated"


def test_tensorfold_on_path_counts_as_installed():
    which = lambda n: "/bin/tensorfold" if n == "tensorfold" else None  # noqa: E731
    probe = lambda url: type("E", (), {"healthy": False, "family": "x"})()  # noqa: E731
    assert onboard.detect_engines(which, probe, env={}) == {"tensorfold": "installed"}


def test_init_partner_through_the_cli(monkeypatch, capsys, no_tools):
    assert _cli(monkeypatch, "nvidia-ampere", {}, ["--partner", "vllm", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["pair"]["partner"] == "vllm"
    assert _cli(monkeypatch, "intel-xe2", {}, ["--partner", "tensorfold"]) == 2
    err = capsys.readouterr().err
    assert "'tensorfold' is not listed for intel-xe" in err and "omarchy-mlx" in err


# ----------------------------------------- installed, but not on PATH ---

def _fake_llama_build(root):
    """A llama.cpp checkout built the way our own build steps say: <dir>/build/bin/llama-server."""
    binary = root / "llama.cpp" / "build" / "bin" / "llama-server"
    binary.parent.mkdir(parents=True)
    binary.write_text("#!/bin/sh\n")
    binary.chmod(0o755)
    return binary


def test_llamacpp_built_but_not_on_path_is_installed_not_missing(tmp_path):
    """Found on a real RTX 3090 host: llama-server lived in /opt/<host>/llama.cpp/build/bin, off PATH,
    and `splice init` told its owner to build llama.cpp again."""
    binary = _fake_llama_build(tmp_path)
    nothing = lambda url: type("E", (), {"healthy": False, "family": "x"})()  # noqa: E731
    found = onboard.detect_engines(lambda n: None, nothing, env={}, build_dirs=[str(tmp_path / "*" / "build" / "bin")])
    assert found == {"llamacpp": "installed"}
    plan = onboard.build_plan(HOSTS["nvidia-ampere"], found, which=lambda n: None,
                              build_dirs=[str(tmp_path / "*" / "build" / "bin")])
    got = plan["engines"][0]
    assert (got["status"], got["path"], got["on_path"], got["get"]) == ("installed", str(binary), False, None)


def test_a_directory_without_an_executable_llama_server_is_not_found(tmp_path):
    binary = _fake_llama_build(tmp_path)
    binary.chmod(0o644)
    nothing = lambda url: type("E", (), {"healthy": False, "family": "x"})()  # noqa: E731
    assert onboard.detect_engines(lambda n: None, nothing, env={},
                                  build_dirs=[str(tmp_path / "*" / "build" / "bin"), "/no/such/dir/*"]) == {}


def test_lmstudio_counts_installed_through_lms():
    nothing = lambda url: type("E", (), {"healthy": False, "family": "x"})()  # noqa: E731
    found = onboard.detect_engines(lambda n: "/bin/lms" if n == "lms" else None, nothing, env={}, build_dirs=[])
    assert found == {"lmstudio": "installed"}


def test_windows_build_dirs_find_exe_cmd_and_bat(monkeypatch, tmp_path):
    """On Windows the exec bit says nothing (os.access(X_OK) is existence),
    so the launcher extension decides: .exe/.cmd/.bat count, anything else
    does not."""
    monkeypatch.setattr(onboard.sys, "platform", "win32")
    nothing = lambda url: type("E", (), {"healthy": False, "family": "x"})()  # noqa: E731
    dirs = [str(tmp_path)]
    for name in ("llama-server.exe", "llama-server.cmd", "llama-server.bat"):
        (tmp_path / name).write_text("binary")
        assert onboard.detect_engines(
            lambda n: None, nothing, env={}, build_dirs=dirs) == {"llamacpp": "installed"}
        (tmp_path / name).unlink()
    (tmp_path / "llama-server.txt").write_text("not an engine")
    (tmp_path / "llama-server").write_text("not an engine")
    (tmp_path / "llama-server").chmod(0o755)
    assert onboard.detect_engines(lambda n: None, nothing, env={}, build_dirs=dirs) == {}


def test_off_path_binary_is_named_and_used_in_the_launch_line(tmp_path):
    binary = _fake_llama_build(tmp_path)
    dirs = [str(tmp_path / "*" / "build" / "bin")]
    plan = onboard.build_plan(HOSTS["macos-apple-silicon"], {"llamacpp": "installed", "omlx": "installed"},
                              which=lambda n: "/bin/omlx" if n == "omlx" else None, build_dirs=dirs)
    text = onboard.render(plan)
    assert f"llama.cpp: installed (not on PATH: {binary})" in text
    assert f"{binary} -m MODEL.gguf --port 8080" in text
    assert "oMLX: installed" in text and "not on PATH: /bin/omlx" not in text


def test_on_path_engines_print_exactly_as_before():
    plan = plan_for("macos-apple-silicon", {"llamacpp": "installed", "omlx": "installed"}, which=lambda n: f"/bin/{n}")
    text = onboard.render(plan)
    assert "llama.cpp: installed, oMLX: installed" in text and "not on PATH" not in text
    assert all(e["on_path"] for e in plan["engines"])


def test_running_server_with_no_known_binary_prints_no_path():
    plan = plan_for("nvidia-ampere", {"llamacpp": "running", "tensorfold": "running"})
    assert all(e["path"] is None for e in plan["engines"])
    assert "not on PATH" not in onboard.render(plan)


@pytest.mark.parametrize("name", sorted(HOSTS))
def test_glm_5_4_is_never_paired_with_a_desktop_engine(name):
    plan = onboard.build_plan(HOSTS[name], {}, model="zai-org/GLM-5.4", which=lambda n: None, build_dirs=())
    assert plan["model"]["family"] == "glm_loop" and plan["pair"] is None
    assert "served whole by one engine" in onboard.render(plan)


ISAS = {
    "nvidia": [{"compute_capability": c} for c in (None, "7.5", "8.0", "8.6", "8.9", "12.0", "12.1", "13.0")],
    "amd": [{"gfx_target": t} for t in (None, "gfx1036", "gfx1100", "gfx1151", "gfx1200", "gfx1201", "gfx950")],
    "intel": [{}],
}
NAMES = ("NVIDIA GeForce RTX 3090", "NVIDIA RTX 5000 Ada Generation", "NVIDIA GeForce RTX 5090", "NVIDIA GB10",
         "Tesla T4", "AMD Radeon RX 9070 XT", "AMD Instinct MI350X", "AMD Radeon 890M Graphics",
         "Intel(R) Arc(tm) B580 Graphics", "Apple M4 Max", "A card from next year")


def test_a_gpu_name_decides_nothing_on_any_mix_of_gpus():
    """Two hosts with the same driver facts and other GPU names get the same engines and the same first-run plan."""
    rng = random.Random(1)

    def advice(cards):
        inv = host(accels=[replace(card, name=rng.choice(NAMES)) for card in cards])
        plan = onboard.build_plan(inv, {}, which=lambda name: None, build_dirs=())
        del plan["hardware"]["chip"]  # the label, which is there to show the name
        return plan, [[r.engine for r in recommend.recommendations(inv, ["llamacpp"], family)]
                      for family in ("*", "qwen3", "qwen4", "qwen4exp", "qwen38", "glm_loop")]

    for _ in range(500):
        cards = []
        for vendor in rng.choices(tuple(ISAS), k=rng.randint(1, 4)):
            gib = rng.choice((None, 8, 16, 24, 96, 288))
            cards.append(gpu(vendor, "", unified_memory=rng.choice((None, False, True)),
                             dedicated_memory_bytes=gib and gib << 30, **rng.choice(ISAS[vendor])))
        assert advice(cards) == advice(cards), cards
