import dataclasses
import json
import socket
import threading

import pytest

from hccomposer import discovery, recommend
from hccomposer.cli import main
from hccomposer.hardware import Accelerator, HostInventory

NOW = "2026-12-13T00:00:00+00:00"


def host(os="darwin", machine="arm64", cpu="Apple M4 Pro", accels=()):
    return HostInventory(
        hostname="t", os=os, os_release="x", machine=machine,
        cpu_model=cpu, cpu_count=12, ram_bytes=None,
        accelerators=tuple(accels), notes=(), probed_at=NOW,
    )


def gpu(vendor, name, driver="x", **kw):
    return Accelerator(kind="gpu", vendor=vendor, name=name, driver=driver, **kw)


def npu(name="Apple Neural Engine"):
    return Accelerator(kind="npu", vendor="apple", name=name, driver="coreml",
                       unified_memory=True)


# --------------------------------------------------------- classification ---

def test_apple_silicon_macos_names_chip_and_ane():
    hw = recommend.classify_host(host(accels=(gpu("apple", "Apple M4 Pro"), npu())))
    assert hw.cls == "apple-silicon"
    assert hw.chip == "Apple M4 Pro"
    assert "ANE" in hw.accel_note


def test_apple_silicon_linux_asahi():
    inv = host(os="linux", cpu=None,
               accels=(gpu("apple", "apple asahi GPU", driver="asahi"),))
    hw = recommend.classify_host(inv)
    assert hw.cls == "apple-silicon-linux"


@pytest.mark.parametrize("vendor,name,cls", [
    ("nvidia", "NVIDIA GeForce RTX 3090", "nvidia-cuda"),
    ("amd", "AMD Radeon RX 7900 XTX", "amd-vulkan"),
    ("amd", "AMD Radeon RX 9070", "amd-vulkan"),
    ("intel", "Intel Arc B580", "intel-xe"),
    ("intel", "Intel Arc A770", "intel-xe"),
])
def test_each_vendor_has_its_class(vendor, name, cls):
    hw = recommend.classify_host(host(os="linux", machine="x86_64",
                                      accels=(gpu(vendor, name),)))
    assert hw.cls == cls


def rdna_host(target, name="AMD Radeon Graphics"):
    return host(os="linux", machine="x86_64", cpu="Ryzen AI Max+ 395",
                accels=(gpu("amd", name, gfx_target=target),))


# Each name reads as another card's: none of them may move a decision.
NAMES = ("NVIDIA GeForce RTX 3090", "NVIDIA RTX 5000 Ada Generation", "NVIDIA GB10", "AMD Radeon RX 9070 XT",
         "AMD Instinct MI350X", "A card from next year")


@pytest.mark.parametrize("vendor, facts, isa", [
    ("nvidia", {"compute_capability": "8.6"}, "sm_86"),
    ("nvidia", {"compute_capability": "12.0"}, "sm_120"),
    ("nvidia", {"compute_capability": "12.1"}, "sm_121"),
    ("nvidia", {"compute_capability": "13.0"}, "sm_130"),
    ("nvidia", {}, ""),
    ("amd", {"gfx_target": "gfx1201"}, "gfx1201"),
    ("amd", {"gfx_target": "gfx950"}, "gfx950"),
    ("amd", {}, ""),
])
def test_the_driver_places_a_gpu_and_its_name_changes_no_advice(vendor, facts, isa):
    advice = set()
    for name in NAMES:
        card = gpu(vendor, name, dedicated_memory_bytes=300 << 30, **facts)
        inv = host(os="linux", machine="x86_64", accels=[card] * 4)
        hw = recommend.classify_host(inv)
        assert hw.isa == isa and name in hw.chip and (f"({isa})" in hw.chip) == bool(isa)
        advice.add(tuple(tuple(r.engine for r in recommend.recommendations(inv, ["llamacpp"], family))
                         for family in ("*", "qwen3", "qwen4", "qwen4exp", "glm_loop")))
    assert len(advice) == 1


@pytest.mark.parametrize("isa, wanted, runs", [
    ("sm_86", ("sm_86",), True),
    ("sm_80", ("sm_86",), False),
    ("sm_120", ("sm_121",), False),
    ("sm_90", ("sm_100+",), False),
    ("sm_100", ("sm_100+",), True),
    ("sm_130", ("sm_100+",), True),  # later than anything on sale
    ("gfx1201", ("sm_100+",), False),
    ("gfx1151", ("gfx1201", "gfx1151"), True),
    ("gfx1200", ("gfx1201",), False),
    ("", ("sm_86",), False),
    ("", ("sm_100+",), False),
    ("", (), True),
])
def test_an_engine_runs_where_its_kernels_do(isa, wanted, runs):
    assert recommend.runs_on_isa(isa, wanted) is runs


@pytest.mark.parametrize("capability, specialist", [
    ("8.0", None), ("8.6", "betelgeuse"), ("8.9", None), ("12.0", None), ("12.1", "bare"), (None, None),
])
def test_a_specialist_is_offered_only_for_the_one_instruction_set_it_is_built_for(capability, specialist):
    inv = host(os="linux", machine="x86_64", accels=(gpu("nvidia", "x", compute_capability=capability),))
    offered = {r.engine for r in recommend.recommendations(inv, ["llamacpp"], "qwen4exp")}
    assert offered & {"betelgeuse", "bare"} == ({specialist} if specialist else set())


def test_an_installed_specialist_does_not_hide_the_general_engines():
    recs = recommend.recommendations(nvidia_host(), ["betelgeuse", "llamacpp"], "qwen4exp")
    assert recs[0].engine == "vllm" and "betelgeuse" not in {r.engine for r in recs}
    assert [r.engine for r in recommend.recommendations(rdna_host("gfx1201"), ["plasm"], "qwen4")] == ["llamacpp"]


def test_the_card_with_the_most_memory_speaks_for_the_host_whatever_slot_it_is_in():
    def card(name, capability, gib):
        return Accelerator("gpu", "nvidia", name, "nvidia", compute_capability=capability,
                           dedicated_memory_bytes=gib << 30)

    small, large = card("NVIDIA GeForce RTX 3050", "8.6", 8), card("NVIDIA GeForce RTX 5090", "12.0", 32)
    for order in ((small, large), (large, small)):
        assert recommend.classify_host(host(os="linux", machine="x86_64", accels=order)).isa == "sm_120"
    # An iGPU first on the bus does not speak for the card beside it.
    igpu = Accelerator("gpu", "amd", "AMD Radeon Graphics", "amdgpu", gfx_target="gfx1036",
                       dedicated_memory_bytes=1 << 29)
    dgpu = Accelerator("gpu", "amd", "AMD Radeon RX 9070 XT", "amdgpu", gfx_target="gfx1201",
                       dedicated_memory_bytes=16 << 30)
    assert recommend.classify_host(host(os="linux", machine="x86_64", accels=(igpu, dgpu))).isa == "gfx1201"


def test_discrete_beats_integrated():
    hw = recommend.classify_host(host(
        os="linux", machine="x86_64",
        accels=(gpu("intel", "Intel Arc A380"), gpu("nvidia", "RTX 3090"))))
    assert hw.cls == "nvidia-cuda"


def test_cpu_only_fallback():
    hw = recommend.classify_host(host(os="linux", machine="x86_64", cpu="Xeon"))
    assert hw.cls == "cpu"


# ----------------------------------------------------------- model family ---

@pytest.mark.parametrize("model,family", [
    ("Qwen3.8-27B-MLX-4bit", "qwen38"),
    ("Qwen4-MoE-A22B", "qwen4exp"),
    ("Qwen3-30B-A3B-Instruct", "moe"),
    ("Qwen3-4B-4bit", "qwen3"),
    ("Nemotron-H-8B", "nemotron-h"),
    ("meta-models/Muse-Glimmer-1.5-30B", "muse_glimmer"),
    ("muse_glimmer_text", "muse_glimmer"),
    ("Mistral 5 Nano", "mistral5"),
    ("Mistral-5-Nano-95B-A7B-Q8_0.gguf", "mistral5"),
    ("Mistral-50B", "*"),
    ("mistralai/NemoChonk-Nano-95B-A7B-Preview", "nemochonk"),
    ("nvidia/Nemotron-Labs-Cascade-3-30B-A3B-GGUF", "nemotron_cascade3"),
    ("nemotron_cascade3", "nemotron_cascade3"),
    ("Inkling2-1B", "inkling"),
    ("gemma-3-4b", "gemma"),
    ("llama-3.1-8b", "*"),
    ("DeepSeek-V4.1-Flash-1214-MLX-Serve-Lossless", "deepseek_v41"),
    ("tencent/Hy4.1-flash", "hy_v4_flash"),
    ("AngelSlim/Hy4.1-flash-GGUF", "hy_v4_flash"),
    ("Xylolabs/Hy4-flash-DFly2-STQ", "hy_v4_flash"),
    ("hy_v4_flash", "hy_v4_flash"),
    ("hy4_flash", "hy_v4_flash"),  # TensorFold's family-dir spelling
    ("HyV4-flash-UD-Q4_K_XL.gguf", "hy_v4_flash"),
    ("hypothesis/Hy3-flash", "*"),
])
def test_classify_model(model, family):
    assert recommend.classify_model(model) == family


def test_hy_v4_flash_recommends_native_doors_not_just_sushi():
    """The family matrix routes beyond the macOS-only door: TensorFold (DFly2)
    and llama.cpp are claimed on every platform the matrix covers."""
    ranked = [r.engine for r in recommend.recommendations(mac(), ["llamacpp"], "hy_v4_flash")]
    assert ranked[0] == "sushi"
    assert "tensorfold" in ranked
    assert "llamacpp" not in ranked  # already installed is not a recommendation
    cuda = [getattr(r, "engine", r) for r in recommend.recommendations(cuda_host(), [], "hy_v4_flash")]
    assert cuda[0] == "tensorfold"
    assert set(cuda) == {"tensorfold", "llamacpp"}


def test_deepseek_v41_recommends_native_metal_packs():
    ranked = [r.engine for r in recommend.recommendations(mac(), ["llamacpp"], "deepseek_v41")]
    assert "mlx-serve" in ranked
    assert "omlx" in ranked
    assert "llamacpp" not in ranked


# ------------------------------------------------------------ recommend -----

def mac(accels=None):
    return host(accels=accels or (gpu("apple", "Apple M4 Pro"), npu()))


def cuda_host():
    return host(os="linux", machine="x86_64", accels=(gpu("nvidia", "GB10", compute_capability="12.1"),))


def test_mac_with_only_baseline_recommends_better():
    recs = recommend.recommendations(mac(), ["llamacpp"], "qwen38")
    ranked = [r.engine for r in recs]
    assert "omlx" in ranked
    assert "llamacpp" not in ranked


def test_tqllm_recommends_only_for_supported_families():
    on_qwen4 = recommend.recommendations(cuda_host(), ["llamacpp"], "qwen4")
    assert "tqllm" in [r.engine for r in on_qwen4]
    on_qwen38 = recommend.recommendations(mac(), ["llamacpp"], "qwen38")
    assert "tqllm" not in [r.engine for r in on_qwen38]


def test_top_engine_installed_means_no_recommendations():
    recs = recommend.recommendations(cuda_host(), ["vllm", "sglang"], "*")
    assert recs == []


def test_nothing_installed_recommends_the_whole_front():
    recs = recommend.recommendations(cuda_host(), [], "*")
    assert recs[0].engine == "vllm"


def test_hint_line_only_on_material_gain():
    recs = recommend.recommendations(cuda_host(), ["llamacpp"], "qwen4")
    line = recommend.hint_line(recs)
    assert line is not None
    assert "vLLM" in line and "2" in line and "splice engines install vllm" in line


def test_hint_line_silent_without_quantified_gain():
    recs = recommend.recommendations(
        mac(), ["omlx", "tqllm", "mlx-serve", "llamacpp"], "qwen38")
    assert recommend.hint_line(recs) is None


def test_every_matrix_engine_is_catalogued():
    for rows in recommend._MATRIX.values():
        for engines in rows.values():
            for r in engines:
                assert r.family in recommend.ENGINE_CATALOG, r.family


def test_tqllm_registered_and_detectable():
    assert "tqllm" in discovery.ENGINE_PORTS
    urls = discovery.default_endpoint_urls()
    assert "http://127.0.0.1:8500" in urls
    assert discovery.detect_family(
        "http://127.0.0.1:8500", {"served_by": "tqllm"}, get=lambda *a, **k: {}) == "tqllm"


def test_plasm_registered_and_detectable():
    assert "plasm" in discovery.ENGINE_PORTS
    urls = discovery.default_endpoint_urls()
    assert "http://127.0.0.1:18563" in urls
    assert discovery.detect_family(
        "http://127.0.0.1:18563", {"served_by": "plasm"}, get=lambda *a, **k: {}) == "plasm"


def test_plasm_recommended_on_the_two_targets_it_has_kernels_for():
    for target in ("gfx1201", "gfx1151"):
        recs = recommend.recommendations(rdna_host(target), ["llamacpp"], "qwen4")
        assert [r.engine for r in recs] == ["plasm"]


def test_plasm_skipped_for_unsupported_families():
    recs = recommend.recommendations(rdna_host("gfx1201"), ["llamacpp"], "qwen38")
    assert "plasm" not in [r.engine for r in recs]


def test_other_amd_stays_on_llamacpp():
    for target in ("gfx1100", None):
        recs = recommend.recommendations(rdna_host(target), [], "qwen4")
        assert [r.engine for r in recs] == ["llamacpp"]


def test_plasm_hint_silent_without_quantified_gain():
    recs = recommend.recommendations(rdna_host("gfx1201"), ["llamacpp"], "qwen4")
    assert recommend.hint_line(recs) is None


def test_betelgeuse_recommended_on_sm86_qwen4exp():
    """RTX 30-series (SM86) is Betelgeuse's published Tier-1 target and
    Qwen4-35B-A3B classifies as qwen4exp — the pair it is built for."""
    recs = recommend.recommendations(nvidia_host(), ["llamacpp"], "qwen4exp")
    assert "betelgeuse" in [r.engine for r in recs]


def test_betelgeuse_skipped_off_sm86_and_unsupported_families():
    # GB10 reports sm_121 — the published binary is SM86-only
    recs = recommend.recommendations(cuda_host(), ["llamacpp"], "qwen4exp")
    assert "betelgeuse" not in [r.engine for r in recs]
    # SM86 hardware, but a family Betelgeuse does not accelerate
    recs = recommend.recommendations(nvidia_host(), ["llamacpp"], "qwen38")
    assert "betelgeuse" not in [r.engine for r in recs]


def test_betelgeuse_registered_and_catalogued():
    assert "betelgeuse" in recommend.ENGINE_CATALOG
    plan = recommend.plan_install("betelgeuse")
    assert plan["kind"] == "manual"
    assert plan["verify_port"] == 8080
    assert any("Betelgeuse-AI/Betelgeuse" in s for s in plan["manual_steps"])


def test_plan_install_plasm_manual():
    plan = recommend.plan_install("plasm")
    assert plan["kind"] == "manual"
    assert plan["verify_port"] == 18563
    assert any("powderluv/plasm" in s for s in plan["manual_steps"])


# ----------------------------------------------------------------- install --

def test_plan_install_manual_engine():
    plan = recommend.plan_install("tqllm")
    assert plan["kind"] == "manual"
    assert plan["verify_port"] == 8500
    assert any("turbo-tan/tqllm" in s for s in plan["manual_steps"])


def test_run_install_dry_run_changes_nothing():
    ran = []
    plan, rc = recommend.run_install(
        "vllm", auto=True, dry_run=True,
        run=lambda argv, t: ran.append(argv))
    assert rc == 0 and plan["dry_run"] is True and ran == []


def test_run_install_never_silent_non_tty(monkeypatch):
    import sys
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    _plan, rc = recommend.run_install("vllm", auto=False, dry_run=False)
    assert rc == 2  # refused without --auto-install


def test_run_install_confirm_declined():
    ran = []
    _plan, rc = recommend.run_install(
        "vllm", auto=False, dry_run=False,
        confirm=lambda q: False, run=lambda argv, t: ran.append(argv))
    assert rc == 1 and ran == []


def test_run_install_executes_spec():
    ran = []
    _plan, rc = recommend.run_install(
        "vllm", auto=True, dry_run=False,
        which=lambda tool: f"/usr/bin/{tool}",
        run=lambda argv, t: ran.append(tuple(argv)))
    assert rc == 0 and ran == [("pipx", "install", "vllm")]


def test_run_install_reports_a_tool_that_cannot_start(capsys):
    def run(argv, timeout_s):
        raise OSError(8, "Exec format error", argv[0])

    _plan, rc = recommend.run_install(
        "vllm", auto=True, dry_run=False, which=lambda tool: f"/usr/bin/{tool}", run=run)
    assert rc == 5
    assert "Exec format error" in capsys.readouterr().err


def test_health_probe_of_a_port_that_does_not_speak_http():
    with socket.create_server(("127.0.0.1", 0)) as server:
        def answer():
            peer, _ = server.accept()
            with peer:
                peer.recv(4096)
                peer.sendall(b"SSH-2.0-OpenSSH_9.9\r\n")

        threading.Thread(target=answer, daemon=True).start()
        assert recommend.health_probe(server.getsockname()[1]) is False


def test_run_install_manual_refuses():
    plan, rc = recommend.run_install("tqllm", auto=True, dry_run=False)
    assert rc == 2 and plan["manual"] is True


def test_run_install_unknown_engine():
    assert recommend.run_install("not-an-engine", auto=True, dry_run=True) == (None, 2)


# ------------------------------------------------------- install catalog ---

# Every engine Joshua named as major must answer `splice engines install`.
MAJOR_ENGINES = (
    "tensorfold", "mlx-serve", "ollama", "ik-llamacpp", "llamacpp", "omlx",
    "omarchy-mlx", "vllm", "sglang", "strata", "sushi",
)


def test_major_engines_all_have_install_specs():
    for family in MAJOR_ENGINES:
        info = recommend.ENGINE_CATALOG[family]
        assert info.install is not None, family
        plan = recommend.plan_install(family)
        assert plan is not None and plan["engine"] == family


def test_every_catalog_spec_is_complete():
    for family, info in recommend.ENGINE_CATALOG.items():
        spec = info.install
        if spec is None:
            continue  # e.g. merlin: target engine in flight, no spec by design
        all_specs = [spec, *(sub for _, sub in spec.platform_specs)]
        for item in all_specs:
            if item.kind == "manual":
                assert item.manual_steps or info.upstream, family
            else:
                assert item.commands, family
                assert item.commands[0][0] in ("brew", "pipx", "pip", "curl", "winget"), family
            if item.kind != "manual":
                assert item.launch and item.verify_port, family


def test_plan_install_ollama_brew():
    plan = recommend.plan_install("ollama")
    assert plan["kind"] == "brew"
    assert plan["commands"] == [["brew", "install", "ollama"]]
    assert plan["verify_port"] == 11434
    assert "ollama pull" in plan["notes"]


def test_plan_install_ik_llamacpp_manual_source_build():
    plan = recommend.plan_install("ik-llamacpp")
    assert plan["kind"] == "manual"
    assert any("ikawrakow/ik_llama.cpp" in step for step in plan["manual_steps"])
    assert any("cmake" in step for step in plan["manual_steps"])
    assert plan["verify_port"] == 8080


def test_plan_install_sushi_brew_apple_silicon():
    plan = recommend.plan_install("sushi")
    assert plan["kind"] == "brew"
    assert plan["commands"] == [["brew", "install", "beamivalice/tap/sushi"]]
    assert plan["verify_port"] == 12345
    assert "Apple Silicon" in plan["notes"]


def test_plan_install_mlx_serve_is_automated_brew():
    plan = recommend.plan_install("mlx-serve")
    assert plan["kind"] == "brew"
    tools = [c[0] for c in plan["commands"]]
    assert tools == ["brew", "brew", "brew"]
    assert plan["commands"][1] == ["brew", "trust", "ddalcu/mlx-serve"]
    assert plan["commands"][2] == ["brew", "install", "mlx-serve"]


def test_plan_install_sglang_launch_uses_shipped_cli():
    # pipx exposes the `sglang` console script; `python -m sglang.launch_server`
    # does not resolve outside the pipx venv.
    assert "sglang serve" in recommend.plan_install("sglang")["launch"]


@pytest.mark.parametrize("family", MAJOR_ENGINES)
def test_run_install_dry_run_every_major_engine(family):
    plan, rc = recommend.run_install(family, auto=False, dry_run=True)
    assert rc == 0 and plan["dry_run"] is True and plan["engine"] == family


def test_run_install_ik_llamacpp_manual_prints_steps():
    import io
    err = io.StringIO()
    plan, rc = recommend.run_install("ik-llamacpp", auto=True, dry_run=False, err=err)
    assert rc == 2 and plan["manual"] is True
    text = err.getvalue()
    assert "ik_llama.cpp" in text and "cmake" in text


HOST_CLASSES = {
    "apple-silicon": lambda: mac(),
    "nvidia-cuda": cuda_host,
    "amd-vulkan": lambda: host(os="linux", machine="x86_64",
                               accels=(gpu("amd", "AMD Radeon RX 9070 XT"),)),
    "cpu": lambda: host(os="linux", machine="x86_64", cpu="Xeon"),
}


@pytest.mark.parametrize("cls", sorted(HOST_CLASSES))
def test_install_specs_resolve_on_every_host_class(cls):
    # InstallSpec is class-agnostic by design: the same verified plan must
    # resolve whether the host is Metal, CUDA, RDNA or CPU-only.
    for family in MAJOR_ENGINES:
        plan = recommend.plan_install(family)
        assert plan is not None and plan["engine"] == family, (cls, family)


def test_gguf_model_path_surfaces_both_llama_engines(tmp_path):
    gguf = tmp_path / "Qwen3-4B-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF")
    recs = recommend.recommendations(cuda_host(), [], "*", gguf)
    engines = [r.engine for r in recs]
    assert "llamacpp" in engines and "ik-llamacpp" in engines
    ik = next(r for r in recs if r.engine == "ik-llamacpp")
    assert ik.install_command == "splice engines install ik-llamacpp"
    assert not ik.installable  # manual spec: explicit steps, never silent


def test_sushi_pack_recommends_sushi_only_on_apple_silicon(tmp_path):
    pack = tmp_path / "Qwen4-35B-A3B-Sushi-STQ-4bpw"
    pack.mkdir()
    (pack / ".sushi-pull.json").write_text("{}")
    (pack / "model.safetensors").write_bytes(b"x")

    on_mac = recommend.recommendations(mac(), [], "*", pack)
    assert [r.engine for r in on_mac] == ["sushi"]
    assert on_mac[0].installable
    assert on_mac[0].install_command == "splice engines install sushi"

    on_cuda = recommend.recommendations(cuda_host(), [], "*", pack)
    assert "sushi" not in [r.engine for r in on_cuda]


def test_sushi_pack_format_detected_before_safetensors(tmp_path):
    pack = tmp_path / "pack"
    pack.mkdir()
    (pack / ".sushi-pull.json").write_text("{}")
    (pack / "weights.safetensors").write_bytes(b"x")
    wf = recommend.detect_weight_format(pack)
    assert wf.fmt == "sushi-stq"


def test_engines_install_sushi_dry_run_cli(capsys):
    code = main(["engines", "install", "sushi", "--dry-run"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["engine"] == "sushi"
    assert out["commands"] == [["brew", "install", "beamivalice/tap/sushi"]]


# -------------------------------------------------------------------- cli ---

@pytest.fixture
def cpu_inventory(monkeypatch):
    # These are CLI contract tests, not a request to enumerate the test host's GPUs.
    monkeypatch.setattr("hccomposer.cli.probe_host", lambda: host(os="linux", machine="x86_64", cpu="Fixture CPU"))


def test_engines_recommend_json(capsys, cpu_inventory):
    code = main(["engines", "recommend"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0
    assert out["hardware"]["class"]
    assert isinstance(out["recommendations"], list)


def test_engines_recommend_forced_family(capsys, cpu_inventory):
    code = main(["engines", "recommend", "--model-family", "qwen4"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["model_family"] == "qwen4"


def test_engines_install_dry_run(capsys):
    code = main(["engines", "install", "vllm", "--dry-run"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["dry_run"] is True


def test_engines_install_manual_is_refused(capsys):
    code = main(["engines", "install", "tqllm"])
    out = json.loads(capsys.readouterr().out)
    assert code == 2 and out["kind"] == "manual"


def test_engines_install_rejects_unknown(capsys):
    with pytest.raises(SystemExit):
        main(["engines", "install", "not-a-real-engine"])


# -------------------------------------------------------- startup hint ------

def _snapshot(tmp_path, families, models=("Qwen3-4B",)):
    engines = tuple(
        discovery.DiscoveredEngine(
            f"http://127.0.0.1:{8000 + i}", fam, models, True, 0.01, NOW)
        for i, fam in enumerate(families)
    )
    snap = discovery.TopologySnapshot(NOW, mac(), engines, ())
    store = discovery.TopologyStore(tmp_path / "state.json")
    store.save(snap)
    return tmp_path / "state.json"


def test_doctor_emits_one_hint_line(capsys, tmp_path, monkeypatch):
    state = _snapshot(tmp_path, ["llamacpp"], models=("Qwen4-Exp",))
    import hccomposer.service as svc
    monkeypatch.setattr(svc, "readiness", lambda url, timeout_s=2.0: (True, {"ready": True}))
    code = main(["doctor", "--state", str(state)])
    captured = capsys.readouterr()
    assert code == 0
    hint_lines = [line for line in captured.err.splitlines() if "faster" in line]
    assert len(hint_lines) <= 1


def test_hint_never_breaks_doctor_without_state(capsys, tmp_path, monkeypatch):
    import hccomposer.service as svc
    monkeypatch.setattr(svc, "readiness", lambda url, timeout_s=2.0: (True, {"ready": True}))
    code = main(["doctor", "--state", str(tmp_path / "missing.json")])
    assert code == 0


def test_hint_names_external_basis_not_this_host():
    recs = recommend.recommendations(mac(), ["llamacpp"], "qwen4")
    line = recommend.hint_line(recs)
    assert line is not None and "M5 Pro" in line
    assert " here" not in line and "would be" not in line


# ---------------------------------------------------- install reprofile ---

def _engines(url_fams_models, cost=False):
    out = []
    for url, fam, models in url_fams_models:
        out.append(discovery.DiscoveredEngine(
            url, fam, models, True, 0.01, NOW,
            cost=discovery.EngineCost("t", (1.0, 0.0, 0.0), (0.1, 0.0), "bench") if cost else None))
    return tuple(out)


def _install_args(tmp_path, engine="vllm", port=8002):
    state = _snapshot(tmp_path / "stored", ["omlx", "llamacpp"])
    out = tmp_path / "out"
    return state, out, [
        "engines", "install", engine, "--auto-install",
        "--state", str(state), "--out", str(out),
    ], f"http://127.0.0.1:{port}"


def _fake_install(monkeypatch, port, probe):
    monkeypatch.setattr(
        recommend, "run_install",
        lambda *a, **k: ({"verify_port": port, "launch": "serve"}, 0))
    monkeypatch.setattr(recommend, "wait_healthy", lambda *a, **k: True)
    monkeypatch.setattr(discovery, "probe_endpoint", lambda *a, **k: probe)


def test_install_reprofile_preserves_prior_engines(tmp_path, monkeypatch):
    state, _out, argv, url = _install_args(tmp_path)
    new = _engines([(url, "vllm", ("Qwen3-4B",))], cost=True)[0]
    _fake_install(monkeypatch, 8002, new)
    merged = discovery.TopologySnapshot(
        NOW, mac(), _engines([
            ("http://127.0.0.1:8000", "omlx", ("Qwen3-4B",)),
            ("http://127.0.0.1:8001", "llamacpp", ("Qwen3-4B",)),
            (url, "vllm", ("Qwen3-4B",)),
        ], cost=True), ())
    monkeypatch.setattr(discovery, "discover", lambda *a, **k: merged)
    code = main(argv)
    assert code == 0
    saved = discovery.TopologyStore(state).load()
    assert {e.family for e in saved.engines} == {"omlx", "llamacpp", "vllm"}


def test_install_reprofile_empty_models_leaves_state(tmp_path, monkeypatch):
    state, _out, argv, url = _install_args(tmp_path)
    probe = _engines([(url, "vllm", ())])[0]
    _fake_install(monkeypatch, 8002, probe)
    before = state.read_bytes()
    code = main(argv)
    assert code == 1 and state.read_bytes() == before


def test_install_reprofile_refuses_cohabitant(tmp_path, monkeypatch):
    state, _out, argv, url = _install_args(tmp_path, engine="sglang", port=8000)
    probe = _engines([(url, "vllm", ("Qwen3-4B",))])[0]
    _fake_install(monkeypatch, 8000, probe)
    before = state.read_bytes()
    code = main(argv)
    assert code == 1 and state.read_bytes() == before


def test_run_install_missing_binary():
    def run(argv, t):
        raise FileNotFoundError(argv[0])
    plan, rc = recommend.run_install("vllm", auto=True, dry_run=False, run=run)
    assert rc == 3 and plan["engine"] == "vllm"


def test_run_install_timeout():
    import subprocess
    def run(argv, t):
        raise subprocess.TimeoutExpired(list(argv), t)
    plan, rc = recommend.run_install("vllm", auto=True, dry_run=False, run=run,
                                     which=lambda tool: f"/usr/bin/{tool}")
    assert rc == 4 and plan["engine"] == "vllm"


def test_install_reprofile_preserves_custom_settings(tmp_path, monkeypatch):
    import json
    state, out, argv, url = _install_args(tmp_path)
    out.mkdir()
    custom = {'custom': {'url': 'http://localhost:8888', 'model': 'named', 'roles': ['decode']}}
    (out / 'route.json').write_text(json.dumps({'engines': custom, 'spec_url': 'http://localhost:9999'}))
    (out / 'plan.json').write_text(json.dumps({'model': {'n_layers': 12}}))
    engines = _engines([(url, 'vllm', ('test',))], cost=True)
    _fake_install(monkeypatch, 8002, engines[0])
    def probe(url, *, clock, now):
        assert now().tzinfo is not None
        return engines[0]
    monkeypatch.setattr(discovery, 'probe_endpoint', probe)
    monkeypatch.setattr(discovery, 'discover', lambda *a, **kw: discovery.TopologySnapshot(NOW, mac(), engines, ()))
    assert main(argv) == 0
    route = json.loads((out / 'route.json').read_text())
    assert route['spec_url'] == 'http://localhost:9999'
    assert route['engines']['custom'] == custom['custom']
    assert json.loads((out / 'plan.json').read_text())['model']['n_layers'] == 12


def test_empty_reprofile_leaves_identities_intact(tmp_path, monkeypatch):
    state, out, argv, url = _install_args(tmp_path)
    ident = out / 'identities' / 'specfabric-prior.json'
    ident.parent.mkdir(parents=True)
    ident.write_bytes(b'{}')
    before = state.read_bytes()
    _fake_install(monkeypatch, 8002, _engines([(url, 'vllm', ('test',))])[0])
    monkeypatch.setattr(discovery, 'discover', lambda *a, **kw: discovery.TopologySnapshot(NOW, mac(), (), ()))
    assert main(argv) == 1
    assert state.read_bytes() == before and ident.read_bytes() == b'{}'
    assert not (out / 'route.json').exists()


# --------------------------------------------------------- weight format ---

def _ptq_dir(tmp_path, name="model"):
    d = tmp_path / name
    d.mkdir()
    (d / "weights.PTQ1_0").write_bytes(b"ptq")
    (d / "config.json").write_text('{"model_type":"qwen3","quantization":"ternary"}')
    return d


def test_detect_ptq1_ternary_by_filename(tmp_path):
    f = recommend.detect_weight_format(_ptq_dir(tmp_path))
    assert f.fmt == "ptq1-ternary"
    assert "PTQ1_0" in f.note


def test_detect_pq2_gguf_routes_to_prism_not_stock_llamacpp(tmp_path):
    model = tmp_path / "Ternary-Bonsai-27B-PQ2_0.gguf"
    model.write_bytes(b"GGUF")
    f = recommend.detect_weight_format(model)
    assert f.fmt == "ptq1-ternary"
    assert "PQ2_0" in f.note
    recs = recommend.recommendations(nvidia_host(), [], "*", model_path=model)
    assert recs[0].engine == "prism"
    assert "llamacpp" not in {r.engine for r in recs}


def test_prism_install_steps_clone_the_published_fork():
    info = recommend.ENGINE_CATALOG["prism"]
    assert info.upstream == "PrismML-Eng/llama.cpp"
    step = info.install.manual_steps[0]
    assert "https://github.com/PrismML-Eng/llama.cpp && cd llama.cpp && cmake" in step


def test_detect_ptq1_ternary_by_config(tmp_path):
    d = tmp_path / "plain-dir"
    d.mkdir()
    (d / "config.json").write_text('{"model_type":"qwen3","quantization":"ternary","bonsai":true}')
    f = recommend.detect_weight_format(d)
    assert f.fmt == "ptq1-ternary"


def test_detect_gguf(tmp_path):
    f = tmp_path / "m.gguf"
    f.write_bytes(b"GGUF")
    assert recommend.detect_weight_format(f).fmt == "gguf"


def test_detect_safetensors(tmp_path):
    d = tmp_path / "hf"
    d.mkdir()
    (d / "model.safetensors").write_bytes(b"{}")
    f = recommend.detect_weight_format(d)
    assert f.fmt == "safetensors"


def test_detect_strata_checkpoint(tmp_path):
    d = tmp_path / "ckpt"
    d.mkdir()
    (d / "checkpoint.strata").write_bytes(b"{}")
    assert recommend.detect_weight_format(d).fmt == "strata"


def test_detect_unknown_and_missing(tmp_path):
    assert recommend.detect_weight_format(None).fmt == "unknown"
    assert recommend.detect_weight_format(tmp_path / "nope").fmt == "unknown"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert recommend.detect_weight_format(empty).fmt == "unknown"


def nvidia_host():
    return host(os="linux", machine="x86_64", cpu="x86",
                accels=(gpu("nvidia", "NVIDIA GeForce RTX 3090", compute_capability="8.6"),))


def test_ptq1_ternary_leads_prism_not_generic_engines(tmp_path):
    """PrismML PTQ1_0 case: a PTQ1_0 ternary pack must surface the PrismML
    llama.cpp fork — stock llama.cpp/vLLM/SGLang cannot decode 1.58-bit."""
    recs = recommend.recommendations(
        nvidia_host(), [], "*", model_path=_ptq_dir(tmp_path))
    assert recs, "expected a recommendation for a loadable ternary engine"
    assert recs[0].engine == "prism"
    assert "PrismML" in recs[0].title
    assert "PTQ1_0" in recs[0].reason
    # generic engines that cannot load the file are dropped
    assert "vllm" not in {r.engine for r in recs}
    assert "llamacpp" not in {r.engine for r in recs}


def test_gguf_leads_llamacpp_and_explains_format(tmp_path):
    m = tmp_path / "m.gguf"
    m.write_bytes(b"GGUF")
    recs = recommend.recommendations(nvidia_host(), [], "*", model_path=m)
    assert recs[0].engine == "llamacpp"
    assert "GGUF" in recs[0].reason


def test_strata_checkpoint_leads_strata(tmp_path):
    d = tmp_path / "ckpt"
    d.mkdir()
    (d / "checkpoint.strata").write_bytes(b"{}")
    recs = recommend.recommendations(nvidia_host(), [], "qwen4exp", model_path=d)
    assert recs[0].engine == "strata"


def test_unknown_format_falls_back_to_matrix(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    recs = recommend.recommendations(nvidia_host(), [], "*", model_path=empty)
    # matrix order preserved: vllm first on nvidia-cuda
    assert recs[0].engine == "vllm"


def test_no_model_path_is_unchanged():
    recs = recommend.recommendations(nvidia_host(), [], "*")
    assert recs[0].engine == "vllm"


def _safetensors_dir(tmp_path, name="hf", config=None):
    d = tmp_path / name
    d.mkdir()
    (d / "model.safetensors").write_bytes(b"{}")
    if config is not None:
        (d / "config.json").write_text(config)
    return d


def test_safetensors_on_apple_never_recommends_cuda_engines(tmp_path):
    """agent finding: format fits bypassed hw.cls — an HF safetensors dir on
    Apple Silicon surfaced vLLM/SGLang, which cannot run there. With no
    Apple-native safetensors fit the per-class matrix answers instead."""
    recs = recommend.recommendations(
        mac(), [], "*", model_path=_safetensors_dir(tmp_path))
    engines = {r.engine for r in recs}
    assert "vllm" not in engines and "sglang" not in engines
    assert engines & {"omlx", "mlx-serve", "llamacpp"}


def test_mlx_pack_on_nvidia_never_recommends_metal_engines(tmp_path):
    """agent finding: an MLX pack on a CUDA host surfaced oMLX — Metal only.
    No CUDA engine loads MLX packs, so the matrix fallback answers."""
    d = _safetensors_dir(tmp_path, config='{"quantization_config":{"quant_method":"mlx","bits":4}}')
    recs = recommend.recommendations(nvidia_host(), [], "*", model_path=d)
    engines = {r.engine for r in recs}
    assert "omlx" not in engines and "mlx-serve" not in engines
    assert "vllm" in engines


def test_mlx_pack_on_apple_leads_metal_engines(tmp_path):
    pack = tmp_path / "mlx-qwen"
    pack.mkdir()
    d = _safetensors_dir(pack, config='{"quantization":{"quant_method":"mlx"}}')
    recs = recommend.recommendations(mac(), [], "qwen35", model_path=d)
    assert [r.engine for r in recs] == ["mlx-serve", "omlx"]


def test_minified_config_still_detects_mlx(tmp_path):
    """agent finding: '"quant_method": "mlx"' needed exact ': ' spacing — a
    minified HF config fell through to safetensors. Markers are now
    spacing-tolerant."""
    d = _safetensors_dir(tmp_path, config='{"quantization_config":{"quant_method":"mlx","bits":4}}')
    assert recommend.detect_weight_format(d).fmt == "mlx"


def test_minified_config_still_detects_strata(tmp_path):
    d = tmp_path / "ckpt"
    d.mkdir()
    (d / "config.json").write_text('{"model_type":"strata"}')
    assert recommend.detect_weight_format(d).fmt == "strata"


def test_intel_xe_host_drops_cuda_and_metal_fits(tmp_path):
    """ptq1 on an Intel Xe host keeps the portable PrismML fork and drops
    tqllm (CUDA+Metal only)."""
    xe = host(os="linux", machine="x86_64", cpu="Xeon",
              accels=(gpu("intel", "Intel Arc A770"),))
    recs = recommend.recommendations(xe, [], "*", model_path=_ptq_dir(tmp_path))
    engines = [r.engine for r in recs]
    assert engines[0] == "prism"
    assert "tqllm" not in engines


# ------------------------------------------------ small-VRAM + OS gating ---

def win_cuda_host(vram_gb, name="NVIDIA GeForce RTX 4070"):
    """@NotisNetwork's box: a consumer discrete NVIDIA card on Windows."""
    return host(os="windows", machine="x86_64", cpu="x86",
                accels=(gpu("nvidia", name,
                            dedicated_memory_bytes=vram_gb * 2**30),))


def small_cuda_host(vram_gb=8, name="NVIDIA GeForce RTX 4070", capability="8.9"):
    return host(os="linux", machine="x86_64", cpu="x86",
                accels=(gpu("nvidia", name, compute_capability=capability,
                            dedicated_memory_bytes=vram_gb * 2**30),))


def test_8gb_windows_4070_ranks_llamacpp_ollama_not_vllm():
    """The @NotisNetwork catch: an 8 GB RTX 4070 on Windows used to get a
    ~2x vLLM install hint. The batched-serving gain needs KV headroom the
    card lacks and the engine cannot install on Windows at all."""
    recs = recommend.recommendations(win_cuda_host(8), [], "*")
    engines = [r.engine for r in recs]
    assert engines[0] == "llamacpp"
    assert "ollama" in engines[:2]
    assert "vllm" not in engines and "sglang" not in engines


def test_8gb_linux_4070_ranks_llamacpp_ollama_not_vllm():
    recs = recommend.recommendations(small_cuda_host(8), [], "*")
    engines = [r.engine for r in recs]
    assert engines[:2] == ["llamacpp", "ollama"]
    assert "vllm" not in engines and "sglang" not in engines


def test_small_vram_hint_never_names_a_serving_engine():
    recs = recommend.recommendations(win_cuda_host(8), [], "*")
    line = recommend.hint_line(recs)
    # no quantified gain survives on the small card -> silent, and vLLM's
    # ~2x claim can never print for an engine that cannot run here
    assert line is None


def test_small_vram_rank_holds_for_supported_tqllm_families():
    """Even a family tqllm accelerates keeps the GGUF engines on top."""
    recs = recommend.recommendations(small_cuda_host(8), [], "qwen4")
    assert recs[0].engine == "llamacpp"
    assert recs[1].engine == "ollama"


def test_12gb_sm86_keeps_llamacpp_lead_with_specialist_behind():
    """A 12 GB RTX 3060 is still small-VRAM; the SM86 specialist fills in
    behind the portable leads for the family it accelerates."""
    recs = recommend.recommendations(
        small_cuda_host(12, "NVIDIA GeForce RTX 3060", "8.6"), [], "qwen4exp",
    )
    engines = [r.engine for r in recs]
    assert engines[:2] == ["llamacpp", "ollama"]
    assert "betelgeuse" in engines
    assert "vllm" not in engines


def test_12gb_boundary_still_small_vram():
    recs = recommend.recommendations(small_cuda_host(12), [], "*")
    assert recs[0].engine == "llamacpp"
    assert "vllm" not in {r.engine for r in recs}


@pytest.mark.parametrize("mib,name", [
    (16384, "RTX 4060 Ti"),
    (16311, "RTX 5060 Ti"),  # driver-reserved memory
])
def test_16gb_cuda_prefers_native_decode_but_keeps_batch_options(mib, name):
    inv = host(os="linux", machine="x86_64",
               accels=(gpu("nvidia", name, dedicated_memory_bytes=mib << 20),))
    recs = recommend.recommendations(inv, [])
    engines = [r.engine for r in recs]
    assert engines[0] == "llamacpp" and engines.count("llamacpp") == 1
    assert "ollama" not in engines
    assert {"vllm", "sglang"} <= set(engines)
    assert "llama-server (CUDA)" in recs[0].reason and "SandRunes" in recs[0].reason
    assert recommend.hint_line(recs) is None
    assert not recommend.recommendations(inv, ["llamacpp"])


@pytest.mark.parametrize("vendor,name", [("amd", "Radeon RX 7600 XT"), ("intel", "Arc A770")])
def test_16gb_vulkan_names_native_backend(vendor, name):
    inv = host(os="linux", machine="x86_64",
               accels=(gpu(vendor, name, dedicated_memory_bytes=16 << 30),))
    recs = recommend.recommendations(inv, [])
    assert [r.engine for r in recs] == ["llamacpp"]
    assert "16 GiB" in recs[0].reason and "llama-server (Vulkan)" in recs[0].reason
    assert "CUDA" not in recs[0].reason


def test_16gb_windows_keeps_os_gate_and_family_fallback():
    recs = recommend.recommendations(win_cuda_host(16), [], "qwen4")
    assert recs[0].engine == "llamacpp"
    assert not {"ollama", "vllm", "sglang"} & {r.engine for r in recs}


def test_16gb_respects_format_and_family_gates(tmp_path):
    inv = small_cuda_host(16)
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    recs = recommend.recommendations(inv, [], model_path=gguf)
    assert [r.engine for r in recs] == ["llamacpp", "ik-llamacpp"]
    assert "llama-server (CUDA)" in recs[0].reason and "GGUF container" in recs[0].reason
    hf = _safetensors_dir(tmp_path)
    assert recommend.recommendations(inv, [], model_path=hf)[0].engine == "vllm"
    assert not recommend.recommendations(inv, [], "glm_loop")


def test_larger_cuda_card_keeps_batched_lead():
    recs = recommend.recommendations(small_cuda_host(24), [])
    assert recs[0].engine == "vllm"
    assert recommend.hint_line(recs) is not None


def test_zero_vram_probe_never_gates():
    # a 0-byte probe is an unknown, not a 0.0 GiB card
    inv = host(os="linux", machine="x86_64", cpu="x86",
               accels=(gpu("nvidia", "NVIDIA GeForce RTX 4070",
                           dedicated_memory_bytes=0),))
    recs = recommend.recommendations(inv, [], "*")
    assert recs[0].engine == "vllm"


def test_negative_vram_sentinel_never_gates():
    # a negative sentinel is an unknown probe, not a 0 GiB card
    inv = host(os="linux", machine="x86_64", cpu="x86",
               accels=(gpu("nvidia", "NVIDIA GeForce RTX 4070",
                           dedicated_memory_bytes=-1),))
    recs = recommend.recommendations(inv, [], "*")
    assert recs[0].engine == "vllm"


def test_unknown_vram_never_gates():
    # no dedicated_memory_bytes reported -> the probe is the honest
    # signal, so the serving rows keep their normal order
    recs = recommend.recommendations(cuda_host(), [], "*")
    assert recs[0].engine == "vllm"


@pytest.mark.parametrize("beside", [
    gpu("intel", "intel i915 GPU"),  # sysfs reports no memory for it
    gpu("intel", "Intel Graphics", unified_memory=True),  # with vulkaninfo installed
    gpu("amd", "AMD Radeon Graphics", dedicated_memory_bytes=512 << 20, unified_memory=True),
    gpu("amd", "AMD Radeon RX 7900 XTX", dedicated_memory_bytes=24 << 30, gfx_target="gfx1100"),
], ids=["igpu-sysfs", "igpu-vulkan", "amd-igpu", "24-gb-radeon"])
@pytest.mark.parametrize("family", ["*", "qwen4exp", "glm_loop"])
def test_another_vendors_gpu_does_not_change_what_fits(beside, family):
    """CUDA engines cannot use the memory of an iGPU or a Radeon: beside one, an NVIDIA card gets the same advice."""
    card = gpu("nvidia", "x", dedicated_memory_bytes=8 << 30, compute_capability="12.0")

    def machine(*accels):
        return dataclasses.replace(host(os="linux", machine="x86_64", cpu="x86", accels=accels), ram_bytes=1024 << 30)

    def advice(inv):
        return [r.engine for r in recommend.recommendations(inv, [], family)], recommend.no_fit_note(inv, family)

    alone = advice(machine(card))
    assert "vllm" not in alone[0]  # the serving row asks for 15 GiB, GLM-5.4 for 872
    assert "this host has 8 GiB" in alone[1] or family != "glm_loop"
    assert advice(machine(card, beside)) == advice(machine(beside, card)) == alone


def test_an_integrated_gpu_does_not_speak_for_a_card_of_any_vendor():
    """The order of the vendors decides between cards, not between a card and the processor's own graphics."""
    def cls(*accels):
        return {recommend.classify_host(host(os="linux", machine="x86_64", cpu="x86", accels=order)).cls
                for order in (accels, accels[::-1])}

    igpu = gpu("amd", "AMD Radeon Graphics", dedicated_memory_bytes=512 << 20, unified_memory=True)
    arc = gpu("intel", "Intel Arc B580", unified_memory=False)
    assert cls(igpu, arc) == {"intel-xe"}
    assert cls(igpu) == {"amd-vulkan"}
    # Without vulkaninfo nothing says which one is integrated, and between two cards the order still decides.
    assert cls(dataclasses.replace(igpu, unified_memory=None), arc) == {"amd-vulkan"}
    assert cls(gpu("nvidia", "x"), gpu("amd", "y", unified_memory=False)) == {"nvidia-cuda"}
    # GB10 is unified memory and has no card beside it.
    assert cls(gpu("nvidia", "NVIDIA GB10", unified_memory=True)) == {"nvidia-cuda"}


def test_unified_memory_not_counted_as_discrete_vram():
    inv = host(os="linux", machine="x86_64", cpu="x86",
               accels=(gpu("nvidia", "NVIDIA GB10",
                           dedicated_memory_bytes=8 * 2**30,
                           unified_memory=True),))
    recs = recommend.recommendations(inv, [], "*")
    assert recs[0].engine == "vllm"


def test_windows_filters_linux_only_engines_on_big_card():
    """OS gating is independent of VRAM: a 24 GB card on Windows still
    cannot run the Linux-only serving engines."""
    recs = recommend.recommendations(win_cuda_host(24), [], "*")
    engines = {r.engine for r in recs}
    assert "vllm" not in engines and "sglang" not in engines
    assert "llamacpp" in engines


def test_windows_filters_format_fits_too(tmp_path):
    """A safetensors dir on Windows cannot surface vLLM/SGLang via the
    format-fit path either — runs_on gates every row."""
    d = tmp_path / "hf"
    d.mkdir()
    (d / "model.safetensors").write_bytes(b"{}")
    recs = recommend.recommendations(
        win_cuda_host(24), [], "*", model_path=d)
    engines = {r.engine for r in recs}
    assert "vllm" not in engines and "sglang" not in engines


def test_installable_flag_marks_brew_specs_off_windows():
    recs = recommend.recommendations(win_cuda_host(8), [], "*")
    by_engine = {r.engine: r for r in recs}
    assert by_engine["llamacpp"].installable is True  # Windows winget install spec
    assert by_engine["ollama"].installable is False  # brew-only spec has no Windows path


# --------------------------------------------------------------- GLM-5.4 ---

GIB = 1 << 30


def server(vendor, name, isa, count, gib, os="linux"):
    facts = {"compute_capability" if vendor == "nvidia" else "gfx_target": isa}
    return host(os=os, machine="x86_64", accels=[gpu(vendor, name, dedicated_memory_bytes=gib * GIB, **facts)] * count)


@pytest.mark.parametrize("name,family", [
    ("zai-org/GLM-5.4", "glm_loop"), ("RadixArk/GLM-5.4-NVFP4", "glm_loop"), ("GLM-5.4-Q2_K.gguf", "glm_loop"),
    ("glm_loop", "glm_loop"), ("zai-org/GLM-5.3", "*"), ("zai-org/GLM-4.5", "*"), ("GLM-5.40", "*"),
])
def test_glm_5_4_is_its_own_family(name, family):
    assert recommend.classify_model(name) == family


@pytest.mark.parametrize("inv,engines", [
    (server("nvidia", "NVIDIA GB300", "10.3", 4, 277), ["vllm", "sglang"]),
    (server("nvidia", "NVIDIA B300", "10.3", 8, 277), ["vllm", "sglang"]),
    (server("nvidia", "NVIDIA B200", "10.0", 4, 180), ["sglang"]),  # NVFP4 fits, MXFP8 does not
    (server("nvidia", "A card from next year", "13.0", 8, 277), ["vllm", "sglang"]),
    (server("amd", "AMD Instinct MI350X", "gfx950", 8, 288), ["vllm"]),
    # The published weights need sm_100 or gfx950 kernels, whatever the memory.
    (server("nvidia", "NVIDIA H200", "9.0", 8, 141), []),
    (server("nvidia", "NVIDIA B300", None, 8, 277), []),  # an old driver that does not report it
    (server("amd", "AMD Radeon RX 9070", "gfx1201", 1, 16), []),
    (server("nvidia", "NVIDIA GeForce RTX 5090", "12.0", 1, 32), []),
    (server("nvidia", "NVIDIA GeForce RTX 5060", "12.0", 1, 8), []),
    (server("nvidia", "NVIDIA B300", "10.3", 8, 277, os="windows"), []),
    (host(accels=(gpu("apple", "Apple M4 Pro", unified_memory=True), npu())), []),
])
def test_glm_5_4_is_offered_only_where_it_fits(inv, engines, tmp_path):
    # A weight format on disk must not bring the generic engines back.
    (tmp_path / "model.safetensors").touch()
    for path in (None, tmp_path):
        recs = recommend.recommendations(inv, [], "glm_loop", path)
        assert [r.engine for r in recs] == engines
    # The released packages cannot load the model yet, so nothing is installed automatically.
    assert not any(r.installable for r in recs)
    assert all(r.install_command.startswith("docker pull ") for r in recs)
    assert bool(recommend.no_fit_note(inv, "glm_loop")) == (not engines)
    assert recommend.no_fit_note(inv, "qwen3") == ""


def test_a_same_vendor_cards_memory_counts_only_where_its_isa_serves():
    """A card that cannot run a row's kernels does not add its memory to it: the sm_100 row sees only sm_100 cards."""
    def machine(*accels):
        return dataclasses.replace(
            host(os="linux", machine="x86_64", cpu="x86", accels=accels), ram_bytes=1024 << 30)

    big = gpu("nvidia", "NVIDIA B200", dedicated_memory_bytes=256 * GIB, compute_capability="10.0")
    small = gpu("nvidia", "NVIDIA A100", dedicated_memory_bytes=64 * GIB, compute_capability="8.0")
    mixed = machine(big, small, small, small)
    # 448 GiB over every NVIDIA card looks like a fit for the 435 GiB sm_100+ row; only 256 GiB can run it.
    assert [r.engine for r in recommend.recommendations(mixed, [], "glm_loop")] == []
    assert "this host has 256 GiB" in recommend.no_fit_note(mixed, "glm_loop")
    # Two sm_100 cards do reach the row: memory counts where the instruction set serves.
    pair = machine(big, big, small, small, small)
    assert [r.engine for r in recommend.recommendations(pair, [], "glm_loop")] == ["sglang"]


def test_the_cli_says_why_glm_5_4_has_no_engine_here(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("hccomposer.cli.probe_host", lambda: server("nvidia", "NVIDIA GeForce RTX 3090", "8.6", 1, 24))
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "weights"
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"model_type": "glm_loop"}))
    (folder / "model.safetensors").touch()
    for args in (["--model-family", "glm_loop"], ["--model-path", str(folder)], ["--model-path", "GLM-5.4-NVFP4"]):
        assert main(["engines", "recommend", "--state", str(tmp_path / "none.json"), *args]) == 0
        out = capsys.readouterr()
        assert json.loads(out.out)["recommendations"] == []
        assert "(sm_100 or later, gfx950) with at least 435 GiB in total; this host has 0 GiB" in out.err
        assert "reports sm_86" in out.err
