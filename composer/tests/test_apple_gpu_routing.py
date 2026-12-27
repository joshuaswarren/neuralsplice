"""Apple GPU route admission on synthetic inventories; no device or server probes."""

import json
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from hccomposer import cli, hardware
from hccomposer.apple_gpu import WIRED_RESIDENCY_MIN_BYTES, Regime, Requirement, classify
from hccomposer.hardware import Accelerator, HostInventory
from hccomposer.planfile import load_plan
from hccomposer.router import AUTO, RouteError, _RootPrefix, load_router

GIB = 1 << 30


def apple(chip="M5", cores=10, ram=48 * GIB, *, os="darwin"):
    name = f"Apple {chip}" if chip else None
    gpu = Accelerator(kind="gpu", vendor="apple", name=f"{name or 'Apple'} GPU", driver="metal",
                      unified_memory=True, cores=cores)
    return HostInventory("fixture", os, "fixture", "arm64", name, 8, ram, (gpu,), (), "fixture")


@pytest.mark.parametrize("chip,cores,regime", [
    ("M1", 8, Regime.static), ("M2 Ultra", 76, Regime.static), ("M2", None, Regime.static),
    ("M3 Max", 40, Regime.dynamic), ("M4", 10, Regime.dynamic), ("M4", None, Regime.dynamic),
    ("M5", 10, Regime.narrow), ("M6", 12, Regime.narrow),
    ("M5 Max", 40, Regime.wide), ("M5 Ultra", 80, Regime.wide), ("M6 Max", 48, Regime.wide),
    ("M5 Max", None, None), ("M5", 9, None), ("M6", 13, None), ("M5 Pro", 20, None),
    ("M6 Max", 39, None), ("M6 Ultra", 81, None), ("M6", True, None),
    ("M7", 10, None), (None, 40, None),
])
def test_four_regimes_use_generation_then_reported_core_count(chip, cores, regime):
    gpu = classify(apple(chip, cores))
    assert gpu.regime == regime
    assert gpu.report()["regime"] == regime
    assert bool(gpu.report()["pressure"]) == (regime is not None)


@pytest.mark.parametrize("ram,allowed", [(24 * GIB, False), (36 * GIB - 1, False),
                                        (36 * GIB, True), (48 * GIB, True), (None, False), (True, False)])
def test_wired_residency_gate_is_independent_of_narrow_wide(ram, allowed):
    assert WIRED_RESIDENCY_MIN_BYTES == 36 * GIB
    req = Requirement.parse({"wired_residency": True})
    for chip, cores in (("M4", 10), ("M6", 12), ("M5 Max", 40)):
        gpu = classify(apple(chip, cores, ram))
        assert gpu.wired_residency_eligible is allowed
        assert (req.blocked(gpu) is None) is allowed


def test_unknown_discrete_ambiguous_and_conflicting_inventory_cannot_borrow_class():
    host = apple("M5 Max", 40)
    gpu = host.accelerators[0]
    ane = Accelerator("npu", "apple", "Apple Neural Engine", "coreml", unified_memory=True)
    ed = Accelerator("gpu", "amd", "Radeon", "metal", unified_memory=False, cores=40)
    for accelerators in ((ane,), (ed,), (replace(gpu, unified_memory=False),), (gpu, gpu)):
        profile = classify(replace(host, accelerators=accelerators))
        assert profile.regime is None and not profile.wired_residency_eligible
    assert classify(replace(host, cpu_model="Apple M2")).chip is None
    assert classify(replace(host, accelerators=(gpu, ane, ed))).regime == Regime.wide
    # Linux may report the chip in devicetree but not report its core count.
    linux = apple("M6", None, os="linux")
    linux = replace(linux, cpu_model="Apple Mac mini (M6)",
                    accelerators=(replace(linux.accelerators[0], name="Apple G18", driver="aurora"),))
    assert classify(linux).chip == "M6"
    assert classify(linux).regime is None


def test_real_inventory_parser_preserves_apple_core_count_without_using_metal_api_as_family():
    responses = {
        ("sysctl", "-n", "machdep.cpu.brand_string"): "Apple M5 Max",
        ("sysctl", "-n", "hw.memsize"): str(36 * GIB),
        ("sysctl", "-n", "hw.optional.arm64"): "1",
        ("system_profiler", "SPDisplaysDataType", "-json"): json.dumps({"SPDisplaysDataType": [{
            "sppci_model": "Apple M5 Max", "sppci_cores": "40",
            "spdisplays_mtlgpufamilysupport": "spdisplays_metal4", "spdisplays_vendor": "Apple",
        }]}),
    }
    gpu = classify(hardware.probe_host(system="darwin", run=lambda argv: responses[tuple(argv)]))
    assert (gpu.regime, gpu.cores, gpu.wired_residency_eligible) == (Regime.wide, 40, True)


def config():
    names = {"portable": 100, "static": 6, "dynamic": 5, "narrow": 1, "wide": 4, "resident": 0.5}
    return {
        "engines": {name: {"prefill_s": [0, cost / 1000, 0], "decode_s": [cost / 100, 0]}
                    for name, cost in names.items()},
        "modes": [{"type": "single", "engine": name} for name in names],
        "apple_gpu": {
            "static": {"regime": Regime.static}, "dynamic": {"regime": Regime.dynamic},
            "narrow": {"regime": Regime.narrow}, "wide": {"regime": Regime.wide},
            "resident": {"regime": Regime.wide, "wired_residency": True},
        },
    }


def put(path, data):
    path.write_text(json.dumps(data))
    return path


def run_plan(tmp_path, capsys, plan, *flags):
    path = put(tmp_path / "plan.json", plan)
    rc = cli.main(["plan", str(path), "--prompt", "128", "--max-prompt", "256", *flags])
    return rc, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("chip,cores,ram,winner", [
    ("M1 Ultra", 64, 64 * GIB, "static"), ("M4", 10, 48 * GIB, "dynamic"),
    ("M6", 12, 48 * GIB, "narrow"), ("M5 Max", 40, 24 * GIB, "wide"),
    ("M5 Ultra", 80, 36 * GIB, "resident"), ("M5 Max", 40, None, "wide"),
    ("M5 Max", None, 64 * GIB, "portable"), ("M5 Pro", 20, 64 * GIB, "portable"),
])
def test_plan_chooses_only_matching_measured_variants(monkeypatch, tmp_path, capsys, chip, cores, ram, winner):
    monkeypatch.setattr(hardware, "probe_host", lambda: apple(chip, cores, ram))
    rc, report = run_plan(tmp_path, capsys, config(), "--assume-active")
    assert rc == 0
    assert report["plan"]["chosen"]["label"] == f"single:{winner}"
    assert {s["winner"] for s in report["segments"]} == {f"single:{winner}"}
    assert set(report["gated"]) == set(report["hardware_gated"])
    assert report["apple_gpu"]["cores"] == cores
    if chip == "M5 Max" and cores == 40:
        assert "36 GiB" in report["hardware_gated"]["single:resident"]


def test_tagged_modes_cannot_win_on_non_apple_host(monkeypatch, tmp_path, capsys):
    host = replace(apple(), accelerators=(Accelerator("gpu", "nvidia", "generic", "cuda"),))
    monkeypatch.setattr(hardware, "probe_host", lambda: host)
    _, report = run_plan(tmp_path, capsys, config(), "--assume-active")
    assert report["plan"]["chosen"]["label"] == "single:portable"
    assert "no unambiguous local Apple" in report["hardware_gated"]["single:narrow"]


def test_untagged_plan_does_not_probe_and_keeps_legacy_json(monkeypatch, tmp_path, capsys):
    def refuse():
        pytest.fail("an untagged plan probed hardware")
    monkeypatch.setattr(hardware, "probe_host", refuse)
    plan = config()
    del plan["apple_gpu"]
    _, report = run_plan(tmp_path, capsys, plan)
    assert report["plan"]["chosen"]["label"] == "single:resident"
    assert "apple_gpu" not in report and "hardware_gated" not in report


def test_all_hardware_exclusions_report_no_single_fallback(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(hardware, "probe_host", lambda: apple("M5 Max", None, 48 * GIB))
    plan = config()
    plan["modes"] = [m for m in plan["modes"] if m["engine"] != "portable"]
    rc, report = run_plan(tmp_path, capsys, plan)
    assert rc == 1 and report["segments"] == []
    assert report["error"] == "no eligible single-engine fallback"
    assert "GPU core count unreported" in report["hardware_gated"]["single:wide"]


def test_parity_override_cannot_admit_incompatible_split_endpoints(monkeypatch, tmp_path, capsys):
    plan = config()
    plan["links"] = {"loopback": {"rtt_s": 0.0001, "Bps": 1e9}}
    plan["model"] = {"n_layers": 1, "n_heads": 2, "n_kv_heads": 1, "head_dim": 16, "kv_bytes_per_elem": 2}
    plan["modes"] += [
        {"type": "xkv", "prefill": "wide", "decode": "portable", "link": "loopback",
         "layer_pipelined": False, "handoff_s": 0},
        {"type": "specfabric", "draft": "portable", "target": "wide", "link": "loopback",
         "acceptance": 0.7, "scoring": "batched"},
    ]
    monkeypatch.setattr(hardware, "probe_host", lambda: apple("M6", 12))
    _, report = run_plan(tmp_path, capsys, plan, "--assume-active")
    assert sum(k.startswith(("xkv:", "specfabric:")) for k in report["hardware_gated"]) == 2
    monkeypatch.setattr(hardware, "probe_host", lambda: apple("M5 Max", 40))
    _, report = run_plan(tmp_path, capsys, plan)
    assert sum(k.startswith(("xkv:", "specfabric:")) for k in report["gated"]) == 2
    assert not any(k.startswith(("xkv:", "specfabric:")) for k in report["hardware_gated"])


@pytest.mark.parametrize("rules,match", [
    (None, "must map engine"), ({"does-not-exist": {"regime": Regime.wide}}, "unknown engine"),
    ({"narrow": {"regime": "apple-guess"}}, "apple_gpu.narrow"),
    ({"narrow": {"regime": None}}, "apple_gpu.narrow"),
    ({"narrow": {"regime": Regime.narrow, "wired_residency": "false"}}, "boolean"),
    ({"narrow": {"requires_ram_gb": 36}}, "expected an object"),
    ({"narrow": {}}, "expected a regime"),
])
def test_invalid_plan_policy_refuses_before_any_probe(monkeypatch, tmp_path, rules, match):
    monkeypatch.setattr(hardware, "probe_host", lambda: pytest.fail("probed before parsing"))
    with pytest.raises(ValueError, match=match):
        load_plan(put(tmp_path / "plan.json", {**config(), "apple_gpu": rules}))


def route_file(tmp_path, remote=None):
    plan = config()
    put(tmp_path / "plan.json", plan)
    engines = {name: {"url": "http://127.0.0.1:9010", "model": f"{name}-model"} for name in plan["engines"]}
    engines["wide"]["url"] = remote or "http://[::1]:9011"
    return put(tmp_path / "route.json", {"plan": "plan.json", "ledger": "ledger", "engines": engines})


@pytest.mark.parametrize("remote", ["http://elsewhere.invalid:9011", "http://127.0.0.1.example.invalid:9011"])
def test_route_does_not_admit_remote_variant_using_local_cores(monkeypatch, tmp_path, remote):
    monkeypatch.setattr(hardware, "probe_host", lambda: apple("M5 Max", 40, 24 * GIB))
    router = load_router(route_file(tmp_path, remote))
    assert set(router.endpoints) == {"portable"}
    assert router.decide(128, 16, AUTO, {"portable"}).mode == "single:portable"
    with pytest.raises(RouteError, match="loopback endpoint") as err:
        router.decide(128, 16, "single:wide", {"wide", "portable"})
    assert err.value.status == 503


def test_route_admits_matching_ipv6_loopback_and_refuses_forced_other_regime(monkeypatch, tmp_path):
    monkeypatch.setattr(hardware, "probe_host", lambda: apple("M5 Max", 40, 24 * GIB))
    router = load_router(route_file(tmp_path))
    assert set(router.endpoints) == {"portable", "wide"}
    assert router.decide(128, 16, AUTO, set(router.endpoints)).mode == "single:wide"
    with pytest.raises(RouteError, match="needs apple10\\+-narrow"):
        router.decide(128, 16, "single:narrow", set(router.endpoints))


@pytest.fixture
def lease_route(monkeypatch, tmp_path):
    """Load an Apple-aware plan and capture worker calls without any network."""
    monkeypatch.setattr(hardware, "probe_host", lambda: apple("M5 Max", 40, 24 * GIB))

    def start(wide=None, portable=None, *, unhealthy=()):
        path = route_file(tmp_path)
        doc = json.loads(path.read_text())
        doc["conversation_cache_mib"] = 1
        doc["engines"]["wide"].update(wide or {})
        doc["engines"]["portable"].update(portable or {})
        router = load_router(put(path, doc))
        seen = []

        def run(mode, body, stages, **overrides):
            seen.append((mode.label, body["model"], overrides.get("root_epoch")))
            return {"choices": [{"text": mode.label}]}

        monkeypatch.setattr(router, "_healthy_engines", lambda: set(router.endpoints) - set(unhealthy))
        monkeypatch.setattr(router, "_run", run)
        return router, seen

    return start


LEASE_REQUEST = {
    "prompt": [41, 42, 43], "max_tokens": 4, "session": "fixture-session", "root_prefix": 2,
    "group_id": "fixture-adapter",
}


@pytest.mark.parametrize("model", ["portable-model", "portable-alias"])
@pytest.mark.parametrize("parked", [False, True])
def test_apple_root_owner_cannot_override_a_portable_model_request(lease_route, model, parked):
    router, seen = lease_route(portable={"aliases": ["portable-alias"]})
    first = router.complete({**LEASE_REQUEST, "model": "single:wide"})
    if parked:
        assert router.drop_root(LEASE_REQUEST["session"]) == 1
    different = router.complete({**LEASE_REQUEST, "model": model})
    assert [label for label, _, _ in seen] == ["single:wide", "single:portable"]
    assert different["model"] == "single:portable"
    assert different["timings"]["lease_new"] == 1
    assert different["timings"]["root_epoch"] != first["timings"]["root_epoch"]


@pytest.mark.parametrize("wide,unhealthy,reason", [
    ({"roles": ["decode"]}, (), "wide has no prefill role"),
    ({"xkv": True}, (), "no paired tokenizer"),
    ({}, ("wide",), "wide not healthy"),
])
def test_ineligible_owner_cannot_restore_a_removed_single_mode(lease_route, wide, unhealthy, reason):
    router, seen = lease_route(wide=wide, unhealthy=unhealthy)
    # A split's decode side can own a root without being runnable as a single.
    root = _RootPrefix(LEASE_REQUEST["session"], [41, 42], LEASE_REQUEST["group_id"])
    lease, _, _ = router._root_lease(root, "wide")
    router._release_root(lease)
    decision = router.complete({**LEASE_REQUEST, "model": AUTO, "decide_only": True})
    assert decision["mode"] == "single:portable"
    assert any("single:wide:" in line and reason in line for line in decision["unavailable"])
    assert not seen


def test_eligible_warm_owner_keeps_its_own_estimate_and_never_overrides_a_pin(lease_route):
    router, seen = lease_route(wide={"aliases": ["shared"]}, portable={"aliases": ["shared"]})
    expected = router.complete({**LEASE_REQUEST, "model": "single:portable", "decide_only": True})
    first = router.complete({**LEASE_REQUEST, "model": "single:portable"})
    assert router.decide(3, 4, "shared", set(router.endpoints)).mode == "single:wide"
    warm = router.complete({**LEASE_REQUEST, "model": "shared", "decide_only": True})
    assert warm["mode"] == "single:portable" and not warm["forced"]
    assert warm["estimate_s"] == expected["estimate_s"]
    assert warm["endpoints"] == expected["endpoints"]
    repeat = router.complete({**LEASE_REQUEST, "model": "shared"})
    assert repeat["timings"]["root_epoch"] == first["timings"]["root_epoch"]
    assert repeat["timings"]["lease_new"] == 0
    pinned = router.complete({**LEASE_REQUEST, "model": "single:wide", "decide_only": True})
    assert pinned["mode"] == "single:wide" and pinned["forced"]
    assert [label for label, _, _ in seen] == ["single:portable", "single:portable"]


def test_serve_cannot_bypass_apple_plan_through_native_model_id_door(monkeypatch, tmp_path):
    monkeypatch.setattr(hardware, "probe_host", lambda: apple("M6", 12))
    monkeypatch.setattr(cli, "_launch_door", lambda *_: pytest.fail("native door bypassed admission"))
    observed = []

    @contextmanager
    def fake_server(router, bind, port):
        observed.append((set(router.endpoints), bind, port))
        yield SimpleNamespace(server_address=(bind, port), serve_forever=lambda: None)

    monkeypatch.setattr(cli, "make_server", fake_server)
    route = route_file(tmp_path)
    assert cli.main(["serve", str(route), "--port", "9012"]) == 0
    assert observed == [({"portable", "narrow"}, "127.0.0.1", 9012)]


def test_serve_refuses_a_missing_declared_plan_instead_of_using_native_door(monkeypatch, tmp_path, capsys):
    route = route_file(tmp_path)
    (tmp_path / "plan.json").unlink()
    monkeypatch.setattr(cli, "_engine_door", lambda: pytest.fail("native door bypassed a missing plan"))
    assert cli.main(["serve", str(route), "--port", "9012"]) == 1
    assert "plan.json" in capsys.readouterr().err


@pytest.fixture
def variant_receipts(tmp_path):
    # Ship a single plan across hosts, but keep the measured receipts next
    # to the hardware they describe. No network or hardware probe is needed.
    plan = config()
    plan["engines"]["wide"] = "wide-bench.json"
    plan["links"] = {"local": "wide-link.json"}
    plan["model"] = {"n_layers": 1, "n_heads": 2, "n_kv_heads": 1, "head_dim": 16, "kv_bytes_per_elem": 2}
    plan["modes"].extend([
        {"type": "specfabric", "draft": "portable", "target": "wide", "link": "local",
         "acceptance": 0.7, "scoring": "batched", "identity": "wide-identity.json"},
        {"type": "xkv", "prefill": "wide", "decode": "portable", "link": "local",
         "layer_pipelined": False, "handoff_s": 0, "identity": "wide-identity.json"},
    ])
    receipts = {
        "wide-bench.json": {"engine": config()["engines"]["wide"]},
        "wide-link.json": {"link": {"rtt_s": 0.0001, "Bps": 1e9}},
        "wide-identity.json": {"model": "wide-fixture", "backend": "fixture"},
    }
    return plan, receipts


def test_blocked_variant_without_receipts_keeps_the_portable_plan(
        monkeypatch, tmp_path, capsys, variant_receipts):
    plan, _ = variant_receipts
    host = replace(apple(), accelerators=(Accelerator("gpu", "nvidia", "generic", "cuda"),))
    monkeypatch.setattr(hardware, "probe_host", lambda: host)
    rc, report = run_plan(tmp_path, capsys, plan, "--assume-active")
    assert rc == 0
    assert report["plan"]["chosen"]["label"] == "single:portable"
    assert {"single:wide", "specfabric:portable->wide via local", "xkv:wide->portable via local"} <= set(
        report["hardware_gated"]
    )


@pytest.mark.parametrize("missing", ["wide-bench.json", "wide-link.json", "wide-identity.json"])
def test_admitted_variant_requires_all_its_receipts(monkeypatch, tmp_path, variant_receipts, missing):
    plan, receipts = variant_receipts
    monkeypatch.setattr(hardware, "probe_host", lambda: apple("M5 Max", 40))
    plan_path = put(tmp_path / "plan.json", plan)
    for name, payload in receipts.items():
        if name != missing:
            put(tmp_path / name, payload)
    with pytest.raises(FileNotFoundError) as error:
        load_plan(plan_path)
    assert error.value.filename == str(tmp_path / missing)

    put(tmp_path / missing, receipts[missing])
    loaded = load_plan(plan_path)
    active = {m.label: identity for m, identity in loaded.modes}
    assert "single:wide" in active
    assert active["specfabric:portable->wide via local"] == active["xkv:wide->portable via local"]
    assert active["xkv:wide->portable via local"] is not None


def test_remote_variant_without_receipts_leaves_live_fallback(monkeypatch, tmp_path, variant_receipts):
    plan, _ = variant_receipts
    monkeypatch.setattr(hardware, "probe_host", lambda: apple("M5 Max", 40, 24 * GIB))
    route = route_file(tmp_path, "http://another-host.invalid:9011")
    put(tmp_path / "plan.json", plan)
    router = load_router(route)
    assert router.decide(128, 16, AUTO, {"portable"}).mode == "single:portable"
    with pytest.raises(RouteError, match="loopback endpoint"):
        router.decide(128, 16, "single:wide", {"wide", "portable"})


@pytest.mark.parametrize("field", ["draft", "link"])
def test_blocked_mode_still_checks_declared_references(monkeypatch, tmp_path, variant_receipts, field):
    plan, receipts = variant_receipts
    monkeypatch.setattr(hardware, "probe_host", lambda: apple("M5", 10))
    plan["modes"][-2][field] = "typo"
    for name, payload in receipts.items():
        put(tmp_path / name, payload)
    with pytest.raises(KeyError, match="typo"):
        load_plan(put(tmp_path / "plan.json", plan))


def test_shared_receipt_is_required_when_another_mode_can_use_it(monkeypatch, tmp_path, variant_receipts):
    plan, _ = variant_receipts
    monkeypatch.setattr(hardware, "probe_host", lambda: apple("M5", 10))
    plan["modes"][-1]["prefill"] = "narrow"
    with pytest.raises(FileNotFoundError) as error:
        load_plan(put(tmp_path / "plan.json", plan))
    assert error.value.filename == str(tmp_path / "wide-link.json")
