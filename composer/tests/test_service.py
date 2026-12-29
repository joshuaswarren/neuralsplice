"""Standing-service wiring: snapshot -> route/plan files, the readiness
endpoint the healthcheck unit watches, and the doctor probe."""

import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from hccomposer import service, tensorfold
from hccomposer.discovery import DiscoveredEngine, TopologySnapshot
from hccomposer.hardware import HostInventory
from hccomposer.linkprobe import LinkMeasurement
from hccomposer.parity import ParityLedger, ParityReceipt, fingerprint
from hccomposer.planfile import identity_fingerprint, load_modes
from hccomposer.planner import EngineCost
from hccomposer.router import _endpoint, load_router
from hccomposer.splice_server import HttpSpecExecutor, Splice, load_splice
from test_router import lab as lab
from test_splice import FakeSpec

PROBED = "2026-12-10T19:00:00+00:00"


def _engine(url, family="llamacpp", healthy=True, cost=None, models=("qwen3-4b",), vocab=None,
            model_aliases=None):
    return DiscoveredEngine(url, family, models, healthy, 0.001, PROBED, None, cost, vocab,
                            model_aliases=model_aliases)


def _cost(name, decode_s=(0.05, 0.0)):
    return EngineCost(name, (0.0, 0.001, 0.0), decode_s, "measured")


def _link(peer, rtt_us=1000.0, bps=1e9):
    return LinkMeasurement(peer, rtt_us, rtt_us, rtt_us, bps, 1, bps, 1, None, "lan", PROBED)


def _snapshot(*engines, links=()):
    host = HostInventory(
        hostname="t", os="linux", os_release="6.x", machine="aarch64",
        cpu_model="test", cpu_count=8, ram_bytes=64 << 30,
        accelerators=(), notes=(), probed_at=PROBED,
    )
    return TopologySnapshot(PROBED, host, tuple(engines), tuple(links))


def test_engine_name_is_label_safe():
    assert service.engine_name(
        _engine("http://127.0.0.1:8080", family="llamacpp")) == "llamacpp-127.0.0.1-8080"
    assert service.engine_name(
        _engine("http://node-b.test:8300/v1", family="merlin")) == "merlin-node-b.test-8300"
    # a family the probe could not confirm still gets a name, not "openai"
    assert service.engine_name(
        _engine("http://127.0.0.1:8000", family="openai")).startswith("engine-")


def test_render_plan_emits_single_modes_and_reports_unmeasured():
    snapshot = _snapshot(
        _engine("http://127.0.0.1:8080", cost=_cost("a")),
        _engine("http://127.0.0.1:8085", cost=_cost("b")),
        _engine("http://127.0.0.1:8000", family="vllm"),          # healthy, unmeasured
        _engine("http://127.0.0.1:8100", healthy=False, cost=_cost("down")),  # down
    )
    plan, skipped, _ = service.render_plan(snapshot)
    engines = set(plan["engines"])
    assert engines == {"llamacpp-127.0.0.1-8080", "llamacpp-127.0.0.1-8085"}
    assert {m["type"] for m in plan["modes"]} == {"single"}
    assert skipped == ["http://127.0.0.1:8000"]


def test_render_plan_merges_hand_authored_modes():
    snapshot = _snapshot(_engine("http://127.0.0.1:8080", cost=_cost("a")))
    extra = [{"type": "xkv", "prefill": "b60", "decode": "apple", "link": "lan",
              "layer_pipelined": False, "handoff_s": 0, "identity": "identity.json"}]
    plan, _, _ = service.render_plan(snapshot, extra_modes=extra, model={"n_layers": 36})
    assert plan["modes"][-1] == extra[0]
    assert plan["model"] == {"n_layers": 36}


def test_render_plan_extra_engines_carry_costs_into_the_plan():
    snapshot = _snapshot(_engine("http://127.0.0.1:8080", cost=_cost("a")))
    extra = {
        "llamacpp": {"url": "/models/27b.gguf", "model": "m",
                     "prefill_s": [0.3, 0.001, 1e-8], "decode_s": [0.09, 4e-7],
                     "basis": "given"},
        "relay-only": {"url": "http://relay:9000", "model": "m"},   # no cost: route-only
    }
    plan, _, _ = service.render_plan(snapshot, extra_engines=extra)
    assert plan["engines"]["llamacpp"] == {
        "prefill_s": [0.3, 0.001, 1e-8], "decode_s": [0.09, 4e-7], "basis": "given"}
    assert "relay-only" not in plan["engines"]


def test_write_service_files_routes_extra_engines_to_route_and_plan(tmp_path):
    snapshot = _snapshot(_engine("http://127.0.0.1:8080", cost=_cost("a")))
    extra = {"llamacpp": {"url": "/models/27b.gguf", "model": "m",
                          "prefill_s": [0.3, 0.001, 1e-8], "decode_s": [0.09, 4e-7]}}
    service.write_service_files(tmp_path, snapshot, extra_engines=extra)
    route = json.loads((tmp_path / service.ROUTE_NAME).read_text())
    plan = json.loads((tmp_path / service.PLAN_NAME).read_text())
    assert route["engines"]["llamacpp"]["url"] == "/models/27b.gguf"
    assert plan["engines"]["llamacpp"]["decode_s"] == [0.09, 4e-7]


VOCAB_QWEN = (248320, 111)
VOCAB_OTHER = (32000, 222)


def test_spec_candidates_emits_vocab_matched_pair_on_measured_link():
    snapshot = _snapshot(
        _engine("http://node-b.test:8300", cost=_cost("draft", (0.005, 0.0)), vocab=VOCAB_QWEN),
        _engine("http://127.0.0.1:8080", cost=_cost("target", (0.1, 0.0)), vocab=VOCAB_QWEN),
        links=(_link("node-b.test"),),
    )
    modes, links, identities = service.spec_candidates(snapshot, round_overhead_s=0.0)
    [mode] = modes
    assert mode["type"] == "specfabric"
    assert mode["draft"] == "llamacpp-node-b.test-8300"
    assert mode["target"] == "llamacpp-127.0.0.1-8080"
    assert mode["link"] == "node-b.test+local"
    assert mode["scoring"] == "batched"
    assert links["node-b.test+local"]["rtt_s"] == pytest.approx(0.0011)
    [ident_file] = identities
    assert mode["identity"] == f"identities/{ident_file}"
    # the identity a parity gate fingerprints is just the pairing claim
    assert identities[ident_file] == {
        "type": "specfabric",
        "draft": "llamacpp-node-b.test-8300",
        "target": "llamacpp-127.0.0.1-8080",
        "link": "node-b.test+local",
        "scoring": "batched",
    }


def test_spec_candidates_priced_overhead_gates_unwinnable_pairs():
    """Calibration (2026-12-11 soak): at 0.5 acceptance a ~0.15 s/round
    door+rollback cost can never beat a 100 ms/token mono baseline —
    ~2 tokens/round is its ceiling. The pair must not emit, so AUTO
    keeps routing to the single mode (1.0x, never a regression)."""
    snapshot = _snapshot(
        _engine("http://node-b.test:8300", cost=_cost("draft", (0.005, 0.0)), vocab=VOCAB_QWEN),
        _engine("http://127.0.0.1:8080", cost=_cost("target", (0.1, 0.0)), vocab=VOCAB_QWEN),
        links=(_link("node-b.test"),),
    )
    modes, _links, identities = service.spec_candidates(snapshot)
    assert modes == []
    assert identities == {}


def test_spec_candidates_rejects_vocab_mismatch_slow_draft_and_missing_link():
    snapshot = _snapshot(
        # wrong tokenizer: not a draft/target pair
        _engine("http://node-b.test:8300", cost=_cost("d1", (0.005, 0.0)), vocab=VOCAB_OTHER),
        _engine("http://127.0.0.1:8080", cost=_cost("t1", (0.1, 0.0)), vocab=VOCAB_QWEN),
        # draft slower than target: cannot win
        _engine("http://node-b.test:8400", cost=_cost("d2", (0.2, 0.0)), vocab=VOCAB_QWEN),
        # unmeasured: no honest cost
        _engine("http://node-b.test:8500", vocab=VOCAB_QWEN),
        links=(_link("node-b.test"),),
    )
    modes, _, _ = service.spec_candidates(snapshot)
    assert modes == []


def test_spec_candidates_skips_pairs_without_a_measured_link():
    snapshot = _snapshot(
        _engine("http://node-b.test:8300", cost=_cost("d", (0.005, 0.0)), vocab=VOCAB_QWEN),
        _engine("http://127.0.0.1:8080", cost=_cost("t", (0.1, 0.0)), vocab=VOCAB_QWEN),
    )
    modes, _, _ = service.spec_candidates(snapshot)
    assert modes == []


def test_spec_candidates_rejects_pairs_that_cannot_beat_mono():
    # 500ms RTT swallows any draft win: break-even acceptance does not exist
    snapshot = _snapshot(
        _engine("http://node-b.test:8300", cost=_cost("d", (0.005, 0.0)), vocab=VOCAB_QWEN),
        _engine("http://127.0.0.1:8080", cost=_cost("t", (0.01, 0.0)), vocab=VOCAB_QWEN),
        links=(_link("node-b.test", rtt_us=500_000.0),),
    )
    modes, _, _ = service.spec_candidates(snapshot)
    assert modes == []


def test_spec_candidates_same_host_pairs_need_spec_local():
    snapshot = _snapshot(
        _engine("http://127.0.0.1:8300", cost=_cost("d", (0.005, 0.0)), vocab=VOCAB_QWEN),
        _engine("http://127.0.0.1:8080", cost=_cost("t", (0.1, 0.0)), vocab=VOCAB_QWEN),
    )
    modes, _, _ = service.spec_candidates(snapshot)
    assert modes == []
    modes, links, _ = service.spec_candidates(
        snapshot, include_local=True, round_overhead_s=0.0
    )
    [mode] = modes
    assert mode["link"] == "local"
    assert links["local"] == service.LOCAL_LINK


def test_render_plan_writes_spec_identities(tmp_path):
    snapshot = _snapshot(
        _engine("http://node-b.test:8300", cost=_cost("d", (0.005, 0.0)), vocab=VOCAB_QWEN),
        _engine("http://127.0.0.1:8080", cost=_cost("t", (0.1, 0.0)), vocab=VOCAB_QWEN),
        links=(_link("node-b.test"),),
    )
    written = service.write_service_files(tmp_path, snapshot, spec_overhead=0.0)
    assert written["spec_candidates"] == ["llamacpp-node-b.test-8300->llamacpp-127.0.0.1-8080"]
    modes = load_modes(written["plan"])
    labels = [m.label for m, _ in modes]
    assert "specfabric:llamacpp-node-b.test-8300->llamacpp-127.0.0.1-8080 via node-b.test+local" in labels
    # identity file exists and fingerprints to what the ledger gates on
    ident_path = written["plan"].parent / "identities/specfabric-llamacpp-node-b.test-8300-llamacpp-127.0.0.1-8080.json"
    assert ident_path.exists()
    fp = fingerprint(json.loads(ident_path.read_text()))
    spec_mode = [m for m, f in modes if f == fp]
    assert spec_mode and spec_mode[0].label.startswith("specfabric:")


def test_drop_in_door_routes_a_model_id_request_to_the_active_spec_pair(lab):
    """End to end: discovered vocab-matched engines -> render emits the
    specfabric candidate -> parity activates it -> a drop-in request naming
    the target's model id routes to the spec executor, never the draft's
    single mode."""
    draft_url, target_url = lab.urls["b60"], lab.urls["apple"]
    draft = _engine(draft_url, cost=_cost("d", (0.005, 0.0)), models=("qwen-draft",), vocab=VOCAB_QWEN)
    target = _engine(target_url, cost=_cost("t", (0.1, 0.0)), models=("qwen-target",), vocab=VOCAB_QWEN)
    snapshot = _snapshot(draft, target)
    state = lab.root / "svc"
    written = service.write_service_files(state, snapshot, include_local=True, spec_overhead=0.0)
    spec = FakeSpec("spec text", ids=[1, 2, 3])
    splice = Splice(load_router(written["route"]), spec=spec)
    spec_label = next(m for m in splice._router.modes if m.startswith("specfabric:"))
    draft_single = f"single:{service.engine_name(draft)}"
    target_single = f"single:{service.engine_name(target)}"

    # parity-gated: a request for the target model falls back to its single;
    # the draft's single exists but can never answer for the target model
    assert draft_single in splice._router.modes
    reply = splice.complete({"model": "qwen-target", "prompt": "route me", "max_tokens": 4})
    assert reply["splice"]["mode"] == target_single
    assert spec_label in reply["splice"]["composer"]["gated"]

    ident_path = next((state / "identities").glob("specfabric-*.json"))
    ParityLedger(state / "parity").record(ParityReceipt(
        mode=spec_label, fingerprint=identity_fingerprint(ident_path), passed=True,
        reasons=(), prompts=(), max_new_tokens=8, repeats=2,
        max_logprob_delta_limit=None, created_at=PROBED, tool_version="test"))

    reply = splice.complete({"model": "qwen-target", "prompt": "route me", "max_tokens": 4})
    assert reply["splice"]["mode"] == spec_label
    legs, _, _ = spec.calls[0]
    assert (legs.draft_url, legs.verify_url) == (draft_url, target_url)


def test_render_plan_no_spec_pairs_keeps_hand_authored_only():
    snapshot = _snapshot(
        _engine("http://node-b.test:8300", cost=_cost("d", (0.005, 0.0)), vocab=VOCAB_QWEN),
        _engine("http://127.0.0.1:8080", cost=_cost("t", (0.1, 0.0)), vocab=VOCAB_QWEN),
        links=(_link("node-b.test"),),
    )
    plan, _, identities = service.render_plan(snapshot, spec_pairs=False)
    assert {m["type"] for m in plan["modes"]} == {"single"}
    assert identities == {}


def test_render_route_lists_every_endpoint_including_down_ones():
    snapshot = _snapshot(
        _engine("http://127.0.0.1:8080", cost=_cost("a")),
        _engine("http://127.0.0.1:8100", healthy=False),
    )
    route = service.render_route(snapshot)
    assert set(route["engines"]) == {"llamacpp-127.0.0.1-8080", "llamacpp-127.0.0.1-8100"}
    assert route["plan"] == service.PLAN_NAME
    assert route["ledger"] == service.LEDGER_NAME
    assert route["specfabric_executor"] is False


def test_render_route_preserves_xkv_and_prefill_node_overrides():
    pre = _engine("http://127.0.0.1:8080")
    dec = _engine("http://127.0.0.1:8081")
    route = service.render_route(_snapshot(pre, dec), {
        service.engine_name(pre): {"prefill_node": "localhost:1234"},
        service.engine_name(dec): {"xkv": True},
    })
    assert route["engines"][service.engine_name(pre)] == {
        "url": pre.url, "model": pre.models[0], "family": pre.family,
        "prefill_node": "localhost:1234"}
    assert route["engines"][service.engine_name(dec)] == {
        "url": dec.url, "model": dec.models[0], "family": dec.family, "xkv": True}



def test_render_route_carries_family_and_capabilities_for_delegation():
    """wF's end-to-end catch: route.json must carry what router._endpoint
    reads, or the TensorFold zero-conflict gate only exists in hand-built
    fixtures and never fires for a discovered topology."""
    caps = {"native_speculation": True, "spec_mechanisms": ["mtp"],
            "delegation": {"delegate_speculation": True, "preserve_prefix_cache": True,
                           "respect_auto_tuner": False, "reasons": ["tf native mtp"]}}
    tf = DiscoveredEngine("http://127.0.0.1:8080", "tensorfold", ("qwen3-32b",),
                          True, 0.001, PROBED, None, None, None, caps)
    route = service.render_route(_snapshot(tf))
    [spec] = route["engines"].values()
    assert spec["family"] == "tensorfold"
    assert spec["capabilities"]["delegation"]["delegate_speculation"] is True
    ep = _endpoint(spec)
    assert ep.family == "tensorfold" and ep.capabilities is not None


def test_render_route_carries_backend_model_aliases():
    """Wiktor's launch blocker: a Strata that advertises both the full id
    qwen4-35b-a3b-ud-iq4-xs and its short alias qwen4-35b-a3b must keep the
    alias in route.json — the native door already reads "aliases", and the
    router must serve it instead of 404ing 'unknown model'."""
    engine = _engine("http://127.0.0.1:8200", family="strata",
                     models=("qwen4-35b-a3b-ud-iq4-xs", "qwen4-35b-a3b"),
                     model_aliases={"qwen4-35b-a3b": "qwen4-35b-a3b-ud-iq4-xs"})
    route = service.render_route(_snapshot(engine))
    [spec] = route["engines"].values()
    assert spec["model"] == "qwen4-35b-a3b-ud-iq4-xs"
    assert spec["aliases"] == ["qwen4-35b-a3b"]
    ep = _endpoint(spec)
    assert ep.model == "qwen4-35b-a3b-ud-iq4-xs" and ep.aliases == ("qwen4-35b-a3b",)


def test_render_route_never_collapses_distinct_model_ids():
    """wB's review on #231: /v1/models can list distinct models, not only
    alternate names. Collapsing B into an alias of A would accept a request
    for B and forward model A on the wire — a silent wrong-model reply.
    Only Strata (single loaded model) may emit aliases."""
    engine = _engine("http://127.0.0.1:8080", models=("model-a", "model-b"))
    route = service.render_route(_snapshot(engine))
    [spec] = route["engines"].values()
    assert spec["model"] == "model-a"
    assert "aliases" not in spec
    ep = _endpoint(spec)
    assert ep.aliases == () and "model-b" not in ep.aliases


def test_render_route_strata_alias_first_uses_declared_target():
    """wB round 2 on #231: Strata may list the short alias first. The wire
    id must be the declared alias_of target — never the first advertised
    id — or even a canonical request would be rewritten to the alias."""
    engine = _engine("http://127.0.0.1:8200", family="strata",
                     models=("qwen4-35b-a3b", "qwen4-35b-a3b-ud-iq4-xs"),
                     model_aliases={"qwen4-35b-a3b": "qwen4-35b-a3b-ud-iq4-xs"})
    route = service.render_route(_snapshot(engine))
    [spec] = route["engines"].values()
    assert spec["model"] == "qwen4-35b-a3b-ud-iq4-xs"
    assert spec["aliases"] == ["qwen4-35b-a3b"]


def test_render_route_strata_without_alias_markers_keeps_advertised_order():
    """A Strata whose entries carry no alias_of falls back to order:
    models[0] is the wire id, the rest are aliases."""
    engine = _engine("http://127.0.0.1:8200", family="strata",
                     models=("qwen4-35b-a3b-ud-iq4-xs", "qwen4-35b-a3b"))
    route = service.render_route(_snapshot(engine))
    [spec] = route["engines"].values()
    assert spec["model"] == "qwen4-35b-a3b-ud-iq4-xs"
    assert spec["aliases"] == ["qwen4-35b-a3b"]


def test_render_route_omits_aliases_for_single_model_engines():
    spec = service.render_route(_snapshot(_engine("http://127.0.0.1:8080")))["engines"]
    [entry] = spec.values()
    assert "aliases" not in entry
    assert _endpoint(entry).aliases == ()


def test_route_endpoint_rejects_a_malformed_aliases_list():
    with pytest.raises(ValueError, match="aliases"):
        _endpoint({"url": "http://x.test", "model": "m", "aliases": "m"})
    with pytest.raises(ValueError, match="canonical"):
        _endpoint({"url": "http://x.test", "model": "m", "aliases": ["m"]})

def test_service_round_trip_gates_tensorfold_double_speculation(tmp_path):
    """discover -> render_route -> load_router -> Router.decide, over the
    files the service unit actually ExecStarts on: a probed TensorFold target
    with native MTP must gate the external SpecFabric layer and leave the
    single target as the only runnable server of its model id."""
    tf_caps = {
        **tensorfold.TensorFoldCapabilities(
            version="1.4.7", backend="metal", format="LBF11", myelin=True,
            lbf11=True, native_speculation=True, spec_mechanisms=("mtp",),
        ).as_dict(),
        "delegation": tensorfold.delegation_policy(
            tensorfold.TensorFoldCapabilities(
                version="1.4.7", native_speculation=True, spec_mechanisms=("mtp",))
        ).as_dict(),
    }
    tf = DiscoveredEngine("http://127.0.0.1:8080", "tensorfold", ("qwen3-32b",),
                          True, 0.001, PROBED, None,
                          _cost("tf", (0.1, 0.0)), VOCAB_QWEN, tf_caps)
    draft = _engine("http://127.0.0.1:8081", cost=_cost("draft", (0.005, 0.0)),
                    models=("draft-0.8b",), vocab=VOCAB_QWEN)
    snapshot = _snapshot(draft, tf, links=(_link("127.0.0.1", rtt_us=100),))
    written = service.write_service_files(
        tmp_path, snapshot, specfabric_executor=True, include_local=True,
        spec_overhead=0.0)

    route = json.loads(written["route"].read_text())
    tf_name = service.engine_name(tf)
    assert route["engines"][tf_name]["family"] == "tensorfold"
    assert route["engines"][tf_name]["capabilities"]["delegation"][
        "delegate_speculation"] is True

    router = load_router(written["route"])
    decision = router.decide(
        prompt_tokens=128, max_tokens=64, model="qwen3-32b",
        healthy={tf_name, service.engine_name(draft)})
    assert decision.mode == f"single:{tf_name}"
    [gated] = [u for u in decision.unavailable if "spec" in u]
    assert "tensorfold" in gated and "speculation" in gated

    # Control: the same topology without probed capabilities keeps the
    # external SpecFabric layer eligible (no tensorfold gate fires).
    plain = DiscoveredEngine("http://127.0.0.1:8080", "tensorfold", ("qwen3-32b",),
                             True, 0.001, PROBED, None,
                             _cost("tf", (0.1, 0.0)), VOCAB_QWEN, None)
    written2 = service.write_service_files(
        tmp_path / "plain", _snapshot(draft, plain, links=(_link("127.0.0.1", rtt_us=100),)),
        specfabric_executor=True, include_local=True, spec_overhead=0.0)
    router2 = load_router(written2["route"])
    decision2 = router2.decide(
        prompt_tokens=128, max_tokens=64, model="qwen3-32b",
        healthy={tf_name, service.engine_name(draft)})
    assert not [u for u in decision2.unavailable if "tensorfold" in u]
def test_a_rendered_spec_url_wires_the_executor_for_a_service_managed_door(tmp_path):
    """The installed unit's fixed ExecStart carries no --spec-url, so the
    route file must wire the executor itself."""
    snapshot = _snapshot(_engine("http://127.0.0.1:8080", cost=_cost("a")))
    written = service.write_service_files(
        tmp_path, snapshot, spec_url="http://127.0.0.1:8000")
    route = json.loads(written["route"].read_text())
    assert route["spec_url"] == "http://127.0.0.1:8000"
    assert route["specfabric_executor"] is True  # a wired executor ungates
    splice = load_splice(written["route"])
    assert isinstance(splice._spec, HttpSpecExecutor)
    assert splice._spec._base == "http://127.0.0.1:8000"
    # an explicit flag still wins over the baked address
    splice = load_splice(written["route"], spec_url="http://127.0.0.1:9000")
    assert splice._spec._base == "http://127.0.0.1:9000"


def test_write_service_files_round_trips_through_load_router(tmp_path):
    snapshot = _snapshot(_engine("http://127.0.0.1:8080", cost=_cost("a")))
    written = service.write_service_files(tmp_path, snapshot)
    router = load_router(written["route"])          # route file parses
    modes = load_modes(written["plan"])             # plan file parses
    assert [m.label for m, _ in modes] == ["single:llamacpp-127.0.0.1-8080"]
    assert "llamacpp-127.0.0.1-8080" in router.endpoints
    assert written["ledger"].is_dir()


def _door(lab):
    """Serve the lab's two fake engines behind a splice front door."""
    engines = {
        name: {"url": lab.urls[name], "model": f"qwen-{name}"}
        for name in lab.engines
    }
    (lab.root / "route.json").write_text(
        json.dumps({"plan": "plan.json", "ledger": "ledger", "engines": engines}))
    return Splice(load_router(lab.root / "route.json"))


def _get(url, path):
    try:
        with urllib.request.urlopen(f"{url}{path}", timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_readiness_maps_a_dead_door_to_false_never_raises():
    # a port nothing listens on: connection refused -> (False, error), not an exception
    ok, body = service.readiness("http://127.0.0.1:1", timeout_s=1.0)
    assert ok is False and "error" in body


@pytest.fixture
def fake_door():
    """A front door answering the paths in the dict it yields; anything else is 404."""
    replies = {"/v1/splice/ready": {"ready": True, "runnable": ["single:a"]}}

    class Door(BaseHTTPRequestHandler):
        def do_GET(self):
            time.sleep(0.5 if replies.get("slow") == self.path else 0)
            entry = replies.get(self.path)
            if isinstance(entry, tuple):
                status, payload = entry
            elif self.path in replies:
                status, payload = 200, entry
            else:
                status, payload = 404, {}
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Door) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", replies
        finally:
            server.shutdown()


def test_readiness_is_false_when_the_door_is_up_but_no_engine_answers(fake_door):
    """The door's ready reply only reads its route file. `splice doctor` said ready
    with the one engine dead while every request returned 502."""
    url, replies = fake_door
    replies["/v1/splice/engines"] = {"engines": [{"name": "a", "model": "m", "answers": False}]}
    ok, body = service.readiness(url)
    assert ok is False
    assert body["ready"] is False and body["engines_answering"] == []


def test_readiness_is_true_when_one_engine_answers(fake_door):
    url, replies = fake_door
    replies["/v1/splice/engines"] = {"engines": [
        {"name": "a", "model": "m", "answers": True}, {"name": "b", "model": "n", "answers": False}]}
    ok, body = service.readiness(url)
    assert ok is True and body["engines_answering"] == ["a"]


def test_readiness_is_false_when_the_engine_probe_does_not_return_in_time(fake_door):
    # the door's probe has no timeout of its own: a hung engine holds the reply open
    url, replies = fake_door
    replies["/v1/splice/engines"] = {"engines": [{"name": "a", "model": "m", "answers": True}]}
    replies["slow"] = "/v1/splice/engines"
    ok, body = service.readiness(url, timeout_s=0.2)
    assert ok is False and body["engines_answering"] == []


def test_readiness_trusts_a_door_without_the_engine_probe(fake_door):
    # the single-model door and the Router have no /v1/splice/engines: their ready reply stands
    url, _ = fake_door
    assert service.readiness(url) == (True, {"ready": True, "runnable": ["single:a"]})


def test_readiness_is_false_when_the_ready_reply_is_not_an_object(fake_door):
    """A proxy or placeholder page can answer valid JSON that is not an
    object; the contract is a wrong body is False, never raised."""
    url, replies = fake_door
    replies["/v1/splice/ready"] = ["ready"]
    ok, body = service.readiness(url)
    assert ok is False and "not an object" in body["error"]


def test_readiness_is_false_when_the_ready_reply_is_a_string(fake_door):
    url, replies = fake_door
    replies["/v1/splice/ready"] = "ready"
    ok, body = service.readiness(url)
    assert ok is False and "not an object" in body["error"]


def test_readiness_is_clean_for_a_healthy_direct_engine(fake_door):
    """A bare llama-server answers /health 200 and 404s every /v1/splice/*
    path. `splice doctor` pointed at it used to exit 1; the engine itself
    is healthy, so readiness is clean."""
    url, replies = fake_door
    replies.pop("/v1/splice/ready")          # no splice door on this port
    replies["/health"] = {"status": "ok"}
    ok, body = service.readiness(url)
    assert ok is True
    assert body["splice_door"] is False and body["health"]["status"] == "ok"


def test_direct_health_reports_only_confirmed_sandrunes_l0_and_measured_prefix_counters(fake_door):
    url, replies = fake_door
    replies.clear()
    caps = {"oecp_version": "1.0", "engine": {"name": "sandrune"}, "supported_levels": [0]}
    replies["/.well-known/oecp"] = {**caps, "supported_levels": [False]}
    replies["/v1/oecp/stats"] = {"oecp_version": "1.0", "cache": {"prefix_tokens_reused": 32}}
    replies["/health"] = {"status": "ok"}
    ok, body = service.readiness(url)
    assert ok and "oecp" not in body

    replies["/v1/oecp/capabilities"] = caps
    ok, body = service.readiness(url)
    assert ok and body["splice_door"] is False and body["engine"] == "direct"
    assert body["oecp"]["engine"] == caps["engine"]
    assert body["oecp"]["cache"] == {"prefix_tokens_reused": 32}

    replies["/health"] = {"status": "ok", "ready": False}
    ok, body = service.readiness(url)
    assert not ok and "oecp" not in body


def test_readiness_still_fails_for_a_direct_engine_that_is_not_healthy(fake_door):
    url, replies = fake_door
    replies.pop("/v1/splice/ready")
    # no /health route: the port answers but nothing there is healthy
    ok, body = service.readiness(url)
    assert ok is False and not body.get("ready")


def test_readiness_does_not_excuse_a_splice_door_missing_ready(fake_door):
    """/v1/splice/stats answering means the splice door IS there — a 404
    /v1/splice/ready on it is a real not-ready, not a direct engine."""
    url, replies = fake_door
    replies.pop("/v1/splice/ready")
    replies["/v1/splice/stats"] = {"spec": {}}
    replies["/health"] = {"status": "ok"}
    ok, body = service.readiness(url)
    assert ok is False


def test_render_cli_fails_loud_when_no_mode_survives(tmp_path):
    """splice render exits 1 when every engine is unmeasured — the unit
    would otherwise start a door that can only ever answer 503."""
    from hccomposer.cli import main
    from hccomposer.discovery import TopologyStore
    TopologyStore(tmp_path / "topology.json").save(
        _snapshot(_engine("http://127.0.0.1:8080")))  # healthy, no cost
    rc = main(["render", "--state", str(tmp_path / "topology.json"),
               "--out", str(tmp_path / "svc")])
    assert rc == 1
    assert not (tmp_path / "svc" / "route.json").exists() or (
        json.loads((tmp_path / "svc" / "route.json").read_text())["engines"]
        == {"llamacpp-127.0.0.1-8080": {"url": "http://127.0.0.1:8080", "model": "qwen3-4b",
                                        "family": "llamacpp"}})


def test_render_cli_writes_a_servable_config(tmp_path):
    from hccomposer.cli import main
    from hccomposer.discovery import TopologyStore
    TopologyStore(tmp_path / "topology.json").save(
        _snapshot(_engine("http://127.0.0.1:8080", cost=_cost("a"))))
    rc = main(["render", "--state", str(tmp_path / "topology.json"),
               "--out", str(tmp_path / "svc")])
    assert rc == 0
    route = json.loads((tmp_path / "svc" / "route.json").read_text())
    assert route["engines"]["llamacpp-127.0.0.1-8080"]["model"] == "qwen3-4b"
    assert load_modes(tmp_path / "svc" / "plan.json")


# ---- splice up / install: the one-command productization -------------

def _discover_stub(engines):
    """discovery.discover returning a fixed snapshot; records the urls arg."""
    calls = []

    def fake(urls, **kwargs):
        calls.append(urls)
        return _snapshot(*engines)
    return fake, calls


@pytest.fixture
def native_door(monkeypatch, tmp_path):
    import hccomposer.cli as cli

    launched = []
    monkeypatch.setattr(cli.discovery, "DEFAULT_STATE", tmp_path / "topology.json")
    monkeypatch.setattr(cli.service, "DEFAULT_SERVICE_STATE", tmp_path / "svc")
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(cli.sys, "platform", "linux")
    monkeypatch.setattr(cli, "_engine_door", lambda: str(tmp_path / "splice-engine-door"))
    monkeypatch.setattr(os, "execv", lambda path, argv: launched.append(argv))
    return launched


def test_up_and_tune_offer_local_drafter_without_forcing_managed_decode(native_door, tmp_path, monkeypatch):
    from hccomposer.cli import main

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("LS_DFLASH2_DRAFT", raising=False)
    (tmp_path / "splice-door").symlink_to("/bin/true")
    target = tmp_path / "models--test--model/snapshots/rev/model.gguf"
    target.parent.mkdir(parents=True)
    blob = tmp_path / "blob"
    blob.touch()
    target.symlink_to(blob)
    draft = tmp_path / "models--test--eagle/snapshots/other/e.gguf"
    draft.parent.mkdir(parents=True)
    draft.touch()
    (draft.parent / "README.md").write_text(
        "---\nbase_model: test/model\nbase_model_relation: drafter\ntags: [eagle3]\n---\n"
    )
    for command in (["up", str(target)], ["tune", "--model", str(target)]):
        assert main(command) == 0
        argv = native_door.pop()
        assert argv[argv.index("--model") + 1] == str(target)
        index = argv.index("--draft-candidate")
        assert argv[index + 1:index + 3] == ["draft-eagle3", str(draft)]
        assert "--draft-spec" not in argv
    for override in (["--draft-spec", "draft-mtp"], ["--no-auto-draft"], ["--tier2-shm", "advice"]):
        assert main(["up", str(target), *override]) == 0
        assert "--draft-candidate" not in native_door.pop()


def test_up_model_runs_controlled_decoder_without_probing_other_engines(native_door, tmp_path):
    from hccomposer.cli import main

    door = tmp_path / "splice-door"
    model = tmp_path / "two words.gguf"
    model.touch()
    assert main(["up", str(model)]) == 1
    assert not native_door
    door.symlink_to("/bin/true")
    assert main(["up", str(model)]) == 0
    assert native_door.pop() == [str(door), "serve", "--model", str(model), "--port", "18092",
                                 "--metacontroller", "online"]
    assert main(["up", str(model), "--splice-only"]) == 0
    assert native_door.pop() == [str(door), "serve", "--model", str(model), "--port", "18092",
                                 "--metacontroller", "online", "--splice-only"]
    assert main(["up", str(model), "--tier2-shm", "advice", "--meta-weights", "policy",
                 "--dry-run", "--port", "19191"]) == 0
    assert native_door.pop() == [str(door), "serve", "--model", str(model), "--port", "19191",
                                 "--metacontroller", "on", "--splice-only", "--meta-weights", "policy",
                                 "--tier2-shm", "advice", "--dry-run"]
    with pytest.raises(SystemExit):
        main(["up", str(model), "--endpoints", "http://127.0.0.1:8080"])
    assert not native_door


def test_up_strata_can_hand_image_requests_to_local_vision(native_door, tmp_path):
    from hccomposer.cli import main

    (tmp_path / "splice-door").symlink_to("/bin/true")
    model = tmp_path / "compact.strata"
    model.touch()
    url = "http://127.0.0.1:18100"
    assert main(["up", str(model), "--strata-vision-url", url]) == 0
    argv = native_door.pop()
    assert argv[argv.index("--strata-vision-url") + 1] == url
    gguf = tmp_path / "other.gguf"
    gguf.touch()
    with pytest.raises(SystemExit):
        main(["up", str(gguf), "--strata-vision-url", url])
    assert not native_door


def test_up_model_passes_the_context_size_to_the_supervisor(native_door, tmp_path):
    """The managed door answers a prompt past its 8192-token default with `splice up MODEL --n-ctx N`;
    `splice up` has to take the flag it names."""
    from hccomposer.cli import main

    door = tmp_path / "splice-door"
    door.symlink_to("/bin/true")
    model = tmp_path / "qwen.gguf"
    model.touch()
    assert main(["up", str(model), "--n-ctx", "32768"]) == 0
    assert native_door.pop() == [str(door), "serve", "--model", str(model), "--port", "18092",
                                 "--metacontroller", "online", "--n-ctx", "32768"]
    with pytest.raises(SystemExit):
        main(["up", str(model), "--n-ctx", "0"])
    assert not native_door


def test_up_model_with_a_draft_spec_asks_the_supervisor_for_managed_decode(native_door, tmp_path, capsys):
    from hccomposer.cli import main

    door = tmp_path / "splice-door"
    door.symlink_to("/bin/true")
    model, draft = tmp_path / "target.gguf", tmp_path / "dflash2.gguf"
    model.touch()
    # No --metacontroller: the managed door replaces it, and splice-door refuses the pair.
    assert main(["up", str(model), "--draft-spec", "draft-mtp"]) == 0
    assert native_door.pop() == [str(door), "serve", "--model", str(model), "--port", "18092",
                                 "--draft-spec", "draft-mtp"]
    assert main(["up", str(model), "--draft-spec", "draft-dflash2", "--draft-model", str(draft), "--dry-run"]) == 0
    assert native_door.pop() == [str(door), "serve", "--model", str(model), "--port", "18092",
                                 "--draft-spec", "draft-dflash2", "--draft-model", str(draft), "--dry-run"]
    assert main(["up", str(model), "--draft-model", str(draft), "--chonk-cache-mib", "4096"]) == 0
    assert native_door.pop() == [str(door), "serve", "--model", str(model), "--port", "18092",
                                 "--draft-model", str(draft), "--chonk-cache-mib", "4096"]
    for clash in (["--meta-weights", "policy"], ["--tier2-shm", "advice"]):
        with pytest.raises(SystemExit):
            main(["up", str(model), "--draft-spec", "draft-mtp", *clash])
        assert "managed decode" in capsys.readouterr().err
    assert not native_door


def test_tune_hands_over_to_the_supervisor_that_owns_the_profile_path(native_door, tmp_path, capsys):
    from hccomposer.cli import main

    assert main(["tune"]) == 1  # no supervisor installed: say how to get one
    assert not native_door and "layer-splice" in capsys.readouterr().err
    door = tmp_path / "splice-door"
    door.symlink_to("/bin/true")
    assert main(["tune"]) == 0
    assert native_door.pop() == [str(door), "tune"]
    assert main(["tune", "--host-profile", "mine.json"]) == 0
    assert native_door.pop() == [str(door), "tune", "--host-profile", "mine.json"]


def test_zero_flag_up_measures_local_engine_and_launches_native_door(native_door, monkeypatch, tmp_path, capsys):
    from hccomposer.cli import main

    discover, urls = _discover_stub([_engine("http://127.0.0.1:8081")])
    monkeypatch.setattr("hccomposer.cli.discovery.discover", discover)

    def bench(engine, lengths, **kwargs):
        assert list(lengths) == [32, 64, 128] and kwargs["decode_tokens"] == 8
        return _engine(engine.url, cost=_cost("new"))

    monkeypatch.setattr("hccomposer.cli.discovery.bench_engine", bench)
    assert main(["up"]) == 0
    assert urls == [None]
    assert native_door == [[str(tmp_path / "splice-engine-door"), str(tmp_path / "svc/route.json"),
                            "127.0.0.1", "18092"]]
    assert "qwen3-4b" in capsys.readouterr().err


def test_no_engine_guides_install_without_overwriting_routes(native_door, tmp_path, monkeypatch, capsys):
    from hccomposer.cli import main

    monkeypatch.setattr("hccomposer.cli.discovery.discover", _discover_stub([])[0])
    # The test's premise is "no engine on this host". detect_installed also
    # checks conventional build directories (~/llama.cpp/build/bin,
    # /opt/*/llama.cpp/build/bin) beyond PATH, so a host that actually built
    # llama.cpp would flip the guidance to "installed, start one" without this.
    monkeypatch.setattr("hccomposer.onboard.detect_installed", lambda *a, **k: ())
    route = tmp_path / "svc/route.json"
    route.parent.mkdir()
    route.write_text("prior")
    assert main(["up"]) == 1
    assert "splice engines install" in capsys.readouterr().err
    assert route.read_text() == "prior" and not native_door
    monkeypatch.setattr("hccomposer.cli.probe_host", lambda: _snapshot().host)
    assert main(["engines", "install", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["engine"] == "llamacpp"


@pytest.mark.parametrize("command", [["serve"], ["splice", "serve"]])
def test_saved_route_launches_native_door(native_door, command, tmp_path):
    from hccomposer.cli import main

    route = tmp_path / "route.json"
    route.write_text(json.dumps({"engines": {"local": {"url": "http://127.0.0.1:8081", "model": "test"}}}))
    assert main([*command, str(route), "--port", "19092"]) == 0
    assert native_door[0][1:] == [str(route), "127.0.0.1", "19092"]


def test_up_benches_a_new_engine_then_serves_the_rendered_route(tmp_path, monkeypatch, native_door):
    from dataclasses import replace as dc_replace

    from hccomposer.cli import main

    engine = _engine("http://127.0.0.1:8080")  # healthy, unmeasured
    fake_discover, _ = _discover_stub([engine])
    benched = []
    monkeypatch.setattr("hccomposer.cli.discovery.discover", fake_discover)
    monkeypatch.setattr(
        "hccomposer.cli.discovery.bench_engine",
        lambda e, lengths, **kw: benched.append(e.url) or dc_replace(e, cost=_cost("b")))
    rc = main(["up", "--state", str(tmp_path / "topology.json"),
               "--out", str(tmp_path / "svc"), "--port", "18092"])
    assert rc == 0
    assert benched == ["http://127.0.0.1:8080"]
    plan = json.loads((tmp_path / "svc" / "plan.json").read_text())
    assert [m["engine"] for m in plan["modes"]] == ["llamacpp-127.0.0.1-8080"]


def test_up_carries_a_stored_cost_without_rebenching(tmp_path, monkeypatch, native_door):
    from hccomposer.cli import main
    from hccomposer.discovery import TopologyStore

    engine = _engine("http://127.0.0.1:8080")
    TopologyStore(tmp_path / "topology.json").save(
        _snapshot(_engine("http://127.0.0.1:8080", cost=_cost("a"))))
    fake_discover, _ = _discover_stub([engine])
    monkeypatch.setattr("hccomposer.cli.discovery.discover", fake_discover)
    monkeypatch.setattr(
        "hccomposer.cli.discovery.bench_engine",
        lambda e, lengths, **kw: pytest.fail("a stored cost was not carried"))
    rc = main(["up", "--state", str(tmp_path / "topology.json"),
               "--out", str(tmp_path / "svc")])
    assert rc == 0
    plan = json.loads((tmp_path / "svc" / "plan.json").read_text())
    assert plan["engines"]["llamacpp-127.0.0.1-8080"]["basis"] == "measured"


def test_up_no_bench_reports_the_unmeasured_engine_and_stops(tmp_path, monkeypatch, capsys):
    from hccomposer.cli import main

    fake_discover, _ = _discover_stub([_engine("http://127.0.0.1:8080")])
    monkeypatch.setattr("hccomposer.cli.discovery.discover", fake_discover)
    rc = main(["up", "--state", str(tmp_path / "topology.json"),
               "--out", str(tmp_path / "svc"), "--no-bench"])
    assert rc == 1
    assert "unmeasured" in capsys.readouterr().err


def test_up_dry_run_renders_but_does_not_serve(tmp_path, monkeypatch, capsys):
    from hccomposer.cli import main

    fake_discover, _ = _discover_stub(
        [_engine("http://127.0.0.1:8080", cost=_cost("a"))])
    monkeypatch.setattr("hccomposer.cli.discovery.discover", fake_discover)
    rc = main(["up", "--state", str(tmp_path / "topology.json"),
               "--out", str(tmp_path / "svc"), "--dry-run"])
    assert rc == 0
    report = json.loads(capsys.readouterr().out)
    assert report["modes"] == ["llamacpp-127.0.0.1-8080"]
    assert (tmp_path / "svc" / "route.json").is_file()


def test_install_linux_places_units_and_enables_the_door(tmp_path):
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    for name in (*service.SYSTEMD_UNITS, "splice-healthcheck.sh"):
        (deploy / name).write_text(f"# {name}\n")
    home = tmp_path / "home"
    ran = []
    report = service.install(
        deploy, system="Linux", home=home, run=lambda argv: ran.append(argv) or "")
    assert not report["errors"]
    for name in service.SYSTEMD_UNITS:
        assert (home / ".config/systemd/user" / name).is_file()
    assert (home / ".local/share/splice/deploy/splice-healthcheck.sh").is_file()
    assert ["systemctl", "--user", "daemon-reload"] in ran
    assert ["systemctl", "--user", "enable", "--now", "splice-frontdoor.service"] in ran
    assert ["systemctl", "--user", "enable", "--now",
            "splice-frontdoor-healthcheck.timer"] in ran


@pytest.mark.parametrize("uid", [501, None])
def test_install_darwin_places_plists_and_bootstraps(tmp_path, monkeypatch, uid):
    if uid is None:
        monkeypatch.delattr(os, "getuid", raising=False)
    else:
        monkeypatch.setattr(os, "getuid", lambda: uid, raising=False)
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    for name in (*service.LAUNCHD_PLISTS, "splice-healthcheck.sh"):
        (deploy / name).write_text(f"<!-- {name} -->\n")
    home = tmp_path / "home"
    ran = []
    report = service.install(
        deploy, system="Darwin", home=home, run=lambda argv: ran.append(argv) or "")
    assert not report["errors"]
    for name in service.LAUNCHD_PLISTS:
        plist = home / "Library/LaunchAgents" / name
        assert plist.is_file()
        bootstraps = [a for a in ran if a[:2] == ["launchctl", "bootstrap"]]
        assert ["launchctl", "bootstrap", f"gui/{uid or 0}", str(plist)] in bootstraps


def test_install_reports_every_failure_instead_of_stopping(tmp_path):
    deploy = tmp_path / "deploy"          # nothing in it
    deploy.mkdir()
    ran = []

    def boom(argv):
        ran.append(argv)
        raise subprocess.CalledProcessError(1, argv)
    report = service.install(deploy, system="Linux", home=tmp_path / "home", run=boom)
    # every missing unit file, the healthcheck script, daemon-reload and
    # both enables each report one error — nothing stops early
    assert len(report["errors"]) == len(service.SYSTEMD_UNITS) + 1 + 1 + len(
        service.SYSTEMD_ENABLE)


def test_deploy_dir_finds_the_checkout_and_accepts_explicit(tmp_path):
    found = service.deploy_dir()
    assert found is not None and (found / "splice-frontdoor.service").is_file()
    assert (found / service.WINDOWS_HEALTHCHECK_SCRIPT).is_file()
    deploy = tmp_path / "deploy"
    deploy.mkdir()
    assert service.deploy_dir(deploy) is None  # no units inside
    (deploy / "splice-frontdoor.service").write_text("#\n")
    assert service.deploy_dir(deploy) == deploy


def test_install_windows_places_scripts_and_registers_hkcu_run_and_limited_watchdog(tmp_path):
    deploy = service.deploy_dir()
    assert deploy is not None
    home = tmp_path / "home"
    ran: list[list[str]] = []
    report = service.install(
        deploy, system="Windows", home=home, run=lambda argv: ran.append(argv) or "")
    assert not report["errors"]
    share = home / ".local" / "share" / "splice" / "deploy"
    healthcheck = share / service.WINDOWS_HEALTHCHECK_SCRIPT
    launcher = share / service.WINDOWS_LAUNCHER_SCRIPT
    assert healthcheck.is_file()
    assert launcher.is_file()

    hc_text = healthcheck.read_text(encoding="utf-8")
    assert "/v1/splice/ready" in hc_text
    assert "Invoke-WebRequest -UseBasicParsing" in hc_text
    assert 'Join-Path $PSScriptRoot "splice-frontdoor.cmd"' in hc_text
    assert "Get-NetTCPConnection" in hc_text
    assert "Stop-Process" in hc_text
    assert "Start-Process -FilePath $Launcher" in hc_text
    assert "schtasks.exe /End /TN $RestartTask" in hc_text
    assert "schtasks.exe /Run /TN $RestartTask" in hc_text

    cmd_text = launcher.read_text(encoding="utf-8")
    assert "route.json" in cmd_text
    assert "--bind 127.0.0.1 --port 18092" in cmd_text
    assert "frontdoor.log" in cmd_text

    # Non-elevated Win11 HKCU Run autostart + MINUTE LIMITED watchdog + hidden start (never ONLOGON or HIGHEST).
    # The legacy ONLOGON task from elevated installs is dropped best-effort first.
    assert len(ran) == 4
    legacy_cmd, frontdoor_cmd, watchdog_cmd, start_cmd = ran
    assert legacy_cmd == [
        "schtasks", "/Delete", "/TN", service.WINDOWS_FRONTDOOR_TASK, "/F",
    ]
    assert frontdoor_cmd[:7] == [
        "reg", "add", service.WINDOWS_RUN_REG_KEY,
        "/v", service.WINDOWS_FRONTDOOR_VALUE, "/t", "REG_SZ",
    ]
    assert frontdoor_cmd[7] == "/d"
    assert str(launcher) in frontdoor_cmd[8]
    assert frontdoor_cmd[9] == "/f"
    assert "ONLOGON" not in frontdoor_cmd
    assert "HIGHEST" not in frontdoor_cmd

    assert watchdog_cmd[:11] == [
        "schtasks", "/Create", "/F", "/SC", "MINUTE", "/MO", "1", "/RL", "LIMITED",
        "/TN", service.WINDOWS_WATCHDOG_TASK,
    ]
    assert watchdog_cmd[11] == "/TR"
    assert str(healthcheck) in watchdog_cmd[12]
    # -Launcher stays out of /TR (the healthcheck finds the launcher beside
    # itself) so the action fits schtasks' 261-character /TR limit.
    assert "-Launcher" not in watchdog_cmd[12]
    assert '-BaseUrl "http://127.0.0.1:18092"' in watchdog_cmd[12]
    # schtasks' /TR limit is a property of the rendered template, not of the
    # pytest host's tmp_path (which is longer than any real Windows profile):
    # re-render against the longest realistic profile path and measure that.
    worst_home = Path("C:/Users") / ("u" * 20)
    worst_tr = service.windows_schtasks_commands(worst_home)[1][12]
    assert len(worst_tr) <= 261
    assert "HIGHEST" not in watchdog_cmd

    assert start_cmd[:5] == [
        "powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
    ]
    assert str(launcher) in start_cmd[-1]


def test_install_windows_dry_run_writes_nothing_and_lists_hkcu_run_and_watchdog(tmp_path):
    deploy = service.deploy_dir()
    assert deploy is not None
    home = tmp_path / "home"
    ran: list[list[str]] = []
    report = service.install(
        deploy, system="Windows", home=home, dry_run=True, run=lambda argv: ran.append(argv) or "")
    assert not report["errors"]
    assert ran == []
    assert not (home / ".local").exists()
    assert any(p.endswith(service.WINDOWS_HEALTHCHECK_SCRIPT) for p in report["installed"])
    assert any(p.endswith(service.WINDOWS_LAUNCHER_SCRIPT) for p in report["installed"])
    assert any(service.WINDOWS_RUN_REG_KEY in cmd for cmd in report["enabled"])
    assert any("/SC MINUTE /MO 1 /RL LIMITED" in cmd for cmd in report["enabled"])
    assert not any("/SC ONLOGON" in cmd for cmd in report["enabled"])


def test_status_windows_parses_hkcu_run_and_missing_watchdog(tmp_path):
    queried: list[list[str]] = []

    def fake_run(argv):
        queried.append(argv)
        if argv[:2] == ["reg", "query"]:
            return (
                f"\r\n{service.WINDOWS_RUN_REG_KEY}\r\n"
                f"    {service.WINDOWS_FRONTDOOR_VALUE}    REG_SZ    \"C:\\Users\\t\\.local\\share\\splice\\deploy\\splice-frontdoor.cmd\"\r\n"
            )
        raise subprocess.CalledProcessError(1, argv)

    st = service.status(system="Windows", home=tmp_path / "home", run=fake_run)
    assert st["installed"] is True
    assert not st["errors"]
    assert st["units"][service.WINDOWS_FRONTDOOR_VALUE]["exists"] is True
    assert st["units"][service.WINDOWS_FRONTDOOR_VALUE]["status"] == "Registered"
    assert "splice-frontdoor.cmd" in st["units"][service.WINDOWS_FRONTDOOR_VALUE]["command"]
    assert st["units"][service.WINDOWS_WATCHDOG_TASK]["exists"] is False
    assert st["units"][service.WINDOWS_WATCHDOG_TASK]["status"] == "NotFound"
    assert queried == [
        ["reg", "query", service.WINDOWS_RUN_REG_KEY, "/v", service.WINDOWS_FRONTDOOR_VALUE],
        ["schtasks", "/Query", "/TN", service.WINDOWS_WATCHDOG_TASK, "/FO", "LIST"],
    ]


def test_uninstall_windows_deletes_hkcu_run_watchdog_and_removes_scripts(tmp_path):
    deploy = service.deploy_dir()
    assert deploy is not None
    home = tmp_path / "home"
    service.install(deploy, system="Windows", home=home, run=lambda argv: "")
    share = home / ".local" / "share" / "splice" / "deploy"
    assert (share / service.WINDOWS_LAUNCHER_SCRIPT).is_file()
    assert (share / service.WINDOWS_HEALTHCHECK_SCRIPT).is_file()

    # dry_run leaves files and does not invoke reg/schtasks
    dry_ran: list[list[str]] = []
    dry = service.uninstall(system="Windows", home=home, dry_run=True, run=lambda argv: dry_ran.append(argv) or "")
    assert dry_ran == [] and not dry["errors"]
    assert (share / service.WINDOWS_LAUNCHER_SCRIPT).is_file()

    ran: list[list[str]] = []
    report = service.uninstall(system="Windows", home=home, run=lambda argv: ran.append(argv) or "")
    assert not report["errors"]
    # best-effort first: stop the running door, then the legacy ONLOGON task,
    # then the disables; the registration deletes still report their names.
    stop_cmd, legacy_cmd = ran[0], ran[1]
    assert stop_cmd[:4] == ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command"]
    assert "Get-NetTCPConnection -LocalPort 18092 -State Listen" in stop_cmd[4]
    assert "Stop-Process" in stop_cmd[4]
    assert legacy_cmd == ["schtasks", "/Delete", "/TN", service.WINDOWS_FRONTDOOR_TASK, "/F"]
    assert ran[2:] == [
        ["reg", "delete", service.WINDOWS_RUN_REG_KEY, "/v", service.WINDOWS_FRONTDOOR_VALUE, "/f"],
        ["schtasks", "/Delete", "/TN", service.WINDOWS_WATCHDOG_TASK, "/F"],
    ]
    assert not (share / service.WINDOWS_LAUNCHER_SCRIPT).exists()
    assert not (share / service.WINDOWS_HEALTHCHECK_SCRIPT).exists()
    assert len(report["removed"]) == 2


def test_install_windows_collects_errors_without_stopping(tmp_path):
    deploy = tmp_path / "empty-deploy"
    deploy.mkdir()

    def boom(argv):
        raise subprocess.CalledProcessError(1, argv)

    report = service.install(deploy, system="Windows", home=tmp_path / "home", run=boom)
    # 1 missing healthcheck.ps1 + 3 failed registration/start commands
    assert len(report["errors"]) == 4


def test_windows_launcher_fallback_runs_without_splice_on_path_and_propagates_nonzero_exit(tmp_path):
    """Verify the generated :run_py fallback pins the installing interpreter +
    `-m hccomposer.cli` (never broken `-m hccomposer`), works with PATH cleared,
    propagates nonzero child exit codes, and never puts `exit /b %ERRORLEVEL%`
    inside a parenthesized cmd IF block."""
    import shlex
    import sys

    home = tmp_path / "home"
    route_dir = tmp_path / "state with spaces"
    route = route_dir / "route.json"
    cmd_text = service.render_windows_launcher(
        home, route=route, python_exe=sys.executable,
    )

    # Top-level exit propagation only: never inside parenthesized IF blocks.
    paren_depth = 0
    exit_lines = 0
    for raw_line in cmd_text.splitlines():
        line = raw_line.strip()
        if "exit /b %ERRORLEVEL%" in line:
            assert paren_depth == 0, f"stale %ERRORLEVEL% inside parenthesized block: {line}"
            exit_lines += 1
        paren_depth += line.count("(") - line.count(")")
    assert exit_lines == 2

    # Must invoke `-m hccomposer.cli`, never bare `-m hccomposer `.
    assert "-m hccomposer.cli serve" in cmd_text
    assert "-m hccomposer serve" not in cmd_text

    # Extract the exact :run_py invocation line and execute it with PATH="" (no splice binary).
    lines = [ln.strip() for ln in cmd_text.splitlines()]
    py_line = lines[lines.index(":run_py") + 1]
    cmd_part = py_line.split(">>")[0].strip()
    argv = shlex.split(cmd_part)
    assert argv[0] == os.path.abspath(sys.executable)
    assert argv[1:4] == ["-m", "hccomposer.cli", "serve"]
    assert argv[4] == str(route.resolve())

    # 1. `--help` succeeds cleanly even with PATH empty (no activated venv, no splice on PATH).
    clean_env = {k: v for k, v in os.environ.items() if k != "PATH"}
    clean_env["PATH"] = ""
    ok = subprocess.run([*argv[:4], "--help"], env=clean_env, capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    assert "route file" in ok.stdout

    # 2. Serving a missing route fails with a nonzero exit code (never masked to 0).
    fail = subprocess.run(argv, env=clean_env, capture_output=True, text=True)
    assert fail.returncode != 0


def test_cli_install_passes_custom_out_route_with_spaces_to_windows_launcher(tmp_path, monkeypatch, capsys):
    """`splice install --out <dir with spaces>` must wire the exact rendered
    route.json path into splice-frontdoor.cmd, not the default ~/.local/state/splice."""
    from hccomposer.cli import main

    home = tmp_path / "home"
    custom_out = tmp_path / "custom state dir"
    topo_path = tmp_path / "topology.json"
    fake_discover, _ = _discover_stub([_engine("http://127.0.0.1:8080", cost=_cost("a"))])
    monkeypatch.setattr("hccomposer.cli.discovery.discover", fake_discover)

    captured_calls: list[list[str]] = []
    real_install = service.install

    def win_install(deploy, **kwargs):
        return real_install(
            deploy,
            system="Windows",
            home=home,
            run=lambda argv: captured_calls.append(argv) or "",
            **kwargs,
        )

    monkeypatch.setattr("hccomposer.cli.service.install", win_install)
    rc = main(["install", "--state", str(topo_path), "--out", str(custom_out)])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert not payload["errors"]

    expected_route = (custom_out / service.ROUTE_NAME).resolve()
    expected_log = (custom_out / "frontdoor.log").resolve()
    assert expected_route.is_file()

    launcher = home / ".local" / "share" / "splice" / "deploy" / service.WINDOWS_LAUNCHER_SCRIPT
    cmd_text = launcher.read_text(encoding="utf-8")
    assert f'"{expected_route}"' in cmd_text
    assert f'"{expected_log}"' in cmd_text
    assert str((home / ".local" / "state" / "splice" / service.ROUTE_NAME).resolve()) not in cmd_text
    # legacy ONLOGON task delete (best-effort) + reg add + watchdog + start
    assert len(captured_calls) == 4
    assert captured_calls[0] == [
        "schtasks", "/Delete", "/TN", service.WINDOWS_FRONTDOOR_TASK, "/F",
    ]


# --- a first user's cold commands: one line each, and the model form works where the README names it ---

def test_serve_with_a_model_starts_managed_decode_instead_of_parsing_it_as_a_route(native_door, tmp_path, capsys):
    """The README says the first `splice serve` measures the host before the model loads. `splice serve MODEL.gguf`
    read the whole file as a route and answered `'utf-8' codec can't decode byte 0xa0`."""
    from hccomposer.cli import main

    door = tmp_path / "splice-door"
    door.symlink_to("/bin/true")
    model = tmp_path / "qwen.gguf"
    model.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\xa0" * 64)
    assert main(["serve", str(model), "--port", "19191"]) == 0
    assert native_door.pop() == [str(door), "serve", "--model", str(model), "--port", "19191",
                                 "--metacontroller", "online"]
    # Managed decode listens on loopback only: refuse another --bind rather than ignore it.
    assert main(["serve", str(model), "--bind", "0.0.0.0"]) == 2
    assert "127.0.0.1" in capsys.readouterr().err
    assert not native_door


def test_up_takes_its_model_after_a_flag(native_door, tmp_path):
    """`splice up --port 19191 MODEL.gguf` answered `unrecognized arguments: MODEL.gguf`."""
    from hccomposer.cli import main

    door = tmp_path / "splice-door"
    door.symlink_to("/bin/true")
    model = tmp_path / "qwen.gguf"
    model.touch()
    assert main(["up", "--port", "19191", str(model), "--dry-run"]) == 0
    assert native_door.pop() == [str(door), "serve", "--model", str(model), "--port", "19191",
                                 "--metacontroller", "online", "--dry-run"]


@pytest.mark.parametrize("argv, says", [
    (["status", "--state", "none.json"], "splice up"),
    (["render", "--state", "none.json"], "splice up"),
    (["route", "none.json"], "none.json"),
    (["plan", "none.json"], "none.json"),
])
def test_a_missing_input_is_one_line_not_a_traceback(argv, says, native_door, tmp_path, monkeypatch, capsys):
    from hccomposer.cli import main

    monkeypatch.chdir(tmp_path)
    assert main(argv) == 1
    err = capsys.readouterr().err
    assert err.startswith("splice: ") and err.count("\n") == 1, err
    assert says in err


def test_readiness_fails_when_ready_is_503_despite_healthy_direct_health(fake_door):
    """A 503 on /v1/splice/ready means SOMETHING splice-shaped is there and
    not ready — it must not be excused as a bare engine."""
    url, replies = fake_door
    replies["/v1/splice/ready"] = (503, {"error": "starting"})
    replies["/health"] = {"status": "ok"}
    ok, body = service.readiness(url)
    assert ok is False


def test_readiness_fails_when_ready_is_401_despite_healthy_direct_health(fake_door):
    url, replies = fake_door
    replies["/v1/splice/ready"] = (401, {"error": "unauthorized"})
    replies["/health"] = {"status": "ok"}
    ok, body = service.readiness(url)
    assert ok is False


@pytest.mark.parametrize("health_body", [
    False,
    {"healthy": False},
    {"status": "error"},
    {"status": "unhealthy"},
    {"status": "loading", "loaded": False},
    {"ready": False},
    {"error": "not serving"},
    {},
    {"status": "ok", "ready": False},
    {"status": "ok", "loaded": False},
])
def test_readiness_direct_engine_rejects_unhealthy_health_bodies(fake_door, health_body):
    """Only an absent managed endpoint (404 everywhere under /v1/splice/*)
    plus a plainly healthy /health body passes; explicit unhealthy bodies
    and non-object replies do not."""
    url, replies = fake_door
    replies.pop("/v1/splice/ready")
    replies["/health"] = health_body
    ok, body = service.readiness(url)
    assert ok is False


@pytest.mark.parametrize("health_body", [
    {"status": "ok"},
    {"healthy": True},
    {"ready": True},
    {"status": "ok", "loaded": True, "version": "0.7.8"},
])
def test_readiness_direct_engine_accepts_positive_health_bodies(fake_door, health_body):
    url, replies = fake_door
    replies.pop("/v1/splice/ready")
    replies["/health"] = health_body
    ok, body = service.readiness(url)
    assert ok is True and body["splice_door"] is False
