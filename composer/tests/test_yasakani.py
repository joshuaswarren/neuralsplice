"""Unit tests for the YASAKANI discovery/probe module (hccomposer.yasakani)."""

import pytest

from hccomposer import yasakani


# ------------------------------------------------------------- fingerprints

def _health(**over):
    body = {
        "status": "ok",
        "loaded": True,
        "version": "0.7.8",
        "model": "qwen4-35b-a3b",
        "requests_total": 42,
        "cached_tokens_total": 12345,
        "draft_accept_rate": 0.61,
        "max_context_tokens": 262144,
        "thinking_budget": 0,
    }
    body.update(over)
    return body


def test_is_yasakani_health_full_schema():
    assert yasakani.is_yasakani_health(_health())


def test_is_yasakani_health_loading_state():
    assert yasakani.is_yasakani_health(_health(status="loading", loaded=False))


def test_is_yasakani_health_rejects_other_engines():
    # llama.cpp /props and tensorfold /health don't carry draft_accept_rate
    assert not yasakani.is_yasakani_health({"status": "ok", "loaded": True})
    assert not yasakani.is_yasakani_health(_health(draft_accept_rate=None))
    assert not yasakani.is_yasakani_health({"engine": "tensorfold", "backend": "metal"})
    assert not yasakani.is_yasakani_health(None)
    assert not yasakani.is_yasakani_health("ok")


def test_is_yasakani_models_reply():
    reply = {"object": "list", "data": [
        {"id": "qwen4-35b-a3b", "object": "model", "owned_by": "local",
         "vision": False, "context_length": 262144,
         "extraction": {"q4": True, "spec": "dflash2"}},
    ]}
    assert yasakani.is_yasakani_models_reply(reply)


def test_is_yasakani_models_reply_accepts_engine_markers():
    base = {"id": "qwen3.8-27b", "object": "model", "owned_by": "local",
            "vision": False}
    for marker in ({"extraction": {"q4": True}},
                   {"steer": [{"layers": [1, 2]}]},
                   {"loop_passes": 2, "loop_omega": 0.9},
                   {"loop_think_only": True}):
        reply = {"object": "list", "data": [dict(base, **marker)]}
        assert yasakani.is_yasakani_models_reply(reply), marker


def test_is_yasakani_models_reply_rejects_generic_shape():
    """wB repro: a generic OpenAI-compatible reply with object=model,
    vision=false and context_length must NOT fingerprint as yasakani —
    none of those fields is YASAKANI-specific."""
    assert not yasakani.is_yasakani_models_reply(
        {"object": "list", "data": [
            {"id": "x", "object": "model", "owned_by": "other",
             "vision": False, "context_length": 4096}]})
    # same generic shape even with owned_by=local
    assert not yasakani.is_yasakani_models_reply(
        {"object": "list", "data": [
            {"id": "x", "object": "model", "owned_by": "local",
             "vision": False, "context_length": 262144}]})


def test_is_yasakani_models_reply_rejects_plain_openai():
    # a generic OpenAI server: no vision/marker fields -> not yasakani
    assert not yasakani.is_yasakani_models_reply(
        {"object": "list", "data": [{"id": "x", "object": "model",
                                     "owned_by": "local"}]})
    assert not yasakani.is_yasakani_models_reply({"data": []})
    assert not yasakani.is_yasakani_models_reply({})


# ------------------------------------------------------------------- probe

def _stub_get_json(replies):
    def get_json(url, timeout_s):
        for suffix, body in replies.items():
            if url.endswith(suffix):
                return body
        raise OSError("no route")
    return get_json


def test_probe_capabilities_full():
    get_json = _stub_get_json({
        "/health": _health(
            parallel=1,
            conv_cache={"hits": 3, "saved_mib": 12.5},
        ),
        "/v1/models": {"object": "list", "data": [
            {"id": "qwen4-35b-a3b", "object": "model", "owned_by": "local",
             "vision": True, "context_length": 262144}]},
    })
    caps = yasakani.probe_capabilities(
        "http://127.0.0.1:8765/v1", get_json=get_json,
        get_text=lambda *_: (_ for _ in ()).throw(OSError("down")))
    assert caps.version == "0.7.8"
    assert caps.model_id == "qwen4-35b-a3b"
    assert caps.loaded is True
    assert caps.max_context_tokens == 262144
    assert caps.draft_accept_rate == 0.61
    assert caps.cached_tokens_total == 12345
    assert caps.conv_cache is True
    assert caps.parallel == 1
    assert caps.vision is True
    assert caps.probed is True
    assert caps.native_speculation is True
    # documented engine metadata, not probed:
    assert caps.kv_format == "rotg4" and caps.kv_format_bits == 4
    assert caps.dynamic_vmm_kv == "opt-in"
    assert "openai" in caps.api_surface and "anthropic" in caps.api_surface
    assert caps.source_only is True


def test_probe_capabilities_degrades_when_health_is_down():
    caps = yasakani.probe_capabilities(
        "http://127.0.0.1:8765/v1",
        get_json=lambda *_: (_ for _ in ()).throw(OSError("down")),
        get_text=lambda *_: (_ for _ in ()).throw(OSError("down")))
    assert caps.version is None and caps.loaded is False
    assert caps.draft_accept_rate is None
    # no live fingerprint observed -> not identified -> speculation unknown
    assert caps.probed is False
    assert caps.native_speculation is None
    # static metadata still describes the engine family
    assert caps.kv_format == "rotg4"


def test_probe_capabilities_metrics_fallback_for_accept_rate():
    get_json = _stub_get_json({"/health": _health(draft_accept_rate=None)})
    # drop the field entirely so the metrics fallback engages
    def gj(url, t):
        body = get_json(url, t)
        if url.endswith("/health"):
            body = dict(body)
            body.pop("draft_accept_rate", None)
        return body
    caps = yasakani.probe_capabilities(
        "http://127.0.0.1:8765/v1", get_json=gj,
        get_text=lambda *_: "yasakani_draft_accept_rate 0.55\n# comment\n")
    assert caps.draft_accept_rate == 0.55


# -------------------------------------------------------------- delegation

def test_delegation_policy_delegates_speculation():
    pol = yasakani.delegation_policy(yasakani.YasakaniCapabilities(
        probed=True, draft_accept_rate=0.6, cached_tokens_total=100))
    assert pol.delegate_speculation is True
    assert pol.preserve_prefix_cache is True
    assert pol.respect_dynamic_kv is True
    assert any("double-speculation" in r for r in pol.reasons)


def test_native_speculation_unknown_without_probe():
    """wB repro: documented spec_mechanisms is engine *support*, not
    observed *activation* — a capabilities object with no probe evidence
    must leave native_speculation unknown, not claim it."""
    assert yasakani.YasakaniCapabilities().native_speculation is None
    # even populated fields do not prove the endpoint was probed
    assert yasakani.YasakaniCapabilities(
        draft_accept_rate=0.6).native_speculation is None


def test_native_speculation_true_when_probed():
    # the fingerprint itself proves the build wires DFlash2/specx; the
    # accept-rate field may legitimately read null (zero drafts proposed)
    assert yasakani.YasakaniCapabilities(probed=True).native_speculation is True
    assert yasakani.YasakaniCapabilities(
        probed=True, draft_accept_rate=0.6).native_speculation is True


def test_delegation_policy_no_delegate_when_unprobed():
    """Unprobed caps must not suppress SpecFabric — delegating on
    undocumented evidence was the bug."""
    pol = yasakani.delegation_policy(yasakani.YasakaniCapabilities())
    assert pol.delegate_speculation is False
    assert any("unprobed" in r or "unobserved" in r for r in pol.reasons)
    # populated but unprobed: same refusal
    pol2 = yasakani.delegation_policy(
        yasakani.YasakaniCapabilities(draft_accept_rate=0.6))
    assert pol2.delegate_speculation is False


def test_delegation_from_mapping_roundtrip():
    caps = yasakani.YasakaniCapabilities(
        version="0.7.8", loaded=True, probed=True, draft_accept_rate=0.5,
        conv_cache=True)
    deleg = yasakani.delegation_policy(caps)
    serialized = {**caps.as_dict(), "delegation": deleg.as_dict()}
    restored = yasakani.delegation_from_mapping(serialized)
    assert restored is not None
    assert restored.delegate_speculation is True
    assert restored.preserve_prefix_cache is True
    assert restored.reasons == deleg.reasons


def test_delegation_from_mapping_rejects_garbage():
    assert yasakani.delegation_from_mapping(None) is None
    assert yasakani.delegation_from_mapping("nope") is None


def test_capabilities_serialization_roundtrip():
    caps = yasakani.YasakaniCapabilities(
        version="0.7.8", model_id="qwen3.8-27b", loaded=True,
        draft_accept_rate=0.4, vision=False)
    back = yasakani.YasakaniCapabilities.from_dict(caps.as_dict())
    assert back == caps


# ------------------------------------------------------------- router gate

def _specfabric_router(tmp_path, capabilities, family="yasakani"):
    from hccomposer.parity import ParityLedger
    from hccomposer.planner import EngineCost, LinkCost, SpecFabric
    from hccomposer.router import Endpoint, Router

    draft = EngineCost("drafter", (0, 0.001, 0), (0.01, 0), "given")
    target = EngineCost("target", (0, 0.001, 0), (0.02, 0), "given")
    mode = SpecFabric(draft=draft, target=target,
                      link=LinkCost("shm", 0.0, 1e12),
                      acceptance=0.5, scoring="batched")
    endpoints = {
        "drafter": Endpoint(url="http://127.0.0.1:1/v1", model="draft-m"),
        "target": Endpoint(url="http://127.0.0.1:8765/v1",
                           model="qwen4-35b-a3b", family=family,
                           capabilities=capabilities),
    }
    router = Router(modes=[(mode, None)], endpoints=endpoints,
                    ledger=ParityLedger(tmp_path), specfabric_executor=True)
    return router, mode


def test_router_delegates_specfabric_to_yasakani(tmp_path):
    """A yasakani-family target advertising delegated speculation must gate
    the SpecFabric mode out — running tree-8 speculation on top of the
    engine's in-engine DFlash2/specx would double-speculate."""
    caps = yasakani.YasakaniCapabilities(probed=True, draft_accept_rate=0.6,
                                         conv_cache=True)
    deleg = yasakani.delegation_policy(caps)
    mapping = {**caps.as_dict(), "delegation": deleg.as_dict()}
    router, mode = _specfabric_router(tmp_path, mapping)
    gap = router._executor_gap(mode)
    assert gap is not None and "speculation" in gap


def test_router_allows_specfabric_on_unprobed_caps(tmp_path):
    """End-to-end for the wB fix: an endpoint carrying yasakani-family
    capabilities that were never probed (probed=false on the wire) must
    keep SpecFabric eligible — delegation needs observed activation."""
    caps = yasakani.YasakaniCapabilities(draft_accept_rate=0.6)
    deleg = yasakani.delegation_policy(caps)
    assert deleg.delegate_speculation is False
    mapping = {**caps.as_dict(), "delegation": deleg.as_dict()}
    router, mode = _specfabric_router(tmp_path, mapping)
    assert router._executor_gap(mode) is None


def test_router_allows_specfabric_when_unprobed(tmp_path):
    """An endpoint registered by URL only (no capability probe ran, so
    capabilities is None) keeps the SpecFabric mode eligible — the gate
    needs the family signal, not just a lucky port number."""
    router, mode = _specfabric_router(tmp_path, None)
    assert router._executor_gap(mode) is None


def test_router_gate_scoped_to_yasakani_family(tmp_path):
    """Delegation metadata on a non-yasakani endpoint is ignored."""
    caps = yasakani.YasakaniCapabilities(draft_accept_rate=0.6)
    deleg = yasakani.delegation_policy(caps)
    mapping = {**caps.as_dict(), "delegation": deleg.as_dict()}
    router, mode = _specfabric_router(tmp_path, mapping, family="llamacpp")
    assert router._executor_gap(mode) is None


def test_from_dict_refuses_a_scalar_where_an_array_is_serialized():
    """spec_mechanisms: "dflash2" would iterate a string into one
    mechanism per character. Every array field refuses non-list shapes."""
    for key in ("spec_mechanisms", "api_surface", "backends"):
        for bad in ("dflash2", {"a": 1}, 7):
            with pytest.raises(ValueError, match=key):
                yasakani.YasakaniCapabilities.from_dict({key: bad})


def test_from_dict_keeps_defaults_and_roundtrip_intact():
    caps = yasakani.YasakaniCapabilities(probed=True, draft_accept_rate=0.5)
    back = yasakani.YasakaniCapabilities.from_dict(caps.as_dict())
    assert back == caps
    assert back.kv_format_bits == yasakani.KV_FORMAT_BITS
    assert back.spec_mechanisms == yasakani.SPEC_MECHANISMS
    empty = yasakani.YasakaniCapabilities.from_dict({"kv_format_bits": 0})
    assert empty.kv_format_bits == 0


def test_capabilities_from_dict_tolerates_wrong_typed_kv_format_bits():
    """A stored capabilities mapping with a malformed kv_format_bits must not
    crash capability resolution: the router calls delegation_from_mapping on
    every decision for a yasakani endpoint, so a raw TypeError/ValueError
    here takes requests down instead of falling back to the known default."""
    for bad in ("7.5", None, [], {}, True, 7.9):
        caps = yasakani.YasakaniCapabilities.from_dict({"kv_format_bits": bad})
        assert caps.kv_format_bits == yasakani.KV_FORMAT_BITS
    caps = yasakani.YasakaniCapabilities.from_dict({"kv_format_bits": 32})
    assert caps.kv_format_bits == 32
    assert yasakani.YasakaniCapabilities.from_dict({}).kv_format_bits == yasakani.KV_FORMAT_BITS


def test_delegation_from_mapping_survives_malformed_capabilities():
    mapping = {"kv_format_bits": None, "probed": True}
    policy = yasakani.delegation_from_mapping(mapping)
    assert policy is not None and policy.delegate_speculation is True


def test_router_gate_names_corrupt_capabilities(tmp_path):
    """End-to-end: a route file whose yasakani capabilities carry a malformed
    array field gates only that mode, with a named reason — the refusal does
    not escape _executor_gap and take every route down."""
    router, mode = _specfabric_router(tmp_path, {"spec_mechanisms": "dflash2"})
    gap = router._executor_gap(mode)
    assert gap is not None and "spec_mechanisms" in gap


def test_corrupt_capabilities_gate_only_their_own_mode(tmp_path):
    """The outage shape from review: one SpecFabric mode over corrupt
    capabilities plus a healthy Single mode must still serve the healthy
    model — decide() collects the corrupt mode's reason in `unavailable`
    and keeps going."""
    from hccomposer.parity import ParityLedger
    from hccomposer.planner import EngineCost, LinkCost, Single, SpecFabric
    from hccomposer.router import Endpoint, Router

    draft = EngineCost("drafter", (0, 0.001, 0), (0.01, 0), "given")
    target = EngineCost("target", (0, 0.001, 0), (0.02, 0), "given")
    spec = SpecFabric(draft=draft, target=target,
                      link=LinkCost("shm", 0.0, 1e12),
                      acceptance=0.5, scoring="batched")
    solo = Single(EngineCost("healthy", (0, 0.001, 0), (0.02, 0), "given"))
    endpoints = {
        "drafter": Endpoint(url="http://127.0.0.1:1/v1", model="draft-m"),
        "target": Endpoint(url="http://127.0.0.1:8765/v1",
                           model="qwen4-35b-a3b", family="yasakani",
                           capabilities={"spec_mechanisms": "dflash2"}),
        "healthy": Endpoint(url="http://127.0.0.1:9/v1", model="healthy-m"),
    }
    router = Router(modes=[(spec, None), (solo, None)],
                    endpoints=endpoints, ledger=ParityLedger(tmp_path),
                    specfabric_executor=True)
    healthy = {"drafter", "target", "healthy"}
    decision = router.decide(1, 1, "healthy-m", healthy)
    assert "healthy" in decision.mode
    assert any("spec_mechanisms" in u for u in decision.unavailable)
