"""Splice auto-topology: zero-config engine discovery, health and failover.

One pass answers three questions without a hand-edited plan file: which
inference engines answer OpenAI-compatible probes on this host and on the
LAN, which accelerators and links the host can offer them, and which
engines are healthy right now. The result is a `TopologySnapshot`, the
read model the unified front door (splice_server.py) and the planner
consume. `splice discover` writes one, `splice status` refreshes health
in place, and `splice bench` upgrades an engine's cost basis from
"advertised" to measured.

No manual JSON editing: endpoints default to the watched engine families'
well-known loopback ports, and any reachable URL is probed the same way.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import json
import os
import platform
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from typing import Any

from hccomposer import augur, lemonade, native_draft, tensorfold, yasakani
from hccomposer.engine import OpenAICompletions, bench, cost_from_bench, kv_handoff, post_json
from hccomposer.hardware import Accelerator, HostInventory, probe_host
from hccomposer.linkprobe import (
    DEFAULT_PORT,
    InterfaceInfo,
    LinkMeasurement,
    TcpPeer,
    probe_link,
    resolve_ip,
    route_interface,
)
from hccomposer.planner import EngineCost
from hccomposer.system import Clock, run_command

GetJson = Callable[[str, float], Mapping[str, Any]]
GetText = Callable[[str, float], str]
GetHeaders = Callable[[str, float], Mapping[str, str]]

HEALTH_TIMEOUT_S = 2.0
MODELS_TIMEOUT_S = 3.0

# The engine bus: every watched family, its loopback port list and the
# shape of a healthy answer. Families share ports; probing is per-URL, so
# one entry per (family, port) pair covers the whole bus. "family" is a
# hint — a URL's identity comes from what it answers, not from the table.
ENGINE_PORTS: dict[str, tuple[int, ...]] = {
    "llamacpp": (8080, 8081, 8090, 8091, 18080),
    "omlx": (8080, 8002, 8234),
    "omarchy-mlx": (8080, 8085),
    "vllm": (8000, 8001),
    "sglang": (8000,),
    "mlx-serve": (8080,),
    "ollama": (11434,),
    # Sushi (beamivalice/sushi, MIT): Zig/Metal STQ engine, OpenAI-compatible,
    # default 127.0.0.1:12345 — per-URL identity via /v1/models, never the port.
    "sushi": (12345,),
    "lmstudio": (1234,),
    "omarchy-ane": (8100,),
    "strata": (8200,),
    "merlin": (8300,),
    "tensorfold": (8080, 8400),
    "tqllm": (8500,),
    "plasm": (18563,),
    # MTPLX (youssofal/MTPLX, Apache-2.0): native-MTP spec decode on Apple
    # Silicon, `mtplx serve` default 127.0.0.1:8000 — shared with vllm; the
    # per-URL owned_by probe decides which family is actually live.
    "mtplx": (8000,),
    # SoloSpec (NVlabs/SoloSpec, MIT): in-engine self-speculative decoding
    # (LoRA draft adapter + LiteTree verification, zero separate draft
    # model, zero extra KV cache) served behind an OpenAI-compatible
    # SGLang patch (sglang_qwen38, default port 30000). Per-URL identity
    # via the served_by/model stamp, never the port alone.
    "solospec": (30000,),
    # FuseSpec (NVIDIA, arXiv:2612.37709): SoloSpec's successor; one forward
    # pass verifies a proposal and drafts the next ones. Also a SGLang patch,
    # so it shares the port and is told apart the same way.
    "fusespec": (30000,),
    # Betelgeuse (Betelgeuse-AI/Betelgeuse, MIT): llama.cpp fork for
    # consumer GPUs; `betelgeuse serve` is OpenAI-compatible on :8080 like
    # llama.cpp — per-URL identity via /betelgeuse/telemetry, never the
    # port alone.
    "betelgeuse": (8080,),
    # SandRunes (KyaniteLabs/SandRunes): llama.cpp fork with native OECP-1.0
    # L0 discovery (/.well-known/oecp), native llama_ls_* C API, and in-engine
    # MTP/DFlash2/DSpark speculation. Shares llama.cpp ports — per-URL identity
    # comes from /props `sandrune_multipliers` or /.well-known/oecp, never the port.
    "sandrune": (8080, 8081, 8090),
    # YASAKANI (yasakani-dev/yasakani, Apache-2.0, source builds only — its
    # prebuilt DLLs are never fetched): single-GPU CUDA/HIP/Vulkan engine for
    # Qwen3.8-27B / Qwen4-35B-A3B, OpenAI+Anthropic API on :8765. Per-URL
    # identity via the /health schema (draft_accept_rate et al.), never the
    # port alone.
    "yasakani": (yasakani.DEFAULT_PORT,),
    # R4ZZ3/Augur (Workbook #225): OpenAI-compatible engine on :30255.
    # Per-URL identity comes from GET /ready, x-augur-* response headers,
    # or augur_telemetry, never the port alone.
    "augur": (augur.DEFAULT_PORT,),
    # Lemonade Server (lemonade-sdk/lemonade, Apache-2.0): OpenAI-compatible
    # local server for AMD Ryzen AI (ONNX Runtime GenAI on the NPU plus
    # iGPU/dGPU, optional hybrid NPU+iGPU execution). Python-server generations
    # use :8000 with /api/v1; current lemond uses :13305 and also serves bare
    # /v1. Per-URL identity comes from owned_by/system-info, never the port.
    "lemonade": lemonade.WATCHED_PORTS,
}


def default_endpoint_urls(host: str = "127.0.0.1") -> tuple[str, ...]:
    """Loopback URLs for every watched engine port; the probe decides which are live."""
    seen: set[str] = set()
    urls = []
    for ports in ENGINE_PORTS.values():
        for port in ports:
            url = f"http://{host}:{port}"
            if url not in seen:
                seen.add(url)
                urls.append(url)
    return tuple(urls)


@contextlib.contextmanager
def _open(url: str, timeout_s: float) -> Iterator[http.client.HTTPResponse]:
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            yield response
    except http.client.HTTPException as error:  # a cut or non-HTTP reply raises these; they are not OSErrors
        raise OSError(f"the reply from {url} failed: {error!r}") from error


def _get_json(url: str, timeout_s: float) -> Mapping[str, Any]:
    with _open(url, timeout_s) as response:
        body = json.loads(response.read())
    if not isinstance(body, Mapping):
        raise ValueError(f"{url} answered JSON that is not an object")
    return body


def _get_text(url: str, timeout_s: float) -> str:
    with _open(url, timeout_s) as response:
        return response.read().decode("utf-8", "replace")


def _get_headers(url: str, timeout_s: float) -> Mapping[str, str]:
    with _open(url, timeout_s) as response:
        return {str(name).lower(): str(value) for name, value in response.headers.items()}


def _model_entries(models_reply: Mapping[str, Any]) -> tuple[tuple[str, ...], dict[str, str]]:
    """Ordered advertised ids plus the alias→canonical map the backend
    declares. An entry may stamp `alias_of` with the canonical id it is an
    alias of (Strata lists both the full id and short aliases); entries
    without the marker are ids in their own right."""
    data = models_reply.get("data")
    if not isinstance(data, list):
        return (), {}
    ids, aliases = [], {}
    for entry in data:
        if not (isinstance(entry, Mapping) and isinstance(entry.get("id"), str)
                and entry["id"].strip()):
            continue
        ids.append(entry["id"])
        canonical = entry.get("alias_of")
        if isinstance(canonical, str) and canonical.strip() and canonical != entry["id"]:
            aliases[entry["id"]] = canonical
    return tuple(ids), aliases


def _model_ids(models_reply: Mapping[str, Any]) -> tuple[str, ...]:
    return _model_entries(models_reply)[0]


def _owned_by_has(models_reply: Mapping[str, Any], needle: str) -> bool:
    """Any /v1/models entry stamps `owned_by` containing the family token."""
    data = models_reply.get("data")
    if not isinstance(data, list):
        return False
    return any(
        isinstance(m, Mapping) and needle in str(m.get("owned_by", "")).lower()
        for m in data
    )


def probe_llamacpp_kv_types(props: Mapping[str, Any]) -> tuple[str, str]:
    """Read optional cache_type_k / cache_type_v hints from llama.cpp /props."""
    if not isinstance(props, Mapping):
        return "", ""
    cfg = props.get("default_generation_settings")
    params = cfg.get("params") if isinstance(cfg, Mapping) else None
    tk = str(props.get("cache_type_k") or (params.get("cache_type_k") if isinstance(params, Mapping) else "") or "")
    tv = str(props.get("cache_type_v") or (params.get("cache_type_v") if isinstance(params, Mapping) else "") or "")
    return tk.strip().lower(), tv.strip().lower()


def is_sandrune_l0(doc: Any) -> bool:
    if not isinstance(doc, Mapping) or doc.get("oecp_version") != "1.0":
        return False
    engine = doc.get("engine")
    levels = doc.get("supported_levels")
    return (isinstance(engine, Mapping) and str(engine.get("name", "")).strip().lower() == "sandrune"
            and isinstance(levels, list) and any(type(lvl) is int and lvl == 0 for lvl in levels))


def _oecp_features(features: Any) -> dict[str, str]:
    if not isinstance(features, Mapping):
        return {}
    return {
        key: features[key]
        for key in ("prefill", "prefix_hash_dedup", "state_export", "state_import",
                    "layer_span", "verify_batch", "draft")
        if features.get(key) in ("supported", "absent", "stub", "c_api", "managed_only")
    }


def _probe_oecp_l0(base: str, *, get: GetJson, timeout_s: float) -> dict[str, Any] | None:
    """Best-effort SandRunes OECP-1.0 L0 discovery summary."""
    for suffix in ("/.well-known/oecp", "/v1/oecp/capabilities"):
        try:
            doc = get(base + suffix, timeout_s)
        except (OSError, ValueError):
            continue
        if is_sandrune_l0(doc):
            break
    else:
        return None
    engine = doc.get("engine")
    levels = doc.get("supported_levels")
    models_out = []
    models = doc.get("models")
    for entry in models if isinstance(models, list) else ():
        if not isinstance(entry, Mapping):
            continue
        mid = entry.get("model_id")
        if not isinstance(mid, str) or not mid:
            continue
        topo = entry["state_topology"] if isinstance(entry.get("state_topology"), Mapping) else {}
        exact = entry["exactness"] if isinstance(entry.get("exactness"), Mapping) else {}
        models_out.append({
            "model_id": mid,
            "architecture": str(entry.get("architecture") or "unknown"),
            "state_topology": str(topo.get("kind") or "unknown"),
            "kv_dtype": topo["kv_dtype"] if isinstance(topo.get("kv_dtype"), str) else "undeclared",
            "rollback_exact": exact.get("rollback_exact") is True,
            "rollback_strategy": str(exact.get("rollback_strategy") or "unknown"),
            "features": _oecp_features(entry.get("features")),
        })
    return {
        "oecp_version": "1.0",
        "engine": dict(engine) if isinstance(engine, Mapping) else {},
        "supported_levels": [int(lvl) for lvl in levels if isinstance(lvl, int) and not isinstance(lvl, bool)]
        if isinstance(levels, list) else [],
        "models": models_out,
        "transports": dict(doc["transports"]) if isinstance(doc.get("transports"), Mapping) else {},
    }


def probe_sandrune(base: str, *, get: GetJson = _get_json,
                   timeout_s: float = HEALTH_TIMEOUT_S) -> dict[str, Any] | None:
    """Attach engine-wide prefix counters to confirmed L0, never infer hits from capabilities."""
    caps = _probe_oecp_l0(base, get=get, timeout_s=timeout_s)
    if caps is None:
        return None
    try:
        stats = get(f"{base}/v1/oecp/stats", timeout_s)
    except (OSError, ValueError):
        return caps
    counters = stats.get("cache")
    if stats.get("oecp_version") == caps["oecp_version"] and isinstance(counters, Mapping):
        measured = {
            key: counters[key] for key in ("prefix_hits", "prefix_tokens_reused")
            if type(counters.get(key)) is int and counters[key] >= 0
        }
        if measured:
            caps["cache"] = measured
    return caps


def detect_family(url: str, models_reply: Mapping[str, Any], *, get: GetJson = _get_json,
                  get_headers: GetHeaders | None = None,
                  timeout_s: float = HEALTH_TIMEOUT_S) -> str:
    """Name the engine family from what the endpoint exposes, not its port.

    llama.cpp answers /props with `default_generation_settings`; vLLM and
    oMLX keep a pure OpenAI surface; anything that only answers /v1/models
    is a generic OpenAI engine. A family guess that cannot be confirmed
    stays "openai" rather than guessed wrong.
    """
    root = url.rstrip("/").removesuffix("/v1")
    try:
        props = get(f"{root}/props", timeout_s)
        # SandRunes retains llama.cpp's default_generation_settings and
        # owned_by. Only its own marker distinguishes the fork, not Vulkan.
        if isinstance(props.get("sandrune_multipliers"), Mapping):
            return "sandrune"
        if isinstance(props.get("default_generation_settings"), Mapping):
            # Betelgeuse is a llama.cpp fork with the same /props shape; its
            # /betelgeuse/telemetry endpoint is the distinguishing marker.
            try:
                telemetry = get(f"{root}/betelgeuse/telemetry", timeout_s)
                if isinstance(telemetry, Mapping) and isinstance(
                    telemetry.get("server"), Mapping
                ):
                    return "betelgeuse"
            except (OSError, ValueError, urllib.error.URLError):
                pass
            # Strata keeps the same llama.cpp /props surface, so the generic
            # match would label it llamacpp. Its own markers win: /v1/models
            # entries carry owned_by "strata" and /health answers
            # service "strata" — checked before the llamacpp fallback.
            if _owned_by_has(models_reply, "strata"):
                return "strata"
            try:
                health = get(f"{root}/health", timeout_s)
                if isinstance(health, Mapping) and str(health.get("service", "")).lower() == "strata":
                    return "strata"
            except (OSError, ValueError, urllib.error.URLError):
                pass
            if _probe_oecp_l0(root, get=get, timeout_s=timeout_s) is not None:
                return "sandrune"
            return "llamacpp"
        if props.get("role") == "omarchy-ane" or "ane" in str(props.get("device", "")).lower():
            return "omarchy-ane"
    except (OSError, ValueError, urllib.error.URLError):
        pass
    served_by = str(models_reply.get("served_by", "")).lower()
    for family in ENGINE_PORTS:
        if family.replace("-", "") in served_by.replace("-", ""):
            return family
    # R4ZZ3/Augur: /ready readiness JSON, x-augur-* response headers, or
    # augur_telemetry. The port is only where it usually listens.
    if augur.is_augur_models_reply(models_reply):
        return "augur"
    try:
        if augur.is_augur_ready(get(f"{root}{augur.READY_PATH}", timeout_s)):
            return "augur"
    except (OSError, ValueError, urllib.error.URLError):
        pass
    if get_headers is not None:
        try:
            headers = get_headers(f"{root}{augur.READY_PATH}", timeout_s)
            if augur.parse_augur_headers(headers):
                return "augur"
        except (OSError, ValueError, urllib.error.URLError):
            pass
    # MTPLX stamps `owned_by: "mtplx"` on each /v1/models entry (jit_router);
    # Strata stamps `owned_by: "strata"` the same way — that marker decides a
    # Strata whose /props did not match the llama.cpp shape either.
    for owned in ("mtplx", "strata"):
        if _owned_by_has(models_reply, owned):
            return owned
    # TensorFold stamps `owned_by: "tensorfold"` on /v1/models, and exposes
    # /v1/myelin/status plus its native /health schema.
    if tensorfold.is_tensorfold_models_reply(models_reply):
        return "tensorfold"
    try:
        if tensorfold.is_tensorfold_myelin_reply(
            get(f"{root}/v1/myelin/status", timeout_s)
        ):
            return "tensorfold"
    except (OSError, ValueError, urllib.error.URLError):
        pass
    try:
        if tensorfold.is_tensorfold_health(get(f"{root}/health", timeout_s)):
            return "tensorfold"
    except (OSError, ValueError, urllib.error.URLError):
        pass
    # YASAKANI: /health's draft_accept_rate/loaded/version/model schema is
    # the fingerprint; the models reply is the secondary check.
    try:
        if yasakani.is_yasakani_health(get(f"{root}/health", timeout_s)):
            return "yasakani"
    except (OSError, ValueError, urllib.error.URLError):
        pass
    if yasakani.is_yasakani_models_reply(models_reply):
        return "yasakani"
    for m in _model_ids(models_reply):
        for family in ("solospec", "fusespec"):
            if family in m.lower():
                return family
    # Lemonade Server: its models entries stamp owned_by "lemonade". When no
    # downloaded model is present to carry that stamp, the system-info host +
    # CPU/AMD-device inventory is the secondary fingerprint. The port is only
    # where it usually listens (:8000 is shared with vllm).
    if lemonade.is_lemonade_models_reply(models_reply):
        return "lemonade"
    for system_info_url in lemonade.api_urls(root, lemonade.SYSTEM_INFO_PATH):
        try:
            if lemonade.is_lemonade_system_info_reply(get(system_info_url, timeout_s)):
                return "lemonade"
        except (OSError, ValueError, urllib.error.URLError):
            pass
    if _probe_oecp_l0(root, get=get, timeout_s=timeout_s) is not None:
        return "sandrune"
    return "openai"


@dataclass(frozen=True)
class DiscoveredEngine:
    """One OpenAI-compatible endpoint as last probed."""

    url: str
    family: str
    models: tuple[str, ...]
    healthy: bool
    latency_s: float | None
    probed_at: str
    error: str | None = None
    cost: EngineCost | None = None
    # (n_vocab, tokenizer fingerprint): n_vocab 0 means the engine did not
    # report it, the fingerprint is the sha256 of a fixed probe's token ids
    # — tokenizer identity, so spec-decode pairing compares vocab, not
    # model files. None when the engine has no /tokenize to fingerprint.
    vocab: tuple[int, int] | None = None
    # Optional probed engine capabilities + delegation policy (e.g. TensorFold
    # v1.4.7+ --myelin, LBF11, native MTP/DFlash2, spec_arbiter, prefix cache).
    capabilities: Mapping[str, Any] | None = None
    # alias→canonical map the backend declares on /v1/models entries
    # (`alias_of`): keeps the explicit target so a short alias listed first
    # can never hijack the canonical wire id.
    model_aliases: Mapping[str, str] | None = None


@dataclass(frozen=True)
class TopologySnapshot:
    """The live topology read model: host accelerators, engines, links, costs.

    splice_server.py consumes this directly; `to_plan_dict()` emits the
    engines/links sections a plan file carries, so a snapshot can seed a
    plan without hand-editing.
    """

    probed_at: str
    host: HostInventory
    engines: tuple[DiscoveredEngine, ...]
    links: tuple[LinkMeasurement, ...]

    def healthy_engines(self) -> tuple[DiscoveredEngine, ...]:
        return tuple(e for e in self.engines if e.healthy)

    def engine_health(self) -> dict[str, bool]:
        return {e.url: e.healthy for e in self.engines}

    def to_plan_dict(self) -> dict[str, Any]:
        """engines/links in plan-file shape; measured costs where bench ran, advertised placeholders nowhere —
        an unmeasured engine is omitted rather than guessed."""
        engines = {
            e.url: {"engine": asdict(e.cost)}
            for e in self.engines
            if e.healthy and e.cost is not None
        }
        links = {
            link.peer: {"link": {"rtt_s": link.rtt_min_us / 1e6, "Bps": min(link.up_Bps, link.down_Bps)}}
            for link in self.links
        }
        return {"engines": engines, "links": links}

    def as_dict(self) -> dict[str, Any]:
        return {
            "probed_at": self.probed_at,
            "host": asdict(self.host),
            "engines": [
                {k: v for k, v in asdict(e).items() if k not in ("cost", "capabilities")}
                | ({"cost": asdict(e.cost)} if e.cost is not None else {})
                | ({"capabilities": dict(e.capabilities)} if e.capabilities is not None else {})
                for e in self.engines
            ],
            "links": [asdict(link) for link in self.links],
        }


VOCAB_PROBE = "splice tokenizer probe 0123456789 Αθήνα"


def _probe_vocab(base: str, *, get: GetJson = _get_json,
                 timeout_s: float = HEALTH_TIMEOUT_S) -> tuple[int, int] | None:
    """(n_vocab, fingerprint) for spec-decode pairing, or None when the
    engine cannot be fingerprinted. The fingerprint hashes the token ids
    a fixed probe produces — the same tokenizer returns the same ids on
    any host, which is the compatibility a draft/target pair needs.
    n_vocab comes from llama.cpp's /props when it reports one."""
    try:
        reply = post_json(
            f"{base}/tokenize", {"content": VOCAB_PROBE}, timeout_s)
    except (OSError, ValueError):
        return None
    tokens = reply.get("tokens")
    if not isinstance(tokens, list) or any(
            not isinstance(t, int) or isinstance(t, bool) for t in tokens):
        return None
    fingerprint = int.from_bytes(
        hashlib.sha256(json.dumps(tokens).encode()).digest()[:8], "little")
    n_vocab = 0
    try:
        props = get(f"{base}/props", timeout_s)
        n_vocab = int(props.get("n_vocab", 0) or 0)
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return n_vocab, fingerprint


def _parallelism_by_model(entries: list[Any]) -> dict[str, Any]:
    """Read optional L0 mirrors on /v1/models without extra probes or routing changes."""
    result = {}
    for entry in entries:
        if not isinstance(entry, Mapping) or "parallelism" not in entry:
            continue
        mid = entry.get("id")
        if not isinstance(mid, str) or not mid.strip():
            continue
        # Ignore malformed hints without changing endpoint health (OECP-1 §3.1).
        group = entry["parallelism"]
        if not isinstance(group, Mapping):
            continue
        size, vendors, scope = group.get("tp_size"), group.get("vendors"), group.get("exactness_scope")
        if not isinstance(size, int) or isinstance(size, bool) or size < 1:
            continue
        if not isinstance(vendors, list) or not 1 <= len(vendors) <= size:
            continue
        if any(not isinstance(v, str) or not v or v != v.strip() for v in vendors):
            continue
        if len({v.casefold() for v in vendors}) != len(vendors) or scope not in ("engine", "unverified"):
            continue
        result[mid] = {"tp_size": size, "vendors": list(vendors), "exactness_scope": scope}
    return result


def probe_endpoint(url: str, *, get: GetJson = _get_json,
                   get_text: GetText = _get_text, get_headers: GetHeaders | None = None,
                   clock: Clock,
                   now: Callable[[], datetime], timeout_s: float = MODELS_TIMEOUT_S,
                   family_hint: str | None = None) -> DiscoveredEngine:
    """One endpoint's health and model list. Health means an OpenAI models
    endpoint answers with a data list inside timeout (Lemonade's Python-server
    generations keep theirs under /api/v1/models; the fallback canonicalizes
    the base so `url` is always a real OpenAI prefix).

    `family_hint` is the operator-declared family for generic OpenAI-shaped
    servers (mlx-lm lines expose no family marker on the wire); a declared
    hint wins over detection so capability probing runs under the final
    family — the native-draft delegation decision reads the same probe."""
    # Accept either an engine root or a base already ending in /v1. The latter
    # also normalizes Lemonade's legacy /api/v1 base to /api.
    base = url.rstrip("/").removesuffix("/v1")
    start = clock()
    headers_getter = get_headers
    if headers_getter is None and get is _get_json:
        headers_getter = _get_headers
    try:
        try:
            reply = get(f"{base}/v1/models", timeout_s)
        except urllib.error.HTTPError as error:
            # Lemonade's Python-server generations expose models only below
            # /api/v1. Canonicalize the stored base to /api so later inference
            # requests use the same real OpenAI prefix instead of root + /v1.
            if error.code != 404 or base.endswith("/api"):
                raise
            api_base = f"{base}/api"
            reply = get(f"{api_base}/v1/models", timeout_s)
            base = api_base
        latency = clock() - start
        # Family detection and capability reporting must see the same L0 document.
        get = cache(get)
        family = family_hint or detect_family(base, reply, get=get, get_headers=headers_getter,
                                              timeout_s=min(timeout_s, HEALTH_TIMEOUT_S))
        if not isinstance(reply.get("data"), list):
            return DiscoveredEngine(
                base, family, (), False, latency, now().isoformat(),
                "malformed /v1/models reply: data is not a list")
        models, model_aliases = _model_entries(reply)
        if not models:
            return DiscoveredEngine(
                base, family, (), False, latency, now().isoformat(),
                "/v1/models lists no models")
        capabilities: dict[str, Any] | None = None
        if family == "tensorfold":
            # get_text rides the same injection seam as get: a caller that
            # stubs HTTP JSON must also own the /metrics text probe, or the
            # default urllib fetch reaches the network from under the stub.
            tf_caps = tensorfold.probe_capabilities(
                base, get_json=get, get_text=get_text,
                timeout_s=min(timeout_s, HEALTH_TIMEOUT_S)
            )
            tf_deleg = tensorfold.delegation_policy(tf_caps)
            capabilities = {**tf_caps.as_dict(), "delegation": tf_deleg.as_dict()}
        elif family == "yasakani":
            yk_caps = yasakani.probe_capabilities(
                base, get_json=get, get_text=get_text,
                timeout_s=min(timeout_s, HEALTH_TIMEOUT_S)
            )
            yk_deleg = yasakani.delegation_policy(yk_caps)
            capabilities = {**yk_caps.as_dict(), "delegation": yk_deleg.as_dict()}
        elif family == "augur":
            ag_caps = augur.probe_capabilities(
                base, get_json=get, get_headers=headers_getter,
                timeout_s=min(timeout_s, HEALTH_TIMEOUT_S), models_reply=reply,
            )
            capabilities = ag_caps.as_dict()
        elif family == "lemonade":
            # Discovery metadata only: GPU/NPU inventory + supported_features
            # as the endpoint declares them; the delegation policy keeps
            # speculation with the composer (claim law — no receipt, no claim).
            lm_caps = lemonade.probe_capabilities(
                base, get_json=get, timeout_s=min(timeout_s, HEALTH_TIMEOUT_S)
            )
            lm_deleg = lemonade.delegation_policy(lm_caps)
            capabilities = {**lm_caps.as_dict(), "delegation": lm_deleg.as_dict()}
        elif family in native_draft.NATIVE_DRAFT_FAMILIES or family == "openai":
            # omarchy-mlx / mlx-serve: an advertisement (never an assumption)
            # decides delegation; a plain OpenAI-shaped engine probes to
            # empty capabilities and keeps its own drafter discovery.
            # mlx-lm lines expose no family marker on the wire, so an
            # mlx-serve server that detect_family cannot name lands here
            # as "openai" — it gets the same probe, and only an actual
            # advertisement attaches capabilities (a silent generic
            # endpoint keeps capabilities=None exactly as before).
            nd_caps = native_draft.probe_capabilities(
                base, family=family, get_json=get,
                timeout_s=min(timeout_s, HEALTH_TIMEOUT_S), models_reply=reply,
            )
            if (family in native_draft.NATIVE_DRAFT_FAMILIES
                    or nd_caps.native_speculation or nd_caps.spec_mechanisms
                    or nd_caps.draft_sources):
                nd_deleg = native_draft.delegation_policy(nd_caps)
                capabilities = {**nd_caps.as_dict(), "delegation": nd_deleg.as_dict()}
            if family == "sandrune":
                oecp_l0 = probe_sandrune(
                    base, get=get, timeout_s=min(timeout_s, HEALTH_TIMEOUT_S)
                )
                if oecp_l0 is not None:
                    capabilities = {**(capabilities or {}), "oecp": oecp_l0}
        if groups := _parallelism_by_model(reply["data"]):
            capabilities = {**(capabilities or {}), "parallelism_by_model": groups}
        return DiscoveredEngine(base, family, models, True, latency, now().isoformat(),
                                vocab=_probe_vocab(base, get=get),
                                capabilities=capabilities,
                                model_aliases=model_aliases or None)
    except (OSError, ValueError, KeyError, urllib.error.URLError) as error:
        return DiscoveredEngine(
            base, family_hint or "unknown", (), False, None, now().isoformat(),
            f"{type(error).__name__}: {error}"
        )


def probe_all(urls: Sequence[str], probe: Callable[[str], DiscoveredEngine]) -> tuple[DiscoveredEngine, ...]:
    """Overlap endpoint timeouts while keeping results in URL order."""
    with ThreadPoolExecutor(max_workers=min(max(1, len(urls)), 24)) as pool:
        return tuple(pool.map(probe, urls))


def discover(
    endpoints: Sequence[str] | None = None,
    *,
    peers: Sequence[str] = (),
    peer_port: int = DEFAULT_PORT,
    link_target_s: float = 0.5,
    get: GetJson = _get_json,
    get_headers: GetHeaders | None = None,
    clock: Clock,
    nonce: Callable[[], str],
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    host: HostInventory | None = None,
    families: Mapping[str, str] | None = None,
) -> TopologySnapshot:
    """Full sweep: local accelerator inventory, endpoint health sweep, link probes to serving peers.

    `families` is an operator-declared family per endpoint URL: engines that expose no
    family marker in /v1/models or /props (mlx-lm and other generic OpenAI servers) stay
    correctly named instead of collapsing into "openai" or "unknown"."""
    inventory = host or probe_host()
    urls = tuple(endpoints) if endpoints else default_endpoint_urls()
    hints = {url.rstrip("/"): family for url, family in (families or {}).items()}
    engines = tuple(
        replace(engine, family=hints[engine.url]) if engine.url in hints else engine
        for engine in probe_all(urls, lambda url: probe_endpoint(
            url, get=get, get_headers=get_headers, clock=clock, now=now,
            family_hint=hints.get(url)))
    )
    links = []
    for peer in peers:
        try:
            ip = resolve_ip(peer, peer_port)
            interface = route_interface(ip, system=platform.system().lower(), run=run_command)
            with TcpPeer(ip, peer_port) as handle:
                links.append(
                    probe_link(handle, peer, interface, clock=clock,
                               measured_at=now().isoformat(), target_s=link_target_s)
                )
        except (OSError, ValueError, ConnectionError):
            # A dead peer is a finding, not a crash: the snapshot keeps the
            # engines that did answer; the link simply stays unlisted.
            continue
    return TopologySnapshot(now().isoformat(), inventory, engines, tuple(links))


def refresh_health(snapshot: TopologySnapshot, *, get: GetJson = _get_json,
                   get_headers: GetHeaders | None = None, clock: Clock,
                   now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> TopologySnapshot:
    """Re-probe every engine's health; costs and links carry over unchanged. A newly dead engine stays listed
    (family/models kept, healthy=False) so the failover surface is visible."""
    engines = []
    known = {e.url: e.family for e in snapshot.engines}
    probes = probe_all([e.url for e in snapshot.engines], lambda url: probe_endpoint(
        url, get=get, get_headers=get_headers, clock=clock, now=now,
        family_hint=known.get(url) or None))
    for engine, fresh in zip(snapshot.engines, probes, strict=True):
        engines.append(replace(fresh, family=fresh.family if fresh.healthy else engine.family,
                               models=fresh.models if fresh.healthy else engine.models,
                               cost=engine.cost))
    return replace(snapshot, probed_at=now().isoformat(), engines=tuple(engines))


def bench_engine(engine: DiscoveredEngine, lengths: Sequence[int], *, decode_tokens: int = 64,
                 clock: Clock, nonce: Callable[[], str], kv_file: str | None = None,
                 kv_tokens: int = 4096) -> DiscoveredEngine:
    """Upgrade a healthy engine to a measured cost basis through the shared bench harness."""
    if not engine.healthy:
        raise ValueError(f"cannot bench unhealthy engine {engine.url}")
    if not engine.models:
        raise ValueError(f"{engine.url} advertises no models to bench")
    api = OpenAICompletions(engine.url, engine.models[0])
    points = bench(api, lengths, decode_tokens=decode_tokens, clock=clock, nonce=nonce)
    kv = None
    if kv_file:
        kv = kv_handoff(api, kv_tokens, kv_file, clock=clock, nonce=nonce)
    return replace(engine, cost=cost_from_bench(engine.url, points, kv))


def _fsync_dir(directory: Path) -> None:
    """The rename is durable only once its directory entry is; best effort, like parity's."""
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


class TopologyStore:
    """File-backed snapshot store: `load` for readers, `refresh` for the status command."""

    def __init__(self, path: Path):
        self.path = path

    def load(self) -> TopologySnapshot:
        """The snapshot, or a refusal that names the file: a snapshot a crash or a full disk left
        truncated (or one an older composer wrote in another shape) is never half-loaded."""
        try:
            return self._read()
        except FileNotFoundError:
            # Readers that start cold (status, render) show this line as is.
            raise FileNotFoundError(
                f"no topology snapshot at {self.path}: run `splice up` or `splice discover` first"
            ) from None
        except (ValueError, KeyError, TypeError, AttributeError) as error:
            raise ValueError(f"{self.path} is not a readable topology snapshot ({error}); "
                             "delete it and run `splice discover` again") from error

    def _read(self) -> TopologySnapshot:
        data = json.loads(self.path.read_text(encoding="utf-8"))
        host = data["host"]
        return TopologySnapshot(
            probed_at=data["probed_at"],
            host=HostInventory(
                hostname=host["hostname"], os=host["os"], os_release=host["os_release"],
                machine=host["machine"], cpu_model=host["cpu_model"], cpu_count=host["cpu_count"],
                ram_bytes=host["ram_bytes"],
                accelerators=tuple(
                    Accelerator(**{**a, "sources": tuple(a.get("sources", ()))})
                    for a in host["accelerators"]
                ),
                notes=tuple(host["notes"]), probed_at=host["probed_at"],
            ),
            engines=tuple(
                DiscoveredEngine(
                    url=e["url"], family=e["family"], models=tuple(e["models"]),
                    healthy=e["healthy"], latency_s=e["latency_s"], probed_at=e["probed_at"],
                    error=e.get("error"),
                    cost=EngineCost(
                        name=e["cost"]["name"],
                        prefill_s=tuple(e["cost"]["prefill_s"]),
                        decode_s=tuple(e["cost"]["decode_s"]),
                        basis=e["cost"]["basis"],
                        kv_export_Bps=e["cost"].get("kv_export_Bps"),
                        kv_import_Bps=e["cost"].get("kv_import_Bps"),
                    ) if e.get("cost") else None,
                    vocab=tuple(e["vocab"]) if e.get("vocab") else None,
                    capabilities=dict(e["capabilities"]) if isinstance(e.get("capabilities"), Mapping) else None,
                    model_aliases=dict(e["model_aliases"]) if isinstance(e.get("model_aliases"), Mapping) else None,
                )
                for e in data["engines"]
            ),
            links=tuple(
                LinkMeasurement(
                    **{k: (InterfaceInfo(**v) if k == "interface" and isinstance(v, Mapping) else v)
                       for k, v in link.items()}
                )
                for link in data["links"]
            ),
        )

    def save(self, snapshot: TopologySnapshot) -> Path:
        """Atomic, like parity's receipts: a unique scratch file per save, so concurrent writers
        (`splice status --refresh` beside `splice discover`) cannot corrupt one another; a power
        cut or a full disk leaves the last good snapshot in place, whole."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=self.path.parent, prefix=f".{self.path.name}.",
                                             suffix=".tmp", delete=False, encoding="utf-8") as out:
                temp = Path(out.name)  # the scratch must be known the moment the file exists
                out.write(json.dumps(snapshot.as_dict(), indent=2) + "\n")
                out.flush()
                os.fsync(out.fileno())
            os.replace(temp, self.path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)
        _fsync_dir(self.path.parent)
        return self.path


DEFAULT_STATE = Path.home() / ".local/state/splice/topology.json"
