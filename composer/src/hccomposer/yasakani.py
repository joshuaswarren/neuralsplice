"""YASAKANI (yasakani-dev/yasakani, Apache-2.0) discovery and capability probe.

YASAKANI is a single-GPU C++/CUDA inference engine for Qwen3.8-27B and
Qwen4-35B-A3B (plus Inkling-2 Mini and Gemma 4 31B experimentally), serving an
OpenAI-compatible API on 127.0.0.1:8765 plus an Anthropic-compatible surface.
It is registered here as a source-build engine only: upstream ships Windows
DLLs, but NeuralSplice treats the Apache-2.0 source tree (BUILDING.md —
Linux CUDA sm_70/86/89/120, experimental HIP gfx1100/gfx1200/gfx1151, Vulkan)
as the install path. Prebuilt binaries are never fetched or executed.

Its HTTP surface (python/yasakani/server.py):
  GET /health     -> {status, loaded, version, model, requests_total,
                      cached_tokens_total, draft_accept_rate,
                      max_context_tokens?, thinking_budget?, conv_cache?,
                      parallel?, slots_busy?, slots_idle?, queued?}
  GET /metrics    -> Prometheus text (request/speculation counters)
  GET /v1/models  -> {"object": "list", "data": [{id, object:"model",
                      owned_by:"local", vision, context_length?}]}
  /v1/diagnostics, /v1/chat/completions, /v1/messages (Anthropic), ...

The capabilities that overlap with an external compositor:

- RotG4 KV cache: the engine's only KV format — a 4-bit rotated-block layout
  (attention reads over RotG4 use BF16 on sm_80+, ephemeral FP8 scratch on
  sm_90+). Not exposed over HTTP; recorded as documented engine metadata.
- CUDA VMM dynamic KV: opt-in on-demand page mapping of RotG4 KV and sparse
  indices (`YSKN_Q4_DYNAMIC_KV=1`, `yskn_q4_kv_control`) which keeps CUDA
  Graph virtual addresses stable while physical pages come and go. Not
  exposed over HTTP either; recorded as a documented opt-in capability.
- Native speculation: a Q8 DFlash2 drafter (`q4_dflash2_q8.yskn`, tree-8)
  on Qwen4 packs and wide-copy specx passes elsewhere. `draft_accept_rate`
  in /health is the live telemetry for it — when it is present the engine's
  own speculation machinery is wired and NeuralSplice must not stack
  SpecFabric drafting on top (double-speculation).
- Prefix caching: `cached_tokens_total` / `conv_cache` in /health report the
  host-RAM prefix overlap cache; sessions should stay sticky on the endpoint.

NeuralSplice probes /health + /v1/models (+/metrics) and degrades cleanly
when an endpoint is keyed, older, or answers 404.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

GetJson = Callable[[str, float], Mapping[str, Any]]
GetText = Callable[[str, float], str]

PROBE_TIMEOUT_S = 2.0
DEFAULT_PORT = 8765

# Upstream-documented engine constants (python/DYNAMIC_KV.md, README,
# src/q35_atx_rotg4_*.cuh): not readable over HTTP, so they travel as
# static metadata rather than probed facts.
KV_FORMAT = "rotg4"
KV_FORMAT_BITS = 4
DYNAMIC_VMM_KV = "opt-in"  # YSKN_Q4_DYNAMIC_KV=1 enables CUDA VMM page mapping
API_SURFACE = ("openai", "anthropic")
BACKENDS = ("cuda", "hip", "vulkan")
SPEC_MECHANISMS = ("dflash2", "specx-wide-copy")

_METRIC_LINE_RE = re.compile(
    r"^(?P<name>[A-Za-z_:][A-Za-z0-9_:]*)(?:\{[^}]*\})?\s+(?P<val>[-+0-9.eE]+)\s*$"
)


def _default_get_json(url: str, timeout_s: float) -> Mapping[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read())
    if not isinstance(body, Mapping):
        raise ValueError(f"{url} returned non-object JSON")
    return body


def _default_get_text(url: str, timeout_s: float) -> str:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", "replace")


def _parse_prometheus_metrics(text: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _METRIC_LINE_RE.match(line)
        if match:
            try:
                out[match.group("name")] = float(match.group("val"))
            except ValueError:
                continue
    return out


def is_yasakani_health(health_reply: Mapping[str, Any]) -> bool:
    """True when /health carries YASAKANI's schema.

    `draft_accept_rate` is the fingerprint field — it is emitted on every
    build because the telemetry block is unconditional (server.py), while
    `status`/`loaded`/`requests_total`/`cached_tokens_total` pin the shape.
    """
    if not isinstance(health_reply, Mapping):
        return False
    if "yasakani" in str(health_reply.get("engine", "")).lower():
        return True
    if "yasakani" in str(health_reply.get("server", "")).lower():
        return True
    return (
        health_reply.get("status") in {"ok", "loading"}
        and isinstance(health_reply.get("loaded"), bool)
        and isinstance(health_reply.get("version"), str)
        and isinstance(health_reply.get("model"), str)
        and isinstance(health_reply.get("requests_total"), (int, float))
        and isinstance(health_reply.get("cached_tokens_total"), (int, float))
        and isinstance(health_reply.get("draft_accept_rate"), (int, float))
    )


# Entry keys only yasakani's model_json emits (server.py): extraction
# (pointer capabilities), steer (steer-spec list) and the loop_* looped-
# pass block. `context_length`/`vision`/`owned_by` are generic OpenAI
# shapes — several engines emit them, so they never fingerprint alone.
_MODEL_MARKERS = ("extraction", "steer", "loop_passes", "loop_omega",
                  "loop_think_only")


def is_yasakani_models_reply(models_reply: Mapping[str, Any]) -> bool:
    """True when /v1/models entries carry a YASAKANI-only marker.

    owned_by is "local" upstream and vision/context_length are generic —
    the entry must also carry an engine-specific marker (extraction,
    steer, loop_*) for this to fingerprint. A bare yasakani models reply
    is not identifiable here; /health is the primary fingerprint and is
    emitted unconditionally by the engine.
    """
    if "yasakani" in str(models_reply.get("served_by", "")).lower():
        return True
    data = models_reply.get("data")
    if not isinstance(data, list) or not data:
        return False
    return any(
        isinstance(entry, Mapping)
        and entry.get("object") == "model"
        and isinstance(entry.get("vision"), bool)
        and any(marker in entry for marker in _MODEL_MARKERS)
        for entry in data
    )


@dataclass(frozen=True)
class YasakaniCapabilities:
    """Probed capabilities of a YASAKANI endpoint.

    Probed fields come from /health, /v1/models and /metrics. `kv_format`,
    `kv_format_bits`, `dynamic_vmm_kv`, `api_surface`, `backends` and
    `spec_mechanisms` are upstream-documented engine constants (see module
    docstring); they are metadata, not live measurements.

    `probed` separates evidence from documentation: it is True only when
    a live fingerprint identified the endpoint (a matching /health or
    /v1/models reply, or yasakani_* metric names). Everything downstream —
    especially speculation delegation — keys on observed activation, not
    on documented support.
    """

    probed: bool = False
    version: str | None = None
    model_id: str | None = None
    loaded: bool = False
    max_context_tokens: int | None = None
    thinking_budget: int | None = None
    draft_accept_rate: float | None = None
    cached_tokens_total: int | None = None
    requests_total: int | None = None
    conv_cache: bool = False
    parallel: int | None = None
    vision: bool | None = None
    # --- documented engine metadata (not HTTP-probed) ---
    kv_format: str = KV_FORMAT
    kv_format_bits: int = KV_FORMAT_BITS
    dynamic_vmm_kv: str = DYNAMIC_VMM_KV
    api_surface: tuple[str, ...] = API_SURFACE
    backends: tuple[str, ...] = BACKENDS
    spec_mechanisms: tuple[str, ...] = SPEC_MECHANISMS
    source_only: bool = True  # Apache-2.0 source builds only; no prebuilt DLLs

    @property
    def native_speculation(self) -> bool | None:
        """Whether this instance's own DFlash2/specx speculation is wired.

        `spec_mechanisms` documents that the engine *supports* native
        speculation; activation is only observable by identifying a live
        endpoint. True when the endpoint was identified by a fingerprint
        probe — yasakani builds wire the machinery unconditionally, even
        when draft_accept_rate legitimately reads null (zero drafts
        proposed). None when unprobed: support is documented, activation
        is unknown.
        """
        return True if self.probed else None

    def as_dict(self) -> dict[str, Any]:
        return {
            "probed": self.probed,
            "version": self.version,
            "model_id": self.model_id,
            "loaded": self.loaded,
            "max_context_tokens": self.max_context_tokens,
            "thinking_budget": self.thinking_budget,
            "draft_accept_rate": self.draft_accept_rate,
            "cached_tokens_total": self.cached_tokens_total,
            "requests_total": self.requests_total,
            "conv_cache": self.conv_cache,
            "parallel": self.parallel,
            "vision": self.vision,
            "kv_format": self.kv_format,
            "kv_format_bits": self.kv_format_bits,
            "dynamic_vmm_kv": self.dynamic_vmm_kv,
            "api_surface": list(self.api_surface),
            "backends": list(self.backends),
            "spec_mechanisms": list(self.spec_mechanisms),
            "source_only": self.source_only,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> YasakaniCapabilities:
        def _opt_str(key: str) -> str | None:
            v = data.get(key)
            return str(v) if v is not None else None

        def _opt_num(key: str):
            v = data.get(key)
            return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None

        def _str_list(key: str, default: tuple[str, ...]) -> tuple[str, ...]:
            raw = data.get(key)
            if not raw:
                return default
            if not isinstance(raw, (list, tuple)):
                # A string would iterate to one mechanism per character and
                # a Mapping to its keys; refuse the corrupted field instead.
                raise ValueError(
                    f"{key} must be a JSON array in a serialized capabilities block, got {raw!r}"
                )
            return tuple(str(s) for s in raw)

        kv_format_bits = data.get("kv_format_bits", KV_FORMAT_BITS)
        if not isinstance(kv_format_bits, int) or isinstance(kv_format_bits, bool):
            raise ValueError(
                f"kv_format_bits must be an int in a serialized capabilities block, got {kv_format_bits!r}"
            )

        return cls(
            probed=bool(data.get("probed", False)),
            version=_opt_str("version"),
            model_id=_opt_str("model_id"),
            loaded=bool(data.get("loaded", False)),
            max_context_tokens=_opt_num("max_context_tokens"),
            thinking_budget=_opt_num("thinking_budget"),
            draft_accept_rate=_opt_num("draft_accept_rate"),
            cached_tokens_total=_opt_num("cached_tokens_total"),
            requests_total=_opt_num("requests_total"),
            conv_cache=bool(data.get("conv_cache", False)),
            parallel=_opt_num("parallel"),
            vision=(
                bool(data["vision"]) if isinstance(data.get("vision"), bool) else None
            ),
            kv_format=str(data.get("kv_format", KV_FORMAT)),
            kv_format_bits=kv_format_bits,
            dynamic_vmm_kv=str(data.get("dynamic_vmm_kv", DYNAMIC_VMM_KV)),
            api_surface=_str_list("api_surface", API_SURFACE),
            backends=_str_list("backends", BACKENDS),
            spec_mechanisms=_str_list("spec_mechanisms", SPEC_MECHANISMS),
            source_only=bool(data.get("source_only", True)),
        )


@dataclass(frozen=True)
class YasakaniDelegationPolicy:
    """Zero-conflict decisions for a discovered YASAKANI endpoint.

    `delegate_speculation` is enforced by Router._executor_gap; the other
    fields are advisory output for status consumers."""

    delegate_speculation: bool
    preserve_prefix_cache: bool
    respect_dynamic_kv: bool
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "delegate_speculation": self.delegate_speculation,
            "preserve_prefix_cache": self.preserve_prefix_cache,
            "respect_dynamic_kv": self.respect_dynamic_kv,
            "reasons": list(self.reasons),
        }


def delegation_policy(caps: YasakaniCapabilities) -> YasakaniDelegationPolicy:
    """Derive zero-conflict delegation rules from YASAKANI capabilities.

    - Never layer external SpecFabric drafting when the engine's own DFlash2 /
      specx speculation is wired (draft_accept_rate telemetry is present).
    - Keep sessions sticky when the prefix/conversation cache is live.
    - Advisory: context growth on a RotG4 engine goes through the opt-in CUDA
      VMM mapping (YSKN_Q4_DYNAMIC_KV), not external KV management.
    """
    reasons: list[str] = []
    delegate_spec = caps.native_speculation is True
    if delegate_spec:
        rate = (
            f"accept_rate={caps.draft_accept_rate:.3f}"
            if isinstance(caps.draft_accept_rate, (int, float))
            else "accept telemetry idle"
        )
        mechs = "/".join(caps.spec_mechanisms) if caps.spec_mechanisms else "native"
        reasons.append(
            f"yasakani native speculation active ({mechs}, {rate}); delegating to prevent double-speculation"
        )
    else:
        reasons.append(
            "yasakani endpoint unprobed; native speculation support is documented but activation is unobserved — not delegating"
        )
    preserve_prefix = caps.conv_cache or (
        isinstance(caps.cached_tokens_total, (int, float))
        and caps.cached_tokens_total > 0
    )
    if preserve_prefix:
        reasons.append(
            "yasakani prefix/conversation cache active; preserving session stickiness without competing slot eviction"
        )
    # dynamic_vmm_kv is a documented opt-in, never a probed state — keep it
    # advisory so consumers see the knob without pretending we observed it.
    respect_kv = True
    reasons.append(
        "yasakani RotG4 KV with opt-in CUDA VMM paging (YSKN_Q4_DYNAMIC_KV); deferring KV/context management to the engine"
    )
    return YasakaniDelegationPolicy(
        delegate_speculation=delegate_spec,
        preserve_prefix_cache=preserve_prefix,
        respect_dynamic_kv=respect_kv,
        reasons=tuple(reasons),
    )


def delegation_from_mapping(
    capabilities: Mapping[str, Any] | None,
) -> YasakaniDelegationPolicy | None:
    """Resolve delegation policy from a serialized capabilities dict."""
    if not isinstance(capabilities, Mapping):
        return None
    raw_deleg = capabilities.get("delegation")
    if isinstance(raw_deleg, Mapping):
        reasons = raw_deleg.get("reasons") or ()
        return YasakaniDelegationPolicy(
            delegate_speculation=bool(raw_deleg.get("delegate_speculation", False)),
            preserve_prefix_cache=bool(raw_deleg.get("preserve_prefix_cache", False)),
            respect_dynamic_kv=bool(raw_deleg.get("respect_dynamic_kv", False)),
            reasons=tuple(str(r) for r in reasons),
        )
    return delegation_policy(YasakaniCapabilities.from_dict(capabilities))


def probe_capabilities(
    base_url: str,
    *,
    get_json: GetJson = _default_get_json,
    get_text: GetText = _default_get_text,
    timeout_s: float = PROBE_TIMEOUT_S,
) -> YasakaniCapabilities:
    """Probe YASAKANI's /health, /v1/models and /metrics.

    Every probe is optional and fails open: a keyed /health, an older binary
    or a 404 never raises out of discovery. Fields the engine does not
    publish (RotG4 layout, the VMM opt-in) stay at their documented values.
    """
    root = base_url.rstrip("/").removesuffix("/v1")

    health: Mapping[str, Any] = {}
    models: Mapping[str, Any] = {}
    metrics: dict[str, float] = {}

    for path in ("/health", "/v1/models"):
        try:
            body = get_json(f"{root}{path}", timeout_s)
        except (OSError, ValueError, urllib.error.URLError):
            continue
        if path == "/health":
            health = body
        else:
            models = body
    try:
        metrics = _parse_prometheus_metrics(get_text(f"{root}/metrics", timeout_s))
    except (OSError, ValueError, urllib.error.URLError):
        pass

    def _num(mapping: Mapping[str, Any], key: str):
        v = mapping.get(key)
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None

    entry: Mapping[str, Any] = {}
    data = models.get("data")
    if isinstance(data, list) and data and isinstance(data[0], Mapping):
        entry = data[0]

    draft_accept = _num(health, "draft_accept_rate")
    if draft_accept is None:
        # metrics fallback: yasakani_draft_accept_rate or *_ratio gauges
        draft_accept = metrics.get("yasakani_draft_accept_rate")

    # identified only when a live fingerprint matched: the health schema,
    # a yasakani-only models marker, or the engine's own metric prefix
    identified = (
        is_yasakani_health(health)
        or is_yasakani_models_reply(models)
        or any(name.startswith("yasakani_") for name in metrics)
    )

    return YasakaniCapabilities(
        probed=identified,
        version=(
            str(health["version"]) if isinstance(health.get("version"), str) else None
        ),
        model_id=(
            str(health["model"])
            if isinstance(health.get("model"), str)
            else (str(entry["id"]) if isinstance(entry.get("id"), str) else None)
        ),
        loaded=bool(health.get("loaded", False)),
        max_context_tokens=(
            _num(health, "max_context_tokens") or _num(entry, "context_length")
        ),
        thinking_budget=_num(health, "thinking_budget"),
        draft_accept_rate=draft_accept,
        cached_tokens_total=_num(health, "cached_tokens_total"),
        requests_total=_num(health, "requests_total"),
        conv_cache=isinstance(health.get("conv_cache"), Mapping),
        parallel=_num(health, "parallel"),
        vision=entry.get("vision") if isinstance(entry.get("vision"), bool) else None,
    )
