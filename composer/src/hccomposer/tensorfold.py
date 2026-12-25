"""TensorFold v1.4.7+ capability probing and zero-conflict delegation.

TensorFold (ashhart/TensorFold, Apache-2.0) is a single-binary Zig engine
covering Apple Metal, NVIDIA CUDA, AMD ROCm/HIP, and Vulkan. Modern releases
(v1.4.7+) expose native subsystems that overlap with an external compositor:

- `--myelin` / `--myelin-day0`: live self-evolving kernel synthesis & Day-0
  universal block graph runtime (`/v1/myelin/status`).
- `LBF11`: GPU load-time lossless BF16 weight packing.
- Native speculation: built-in MTP / DFlash2 drafters arbitrated per turn by
  `spec_arbiter` (`/health`, `/v1/status`, `/metrics`).
- Prefix caching & `auto_serve_tuner`: resident prefix-index arena reuse and
  roofline-driven autotuning (`/v1/status`, `/metrics`).

NeuralSplice probes these live endpoints (degrading cleanly when an endpoint is
keyed, older, or returns 404). Today the router acts on one of the derived
rules: `delegate_speculation` gates external SpecFabric layering on endpoints
with active native speculation, so NeuralSplice never double-speculates.
`preserve_prefix_cache` and `respect_auto_tuner` are computed for consumers
(`/v1/splice/status`, the route file) and are advisory — no serving behavior
reads them yet.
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

_METRIC_LINE_RE = re.compile(
    r"^(?P<name>tensorfold:[A-Za-z0-9_:]+)(?:\{[^}]*\})?\s+(?P<val>[-+0-9.eE]+)\s*$"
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
        if not match:
            continue
        try:
            out[match.group("name")] = float(match.group("val"))
        except ValueError:
            continue
    return out


def is_tensorfold_models_reply(models_reply: Mapping[str, Any]) -> bool:
    """True when /v1/models stamps TensorFold ownership."""
    if "tensorfold" in str(models_reply.get("served_by", "")).lower():
        return True
    data = models_reply.get("data")
    if isinstance(data, list):
        return any(
            isinstance(entry, Mapping)
            and "tensorfold" in str(entry.get("owned_by", "")).lower()
            for entry in data
        )
    return False


def is_tensorfold_health(health_reply: Mapping[str, Any]) -> bool:
    """True when /health carries TensorFold's native schema."""
    if not isinstance(health_reply, Mapping):
        return False
    if "tensorfold" in str(health_reply.get("engine", "")).lower():
        return True
    if "tensorfold" in str(health_reply.get("server", "")).lower():
        return True
    # Open TensorFold /health combines status + format/backend + exact/live/warming.
    has_backend = isinstance(health_reply.get("backend"), str)
    has_tf_marker = (
        "warming" in health_reply
        or "exact" in health_reply
        or "myelin" in health_reply
        or isinstance(health_reply.get("live"), Mapping)
        or str(health_reply.get("format", "")).upper() in {"TFQ", "LBF11"}
    )
    return bool(has_backend and has_tf_marker)


def is_tensorfold_myelin_reply(myelin_reply: Mapping[str, Any]) -> bool:
    """True when /v1/myelin/status returns TensorFold's Myelin payload."""
    if not isinstance(myelin_reply, Mapping):
        return False
    if isinstance(myelin_reply.get("enabled"), bool) and isinstance(
        myelin_reply.get("mode"), str
    ):
        return True
    msg = str(myelin_reply.get("message", "")).lower()
    return "tensorfold" in msg and "myelin" in msg


@dataclass(frozen=True)
class TensorFoldCapabilities:
    """Live probed capabilities of a TensorFold v1.4.7+ endpoint."""

    version: str | None = None
    backend: str | None = None
    device: str | None = None
    format: str | None = None
    exact: bool = False
    myelin: bool = False
    myelin_day0: bool = False
    myelin_mode: str | None = None
    lbf11: bool = False
    native_speculation: bool = False
    spec_mechanisms: tuple[str, ...] = ()
    prefix_caching: bool = False
    auto_serve_tuner: bool = False
    max_batch_size: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "backend": self.backend,
            "device": self.device,
            "format": self.format,
            "exact": self.exact,
            "myelin": self.myelin,
            "myelin_day0": self.myelin_day0,
            "myelin_mode": self.myelin_mode,
            "lbf11": self.lbf11,
            "native_speculation": self.native_speculation,
            "spec_mechanisms": list(self.spec_mechanisms),
            "prefix_caching": self.prefix_caching,
            "auto_serve_tuner": self.auto_serve_tuner,
            "max_batch_size": self.max_batch_size,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TensorFoldCapabilities:
        mechs = data.get("spec_mechanisms")
        if not mechs:
            mechs = ()
        elif not isinstance(mechs, (list, tuple)):
            # A string would iterate to ("m", "t", "p") and read as three
            # live speculation mechanisms -> false delegation.
            raise ValueError(
                f"spec_mechanisms must be a JSON array in a serialized capabilities block, got {mechs!r}"
            )
        max_bs = data.get("max_batch_size")
        return cls(
            version=str(data["version"]) if data.get("version") is not None else None,
            backend=str(data["backend"]) if data.get("backend") is not None else None,
            device=str(data["device"]) if data.get("device") is not None else None,
            format=str(data["format"]) if data.get("format") is not None else None,
            exact=bool(data.get("exact", False)),
            myelin=bool(data.get("myelin", False)),
            myelin_day0=bool(data.get("myelin_day0", False)),
            myelin_mode=(
                str(data["myelin_mode"])
                if data.get("myelin_mode") is not None
                else None
            ),
            lbf11=bool(data.get("lbf11", False)),
            native_speculation=bool(data.get("native_speculation", False)),
            spec_mechanisms=tuple(str(m) for m in mechs),
            prefix_caching=bool(data.get("prefix_caching", False)),
            auto_serve_tuner=bool(data.get("auto_serve_tuner", False)),
            max_batch_size=int(max_bs) if isinstance(max_bs, int) and not isinstance(max_bs, bool) else None,
        )


@dataclass(frozen=True)
class TensorFoldDelegationPolicy:
    """Zero-conflict decisions for a discovered TensorFold endpoint.

    The router currently enforces `delegate_speculation` (Router._executor_gap);
    the other two fields are advisory output for status consumers, not yet
    wired into serving behavior."""

    delegate_speculation: bool
    preserve_prefix_cache: bool
    respect_auto_tuner: bool
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "delegate_speculation": self.delegate_speculation,
            "preserve_prefix_cache": self.preserve_prefix_cache,
            "respect_auto_tuner": self.respect_auto_tuner,
            "reasons": list(self.reasons),
        }


def delegation_policy(caps: TensorFoldCapabilities) -> TensorFoldDelegationPolicy:
    """Derive zero-conflict delegation rules from TensorFold capabilities.

    - Never layer external SpecFabric drafting when TensorFold runs native
      MTP, DFlash2, or spec_arbiter.
    - Preserve session stickiness without competing KV evictions when
      TensorFold's prefix cache is active.
    - Avoid external batch/kernel overrides when --myelin, --myelin-day0, or
      auto_serve_tuner manages the runtime.
    """
    reasons: list[str] = []
    delegate_spec = caps.native_speculation or bool(caps.spec_mechanisms)
    if delegate_spec:
        mechs = "/".join(caps.spec_mechanisms) if caps.spec_mechanisms else "native"
        reasons.append(
            f"tensorfold native speculation active ({mechs}); delegating to prevent double-speculation"
        )
    preserve_prefix = caps.prefix_caching
    if preserve_prefix:
        reasons.append(
            "tensorfold prefix cache active; preserving session stickiness without competing slot eviction"
        )
    respect_tuner = caps.auto_serve_tuner or caps.myelin or caps.myelin_day0
    if respect_tuner:
        active = [
            name
            for name, on in (
                ("myelin", caps.myelin),
                ("myelin-day0", caps.myelin_day0),
                ("auto_serve_tuner", caps.auto_serve_tuner),
            )
            if on
        ]
        reasons.append(
            f"tensorfold self-tuning active ({', '.join(active)}); deferring kernel/batch knobs to engine"
        )
    return TensorFoldDelegationPolicy(
        delegate_speculation=delegate_spec,
        preserve_prefix_cache=preserve_prefix,
        respect_auto_tuner=respect_tuner,
        reasons=tuple(reasons),
    )


def delegation_from_mapping(
    capabilities: Mapping[str, Any] | None,
) -> TensorFoldDelegationPolicy | None:
    """Resolve delegation policy from a serialized capabilities dict."""
    if not isinstance(capabilities, Mapping):
        return None
    raw_deleg = capabilities.get("delegation")
    if isinstance(raw_deleg, Mapping):
        reasons = raw_deleg.get("reasons") or ()
        return TensorFoldDelegationPolicy(
            delegate_speculation=bool(raw_deleg.get("delegate_speculation", False)),
            preserve_prefix_cache=bool(raw_deleg.get("preserve_prefix_cache", False)),
            respect_auto_tuner=bool(raw_deleg.get("respect_auto_tuner", False)),
            reasons=tuple(str(r) for r in reasons),
        )
    return delegation_policy(TensorFoldCapabilities.from_dict(capabilities))


def probe_capabilities(
    base_url: str,
    *,
    get_json: GetJson = _default_get_json,
    get_text: GetText = _default_get_text,
    timeout_s: float = PROBE_TIMEOUT_S,
) -> TensorFoldCapabilities:
    """Probe TensorFold's /health, /v1/status, /v1/myelin/status, and /metrics.

    Every probe is optional and fails open: a keyed /health, older binary, or
    404 on /v1/status or /v1/myelin/status never raises out of discovery.
    """
    root = base_url.rstrip("/").removesuffix("/v1")

    health: Mapping[str, Any] = {}
    status: Mapping[str, Any] = {}
    myelin_resp: Mapping[str, Any] = {}
    metrics: dict[str, float] = {}

    for path, target in (
        ("/health", "health"),
        ("/v1/status", "status"),
        ("/v1/myelin/status", "myelin"),
    ):
        try:
            body = get_json(f"{root}{path}", timeout_s)
        except (OSError, ValueError, urllib.error.URLError):
            continue
        if target == "health":
            health = body
        elif target == "status":
            status = body
        else:
            myelin_resp = body

    try:
        metrics = _parse_prometheus_metrics(get_text(f"{root}/metrics", timeout_s))
    except (OSError, ValueError, urllib.error.URLError):
        metrics = {}

    version = _opt_str(health.get("version") or status.get("version"))
    backend = _opt_str(health.get("backend") or status.get("backend"))
    device = _opt_str(health.get("device") or status.get("device"))
    fmt = _opt_str(health.get("format") or status.get("format"))
    exact = bool(health.get("exact") or status.get("exact"))

    max_bs = health.get("max_batch_size")
    if max_bs is None and "tensorfold:lanes" in metrics:
        max_bs = int(metrics["tensorfold:lanes"])
    max_batch_size = (
        int(max_bs)
        if isinstance(max_bs, (int, float)) and not isinstance(max_bs, bool) and max_bs > 0
        else None
    )

    myelin_mode = _opt_str(myelin_resp.get("mode"))
    myelin_enabled = bool(
        myelin_resp.get("enabled") is True
        or health.get("myelin") is True
        or status.get("myelin") is True
    )
    myelin_day0 = bool(
        myelin_resp.get("day0") is True
        or health.get("myelin_day0") is True
        or status.get("myelin_day0") is True
        or (myelin_mode is not None and "day0" in myelin_mode.lower())
    )

    lbf11 = bool(
        (fmt is not None and "lbf11" in fmt.lower())
        or health.get("lbf11") is True
        or status.get("lbf11") is True
        or "lbf11" in str(status.get("weights", "")).lower()
    )

    mechs: list[str] = []
    if _has_mechanism(health, status, metrics, "mtp", ("tensorfold:mtp_drafted_total", "tensorfold:mtp_accepted_total")):
        mechs.append("mtp")
    if _has_mechanism(health, status, metrics, "dflash2", ("tensorfold:dflash2_drafted_total", "tensorfold:dflash2_accepted_total")):
        mechs.append("dflash2")
    if _has_mechanism(health, status, metrics, "dfly", ("tensorfold:dfly_drafted_total", "tensorfold:dfly_accepted_total")):
        mechs.append("dfly")
    if _has_mechanism(health, status, metrics, "spec_arbiter", ("tensorfold:spec_arbiter_rounds_total",)):
        mechs.append("spec_arbiter")

    drafter_field = health.get("drafter") or status.get("drafter")
    if isinstance(drafter_field, str) and drafter_field.strip():
        low = drafter_field.strip().lower()
        if low not in {"none", "off", "disabled"}:
            if "dflash2" in low and "dflash2" not in mechs:
                mechs.append("dflash2")
            elif "mtp" in low and "mtp" not in mechs:
                mechs.append("mtp")
            elif low not in mechs:
                mechs.append(low)

    draft_sources = health.get("draft_sources") or status.get("draft_sources")
    if isinstance(draft_sources, list):
        for src in draft_sources:
            s = str(src).strip().lower()
            if s and s not in {"none", "off"} and s not in mechs:
                mechs.append(s)

    native_spec = bool(mechs) or bool(
        health.get("native_speculation") or status.get("native_speculation")
    )

    prefix_caching = bool(
        health.get("prefix_cache")
        or status.get("prefix_cache")
        or isinstance(status.get("tier_residency"), Mapping)
        or "tensorfold:prefix_cache_queries_total" in metrics
        or "tensorfold:prefix_cache_hits_total" in metrics
    )

    auto_serve_tuner = bool(
        health.get("auto_serve_tuner")
        or status.get("auto_serve_tuner")
        or isinstance(health.get("autotune"), Mapping)
        or isinstance(status.get("autotune"), Mapping)
        or isinstance(status.get("roofline"), Mapping)
        or status.get("autotune") is True
    )

    return TensorFoldCapabilities(
        version=version,
        backend=backend,
        device=device,
        format=fmt,
        exact=exact,
        myelin=myelin_enabled,
        myelin_day0=myelin_day0,
        myelin_mode=myelin_mode,
        lbf11=lbf11,
        native_speculation=native_spec,
        spec_mechanisms=tuple(mechs),
        prefix_caching=prefix_caching,
        auto_serve_tuner=auto_serve_tuner,
        max_batch_size=max_batch_size,
    )


def _opt_str(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _has_mechanism(
    health: Mapping[str, Any],
    status: Mapping[str, Any],
    metrics: Mapping[str, float],
    key: str,
    metric_keys: tuple[str, ...],
) -> bool:
    for container in (health, status):
        val = container.get(key)
        if val is True or (isinstance(val, Mapping) and val.get("enabled", True)):
            return True
    return any(mk in metrics for mk in metric_keys)
