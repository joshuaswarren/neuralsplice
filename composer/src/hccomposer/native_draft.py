"""Native-draft probing for engines advertising in-process speculation.

Covers the mlx-serve family (omarchy-mlx, mlx-serve) and KyaniteLabs
SandRunes (native MTP, DFlash2, DSpark, loop-draft), so layering
NeuralSplice's own drafter on top of them never double-speculates. A
server advertises that it drafts with the generic markers the
TensorFold/YASAKANI probes already read: `native_speculation`,
`spec_mechanisms`, `drafter`, `draft_sources` on /health, or a
`capabilities` mapping on a /v1/models entry carrying `dflash2`,
`native_speculation`, `spec_mechanisms`, or `draft_sources`. A server
that advertises nothing — stock mlx-omarchy-serve /health carries only
status/model/queue/tps, and SandRunes without speculation omits the
fields — is NOT assumed to draft: the probe returns empty capabilities,
nothing delegates, and `splice up` keeps its own drafter discovery.
Double speculation stays impossible by default; delegation fires only on
an explicit advertisement.
"""

from __future__ import annotations

import urllib.error
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

GetJson = Callable[[str, float], Mapping[str, Any]]

PROBE_TIMEOUT_S = 2.0

# Families whose in-process speculation these probes decide. TensorFold and
# YASAKANI keep their own richer modules; this one covers the mlx-serve line
# and SandRunes (PR #395+ native OECP/L0 /health + /v1/models advertisements).
NATIVE_DRAFT_FAMILIES = ("omarchy-mlx", "mlx-serve", "sandrune")

_NONE_DRAFTER = {"none", "off", "disabled", ""}


@dataclass(frozen=True)
class NativeDraftCapabilities:
    """What one engine endpoint advertised about its in-process drafting."""

    family: str
    native_speculation: bool = False
    spec_mechanisms: tuple[str, ...] = ()
    draft_sources: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        doc = asdict(self)
        doc["spec_mechanisms"] = list(self.spec_mechanisms)
        doc["draft_sources"] = list(self.draft_sources)
        return doc

    @classmethod
    def from_dict(cls, family: str, data: Mapping[str, Any]) -> NativeDraftCapabilities:
        mechanisms = data.get("spec_mechanisms")
        sources = data.get("draft_sources")
        return cls(
            family=family,
            native_speculation=bool(data.get("native_speculation", False)),
            spec_mechanisms=tuple(str(m) for m in mechanisms) if isinstance(mechanisms, (list, tuple)) else (),
            draft_sources=tuple(str(s) for s in sources) if isinstance(sources, (list, tuple)) else (),
        )


@dataclass(frozen=True)
class NativeDraftPolicy:
    """Zero-conflict decision for one engine endpoint."""

    delegate_speculation: bool
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {"delegate_speculation": self.delegate_speculation, "reasons": list(self.reasons)}


def _mechanisms_from_drafter(drafter: Any) -> tuple[str, ...]:
    if not isinstance(drafter, str) or drafter.strip().lower() in _NONE_DRAFTER:
        return ()
    low = drafter.strip().lower()
    for method in ("dflash2", "dspark", "eagle3", "loop_draft", "mtp"):
        if method in low:
            return (method,)
    return (low,)


def probe_capabilities(
    base_url: str,
    *,
    family: str,
    get_json: GetJson,
    timeout_s: float = PROBE_TIMEOUT_S,
    models_reply: Mapping[str, Any] | None = None,
) -> NativeDraftCapabilities:
    """Read one endpoint's native-draft advertisement, or answer empty.

    Every probe is optional and fails open: a 404 /health or a plain
    OpenAI-shaped reply never raises out of discovery — and never claims a
    capability the server did not state.
    """
    root = base_url.rstrip("/").removesuffix("/v1")
    health: Mapping[str, Any] = {}
    try:
        reply_health = get_json(f"{root}/health", timeout_s)
    except (OSError, ValueError, urllib.error.URLError):
        reply_health = None
    if isinstance(reply_health, Mapping):
        health = reply_health

    mechanisms: list[str] = []
    raw_mechs = health.get("spec_mechanisms")
    if isinstance(raw_mechs, (list, tuple)):
        mechanisms.extend(str(m) for m in raw_mechs)
    mechanisms.extend(_mechanisms_from_drafter(health.get("drafter")))
    sources: list[str] = []
    raw_sources = health.get("draft_sources")
    if isinstance(raw_sources, (list, tuple)):
        sources.extend(str(s) for s in raw_sources)

    native_spec = bool(health.get("native_speculation", False))
    # /v1/models entries may carry the advertisement instead (discovery
    # already fetched the reply; reuse it rather than re-probing).
    if isinstance(models_reply, Mapping):
        for entry in models_reply.get("data", ()) or ():
            if not isinstance(entry, Mapping):
                continue
            entry_caps = entry.get("capabilities")
            if isinstance(entry_caps, Mapping):
                if entry_caps.get("native_speculation"):
                    native_spec = True
                if entry_caps.get("dflash2") and "dflash2" not in mechanisms:
                    mechanisms.append("dflash2")
                entry_mechs = entry_caps.get("spec_mechanisms")
                if isinstance(entry_mechs, (list, tuple)):
                    mechanisms.extend(str(m) for m in entry_mechs if str(m) not in mechanisms)
                entry_sources = entry_caps.get("draft_sources")
                if isinstance(entry_sources, (list, tuple)):
                    sources.extend(str(s) for s in entry_sources if str(s) not in sources)

    return NativeDraftCapabilities(
        family=family,
        native_speculation=native_spec,
        spec_mechanisms=tuple(dict.fromkeys(mechanisms)),
        draft_sources=tuple(dict.fromkeys(sources)),
    )


def delegation_policy(caps: NativeDraftCapabilities) -> NativeDraftPolicy:
    """Never layer an external drafter on an engine that advertises its own."""
    delegate = caps.native_speculation or bool(caps.spec_mechanisms)
    reasons: list[str] = []
    if delegate:
        mechs = "/".join(caps.spec_mechanisms) if caps.spec_mechanisms else "native"
        reasons.append(f"{caps.family} native speculation active ({mechs}); delegating to prevent double-speculation")
    return NativeDraftPolicy(delegate_speculation=delegate, reasons=tuple(reasons))


def delegation_from_mapping(capabilities: Mapping[str, Any] | None, family: str = "") -> NativeDraftPolicy | None:
    """Resolve the policy from a serialized capabilities dict (route.json shape)."""
    if not isinstance(capabilities, Mapping):
        return None
    family = family or str(capabilities.get("family", ""))
    if NATIVE_DRAFT_FAMILIES and family and family not in NATIVE_DRAFT_FAMILIES:
        return None
    raw_deleg = capabilities.get("delegation")
    if isinstance(raw_deleg, Mapping):
        return NativeDraftPolicy(
            delegate_speculation=bool(raw_deleg.get("delegate_speculation", False)),
            reasons=tuple(str(r) for r in raw_deleg.get("reasons") or ()),
        )
    return delegation_policy(NativeDraftCapabilities.from_dict(family, capabilities))
