"""First-class multi-node Fleet Mesh routing for NeuralSplice.

Connects a primary Apple Silicon host (e.g. M5 Max) to peer hosts and eGPUs
(e.g. 14-inch M2 Max + AMD RX 9070 eGPU over a direct Thunderbolt 4 link with
10GbE LAN fallback) behind one OpenAI-compatible front door:

- Multi-path interconnect model per peer (loopback, Thunderbolt 4, 10GbE, LAN,
  Tailnet) with measured/asymmetric bandwidth tracking (`min(up_Bps, down_Bps)`)
  and automatic pre-first-byte link failover (TB4 -> 10GbE) plus graceful local
  fallback when the peer or TB4 cable is unplugged/offline.
- Latency/bandwidth-aware peer health probing (OpenAI `/v1/models`, `/health`,
  and SandRunes/OECP-1.0 L0 `/.well-known/oecp` / `/v1/oecp/capabilities`) with
  independent link-level and endpoint-level exponential-backoff circuit breakers.
- Bounded-LRU prompt prefix-affinity routing so multi-turn conversations stay
  on their warm KV cache without starving concurrent chats.
- Concurrent chat spillover and `X-Darkhorse-Priority` steering from the
  primary M5 Max onto M2 Max unified memory and/or RX 9070 eGPU before hitting
  local KV/concurrency cliffs, plus peer-only oversized model routing.
- Speculative drafter offloading to peer accelerators (RX 9070 eGPU or M2 Max)
  gated by OECP-1.0 vocab-fingerprint equality, anti-double-speculation native
  draft delegation, link RTT/bandwidth bounds, and `hccomposer.planner`
  SpecFabric break-even math — falling back cleanly to target-only when offline.

Honesty contract (AGENTS.md): proxy/spillover routing is never advertised as
speculative acceleration (`spec_decode_active: false`, `mode: "fleet-mesh"`).
"""

from __future__ import annotations

import hashlib
import http.client
import json
import math
import os
import platform
import socket
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import closing, suppress
from dataclasses import asdict, dataclass, field
from http.server import ThreadingHTTPServer
from itertools import chain
from pathlib import Path
from typing import Any, Literal

from hccomposer import augur, chat_stream
from hccomposer.egpu_health import DeviceHealth, thermal_rejection
from hccomposer.http_limits import LimitedHandler, LimitedServer
from hccomposer.linkprobe import LinkMeasurement
from hccomposer.planner import (
    EngineCost,
    LinkCost,
    Request,
    SpecFabric,
    specfabric_break_even_acceptance,
)
from hccomposer.router_pool import SlotAdmission

SCHEMA = "neuralsplice.fleet_mesh.v1"
OECP_VERSION = "1.0"
AUTO_MODELS = frozenset({"splice", "composer", "auto", "splice/auto"})
_HEADER_TRUE = frozenset({"1", "true", "yes", "on"})
_HEADER_FALSE = frozenset({"0", "false", "no", "off"})
_DISABLED_ENV = frozenset({"0", "false", "off", "no", "disabled", "none"})


def _header_value(headers: Mapping[str, str] | None, name: str) -> str | None:
    if not headers:
        return None
    target = name.lower()
    for k, v in headers.items():
        if k.lower() == target:
            val = str(v).strip().lower()
            return val or None
    return None


def _header_flag(headers: Mapping[str, str] | None, name: str) -> bool | None:
    val = _header_value(headers, name)
    if val is None:
        return None
    if val in _HEADER_TRUE:
        return True
    if val in _HEADER_FALSE:
        return False
    return None


def _emit_npu_event(event: str, **fields: Any) -> None:
    """Emit one secret-free compact JSON telemetry line to stderr."""
    payload: dict[str, Any] = {"event": str(event)}
    for k, v in fields.items():
        if v is None or isinstance(v, (bool, int, str)):
            payload[str(k)] = v
        elif isinstance(v, float) and math.isfinite(v):
            payload[str(k)] = round(v, 4)
    try:
        if sys.stderr is not None:
            sys.stderr.write(json.dumps(payload, separators=(",", ":")) + "\n")
    except (OSError, ValueError):
        pass


def _sse_json_frame(chunk: bytes) -> dict[str, Any] | None:
    data = chat_stream._data(chunk)
    if not data or data == b"[DONE]":
        return None
    try:
        parsed = json.loads(data)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _frame_delta_text(frame: Mapping[str, Any]) -> str:
    choices = frame.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        return ""
    c0 = choices[0]
    delta = c0.get("delta")
    if isinstance(delta, Mapping):
        content = delta.get("content")
        if isinstance(content, str) and content:
            return content
        reasoning = delta.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            return reasoning
    text = c0.get("text")
    return text if isinstance(text, str) else ""


def _frame_has_output_payload(frame: Mapping[str, Any]) -> bool:
    """True when an SSE frame emits any assistant output (text, reasoning, or tool/function calls)."""
    choices = frame.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    for choice in choices:
        if not isinstance(choice, Mapping):
            continue
        delta = choice.get("delta")
        if isinstance(delta, Mapping):
            for key in ("content", "reasoning_content", "tool_calls", "function_call"):
                if delta.get(key):
                    return True
        if choice.get("text"):
            return True
    return False


def _reply_text(parsed: Mapping[str, Any]) -> str:
    choices = parsed.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        return ""
    c0 = choices[0]
    msg = c0.get("message")
    if isinstance(msg, Mapping) and isinstance(msg.get("content"), str):
        return msg["content"]
    txt = c0.get("text")
    return txt if isinstance(txt, str) else ""


def _body_needs_native_buffered_json(body: Mapping[str, Any]) -> bool:
    """True when buffered JSON must pass through natively to preserve structured fields."""
    if body.get("tools") or body.get("functions") or body.get("tool_choice") is not None:
        return True
    logprobs = body.get("logprobs")
    if logprobs is not None and logprobs is not False:
        return True
    if body.get("top_logprobs") is not None:
        return True
    prompt = body.get("prompt")
    if (
        isinstance(prompt, list)
        and len(prompt) > 1
        and not all(isinstance(x, int) and not isinstance(x, bool) for x in prompt)
    ):
        return True
    n = body.get("n")
    return isinstance(n, (int, float)) and not isinstance(n, bool) and n > 1


def _assemble_from_sse(frames: Sequence[Mapping[str, Any]], endpoint_path: str, fallback_model: str) -> dict[str, Any]:
    msg_id = "chatcmpl-mesh"
    created = int(time.time())
    model = fallback_model
    role = "assistant"
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_by_idx: dict[int, dict[str, Any]] = {}
    finish_reason: str | None = "stop"
    usage: Any = None
    for frame in frames:
        if isinstance(frame.get("id"), str) and frame["id"]:
            msg_id = frame["id"]
        if isinstance(frame.get("created"), int):
            created = frame["created"]
        if isinstance(frame.get("model"), str) and frame["model"]:
            model = frame["model"]
        if frame.get("usage") is not None:
            usage = frame["usage"]
        choices = frame.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            continue
        c0 = choices[0]
        if c0.get("finish_reason") is not None:
            finish_reason = c0["finish_reason"]
        delta = c0.get("delta")
        if isinstance(delta, Mapping):
            if isinstance(delta.get("role"), str) and delta["role"]:
                role = delta["role"]
            if isinstance(delta.get("content"), str):
                content_parts.append(delta["content"])
            if isinstance(delta.get("reasoning_content"), str):
                reasoning_parts.append(delta["reasoning_content"])
            raw_tcs = delta.get("tool_calls")
            if isinstance(raw_tcs, list):
                for pos, tc in enumerate(raw_tcs):
                    if not isinstance(tc, Mapping):
                        continue
                    tc_idx = tc.get("index", pos)
                    idx = int(tc_idx) if isinstance(tc_idx, int) and not isinstance(tc_idx, bool) else pos
                    acc = tool_calls_by_idx.setdefault(
                        idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                    )
                    if isinstance(tc.get("id"), str) and tc["id"]:
                        acc["id"] = tc["id"]
                    if isinstance(tc.get("type"), str) and tc["type"]:
                        acc["type"] = tc["type"]
                    fn = tc.get("function")
                    if isinstance(fn, Mapping):
                        if isinstance(fn.get("name"), str) and fn["name"]:
                            acc["function"]["name"] += fn["name"]
                        if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                            acc["function"]["arguments"] += fn["arguments"]
        elif isinstance(c0.get("text"), str):
            content_parts.append(c0["text"])
    if endpoint_path == "/v1/completions":
        out: dict[str, Any] = {
            "id": msg_id,
            "object": "text_completion",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "text": "".join(content_parts), "finish_reason": finish_reason}],
        }
    else:
        msg: dict[str, Any] = {"role": role, "content": "".join(content_parts)}
        if reasoning_parts:
            msg["reasoning_content"] = "".join(reasoning_parts)
        if tool_calls_by_idx:
            msg["tool_calls"] = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
        out = {
            "id": msg_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        }
    if usage is not None:
        out["usage"] = usage
    return out
_PIN_PREFIX_TOKENS = 4096  # Below 4K, keep the normal latency vs. affinity tradeoff.
VALID_LINK_KINDS = frozenset({"loopback", "thunderbolt", "10gbe", "ethernet", "wifi", "tailnet", "unknown"})
VALID_NODE_ROLES = frozenset({"primary", "peer"})
VALID_ENDPOINT_ROLES = frozenset({"chat", "spillover", "drafter", "oversized", "prefill", "decode"})
_CHAT_ROLES = frozenset({"chat", "spillover", "oversized"})
_INFERENCE_ROLES = _CHAT_ROLES | {"prefill", "decode"}
VALID_SCHEMES = frozenset({"http", "https"})

# Default transport precedence when links are equally healthy (lower wins).
LINK_KIND_PRIORITY: dict[str, int] = {
    "loopback": 0,
    "thunderbolt": 10,
    "10gbe": 20,
    "ethernet": 30,
    "wifi": 40,
    "tailnet": 50,
    "unknown": 60,
}

_PRIORITY_MAP: dict[str, int] = {
    "p0": 0,
    "interactive": 0,
    "high": 0,
    "realtime": 0,
    "p1": 1,
    "normal": 1,
    "default": 1,
    "p2": 2,
    "low": 2,
    "p3": 3,
    "background": 3,
    "batch": 3,
}

_GIB = 1 << 30
_DEFAULT_CHAT_TIMEOUT_S = 600.0
_PROMPT_BYTES_PER_S = 400.0
_MAX_TIMEOUT_S = 3600.0
_MAX_HEALTH_BYTES = 1 << 20

GetJson = Callable[[str, float, Mapping[str, str] | None], Mapping[str, Any]]
Clock = Callable[[], float]


def _finite_positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return out


def _finite_nonneg(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative number, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return out


def _nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _pos_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _nonempty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value.strip()


def _format_host(host: str) -> str:
    """Bracket IPv6 literals when building URLs."""
    if ":" in host and not host.startswith("["):
        return f"[{host}]"
    return host


def _default_get_json(
    url: str,
    timeout_s: float,
    headers: Mapping[str, str] | None = None,
) -> Mapping[str, Any]:
    req = urllib.request.Request(url, method="GET", headers=dict(headers or {}))
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read(_MAX_HEALTH_BYTES + 1)
            if len(raw) > _MAX_HEALTH_BYTES:
                raise OSError(f"{url} response exceeded {_MAX_HEALTH_BYTES} bytes")
            parsed = json.loads(raw)
    except http.client.HTTPException as exc:
        raise OSError(f"{url}: {exc!r}") from exc
    if not isinstance(parsed, Mapping):
        raise ValueError(f"{url} returned JSON that is not an object")
    return parsed


def _answer_timeout(body: Mapping[str, Any]) -> float:
    return min(_DEFAULT_CHAT_TIMEOUT_S + len(json.dumps(body)) / _PROMPT_BYTES_PER_S, _MAX_TIMEOUT_S)


def _is_port_refused(exc: BaseException) -> bool:
    """True when the remote host actively rejected the TCP port (ECONNREFUSED).

    A TCP RST proves the host/link answered, whereas timeouts or host/network
    unreachable errors indicate the interconnect itself is down.
    """
    cur: BaseException | None = exc
    while cur is not None:
        if isinstance(cur, ConnectionRefusedError):
            return True
        if isinstance(cur, urllib.error.URLError) and isinstance(cur.reason, BaseException):
            cur = cur.reason
            continue
        cur = cur.__cause__ or cur.__context__
    return False


# ------------------------------------------------------------------ config --


@dataclass(frozen=True)
class MeshLink:
    """One network path to a mesh node (e.g. Thunderbolt 4 direct or 10GbE LAN)."""

    name: str
    kind: Literal["loopback", "thunderbolt", "10gbe", "ethernet", "wifi", "tailnet", "unknown"]
    host: str
    rtt_ms: float
    up_Bps: float
    down_Bps: float
    priority: int | None = None
    interface: str = ""

    def __post_init__(self) -> None:
        _nonempty_str(self.name, "link.name")
        if self.kind not in VALID_LINK_KINDS:
            raise ValueError(f"link.kind must be one of {sorted(VALID_LINK_KINDS)}, got {self.kind!r}")
        _nonempty_str(self.host, "link.host")
        _finite_nonneg(self.rtt_ms, "link.rtt_ms")
        _finite_positive(self.up_Bps, "link.up_Bps")
        _finite_positive(self.down_Bps, "link.down_Bps")
        if self.priority is not None and (isinstance(self.priority, bool) or not isinstance(self.priority, int)):
            raise ValueError(f"link.priority must be an int or None, got {self.priority!r}")

    @property
    def effective_priority(self) -> int:
        if self.priority is not None:
            return self.priority
        return LINK_KIND_PRIORITY.get(self.kind, 60)

    @property
    def effective_Bps(self) -> float:
        """Bidirectional bottleneck bandwidth (captures Linux thunderbolt_net RX asymmetry)."""
        return min(self.up_Bps, self.down_Bps)

    def to_link_cost(self, rtt_ms_override: float | None = None) -> LinkCost:
        rtt_ms = self.rtt_ms if rtt_ms_override is None else rtt_ms_override
        return LinkCost(self.name, max(0.0, rtt_ms) / 1000.0, self.effective_Bps)

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "kind": self.kind,
            "host": self.host,
            "rtt_ms": self.rtt_ms,
            "up_Bps": self.up_Bps,
            "down_Bps": self.down_Bps,
            "priority": self.effective_priority,
        }
        if self.interface:
            out["interface"] = self.interface
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MeshLink:
        if not isinstance(data, Mapping):
            raise ValueError("link entry must be an object")
        return cls(
            name=str(data["name"]),
            kind=data["kind"],
            host=str(data["host"]),
            rtt_ms=float(data["rtt_ms"]),
            up_Bps=float(data["up_Bps"]),
            down_Bps=float(data["down_Bps"]),
            priority=data.get("priority"),
            interface=str(data.get("interface", "")),
        )

    @classmethod
    def from_measurement(cls, name: str, m: LinkMeasurement, host: str, *, priority: int | None = None) -> MeshLink:
        kind: Any = "unknown"
        iface_name = ""
        if m.interface is not None:
            iface_name = m.interface.name
            if m.interface.kind == "thunderbolt":
                kind = "thunderbolt"
            elif m.interface.kind == "loopback":
                kind = "loopback"
            elif m.interface.kind == "ethernet":
                kind = "10gbe" if (m.interface.negotiated_mbps or 0) >= 10000 else "ethernet"
            elif m.interface.kind == "wifi":
                kind = "wifi"
            elif m.interface.kind == "virtual":
                kind = "tailnet"
        return cls(
            name=name,
            kind=kind,
            host=host,
            rtt_ms=max(0.001, m.rtt_p50_us / 1000.0),
            up_Bps=max(1.0, m.up_Bps),
            down_Bps=max(1.0, m.down_Bps),
            priority=priority,
            interface=iface_name,
        )


@dataclass(frozen=True)
class AcceleratorSlot:
    """One GPU/accelerator hosted on a mesh node (unified SoC GPU or external eGPU)."""

    id: str
    device_name: str
    backend: str = "vulkan"
    memory_bytes: int = 0
    unified_memory: bool = False
    external: bool = False
    pci_id: str = ""

    def __post_init__(self) -> None:
        _nonempty_str(self.id, "accelerator.id")
        _nonempty_str(self.device_name, "accelerator.device_name")
        _nonempty_str(self.backend, "accelerator.backend")
        _nonneg_int(self.memory_bytes, "accelerator.memory_bytes")

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if not self.pci_id:
            out.pop("pci_id", None)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AcceleratorSlot:
        if not isinstance(data, Mapping):
            raise ValueError("accelerator must be an object")
        return cls(
            id=str(data["id"]),
            device_name=str(data["device_name"]),
            backend=str(data.get("backend", "vulkan")),
            memory_bytes=int(data.get("memory_bytes", 0)),
            unified_memory=bool(data.get("unified_memory", False)),
            external=bool(data.get("external", False)),
            pci_id=str(data.get("pci_id", "")),
        )


@dataclass(frozen=True)
class MeshNode:
    """One physical host in the Fleet Mesh with one or more interconnect links."""

    id: str
    role: Literal["primary", "peer"]
    local: bool
    chip: str
    ram_bytes: int
    links: tuple[MeshLink, ...]

    def __post_init__(self) -> None:
        _nonempty_str(self.id, "node.id")
        if self.role not in VALID_NODE_ROLES:
            raise ValueError(f"node.role must be one of {sorted(VALID_NODE_ROLES)}, got {self.role!r}")
        if not isinstance(self.local, bool):
            raise ValueError("node.local must be a bool")
        _nonempty_str(self.chip, "node.chip")
        _nonneg_int(self.ram_bytes, "node.ram_bytes")
        if not self.links:
            raise ValueError(f"node {self.id!r} must declare at least one link")
        seen: set[str] = set()
        for link in self.links:
            if link.name in seen:
                raise ValueError(f"node {self.id!r} declares duplicate link name {link.name!r}")
            seen.add(link.name)

    def link_by_name(self, name: str) -> MeshLink | None:
        return next((link for link in self.links if link.name == name), None)

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role,
            "local": self.local,
            "chip": self.chip,
            "ram_bytes": self.ram_bytes,
            "links": [link.as_dict() for link in self.links],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MeshNode:
        if not isinstance(data, Mapping):
            raise ValueError("node entry must be an object")
        raw_links = data.get("links")
        if not isinstance(raw_links, Sequence) or isinstance(raw_links, (str, bytes)):
            raise ValueError(f"node {data.get('id')!r} links must be a list")
        return cls(
            id=str(data["id"]),
            role=data["role"],
            local=bool(data["local"]),
            chip=str(data.get("chip", "unknown")),
            ram_bytes=int(data.get("ram_bytes", 0)),
            links=tuple(MeshLink.from_dict(item) for item in raw_links),
        )


@dataclass(frozen=True)
class MeshEndpoint:
    """One OpenAI/OECP-compatible inference server hosted on a MeshNode."""

    id: str
    node_id: str
    port: int
    models: tuple[str, ...]
    family: str = "sandrune"
    scheme: str = "http"
    path_prefix: str = ""
    aliases: tuple[str, ...] = ()
    roles: frozenset[str] = frozenset({"chat"})
    accelerator: AcceleratorSlot | None = None
    max_inflight: int = 2
    spillover_inflight: int = 1
    max_inflight_tokens: int = 81920
    spillover_tokens: int = 49152
    max_context_tokens: int = 65536
    vocab_fingerprint: str | None = None
    native_speculation: bool = False
    spec_mechanisms: tuple[str, ...] = ()
    cost: EngineCost | None = None
    weight_preference: float = 0.0
    authorization: str | None = None

    def __post_init__(self) -> None:
        _nonempty_str(self.id, "endpoint.id")
        _nonempty_str(self.node_id, "endpoint.node_id")
        if isinstance(self.port, bool) or not isinstance(self.port, int) or not 1 <= self.port <= 65535:
            raise ValueError(f"endpoint {self.id!r} port must be in 1..65535, got {self.port!r}")
        if self.scheme not in VALID_SCHEMES:
            raise ValueError(f"endpoint {self.id!r} scheme must be http or https, got {self.scheme!r}")
        if not self.models or any(not isinstance(m, str) or not m.strip() for m in self.models):
            raise ValueError(f"endpoint {self.id!r} must list at least one non-empty model id")
        if any(not isinstance(a, str) or not a.strip() for a in self.aliases):
            raise ValueError(f"endpoint {self.id!r} aliases must be non-empty strings")
        if not self.roles or not set(self.roles) <= VALID_ENDPOINT_ROLES:
            raise ValueError(
                f"endpoint {self.id!r} roles must be a non-empty subset of {sorted(VALID_ENDPOINT_ROLES)}, "
                f"got {sorted(self.roles)!r}"
            )
        _pos_int(self.max_inflight, f"endpoint {self.id!r} max_inflight")
        _pos_int(self.spillover_inflight, f"endpoint {self.id!r} spillover_inflight")
        _pos_int(self.max_inflight_tokens, f"endpoint {self.id!r} max_inflight_tokens")
        _pos_int(self.spillover_tokens, f"endpoint {self.id!r} spillover_tokens")
        _pos_int(self.max_context_tokens, f"endpoint {self.id!r} max_context_tokens")
        if (not isinstance(self.weight_preference, (int, float)) or isinstance(self.weight_preference, bool)
                or not math.isfinite(self.weight_preference)):
            raise ValueError(f"endpoint {self.id!r} weight_preference must be finite")

    @property
    def canonical_model(self) -> str:
        return self.models[0]

    def serves_model(self, model: str) -> bool:
        return model in self.models or model in self.aliases

    def wire_model_for(self, requested_model: str) -> str:
        if requested_model in self.models:
            return requested_model
        return self.canonical_model

    def base_url(self, link: MeshLink) -> str:
        prefix = self.path_prefix.rstrip("/")
        if prefix and not prefix.startswith("/"):
            prefix = "/" + prefix
        return f"{self.scheme}://{_format_host(link.host)}:{self.port}{prefix}"

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "node_id": self.node_id,
            "port": self.port,
            "scheme": self.scheme,
            "family": self.family,
            "models": list(self.models),
            "roles": sorted(self.roles),
            "max_inflight": self.max_inflight,
            "spillover_inflight": self.spillover_inflight,
            "max_inflight_tokens": self.max_inflight_tokens,
            "spillover_tokens": self.spillover_tokens,
            "max_context_tokens": self.max_context_tokens,
        }
        if self.path_prefix:
            out["path_prefix"] = self.path_prefix
        if self.aliases:
            out["aliases"] = list(self.aliases)
        if self.accelerator is not None:
            out["accelerator"] = self.accelerator.as_dict()
        if self.vocab_fingerprint is not None:
            out["vocab_fingerprint"] = self.vocab_fingerprint
        if self.native_speculation:
            out["native_speculation"] = True
        if self.spec_mechanisms:
            out["spec_mechanisms"] = list(self.spec_mechanisms)
        if self.cost is not None:
            out["cost"] = {
                "name": self.cost.name,
                "prefill_s": list(self.cost.prefill_s),
                "decode_s": list(self.cost.decode_s),
                "basis": self.cost.basis,
                **({"kv_export_Bps": self.cost.kv_export_Bps} if self.cost.kv_export_Bps is not None else {}),
                **({"kv_import_Bps": self.cost.kv_import_Bps} if self.cost.kv_import_Bps is not None else {}),
            }
        if self.weight_preference:
            out["weight_preference"] = self.weight_preference
        if self.authorization:
            out["authorization"] = self.authorization
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> MeshEndpoint:
        if not isinstance(data, Mapping):
            raise ValueError("endpoint entry must be an object")
        raw_models = data.get("models")
        if raw_models is None and "model" in data:
            raw_models = [data["model"]]
        if not isinstance(raw_models, Sequence) or isinstance(raw_models, (str, bytes)):
            raise ValueError(f"endpoint {data.get('id')!r} models must be a list")
        raw_aliases = data.get("aliases", ())
        if not isinstance(raw_aliases, Sequence) or isinstance(raw_aliases, (str, bytes)):
            raise ValueError(f"endpoint {data.get('id')!r} aliases must be a list")
        raw_roles = data.get("roles", ("chat",))
        if not isinstance(raw_roles, Sequence) or isinstance(raw_roles, (str, bytes)):
            raise ValueError(f"endpoint {data.get('id')!r} roles must be a list")
        raw_cost = data.get("cost")
        cost: EngineCost | None = None
        if isinstance(raw_cost, Mapping):
            cost = EngineCost(
                name=str(raw_cost.get("name") or data["id"]),
                prefill_s=tuple(float(v) for v in raw_cost["prefill_s"]),  # type: ignore[arg-type]
                decode_s=tuple(float(v) for v in raw_cost["decode_s"]),  # type: ignore[arg-type]
                basis=raw_cost.get("basis", "given"),
                kv_export_Bps=raw_cost.get("kv_export_Bps"),
                kv_import_Bps=raw_cost.get("kv_import_Bps"),
            )
        raw_acc = data.get("accelerator")
        accel = AcceleratorSlot.from_dict(raw_acc) if isinstance(raw_acc, Mapping) else None
        raw_mechs = data.get("spec_mechanisms", ())
        mechs = (
            tuple(str(m) for m in raw_mechs)
            if isinstance(raw_mechs, Sequence) and not isinstance(raw_mechs, (str, bytes)) else ()
        )
        return cls(
            id=str(data["id"]),
            node_id=str(data["node_id"]),
            port=int(data["port"]),
            models=tuple(str(m) for m in raw_models),
            family=str(data.get("family", "sandrune")),
            scheme=str(data.get("scheme", "http")),
            path_prefix=str(data.get("path_prefix", "")),
            aliases=tuple(str(a) for a in raw_aliases),
            roles=frozenset(str(r) for r in raw_roles),
            accelerator=accel,
            max_inflight=int(data.get("max_inflight", 2)),
            spillover_inflight=int(data.get("spillover_inflight", 1)),
            max_inflight_tokens=int(data.get("max_inflight_tokens", 81920)),
            spillover_tokens=int(data.get("spillover_tokens", 49152)),
            max_context_tokens=int(data.get("max_context_tokens", 65536)),
            vocab_fingerprint=str(data["vocab_fingerprint"]) if data.get("vocab_fingerprint") else None,
            native_speculation=bool(data.get("native_speculation", False)),
            spec_mechanisms=mechs,
            cost=cost,
            weight_preference=float(data.get("weight_preference", 0.0)),
            authorization=str(data["authorization"]) if data.get("authorization") else None,
        )


@dataclass(frozen=True)
class MeshPolicy:
    """Routing, spillover, prefix affinity, circuit breaker, and drafter-offload thresholds."""

    prefix_affinity_ttl_s: float = 600.0
    prefix_affinity_max_entries: int = 512
    prefix_affinity_bonus: float = 35.0
    local_preference_bonus: float = 25.0
    spillover_penalty_when_busy: float = 65.0
    background_remote_bonus: float = 38.0
    health_ttl_s: float = 5.0
    probe_timeout_s: float = 1.5
    circuit_base_ttl_s: float = 15.0
    circuit_max_ttl_s: float = 120.0
    circuit_fail_threshold: int = 1
    max_draft_rtt_ms: float = 2.5
    min_draft_bandwidth_Bps: float = 250_000_000.0
    draft_acceptance_assume: float = 0.55
    draft_round_overhead_s: float = 0.015
    draft_margin: float = 0.05
    prefer_egpu_drafter: bool = True
    egpu_thermal_threshold: int | None = None

    def __post_init__(self) -> None:
        _finite_positive(self.prefix_affinity_ttl_s, "policy.prefix_affinity_ttl_s")
        _pos_int(self.prefix_affinity_max_entries, "policy.prefix_affinity_max_entries")
        _finite_nonneg(self.prefix_affinity_bonus, "policy.prefix_affinity_bonus")
        _finite_nonneg(self.local_preference_bonus, "policy.local_preference_bonus")
        _finite_nonneg(self.spillover_penalty_when_busy, "policy.spillover_penalty_when_busy")
        _finite_nonneg(self.background_remote_bonus, "policy.background_remote_bonus")
        _finite_positive(self.health_ttl_s, "policy.health_ttl_s")
        _finite_positive(self.probe_timeout_s, "policy.probe_timeout_s")
        _finite_positive(self.circuit_base_ttl_s, "policy.circuit_base_ttl_s")
        _finite_positive(self.circuit_max_ttl_s, "policy.circuit_max_ttl_s")
        _pos_int(self.circuit_fail_threshold, "policy.circuit_fail_threshold")
        _finite_positive(self.max_draft_rtt_ms, "policy.max_draft_rtt_ms")
        _finite_positive(self.min_draft_bandwidth_Bps, "policy.min_draft_bandwidth_Bps")
        if not 0.0 < self.draft_acceptance_assume < 1.0:
            raise ValueError("policy.draft_acceptance_assume must be in (0, 1)")
        _finite_nonneg(self.draft_round_overhead_s, "policy.draft_round_overhead_s")
        _finite_nonneg(self.draft_margin, "policy.draft_margin")
        if self.egpu_thermal_threshold is not None:
            _nonneg_int(self.egpu_thermal_threshold, "policy.egpu_thermal_threshold")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> MeshPolicy:
        if not data:
            return cls()
        if not isinstance(data, Mapping):
            raise ValueError("policy must be an object")
        fields = set(cls.__dataclass_fields__)
        unknown = sorted(set(data) - fields)
        if unknown:
            raise ValueError(f"unknown mesh policy keys: {unknown}")
        return cls(**{k: data[k] for k in data})


@dataclass(frozen=True)
class FleetMeshConfig:
    """Validated multi-node Fleet Mesh topology configuration."""

    nodes: tuple[MeshNode, ...]
    endpoints: tuple[MeshEndpoint, ...]
    policy: MeshPolicy = field(default_factory=MeshPolicy)
    schema: str = SCHEMA

    def __post_init__(self) -> None:
        if self.schema != SCHEMA:
            raise ValueError(f"unsupported fleet mesh schema {self.schema!r}; expected {SCHEMA!r}")
        if not self.nodes:
            raise ValueError("fleet mesh requires at least one node")
        if not self.endpoints:
            raise ValueError("fleet mesh requires at least one endpoint")
        node_ids: set[str] = set()
        for node in self.nodes:
            if node.id in node_ids:
                raise ValueError(f"duplicate node id {node.id!r}")
            node_ids.add(node.id)
        ep_ids: set[str] = set()
        for ep in self.endpoints:
            if ep.id in ep_ids:
                raise ValueError(f"duplicate endpoint id {ep.id!r}")
            if ep.node_id not in node_ids:
                raise ValueError(f"endpoint {ep.id!r} references unknown node {ep.node_id!r}")
            ep_ids.add(ep.id)

    def node(self, node_id: str) -> MeshNode:
        for n in self.nodes:
            if n.id == node_id:
                return n
        raise KeyError(node_id)

    def endpoint(self, endpoint_id: str) -> MeshEndpoint:
        for ep in self.endpoints:
            if ep.id == endpoint_id:
                return ep
        raise KeyError(endpoint_id)

    def local_nodes(self) -> tuple[MeshNode, ...]:
        return tuple(n for n in self.nodes if n.local)

    def peer_nodes(self) -> tuple[MeshNode, ...]:
        return tuple(n for n in self.nodes if not n.local)

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "nodes": [n.as_dict() for n in self.nodes],
            "endpoints": [e.as_dict() for e in self.endpoints],
            "policy": self.policy.as_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FleetMeshConfig:
        if not isinstance(data, Mapping):
            raise ValueError("fleet mesh config must be a JSON object")
        # Support either a standalone mesh config or an embedded "fleet_mesh" block in route.json.
        root = data["fleet_mesh"] if isinstance(data.get("fleet_mesh"), Mapping) else data
        if not isinstance(root, Mapping):
            raise ValueError("fleet_mesh block must be a JSON object")
        raw_nodes = root.get("nodes")
        raw_endpoints = root.get("endpoints")
        if not isinstance(raw_nodes, Sequence) or isinstance(raw_nodes, (str, bytes)):
            raise ValueError("fleet_mesh.nodes must be a list")
        if not isinstance(raw_endpoints, Sequence) or isinstance(raw_endpoints, (str, bytes)):
            raise ValueError("fleet_mesh.endpoints must be a list")
        return cls(
            schema=str(root.get("schema", SCHEMA)),
            nodes=tuple(MeshNode.from_dict(n) for n in raw_nodes),
            endpoints=tuple(MeshEndpoint.from_dict(e) for e in raw_endpoints),
            policy=MeshPolicy.from_dict(root.get("policy")),
        )

    @classmethod
    def load(cls, path: Path) -> FleetMeshConfig:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=2) + "\n", encoding="utf-8")
        return path


def is_fleet_mesh_config(data: Any) -> bool:
    """True when a parsed JSON dict is a fleet mesh config or route.json with a fleet_mesh block."""
    if not isinstance(data, Mapping):
        return False
    if data.get("schema") == SCHEMA:
        return True
    return isinstance(data.get("fleet_mesh"), Mapping)


def m5_m2_rx9070_topology(
    *,
    m5_host: str = "127.0.0.1",
    m5_port: int = 18082,
    m2_tb4_host: str = "m2-tb4.example",
    m2_10gbe_host: str = "m2-lan.example",
    m2_unified_port: int = 18082,
    m2_rx9070_port: int = 18084,
    m2_rx9070_draft_port: int | None = 18085,
    primary_model: str = "Qwen4-35B-A3B-4bit",
    primary_aliases: Sequence[str] = ("splice/assistant",),
    oversized_models: Sequence[str] = (),
    rx9070_models: Sequence[str] = (),
    drafter_model: str | None = "Qwen4-1.7B-Q4_K_M",
    vocab_fingerprint: str | None = None,
    m5_family: str = "omarchy-mlx",
    m2_family: str = "sandrune",
    m5_max_inflight: int = 4,
    m5_spillover_inflight: int = 1,
    m5_max_inflight_tokens: int = 81920,
    m5_spillover_tokens: int = 49152,
    tb4_rtt_ms: float = 0.22,
    tb4_up_Bps: float = 2_100_000_000.0,
    tb4_down_Bps: float = 800_000_000.0,
    gbe10_rtt_ms: float = 0.55,
    gbe10_Bps: float = 1_150_000_000.0,
    policy: MeshPolicy | None = None,
) -> FleetMeshConfig:
    """Build the canonical M5 Max <-> 14-inch M2 Max (TB4 + 10GbE) + RX 9070 eGPU topology.

    - M5 Max (`m5max`) is the local primary host (128 GiB unified, 40-core GPU).
    - 14-inch M2 Max (`m2max`) is reachable over two redundant links:
      1. `tb4-direct` (`thunderbolt`, priority 10, Linux `thunderbolt_net` RX
         asymmetry priced conservatively via `down_Bps = 800 MB/s`)
      2. `lan-10gbe` (`10gbe`, priority 20, automatic failover if TB4 is unplugged)
    - `m2-unified` serves concurrent chat spillover for `primary_model` plus any
      `oversized_models` that fit in M2 Max's 96 GiB unified pool.
    - `m2-rx9070` drives the AMD RX 9070 eGPU (`1002:7550`, RDNA4, 16 GiB VRAM)
      without physical uncabling: serves fast concurrent chats/spillover models
      (if configured) and/or dedicated speculative drafting (`m2-rx9070-draft`).
    """
    m5_node = MeshNode(
        id="m5max",
        role="primary",
        local=True,
        chip="Apple M5 Max",
        ram_bytes=128 * _GIB,
        links=(
            MeshLink(
                name="loopback",
                kind="loopback",
                host=m5_host,
                rtt_ms=0.05,
                up_Bps=40_000_000_000.0,
                down_Bps=40_000_000_000.0,
                priority=0,
                interface="lo",
            ),
        ),
    )
    m2_links: list[MeshLink] = [
        MeshLink(
            name="tb4-direct",
            kind="thunderbolt",
            host=m2_tb4_host,
            rtt_ms=tb4_rtt_ms,
            up_Bps=tb4_up_Bps,
            down_Bps=tb4_down_Bps,
            priority=10,
            interface="thunderbolt0",
        ),
    ]
    if m2_10gbe_host:
        m2_links.append(
            MeshLink(
                name="lan-10gbe",
                kind="10gbe",
                host=m2_10gbe_host,
                rtt_ms=gbe10_rtt_ms,
                up_Bps=gbe10_Bps,
                down_Bps=gbe10_Bps,
                priority=20,
            )
        )
    m2_node = MeshNode(
        id="m2max",
        role="peer",
        local=False,
        chip="Apple M2 Max",
        ram_bytes=96 * _GIB,
        links=tuple(m2_links),
    )

    m5_primary = MeshEndpoint(
        id="m5-primary",
        node_id="m5max",
        port=m5_port,
        family=m5_family,
        models=(primary_model,),
        aliases=tuple(primary_aliases),
        roles=frozenset({"chat", "prefill", "decode"}),
        accelerator=AcceleratorSlot(
            id="m5-gpu",
            device_name="Apple M5 Max GPU (40-core)",
            backend="vulkan",
            memory_bytes=128 * _GIB,
            unified_memory=True,
            external=False,
        ),
        max_inflight=m5_max_inflight,
        spillover_inflight=m5_spillover_inflight,
        max_inflight_tokens=m5_max_inflight_tokens,
        spillover_tokens=m5_spillover_tokens,
        max_context_tokens=131072,
        vocab_fingerprint=vocab_fingerprint,
    )

    m2_models = tuple(dict.fromkeys((primary_model, *oversized_models)))
    m2_roles = {"chat", "spillover", "prefill", "decode"}
    if oversized_models:
        m2_roles.add("oversized")
    m2_unified = MeshEndpoint(
        id="m2-unified",
        node_id="m2max",
        port=m2_unified_port,
        family=m2_family,
        models=m2_models,
        aliases=tuple(primary_aliases),
        roles=frozenset(m2_roles),
        accelerator=AcceleratorSlot(
            id="m2-gpu",
            device_name="Apple M2 Max GPU (38-core)",
            backend="vulkan",
            memory_bytes=96 * _GIB,
            unified_memory=True,
            external=False,
        ),
        max_inflight=3,
        spillover_inflight=2,
        max_inflight_tokens=65536,
        spillover_tokens=49152,
        max_context_tokens=131072,
        vocab_fingerprint=vocab_fingerprint,
    )

    endpoints: list[MeshEndpoint] = [m5_primary, m2_unified]
    rx9070_accel = AcceleratorSlot(
        id="m2-rx9070",
        device_name="AMD Radeon RX 9070 (RDNA4 eGPU)",
        backend="vulkan",
        memory_bytes=16 * _GIB,
        unified_memory=False,
        external=True,
        pci_id="1002:7550",
    )

    if rx9070_models:
        endpoints.append(
            MeshEndpoint(
                id="m2-rx9070-chat",
                node_id="m2max",
                port=m2_rx9070_port,
                family=m2_family,
                models=tuple(dict.fromkeys(rx9070_models)),
                aliases=tuple(primary_aliases) if primary_model in rx9070_models else (),
                roles=frozenset({"chat", "spillover", "prefill", "decode"}),
                accelerator=rx9070_accel,
                max_inflight=2,
                spillover_inflight=1,
                max_inflight_tokens=32768,
                spillover_tokens=24576,
                max_context_tokens=65536,
                vocab_fingerprint=vocab_fingerprint,
            )
        )

    if drafter_model and m2_rx9070_draft_port is not None:
        endpoints.append(
            MeshEndpoint(
                id="m2-rx9070-draft",
                node_id="m2max",
                port=m2_rx9070_draft_port,
                family=m2_family,
                models=(drafter_model,),
                roles=frozenset({"drafter", "decode"}),
                accelerator=rx9070_accel,
                max_inflight=4,
                spillover_inflight=3,
                max_inflight_tokens=32768,
                spillover_tokens=24576,
                max_context_tokens=32768,
                vocab_fingerprint=vocab_fingerprint,
            )
        )

    return FleetMeshConfig(
        nodes=(m5_node, m2_node),
        endpoints=tuple(endpoints),
        policy=policy or MeshPolicy(),
    )


# ----------------------------------------------------------- prefix / meta --


def parse_priority(headers: Mapping[str, str] | None = None, body: Mapping[str, Any] | None = None) -> int:
    """Return integer priority 0 (interactive/p0) .. 3 (background/batch). Default 1."""
    raw: Any = None
    if headers:
        for k, v in headers.items():
            if k.lower() in ("x-darkhorse-priority", "x-splice-priority"):
                raw = v
                break
    if raw is None and isinstance(body, Mapping):
        raw = body.get("priority")
    if isinstance(raw, int) and not isinstance(raw, bool):
        return max(0, min(3, raw))
    if isinstance(raw, str):
        key = raw.strip().lower()
        if key in _PRIORITY_MAP:
            return _PRIORITY_MAP[key]
        if key.isdigit():
            return max(0, min(3, int(key)))
    return 1


def _stringify_bounded(value: Any, limit: int) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value[:limit]
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"))[:limit]
    except (TypeError, ValueError):
        return str(value)[:limit]


def compute_prefix_hash(
    body: Mapping[str, Any],
    *,
    headers: Mapping[str, str] | None = None,
) -> str:
    """Bounded deterministic prefix anchor (16 hex chars) for KV-cache affinity.

    Chat requests anchor on system messages + first user turn + tool schema
    (matching SandRunes mesh_router and native door prefix-hash affinity).
    Completion requests anchor on the leading prompt prefix (or leading token
    IDs). Multi-turn follow-ups share the same anchor and stick to the warm node.
    """
    return _prompt_metadata(body, headers, need_prefix=True, need_tokens=False)[0]


def estimate_prompt_tokens(body: Mapping[str, Any]) -> int:
    """Conservative prompt token estimate for KV-budget admission & spillover."""
    return _prompt_metadata(body, None, need_prefix=False, need_tokens=True)[1]


def _completion_tokens(prompt: Any) -> int | None:
    if isinstance(prompt, str):
        return max(1, (len(prompt) + 3) // 4)
    if isinstance(prompt, list):
        # JSON token IDs are plain ints. Keep the subclass and bool rules for
        # Python callers, without two isinstance calls and a yield per token.
        for token in prompt:
            if type(token) is not int and (isinstance(token, bool) or not isinstance(token, int)):
                return None
        return len(prompt)
    return None


def _chat_metadata(
    messages: list[Any], tools: Any, *, need_prefix: bool, need_tokens: bool
) -> tuple[list[str], int]:
    """Use the same bounded canonical JSON for admission and the shorter affinity anchor."""
    parts: list[str] = []
    chars = 0
    seen_user = False
    first = None
    for index, msg in enumerate(messages):
        if not isinstance(msg, dict) and not isinstance(msg, Mapping):
            continue
        content = None
        if need_tokens:
            content = _stringify_bounded(msg.get("content"), 1 << 20)
            chars += len(content) + 16
        if not need_prefix:
            continue
        if index == 0 and content is not None:
            first = content[:4096]
        role = str(msg.get("role") or "").strip().lower()
        if role in ("system", "developer"):
            text = content[:8192] if content is not None else _stringify_bounded(msg.get("content"), 8192)
            parts.append(f"sys:{text}")
        elif role == "user" and not seen_user:
            text = content[:4096] if content is not None else _stringify_bounded(msg.get("content"), 4096)
            parts.append(f"u0:{text}")
            seen_user = True
    if need_prefix and not parts and messages and isinstance(messages[0], Mapping):
        if first is None:
            first = _stringify_bounded(messages[0].get("content"), 4096)
        parts.append(f"m0:{first}")
    if tools:
        schema = _stringify_bounded(tools, (1 << 19) if need_tokens else 16384)
        chars += len(schema)
        if need_prefix:
            parts.append(f"tools:{schema[:16384]}")
    return parts, max(1, (chars + 3) // 4)


def _prompt_metadata(
    body: Mapping[str, Any],
    headers: Mapping[str, str] | None,
    *,
    need_prefix: bool,
    need_tokens: bool,
) -> tuple[str, int]:
    """Share the message walk without computing fields supplied by the caller."""
    prompt = body.get("prompt")
    messages = body.get("messages")
    # Mixed requests use the completion for admission but the chat for affinity.
    completion_tokens = _completion_tokens(prompt) if need_tokens else None
    count_chat = need_tokens and completion_tokens is None
    hash_chat = need_prefix and isinstance(messages, list) and bool(messages)
    parts: list[str] = []
    tokens = completion_tokens if completion_tokens is not None else 1
    if isinstance(messages, list) and (count_chat or hash_chat):
        parts, chat_tokens = _chat_metadata(
            messages, body.get("tools"), need_prefix=hash_chat, need_tokens=count_chat
        )
        if count_chat:
            tokens = chat_tokens

    if not need_prefix:
        return "", tokens
    if not hash_chat and isinstance(prompt, str):
        parts.append(f"p:{prompt[:4096]}")
    elif not hash_chat and isinstance(prompt, list):
        if completion_tokens is not None:  # already validated the whole list
            ids = [str(t) for t in prompt[:1024]]
        else:
            ids = [str(t) for t in prompt[:1024] if isinstance(t, int) and not isinstance(t, bool)]
        parts.append("ids:" + ",".join(ids))

    if not parts:
        session = body.get("session")
        if not session and headers:
            for k, v in headers.items():
                if k.lower() == "x-session-id" and v.strip():
                    session = v.strip()
                    break
        if session:
            parts.append(f"sess:{str(session)[:128]}")

    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8", "replace")).hexdigest()[:16] if parts else ""
    return digest, tokens


def _cached_tokens(reply: Mapping[str, Any]) -> int | None:
    """Per-request evidence only; neither the affinity key nor estimated prompt size proves reuse."""
    usage = reply.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    details = usage.get("prompt_tokens_details")
    cached = details.get("cached_tokens") if isinstance(details, dict) else None
    if cached is None and isinstance(timings := reply.get("timings"), dict):
        cached = timings.get("cache_n")
    if type(cached) is not int or cached < 0:
        return None
    prompt = usage.get("prompt_tokens", cached)
    return cached if type(prompt) is int and cached <= prompt else None


def _cache_frame(event: bytes) -> dict[str, Any]:
    # Leave ordinary delta frames on the byte-for-byte relay path.
    if b'"cached_tokens"' not in event and b'"cache_n"' not in event and b'"error"' not in event:
        return {}
    try:
        frame = json.loads(chat_stream._data(event))
    except (ValueError, RecursionError):
        return {}
    return frame if isinstance(frame, dict) else {}


# ----------------------------------------------------------- health / links --


@dataclass
class _CircuitState:
    failures: int = 0
    opened_until: float = 0.0
    last_error: str = ""
    last_ok_at: float = 0.0
    measured_rtt_ms: float | None = None

    def state(self, now: float) -> Literal["closed", "open", "half_open"]:
        if self.opened_until <= 0.0:
            return "closed"
        return "open" if now < self.opened_until else "half_open"


@dataclass
class _EndpointRuntime:
    healthy: bool = True
    last_probe_at: float = 0.0
    last_link_name: str = ""
    discovered_models: tuple[str, ...] = ()
    vocab_fingerprint: str | None = None
    native_speculation: bool = False
    spec_mechanisms: tuple[str, ...] = ()
    oecp_levels: tuple[int, ...] = ()
    oecp_topology_kind: str = ""
    slots_total: int = 0
    slots_busy: int = 0
    egpu_health: DeviceHealth = field(default_factory=DeviceHealth)
    egpu_sampled_at: float | None = None
    inflight: int = 0
    inflight_tokens: int = 0
    circuit: _CircuitState = field(default_factory=_CircuitState)


class PeerHealthTracker:
    """Thread-safe link & endpoint health tracker with circuit breakers and OECP L0 discovery."""

    def __init__(
        self,
        config: FleetMeshConfig,
        *,
        get_json: GetJson = _default_get_json,
        clock: Clock = time.monotonic,
    ) -> None:
        self.config = config
        self._get_json = get_json
        self._clock = clock
        self._lock = threading.RLock()
        self._egpu_probe_lock = threading.Lock()
        self._link_circuits: dict[tuple[str, str], _CircuitState] = {
            (node.id, link.name): _CircuitState()
            for node in config.nodes
            for link in node.links
        }
        self._forced_offline_links: set[tuple[str, str]] = set()
        self._forced_offline_endpoints: set[str] = set()
        self._endpoints: dict[str, _EndpointRuntime] = {
            ep.id: _EndpointRuntime(
                healthy=True,
                discovered_models=ep.models,
                vocab_fingerprint=ep.vocab_fingerprint,
                native_speculation=ep.native_speculation,
                spec_mechanisms=ep.spec_mechanisms,
            )
            for ep in config.endpoints
        }

    # ---- manual / cable-unplug state controls (also used by tests & watchdogs)

    def set_link_offline(self, node_id: str, link_name: str, offline: bool, *, reason: str = "link unplugged") -> None:
        key = (node_id, link_name)
        with self._lock:
            if key not in self._link_circuits:
                raise KeyError(f"unknown link {node_id}:{link_name}")
            if offline:
                self._forced_offline_links.add(key)
                self._link_circuits[key].last_error = reason
            else:
                self._forced_offline_links.discard(key)
                self._link_circuits[key].failures = 0
                self._link_circuits[key].opened_until = 0.0
                self._link_circuits[key].last_error = ""

    def set_node_offline(self, node_id: str, offline: bool, *, reason: str = "node offline") -> None:
        node = self.config.node(node_id)
        for link in node.links:
            self.set_link_offline(node_id, link.name, offline, reason=reason)

    def set_endpoint_offline(self, endpoint_id: str, offline: bool, *, reason: str = "endpoint offline") -> None:
        with self._lock:
            if endpoint_id not in self._endpoints:
                raise KeyError(f"unknown endpoint {endpoint_id!r}")
            rt = self._endpoints[endpoint_id]
            if offline:
                self._forced_offline_endpoints.add(endpoint_id)
                rt.healthy = False
                rt.circuit.last_error = reason
            else:
                self._forced_offline_endpoints.discard(endpoint_id)
                rt.healthy = True
                rt.circuit.failures = 0
                rt.circuit.opened_until = 0.0
                rt.circuit.last_error = ""

    # ---- circuit breaker updates

    def _backoff_s(self, failures: int) -> float:
        base = self.config.policy.circuit_base_ttl_s
        cap = self.config.policy.circuit_max_ttl_s
        return min(cap, base * (2 ** max(0, failures - 1)))

    def record_link_success(self, node_id: str, link_name: str, rtt_ms: float | None = None) -> None:
        key = (node_id, link_name)
        now = self._clock()
        with self._lock:
            cs = self._link_circuits[key]
            cs.failures = 0
            cs.opened_until = 0.0
            cs.last_error = ""
            cs.last_ok_at = now
            if rtt_ms is not None and math.isfinite(rtt_ms) and rtt_ms >= 0.0:
                cs.measured_rtt_ms = rtt_ms if cs.measured_rtt_ms is None else (0.7 * cs.measured_rtt_ms + 0.3 * rtt_ms)

    def record_link_failure(self, node_id: str, link_name: str, error: str) -> None:
        key = (node_id, link_name)
        now = self._clock()
        with self._lock:
            cs = self._link_circuits[key]
            cs.failures += 1
            cs.last_error = error
            if cs.failures >= self.config.policy.circuit_fail_threshold:
                cs.opened_until = now + self._backoff_s(cs.failures)

    def record_endpoint_success(
        self,
        endpoint_id: str,
        link_name: str,
        rtt_ms: float | None = None,
    ) -> None:
        ep = self.config.endpoint(endpoint_id)
        now = self._clock()
        with self._lock:
            rt = self._endpoints[endpoint_id]
            rt.healthy = True
            rt.last_probe_at = now
            rt.last_link_name = link_name
            rt.circuit.failures = 0
            rt.circuit.opened_until = 0.0
            rt.circuit.last_error = ""
            rt.circuit.last_ok_at = now
            if rtt_ms is not None and math.isfinite(rtt_ms) and rtt_ms >= 0.0:
                rt.circuit.measured_rtt_ms = rtt_ms
        self.record_link_success(ep.node_id, link_name, rtt_ms=rtt_ms)

    def record_endpoint_failure(self, endpoint_id: str, error: str) -> None:
        now = self._clock()
        with self._lock:
            rt = self._endpoints[endpoint_id]
            rt.circuit.failures += 1
            rt.circuit.last_error = error
            if rt.circuit.failures >= self.config.policy.circuit_fail_threshold:
                rt.healthy = False
                rt.circuit.opened_until = now + self._backoff_s(rt.circuit.failures)

    # ---- link selection & live probing

    def effective_link_rtt_ms(self, node_id: str, link: MeshLink) -> float:
        with self._lock:
            cs = self._link_circuits[(node_id, link.name)]
            if cs.measured_rtt_ms is not None:
                return cs.measured_rtt_ms
        return link.rtt_ms

    def candidate_links(self, node_id: str) -> list[MeshLink]:
        """Return currently usable links for `node_id`, ordered best-first (TB4 before 10GbE)."""
        node = self.config.node(node_id)
        now = self._clock()
        ranked: list[tuple[int, int, float, float, MeshLink]] = []
        with self._lock:
            for link in node.links:
                key = (node_id, link.name)
                if key in self._forced_offline_links:
                    continue
                cs = self._link_circuits[key]
                state = cs.state(now)
                if state == "open":
                    continue
                if len(node.links) == 1:
                    return [link]  # e.g. local loopback: eligible, nothing to rank
                half_open_rank = 1 if state == "half_open" else 0
                rtt = cs.measured_rtt_ms if cs.measured_rtt_ms is not None else link.rtt_ms
                ranked.append((half_open_rank, link.effective_priority, rtt, -link.effective_Bps, link))
        ranked.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        return [item[4] for item in ranked]

    def best_link(self, node_id: str) -> MeshLink | None:
        links = self.candidate_links(node_id)
        return links[0] if links else None

    def endpoint_available(self, endpoint_id: str) -> tuple[bool, MeshLink | None, str]:
        ep = self.config.endpoint(endpoint_id)
        now = self._clock()
        with self._lock:
            if endpoint_id in self._forced_offline_endpoints:
                return False, None, f"{endpoint_id} marked offline"
            rt = self._endpoints[endpoint_id]
            ep_state = rt.circuit.state(now)
            if ep_state == "open":
                return False, None, f"{endpoint_id} circuit open ({rt.circuit.last_error or 'unhealthy'})"
        link = self.best_link(ep.node_id)
        if link is None:
            return False, None, f"node {ep.node_id} has no reachable link (TB4/10GbE offline)"
        return True, link, "ok"

    def _apply_oecp_l0(self, rt: _EndpointRuntime, ep: MeshEndpoint, oecp_doc: Mapping[str, Any]) -> None:
        levels = oecp_doc.get("supported_levels")
        if isinstance(levels, list):
            rt.oecp_levels = tuple(int(v) for v in levels if isinstance(v, int) and not isinstance(v, bool))
        models = oecp_doc.get("models")
        if isinstance(models, list):
            for entry in models:
                if not isinstance(entry, Mapping):
                    continue
                mid = str(entry.get("model_id") or "")
                if mid and ep.models and mid not in ep.models and mid not in ep.aliases and len(models) > 1:
                    continue
                tok = entry.get("tokenizer")
                if (isinstance(tok, Mapping) and isinstance(tok.get("vocab_fingerprint"), str)
                        and tok["vocab_fingerprint"]):
                    rt.vocab_fingerprint = tok["vocab_fingerprint"]
                topo = entry.get("state_topology")
                if isinstance(topo, Mapping) and isinstance(topo.get("kind"), str):
                    rt.oecp_topology_kind = topo["kind"]
                feats = entry.get("features")
                if isinstance(feats, Mapping):
                    native = feats.get("native_drafters")
                    if isinstance(native, list) and native:
                        rt.native_speculation = True
                        rt.spec_mechanisms = tuple(dict.fromkeys((*rt.spec_mechanisms, *(str(x) for x in native))))

    def _apply_health_hints(self, rt: _EndpointRuntime, health_doc: Mapping[str, Any]) -> None:
        if health_doc.get("native_speculation") is True:
            rt.native_speculation = True
        mechs = health_doc.get("spec_mechanisms")
        if isinstance(mechs, list) and mechs:
            rt.native_speculation = True
            rt.spec_mechanisms = tuple(dict.fromkeys((*rt.spec_mechanisms, *(str(m) for m in mechs if str(m).strip()))))
        if isinstance(health_doc.get("slots_total"), int):
            rt.slots_total = max(0, int(health_doc["slots_total"]))
        if isinstance(health_doc.get("slots_busy"), int):
            rt.slots_busy = max(0, int(health_doc["slots_busy"]))

    def _health_doc(self, base: str, headers: Mapping[str, str] | None) -> Mapping[str, Any]:
        with suppress(OSError, ValueError, RecursionError):
            doc = self._get_json(f"{base}/health", min(self.config.policy.probe_timeout_s, 0.75), headers)
            if isinstance(doc, Mapping):
                return doc
        return {}

    def probe_endpoint(self, endpoint_id: str, *, force: bool = False) -> tuple[bool, MeshLink | None]:
        """Probe an endpoint across its node's ordered links (TB4 first, then 10GbE).

        Updates link circuit breakers, RTT measurements, `/v1/models`, `/health`,
        and SandRunes/OECP-1.0 L0 discovery (`/.well-known/oecp`).
        """
        ep = self.config.endpoint(endpoint_id)
        now = self._clock()
        with self._lock:
            if endpoint_id in self._forced_offline_endpoints:
                return False, None
            rt = self._endpoints[endpoint_id]
            if not force and rt.last_probe_at > 0.0 and (now - rt.last_probe_at) < self.config.policy.health_ttl_s:
                link = self.best_link(ep.node_id)
                if rt.healthy and link is not None:
                    return True, link

        links = self.candidate_links(ep.node_id)
        if not links:
            with self._lock:
                self._endpoints[endpoint_id].healthy = False
            return False, None

        headers = {"Authorization": ep.authorization} if ep.authorization else None
        timeout_s = self.config.policy.probe_timeout_s
        last_err = "no reachable link"
        failed_links: list[tuple[MeshLink, str, bool]] = []
        same_node_endpoints = sum(1 for other in self.config.endpoints if other.node_id == ep.node_id)
        for link in links:
            base = ep.base_url(link)
            t0 = self._clock()
            try:
                models_doc = self._get_json(f"{base}/v1/models", timeout_s, headers)
                rtt_ms = max(0.01, (self._clock() - t0) * 1000.0)
                data = models_doc.get("data")
                if not isinstance(data, list):
                    raise ValueError("/v1/models data is not a list")
                found_models = tuple(
                    str(item["id"]) for item in data
                    if isinstance(item, Mapping) and isinstance(item.get("id"), str) and item["id"].strip()
                )
            except (OSError, ValueError, urllib.error.URLError) as exc:
                last_err = f"{link.name}: {exc}"
                failed_links.append((link, str(exc), _is_port_refused(exc)))
                continue

            # Another link to the exact same endpoint answered, so earlier failed
            # links on this node are proven unreachable.
            for bad_link, bad_err, _was_refused in failed_links:
                self.record_link_failure(ep.node_id, bad_link.name, bad_err)

            # Best-effort OECP-1.0 L0 + /health metadata (never fails liveness).
            oecp_doc: Mapping[str, Any] | None = None
            for oecp_path in ("/.well-known/oecp", "/v1/oecp/capabilities"):
                try:
                    cand = self._get_json(f"{base}{oecp_path}", min(timeout_s, 0.75), headers)
                    if isinstance(cand, Mapping) and cand.get("oecp_version"):
                        oecp_doc = cand
                        break
                except (OSError, ValueError, urllib.error.URLError):
                    continue
            health_doc = self._health_doc(base, headers)

            self.record_endpoint_success(endpoint_id, link.name, rtt_ms=rtt_ms)
            with self._lock:
                rt = self._endpoints[endpoint_id]
                if found_models:
                    rt.discovered_models = found_models
                if oecp_doc is not None:
                    self._apply_oecp_l0(rt, ep, oecp_doc)
                self._apply_health_hints(rt, health_doc)
                if ep.accelerator and ep.accelerator.external:
                    rt.egpu_health = DeviceHealth.from_health(health_doc)
                    rt.egpu_sampled_at = self._clock()
            return True, link

        for bad_link, bad_err, was_refused in failed_links:
            if not was_refused or same_node_endpoints <= 1:
                self.record_link_failure(ep.node_id, bad_link.name, bad_err)
        self.record_endpoint_failure(endpoint_id, last_err)
        return False, None

    def probe_all(self, *, force: bool = True) -> dict[str, dict[str, Any]]:
        results: dict[str, dict[str, Any]] = {}
        for ep in self.config.endpoints:
            ok, link = self.probe_endpoint(ep.id, force=force)
            results[ep.id] = {
                "healthy": ok,
                "node_id": ep.node_id,
                "active_link": link.name if link else None,
                "active_url": ep.base_url(link) if link else None,
            }
        return results

    def probe_egpu_pool(self, *, force: bool = True) -> dict[str, DeviceHealth]:
        """Read each external device, reusing recent /health hints without touching liveness."""
        devices: dict[str, DeviceHealth] = {}
        policy = self.config.policy
        with self._egpu_probe_lock:
            for ep in self.config.endpoints:
                if not ep.accelerator or not ep.accelerator.external:
                    continue
                with self._lock:
                    rt = self._endpoints[ep.id]
                    when = rt.egpu_sampled_at
                    sample = rt.egpu_health
                if force or when is None or self._clock() - when >= policy.health_ttl_s:
                    _, link, _ = self.endpoint_available(ep.id)
                    sample = DeviceHealth()
                    if link:
                        headers = {"Authorization": ep.authorization} if ep.authorization else None
                        sample = DeviceHealth.from_health(self._health_doc(ep.base_url(link), headers))
                    with self._lock:
                        rt.egpu_health = sample
                        rt.egpu_sampled_at = self._clock()
                key = f"{ep.node_id}/{ep.accelerator.id}"
                devices[key] = devices[key].combine(sample) if key in devices else sample
        return devices

    # ---- inflight accounting

    def acquire_slot(self, endpoint_id: str, prompt_tokens: int) -> None:
        threshold = self.config.policy.egpu_thermal_threshold
        if threshold is not None and (reason := thermal_rejection(self.probe_egpu_pool(force=False), threshold)):
            raise MeshError(503, reason)
        with self._lock:
            rt = self._endpoints[endpoint_id]
            rt.inflight += 1
            rt.inflight_tokens += max(0, prompt_tokens)
            active = sum(
                self._endpoints[ep.id].inflight > 0 for ep in self.config.endpoints
                if ep.accelerator and ep.accelerator.external
            )
        # Mesh spillover does not halve the local chat ceiling.
        SlotAdmission(active).emit(endpoint_id)

    def release_slot(self, endpoint_id: str, prompt_tokens: int) -> None:
        with self._lock:
            rt = self._endpoints[endpoint_id]
            rt.inflight = max(0, rt.inflight - 1)
            rt.inflight_tokens = max(0, rt.inflight_tokens - max(0, prompt_tokens))

    def runtime(self, endpoint_id: str) -> _EndpointRuntime:
        with self._lock:
            return self._endpoints[endpoint_id]

    def snapshot(self) -> dict[str, Any]:
        now = self._clock()
        with self._lock:
            nodes_out: dict[str, Any] = {}
            for node in self.config.nodes:
                links_out = []
                for link in node.links:
                    key = (node.id, link.name)
                    cs = self._link_circuits[key]
                    forced = key in self._forced_offline_links
                    links_out.append({
                        **link.as_dict(),
                        "state": "offline" if forced else cs.state(now),
                        "failures": cs.failures,
                        "measured_rtt_ms": round(cs.measured_rtt_ms, 3) if cs.measured_rtt_ms is not None else None,
                        "last_error": cs.last_error or None,
                    })
                active = self.best_link(node.id)
                nodes_out[node.id] = {
                    "role": node.role,
                    "local": node.local,
                    "chip": node.chip,
                    "ram_gib": round(node.ram_bytes / _GIB, 1),
                    "active_link": active.name if active else None,
                    "links": links_out,
                }
            eps_out: dict[str, Any] = {}
            for ep in self.config.endpoints:
                rt = self._endpoints[ep.id]
                ok, link, reason = self.endpoint_available(ep.id)
                eps_out[ep.id] = {
                    "node_id": ep.node_id,
                    "family": ep.family,
                    "models": list(ep.models),
                    "aliases": list(ep.aliases),
                    "roles": sorted(ep.roles),
                    "accelerator": ep.accelerator.as_dict() if ep.accelerator else None,
                    "egpu_health": asdict(rt.egpu_health) if ep.accelerator and ep.accelerator.external else None,
                    "available": ok,
                    "reason": reason,
                    "active_link": link.name if link else None,
                    "active_url": ep.base_url(link) if link else None,
                    "inflight": rt.inflight,
                    "max_inflight": ep.max_inflight,
                    "spillover_inflight": ep.spillover_inflight,
                    "inflight_tokens": rt.inflight_tokens,
                    "max_inflight_tokens": ep.max_inflight_tokens,
                    "spillover_tokens": ep.spillover_tokens,
                    "vocab_fingerprint": rt.vocab_fingerprint,
                    "native_speculation": rt.native_speculation,
                    "spec_mechanisms": list(rt.spec_mechanisms),
                    "oecp_levels": list(rt.oecp_levels),
                    "oecp_topology_kind": rt.oecp_topology_kind or None,
                    "circuit_state": "offline" if ep.id in self._forced_offline_endpoints else rt.circuit.state(now),
                    "last_error": rt.circuit.last_error or None,
                }
        return {"nodes": nodes_out, "endpoints": eps_out}


# ----------------------------------------------------------- decisions/plan --


@dataclass(frozen=True)
class MeshCandidate:
    endpoint: MeshEndpoint
    node: MeshNode
    link: MeshLink
    url: str
    wire_model: str
    score: float
    is_spillover: bool
    prefix_hit: bool
    effective_rtt_ms: float
    effective_Bps: float
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "endpoint_id": self.endpoint.id,
            "node_id": self.node.id,
            "local": self.node.local,
            "link": self.link.name,
            "link_kind": self.link.kind,
            "url": self.url,
            "wire_model": self.wire_model,
            "score": round(self.score, 3),
            "is_spillover": self.is_spillover,
            "prefix_hit": self.prefix_hit,
            "effective_rtt_ms": round(self.effective_rtt_ms, 3),
            "effective_Bps": round(self.effective_Bps, 1),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class MeshRoutePlan:
    requested_model: str
    prefix_hash: str
    priority: int
    prompt_tokens: int
    candidates: tuple[MeshCandidate, ...]
    unavailable: tuple[str, ...]

    @property
    def chosen(self) -> MeshCandidate:
        return self.candidates[0]

    def as_dict(self) -> dict[str, Any]:
        return {
            "requested_model": self.requested_model,
            "prefix_hash": self.prefix_hash,
            "priority": self.priority,
            "prompt_tokens": self.prompt_tokens,
            "chosen": self.chosen.as_dict() if self.candidates else None,
            "candidates": [c.as_dict() for c in self.candidates],
            "unavailable": list(self.unavailable),
        }


@dataclass(frozen=True)
class DrafterPlan:
    active: bool
    target_endpoint_id: str
    draft_endpoint_id: str | None
    draft_node_id: str | None
    draft_accelerator: str | None
    link_name: str | None
    link_kind: str | None
    link_rtt_ms: float | None
    link_Bps: float | None
    draft_url: str | None
    verify_url: str | None
    break_even_acceptance: float | None
    fallback_mode: str
    reason: str
    rejected: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class MeshError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


# --------------------------------------------------------------- router core --


class FleetMeshRouter:
    """Multi-node NeuralSplice Fleet Mesh router with TB4/10GbE failover,
    prefix affinity, concurrent chat spillover, and peer drafter offloading."""

    def __init__(
        self,
        config: FleetMeshConfig,
        *,
        health: PeerHealthTracker | None = None,
        get_json: GetJson = _default_get_json,
        clock: Clock = time.monotonic,
        npu_router: Any = None,
        npu_tier_endpoints: Mapping[str, str] | None = None,
        npu_multimodal: Any = None,
        npu_kv_compactor: Any = None,
        npu_tree_pruner: Any = None,
        npu_watchdog: Any = None,
        npu_thinking_budget: Any = None,
        npu_shield: Any = None,
        npu_egress_shield: Any = None,
        npu_cache: Any = None,
        npu_tool_pruner: Any = None,
        npu_turn_compactor: Any = None,
        npu_anti_spiral: Any = None,
    ) -> None:
        self.config = config
        self._clock = clock
        self.health = health or PeerHealthTracker(config, get_json=get_json, clock=clock)
        self.npu_router = npu_router
        self.npu_tier_endpoints = dict(npu_tier_endpoints) if npu_tier_endpoints is not None else None
        self.npu_multimodal = npu_multimodal
        self.npu_kv_compactor = npu_kv_compactor
        self.npu_tree_pruner = npu_tree_pruner
        self.npu_watchdog = npu_watchdog
        self.npu_thinking_budget = npu_thinking_budget
        self.npu_shield = npu_shield
        self.npu_egress_shield = npu_egress_shield
        self.npu_cache = npu_cache
        self.npu_tool_pruner = npu_tool_pruner
        self.npu_turn_compactor = npu_turn_compactor
        self.npu_anti_spiral = npu_anti_spiral
        self._ondemand_kv: Any = None
        self._ondemand_pruner: Any = None
        self._ondemand_tool_pruner: Any = None
        self._ondemand_turn_compactor: Any = None
        self._ondemand_egress_shield: Any = None
        self._ondemand_anti_spiral: Any = None
        self._npu_env: dict[str, str] | None = None
        self._lock = threading.RLock()
        # Bounded LRU: (prefix_hash, model_key) -> (endpoint_id, expires_at)
        self._prefix_affinity: OrderedDict[tuple[str, str], tuple[str, float]] = OrderedDict()
        self._cache = {"prefix_hits": 0, "prefix_tokens_reused": 0}
        self._stats: dict[str, int] = {
            "requests": 0,
            "local_routed": 0,
            "remote_routed": 0,
            "spillovers": 0,
            "oversized_routed": 0,
            "link_failovers": 0,
            "node_failovers": 0,
            "prefix_hits": 0,
            "prefix_misses": 0,
            "drafter_offloads": 0,
            "drafter_fallbacks": 0,
            "errors": 0,
        }

    @classmethod
    def from_env_defaults(
        cls,
        config: FleetMeshConfig,
        *,
        env: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> FleetMeshRouter:
        """Construct a ``FleetMeshRouter`` wired to any ``SPLICE_NPU_*`` env vars that are set.

        When no ``SPLICE_NPU_*`` environment variables are present, all NPU
        components stay ``None`` (zero behavior change).
        """
        source = os.environ if env is None else env
        init_kwargs = dict(kwargs)
        # Check env flags with pure stdlib BEFORE lazily importing numpy-backed NPU modules.
        if (
            "npu_router" not in init_kwargs
            and str(source.get("SPLICE_NPU_ROUTER", "") or "").strip().lower() in _HEADER_TRUE
        ):
            from hccomposer.npu_router import NpuFleetRouter

            npu_router = NpuFleetRouter.from_env(source)
            if npu_router is not None:
                init_kwargs["npu_router"] = npu_router
        if (
            "npu_tier_endpoints" not in init_kwargs
            and str(source.get("SPLICE_NPU_TIER_ENDPOINTS", "") or "").strip()
        ):
            from hccomposer.npu_router import parse_npu_tier_endpoints

            tier_eps = parse_npu_tier_endpoints(source)
            if tier_eps is not None:
                init_kwargs["npu_tier_endpoints"] = tier_eps
        if "npu_multimodal" not in init_kwargs:
            mm_hub = str(source.get("SPLICE_NPU_MULTIMODAL_HUB", "") or "").strip()
            mm_flag = str(source.get("SPLICE_NPU_MULTIMODAL", "") or "").strip().lower()
            if mm_hub and mm_hub.lower() not in _DISABLED_ENV:
                from hccomposer.npu_multimodal import NpuMultimodalPreSplice

                init_kwargs["npu_multimodal"] = NpuMultimodalPreSplice.from_env(source)
            elif mm_flag in _HEADER_TRUE:
                from hccomposer.npu_multimodal import DEFAULT_HUB_URL, NpuMultimodalPreSplice

                hub_url = str(source.get("SPLICE_NPU_HUB_URL", "") or "").strip() or DEFAULT_HUB_URL
                init_kwargs["npu_multimodal"] = NpuMultimodalPreSplice(hub_url=hub_url, enabled=True)
        if (
            "npu_kv_compactor" not in init_kwargs
            and str(source.get("SPLICE_NPU_KV_EVICT", "") or "").strip().lower() in _HEADER_TRUE
        ):
            from hccomposer.npu_control import NpuSparseKvCompactor

            kv_comp = NpuSparseKvCompactor.from_env(source)
            if kv_comp is not None:
                init_kwargs["npu_kv_compactor"] = kv_comp
        if (
            "npu_tree_pruner" not in init_kwargs
            and str(source.get("SPLICE_NPU_TREE_PRUNER", "") or "").strip().lower() in _HEADER_TRUE
        ):
            from hccomposer.npu_control import NpuTreePrunerClient

            pruner = NpuTreePrunerClient.from_env(source)
            if pruner is not None:
                init_kwargs["npu_tree_pruner"] = pruner
        if (
            "npu_watchdog" not in init_kwargs
            and str(source.get("SPLICE_NPU_WATCHDOG", "") or "").strip().lower() in _HEADER_TRUE
        ):
            from hccomposer.npu_control import NpuStreamWatchdog

            wd = NpuStreamWatchdog.from_env(source)
            if wd is not None:
                init_kwargs["npu_watchdog"] = wd
        if (
            "npu_thinking_budget" not in init_kwargs
            and str(source.get("SPLICE_NPU_THINKING_BUDGET", "") or "").strip().lower() in _HEADER_TRUE
        ):
            from hccomposer.npu_thinking import NpuThinkingBudgetPredictor

            tb = NpuThinkingBudgetPredictor.from_env(source)
            if tb is not None:
                init_kwargs["npu_thinking_budget"] = tb
        if (
            "npu_shield" not in init_kwargs
            and str(source.get("SPLICE_NPU_SHIELD", "") or "").strip().lower() in _HEADER_TRUE
        ):
            from hccomposer.npu_shield import NpuPromptShield

            shield = NpuPromptShield.from_env(source)
            if shield is not None:
                init_kwargs["npu_shield"] = shield
        if (
            "npu_egress_shield" not in init_kwargs
            and str(source.get("SPLICE_NPU_EGRESS_SHIELD", "") or "").strip().lower() in _HEADER_TRUE
        ):
            from hccomposer.npu_egress_shield import NpuEgressShield

            egress_shield = NpuEgressShield.from_env(source)
            if egress_shield is not None:
                init_kwargs["npu_egress_shield"] = egress_shield
        if (
            "npu_cache" not in init_kwargs
            and str(source.get("SPLICE_NPU_CACHE", "") or "").strip().lower() in _HEADER_TRUE
        ):
            from hccomposer.npu_cache import NpuSemanticResponseCache

            cache = NpuSemanticResponseCache.from_env(source)
            if cache is not None:
                init_kwargs["npu_cache"] = cache
        if (
            "npu_tool_pruner" not in init_kwargs
            and str(source.get("SPLICE_NPU_TOOL_PRUNE", "") or "").strip().lower() in _HEADER_TRUE
        ):
            from hccomposer.npu_tool_pruner import NpuToolSetPruner

            tool_pruner = NpuToolSetPruner.from_env(source)
            if tool_pruner is not None:
                init_kwargs["npu_tool_pruner"] = tool_pruner
        if (
            "npu_turn_compactor" not in init_kwargs
            and str(source.get("SPLICE_NPU_TURN_COMPACT", "") or "").strip().lower() in _HEADER_TRUE
        ):
            from hccomposer.npu_turn_compactor import NpuTurnCompactor

            turn_compactor = NpuTurnCompactor.from_env(source)
            if turn_compactor is not None:
                init_kwargs["npu_turn_compactor"] = turn_compactor
        if (
            "npu_anti_spiral" not in init_kwargs
            and str(source.get("SPLICE_NPU_ANTI_SPIRAL", "") or "").strip().lower() in _HEADER_TRUE
        ):
            from hccomposer.npu_anti_spiral import NpuAntiSpiralSampler

            anti_spiral = NpuAntiSpiralSampler.from_env(source)
            if anti_spiral is not None:
                init_kwargs["npu_anti_spiral"] = anti_spiral
        router = cls(config, **init_kwargs)
        if env is not None:
            router._npu_env = {
                str(k): str(v)
                for k, v in env.items()
                if str(k).startswith(("SPLICE_NPU_", "SPLICE_HAILO_"))
            }
        return router

    @classmethod
    def from_file(cls, path: Path, **kwargs: Any) -> FleetMeshRouter:
        return cls.from_env_defaults(FleetMeshConfig.load(path), **kwargs)

    # ---- prefix affinity LRU

    def _lookup_prefix_endpoint(self, prefix_hash: str, model_key: str) -> str | None:
        if not prefix_hash:
            return None
        key = (prefix_hash, model_key)
        now = self._clock()
        with self._lock:
            entry = self._prefix_affinity.get(key)
            if entry is None:
                return None
            ep_id, expires_at = entry
            if expires_at <= now:
                del self._prefix_affinity[key]
                return None
            self._prefix_affinity.move_to_end(key)
            return ep_id

    def _record_prefix_endpoint(self, prefix_hash: str, model_key: str, endpoint_id: str) -> None:
        if not prefix_hash:
            return
        key = (prefix_hash, model_key)
        expires_at = self._clock() + self.config.policy.prefix_affinity_ttl_s
        with self._lock:
            self._prefix_affinity[key] = (endpoint_id, expires_at)
            self._prefix_affinity.move_to_end(key)
            max_entries = self.config.policy.prefix_affinity_max_entries
            while len(self._prefix_affinity) > max_entries:
                self._prefix_affinity.popitem(last=False)

    # ---- routing decision

    def _matching_endpoints(self, requested_model: str, *, include_drafters: bool = False) -> list[MeshEndpoint]:
        auto = not requested_model or requested_model in AUTO_MODELS
        roles = _INFERENCE_ROLES if include_drafters else _CHAT_ROLES
        return [
            ep for ep in self.config.endpoints
            if not roles.isdisjoint(ep.roles) and (auto or ep.serves_model(requested_model))
        ]

    def _local_busy_for_model(self, matched: Sequence[MeshEndpoint], prompt_tokens: int) -> tuple[bool, bool]:
        """Return (any_local_serving, local_should_spillover, local_has_interactive_pressure)."""
        local_eps = [ep for ep in matched if self.config.node(ep.node_id).local]
        if not local_eps:
            return False, False
        spill = True
        any_available = False
        for ep in local_eps:
            ok, _link, _reason = self.health.endpoint_available(ep.id)
            if not ok:
                continue
            any_available = True
            rt = self.health.runtime(ep.id)
            under_slots = rt.inflight < ep.spillover_inflight
            under_tokens = (rt.inflight == 0) or (rt.inflight_tokens + prompt_tokens <= ep.spillover_tokens)
            if under_slots and under_tokens:
                spill = False
                break
        return any_available, (any_available and spill)

    def plan_route(
        self,
        body: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None = None,
        prefix_hash: str | None = None,
        prompt_tokens: int | None = None,
        priority: int | None = None,
    ) -> MeshRoutePlan:
        """Compute an ordered, latency/bandwidth/affinity/spillover-scored route plan."""
        requested_model = str(body.get("model") or "splice").strip()
        matched = self._matching_endpoints(requested_model)
        if not matched:
            raise MeshError(404, f"no mesh endpoint serves model {requested_model!r}")

        if body.get("cache_prompt") is False:
            prefix_hash = ""
        p_hash, p_tokens = _prompt_metadata(
            body, headers, need_prefix=prefix_hash is None, need_tokens=prompt_tokens is None
        )
        if prefix_hash is not None:
            p_hash = prefix_hash
        if prompt_tokens is not None:
            p_tokens = max(1, int(prompt_tokens))
        prio = parse_priority(headers, body) if priority is None else max(0, min(3, int(priority)))
        model_key = "auto" if requested_model in AUTO_MODELS else requested_model
        warm_ep_id = self._lookup_prefix_endpoint(p_hash, model_key)

        policy = self.config.policy
        local_available, local_spilling = self._local_busy_for_model(matched, p_tokens)

        candidates: list[MeshCandidate] = []
        unavailable: list[str] = []

        for ep in matched:
            ok, link, reason = self.health.endpoint_available(ep.id)
            if not ok or link is None:
                unavailable.append(f"{ep.id}: {reason}")
                continue
            node = self.config.node(ep.node_id)
            rt = self.health.runtime(ep.id)
            rtt_ms = self.health.effective_link_rtt_ms(node.id, link)
            eff_Bps = link.effective_Bps

            score = 100.0 + ep.weight_preference
            reasons: list[str] = []
            is_spillover = False

            # Capacity & spillover scoring.
            at_hard_slot_cap = rt.inflight >= ep.max_inflight
            at_hard_token_cap = rt.inflight > 0 and (rt.inflight_tokens + p_tokens) > ep.max_inflight_tokens
            over_soft_spill = (
                rt.inflight >= ep.spillover_inflight
                or (rt.inflight > 0 and (rt.inflight_tokens + p_tokens) > ep.spillover_tokens)
            )

            if node.local:
                if over_soft_spill or at_hard_slot_cap or at_hard_token_cap:
                    score -= policy.spillover_penalty_when_busy
                    reasons.append(
                        f"local_busy(inflight={rt.inflight}/{ep.spillover_inflight},"
                        f"tok={rt.inflight_tokens + p_tokens}/{ep.spillover_tokens})"
                    )
                else:
                    score += policy.local_preference_bonus
                    reasons.append("local_primary")
            else:
                if local_spilling and ("spillover" in ep.roles or "chat" in ep.roles):
                    is_spillover = True
                    score += 20.0
                    reasons.append("concurrent_spillover")
                elif not local_available and "oversized" in ep.roles:
                    reasons.append("peer_oversized")
                elif not local_available:
                    reasons.append("peer_only")

                # Steer background/batch traffic onto healthy peers when local already holds work.
                if prio >= 2 and local_available:
                    local_inflight = sum(
                        self.health.runtime(lep.id).inflight
                        for lep in matched
                        if self.config.node(lep.node_id).local
                    )
                    if local_inflight > 0:
                        score += policy.background_remote_bonus
                        is_spillover = True
                        reasons.append(f"priority_steer(p{prio})")

            # Penalize hard saturation on any endpoint so another healthy peer wins.
            if at_hard_slot_cap:
                score -= 90.0
                reasons.append(f"slot_saturated({rt.inflight}/{ep.max_inflight})")
            if at_hard_token_cap:
                score -= 90.0
                reasons.append(f"kv_budget_saturated({rt.inflight_tokens + p_tokens}/{ep.max_inflight_tokens})")

            # Free-headroom gradient so multiple peers load-balance cleanly.
            free_frac = max(0.0, (ep.max_inflight - rt.inflight) / ep.max_inflight)
            score += 12.0 * free_frac

            # Prompt exceeds endpoint context limit -> penalize heavily.
            if p_tokens > ep.max_context_tokens:
                score -= 80.0
                reasons.append(f"exceeds_ctx({p_tokens}>{ep.max_context_tokens})")

            prefix_hit = warm_ep_id == ep.id and p_tokens <= ep.max_context_tokens
            if prefix_hit and (at_hard_slot_cap or at_hard_token_cap or (node.local and over_soft_spill)):
                prefix_hit = False
                reasons.append("prefix_affinity_deferred_busy")
            if prefix_hit:
                score += policy.prefix_affinity_bonus
                reasons.append("prefix_affinity_hit")

            # Link latency & bandwidth scoring (favors loopback > TB4 > 10GbE > LAN > Tailnet).
            link_bw_gbps = (eff_Bps * 8.0) / 1e9
            bw_bonus = min(14.0, math.log2(max(1.0, link_bw_gbps + 1.0)) * 3.0)
            rtt_penalty = min(25.0, rtt_ms * 2.5)
            prio_penalty = link.effective_priority * 0.15
            score += bw_bonus - rtt_penalty - prio_penalty
            reasons.append(f"link:{link.name}({link.kind},{rtt_ms:.2f}ms,{link_bw_gbps:.1f}Gb/s)")

            candidates.append(
                MeshCandidate(
                    endpoint=ep,
                    node=node,
                    link=link,
                    url=ep.base_url(link),
                    wire_model=ep.wire_model_for(requested_model),
                    score=score,
                    is_spillover=is_spillover,
                    prefix_hit=prefix_hit,
                    effective_rtt_ms=rtt_ms,
                    effective_Bps=eff_Bps,
                    reasons=tuple(reasons),
                )
            )

        if not candidates:
            detail = "; ".join(unavailable) if unavailable else "no endpoints configured"
            raise MeshError(503, f"no healthy mesh endpoint for {requested_model!r}: {detail}")

        # For a long prefill, rank a usable owner ahead of even a lower-latency cold link.
        pin = p_tokens >= _PIN_PREFIX_TOKENS and policy.prefix_affinity_bonus > 0
        candidates.sort(key=lambda c: (not (pin and c.prefix_hit), -c.score, c.effective_rtt_ms, c.endpoint.id))
        return MeshRoutePlan(
            requested_model=requested_model,
            prefix_hash=p_hash,
            priority=prio,
            prompt_tokens=p_tokens,
            candidates=tuple(candidates),
            unavailable=tuple(unavailable),
        )

    # ---- speculative drafter offloading (M2 Max / RX 9070 eGPU)

    def plan_drafter_offload(
        self,
        target_endpoint_id: str | None = None,
        *,
        prompt_tokens: int = 2048,
        output_tokens: int = 128,
        allow_unverified_vocab: bool = False,
    ) -> DrafterPlan:
        """Select a peer speculative drafter (preferring RX 9070 eGPU, then M2 Max unified).

        Fails closed to `target-only` when:
        - target advertises `native_speculation` (zero double-speculation),
        - no remote drafter is healthy/reachable (M2/TB4 unplugged/offline),
        - OECP-1.0 vocab fingerprint is missing/mismatched,
        - active link RTT exceeds `max_draft_rtt_ms` or bandwidth is below floor, or
        - `hccomposer.planner.SpecFabric` break-even acceptance exceeds threshold.
        """
        if target_endpoint_id is None:
            local_chat = [
                ep for ep in self.config.endpoints
                if self.config.node(ep.node_id).local and "chat" in ep.roles
            ]
            if not local_chat:
                raise MeshError(404, "no local primary target endpoint configured")
            target = local_chat[0]
        else:
            target = self.config.endpoint(target_endpoint_id)

        target_ok, target_link, target_reason = self.health.endpoint_available(target.id)
        verify_url = target.base_url(target_link) if target_ok and target_link is not None else None
        target_rt = self.health.runtime(target.id)
        policy = self.config.policy

        def _fallback(reason: str, rejected: Sequence[str] = ()) -> DrafterPlan:
            with self._lock:
                self._stats["drafter_fallbacks"] += 1
            return DrafterPlan(
                active=False,
                target_endpoint_id=target.id,
                draft_endpoint_id=None,
                draft_node_id=None,
                draft_accelerator=None,
                link_name=None,
                link_kind=None,
                link_rtt_ms=None,
                link_Bps=None,
                draft_url=None,
                verify_url=verify_url,
                break_even_acceptance=None,
                fallback_mode="target-only",
                reason=reason,
                rejected=tuple(rejected),
            )

        if not target_ok or target_link is None:
            return _fallback(f"target {target.id} unavailable: {target_reason}")

        if (target.native_speculation or target_rt.native_speculation
                or target.spec_mechanisms or target_rt.spec_mechanisms):
            mechs = "/".join(dict.fromkeys((*target.spec_mechanisms, *target_rt.spec_mechanisms))) or "native"
            return _fallback(f"delegate_native_speculation: target {target.id} runs native {mechs}")

        target_fp = target_rt.vocab_fingerprint or target.vocab_fingerprint
        drafters = [ep for ep in self.config.endpoints if ep.id != target.id and "drafter" in ep.roles]
        if not drafters:
            return _fallback("no drafter endpoints configured")

        rejected: list[str] = []
        eligible: list[tuple[tuple[int, int, float, float], MeshEndpoint, MeshLink, float, float | None]] = []

        for draft in drafters:
            ok, link, reason = self.health.endpoint_available(draft.id)
            if not ok or link is None:
                rejected.append(f"{draft.id}: {reason}")
                continue

            draft_rt = self.health.runtime(draft.id)
            if draft_rt.inflight >= draft.max_inflight:
                rejected.append(f"{draft.id}: drafter saturated ({draft_rt.inflight}/{draft.max_inflight})")
                continue

            draft_fp = draft_rt.vocab_fingerprint or draft.vocab_fingerprint
            if not allow_unverified_vocab:
                if not target_fp or not draft_fp:
                    rejected.append(f"{draft.id}: missing OECP vocab_fingerprint (fail-closed)")
                    continue
                if draft_fp != target_fp:
                    rejected.append(f"{draft.id}: vocab_mismatch ({draft_fp} != {target_fp})")
                    continue
            elif target_fp and draft_fp and draft_fp != target_fp:
                rejected.append(f"{draft.id}: vocab_mismatch ({draft_fp} != {target_fp})")
                continue

            node = self.config.node(draft.node_id)
            rtt_ms = self.health.effective_link_rtt_ms(node.id, link)
            if rtt_ms > policy.max_draft_rtt_ms:
                rejected.append(
                    f"{draft.id}: link {link.name} rtt {rtt_ms:.2f}ms exceeds "
                    f"max_draft_rtt_ms {policy.max_draft_rtt_ms:.2f}ms"
                )
                continue
            if link.effective_Bps < policy.min_draft_bandwidth_Bps:
                rejected.append(
                    f"{draft.id}: link {link.name} goodput {link.effective_Bps / 1e6:.1f}MB/s below floor"
                )
                continue

            break_even: float | None = None
            if draft.cost is not None and target.cost is not None:
                if draft.cost.decode(prompt_tokens) >= target.cost.decode(prompt_tokens):
                    rejected.append(f"{draft.id}: drafter not faster than target at ctx={prompt_tokens}")
                    continue
                mode = SpecFabric(
                    draft.cost,
                    target.cost,
                    link.to_link_cost(rtt_ms_override=rtt_ms),
                    policy.draft_acceptance_assume,
                    "batched",
                    round_overhead_s=policy.draft_round_overhead_s,
                )
                break_even = specfabric_break_even_acceptance(mode, Request(prompt_tokens, output_tokens))
                if break_even is None or break_even > (policy.draft_acceptance_assume - policy.draft_margin):
                    be_txt = "none" if break_even is None else f"{break_even:.3f}"
                    rejected.append(
                        f"{draft.id}: link {link.name} break-even acceptance {be_txt} > "
                        f"{policy.draft_acceptance_assume - policy.draft_margin:.3f}"
                    )
                    continue

            # Ranking: prefer remote non-contending accelerator, prefer external eGPU (RX 9070) if enabled,
            # then lowest link priority & RTT.
            same_node_penalty = 1 if draft.node_id == target.node_id else 0
            egpu_rank = 0 if (policy.prefer_egpu_drafter and draft.accelerator and draft.accelerator.external) else 1
            rank = (same_node_penalty, egpu_rank, float(link.effective_priority), rtt_ms)
            eligible.append((rank, draft, link, rtt_ms, break_even))

        if not eligible:
            return _fallback(
                "no eligible peer drafter reachable; falling back to target-only",
                rejected=rejected,
            )

        eligible.sort(key=lambda item: item[0])
        _, best_draft, best_link, best_rtt, best_be = eligible[0]
        with self._lock:
            self._stats["drafter_offloads"] += 1
        return DrafterPlan(
            active=True,
            target_endpoint_id=target.id,
            draft_endpoint_id=best_draft.id,
            draft_node_id=best_draft.node_id,
            draft_accelerator=best_draft.accelerator.device_name if best_draft.accelerator else None,
            link_name=best_link.name,
            link_kind=best_link.kind,
            link_rtt_ms=round(best_rtt, 3),
            link_Bps=round(best_link.effective_Bps, 1),
            draft_url=best_draft.base_url(best_link),
            verify_url=verify_url,
            break_even_acceptance=round(best_be, 4) if best_be is not None else None,
            fallback_mode="target-only",
            reason=(
                f"offloading speculative drafting to {best_draft.id} on {best_draft.node_id} "
                f"via {best_link.name} ({best_link.kind}, {best_rtt:.2f}ms RTT)"
            ),
            rejected=tuple(rejected),
        )

    # ---- HTTP execution with pre-first-byte multi-path + multi-node failover

    def _attempt_order(self, plan: MeshRoutePlan) -> list[tuple[MeshCandidate, MeshLink]]:
        """Expand each candidate across its node's backup links (e.g. TB4 -> 10GbE)
        before failing over to the next candidate endpoint."""
        attempts: list[tuple[MeshCandidate, MeshLink]] = []
        for cand in plan.candidates:
            links = self.health.candidate_links(cand.node.id)
            ordered_links = [cand.link, *(lk for lk in links if lk.name != cand.link.name)]
            for lk in ordered_links:
                attempts.append((cand, lk))
        return attempts

    def _forward_headers(self, ep: MeshEndpoint, headers: Mapping[str, str] | None) -> dict[str, str]:
        out: dict[str, str] = {"Content-Type": "application/json"}
        if headers:
            out.update(augur.forward_session_headers(headers))
            for k, v in headers.items():
                if k.lower() in ("x-darkhorse-priority", "x-splice-priority") and v.strip():
                    out["X-Darkhorse-Priority"] = v.strip()
        if ep.authorization and "Authorization" not in out:
            out["Authorization"] = ep.authorization
        return out

    def _open_upstream(
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str],
        timeout_s: float,
    ) -> http.client.HTTPResponse:
        parsed = urllib.parse.urlsplit(url)
        conn_cls = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        conn = conn_cls(parsed.hostname or "127.0.0.1", port, timeout=timeout_s)
        try:
            conn.connect()
            if conn.sock is not None:
                with suppress(OSError):
                    conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            path = parsed.path or "/"
            if parsed.query:
                path = f"{path}?{parsed.query}"
            raw = json.dumps(payload).encode("utf-8")
            hdrs = {**headers, "Content-Length": str(len(raw)), "Connection": "close"}
            conn.request("POST", path, body=raw, headers=hdrs)
            resp = conn.getresponse()
        except Exception:
            conn.close()
            raise
        if resp.status >= 400:
            err_body = resp.read(4096).decode("utf-8", "replace")
            resp.close()
            conn.close()
            raise MeshError(resp.status, f"{url}: HTTP {resp.status}: {err_body[:200]}")
        # Keep the connection attached to the response so resp.close() tears down the socket.
        resp._mesh_conn = conn  # type: ignore[attr-defined]
        return resp

    @staticmethod
    def _close_upstream(resp: http.client.HTTPResponse) -> None:
        try:
            resp.close()
        finally:
            conn = getattr(resp, "_mesh_conn", None)
            if conn is not None:
                conn.close()

    def _record_prefix(self, plan: MeshRoutePlan, cand: MeshCandidate, cached: int | None) -> None:
        model_key = "auto" if plan.requested_model in AUTO_MODELS else plan.requested_model
        with self._lock:
            self._record_prefix_endpoint(plan.prefix_hash, model_key, cand.endpoint.id)
            if plan.prefix_hash:
                self._stats["prefix_hits" if cand.prefix_hit else "prefix_misses"] += 1
            if cached:
                self._cache["prefix_hits"] += 1
                self._cache["prefix_tokens_reused"] += cached

    def _record_routed(
        self,
        cand: MeshCandidate,
        link: MeshLink,
        *,
        link_failovers: int,
        node_failovers: int,
    ) -> None:
        # Only probes measure link RTT. A generation includes prefill and possibly the entire decode.
        self.health.record_endpoint_success(cand.endpoint.id, link.name)
        with self._lock:
            self._stats["requests"] += 1
            if cand.node.local:
                self._stats["local_routed"] += 1
            else:
                self._stats["remote_routed"] += 1
            if cand.is_spillover:
                self._stats["spillovers"] += 1
            if "oversized" in cand.endpoint.roles and not cand.node.local and not cand.is_spillover:
                self._stats["oversized_routed"] += 1
            self._stats["link_failovers"] += link_failovers
            self._stats["node_failovers"] += node_failovers

    def _classify_failure(
        self,
        cand: MeshCandidate,
        link: MeshLink,
        exc: Exception,
    ) -> tuple[bool, bool, int, str]:
        """Return (retryable, is_link_failure, http_status, detail)."""
        if isinstance(exc, MeshError):
            # 4xx client errors are not infrastructure failovers.
            if 400 <= exc.status < 500 and exc.status != 429:
                return False, False, exc.status, str(exc)
            return True, False, exc.status, str(exc)
        # Network/socket/timeout errors implicate the link first; if another link
        # on the same node works, the endpoint itself stays healthy.
        return True, True, 502, f"{type(exc).__name__}: {exc}"

    def _get_kv_compactor(self) -> Any:
        if self.npu_kv_compactor is not None:
            return self.npu_kv_compactor
        with self._lock:
            if self._ondemand_kv is None:
                from hccomposer.npu_control import NpuSparseKvCompactor

                sock = os.environ.get("SPLICE_HAILO_HUB_SOCK", "/tmp/hailo-hub.sock")
                self._ondemand_kv = NpuSparseKvCompactor(hub_sock=sock, enabled=True)
            return self._ondemand_kv

    def _get_tree_pruner(self) -> Any:
        if self.npu_tree_pruner is not None:
            return self.npu_tree_pruner
        with self._lock:
            if self._ondemand_pruner is None:
                from hccomposer.npu_control import NpuTreePrunerClient

                sock = os.environ.get("SPLICE_HAILO_HUB_SOCK", "/tmp/hailo-hub.sock")
                self._ondemand_pruner = NpuTreePrunerClient(hub_sock=sock, enabled=True)
            return self._ondemand_pruner

    def _get_tool_pruner(self) -> Any:
        if self.npu_tool_pruner is not None:
            return self.npu_tool_pruner
        with self._lock:
            if self._ondemand_tool_pruner is None:
                from hccomposer.npu_tool_pruner import NpuToolSetPruner

                self._ondemand_tool_pruner = NpuToolSetPruner.from_env_ondemand(self._npu_env)
            return self._ondemand_tool_pruner

    def _get_turn_compactor(self) -> Any:
        if self.npu_turn_compactor is not None:
            return self.npu_turn_compactor
        with self._lock:
            if self._ondemand_turn_compactor is None:
                from hccomposer.npu_turn_compactor import NpuTurnCompactor

                self._ondemand_turn_compactor = NpuTurnCompactor.from_env_ondemand(self._npu_env)
            return self._ondemand_turn_compactor

    def _get_egress_shield(self) -> Any:
        if self.npu_egress_shield is not None:
            return self.npu_egress_shield
        with self._lock:
            if self._ondemand_egress_shield is None:
                from hccomposer.npu_egress_shield import NpuEgressShield

                env_src = dict(self._npu_env) if self._npu_env is not None else dict(os.environ)
                if "SPLICE_HAILO_HUB_SOCK" not in env_src and self.npu_shield is not None:
                    sock = getattr(self.npu_shield, "hub_sock", None)
                    if isinstance(sock, str) and sock:
                        env_src["SPLICE_HAILO_HUB_SOCK"] = sock
                self._ondemand_egress_shield = NpuEgressShield.from_env_ondemand(env_src)
            return self._ondemand_egress_shield

    def _get_anti_spiral(self) -> Any:
        if self.npu_anti_spiral is not None:
            return self.npu_anti_spiral
        with self._lock:
            if self._ondemand_anti_spiral is None:
                from hccomposer.npu_anti_spiral import NpuAntiSpiralSampler

                self._ondemand_anti_spiral = NpuAntiSpiralSampler.from_env_ondemand(self._npu_env)
            return self._ondemand_anti_spiral

    def _anti_spiral_active_for(self, headers: Mapping[str, str] | None) -> tuple[bool, bool | None]:
        """Return ``(active_for_request, header_flag)`` for NpuAntiSpiralSampler."""
        flag = _header_flag(headers, "X-Splice-NPU-Anti-Spiral")
        if flag is False:
            return False, False
        if flag is True:
            return True, True
        enabled_default = self.npu_anti_spiral is not None and getattr(self.npu_anti_spiral, "enabled", True)
        return enabled_default, None

    def _record_anti_spiral_feedback(
        self,
        body: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None = None,
        active: bool = True,
    ) -> None:
        if not active:
            return
        sampler = self.npu_anti_spiral or self._ondemand_anti_spiral
        if sampler is None:
            return
        record_fn = getattr(sampler, "record_spiral", None)
        if callable(record_fn):
            with suppress(Exception):
                record_fn(body, headers=headers)

    def _resolve_egress_shield(self, headers: Mapping[str, str] | None) -> tuple[Any | None, str | None]:
        hdr = _header_value(headers, "X-Splice-NPU-Egress-Shield")
        if hdr in _HEADER_FALSE:
            active = self.npu_egress_shield or self._ondemand_egress_shield
            if active is not None:
                note_bypass = getattr(active, "note_bypass", None)
                if callable(note_bypass):
                    note_bypass()
            return None, None
        if hdr in ("audit", "redact", "block"):
            shield = self._get_egress_shield()
            return shield, hdr
        if hdr in _HEADER_TRUE:
            shield = self._get_egress_shield()
            mode = str(getattr(shield, "mode", "redact") or "redact").strip().lower()
            return shield, mode
        if self.npu_egress_shield is not None and getattr(self.npu_egress_shield, "enabled", True):
            mode = str(getattr(self.npu_egress_shield, "mode", "redact") or "redact").strip().lower()
            return self.npu_egress_shield, mode
        return None, None

    @staticmethod
    def _apply_egress_shield(
        response: Mapping[str, Any],
        *,
        egress_shield: Any,
        egress_mode: str | None,
    ) -> tuple[dict[str, Any], Any]:
        out_resp, decision = egress_shield.inspect_response(response, mode=egress_mode)
        if decision.blocked or decision.flagged or decision.redacted:
            _emit_npu_event(
                "npu_egress_shield_flagged",
                mode=str(decision.mode),
                redactions=int(decision.redaction_count),
                blocked=bool(decision.blocked),
                stream=False,
            )
        if decision.blocked:
            reason = (
                f"label={decision.npu_label}, confidence={decision.npu_confidence:.2f}"
                if decision.npu_flagged
                else "secret_span_detected"
            )
            raise MeshError(403, f"egress_secret_blocked: blocked by NPU egress shield ({reason})")
        return dict(out_resp), decision

    def _prepare_npu_pre_cache(
        self,
        body: Mapping[str, Any],
        headers: Mapping[str, str] | None,
    ) -> tuple[Mapping[str, Any], dict[str, str], dict[str, Any], Any | None]:
        """Run Invention #8 (prompt shield), #3 (multimodal pre-splice), and #6 (thinking budget)."""
        eff_body: Mapping[str, Any] = body
        extra_headers: dict[str, str] = {}
        meta: dict[str, Any] = {}
        tb_decision: Any = None

        if self.npu_shield is not None and getattr(self.npu_shield, "enabled", True):
            shield_hdr = _header_value(headers, "X-Splice-NPU-Shield")
            if shield_hdr in _HEADER_FALSE:
                note_bypass = getattr(self.npu_shield, "note_bypass", None)
                if callable(note_bypass):
                    note_bypass()
            else:
                if shield_hdr in ("audit", "enforce"):
                    shield_mode = shield_hdr
                else:
                    shield_mode = str(getattr(self.npu_shield, "mode", "audit") or "audit").strip().lower()
                shield_decision = self.npu_shield.inspect_request(eff_body, mode=shield_mode)
                if shield_decision is not None:
                    if shield_mode == "enforce" and shield_decision.blocked:
                        _emit_npu_event(
                            "npu_prompt_shield_flagged",
                            mode=shield_mode,
                            label=str(shield_decision.label),
                            confidence=round(float(shield_decision.confidence), 4),
                            blocked=True,
                            secret_match=bool(getattr(shield_decision, "secret_match", False)),
                        )
                        raise MeshError(
                            403,
                            f"blocked by NPU prompt shield ({shield_decision.label}, "
                            f"confidence={shield_decision.confidence:.2f})",
                        )
                    threshold = float(getattr(self.npu_shield, "threshold", 0.75))
                    flagged = shield_decision.label != "clean" and shield_decision.confidence >= threshold
                    if flagged:
                        _emit_npu_event(
                            "npu_prompt_shield_flagged",
                            mode=shield_mode,
                            label=str(shield_decision.label),
                            confidence=round(float(shield_decision.confidence), 4),
                            blocked=False,
                            secret_match=bool(getattr(shield_decision, "secret_match", False)),
                        )
                    extra_headers["X-Splice-NPU-Shield"] = f"warn:{shield_decision.label}" if flagged else "clean"
                    meta["npu_shield"] = shield_decision.to_dict()

        if self.npu_multimodal is not None and _header_flag(headers, "X-Splice-NPU-Multimodal") is not False:
            try:
                eff_body, ps_stats = self.npu_multimodal.presplice(eff_body)
            except ValueError as exc:
                raise MeshError(400, str(exc)) from None
            if not ps_stats.bypassed:
                extra_headers["X-Splice-NPU-Presplice"] = "1"
                meta["npu_presplice"] = ps_stats.to_dict()

        if (
            self.npu_thinking_budget is not None
            and getattr(self.npu_thinking_budget, "enabled", True)
            and _header_flag(headers, "X-Splice-NPU-Thinking-Budget") is not False
        ):
            if hasattr(self.npu_thinking_budget, "predict_for_request") and hasattr(
                self.npu_thinking_budget, "inject_for_family"
            ):
                tb_decision = self.npu_thinking_budget.predict_for_request(eff_body)
                recorded_decision = tb_decision
            else:
                eff_body, recorded_decision = self.npu_thinking_budget.apply_to_request(eff_body)
            if recorded_decision is not None:
                extra_headers["X-Splice-NPU-Thinking-Budget"] = str(recorded_decision.effort)
                meta["npu_thinking_budget"] = recorded_decision.to_dict()

        return eff_body, extra_headers, meta, tb_decision

    def _prepare_npu_post_cache(
        self,
        body: Mapping[str, Any],
        headers: Mapping[str, str] | None,
        *,
        endpoint_path: str = "/v1/chat/completions",
    ) -> tuple[Mapping[str, Any], dict[str, str], dict[str, Any]]:
        """Run Invention #11 (multi-turn compactor), #10 (tool pruner), and #1 (sparse-KV compactor)."""
        eff_body: Mapping[str, Any] = body
        extra_headers: dict[str, str] = {}
        meta: dict[str, Any] = {}

        if endpoint_path == "/v1/chat/completions":
            # Compact stale middle turns BEFORE tool pruning so tools used only in dropped
            # middle turns are not unnecessarily pinned into the surviving tool catalog.
            turn_compact_flag = _header_flag(headers, "X-NeuralSplice-NPU-Turn-Compact")
            if turn_compact_flag is False:
                if self.npu_turn_compactor is not None:
                    note_bypass = getattr(self.npu_turn_compactor, "note_bypass", None)
                    if callable(note_bypass):
                        note_bypass(eff_body)
            elif turn_compact_flag is True or (
                self.npu_turn_compactor is not None and getattr(self.npu_turn_compactor, "enabled", True)
            ):
                turn_compactor = self._get_turn_compactor()
                eff_body, compact_res = turn_compactor.compact_request(eff_body, force=turn_compact_flag)
                if compact_res.fail_open:
                    _emit_npu_event(
                        "npu_turn_compactor_fail_open",
                        reason=str(compact_res.reason),
                        elapsed_ms=round(float(compact_res.elapsed_ms), 3),
                        total_turns=int(compact_res.total_turns),
                    )
                if not compact_res.bypassed:
                    extra_headers.update(compact_res.response_headers())
                    meta["npu_turn_compactor"] = compact_res.to_dict()

            tool_prune_flag = _header_flag(headers, "X-NeuralSplice-NPU-Tool-Prune")
            if tool_prune_flag is False:
                if self.npu_tool_pruner is not None:
                    note_bypass = getattr(self.npu_tool_pruner, "note_bypass", None)
                    if callable(note_bypass):
                        tools_val = eff_body.get("tools")
                        note_bypass(len(tools_val) if isinstance(tools_val, list) else 0)
            elif tool_prune_flag is True or (
                self.npu_tool_pruner is not None and getattr(self.npu_tool_pruner, "enabled", True)
            ):
                pruner = self._get_tool_pruner()
                eff_body, prune_res = pruner.prune_request(eff_body, force=tool_prune_flag)
                if not prune_res.bypassed:
                    extra_headers.update(prune_res.response_headers())
                    meta["npu_tool_pruner"] = prune_res.to_dict()

        kv_flag = _header_flag(headers, "X-Splice-Sparse-KV")
        if kv_flag is not False and (self.npu_kv_compactor is not None or kv_flag is True):
            compactor = self._get_kv_compactor()
            eff_body, kv_stats = compactor.compact_request(eff_body, force=kv_flag)
            if kv_stats.get("evicted"):
                extra_headers["X-Splice-NPU-KV-Evicted"] = f"{kv_stats['pages_evicted']}/{kv_stats['pages_total']}"
                meta["npu_kv_evict"] = kv_stats

        anti_spiral_active, anti_spiral_flag = self._anti_spiral_active_for(headers)
        if anti_spiral_flag is False:
            active_as = self.npu_anti_spiral or self._ondemand_anti_spiral
            if active_as is not None:
                note_bypass = getattr(active_as, "note_bypass", None)
                if callable(note_bypass):
                    note_bypass()
        elif anti_spiral_active:
            anti_spiral = self._get_anti_spiral()
            eff_body, as_dec = anti_spiral.apply_to_request(eff_body, force=anti_spiral_flag, headers=headers)
            if as_dec.applied:
                extra_headers.update(as_dec.response_headers())
                meta["npu_anti_spiral"] = as_dec.to_dict()
                _emit_npu_event(
                    "npu_anti_spiral_nudged",
                    tier=as_dec.risk_tier,
                    reason=as_dec.reason,
                    session_spirals=as_dec.session_spirals,
                    presence_penalty=as_dec.presence_penalty,
                    frequency_penalty=as_dec.frequency_penalty,
                )

        return eff_body, extra_headers, meta

    def _prepare_npu_body(
        self,
        body: Mapping[str, Any],
        headers: Mapping[str, str] | None,
        *,
        endpoint_path: str = "/v1/chat/completions",
    ) -> tuple[Mapping[str, Any], dict[str, str], dict[str, Any], Any | None]:
        """Run pre-cache (#8 shield, #3 multimodal, #6 thinking) and post-cache (#11 turns, #10 tools, #1 KV) hooks."""
        eff_body, extra_headers, meta, tb_decision = self._prepare_npu_pre_cache(body, headers)
        eff_body, post_headers, post_meta = self._prepare_npu_post_cache(
            eff_body, headers, endpoint_path=endpoint_path
        )
        extra_headers.update(post_headers)
        meta.update(post_meta)
        return eff_body, extra_headers, meta, tb_decision

    def _apply_thinking_for_candidate(
        self,
        body: Mapping[str, Any],
        tb_decision: Any | None,
        cand: MeshCandidate,
    ) -> Mapping[str, Any]:
        if tb_decision is None or self.npu_thinking_budget is None:
            return body
        return self.npu_thinking_budget.inject_for_family(
            body,
            tb_decision,
            endpoint_family=cand.endpoint.family,
        )

    def _watchdog_enabled_for(self, body: Mapping[str, Any], headers: Mapping[str, str] | None) -> bool:
        if self.npu_watchdog is None or not getattr(self.npu_watchdog, "enabled", True):
            return False
        if _header_flag(headers, "X-Splice-NPU-Watchdog") is False:
            return False
        try:
            greedy = self.npu_watchdog.is_greedy(body)
        except ValueError as exc:
            raise MeshError(400, f"invalid sampling parameter: {exc}") from None
        if greedy:
            self.npu_watchdog.note_greedy_bypass()
            return False
        return True

    def _start_watchdog(self, body: Mapping[str, Any], headers: Mapping[str, str] | None) -> Any:
        if not self._watchdog_enabled_for(body, headers):
            return None
        return self.npu_watchdog.start_stream(body)

    def _recovery_candidates(
        self, plan: MeshRoutePlan, failed_cand: MeshCandidate
    ) -> list[tuple[MeshCandidate, MeshLink]]:
        """Prefer a healthy alternate candidate (flagship failover) before retrying the same endpoint."""
        ordered = [c for c in plan.candidates if c.endpoint.id != failed_cand.endpoint.id]
        ordered.append(failed_cand)
        attempts: list[tuple[MeshCandidate, MeshLink]] = []
        for c in ordered:
            links = self.health.candidate_links(c.node.id)
            for lk in [c.link, *(x for x in links if x.name != c.link.name)]:
                attempts.append((c, lk))
        return attempts

    def _complete_watchdog_recovery(
        self,
        plan: MeshRoutePlan,
        failed_cand: MeshCandidate,
        effective_body: Mapping[str, Any],
        headers: Mapping[str, str] | None,
        endpoint_path: str,
        timeout_s: float,
        tb_decision: Any | None = None,
    ) -> tuple[dict[str, Any], MeshCandidate, MeshLink]:
        rec_body = self.npu_watchdog.build_recovery_body(effective_body)
        # Strictly capped at 1 single recovery attempt (preferring alternate candidate if available).
        targets = self._recovery_candidates(plan, failed_cand)[:1]
        if not targets:
            self.npu_watchdog.note_recovery(succeeded=False)
            raise MeshError(502, "watchdog recovery failed: no candidate available")
        cand, link = targets[0]
        url = f"{cand.endpoint.base_url(link)}{endpoint_path}"
        cand_body = self._apply_thinking_for_candidate(rec_body, tb_decision, cand)
        forward = {**cand_body, "model": cand.wire_model, "stream": False}
        fwd_headers = self._forward_headers(cand.endpoint, headers)
        self.health.acquire_slot(cand.endpoint.id, plan.prompt_tokens)
        try:
            resp = self._open_upstream(url, forward, fwd_headers, timeout_s)
            try:
                raw = resp.read()
            finally:
                self._close_upstream(resp)
            parsed = json.loads(raw)
            if not isinstance(parsed, dict) or parsed.get("error") is not None:
                raise MeshError(502, f"{url}: recovery upstream returned an error")
            if endpoint_path == "/v1/chat/completions":
                parsed = chat_stream.checked_answer(parsed)
            self.npu_watchdog.note_recovery(succeeded=True)
            return parsed, cand, link
        except Exception as exc:
            self.npu_watchdog.note_recovery(succeeded=False)
            raise MeshError(502, f"watchdog recovery failed: {exc}") from None
        finally:
            self.health.release_slot(cand.endpoint.id, plan.prompt_tokens)

    def _open_watchdog_recovery_stream(
        self,
        plan: MeshRoutePlan,
        failed_cand: MeshCandidate,
        effective_body: Mapping[str, Any],
        headers: Mapping[str, str] | None,
        endpoint_path: str,
        timeout_s: float,
        tb_decision: Any | None = None,
    ) -> (
        tuple[MeshCandidate, http.client.HTTPResponse, chat_stream.StreamPart, Iterator[chat_stream.StreamPart]] | None
    ):
        rec_body = self.npu_watchdog.build_recovery_body(effective_body)
        # Strictly capped at 1 single recovery attempt.
        targets = self._recovery_candidates(plan, failed_cand)[:1]
        if not targets:
            self.npu_watchdog.note_recovery(succeeded=False)
            return None
        cand, link = targets[0]
        url = f"{cand.endpoint.base_url(link)}{endpoint_path}"
        cand_body = self._apply_thinking_for_candidate(rec_body, tb_decision, cand)
        forward = {**cand_body, "model": cand.wire_model, "stream": True}
        fwd_headers = self._forward_headers(cand.endpoint, headers)
        self.health.acquire_slot(cand.endpoint.id, plan.prompt_tokens)
        resp: http.client.HTTPResponse | None = None
        try:
            resp = self._open_upstream(url, forward, fwd_headers, timeout_s)
            it = chat_stream.relay(resp, cand.endpoint.id)
            first = next(it)
            self.npu_watchdog.note_recovery(succeeded=True)
            return cand, resp, first, it
        except Exception:
            if resp is not None:
                self._close_upstream(resp)
            self.health.release_slot(cand.endpoint.id, plan.prompt_tokens)
            self.npu_watchdog.note_recovery(succeeded=False)
            return None

    def _plan_route_for_execution(
        self,
        body: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[MeshRoutePlan, Any | None, Any | None]:
        if self.npu_router is None or _header_flag(headers, "X-Splice-NPU-Router") is False:
            return self.plan_route(body, headers=headers), None, None
        thread_state = getattr(self.npu_router, "_thread_state", None)
        if thread_state is not None:
            thread_state.last_embedding = None
        plan, decision = choose_backend_with_npu(
            self,
            body,
            npu_router=self.npu_router,
            headers=headers,
            tier_endpoints=self.npu_tier_endpoints,
            record_prefix=False,
        )
        if decision is None or body.get("cache_prompt") is False:
            return plan, None, decision
        return plan, getattr(thread_state, "last_embedding", None), decision

    def _record_npu_prefix(self, plan: MeshRoutePlan, cand: MeshCandidate, npu_emb: Any) -> None:
        if self.npu_router is None or npu_emb is None:
            return
        prefix_cache = getattr(self.npu_router, "prefix_cache", None)
        if prefix_cache is not None:
            embed_ns = getattr(self.npu_router, "embed_model", "tinyclip")
            with suppress(Exception):
                prefix_cache.record(
                    cand.endpoint.id,
                    npu_emb,
                    prompt_tokens=plan.prompt_tokens,
                    namespace=embed_ns,
                )

    def complete_chat(
        self,
        body: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None = None,
        endpoint_path: str = "/v1/chat/completions",
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Execute a buffered chat or completion request with pre-first-byte failover."""
        effective_body, npu_headers, npu_meta, tb_decision = self._prepare_npu_pre_cache(body, headers)
        anti_spiral_active, anti_spiral_flag = self._anti_spiral_active_for(headers)
        egress_shield, egress_mode = self._resolve_egress_shield(headers)
        cache_res: Any = None
        if self.npu_cache is not None and getattr(self.npu_cache, "enabled", True):
            if _header_flag(headers, "X-Splice-NPU-Cache") is False:
                note_bypass = getattr(self.npu_cache, "note_bypass", None)
                if callable(note_bypass):
                    note_bypass()
            else:
                extra_part: dict[str, Any] = {}
                if tb_decision is not None:
                    extra_part["thinking_effort"] = str(tb_decision.effort)
                    extra_part["enable_thinking"] = bool(tb_decision.enable_thinking)
                kv_flag = _header_flag(headers, "X-Splice-Sparse-KV")
                if kv_flag is True:
                    extra_part["sparse_kv"] = "force"
                elif (
                    kv_flag is None
                    and self.npu_kv_compactor is not None
                    and getattr(self.npu_kv_compactor, "enabled", True)
                ):
                    extra_part["sparse_kv"] = "auto"
                if endpoint_path == "/v1/chat/completions":
                    turn_compact_flag = _header_flag(headers, "X-NeuralSplice-NPU-Turn-Compact")
                    if turn_compact_flag is True:
                        extra_part["turn_compact"] = "force"
                    elif (
                        turn_compact_flag is None
                        and self.npu_turn_compactor is not None
                        and getattr(self.npu_turn_compactor, "enabled", True)
                    ):
                        extra_part["turn_compact"] = "auto"
                if anti_spiral_active:
                    as_sampler = self._get_anti_spiral()
                    is_greedy_fn = getattr(as_sampler, "is_greedy", None)
                    is_greedy_req = bool(callable(is_greedy_fn) and is_greedy_fn(effective_body))
                    score_fn = getattr(as_sampler, "score_prompt", None)
                    if not is_greedy_req and callable(score_fn):
                        preview = score_fn(effective_body, headers=headers)
                        eff_pres = (
                            None if effective_body.get("presence_penalty") is not None else preview.presence_penalty
                        )
                        eff_freq = (
                            None if effective_body.get("frequency_penalty") is not None else preview.frequency_penalty
                        )
                        eff_applied = preview.risk_tier != "none" and (eff_pres is not None or eff_freq is not None)
                        extra_part["anti_spiral"] = [
                            "force" if anti_spiral_flag is True else "auto",
                            eff_applied,
                            preview.risk_tier if eff_applied else "none",
                            eff_pres if eff_applied else None,
                            eff_freq if eff_applied else None,
                        ]
                    else:
                        extra_part["anti_spiral"] = [
                            "force" if anti_spiral_flag is True else "auto",
                            False,
                            "none",
                            None,
                            None,
                        ]
                cache_res = (
                    self.npu_cache.lookup(
                        effective_body, endpoint_path=endpoint_path, extra_partition=extra_part
                    )
                    if extra_part
                    else self.npu_cache.lookup(effective_body, endpoint_path=endpoint_path)
                )
                if cache_res.hit and cache_res.response is not None:
                    cached_reply = dict(cache_res.response)
                    hit_egress_headers: dict[str, str] = {}
                    if egress_shield is not None:
                        cached_reply, egress_dec = self._apply_egress_shield(
                            cached_reply, egress_shield=egress_shield, egress_mode=egress_mode
                        )
                        hit_egress_headers.update(egress_dec.response_headers())
                        npu_meta["npu_egress_shield"] = egress_dec.to_dict()
                    mesh_meta = dict(cached_reply.get("splice_mesh") or {})
                    mesh_meta.update(npu_meta)
                    cached_reply["splice_mesh"] = mesh_meta
                    with self._lock:
                        self._stats["requests"] += 1
                    hit_headers = {
                        "X-Splice-NPU-Cache": "HIT",
                        "X-Splice-NPU-Cache-Sim": f"{cache_res.similarity:.4f}",
                        **npu_headers,
                        **hit_egress_headers,
                    }
                    return cached_reply, hit_headers
                if cache_res.eligible:
                    npu_headers["X-Splice-NPU-Cache"] = "MISS"
        effective_body, post_headers, post_meta = self._prepare_npu_post_cache(
            effective_body, headers, endpoint_path=endpoint_path
        )
        npu_headers.update(post_headers)
        npu_meta.update(post_meta)
        plan, npu_emb, npu_decision = self._plan_route_for_execution(effective_body, headers=headers)
        if npu_decision is not None:
            npu_headers["X-Splice-NPU-Tier"] = str(npu_decision.tier)
        wd_active = self._watchdog_enabled_for(effective_body, headers) and not _body_needs_native_buffered_json(
            effective_body
        )
        attempts = self._attempt_order(plan)
        timeout_s = _answer_timeout(effective_body)
        failover_trace: list[str] = []
        link_failovers = 0
        node_failovers = 0
        executed = 0
        prev_ep: str | None = None
        last_status = 503
        last_error = "no healthy mesh endpoint"
        failed_endpoints: set[str] = set()
        failed_links: set[tuple[str, str]] = set()
        pending_link_fails: dict[str, list[tuple[MeshLink, str, bool]]] = {}

        for idx, (cand, link) in enumerate(attempts):
            if cand.endpoint.id in failed_endpoints or (cand.node.id, link.name) in failed_links:
                continue
            if executed > 0:
                if prev_ep == cand.endpoint.id:
                    link_failovers += 1
                else:
                    node_failovers += 1
            executed += 1
            prev_ep = cand.endpoint.id
            url = f"{cand.endpoint.base_url(link)}{endpoint_path}"
            wd_monitor = self.npu_watchdog.start_stream(effective_body) if wd_active else None
            cand_body = self._apply_thinking_for_candidate(effective_body, tb_decision, cand)
            forward = {**cand_body, "model": cand.wire_model, "stream": bool(wd_monitor is not None)}
            fwd_headers = self._forward_headers(cand.endpoint, headers)
            self.health.acquire_slot(cand.endpoint.id, plan.prompt_tokens)
            slot_released = False
            wd_trigger: Any = None
            try:
                resp = self._open_upstream(url, forward, fwd_headers, timeout_s)
                parsed: dict[str, Any] | None = None
                try:
                    if wd_monitor is not None and resp.headers.get_content_type() == "text/event-stream":
                        frames: list[dict[str, Any]] = []
                        for event in chat_stream.relay(resp, cand.endpoint.id):
                            chunk = bytes(event)
                            if b"[DONE]" in chunk and chat_stream._is_done(chunk):
                                break
                            frame = _sse_json_frame(chunk)
                            if frame is None:
                                continue
                            if frame.get("error") is not None:
                                raise MeshError(502, f"{url}: upstream returned an error")
                            frames.append(frame)
                            delta_txt = _frame_delta_text(frame)
                            if delta_txt:
                                chk = wd_monitor.feed(delta_txt)
                                if chk.triggered:
                                    wd_trigger = chk
                                    break
                        if wd_trigger is None:
                            parsed = _assemble_from_sse(frames, endpoint_path, cand.wire_model)
                    else:
                        raw = resp.read()
                        parsed = json.loads(raw)
                        if not isinstance(parsed, dict):
                            raise MeshError(502, f"{url}: upstream reply is not a JSON object")
                        if parsed.get("error") is not None:
                            raise MeshError(502, f"{url}: upstream returned an error")
                        if wd_monitor is not None:
                            chk = wd_monitor.feed(_reply_text(parsed))
                            if chk.triggered:
                                wd_trigger = chk
                finally:
                    self._close_upstream(resp)

                served_cand, served_link = cand, link
                if wd_trigger is not None:
                    self._record_anti_spiral_feedback(effective_body, headers=headers, active=anti_spiral_active)
                    self.health.release_slot(cand.endpoint.id, plan.prompt_tokens)
                    slot_released = True
                    # Bounded recovery runs once outside the candidate-failover loop.
                    try:
                        parsed, served_cand, served_link = self._complete_watchdog_recovery(
                            plan, cand, effective_body, headers, endpoint_path, timeout_s, tb_decision=tb_decision
                        )
                    except Exception:
                        _emit_npu_event(
                            "npu_watchdog_spiral",
                            model=cand.wire_model,
                            recovered=False,
                            aborted=True,
                            streak=int(getattr(wd_trigger, "streak", 0)),
                        )
                        raise
                    _emit_npu_event(
                        "npu_watchdog_spiral",
                        model=cand.wire_model,
                        recovered=True,
                        aborted=False,
                        streak=int(getattr(wd_trigger, "streak", 0)),
                    )
                    npu_headers["X-Splice-NPU-Watchdog-Recovered"] = "1"
                    npu_meta["watchdog"] = {
                        "recovered": True,
                        "reason": wd_trigger.reason,
                        "aborted_tokens": wd_trigger.tokens_generated,
                        "npu_infer_us": wd_trigger.npu_infer_us,
                    }
                else:
                    assert parsed is not None
                    if endpoint_path == "/v1/chat/completions":
                        parsed = chat_stream.checked_answer(parsed)

                egress_flagged = False
                if egress_shield is not None:
                    parsed, egress_dec = self._apply_egress_shield(
                        parsed, egress_shield=egress_shield, egress_mode=egress_mode
                    )
                    egress_flagged = bool(egress_dec.flagged)
                    npu_headers.update(egress_dec.response_headers())
                    npu_meta["npu_egress_shield"] = egress_dec.to_dict()

                for bad_link, bad_err, _was_refused in pending_link_fails.get(served_cand.endpoint.id, ()):
                    self.health.record_link_failure(served_cand.node.id, bad_link.name, bad_err)
                self._record_routed(
                    served_cand, served_link, link_failovers=link_failovers, node_failovers=node_failovers
                )
                self._record_prefix(plan, served_cand, _cached_tokens(parsed))
                self._record_npu_prefix(plan, served_cand, npu_emb)
                if (
                    cache_res is not None
                    and cache_res.eligible
                    and cache_res.pending is not None
                    and wd_trigger is None
                    and not egress_flagged
                ):
                    with suppress(Exception):
                        self.npu_cache.store(cache_res.pending, parsed)
                parsed = dict(parsed)
                parsed["splice_mesh"] = {
                    "mode": "fleet-mesh",
                    "spec_decode_active": False,
                    "node_id": served_cand.node.id,
                    "endpoint_id": served_cand.endpoint.id,
                    "link": served_link.name,
                    "link_kind": served_link.kind,
                    "is_spillover": served_cand.is_spillover,
                    "prefix_hit": served_cand.prefix_hit,
                    "failovers": failover_trace,
                    **npu_meta,
                }
                resp_headers = {
                    "X-Splice-Mesh-Node": served_cand.node.id,
                    "X-Splice-Mesh-Endpoint": served_cand.endpoint.id,
                    "X-Splice-Mesh-Link": served_link.name,
                    "X-Splice-Mesh-Spillover": "1" if served_cand.is_spillover else "0",
                    "X-Splice-Mesh-Failover": ",".join(failover_trace),
                    **npu_headers,
                }
                return parsed, resp_headers
            except Exception as exc:
                if wd_trigger is not None:
                    with self._lock:
                        self._stats["errors"] += 1
                    if isinstance(exc, MeshError):
                        raise
                    raise MeshError(502, str(exc)) from None
                retryable, is_link_fail, status, detail = self._classify_failure(cand, link, exc)
                last_status, last_error = status, detail
                failover_trace.append(f"{cand.endpoint.id}@{link.name}:{status}")
                if not retryable:
                    with self._lock:
                        self._stats["errors"] += 1
                    raise MeshError(status, detail) from None
                if is_link_fail:
                    was_refused = _is_port_refused(exc)
                    pending_link_fails.setdefault(cand.endpoint.id, []).append((link, detail, was_refused))
                    if not was_refused:
                        failed_links.add((cand.node.id, link.name))
                        self.health.record_link_failure(cand.node.id, link.name, detail)
                    more_links_for_ep = any(
                        other_c.endpoint.id == cand.endpoint.id
                        and (other_c.node.id, other_lk.name) not in failed_links
                        for other_c, other_lk in attempts[idx + 1:]
                    )
                    if not more_links_for_ep:
                        failed_endpoints.add(cand.endpoint.id)
                        self.health.record_endpoint_failure(cand.endpoint.id, detail)
                        same_node_eps = sum(1 for e in self.config.endpoints if e.node_id == cand.node.id)
                        if same_node_eps <= 1:
                            for bad_link, bad_err, _r in pending_link_fails.get(cand.endpoint.id, ()):
                                self.health.record_link_failure(cand.node.id, bad_link.name, bad_err)
                else:
                    failed_endpoints.add(cand.endpoint.id)
                    self.health.record_endpoint_failure(cand.endpoint.id, detail)
            finally:
                if not slot_released:
                    self.health.release_slot(cand.endpoint.id, plan.prompt_tokens)

        with self._lock:
            self._stats["errors"] += 1
        raise MeshError(last_status, f"all mesh candidates failed ({', '.join(failover_trace)}): {last_error}")

    def stream_chat(
        self,
        body: Mapping[str, Any],
        *,
        headers: Mapping[str, str] | None = None,
        endpoint_path: str = "/v1/chat/completions",
    ) -> tuple[dict[str, str], Generator[bytes, None, None]]:
        """Open a streaming SSE response with pre-first-byte TB4 -> 10GbE -> local failover.

        Returns `(response_headers, event_bytes_generator)`. Failover happens
        strictly before the first SSE event is yielded so a client never sees
        spliced half-streams from two engines.
        """
        anti_spiral_active, _anti_spiral_flag = self._anti_spiral_active_for(headers)
        effective_body, npu_headers, _npu_meta, tb_decision = self._prepare_npu_body(
            body, headers, endpoint_path=endpoint_path
        )
        egress_shield, egress_mode = self._resolve_egress_shield(headers)
        if egress_shield is not None and egress_mode is not None:
            npu_headers["X-Splice-NPU-Egress-Shield"] = f"stream-{egress_mode}"
        plan, npu_emb, npu_decision = self._plan_route_for_execution(effective_body, headers=headers)
        if npu_decision is not None:
            npu_headers["X-Splice-NPU-Tier"] = str(npu_decision.tier)
        wd_monitor = self._start_watchdog(effective_body, headers)
        if wd_monitor is not None:
            npu_headers["X-Splice-NPU-Watchdog"] = "active"
        attempts = self._attempt_order(plan)
        timeout_s = _answer_timeout(effective_body)
        failover_trace: list[str] = []
        link_failovers = 0
        node_failovers = 0
        executed = 0
        prev_ep: str | None = None
        last_status = 503
        last_error = "no healthy mesh endpoint"
        failed_endpoints: set[str] = set()
        failed_links: set[tuple[str, str]] = set()
        pending_link_fails: dict[str, list[tuple[MeshLink, str, bool]]] = {}

        for idx, (cand, link) in enumerate(attempts):
            if cand.endpoint.id in failed_endpoints or (cand.node.id, link.name) in failed_links:
                continue
            if executed > 0:
                if prev_ep == cand.endpoint.id:
                    link_failovers += 1
                else:
                    node_failovers += 1
            executed += 1
            prev_ep = cand.endpoint.id
            url = f"{cand.endpoint.base_url(link)}{endpoint_path}"
            cand_body = self._apply_thinking_for_candidate(effective_body, tb_decision, cand)
            forward = {**cand_body, "model": cand.wire_model, "stream": True}
            fwd_headers = self._forward_headers(cand.endpoint, headers)
            self.health.acquire_slot(cand.endpoint.id, plan.prompt_tokens)
            resp: http.client.HTTPResponse | None = None
            try:
                resp = self._open_upstream(url, forward, fwd_headers, timeout_s)
                relay_iter = chat_stream.relay(resp, cand.endpoint.id)
                first_event = next(relay_iter)
                for bad_link, bad_err, _was_refused in pending_link_fails.get(cand.endpoint.id, ()):
                    self.health.record_link_failure(cand.node.id, bad_link.name, bad_err)
                self._record_routed(cand, link, link_failovers=link_failovers, node_failovers=node_failovers)
                resp_headers = {
                    "X-Splice-Mesh-Node": cand.node.id,
                    "X-Splice-Mesh-Endpoint": cand.endpoint.id,
                    "X-Splice-Mesh-Link": link.name,
                    "X-Splice-Mesh-Spillover": "1" if cand.is_spillover else "0",
                    "X-Splice-Mesh-Failover": ",".join(failover_trace),
                    **npu_headers,
                }

                egress_stream = egress_shield.start_stream(mode=egress_mode) if egress_shield is not None else None

                def _gen(
                    first: chat_stream.StreamPart = first_event,
                    it: Iterator[chat_stream.StreamPart] = relay_iter,
                    r: http.client.HTTPResponse = resp,
                    routed: MeshCandidate = cand,
                    emb: Any = npu_emb,
                    monitor: Any = wd_monitor,
                    egress_session: Any = egress_stream,
                ) -> Generator[bytes, None, None]:
                    cached = 0
                    failed = False
                    emitted_content = False
                    egress_logged = False
                    active_resp: http.client.HTTPResponse | None = r
                    active_cand = routed

                    def _emit_egress_stream(blocked: bool = False) -> None:
                        nonlocal egress_logged
                        if egress_logged or egress_session is None:
                            return
                        redactions = int(getattr(egress_session, "_redaction_count", 0))
                        was_blocked = bool(blocked or getattr(egress_session, "_blocked", False))
                        was_flagged = bool(
                            getattr(egress_session, "flagged", False)
                            or getattr(egress_session, "npu_flagged", False)
                        )
                        if was_blocked or redactions > 0 or was_flagged:
                            egress_logged = True
                            _emit_npu_event(
                                "npu_egress_shield_flagged",
                                mode=str(getattr(egress_session, "mode", "redact")),
                                redactions=redactions,
                                blocked=was_blocked,
                                stream=True,
                            )

                    def _egress_abort(model_name: str) -> list[bytes]:
                        if egress_session is not None:
                            egress_session.finish(blocked=True)
                        _emit_egress_stream(blocked=True)
                        stop_choice = (
                            {"index": 0, "text": "", "finish_reason": "content_filter"}
                            if endpoint_path == "/v1/completions"
                            else {"index": 0, "delta": {}, "finish_reason": "content_filter"}
                        )
                        stop_obj = {
                            "id": "chatcmpl-egress-blocked",
                            "object": (
                                "text_completion"
                                if endpoint_path == "/v1/completions"
                                else "chat.completion.chunk"
                            ),
                            "model": model_name,
                            "choices": [stop_choice],
                        }
                        return [
                            b": splice-egress-shield-blocked\n\n",
                            b"data: " + json.dumps(stop_obj).encode("utf-8") + b"\n\n",
                            b"data: [DONE]\n\n",
                        ]

                    try:
                        for event in chain((first,), it):
                            chunk = bytes(event)
                            chunk_has_output = False
                            is_done = b"[DONE]" in chunk and chat_stream._is_done(chunk)
                            if monitor is not None and not is_done:
                                frame = _sse_json_frame(chunk)
                                if frame is not None:
                                    chunk_has_output = _frame_has_output_payload(frame)
                                    delta_txt = _frame_delta_text(frame)
                                    if delta_txt:
                                        chk = monitor.feed(delta_txt)
                                        if chk.triggered:
                                            # Close spiraling upstream immediately and feed back into anti-spiral.
                                            self._record_anti_spiral_feedback(
                                                effective_body, headers=headers, active=anti_spiral_active
                                            )
                                            self._close_upstream(active_resp)
                                            active_resp = None
                                            self.health.release_slot(active_cand.endpoint.id, plan.prompt_tokens)
                                            if emitted_content:
                                                # Never splice a second answer after any output already streamed;
                                                # cleanly terminate the spiraling stream.
                                                self.npu_watchdog.note_stream_abort()
                                                _emit_npu_event(
                                                    "npu_watchdog_spiral",
                                                    model=active_cand.wire_model,
                                                    recovered=False,
                                                    aborted=True,
                                                    streak=int(getattr(chk, "streak", 0)),
                                                )
                                                stop_choice = (
                                                    {"index": 0, "text": "", "finish_reason": "stop"}
                                                    if endpoint_path == "/v1/completions"
                                                    else {"index": 0, "delta": {}, "finish_reason": "stop"}
                                                )
                                                stop_obj = {
                                                    "id": str(frame.get("id") or "chatcmpl-watchdog"),
                                                    "object": (
                                                        "text_completion"
                                                        if endpoint_path == "/v1/completions"
                                                        else "chat.completion.chunk"
                                                    ),
                                                    "model": str(frame.get("model") or active_cand.wire_model),
                                                    "choices": [stop_choice],
                                                }
                                                yield f": splice-watchdog-aborted reason={chk.reason}\n\n".encode()
                                                yield b"data: " + json.dumps(stop_obj).encode() + b"\n\n"
                                                yield b"data: [DONE]\n\n"
                                                return
                                            # Zero output chunks yielded so far -> safe to run 1 recovery retry.
                                            rec = self._open_watchdog_recovery_stream(
                                                plan,
                                                active_cand,
                                                effective_body,
                                                headers,
                                                endpoint_path,
                                                timeout_s,
                                                tb_decision=tb_decision,
                                            )
                                            if rec is None:
                                                _emit_npu_event(
                                                    "npu_watchdog_spiral",
                                                    model=active_cand.wire_model,
                                                    recovered=False,
                                                    aborted=True,
                                                    streak=int(getattr(chk, "streak", 0)),
                                                )
                                                err_msg = f"watchdog abort ({chk.reason}); recovery failed"
                                                err_frame = json.dumps({"error": {"code": 502, "message": err_msg}})
                                                yield b"data: " + err_frame.encode() + b"\n\n"
                                                return
                                            _emit_npu_event(
                                                "npu_watchdog_spiral",
                                                model=active_cand.wire_model,
                                                recovered=True,
                                                aborted=False,
                                                streak=int(getattr(chk, "streak", 0)),
                                            )
                                            rec_cand, rec_resp, rec_first, rec_it = rec
                                            active_cand = rec_cand
                                            active_resp = rec_resp
                                            yield f": splice-watchdog-recovered reason={chk.reason}\n\n".encode()
                                            for rec_ev in chain((rec_first,), rec_it):
                                                rec_chunk = bytes(rec_ev)
                                                rec_done = b"[DONE]" in rec_chunk and chat_stream._is_done(rec_chunk)
                                                if rec_done:
                                                    if egress_session is not None:
                                                        flushed, blk = egress_session.flush(
                                                            endpoint_path=endpoint_path,
                                                            fallback_model=active_cand.wire_model,
                                                        )
                                                        if blk:
                                                            egress_session.finish(blocked=True)
                                                            yield from _egress_abort(active_cand.wire_model)
                                                            return
                                                        yield from flushed
                                                        egress_session.finish()
                                                    self._record_prefix(plan, active_cand, cached)
                                                    self._record_npu_prefix(plan, active_cand, emb)
                                                    yield rec_chunk
                                                    continue
                                                if egress_session is not None:
                                                    out_chunks, blk = egress_session.process_sse_chunk(
                                                        rec_chunk,
                                                        endpoint_path=endpoint_path,
                                                        fallback_model=active_cand.wire_model,
                                                    )
                                                    if blk:
                                                        self._close_upstream(active_resp)
                                                        active_resp = None
                                                        self.health.release_slot(
                                                            active_cand.endpoint.id, plan.prompt_tokens
                                                        )
                                                        egress_session.finish(blocked=True)
                                                        yield from _egress_abort(active_cand.wire_model)
                                                        return
                                                    yield from out_chunks
                                                else:
                                                    yield rec_chunk
                                            return
                            if is_done:
                                if egress_session is not None:
                                    flushed, blk = egress_session.flush(
                                        endpoint_path=endpoint_path,
                                        fallback_model=active_cand.wire_model,
                                    )
                                    if blk:
                                        egress_session.finish(blocked=True)
                                        yield from _egress_abort(active_cand.wire_model)
                                        return
                                    yield from flushed
                                    egress_session.finish()
                                if not failed:
                                    self._record_prefix(plan, active_cand, cached)
                                    self._record_npu_prefix(plan, active_cand, emb)
                                yield chunk
                                continue
                            if frame := _cache_frame(chunk):
                                failed |= frame.get("error") is not None
                                if (count := _cached_tokens(frame)) is not None:
                                    cached = count
                            if egress_session is not None:
                                out_chunks, blk = egress_session.process_sse_chunk(
                                    chunk,
                                    endpoint_path=endpoint_path,
                                    fallback_model=active_cand.wire_model,
                                )
                                if blk:
                                    self._close_upstream(active_resp)
                                    active_resp = None
                                    self.health.release_slot(active_cand.endpoint.id, plan.prompt_tokens)
                                    egress_session.finish(blocked=True)
                                    yield from _egress_abort(active_cand.wire_model)
                                    return
                                if chunk_has_output and out_chunks:
                                    emitted_content = True
                                yield from out_chunks
                            else:
                                if chunk_has_output:
                                    emitted_content = True
                                yield chunk
                    finally:
                        if egress_session is not None:
                            egress_session.finish()
                            _emit_egress_stream(blocked=False)
                        if active_resp is not None:
                            self._close_upstream(active_resp)
                            self.health.release_slot(active_cand.endpoint.id, plan.prompt_tokens)

                return resp_headers, _gen()
            except Exception as exc:
                if resp is not None:
                    self._close_upstream(resp)
                self.health.release_slot(cand.endpoint.id, plan.prompt_tokens)
                retryable, is_link_fail, status, detail = self._classify_failure(cand, link, exc)
                last_status, last_error = status, detail
                failover_trace.append(f"{cand.endpoint.id}@{link.name}:{status}")
                if not retryable:
                    with self._lock:
                        self._stats["errors"] += 1
                    raise MeshError(status, detail) from None
                if is_link_fail:
                    was_refused = _is_port_refused(exc)
                    pending_link_fails.setdefault(cand.endpoint.id, []).append((link, detail, was_refused))
                    if not was_refused:
                        failed_links.add((cand.node.id, link.name))
                        self.health.record_link_failure(cand.node.id, link.name, detail)
                    more_links_for_ep = any(
                        other_c.endpoint.id == cand.endpoint.id
                        and (other_c.node.id, other_lk.name) not in failed_links
                        for other_c, other_lk in attempts[idx + 1:]
                    )
                    if not more_links_for_ep:
                        failed_endpoints.add(cand.endpoint.id)
                        self.health.record_endpoint_failure(cand.endpoint.id, detail)
                        same_node_eps = sum(1 for e in self.config.endpoints if e.node_id == cand.node.id)
                        if same_node_eps <= 1:
                            for bad_link, bad_err, _r in pending_link_fails.get(cand.endpoint.id, ()):
                                self.health.record_link_failure(cand.node.id, bad_link.name, bad_err)
                else:
                    failed_endpoints.add(cand.endpoint.id)
                    self.health.record_endpoint_failure(cand.endpoint.id, detail)

        with self._lock:
            self._stats["errors"] += 1
        raise MeshError(last_status, f"all mesh candidates failed ({', '.join(failover_trace)}): {last_error}")

    # ---- introspection & honest OECP L0 / Splice telemetry

    def models_list(self) -> list[str]:
        ids: list[str] = ["splice"]
        for ep in self.config.endpoints:
            if not (ep.roles & {"chat", "spillover", "oversized"}):
                continue
            for m in (*ep.models, *ep.aliases):
                if m not in ids:
                    ids.append(m)
        return ids

    def ready(self) -> tuple[bool, dict[str, Any]]:
        available: list[str] = []
        for ep in self.config.endpoints:
            if not (ep.roles & {"chat", "spillover", "oversized"}):
                continue
            ok, _link, _reason = self.health.endpoint_available(ep.id)
            if ok:
                available.append(ep.id)
        return bool(available), {
            "ready": bool(available),
            "mode": "fleet-mesh",
            "spec_decode_active": False,
            "endpoints_ready": available,
        }

    def stats(self) -> dict[str, Any]:
        with self._lock:
            counters = dict(self._stats)
            cache = dict(self._cache)
            affinity_entries = len(self._prefix_affinity)
        return {
            "mode": "fleet-mesh",
            "spec_decode_active": False,
            "requests": counters["requests"],
            "spec": {"offered": 0, "accepted": 0},
            "cache": cache,
            "mesh": {
                **counters,
                "prefix_affinity_entries": affinity_entries,
            },
        }

    def npu_status(self) -> dict[str, Any]:
        """Return live status and telemetry counters for all Hailo-10H NPU inventions."""
        def _tele(obj: Any) -> dict[str, Any]:
            if obj is None:
                return {"enabled": False}
            fn = getattr(obj, "telemetry", None)
            if callable(fn):
                return dict(fn())
            return {"enabled": bool(getattr(obj, "enabled", True))}

        return {
            "router": _tele(self.npu_router),
            "multimodal": _tele(self.npu_multimodal),
            "kv_evict": _tele(self.npu_kv_compactor),
            "tree_pruner": _tele(self.npu_tree_pruner),
            "watchdog": _tele(self.npu_watchdog),
            "thinking_budget": _tele(self.npu_thinking_budget),
            "prompt_shield": _tele(self.npu_shield),
            "egress_shield": _tele(self.npu_egress_shield or self._ondemand_egress_shield),
            "semantic_cache": _tele(self.npu_cache),
            "tool_pruner": _tele(self.npu_tool_pruner or self._ondemand_tool_pruner),
            "turn_compactor": _tele(self.npu_turn_compactor or self._ondemand_turn_compactor),
            "anti_spiral": _tele(self.npu_anti_spiral or self._ondemand_anti_spiral),
        }

    def prune_tree(self, body: Mapping[str, Any]) -> dict[str, Any]:
        candidates = body.get("candidates")
        if not isinstance(candidates, list):
            raise MeshError(400, "candidates must be a JSON list")
        keep_k = body.get("keep_k", 8)
        context_entropy = body.get("context_entropy", 1.0)
        accept_ema = body.get("accept_ema", 0.5)
        try:
            return self._get_tree_pruner().prune(
                candidates,
                keep_k=keep_k,
                context_entropy=context_entropy,
                accept_ema=accept_ema,
            )
        except (TypeError, ValueError) as exc:
            raise MeshError(400, str(exc)) from None

    def evict_kv(self, body: Mapping[str, Any]) -> dict[str, Any]:
        page_features = body.get("page_features")
        if not isinstance(page_features, list) or not page_features:
            raise MeshError(400, "page_features must be a non-empty 2-D JSON list")
        try:
            return self._get_kv_compactor().evict_pages(
                page_features,
                keep_ratio=body.get("keep_ratio"),
                keep_k=body.get("keep_k"),
                sink_pages=body.get("sink_pages"),
                recent_pages=body.get("recent_pages"),
            )
        except (TypeError, ValueError) as exc:
            raise MeshError(400, str(exc)) from None

    def status(self) -> dict[str, Any]:
        snap = self.health.snapshot()
        drafter: dict[str, Any] | None = None
        try:
            drafter = self.plan_drafter_offload().as_dict()
        except MeshError:
            drafter = None
        return {
            "schema": self.config.schema,
            "mode": "fleet-mesh",
            "spec_decode_active": False,
            "stats": self.stats(),
            "nodes": snap["nodes"],
            "endpoints": snap["endpoints"],
            "drafter_offload": drafter,
        }

    def oecp_capabilities(self, base_url: str) -> dict[str, Any]:
        """Honest OECP-1.0 L0 discovery document matching SandRunes & NeuralSplice OECP SPEC."""
        ok, _ = self.ready()
        models_out: list[dict[str, Any]] = []
        seen: set[str] = set()
        for ep in self.config.endpoints:
            if not (ep.roles & {"chat", "spillover", "oversized"}):
                continue
            rt = self.health.runtime(ep.id)
            fp = rt.vocab_fingerprint or ep.vocab_fingerprint
            for mid in ep.models:
                if mid in seen:
                    continue
                seen.add(mid)
                models_out.append({
                    "model_id": mid,
                    "architecture": "unknown",
                    "tokenizer": {"vocab_fingerprint": fp, "probe_version": 1},
                    "state_topology": {
                        "kind": rt.oecp_topology_kind or "unknown",
                        "kv_layers": [],
                        "recurrent_layers": [],
                        "mla_layers": [],
                        "kv_dtype": "undeclared",
                        "rope_style": "undeclared",
                        "rope_theta": None,
                        "dim_order": "undeclared",
                        "hadamard_k": 0,
                        "hadamard_v": 0,
                    },
                    "exactness": {
                        "reference_mode": True,
                        "greedy_batched_exact_max_width": 1,
                        "rollback_exact": False,
                        "rollback_strategy": "undeclared",
                        "rollback_max_depth": 0,
                        "kv_import_exact": False,
                        "concurrency_exact": False,
                        "calibration": "fleet_mesh_l0_router",
                    },
                    "features": {
                        "prefill": "supported" if ok else "absent",
                        "verify_batch": "absent",
                        "verify_sampled": "absent",
                        "verify_prefix_early_stop": "absent",
                        "commit_rewind": "absent",
                        "checkpoint": "absent",
                        "draft": "absent",
                        "managed_round": "absent",
                        "native_drafters": list(rt.spec_mechanisms),
                        "step_metrics_tap": "absent",
                        "state_export": "absent",
                        "state_import": "absent",
                        "prefix_hash_dedup": "supported",
                        "layer_span": "absent",
                        "sublayer_parts": [],
                        "tap_layers": "absent",
                        "carrier_layout": "none",
                    },
                })
        return {
            "oecp_version": OECP_VERSION,
            "engine": {
                "name": "neuralsplice-fleet-mesh",
                "version": SCHEMA,
            },
            "supported_levels": [0],
            "transports": {
                "http": {"base_url": base_url.rstrip("/")},
                "uds_bin": {"supported": False, "version": 0},
                "shm_spsc": {"supported": False, "version": 0},
                "bulk_state": [],
            },
            "hardware": {
                "accelerator_kind": "mesh",
                "device_name": platform.machine(),
                "nodes": [n.id for n in self.config.nodes],
            },
            "models": models_out,
        }


# --------------------------------------------------------------- NPU hook --


def _extract_prompt_text(body: Mapping[str, Any]) -> str:
    """Extract a bounded text view from an OpenAI chat or completion payload."""
    prompt = body.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt
    messages = body.get("messages")
    if isinstance(messages, list):
        parts: list[str] = []
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            content = msg.get("content")
            if isinstance(content, str) and content.strip():
                role = str(msg.get("role") or "").strip()
                parts.append(f"{role}: {content}" if role else content)
        return "\n".join(parts)
    return ""


def choose_backend_with_npu(
    router: FleetMeshRouter,
    body: Mapping[str, Any],
    *,
    npu_router: Any = None,
    headers: Mapping[str, str] | None = None,
    tier_endpoints: Mapping[str, str] | None = None,
    record_prefix: bool = True,
) -> tuple[MeshRoutePlan, Any | None]:
    """Plan a FleetMesh route with optional NPU Augur + semantic prefix affinity.

    Preserves standard ``router.plan_route`` behavior when ``npu_router`` is
    ``None`` or fails. When an NPU decision selects a healthy candidate in the
    plan, promotes that candidate to the front while keeping all fallbacks.
    """
    plan = router.plan_route(body, headers=headers)
    if npu_router is None or len(plan.candidates) <= 1:
        return plan, None
    prompt = _extract_prompt_text(body)
    if not prompt:
        return plan, None
    avail_ids = [c.endpoint.id for c in plan.candidates]
    queue_depths = {c.endpoint.id: router.health.runtime(c.endpoint.id).inflight for c in plan.candidates}
    cache_enabled = body.get("cache_prompt") is not False
    try:
        decision = npu_router.route(
            prompt,
            queue_depths=queue_depths,
            context_tokens=plan.prompt_tokens,
            available_backends=avail_ids,
            record_prefix=False,
            use_prefix_cache=cache_enabled,
        )
    except Exception:
        return plan, None
    sticky_active = (
        cache_enabled
        and bool(getattr(decision, "sticky_hit", False))
        and decision.prefix_backend is not None
    )
    preferred_id = (
        decision.prefix_backend
        if sticky_active
        else (tier_endpoints.get(decision.tier) if tier_endpoints else None) or decision.target_backend
    )
    chosen_idx = next((i for i, c in enumerate(plan.candidates) if c.endpoint.id == preferred_id), None)
    if chosen_idx is None or chosen_idx == 0:
        final_plan = plan
    else:
        reordered = (plan.candidates[chosen_idx], *plan.candidates[:chosen_idx], *plan.candidates[chosen_idx + 1 :])
        final_plan = MeshRoutePlan(
            requested_model=plan.requested_model,
            prefix_hash=plan.prefix_hash,
            priority=plan.priority,
            prompt_tokens=plan.prompt_tokens,
            candidates=reordered,
            unavailable=plan.unavailable,
        )
    if record_prefix and cache_enabled:
        thread_state = getattr(npu_router, "_thread_state", None)
        last_emb = getattr(thread_state, "last_embedding", None)
        prefix_cache = getattr(npu_router, "prefix_cache", None)
        if last_emb is not None and prefix_cache is not None:
            embed_ns = getattr(npu_router, "embed_model", "tinyclip")
            with suppress(Exception):
                prefix_cache.record(
                    final_plan.chosen.endpoint.id,
                    last_emb,
                    prompt_tokens=plan.prompt_tokens,
                    namespace=embed_ns,
                )
    return final_plan, decision


# --------------------------------------------------------------- HTTP server --


def make_mesh_server(router: FleetMeshRouter, bind: str = "127.0.0.1", port: int = 18092) -> ThreadingHTTPServer:
    """Create the OpenAI + Splice + OECP-1.0 L0 HTTP server for a FleetMeshRouter."""

    class MeshHandler(LimitedHandler):
        disable_nagle_algorithm = True

        def _reply(
            self, status: int, payload: Mapping[str, Any], extra_headers: Mapping[str, str] | None = None
        ) -> None:
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for k, v in (extra_headers or {}).items():
                if v:
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            path = parsed.path
            if path == "/health":
                health_payload: dict[str, Any] = {
                    "status": "ok",
                    "mode": "fleet-mesh",
                    "spec_decode_active": False,
                }
                pruner = router.npu_tool_pruner or router._ondemand_tool_pruner
                if pruner is not None:
                    stats_fn = getattr(pruner, "stats", None) or getattr(pruner, "telemetry", None)
                    if callable(stats_fn):
                        health_payload["npu_tool_pruner"] = stats_fn()
                turn_compactor = router.npu_turn_compactor or router._ondemand_turn_compactor
                if turn_compactor is not None:
                    tc_stats_fn = getattr(turn_compactor, "stats", None) or getattr(
                        turn_compactor, "telemetry", None
                    )
                    if callable(tc_stats_fn):
                        health_payload["npu_turn_compactor"] = tc_stats_fn()
                egress_shield = router.npu_egress_shield or router._ondemand_egress_shield
                if egress_shield is not None:
                    es_stats_fn = getattr(egress_shield, "stats", None) or getattr(
                        egress_shield, "telemetry", None
                    )
                    if callable(es_stats_fn):
                        health_payload["npu_egress_shield"] = es_stats_fn()
                anti_spiral = router.npu_anti_spiral or router._ondemand_anti_spiral
                if anti_spiral is not None:
                    as_stats_fn = getattr(anti_spiral, "stats", None) or getattr(
                        anti_spiral, "telemetry", None
                    )
                    if callable(as_stats_fn):
                        health_payload["npu_anti_spiral"] = as_stats_fn()
                self._reply(200, health_payload)
            elif path == "/metrics":
                from hccomposer.npu_metrics import PROMETHEUS_CONTENT_TYPE, render_prometheus_metrics

                payload_bytes = render_prometheus_metrics(router.npu_status()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", PROMETHEUS_CONTENT_TYPE)
                self.send_header("Content-Length", str(len(payload_bytes)))
                self.end_headers()
                self.wfile.write(payload_bytes)
            elif path == "/v1/models":
                self._reply(
                    200,
                    {"object": "list", "data": [{"id": mid, "object": "model"} for mid in router.models_list()]},
                )
            elif path == "/v1/splice/ready":
                ok, body = router.ready()
                self._reply(200 if ok else 503, body)
            elif path == "/v1/splice/stats":
                self._reply(200, router.stats())
            elif path == "/v1/splice/mesh/status":
                self._reply(200, router.status())
            elif path == "/v1/npu/status":
                self._reply(200, router.npu_status())
            elif path == "/v1/splice/mesh/plan":
                qs = urllib.parse.parse_qs(parsed.query)
                model = qs.get("model", ["splice"])[0]
                try:
                    prompt_tokens = int(qs.get("prompt_tokens", ["2048"])[0])
                    output_tokens = int(qs.get("output_tokens", ["128"])[0])
                    priority = int(qs.get("priority", ["1"])[0])
                except ValueError:
                    self._reply(400, {"error": {"code": 400, "message": "numeric query params must be integers"}})
                    return
                prefix_hash = qs.get("prefix_hash", [""])[0]
                try:
                    route_plan = router.plan_route(
                        {"model": model},
                        prefix_hash=prefix_hash,
                        prompt_tokens=prompt_tokens,
                        priority=priority,
                    )
                except MeshError as exc:
                    self._reply(exc.status, {"error": {"code": exc.status, "message": str(exc)}})
                    return
                try:
                    drafter_dict: dict[str, Any] | None = router.plan_drafter_offload(
                        prompt_tokens=prompt_tokens,
                        output_tokens=output_tokens,
                    ).as_dict()
                except MeshError:
                    drafter_dict = None
                self._reply(200, {"route": route_plan.as_dict(), "drafter": drafter_dict})
            elif path in ("/.well-known/oecp", "/v1/oecp/capabilities"):
                host_hdr = self.headers.get("Host") or f"{bind}:{port}"
                self._reply(200, router.oecp_capabilities(f"http://{host_hdr}"))
            else:
                self._reply(404, {"error": {"code": 404, "message": f"no route for {path}"}})

        def do_POST(self) -> None:
            self.close_connection = True
            path = urllib.parse.urlsplit(self.path).path
            if path not in ("/v1/chat/completions", "/v1/completions", "/v1/npu/prune_tree", "/v1/npu/evict_kv"):
                self._reply(404, {"error": {"code": 404, "message": f"no route for {path}"}})
                return
            try:
                body = self.read_object(MeshError)
            except json.JSONDecodeError as exc:
                self._reply(400, {"error": {"code": 400, "message": f"invalid JSON: {exc}"}})
                return
            except MeshError as exc:
                self._reply(exc.status, {"error": {"code": exc.status, "message": str(exc)}})
                return
            if path == "/v1/npu/prune_tree":
                try:
                    self._reply(200, router.prune_tree(body))
                except MeshError as exc:
                    self._reply(exc.status, {"error": {"code": exc.status, "message": str(exc)}})
                return
            if path == "/v1/npu/evict_kv":
                try:
                    self._reply(200, router.evict_kv(body))
                except MeshError as exc:
                    self._reply(exc.status, {"error": {"code": exc.status, "message": str(exc)}})
                return
            req_headers = {str(k): str(v) for k, v in self.headers.items()}
            try:
                if body.get("stream"):
                    extra_headers, events = router.stream_chat(body, headers=req_headers, endpoint_path=path)
                    with closing(events):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Cache-Control", "no-store")
                        for k, v in extra_headers.items():
                            if v:
                                self.send_header(k, v)
                        self.end_headers()
                        for chunk in events:
                            self.wfile.write(chunk)
                            self.wfile.flush()
                    return
                reply, extra_headers = router.complete_chat(body, headers=req_headers, endpoint_path=path)
                self._reply(200, reply, extra_headers=extra_headers)
            except MeshError as exc:
                self._reply(exc.status, {"error": {"code": exc.status, "message": str(exc)}})
            except (OSError, ValueError) as exc:
                self._reply(502, {"error": {"code": 502, "message": str(exc)}})

        def log_message(self, format: str, *args: object) -> None:
            pass

    return LimitedServer((bind, port), MeshHandler)
