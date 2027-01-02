"""Live routing: the planner picks a mode for each request, and the router runs it on llama.cpp servers.

A split (`xkv`) mode has two transports. Cross-engine splits run over xkv-bridge: when the decode endpoint
declares `"xkv": true` its url must be an `xkv.service` (python -m xkv.service) and the prefill endpoint must
declare `"prefill_node": "host:port"` naming an `xkv_disagg.py prefill-node`; the router POSTs the token-ized
prompt to `/v1/decode` with `prefill` set, the service fetches the prefill node's KV over the canonical XKV
wire (xkv.node -> transport.receive -> wire frames -> codecs) and decodes it, and the router validates the
returned descriptor through xkv-bridge's canonical `xkv/desc.py describe` subprocess (the lane boundary
forbids importing xkv here) so a service that did not really move XKV state fails the request. A cross-engine
offload is admitted only when `xkv/admit.py` says the pair is exact and the live client sum beats both
endpoints alone; an unverified pair is not selected. Homogeneous
llama.cpp splits keep the slot handoff fast path: the prefill server fills slot
KV_SLOT and saves it, the decode server
restores the file into the same slot and decodes with the restored prompt cache, and the router then erases that
slot, so no later request reuses KV state that another engine computed. Both servers either share one
--slot-save-path directory on the router's host, or the prefill server runs on another host and an
`hc-composer slot-relay` there serves its directory, from which the router copies the file into the decode
server's directory. The decode must report that it reused all but the last token of its prompt from the restored
slot: a decoder that recomputed the prompt would pass parity without testing the handoff. An engine whose erase
failed or timed out is quarantined, out of every mode, until a background erase succeeds. Each engine runs only
the roles that the route file gives it (prefill, decode or both). Every SpecFabric mode has no executor here and
never routes. The servers must serve only this router: llama.cpp's slot replies carry counts, not prompts, so the
router checks sizes and holds each engine's lock for the whole request.
"""

from __future__ import annotations

import hashlib
import http.client
import importlib.util
import ipaddress
import json
import math
import os
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from array import array
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, dataclass
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any, TypeVar, assert_never

from hccomposer import chat_stream, native_draft, tensorfold, yasakani
from hccomposer.convcache import ConversationCache
from hccomposer.egpu_health import DeviceHealth
from hccomposer.engine import KV_SLOT, complete_json, complete_native_json, json_object, positive_count, post_json
from hccomposer.handoff import (
    HANDOFF_MODEL,
    HandoffError,
    HandoffRouter,
    Node,
    http_node,
    open_post,
    stream_frames,
)
from hccomposer.parity import ParityLedger
from hccomposer.planfile import load_plan
from hccomposer.planner import Estimate, Mode, Request, Single, SpecFabric, UnifiedMemoryKV, XKVBridge, choose, estimate
from hccomposer.router_pool import (
    BATCHING_CHAT_FAMILIES,
    DEFAULT_BATCH_HEALTH_CACHE_S,
    DEFAULT_BATCH_MAX_INFLIGHT,
    DEFAULT_BATCH_MAX_INFLIGHT_TOKENS,
    DEFAULT_HTTP_POOL,
    ChatAdmissionGate,
    EgpuThermalError,
    EgpuWorkers,
    EngineRWLock,
    ReplayPrefixResponse,
    SlotAdmission,
    estimate_body_bytes,
    estimate_prompt_tokens,
    is_overload_error,
    parse_models_governor_ceiling,
    parse_priority,
    peek_first_sse_event,
    prefix_fingerprint,
    tune_socket,
)

from . import sandrunes
from .http_limits import LimitedHandler, LimitedServer

AUTO = "composer"
TIMEOUT_S = 600.0  # one engine call; a prompt adds to it, see _answer_timeout
MAX_TIMEOUT_S = 3600.0  # the longest http_node accepts
# About 100 tokens of plain text, a quarter of what the slowest arm of the 2026-12-23 RTX 3090 retest read in a second.
# engine_door.zig uses the same rate.
PROMPT_BYTES_PER_S = 400
HEALTH_TIMEOUT_S = 1.0
ERASE_TIMEOUT_S = 5.0  # an erase moves no data, so a slower one counts as failed
_NATIVE_UINT_BYTES = array("I").itemsize


def _valid_token_ids(ids: list[int]) -> bool:
    for token in ids:
        if not isinstance(token, int) or isinstance(token, bool) or not 0 <= token < 2**32:
            return False
    return bool(ids)


class _RootPrefix:
    """One request's prefix snapshot, shared by owner lookup, admission and fallback."""

    def __init__(self, session: str, ids: Sequence[int], group_id: str | None = None):
        self.ids = tuple(ids)
        self.key = (session, _root_digest(self.ids, group_id))


@dataclass
class _RootLease:
    """A session-owned causal-prefix root retained on one engine.

    generation: stamped at creation; stale generations are dead evidence.
    refcount: in-flight requests holding the root; it cannot be evicted.
    dead: orphaned by a context rewrite/compaction (a later root of the same
          session does not extend it) - evicted before any live root.
    last_revisit: global request counter at the last hit; the eviction gap is
          measured in interleaved requests, never wall time.
    """
    session: str
    engine: str
    generation: int
    refcount: int
    expires_at: float
    root_ids: tuple[int, ...]
    last_revisit: int
    dead: bool = False
ROLES = frozenset({"prefill", "decode"})
_ROUTER_KEYS = frozenset({"session", "root_prefix", "root_epoch", "group_id", "decide_only", "parity",
                          "model", "loop_depth", "tenant_salt"})


# The fields of a request whose decode can resume from the prefill server's first token. Each one either leaves
# greedy output alone or acts on one token at a time. Any other field may carry state from the first token to the
# next (a stop string, a grammar, a sampler's random draws), and that state does not cross with the KV slot.
_RESUMABLE = _ROUTER_KEYS | {"prompt", "max_tokens", "temperature", "top_p", "top_k", "min_p", "seed", "stream",
                             "cache_prompt", "return_tokens", "ignore_eos", "logprobs"}


def _namespace_bytes(model: str | None = None, loop_depth: int = 0,
                     tenant_salt: str | None = None) -> bytes:
    """Length-prefixed encoding of the Dory-2.0 cache namespace fields, so a
    `(model, loop_depth, tenant_salt)` triple can never alias another triple
    by concatenation (each component carries its own length). Only
    non-default components are encoded: a caller that never namespaces keeps
    its digests bit-for-bit, the same contract `group_id` follows."""
    parts: list[bytes] = []
    if model:
        parts.append(b"m" + len(model.encode("utf-8")).to_bytes(4, "little") + model.encode("utf-8"))
    if loop_depth:
        if type(loop_depth) is not int or loop_depth < 0:
            raise ValueError(f"loop_depth must be an int >= 0, got {loop_depth!r}")
        parts.append(b"d" + loop_depth.to_bytes(4, "little"))
    if tenant_salt:
        parts.append(b"t" + len(tenant_salt.encode("utf-8")).to_bytes(4, "little") + tenant_salt.encode("utf-8"))
    return b"".join(parts)


def _root_digest(root_ids: Sequence[int], group_id: str | None = None,
                 model: str | None = None, loop_depth: int = 0,
                 tenant_salt: str | None = None) -> str:
    """Lease key for a retained causal prefix. A `group_id` salts the digest:
    ArtRL-style hot adapter/LoRA reloads rotate the group, so a reload orphans
    only that group's leases while every other group's prefix cache stays hot
    (Workbook #217). An absent/empty group hashes identically to an unsalted
    one, so a caller that never groups keeps its digests.

    The Dory-2.0 namespace fields fold in the same way: a KV/prefix entry is
    only ever reused when `(model, loop_depth, tenant_salt)` all match, so a
    multi-depth looped trunk or a second tenant can never collide with
    another namespace's entries. A caller that passes none of them keeps its
    digests bit-for-bit."""
    namespace = _namespace_bytes(model, loop_depth, tenant_salt)
    if group_id:
        # group_id is not length-prefixed like the namespace fields; the
        # separator only stays unambiguous while group_id cannot hold a NUL.
        # 'a\x00b\x00\x00' + ids would otherwise hash identically to 'a' +
        # ids[98, ...] — a forgeable group boundary, and group_id is
        # request-controlled.
        if "\x00" in group_id:
            raise ValueError("group_id must not contain NUL bytes")
        namespace = group_id.encode("utf-8") + b"\x00" + namespace
    digest = hashlib.sha256(namespace)
    # array() can interpret other sequences as prepacked bytes, not IDs.
    if _NATIVE_UINT_BYTES == 4 and type(root_ids) in (list, tuple):
        words = array("I", root_ids)
        if sys.byteorder != "little":
            words.byteswap()
        digest.update(words)
    else:
        digest.update(b"".join(i.to_bytes(4, "little") for i in root_ids))
    return digest.hexdigest()[:16]


# Qwen4's chat template renders the reasoning-effort instruction in the leading
# system turn, so the effort level lands at token index 9 of the prompt. A
# mid-session change rewrites that token and invalidates the entire retained
# radix KV prefix - the lease is evidence for a prefix that no longer exists.
QWEN4_EFFORT_TOKEN_INDEX = 9
DEFAULT_REASONING_EFFORT = "high"  # Qwen4 THINKING_MAPPING default (None, None)
_EFFORT_ALIASES = {"none": "off", "minimal": "low", "medium": "high", "max": "xhigh"}


def _reasoning_effort(body: Mapping[str, Any]) -> str | None:
    """The Qwen4 reasoning effort a request renders, in the encoder's vocabulary
    (off/low/high/xhigh). Reads `reasoning_effort` or
    `chat_template_kwargs.reasoning_effort`, folds the chat door's aliases, and
    treats enable_thinking=False as off. None when the request says nothing."""
    kwargs = body.get("chat_template_kwargs")
    kwargs = kwargs if isinstance(kwargs, Mapping) else {}
    raw = kwargs.get("reasoning_effort", body.get("reasoning_effort"))
    enable = kwargs.get("enable_thinking", body.get("enable_thinking"))
    if raw is not None:
        if not isinstance(raw, str) or not raw.strip():
            raise RouteError(400, "reasoning_effort must be a non-empty string")
        effort = raw.strip().lower()
        return _EFFORT_ALIASES.get(effort, effort)
    if enable is False:
        return "off"
    return None


T = TypeVar("T")


@dataclass(frozen=True)
class Endpoint:
    """A serving endpoint: its base URL, the model id it serves, its --slot-save-path as the router's host sees it
    or the URL of the slot relay that serves that directory from another host, and the roles it may run. `xkv` marks the
    url as an xkv-bridge decode service (python -m xkv.service) instead of a llama-server; `prefill_node` names the
    endpoint's xkv-bridge prefill node ("host:port", an `xkv_disagg.py prefill-node`) for xkv handoffs."""

    url: str
    model: str
    slot_dir: Path | None = None
    relay: str | None = None
    roles: frozenset[str] = ROLES
    xkv: bool = False
    prefill_node: str | None = None
    prefix_tokens: int = 0
    offload_proof: Mapping[str, Any] | None = None
    managed: bool = False  # splice-engine-door: takes session/root_prefix leases on /v1/completions
    family: str = ""
    capabilities: Mapping[str, Any] | None = None
    # Caller-facing model ids beyond `model` that route to this endpoint; the
    # wire model stays the canonical `model` (same contract the native door
    # gives route.json "aliases").
    aliases: tuple[str, ...] = ()
    # Batching chat passthrough controls (0/1 = legacy exclusive lock).
    max_inflight: int = 1
    max_inflight_tokens: int = 0
    prefix_warmup: bool = False
    health_cache_s: float = 0.0
    external_gpu: bool = False
    egpu_bus: str | None = None


class RouteError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _xkv_desc_cli() -> Path:
    """xkv-bridge's canonical descriptor validator: `$HCC_XKV_BRIDGE`, a sibling `xkv-bridge/` checkout of
    this repo, or an installed `xkv` package (located, never imported — the lane boundary forbids importing
    xkv into the composer process, so the canonical parser runs as a subprocess, the same pattern
    layer-splice uses for xkv.wshare)."""
    override = os.environ.get("HCC_XKV_BRIDGE")
    roots = [Path(override)] if override else []
    roots += [parent / "xkv-bridge" for parent in Path(__file__).resolve().parents]
    spec = importlib.util.find_spec("xkv")
    if spec is not None and spec.origin:
        roots.append(Path(spec.origin).parent.parent)
    for root in roots:
        cli = root / "xkv" / "desc.py"
        if cli.is_file():
            return cli
    raise RouteError(503, "xkv-bridge is not on this host; the router cannot run a cross-engine xkv handoff")


def _xkv_admit_cli() -> Path:
    cli = _xkv_desc_cli().with_name("admit.py")
    if not cli.is_file():
        raise RouteError(503, "xkv-bridge is not on this host; the router cannot admit a cross-engine handoff")
    return cli


def _xkv_refusal(
    proof: Mapping[str, Any] | None, prompt_tokens: int, *, live: Mapping[str, Any] | None = None,
    complete: bool = False, timing: bool = True, observed: Mapping[str, Any] | None = None,
) -> str | None:
    """None means the canonical admit CLI admitted the pair. The decision stays in xkv/admit.py."""
    payload = json.dumps({
        "proof": proof, "prompt_tokens": prompt_tokens, "live": live, "complete": complete,
        "timing": timing, "observed": observed,
    })
    try:
        proc = subprocess.run(
            [sys.executable, str(_xkv_admit_cli()), "check"],
            input=payload, capture_output=True, text=True, timeout=30,
        )
    except subprocess.TimeoutExpired as e:
        raise RouteError(502, "the xkv admit CLI timed out") from e
    if proc.returncode not in (0, 1):
        raise RouteError(502, f"the xkv admit CLI failed: {proc.stderr.strip()!r}")
    try:
        out = json.loads(proc.stdout)
    except ValueError as e:
        raise RouteError(502, f"the xkv admit CLI returned unparseable JSON: {e}") from e
    if out.get("admitted") is True and proc.returncode == 0 and out.get("reason") is None:
        return None
    reason = out.get("reason")
    if not isinstance(reason, str) or not reason:
        raise RouteError(502, "the xkv admit CLI refused without a reason")
    return reason


def _offload_observed(desc: Mapping[str, Any], decode_model: str, live: Mapping[str, Any]) -> dict[str, Any]:
    extra = desc.get("extra") if isinstance(desc.get("extra"), dict) else {}
    prec = extra.get("weight_precision") if isinstance(extra.get("weight_precision"), dict) else {}
    shapes = desc.get("state_shapes") if isinstance(desc.get("state_shapes"), dict) else {}
    k = desc.get("k") if isinstance(desc.get("k"), dict) else {}
    v = desc.get("v") if isinstance(desc.get("v"), dict) else {}
    return {
        "model_id": desc.get("model_id"),
        "decode_model_id": decode_model,
        "n_layer": desc.get("n_layer"),
        "n_head_kv": desc.get("n_head_kv"),
        "head_dim": desc.get("head_dim"),
        "head_dim_v": desc.get("head_dim_v"),
        "rope_style": desc.get("rope_style"),
        "k_encoding": k.get("encoding"),
        "v_encoding": v.get("encoding"),
        "layer_formats": bool(desc.get("layer_formats")),
        "state_shapes": shapes,
        "weight_hash": prec.get("content_hash"),
        "decode_weight_hash": live.get("decode_weight_hash"),
        "tokens_equal": live.get("prompt_ids_equal") is True,
        "recurrent_ok": not shapes or live.get("recurrent_ok") is True,
        "clocks_consistent": live.get("clocks_consistent") is True,
    }


def _xkv_desc(reply: Mapping[str, Any]) -> Mapping[str, Any]:
    """The decode service must echo the wire descriptor of the state it actually received; the router parses
    it with xkv-bridge's canonical descriptor CLI (`xkv/desc.py describe`, a stdlib-only subprocess), so a
    reply that did not cross the canonical XKV path fails here."""
    raw = reply.get("desc")
    if not isinstance(raw, str):
        raise RouteError(502, f"the xkv service returned no wire descriptor: {reply!r}")
    try:
        proc = subprocess.run(
            [sys.executable, str(_xkv_desc_cli()), "describe"],
            input=raw, capture_output=True, text=True, timeout=30,
        )
    except subprocess.TimeoutExpired as e:
        raise RouteError(502, "the xkv descriptor CLI timed out") from e
    if proc.returncode != 0:
        raise RouteError(
            502, f"the xkv service returned a descriptor that is not canonical XKV: {proc.stderr.strip()!r}"
        )
    try:
        return json.loads(proc.stdout)
    except ValueError as e:
        raise RouteError(502, f"the xkv descriptor CLI returned unparseable JSON: {e}") from e


@dataclass(frozen=True)
class Decision:
    mode: str
    forced: bool
    estimate: Estimate
    prompt_tokens: int
    gated: tuple[str, ...]
    unavailable: tuple[str, ...]


def needs(mode: Mode) -> tuple[tuple[str, str], ...]:
    """The (engine, role) pairs that a mode runs."""
    match mode:
        case Single(engine):
            return ((engine.name, "prefill"), (engine.name, "decode"))
        case XKVBridge() | UnifiedMemoryKV():
            return ((mode.prefill.name, "prefill"), (mode.decode.name, "decode"))
        case SpecFabric():
            return ((mode.draft.name, "decode"), (mode.target.name, "prefill"), (mode.target.name, "decode"))
        case _:
            assert_never(mode)


def engines_of(mode: Mode) -> tuple[str, ...]:
    return tuple(dict.fromkeys(name for name, _ in needs(mode)))


def _fetch(url: str, path: Path, size: int) -> None:
    """Downloads a slot file into path and refuses any length but size. The copy stops one byte past size, so a
    wrong relay cannot fill the decode host's slot directory before the fallback starts."""
    left = size
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response, path.open("wb") as out:
            while chunk := response.read(min(1 << 22, left + 1)):
                if len(chunk) > left:
                    raise OSError(f"the slot relay {url} sent more than the {size} bytes saved")
                out.write(chunk)
                left -= len(chunk)
    except http.client.HTTPException as error:  # a non-HTTP peer raises these; they are not OSErrors
        raise OSError(f"the slot relay transfer from {url} failed: {error!r}") from error
    if left:
        raise OSError(f"the slot relay {url} sent {size - left} of the {size} bytes saved")


def _read_health_json(response) -> Any:
    """Read a health-probe JSON body, avoiding an EOF hang if an HTTP/1.0
    handler omits Content-Length on a keep-alive connection."""
    raw_resp = getattr(response, "_resp", response)
    if (
        getattr(raw_resp, "version", 11) == 10
        and getattr(raw_resp, "length", None) is None
        and not getattr(raw_resp, "chunked", False)
        and hasattr(response, "read1")
    ):
        buf = bytearray()
        while len(buf) < 1_048_576:
            chunk = response.read1(65536)
            if not chunk:
                break
            buf.extend(chunk)
            try:
                return json.loads(buf)
            except json.JSONDecodeError:
                continue
        return json.loads(buf)
    return json.loads(response.read())


def _probe_models_health(
    endpoint: Endpoint, timeout_s: float, gate: ChatAdmissionGate | None = None,
) -> bool:
    if "://" not in endpoint.url:
        # an in-process engine (e.g. an mlx verify model directory): healthy iff the model exists
        return Path(endpoint.url).exists()
    try:
        if endpoint.xkv:
            with DEFAULT_HTTP_POOL.request("GET", f"{endpoint.url}/v1/health", timeout_s=timeout_s) as response:
                health = json_object(_read_health_json(response))
                return response.status == 200 and bool(health.get("engine") and health.get("model"))
        # the same health contract discovery uses — /v1/models answering a data list —
        # because not every OpenAI surface serves /health (Ollama 404s it)
        with DEFAULT_HTTP_POOL.request("GET", f"{endpoint.url}/v1/models", timeout_s=timeout_s) as response:
            doc = _read_health_json(response)
            ok = response.status == 200 and isinstance(doc.get("data"), list)
            if ok and gate is not None:
                ceiling = parse_models_governor_ceiling(doc, endpoint.model)
                if ceiling is not None:
                    gate.observe_governor(ceiling)
            return ok
    except (OSError, ValueError, http.client.HTTPException):
        return False


def _healthy(endpoint: Endpoint, timeout_s: float) -> bool:
    return _probe_models_health(endpoint, timeout_s)


_DEFAULT_HEALTHY = _healthy


def _answer_timeout(body: Mapping[str, Any] | bytes) -> float:
    """Seconds to wait for an answer to `body`. A buffered engine is silent until its last token, so a wait cannot
    tell a long prompt from a dead engine. It grows with the request, and a short one still fails as soon as before."""
    size = len(body) if isinstance(body, bytes) else estimate_body_bytes(body)
    return min(TIMEOUT_S + size / PROMPT_BYTES_PER_S, MAX_TIMEOUT_S)


class Router:
    def __init__(
        self,
        modes: Sequence[tuple[Mode, str | None]],
        endpoints: Mapping[str, Endpoint],
        ledger: ParityLedger,
        specfabric_executor: bool = False,
        handoff: HandoffRouter | None = None,
        kv_quota_tokens: int = 0,
        conversation_cache_mib: float = 0,
        hardware_gated: Mapping[str, str] | None = None,
        egpu_thermal_threshold: int | None = None,
    ):
        self.handoff = handoff
        self.hardware_gated = dict(hardware_gated or {})
        self.modes = {mode.label: (mode, fingerprint) for mode, fingerprint in modes}
        missing = {name for mode, _ in modes for name in engines_of(mode)} - set(endpoints)
        if missing:
            raise ValueError(f"the plan names engines with no endpoint: {sorted(missing)}")
        self.endpoints = dict(endpoints)
        self.ledger = ledger
        # The route file sets this when a spec-fabric front door runs the
        # mode: the router then plans it instead of gating it out.
        self._specfabric_executor = specfabric_executor
        self._locks = {name: threading.Lock() for name in self.endpoints}
        self._egpu_workers = EgpuWorkers(
            {name: ep.url for name, ep in self.endpoints.items() if ep.external_gpu},
            buses={name: ep.egpu_bus for name, ep in self.endpoints.items()
                   if ep.egpu_bus is not None and _loopback_endpoint(ep.url)},
            thermal_threshold=egpu_thermal_threshold,
        )
        self._slots: dict[str, sandrunes.SlotPool] = {}
        self.slot_telemetry = sandrunes.SlotTelemetry()
        self._chat_gates: dict[str, ChatAdmissionGate] = {
            name: ChatAdmissionGate(
                engine=name,
                egpu_workers=self._egpu_workers,
                max_inflight=ep.max_inflight,
                max_inflight_tokens=ep.max_inflight_tokens,
                prefix_warmup=ep.prefix_warmup,
                governor_url=ep.url if "://" in ep.url else None,
                poll_governor=False,
            )
            for name, ep in self.endpoints.items()
            if ep.max_inflight > 1
        }
        self._rwlocks = {name: EngineRWLock() for name in self._chat_gates}
        self._health_locks = {name: threading.Lock() for name, ep in self.endpoints.items() if ep.health_cache_s > 0}
        self._health_cache: dict[str, float] = {}
        # Engines whose slot may still hold KV state that another engine computed, because its erase failed.
        self._quarantined: set[str] = set()
        self._retries: dict[str, threading.Thread] = {}
        self._retry_lock = threading.Lock()
        # Session-owned root leases retained across waves,
        # outside the disposable transfer slots. Key: (session, root digest).
        # Generation is a monotonic counter: a dropped or expired lease never
        # validates again - the next request re-fills under a new generation.
        self._roots: dict[tuple[str, str], _RootLease] = {}
        self._root_generation = 0
        self._root_ttl_s = 3600.0
        # Eviction budget and ranking counter (CoRE/APP): the gap a
        # root went unreferenced is counted in interleaved requests, so
        # ranking survives bursty wall-clock traffic. A session can pin
        # several roots; the budget bounds the total across sessions.
        self._max_roots = 64
        self._root_counter = 0
        # PARK: a session idle near its mean inter-arrival is closest
        # to returning - raw LRU evicts exactly the wrong root. Track each
        # session's inter-arrival EWMA in request count and evict by overdue
        # ratio (gap / mu), not absolute gap.
        self._session_last: dict[str, int] = {}
        self._session_mu: dict[str, float] = {}
        # OECP-1 admission budget (SPEC OECP_ERR_CAPACITY): the sum of
        # retained root-prefix tokens across sessions, not just the lease
        # count, bounds the KV cache. 0 = no token quota (count only).
        if kv_quota_tokens < 0:
            raise ValueError("kv_quota_tokens must be >= 0")
        self._kv_quota_tokens = kv_quota_tokens
        # KV prefix-cache metrics: _root_counter already counts lease requests
        # 1:1 (it is the visit index), so only outcomes need their own counters.
        self._kv_hits = 0
        self._kv_refusals = 0
        # Qwen4 token-9 session pin: the reasoning_effort a warm session
        # rendered, so a mid-session change can warn and drop the prefix
        # leases that the rewritten token 9 invalidated.
        self._session_effort: dict[str, str] = {}
        # Host-RAM conversation parking (--conversation-cache-mib): evicted,
        # expired, dropped or migrated roots leave composer-side evidence here
        # so a returning session re-admits its lease instead of going cold.
        value = conversation_cache_mib or 0
        try:
            mib = float(value)
        except (TypeError, ValueError, OverflowError) as error:
            # a route file can carry any JSON number: 10**400 overflows float()
            raise ValueError(
                f"conversation_cache_mib must be a finite non-negative number of MiB, got {value!r}") from error
        # nan passes a bare < 0 vacuously, and both inf and a merely huge mib
        # overflow int(mib * 2**20) into a traceback instead of a refusal
        if not math.isfinite(mib) or mib < 0:
            raise ValueError(
                f"conversation_cache_mib must be a finite non-negative number of MiB, got {value!r}")
        if not math.isfinite(mib * 2 ** 20):
            raise ValueError(f"conversation_cache_mib {mib!r} MiB is past what a byte cap can hold")
        self._convcache = ConversationCache(int(mib * 2 ** 20)) if mib > 0 else None

    def handoff_node(self, *, engine: str, **options: Any) -> Node:
        """Bind a chat tier to a declared single, not an arbitrary model or a KV split.

        The node's own managed door still controls Reflex and Conductor. Hold its
        normal engine lock for this call only, never across a scorer or another tier.
        """
        entry = self.modes.get(f"single:{engine}")
        if not entry or not isinstance(entry[0], Single) or self._role_gap(entry[0]):
            raise ValueError(f"handoff needs a single mode with both roles for {engine}")
        endpoint = self.endpoints[engine]
        if endpoint.xkv:
            raise ValueError(f"handoff needs a chat endpoint, not an xkv service: {engine}")
        node = http_node(url=f"{endpoint.url}/v1/chat/completions", model=endpoint.model, **options)

        def run(body: dict) -> dict:
            if not _healthy(endpoint, HEALTH_TIMEOUT_S):
                raise RouteError(503, f"{engine} not healthy")
            with self._holding(engine):
                return node.call(body)

        return Node(node.model, run, node.description, node.usd_per_million)

    def uses_handoff(self, model: str) -> bool:
        """Reject an unconfigured alias before templating/tokenizing on any engine.
        A pre-existing real model named 'handoff' still works without a handoff block."""
        if model != HANDOFF_MODEL:
            return False
        if self.handoff is not None:
            return True
        if any(ep.model == HANDOFF_MODEL for ep in self.endpoints.values()):
            return False
        raise RouteError(404, "handoff is not configured")

    def complete_handoff(self, body: Mapping[str, Any]) -> dict[str, Any]:
        if self.handoff is None or body.get("model") != HANDOFF_MODEL:
            raise RouteError(404, "expected a configured handoff model")
        try:
            return self.handoff.complete(body)
        except ValueError as error:
            raise RouteError(400, str(error)) from error
        except HandoffError as error:
            raise RouteError(502, str(error)) from error

    def probe_egpu_pool(self) -> dict[str, DeviceHealth]:
        """Sample every external device, even when the optional admission threshold is disabled."""
        return self._egpu_workers.probe_egpu_pool()

    def _check_egpu_pool(self) -> None:
        self._egpu_workers.refresh_health()
        if reason := self._egpu_workers.rejection:
            raise RouteError(503, reason)

    def _endpoint_healthy(self, name: str, endpoint: Endpoint) -> bool:
        gate = self._chat_gates.get(name)

        def check() -> bool:
            if _healthy is not _DEFAULT_HEALTHY:
                return _healthy(endpoint, HEALTH_TIMEOUT_S)
            return _probe_models_health(endpoint, HEALTH_TIMEOUT_S, gate)

        if name not in self._health_locks:
            return check()
        with self._health_locks[name]:
            if self._health_cache.get(name, 0.0) > time.monotonic():
                return True
            if not check():
                return False
            self._health_cache[name] = time.monotonic() + endpoint.health_cache_s
            return True

    @contextmanager
    def _chat_engine(
        self, body: Mapping[str, Any], *, stream: bool = False,
    ) -> Generator[tuple[str, Endpoint, Callable[[], None] | None, sandrunes.SlotUsage | None]]:
        """Hold the engine that serves the requested model. Available when no
        handoff block is configured; with a handoff block, only the explicit
        'handoff' model is accepted on the chat path, as before."""
        if self.handoff is not None:
            raise RouteError(404, "expected a configured handoff model")
        model = body.get("model")
        if not isinstance(model, str) or not model:
            raise RouteError(400, "model must be a string")
        engine = next((name for name, ep in self.endpoints.items()
                       if ep.model == model or model in ep.aliases), None)
        if engine is None:
            raise RouteError(404, f"no engine serves model {model!r}")
        endpoint = self.endpoints[engine]
        pool = self._slots.get(engine)
        if pool:
            healthy = pool.healthy(lambda: _healthy(endpoint, HEALTH_TIMEOUT_S))
        else:
            healthy = self._endpoint_healthy(engine, endpoint)
        if not healthy:
            raise RouteError(503, f"{engine} not healthy")
        self._check_egpu_pool()
        ready = None
        sandrunes_grant = False
        with ExitStack() as held:
            try:
                # A caller pin or parallel sampling can reserve arbitrary slots.
                # Parity runs cannot assume OECP concurrency_exact.
                if (pool and body.get("id_slot", -1) == -1 and body.get("n", 1) == 1
                        and not body.get("parity")):
                    ready = held.enter_context(pool.chat(body, stream=stream))
                    sandrunes_grant = not pool.upstream
                elif engine in self._rwlocks:
                    held.enter_context(self._rwlocks[engine].shared())
                else:
                    held.enter_context(self._exclusive(engine))
                self._check_quarantine(engine)
            except ValueError as error:
                raise RouteError(503, str(error)) from error
            # Batch gates admit each attempt later. Serial and native slot pools
            # already hold the chat slot here and do not halve their ceiling.
            usage = None
            if engine not in self._chat_gates:
                # The serial/native reservation may have waited through a thermal change.
                self._check_egpu_pool()
                active = self._egpu_workers.acquire(engine)
                held.callback(self._egpu_workers.release, engine)
                if sandrunes_grant:
                    usage = held.enter_context(self.slot_telemetry.admit(engine))
                SlotAdmission(active).emit(engine)
            try:
                yield engine, endpoint, ready, usage
            except EgpuThermalError as error:
                raise RouteError(503, str(error)) from error
            except RouteError:
                if pool:
                    pool.invalidate_health()
                elif engine in self._health_locks:
                    with self._health_locks[engine]:
                        self._health_cache.pop(engine, None)
                raise

    def _chat_body(self, engine: str, body: Mapping[str, Any], *, stream: bool) -> dict[str, Any]:
        forward = {**body, "model": self.endpoints[engine].model, "stream": stream}
        pool = self._slots.get(engine)
        if pool and pool.replay:
            # Request native checkpoint reuse without pinning a slot or
            # trimming text. The server alone can prove a token/state match.
            forward.setdefault("cache_prompt", True)
        return forward

    def _chat_headers(self, priority: str | None) -> dict[str, str] | None:
        if priority and priority.strip():
            return {"X-Darkhorse-Priority": priority.strip()}
        return None

    def complete_chat(self, body: Mapping[str, Any], *, priority: str | None = None) -> dict[str, Any]:
        """Forward a chat request to its engine, using that engine's native chat template."""
        with self._chat_engine(body) as (engine, endpoint, _, usage):
            gate = self._chat_gates.get(engine)
            forward = self._chat_body(engine, body, stream=False)
            timeout_s = _answer_timeout(forward)
            if gate is None:
                node = http_node(url=f"{endpoint.url}/v1/chat/completions", model=endpoint.model,
                                 timeout_s=timeout_s)
                try:
                    answer = chat_stream.checked_answer(node.call(forward))
                    if usage is not None:
                        usage.tokens = sandrunes.output_tokens(answer)
                    return answer
                except chat_stream.BROKEN as error:
                    # A refused, timed-out, 5xx or unreadable engine is not the caller's fault.
                    raise RouteError(502, f"{engine} failed: {error}") from error
            tokens = estimate_prompt_tokens(forward)
            prio = parse_priority(priority)
            pkey = prefix_fingerprint(forward) if gate.prefix_warmup else None
            payload = json.dumps(forward, allow_nan=False).encode()
            extra_headers = self._chat_headers(priority)
            last_error: Exception | None = None
            for attempt in range(3):
                lease = gate.acquire(tokens, priority=prio, prefix_key=pkey, timeout_s=timeout_s)
                overload = False
                ok = False
                try:
                    with open_post(
                        f"{endpoint.url}/v1/chat/completions", payload, timeout_s, headers=extra_headers
                    ) as response:
                        raw = response.read(4 * 1024 * 1024 + 1)
                    if len(raw) > 4 * 1024 * 1024:
                        raise ValueError("oversized reply")
                    answer = chat_stream.checked_answer(json.loads(raw))
                    lease.mark_warm()
                    ok = True
                    return answer
                except urllib.error.HTTPError as error:
                    last_error = error
                    detail = ""
                    try:
                        detail = error.read()[:300].decode(errors="replace")
                    except Exception:
                        pass
                    if is_overload_error(error.code, detail) and attempt < 2:
                        overload = True
                        gate.retries_total += 1
                    else:
                        raise RouteError(502, f"{engine} failed: {error}") from error
                except chat_stream.BROKEN as error:
                    last_error = error
                    if is_overload_error(None, str(error)) and attempt < 2:
                        overload = True
                        gate.retries_total += 1
                    else:
                        raise RouteError(502, f"{engine} failed: {error}") from error
                finally:
                    lease.release(overload=overload, ok=ok)
            raise RouteError(502, f"{engine} failed: {last_error}")

    def stream_chat(self, body: Mapping[str, Any], *, priority: str | None = None) -> Generator[bytes]:
        """The engine's SSE events as bytes. Failures before the first event raise
        RouteError. Close the generator to drop the engine call and free the engine."""
        with closing(self._stream_chat(body, priority=priority)) as events:
            for event in events:
                yield bytes(event)

    def _stream_chat(
        self, body: Mapping[str, Any], *, priority: str | None = None
    ) -> Generator[chat_stream.StreamPart]:
        with self._chat_engine(body, stream=True) as (engine, endpoint, ready, usage):
            gate = self._chat_gates.get(engine)
            forward = self._chat_body(engine, body, stream=True)
            payload = json.dumps(forward, allow_nan=False).encode()
            timeout_s = _answer_timeout(payload)
            if gate is None:
                try:
                    response = open_post(f"{endpoint.url}/v1/chat/completions", payload, timeout_s)
                    with response, closing(chat_stream.relay(response, engine)) as events:
                        if usage is not None:
                            events = usage.relay(events)
                        while ready is not None:
                            event = next(events, None)
                            if event is None:
                                return
                            # Only the staged prefill probe needs bytes for splitlines().
                            if sandrunes.generating(bytes(event)):
                                ready()
                                ready = None
                            yield event
                        yield from events
                except chat_stream.BROKEN as error:
                    raise RouteError(502, f"{engine} failed: {error}") from error
                return
            extra_headers = self._chat_headers(priority)
            tokens = estimate_prompt_tokens(forward)
            prio = parse_priority(priority)
            pkey = prefix_fingerprint(forward) if gate.prefix_warmup else None
            last_error: Exception | None = None
            for attempt in range(3):
                lease = gate.acquire(tokens, priority=prio, prefix_key=pkey, timeout_s=timeout_s)
                overload = False
                ok = False
                committed = False
                try:
                    response = open_post(
                        f"{endpoint.url}/v1/chat/completions", payload, timeout_s, headers=extra_headers
                    )
                    with response:
                        stream_source: Any = response
                        if response.headers.get_content_type() == "text/event-stream":
                            raw_first, first_lines = peek_first_sse_event(response, chat_stream.MAX_REPLY)
                            if (
                                raw_first
                                and is_overload_error(None, raw_first.decode("utf-8", "replace"))
                                and attempt < 2
                            ):
                                overload = True
                                gate.retries_total += 1
                                last_error = ValueError(raw_first.decode("utf-8", "replace").strip())
                                response._tainted = True
                                continue
                            stream_source = ReplayPrefixResponse(response, first_lines)
                        with closing(chat_stream.relay(stream_source, engine)) as events:
                            first = next(events)
                            lease.mark_warm()
                            committed = True
                            yield first
                            for event in events:
                                yield event
                    ok = True
                    return
                except StopIteration:
                    raise RouteError(502, f"{engine} failed: closed the stream without an event") from None
                except urllib.error.HTTPError as error:
                    last_error = error
                    detail = ""
                    try:
                        detail = error.read()[:300].decode(errors="replace")
                    except Exception:
                        pass
                    if not committed and is_overload_error(error.code, detail) and attempt < 2:
                        overload = True
                        gate.retries_total += 1
                    else:
                        raise RouteError(502, f"{engine} failed: {error}") from error
                except chat_stream.BROKEN as error:
                    last_error = error
                    if not committed and is_overload_error(None, str(error)) and attempt < 2:
                        overload = True
                        gate.retries_total += 1
                    else:
                        raise RouteError(502, f"{engine} failed: {error}") from error
                finally:
                    lease.release(overload=overload, ok=ok)
            raise RouteError(502, f"{engine} failed: {last_error}")

    def _engine_gap(self, mode: Mode, healthy: set[str]) -> str | None:
        with self._retry_lock:
            quarantined = self._quarantined.copy()
        reasons = [
            f"{name} not healthy" if name not in healthy else f"{name} quarantined: an erase of its slot failed"
            for name in engines_of(mode)
            if name not in healthy or name in quarantined
        ]
        return "; ".join(reasons) or None

    def _role_gap(self, mode: Mode) -> str | None:
        reasons = [f"{name} has no {role} role" for name, role in needs(mode) if role not in self.endpoints[name].roles]
        return "; ".join(reasons) or None

    def _xkv_pair(self, name: str) -> XKVBridge | None:
        # xkv.service accepts IDs only. Its paired prefill HTTP endpoint owns the tokenizer.
        return next((m for m, _ in self.modes.values()
                     if isinstance(m, XKVBridge) and m.decode.name == name
                     and not self.endpoints[m.prefill.name].xkv), None)

    def _executor_gap(self, mode: Mode) -> str | None:
        match mode:
            case Single(engine):
                if self.endpoints[engine.name].xkv and self._xkv_pair(engine.name) is None:
                    return "no paired tokenizer for the xkv service"
                return None
            case UnifiedMemoryKV():
                return "only the in-process KV runner can attach IOSurface"
            case XKVBridge():
                prefill, decode = self.endpoints[mode.prefill.name], self.endpoints[mode.decode.name]
                if decode.xkv:
                    return self._offload_gap(mode)
                if decode.slot_dir is None or (prefill.slot_dir != decode.slot_dir and prefill.relay is None):
                    return "no shared slot directory or slot relay joins its engines"
                return None
            case SpecFabric():
                if not self._specfabric_executor:
                    return "SpecFabric has no executor"
                target_ep = self.endpoints[mode.target.name]
                try:
                    deleg = None
                    if target_ep.family == "tensorfold":
                        deleg = tensorfold.delegation_from_mapping(target_ep.capabilities)
                    elif target_ep.family == "yasakani":
                        deleg = yasakani.delegation_from_mapping(target_ep.capabilities)
                    elif target_ep.family in native_draft.NATIVE_DRAFT_FAMILIES:
                        deleg = native_draft.delegation_from_mapping(target_ep.capabilities, target_ep.family)
                except ValueError as exc:
                    # A corrupt field on one engine must gate only this
                    # mode, not take the router down for every request.
                    return f"{target_ep.family} capabilities unreadable: {exc}"
                if deleg is not None and deleg.delegate_speculation:
                    return next(
                        (r for r in deleg.reasons if "speculation" in r),
                        f"{target_ep.family} native speculation active; delegating to prevent double-speculation",
                    )
                return None
            case _:
                assert_never(mode)

    def _offload_gap(self, mode: XKVBridge) -> str | None:
        prefill, decode = self.endpoints[mode.prefill.name], self.endpoints[mode.decode.name]
        if prefill.prefill_node is None:
            return f"{mode.prefill.name} has no prefill_node"
        proof = decode.offload_proof
        pair = proof.get("pair") if isinstance(proof, dict) else None
        if (
            not isinstance(pair, dict)
            or pair.get("prefill_model_id") != prefill.model
            or pair.get("decode_model_id") != decode.model
        ):
            return "unverified pair"
        try:
            return _xkv_refusal(proof, 1, timing=False)
        except RouteError as exc:
            return str(exc)

    def _serves(self, mode: Mode, model_id: str) -> bool:
        """Whether a mode can answer a request for a served model id: the
        single engine, or the output-owning side of a split — a specfabric
        draft only proposes tokens, so its own model id may differ."""
        def serves(endpoint: Endpoint) -> bool:
            return endpoint.model == model_id or model_id in endpoint.aliases

        match mode:
            case Single(engine):
                return serves(self.endpoints[engine.name])
            case SpecFabric():
                return serves(self.endpoints[mode.target.name])
            case XKVBridge() | UnifiedMemoryKV():
                return serves(self.endpoints[mode.decode.name])
            case _:
                assert_never(mode)

    def decide(self, prompt_tokens: int, max_tokens: int, model: str, healthy: set[str], *,
               retained_engine: str | None = None) -> Decision:
        request = Request(prompt_tokens, max_tokens)
        runnable: list[Mode] = []
        if model in self.hardware_gated:
            raise RouteError(503, f"{model}: {self.hardware_gated[model]}")
        unavailable = [f"{label}: {reason}" for label, reason in self.hardware_gated.items()]
        for label, (mode, _) in self.modes.items():
            gap = self._engine_gap(mode, healthy) or self._role_gap(mode) or self._executor_gap(mode)
            if gap:
                unavailable.append(f"{label}: {gap}")
            else:
                runnable.append(mode)
        if model != AUTO:
            if model in self.modes:
                mode = self.modes[model][0]
                if mode not in runnable:
                    raise RouteError(
                        503, next(reason for reason in unavailable if reason.startswith(f"{model}: ")))
                return Decision(model, True, estimate(mode, request), prompt_tokens, (), tuple(unavailable))
            serving = {id(mode) for mode, _ in self.modes.values() if self._serves(mode, model)}
            if not serving:
                raise RouteError(
                    404, f"unknown model {model!r}; use {AUTO!r}, a mode label, or a served model id")
            runnable = [mode for mode in runnable if id(mode) in serving]
            if not runnable:
                raise RouteError(503, f"no runnable mode serves {model!r}: {'; '.join(unavailable)}")
        if not any(isinstance(mode, Single) for mode in runnable):
            raise RouteError(503, f"no single engine can run: {'; '.join(unavailable)}")
        passed = self.ledger.active_fingerprints()
        plan = choose(
            runnable,
            request,
            active=lambda mode: isinstance(mode, Single) or self.modes[mode.label][1] in passed,
        )
        # A warm root biases only a runnable single mode for the requested
        # model (or alias). A split's decode engine can hold a lease without
        # being eligible to prefill on its own. This remains a preference,
        # not a forced mode, so a failed call can still fall back.
        chosen = plan.chosen
        if retained_engine is not None:
            chosen = next((e for e in plan.estimates if e.label == f"single:{retained_engine}"), chosen)
        return Decision(chosen.label, False, chosen, prompt_tokens, plan.gated, tuple(unavailable))

    def drop_root(self, session: str) -> int:
        """Drop every root lease a session holds; the next sibling re-fills
        under a new generation. Dropped generations never validate again.
        With a conversation cache the dropped roots park in host RAM - a
        resumed session re-admits its boundary instead of going cold."""
        with self._retry_lock:
            keys = [key for key, lease in self._roots.items() if lease.session == session]
            for key in keys:
                self._park_root(key, self._roots[key])
                del self._roots[key]
            self._session_effort.pop(session, None)
            return len(keys)

    def _kv_tokens_used(self) -> int:
        """Root-prefix tokens retained across every lease, dead or held:
        both still pin engine memory. Caller holds _retry_lock."""
        return sum(len(lease.root_ids) for lease in self._roots.values())

    def gc_sessions(self, session: str | None = None, keep_tokens: int | None = None) -> dict[str, Any]:
        """DELETE /sessions: tail-GC root leases and report KV usage.

        `session` restricts the sweep to one session; None sweeps them all.
        `keep_tokens=N` retains each lease whose root prefix fits in N
        tokens - the tail beyond N is garbage-collected (the OECP-1
        commit_rewind contract: the next request re-seeds under a new
        generation). Without keep_tokens every matching lease drops
        (session_close). Deleting a held lease's entry is safe: the holder
        keeps its object, and its generation never validates again.
        """
        with self._retry_lock:
            dropped: dict[str, int] = {}
            for key, lease in list(self._roots.items()):
                if session is not None and lease.session != session:
                    continue
                if keep_tokens is not None and len(lease.root_ids) <= keep_tokens:
                    continue
                del self._roots[key]
                dropped[lease.session] = dropped.get(lease.session, 0) + 1
            return {
                "dropped": sum(dropped.values()),
                "sessions": dropped,
                "kv_tokens_used": self._kv_tokens_used(),
                "kv_quota_tokens": self._kv_quota_tokens,
            }

    def _park_root(self, key: tuple[str, str], lease: _RootLease) -> None:
        """Callers hold _retry_lock: park the dead root's boundary in host RAM."""
        if self._convcache is not None:
            self._convcache.park(lease.session, key[1], lease.engine, lease.root_ids)

    def _root_lease(self, root: _RootPrefix, engine: str) -> tuple[_RootLease | None, int, bool]:
        """Acquire the session's root lease on `engine`; returns (lease, lease_new, parked).

        lease_new is 1 when this call creates or re-creates the lease, 0 when
        it lands on a retained one (lease admission, NOT a measured physical
        refill). parked is True when the admission recovered a root the
        conversation cache had parked - the lease was cold but the routing
        evidence survived, which is the case a group_id rotation relies on.
        A refused admission runs leaseless rather than evict an in-flight
        hold, including when the held copy has expired or must migrate.
        A changed prefix digest is a different lease; an expired or dropped
        lease re-fills with a new generation.
        """
        key, ids = root.key, root.ids
        session, digest = key
        with self._retry_lock:
            now = time.monotonic()
            self._root_counter += 1
            # Dead-suffix marking (rule 1): another root of the same
            # session that the new root does not extend is an orphaned
            # branch - the context was rewritten or compacted past it. An
            # extension keeps its ancestors alive; only forks/shrinks kill.
            for k, l in self._roots.items():
                if k[0] == session and k != key and l.root_ids != ids[:len(l.root_ids)]:
                    l.dead = True
            # Session inter-arrival for the PARK overdue ratio.
            prev_visit = self._session_last.get(session)
            if prev_visit is not None and self._root_counter > prev_visit:
                gap = float(self._root_counter - prev_visit)
                mu = self._session_mu.get(session, gap)
                self._session_mu[session] = 0.8 * mu + 0.2 * gap
            self._session_last[session] = self._root_counter
            stale = [k for k, lease in self._roots.items()
                     if lease.expires_at <= now and lease.refcount == 0]
            for k in stale:
                self._park_root(k, self._roots[k])
                del self._roots[k]
            lease = self._roots.get(key)
            if lease is not None and lease.expires_at <= now:
                # Only expired leases still held in-flight survived the sweep.
                # Keep the hold accounted for without reusing or extending its epoch.
                self._kv_refusals += 1
                return None, 1, False
            if lease is not None and lease.engine != engine:
                # Engine migration: the copy on the old engine is orphaned.
                # Same digest, new owner - dead evidence, never reuse. A
                # held lease migrates only after its request releases it;
                # this call runs leaseless instead of evicting in-flight.
                if lease.refcount > 0:
                    self._kv_refusals += 1
                    return None, 1, False
                self._park_root(key, lease)
                del self._roots[key]
                lease = None
            if lease is None:
                # A parked root is recovered evidence, not a resurrection: the
                # lease still re-admits fresh (new generation, cache_prompt on)
                # but the composer knows the boundary and owner survived.
                parked = self._convcache.lookup(session, digest, ids) is not None \
                    if self._convcache is not None else False
                quota = self._kv_quota_tokens
                if quota > 0:
                    # Refuse impossible token admissions before evicting for
                    # either limit. Freeing an idle slot cannot help if the
                    # new root plus all in-flight roots already exceed quota.
                    held_tokens = sum(len(lease.root_ids) for lease in self._roots.values()
                                      if lease.refcount > 0)
                    if held_tokens + len(ids) > quota:
                        self._kv_refusals += 1
                        return None, 1, parked
                while len(self._roots) >= self._max_roots and self._evict_one_root():
                    pass
                if len(self._roots) >= self._max_roots:
                    # Admission refusal (#260 review): every live lease is
                    # held in-flight - the request runs leaseless. Never
                    # evict a lease a request is extending.
                    self._kv_refusals += 1
                    return None, 1, parked
                if quota > 0:
                    while (self._kv_tokens_used() + len(ids) > quota and self._evict_one_root()):
                        pass
                    if self._kv_tokens_used() + len(ids) > quota:
                        # OECP_ERR_CAPACITY: the token budget cannot free
                        # enough because every live lease is held in-flight -
                        # same leaseless fallback as the count refusal.
                        self._kv_refusals += 1
                        return None, 1, parked
                self._root_generation += 1
                lease = _RootLease(session, engine, self._root_generation, 1,
                                   now + self._root_ttl_s, ids, self._root_counter)
                self._roots[key] = lease
                return lease, 1, parked
            # A live hit: refresh the lease and clear a conservative dead mark.
            lease.refcount += 1
            lease.expires_at = now + self._root_ttl_s
            lease.last_revisit = self._root_counter
            lease.dead = False
            self._kv_hits += 1
            return lease, 0, False

    def _pin_reasoning_effort(self, session: str, effort: str | None) -> dict[str, str] | None:
        """Pin a Qwen4 session's reasoning_effort; warn and drop warm leases on change.

        Token index 9 of the rendered prompt encodes the effort level, so a
        mid-session change rewrites that token and invalidates the entire radix
        KV prefix: the session's warm leases are evidence for a prefix the
        engine can no longer resume. A change on a warm session warns, drops
        those leases so the next admission is a cold re-fill (never a false
        hit), and re-pins the new effort. Returns {"from", "to"} on a change.
        """
        if effort is None:
            return None
        now = time.monotonic()
        with self._retry_lock:
            pinned = self._session_effort.get(session)
            warm = [key for key, lease in self._roots.items()
                    if lease.session == session and lease.expires_at > now]
            self._session_effort[session] = effort
            if not warm or pinned is None or pinned == effort:
                return None
            for key in warm:
                del self._roots[key]
        print(
            f"composer: session {session!r} changed reasoning_effort {pinned} -> {effort} on a warm "
            f"Qwen4 session; token {QWEN4_EFFORT_TOKEN_INDEX} invalidates the retained radix KV prefix "
            f"({len(warm)} lease(s) dropped)",
            file=sys.stderr, flush=True,
        )
        return {"from": pinned, "to": effort}

    def _release_root(self, lease: _RootLease) -> None:
        """End an in-flight hold so the lease becomes evictable again."""
        with self._retry_lock:
            lease.refcount -= 1

    def _evict_one_root(self) -> bool:
        """Evict one root lease under budget pressure; False when nothing is
        evictable (every live lease is held in-flight - never evict those).

        Order (CoRE/APP): dead suffixes orphaned by a context rewrite
        first; then extra copies of a digest several sessions share (the
        freshest copy stays); then the largest revisit gap in interleaved
        requests. In-flight leases (refcount > 0) are never evicted.
        """
        now = self._root_counter
        key: tuple[str, str] | None = None
        dead = [(k, l) for k, l in self._roots.items() if l.dead and l.refcount == 0]
        if dead:
            key = max(dead, key=lambda kv: now - kv[1].last_revisit)[0]
        else:
            digests: dict[str, list[tuple[tuple[str, str], _RootLease]]] = {}
            for k, l in self._roots.items():
                digests.setdefault(k[1], []).append((k, l))
            dupes = [(k, l) for ls in digests.values() if len(ls) > 1
                     for k, l in sorted(ls, key=lambda kv: kv[1].last_revisit)[:-1]
                     if l.refcount == 0]
            if dupes:
                key = max(dupes, key=lambda kv: now - kv[1].last_revisit)[0]
            else:
                live = [(k, l) for k, l in self._roots.items() if l.refcount == 0]
                if live:
                    # Overdue ratio: requests idle / the session's mean gap.
                    key = max(live, key=lambda kv: (now - kv[1].last_revisit)
                              / max(self._session_mu.get(kv[1].session, 1.0), 1.0))[0]
        if key is None:
            return False
        self._park_root(key, self._roots[key])
        del self._roots[key]
        return True

    def _root_engine(self, mode: Mode) -> str | None:
        """The engine whose seq state a root lease retains: the single engine,
        or the decode side of a split. SpecFabric has no seq here."""
        match mode:
            case Single(engine):
                return engine.name
            case XKVBridge():
                return mode.decode.name
            case _:
                return None

    def _root_owner(self, root: _RootPrefix) -> str | None:
        with self._retry_lock:
            lease = self._roots.get(root.key)
            if lease is not None and lease.expires_at > time.monotonic():
                return lease.engine
            # No live lease: a parked root still knows which engine last held
            # the boundary. Advisory only - the peek counts no hit; admission
            # in _root_lease counts the recovery once.
            if self._convcache is not None:
                parked = self._convcache.peek(*root.key)
                if parked is not None:
                    return parked.engine
            return None

    def metrics(self) -> dict[str, Any]:
        """Point-in-time metrics snapshot. `/metrics.json` serves this dict;
        `/metrics` renders the same numbers as Prometheus text.

        `kv_prefix_cache` covers the group_id-salted root-lease cache: a
        request is one `_root_lease` admission (the `_root_counter` index),
        a hit is reuse of a retained lease (`lease_new == 0`), and a refusal
        is a request that ran without a lease because it could not safely
        acquire one. `conversation_parking` mirrors the host-RAM park cache's
        own stats plus an occupancy ratio; it is None when the cache is
        disabled, the same posture the completion reply takes."""
        with self._retry_lock:
            requests, hits, refusals = self._root_counter, self._kv_hits, self._kv_refusals
            parking = self._convcache.stats() if self._convcache is not None else None
        kv: dict[str, Any] = {
            "requests": requests,
            "hits": hits,
            "refusals": refusals,
            "hit_rate": round(hits / requests, 4) if requests else None,
        }
        if parking is not None:
            cap = parking["cap_bytes"]
            parking["occupancy_ratio"] = round(parking["bytes"] / cap, 6) if cap else None
        result: dict[str, Any] = {
            "schema": "composer-metrics/1",
            "kv_prefix_cache": kv,
            "conversation_parking": parking,
        }
        if self._egpu_workers.health:
            result["egpu_pool"] = {name: asdict(sample) for name, sample in self._egpu_workers.health.items()}
        if self._chat_gates:
            result["chat_admission"] = {
                name: gate.stats() for name, gate in sorted(self._chat_gates.items())
            }
        return result

    def prometheus_metrics(self) -> str:
        """Prometheus exposition of metrics(). Gauges with no honest reading
        (a hit rate before the first request, occupancy with no cache
        configured) emit no line rather than a fabricated zero."""
        snapshot = self.metrics()
        kv = snapshot["kv_prefix_cache"]

        def series(name: str, help_text: str, kind: str, value: Any) -> list[str]:
            if value is None:
                return []
            return [
                f"# HELP {name} {help_text}",
                f"# TYPE {name} {kind}",
                f"{name} {value}",
            ]

        lines = [
            *series("hccomposer_kv_prefix_cache_requests_total",
                    "Root-lease admissions against the group_id-salted KV prefix cache.", "counter",
                    kv["requests"]),
            *series("hccomposer_kv_prefix_cache_hits_total",
                    "Admissions that landed on a retained prefix lease.", "counter", kv["hits"]),
            *series("hccomposer_kv_prefix_cache_refusals_total",
                    "Requests that ran leaseless - every live lease was held in-flight.", "counter",
                    kv["refusals"]),
            *series("hccomposer_kv_prefix_cache_hit_rate",
                    "Share of lease requests that reused a retained prefix.", "gauge",
                    kv["hit_rate"]),
        ]
        parking = snapshot["conversation_parking"]
        if parking is not None:
            lines += [
                *series("hccomposer_conversation_parking_parks_total",
                        "Roots parked into host RAM on eviction, expiry, drop or migration.", "counter",
                        parking["parks"]),
                *series("hccomposer_conversation_parking_hits_total",
                        "Parked roots recovered by a later admission.", "counter", parking["hits"]),
                *series("hccomposer_conversation_parking_misses_total",
                        "Parking lookups that found no recoverable root.", "counter", parking["misses"]),
                *series("hccomposer_conversation_parking_evictions_total",
                        "Parked roots dropped for cap pressure.", "counter", parking["evictions"]),
                *series("hccomposer_conversation_parking_entries",
                        "Roots currently parked in host RAM.", "gauge", parking["entries"]),
                *series("hccomposer_conversation_parking_bytes",
                        "Bytes currently held in the host-RAM parking cache.", "gauge", parking["bytes"]),
                *series("hccomposer_conversation_parking_capacity_bytes",
                        "Configured host-RAM parking cap.", "gauge", parking["cap_bytes"]),
                *series("hccomposer_conversation_parking_occupancy_ratio",
                        "bytes / cap of the host-RAM parking cache.", "gauge",
                        parking["occupancy_ratio"]),
            ]
        return "\n".join(lines) + "\n"

    def complete(self, body: Mapping[str, Any]) -> dict[str, Any]:
        received = time.perf_counter()
        prompt, max_tokens, model = body.get("prompt"), body.get("max_tokens", 16), body.get("model", AUTO)
        if self.uses_handoff(model):
            raise RouteError(400, "handoff requires /v1/chat/completions")
        prompt_ids = list(prompt) if isinstance(prompt, list) else None
        if not isinstance(prompt, str) and (prompt_ids is None or not _valid_token_ids(prompt_ids)):
            raise RouteError(400, "prompt must be one string or a non-empty array of token ids")
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise RouteError(400, "max_tokens must be a positive integer")
        if not isinstance(model, str):
            raise RouteError(400, "model must be a string")
        if "n_predict" in body:
            raise RouteError(400, "set the output length with max_tokens; the plan does not read n_predict")
        if body.get("stream"):
            raise RouteError(400, "streaming is not supported")
        session = body.get("session")
        root_prefix = body.get("root_prefix")
        if session is not None or root_prefix is not None:
            if prompt_ids is None:
                raise RouteError(400, "root leases need a token-id array prompt")
            if not isinstance(session, str) or not session:
                raise RouteError(400, "session must be a non-empty string")
            if not isinstance(root_prefix, int) or isinstance(root_prefix, bool) or not 0 < root_prefix <= len(prompt_ids):
                raise RouteError(400, "root_prefix must be a positive integer within the prompt")
        group_id = body.get("group_id")
        if group_id is not None:
            # ArtRL group routing (Workbook #217): the group salts the lease
            # digest so a hot adapter/LoRA reload rotates only its own cache
            # scope instead of flushing every retained root.
            if not isinstance(group_id, str) or not group_id or "\x00" in group_id:
                raise RouteError(400, "group_id must be a non-empty string without NUL bytes")
            if session is None or root_prefix is None:
                raise RouteError(400, "group_id scopes a root lease and requires session and root_prefix")
        # Qwen4 token-9 pin: reasoning_effort is rendered into the leading
        # system turn, so a mid-session change invalidates the whole retained
        # radix KV prefix. Warn and drop the stale leases before any routing
        # bias reads them; the new effort is pinned for the next turn.
        effort_repin = self._pin_reasoning_effort(session, _reasoning_effort(body)) \
            if session is not None and root_prefix is not None else None
        healthy = self._healthy_engines()
        if not healthy:
            raise RouteError(503, "no engine is healthy")
        if prompt_ids is not None:
            # IDs are exact already: the plan cost is their length, and the
            # array forwards verbatim - never detok/retok a cache boundary.
            prompt_tokens = len(prompt_ids)
        else:
            prompt_tokens = self._prompt_tokens(prompt, self._tokenizers(model, healthy))
        root = _RootPrefix(session, prompt_ids[:root_prefix], group_id) \
            if session and prompt_ids is not None else None
        owner = self._root_owner(root) if root is not None else None
        decision = self.decide(prompt_tokens, max_tokens, model, healthy, retained_engine=owner)
        if body.get("decide_only"):
            # Decision-only query for an external executor (the spec-fabric
            # front door): report the chosen mode and the endpoints the
            # caller needs to run it; the router holds no engine lock here.
            mode = self.modes[decision.mode][0]
            out: dict[str, Any] = {
                "mode": decision.mode,
                "forced": decision.forced,
                "prompt_tokens": decision.prompt_tokens,
                "estimate_s": {"ttft": decision.estimate.ttft_s, "total": decision.estimate.total_s},
                "gated": list(decision.gated),
                "unavailable": list(decision.unavailable),
                "endpoints": {
                    name: self.endpoints[name].url for name in engines_of(mode)
                },
            }
            if isinstance(mode, SpecFabric):
                out["specfabric"] = {
                    "draft": {"engine": mode.draft.name, "url": self.endpoints[mode.draft.name].url},
                    "target": {"engine": mode.target.name, "url": self.endpoints[mode.target.name].url},
                }
            return out
        start, stages = time.perf_counter(), {}
        body = {**body, "max_tokens": max_tokens, "prompt": prompt_ids if prompt_ids is not None else prompt}
        used, fallback = decision.mode, None
        # The lease is taken before the engine call: its refcount marks it
        # in-flight for the whole request so eviction under a concurrent
        # insert can never reclaim state this call is extending. A fallback
        # re-acquires on the new engine (migration re-fills).
        lease: _RootLease | None = None
        fills = 1
        parked = False
        if root is not None:
            eng = self._root_engine(self.modes[used][0])
            if eng is not None:
                lease, fills, parked = self._root_lease(root, eng)
        # A held lease means the engine should cache the root: set
        # cache_prompt unless the caller pinned it (a cold arm with an
        # explicit false stays cold - the lease fields stay honest either
        # way, fills just reports the re-evaluation).
        run_overrides = {"cache_prompt": True} if lease is not None and "cache_prompt" not in body else {}
        if lease is not None:
            run_overrides["root_epoch"] = lease.generation
        try:
            try:
                reply = self._run(self.modes[used][0], body, stages, **run_overrides)
            except (OSError, ValueError, RouteError) as error:
                if isinstance(error, RouteError) and error.status != 502:
                    raise
                if decision.forced:
                    raise RouteError(502, f"{used} failed: {type(error).__name__}: {error}") from error
                fallback = {"from": used, "error": f"{type(error).__name__}: {error}", "stages": stages}
                if lease is not None:
                    self._release_root(lease)
                    lease = None
                used, stages = self._best_single(Request(decision.prompt_tokens, max_tokens), model, used), {}
                if root is not None:
                    eng = self._root_engine(self.modes[used][0])
                    if eng is not None:
                        lease, fills, parked = self._root_lease(root, eng)
                run_overrides = {"cache_prompt": True} if lease is not None and "cache_prompt" not in body else {}
                if lease is not None:
                    run_overrides["root_epoch"] = lease.generation
                try:
                    reply = self._run(self.modes[used][0], body, stages, **run_overrides)
                except (OSError, ValueError) as error2:
                    raise RouteError(502, f"{used} failed after {fallback['from']} failed: {error2}") from error2
        finally:
            if lease is not None:
                self._release_root(lease)
        composer = {
            "mode": used,
            "planned": decision.mode,
            "forced": decision.forced,
            "prompt_tokens": decision.prompt_tokens,
            "estimate_s": {"ttft": decision.estimate.ttft_s, "total": decision.estimate.total_s},
            "routing_s": start - received,
            "elapsed_s": time.perf_counter() - start,
            "stages": stages,
            "gated": list(decision.gated),
            "unavailable": list(decision.unavailable),
        }
        if fallback:
            composer["fallback"] = fallback
        if group_id is not None:
            composer["group_id"] = group_id
        if effort_repin is not None:
            composer["reasoning_effort_repin"] = effort_repin
        if self._convcache is not None:
            composer["conversation_cache"] = self._convcache.stats()
        # Native /completion replies carry content/tokens but no choices -
        # normalize into the OpenAI envelope the public door answers with.
        if "choices" not in reply and isinstance(reply.get("content"), str):
            # Native llama.cpp: `stop` is true at every end incl. a token
            # limit - `stop_type` carries the real reason (limit|eos|word).
            stop_type = reply.get("stop_type")
            reply["choices"] = [{
                "index": 0, "text": reply["content"],
                "finish_reason": ("length" if stop_type == "limit"
                                  else "stop" if stop_type in ("eos", "word") or reply.get("stop")
                                  else "length"),
            }]
        # agent denominator contract: raw ids in choices AND at top
        # level, plus the timings block carrying root-lease evidence. Engines
        # emit them as `tokens` (llama-server return_tokens), the xkv surface
        # already as `token_ids`.
        if not isinstance(reply.get("token_ids"), list) and isinstance(reply.get("tokens"), list):
            reply["token_ids"] = list(reply["tokens"])
        if isinstance(reply.get("token_ids"), list):
            choices = reply.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict) \
                    and "token_ids" not in choices[0]:
                choices[0]["token_ids"] = list(reply["token_ids"])
        timings = dict(reply.get("timings") or {})
        # cache_n/prompt_n are emitted only when the engine measured them;
        # a default would fabricate evidence (HC#260 review).
        # 2609.15030: the deserialized prefix can cover at most input_n-1 -
        # the boundary token must always be re-evaluated, never re-applied.
        cache_n = timings.get("cache_n")
        if isinstance(cache_n, int) and prompt_ids is not None and cache_n > len(prompt_ids) - 1:
            raise RouteError(502, f"engine reported cache_n={cache_n} beyond input_n-1")
        # fills is a MEASURED physical refill: the engine evaluated rows
        # beyond the declared suffix this call (prompt_n > input-root).
        # lease_new is the separate admission flag (lease created or not).
        # Both stay absent when the engine reports no prompt_n.
        suffix_n = len(prompt_ids) - root_prefix if prompt_ids is not None and root_prefix else None
        prompt_n = timings.get("prompt_n")
        if suffix_n is not None and isinstance(prompt_n, int):
            timings["fills"] = 1 if prompt_n > suffix_n else 0
        # A managed door reports a measured restore as `restored`+`root_n`;
        # cache_n stays slot accounting, never an image cursor.
        if timings.get("restored") is True and isinstance(timings.get("root_n"), int):
            timings["restored_n"] = timings["root_n"]
        if lease is not None:
            timings["root_epoch"] = lease.generation
            timings["lease_new"] = fills
            timings["root_n"] = root_prefix
            # root_restore_ms stays ABSENT until the worker measures it;
            # a fabricated 0 is worse than no field.
        elif root is not None:
            timings["root_n"] = root_prefix  # requested boundary, no retention
        if parked:
            # The admission was cold but the conversation cache had parked
            # this boundary - routing evidence survived the drop.
            timings["root_parked"] = 1
        return {**reply, "model": used, "timings": timings, "composer": composer}

    def _healthy_engines(self) -> set[str]:
        """Healthy engines. A healthy quarantined engine gets one erase retry at a time, in the background, so a
        stuck engine never delays a request; a retry that succeeds ends the quarantine."""
        healthy = {name for name, endpoint in self.endpoints.items() if _healthy(endpoint, HEALTH_TIMEOUT_S)}
        with self._retry_lock:
            for name in sorted(self._quarantined & healthy):
                retry = self._retries.get(name)
                if retry is None or not retry.is_alive():
                    self._retries[name] = threading.Thread(target=self._retry_erase, args=(name,), daemon=True)
                    self._retries[name].start()
        return healthy

    def _retry_erase(self, name: str) -> None:
        with self._exclusive(name):
            self._erase(name)

    def _best_single(self, request: Request, model: str, failed: str) -> str:
        """The fallback after a split fails: health is probed again, because the failure may be an engine going down."""
        ready = self._healthy_engines()
        with self._retry_lock:
            ready -= self._quarantined
        singles = [
            m
            for m, _ in self.modes.values()
            if isinstance(m, Single) and m.engine.name in ready and m.label != failed
            and (model == AUTO or self._serves(m, model)) and not (self._role_gap(m) or self._executor_gap(m))
        ]
        if not singles:
            raise RouteError(503, "the split failed and no single engine can run")
        return choose(singles, request, active=lambda _: True).chosen.label

    def _tokenizers(self, model: str, healthy: set[str]) -> list[str]:
        """Every healthy engine, a forced mode's own engines first; all of them serve the same model."""
        own = [name for name in engines_of(self.modes[model][0]) if name in healthy] if model in self.modes else []
        return [name for name in [*own, *sorted(healthy - set(own))] if not self.endpoints[name].xkv]

    def _prompt_tokens(self, prompt: str, tokenizers: list[str]) -> int:
        for name in tokenizers:
            try:
                reply = json_object(post_json(f"{self.endpoints[name].url}/tokenize", {"content": prompt}, TIMEOUT_S))
            except (OSError, ValueError):
                continue
            if isinstance(reply.get("tokens"), list):
                return len(reply["tokens"])
        # OpenAI-only engines (Ollama, MLX-only surfaces) never answer /tokenize;
        # the planner needs only a cost estimate, so fall back to a chars/4 guess.
        return max(1, len(prompt) // 4)

    def _exclusive(self, name: str):
        if name in self._rwlocks:
            return self._rwlocks[name].exclusive()
        pool = self._slots.get(name)
        return pool.exclusive() if pool else self._locks[name]

    def _check_quarantine(self, *names: str) -> None:
        # Recheck after admission: a preceding erase may have failed while we waited.
        with self._retry_lock:
            quarantined = sorted(self._quarantined.intersection(names))
        if quarantined:
            raise ValueError(f"{', '.join(quarantined)} quarantined: an erase of its slot failed")

    @contextmanager
    def _holding(self, *names: str) -> Generator[None, None, None]:
        with ExitStack() as stack:
            for name in sorted(set(names)):
                stack.enter_context(self._exclusive(name))
            self._check_quarantine(*names)
            yield

    def _timed(self, stages: dict[str, Any], name: str, call: Callable[[], T]) -> T:
        start = time.perf_counter()
        result = call()
        stages[f"{name}_s"] = time.perf_counter() - start
        return result

    def _erase(self, name: str) -> bool:
        """Erases KV_SLOT on `name`. A failed erase quarantines the engine and a successful one releases it."""
        try:
            self._slot(self.endpoints[name], "erase", timeout_s=ERASE_TIMEOUT_S)
        except (OSError, ValueError):
            with self._retry_lock:
                self._quarantined.add(name)
            return False
        with self._retry_lock:
            self._quarantined.discard(name)
        return True

    def _complete(self, endpoint: Endpoint, body: Mapping[str, Any], **overrides: Any) -> Mapping[str, Any]:
        # Router-internal keys never reach the engine: session/root leases are
        # a composer concept, decide_only/parity steer the public door only.
        merged = {**body, **overrides}
        forward = {k: v for k, v in merged.items() if k not in _ROUTER_KEYS}
        timeout_s = _answer_timeout(forward)
        if endpoint.managed and merged.get("session") and isinstance(merged.get("root_prefix"), int):
            # Managed door (splice-engine-door): raw ids and the root lease
            # ride the OpenAI surface — the door forks on its parked image.
            # Never the native /completion shortcut here. The door needs an
            # unseen suffix: root_prefix == prompt length has no boundary
            # logits to continue from, so refuse before the engine call.
            prompt = merged.get("prompt")
            if isinstance(prompt, list) and merged["root_prefix"] >= len(prompt):
                raise RouteError(400, "root_prefix must leave an unseen suffix for a managed endpoint")
            forward["session"] = merged["session"]
            forward["root_prefix"] = merged["root_prefix"]
            forward["root_epoch"] = merged.get("root_epoch", 0)
            return complete_json(endpoint.url, endpoint.model, forward, timeout_s)
        if forward.get("return_tokens") or isinstance(forward.get("prompt"), list):
            # llama.cpp native /completion: token-id prompts, return_tokens
            # (raw ids incl EOS), cache_prompt and native cache_n/prompt_n.
            try:
                return complete_native_json(endpoint.url, forward, timeout_s)
            except urllib.error.HTTPError as error:
                if error.code != 404:
                    raise
        return complete_json(endpoint.url, endpoint.model, forward, timeout_s)

    def _slot(self, endpoint: Endpoint, action: str, timeout_s: float = TIMEOUT_S, **body: Any) -> Mapping[str, Any]:
        url = f"{endpoint.url}/slots/{KV_SLOT}?action={action}"
        return json_object(post_json(url, body, timeout_s))

    def _run(self, mode: Mode, body: Mapping[str, Any], stages: dict[str, Any], **overrides: Any) -> Mapping[str, Any]:
        match mode:
            case Single(engine):
                if self.endpoints[engine.name].xkv:
                    pair = self._xkv_pair(engine.name)
                    if pair is None:
                        raise RouteError(503, "no paired tokenizer for the xkv service")
                    return self._xkv_handoff(pair, body, stages, local=True)
                with self._holding(engine.name):
                    return self._timed(stages, "complete", lambda: self._complete(self.endpoints[engine.name], body, **overrides))
            case UnifiedMemoryKV():
                raise RouteError(503, "only the in-process KV runner can attach IOSurface")
            case XKVBridge():
                return self._handoff(mode, body, stages)
            case SpecFabric():
                raise RouteError(502, "SpecFabric requires the front-door executor")
            case _:
                assert_never(mode)

    def _handoff(self, mode: XKVBridge, body: Mapping[str, Any], stages: dict[str, Any]) -> Mapping[str, Any]:
        if self.endpoints[mode.decode.name].xkv:
            return self._xkv_handoff(mode, body, stages)
        return self._slot_handoff(mode, body, stages)

    def _xkv_handoff(
        self, mode: XKVBridge, body: Mapping[str, Any], stages: dict[str, Any], *, local: bool = False
    ) -> Mapping[str, Any]:
        """Cross-engine split over the canonical xkv-bridge: the prefill endpoint's `prefill_node` is an
        xkv_disagg prefill node and the decode endpoint's url is an `xkv.service`; the service runs
        xkv.node.fetch (transport.receive -> wire frames -> codecs) and feeds the stream to its engine."""
        prefill, decode = self.endpoints[mode.prefill.name], self.endpoints[mode.decode.name]
        if not local and prefill.prefill_node is None:
            raise RouteError(503, f"{mode.prefill.name} declares no prefill_node for the xkv handoff")
        held = time.perf_counter()
        with self._holding(mode.prefill.name, mode.decode.name):
            queue_s = time.perf_counter() - held
            ids = self._timed(stages, "tokenize", lambda: self._token_ids(prefill, body["prompt"]))
            req = {"prompt": ids, "n_gen": body["max_tokens"], "prefill": None if local else prefill.prefill_node}
            if not local and prefill.prefix_tokens:
                req["prefix_tokens"] = min(prefill.prefix_tokens, len(ids))
            if not local:
                # Whole-prefill stages are serial here, so measured overlap is zero.
                reason = _xkv_refusal(
                    decode.offload_proof, len(ids), live={"queue_s": queue_s, "overlap_s": 0.0},
                )
                if reason:
                    raise RouteError(502, reason)
                req["queue_s"] = queue_s
                req["overlap_s"] = 0.0
            try:
                out = self._timed(
                    stages, "xkv", lambda: json_object(post_json(f"{decode.url}/v1/decode", req, TIMEOUT_S * 8))
                )
            except urllib.error.HTTPError as e:
                raise RouteError(502, f"the xkv decode service refused the handoff: {e}") from e
        path = "local" if local else "remote"
        if out.get("path") != path:
            raise RouteError(502, f"the xkv service did not run the {path} path: {out.get('error', out)!r}")
        tokens = out.get("tokens")
        if not isinstance(tokens, list) or not tokens or any(type(t) is not int or t < 0 for t in tokens):
            raise RouteError(502, "the xkv service returned invalid token ids")
        if not local:
            desc = _xkv_desc(out)
            stages["kv_layers"] = desc["n_layer"]
            admission = out.get("admission")
            live = admission.get("live") if isinstance(admission, dict) else None
            if not isinstance(admission, dict) or admission.get("admitted") is not True or not isinstance(live, dict):
                raise RouteError(502, "the xkv offload was not admitted")
            echoed = live.get("queue_s")
            if type(echoed) is bool or type(echoed) not in (int, float) or echoed + 1e-9 < queue_s:
                raise RouteError(502, "the xkv service dropped measured queue")
            live = {**live, "client_wall_s": queue_s + stages["xkv_s"]}
            reason = _xkv_refusal(
                decode.offload_proof, len(ids), live=live, complete=True,
                observed=_offload_observed(desc, decode.model, live),
            )
            if reason:
                raise RouteError(502, reason)
            stages["xkv_admitted"] = True
            stages["xkv_queue_s"] = queue_s
        t = out.get("timings") or {}
        stages.update(
            kv_bytes=out.get("kv_bytes"), xkv_ttft_s=t.get("ttft_s"), xkv_kv_s=t.get("kv_s"),
            xkv_load_s=t.get("load_s"),
        )
        if "prefix_tokens" in req:
            if type(t.get("prefix_hit")) is not bool:
                raise RouteError(502, "xkv service did not confirm prefix negotiation")
            stages["xkv_prefix_hit"] = t["prefix_hit"]
            stages["xkv_prefix_tokens"] = req["prefix_tokens"]
        if "local_replay_at" in t:
            stages["xkv_local_replay_at"] = t["local_replay_at"]
        text = self._detokenize(prefill, tokens)
        return {
            "model": decode.model,
            "content": text,
            "tokens": tokens,
            "usage": {"prompt_tokens": len(ids), "completion_tokens": len(tokens)},
            "xkv": {"path": path, "prefill_node": req["prefill"], "kv_bytes": out.get("kv_bytes")},
        }

    def _token_ids(self, endpoint: Endpoint, prompt: str, **options: Any) -> list[int]:
        try:
            reply = json_object(post_json(f"{endpoint.url}/tokenize", {"content": prompt, **options}, TIMEOUT_S))
        except (OSError, ValueError) as e:
            raise RouteError(502, f"{endpoint.url}/tokenize failed: {e!r}") from e
        ids = reply.get("tokens")
        if not isinstance(ids, list) or not ids or not all(type(t) is int for t in ids):
            raise RouteError(502, f"{endpoint.url}/tokenize did not return token ids: {reply!r}")
        return ids

    def _detokenize(self, endpoint: Endpoint, tokens: list[int]) -> str:
        try:
            reply = json_object(post_json(f"{endpoint.url}/detokenize", {"tokens": tokens}, TIMEOUT_S))
        except (OSError, ValueError):
            return ""
        return reply.get("content", "") if isinstance(reply.get("content"), str) else ""

    def _slot_handoff(self, mode: XKVBridge, body: Mapping[str, Any], stages: dict[str, Any]) -> Mapping[str, Any]:
        """Homogeneous llama.cpp fast path: slot save/restore between two llama-servers sharing slot state.

        A greedy request keeps the prefill server's first token, and the decode server resumes after it. Sent the
        bare prompt, llama-server drops the last restored cell and computes that token again in a batch of its own;
        one server computes it inside the prompt's batch, whose kernels round differently, so the output could
        diverge between two identical servers."""
        prefill, decode = self.endpoints[mode.prefill.name], self.endpoints[mode.decode.name]
        resume = _resumable(body)
        with self._holding(mode.prefill.name, mode.decode.name):
            ask = dict(body)
            if resume:
                if isinstance(body["prompt"], str):
                    # As the completion surface tokenizes a prompt: with the model's BOS.
                    ask["prompt"] = self._timed(
                        stages, "tokenize", lambda: self._token_ids(prefill, body["prompt"], add_special=True))
                ask["return_tokens"] = True
                if "logprobs" in ask:
                    ask["n_probs"] = ask.pop("logprobs")  # the native surface's name for it
            try:
                first, tokens, written = self._move_kv(prefill, decode, ask, stages)
                more = resume and body["max_tokens"] > 1 and first.get("stop_type") == "limit"
                if resume:
                    # Even a discarded probe must leave an unseen token so LFM2 need not rewind the slot.
                    ask["prompt"] = [*ask["prompt"], _first_token(first)]
                    ask["max_tokens"] = body["max_tokens"] - 1 if more else 1
                reply = self._timed(
                    stages, "decode", lambda: self._complete(decode, ask, id_slot=KV_SLOT, cache_prompt=True)
                )
            finally:
                # No later request may reuse KV state that another engine computed.
                erased = self._timed(stages, "erase", lambda: self._erase(mode.decode.name))
        if not erased:
            raise ValueError(f"the erase of slot {KV_SLOT} on {mode.decode.name} failed; it stays quarantined")
        timings = reply.get("timings")
        reused = timings.get("cache_n") if isinstance(timings, Mapping) else None
        stages.update(kv_tokens=tokens, kv_bytes=written, kv_reused_tokens=reused)
        # A decoder that recomputed the prompt also passes parity, so the split must show that it used the moved state.
        prompt = _prompt_size(reply)
        if not isinstance(reused, int) or reused < max(1, prompt - 1):
            raise ValueError(f"the decode reused {reused} of its {prompt} prompt tokens from the restored slot")
        if not resume:
            return reply
        return self._joined(prefill, body, first, reply if more else None)

    def _joined(
        self, prefill: Endpoint, body: Mapping[str, Any], first: Mapping[str, Any], rest: Mapping[str, Any] | None
    ) -> dict[str, Any]:
        """One native reply out of the prefill server's first token and the decode server's `rest`, if any."""
        parts = [first] if rest is None else [first, rest]
        last = parts[-1]
        ids = list(first["tokens"])
        if rest is not None:
            suffix, count = rest.get("tokens"), rest.get("tokens_predicted")
            if (
                not isinstance(suffix, list) or not _valid_token_ids(suffix)
                or type(count) is not int or len(suffix) != count
            ):
                raise ValueError("the decode server returned invalid token ids")
            ids.extend(suffix)
        text = "".join(str(part.get("content", "")) for part in parts)
        if rest is not None and "\ufffd" in str(first.get("content", "")):
            # The first token ends inside a character, so only the joined tokens decode to it.
            text = self._detokenize(prefill, ids[:-1] if last.get("stop_type") == "eos" else ids) or text
        prompt = _prompt_size(first)
        reply = {**last, "content": text, "tokens": ids, "tokens_predicted": len(ids), "tokens_evaluated": prompt,
                 "usage": {"prompt_tokens": prompt, "completion_tokens": len(ids), "total_tokens": prompt + len(ids)}}
        # The prompt was evaluated on the prefill server; `kv_reused_tokens` has what the decode server restored.
        reply["timings"] = {**(last.get("timings") or {}), **{
            key: value for key, value in (first.get("timings") or {}).items() if key.startswith(("prompt_", "cache_"))}}
        if body.get("logprobs"):
            reply.pop("completion_probabilities", None)
            reply["choices"] = [{
                "index": 0, "text": text, "finish_reason": "length" if last.get("stop_type") == "limit" else "stop",
                "logprobs": {"content": [
                    entry for part in parts for entry in part.get("completion_probabilities") or []]}}]
        if not body.get("return_tokens"):
            del reply["tokens"]
        return reply

    def _move_kv(
        self, prefill: Endpoint, decode: Endpoint, body: Mapping[str, Any], stages: dict[str, Any]
    ) -> tuple[Mapping[str, Any], int, int]:
        """Prefills KV_SLOT on one server, saves it, brings the file to the decode server's slot directory (it is
        already there when both share it) and restores it on the decode server. Returns the prefill server's
        one-token reply and the tokens and bytes moved."""
        assert decode.slot_dir is not None  # decide() routes a split only with a slot directory on the decode side
        path = decode.slot_dir / f"composer-{uuid.uuid4().hex}.bin"
        try:
            first = self._timed(stages, "prefill", lambda: self._complete(prefill, body, max_tokens=1, id_slot=KV_SLOT))
            prompt = _prompt_size(first)
            saved = self._timed(stages, "export", lambda: self._slot(prefill, "save", filename=path.name))
            tokens, written = positive_count(saved, "n_saved"), positive_count(saved, "n_written")
            if abs(tokens - prompt) > 1:
                raise ValueError(f"slot {KV_SLOT} saved {tokens} tokens for a {prompt}-token prompt")
            if prefill.slot_dir == decode.slot_dir:
                hint = "is slot_dir both servers' --slot-save-path?"
            else:
                self._timed(stages, "transfer", lambda: _fetch(f"{prefill.relay}/slots/{path.name}", path, written))
                hint = f"is slot_dir the decode server's --slot-save-path, and did {prefill.relay} send it all?"
            if not path.is_file() or path.stat().st_size != written:
                raise ValueError(f"{path} does not hold the {written} bytes saved; {hint}")
            restored = self._timed(stages, "import", lambda: self._slot(decode, "restore", filename=path.name))
            if (positive_count(restored, "n_restored"), positive_count(restored, "n_read")) != (tokens, written):
                raise ValueError(f"slot restore did not read back {tokens} tokens and {written} bytes: {restored}")
            return first, tokens, written
        finally:
            path.unlink(missing_ok=True)


def _resumable(body: Mapping[str, Any]) -> bool:
    """Whether a split may keep the prefill server's first token: greedy, with only fields known not to matter."""
    temperature = body.get("temperature")
    return type(temperature) in (int, float) and temperature == 0 and body.keys() <= _RESUMABLE


def _first_token(reply: Mapping[str, Any]) -> int:
    tokens = reply.get("tokens")
    if not isinstance(tokens, list) or len(tokens) != 1 or not _valid_token_ids(tokens):
        raise ValueError(f"the prefill server did not return its first token: {tokens!r:.200}")
    return tokens[0]


def _prompt_size(reply: Mapping[str, Any]) -> int:
    """The whole prompt, cached tokens included; llama.cpp's native /completion reply has no usage block."""
    if "tokens_evaluated" in reply:
        return positive_count(reply, "tokens_evaluated")
    return positive_count(json_object(reply.get("usage", {})), "prompt_tokens")


def _offload_proof(spec: Mapping[str, Any], base: Path | None) -> Mapping[str, Any] | None:
    raw = spec.get("offload_proof")
    if raw is None:
        return None
    if isinstance(raw, str):
        if base is None:
            raise ValueError("offload_proof path requires a route directory")
        raw = json.loads((base / raw).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("offload_proof must be a JSON object or a path to one")
    return raw


def _endpoint(spec: Mapping[str, Any], base: Path | None = None) -> Endpoint:
    roles = spec.get("roles", sorted(ROLES))
    if not (isinstance(roles, list) and roles and all(isinstance(role, str) for role in roles)
            and set(roles) <= ROLES):
        raise ValueError(f"roles must be a non-empty JSON array of {sorted(ROLES)}, got {roles!r}")
    slot_dir, relay = spec.get("slot_dir"), spec.get("relay")
    prefill_node = spec.get("prefill_node")
    prefix_tokens = spec.get("prefix_tokens", 0)
    if type(prefix_tokens) is not int or prefix_tokens < 0 or (prefix_tokens and not prefill_node):
        raise ValueError("prefix_tokens requires a nonnegative integer and prefill_node")
    if prefill_node is not None:
        host, sep, port = str(prefill_node).rpartition(":")
        if not sep or not host or not port.isdigit() or not 0 < int(port) < 65536:
            raise ValueError(f'prefill_node must be "host:port", got {prefill_node!r}')
    aliases = spec.get("aliases", [])
    if not (isinstance(aliases, list)
            and all(isinstance(alias, str) and alias for alias in aliases)):
        raise ValueError(f"aliases must be a JSON array of non-empty model ids, got {aliases!r}")
    model = spec["model"]
    if model in aliases:
        raise ValueError(f"aliases must not repeat the canonical model id {model!r}")
    family = str(spec.get("family", ""))
    xkv_flag = bool(spec.get("xkv"))
    batch_default = (
        family in BATCHING_CHAT_FAMILIES
        and not xkv_flag
        and not slot_dir
        and not relay
    ) or bool(spec.get("batch_chat"))
    raw_inflight = spec.get("max_inflight")
    if raw_inflight is not None:
        if type(raw_inflight) is not int or raw_inflight < 1:
            raise ValueError(f"max_inflight must be a positive integer, got {raw_inflight!r}")
        max_inflight = raw_inflight
    else:
        max_inflight = DEFAULT_BATCH_MAX_INFLIGHT if batch_default else 1
    raw_tokens = spec.get("max_inflight_tokens")
    if raw_tokens is not None:
        if type(raw_tokens) is not int or raw_tokens < 0:
            raise ValueError(f"max_inflight_tokens must be a non-negative integer, got {raw_tokens!r}")
        max_inflight_tokens = raw_tokens
    else:
        max_inflight_tokens = DEFAULT_BATCH_MAX_INFLIGHT_TOKENS if max_inflight > 1 else 0
    prefix_warmup = bool(spec.get("prefix_warmup", max_inflight > 1))
    raw_health_ttl = spec.get("health_cache_s")
    if raw_health_ttl is not None:
        if isinstance(raw_health_ttl, bool) or not isinstance(raw_health_ttl, (int, float)) or raw_health_ttl < 0:
            raise ValueError(f"health_cache_s must be a non-negative number, got {raw_health_ttl!r}")
        health_cache_s = float(raw_health_ttl)
    else:
        health_cache_s = DEFAULT_BATCH_HEALTH_CACHE_S if max_inflight > 1 else 0.0
    accelerator = spec.get("accelerator")
    external = isinstance(accelerator, Mapping) and accelerator.get("external") is True
    bus = accelerator.get("bus") if external else None
    if bus is not None and not isinstance(bus, str):
        raise ValueError("accelerator.bus must be a PCI bus address")
    return Endpoint(
        spec["url"].rstrip("/"),
        model,
        Path(slot_dir) if slot_dir else None,
        relay.rstrip("/") if relay else None,
        frozenset(roles),
        xkv=xkv_flag,
        prefill_node=str(prefill_node) if prefill_node else None,
        prefix_tokens=prefix_tokens,
        offload_proof=_offload_proof(spec, base),
        managed=bool(spec.get("managed")),
        family=family,
        capabilities=dict(spec["capabilities"]) if isinstance(spec.get("capabilities"), Mapping) else None,
        aliases=tuple(dict.fromkeys(aliases)),
        max_inflight=max_inflight,
        max_inflight_tokens=max_inflight_tokens,
        prefix_warmup=prefix_warmup,
        health_cache_s=health_cache_s,
        external_gpu=external,
        egpu_bus=bus,
    )


def _loopback_endpoint(url: str) -> bool:
    try:
        host = urllib.parse.urlsplit(url).hostname
        return host == "localhost" or bool(host and ipaddress.ip_address(host).is_loopback)
    except ValueError:
        return False


def load_router(path: Path, conversation_cache_mib: float | None = None) -> Router:
    """A route file names the plan, the parity ledger (both relative to it) and each engine's endpoint.
    Optional `"specfabric_executor": true` declares that a spec-fabric front door runs SpecFabric modes.
    Optional `"kv_quota_tokens": N` bounds retained root-prefix tokens across sessions (0/absent: count only).
    `"conversation_cache_mib"` sizes the host-RAM conversation parking; the flag wins when given.
    Engine `"accelerator": {"external": true}` marks an eGPU worker, as in Fleet Mesh.
    Optional top-level `"egpu_thermal_threshold": 0` rejects chat slots when any such worker
    reports a higher `thermal_throttle_level` on `/health` (also reads `available_vram_bytes`).
    For loopback workers, set `accelerator.bus` to a PCI address to sample local hardware instead.
    Engine `"sandrunes_slots": {"max_inflight": 2, "unified_kv": true}` opts into HTTP slot admission.
    Set unified_kv only for a unified KV server with PRO_KV off; it is not advertised in L0.
    Use `"llamacpp_slots": {"max_inflight": 2}` for upstream llama.cpp Vulkan instead."""
    config = json.loads(path.read_text(encoding="utf-8"))
    endpoints = {name: _endpoint(spec, path.parent) for name, spec in config["engines"].items()}
    mib = conversation_cache_mib if conversation_cache_mib is not None \
        else config.get("conversation_cache_mib", 0)
    loaded = load_plan(path.parent / config["plan"],
                       local_engines={name for name, ep in endpoints.items() if _loopback_endpoint(ep.url)})
    router = Router(
        loaded.modes,
        {name: ep for name, ep in endpoints.items() if name not in loaded.blocked_engines},
        ParityLedger(path.parent / config["ledger"]),
        specfabric_executor=bool(config.get("specfabric_executor", False)),
        # Optional "kv_quota_tokens": retained root-prefix tokens across
        # sessions (OECP-1 admission budget); absent or 0 = count budget only.
        kv_quota_tokens=int(config.get("kv_quota_tokens", 0)),
        conversation_cache_mib=mib,
        hardware_gated=loaded.blocked_modes,
        egpu_thermal_threshold=config.get("egpu_thermal_threshold"),
    )
    for name, ep in router.endpoints.items():
        spec = config["engines"][name]
        slot_keys = {"sandrunes_slots", "llamacpp_slots"} & spec.keys()
        if slot_keys:
            if len(slot_keys) > 1:
                raise ValueError("choose only one of sandrunes_slots and llamacpp_slots")
            key = slot_keys.pop()
            if name in router._chat_gates:
                raise ValueError(f"{key} cannot share admission with batch chat")
            if ep.xkv or ep.managed or sum(other.url == ep.url for other in router.endpoints.values()) != 1:
                raise ValueError(f"{key} needs a dedicated HTTP engine; use aliases for extra model ids")
            router._slots[name] = sandrunes.probe(ep.url, ep.model, spec[key], HEALTH_TIMEOUT_S,
                                                  upstream=key == "llamacpp_slots", aliases=ep.aliases)
    if "handoff" in config:
        if any(ep.model == HANDOFF_MODEL for ep in endpoints.values()):
            raise ValueError("handoff conflicts with a served model id")
        router.handoff = HandoffRouter.from_config(config["handoff"], chat_node=router.handoff_node)
    return router


def make_server(router: Router, bind: str, port: int) -> ThreadingHTTPServer:
    """Route /v1/completions as usual. /v1/chat/completions forwards the
    requested model to its engine's native chat endpoint. With a handoff
    block, the chat path accepts only the explicit 'handoff' model instead."""

    class Handler(LimitedHandler):
        disable_nagle_algorithm = True

        def setup(self) -> None:
            super().setup()
            tune_socket(self.connection)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._reply(200, {"status": "ok"})
            elif self.path == "/metrics":
                text = router.prometheus_metrics().encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                self.send_header("Content-Length", str(len(text)))
                self.end_headers()
                self.wfile.write(text)
            elif self.path == "/metrics.json":
                self._reply(200, router.metrics())
            elif self.path == "/v1/telemetry":
                self._reply(200, router.slot_telemetry.snapshot())
            elif self.path == "/v1/models":
                served = sorted(({ep.model for ep in router.endpoints.values()}
                                 | {alias for ep in router.endpoints.values() for alias in ep.aliases}) - {""})
                labels = [AUTO, *router.modes, *served]
                if router.handoff is not None:
                    labels.append(HANDOFF_MODEL)
                self._reply(200, {"object": "list", "data": [{"id": label, "object": "model"} for label in labels]})
            else:
                self._reply(404, {"error": {"code": 404, "message": f"no route for {self.path}"}})

        def do_POST(self) -> None:
            self.close_connection = True
            chat = self.path == "/v1/chat/completions"
            if self.path != "/v1/completions" and not chat:
                self._reply(404, {"error": {"code": 404, "message": f"no route for {self.path}"}})
                return
            try:
                body = self.read_object(RouteError)
            except json.JSONDecodeError as error:
                self._reply(400, {"error": {"code": 400, "message": f"the request body is not JSON: {error}"}})
                return
            except RouteError as error:
                self._reply(error.status, {"error": {"code": error.status, "message": str(error)}})
                return
            try:
                if not chat:
                    return self._reply(200, router.complete(body))
                if router.handoff is not None:
                    answer = router.complete_handoff(body)
                    if body.get("stream"):
                        return self._stream(frame.encode() for frame in stream_frames(answer))
                    return self._reply(200, answer)
                priority = self.headers.get("X-Darkhorse-Priority")
                if not body.get("stream"):
                    return self._reply(200, router.complete_chat(body, priority=priority))
                with closing(router._stream_chat(body, priority=priority)) as events:
                    self._stream(events)
            except json.JSONDecodeError as error:
                self._reply(502, {"error": {"code": 502, "message": f"an engine returned unparseable JSON: {error}"}})
            except RouteError as error:
                self._reply(error.status, {"error": {"code": error.status, "message": str(error)}})

        def do_DELETE(self) -> None:
            split = urllib.parse.urlsplit(self.path)
            if split.path != "/sessions":
                self._reply(404, {"error": {"code": 404, "message": f"no route for {self.path}"}})
                return
            # keep_blank_values: an explicit "?session=" or "?keep_tokens=" is
            # malformed input (400), never a silently broader sweep.
            params = urllib.parse.parse_qs(split.query, keep_blank_values=True)
            session = params.get("session", [None])[0]
            if session is not None and not session:
                self._reply(400, {"error": {"code": 400, "message": "session must be non-empty"}})
                return
            keep_tokens: int | None = None
            if "keep_tokens" in params:
                try:
                    keep_tokens = int(params["keep_tokens"][0])
                except ValueError:
                    self._reply(400, {"error": {"code": 400, "message": "keep_tokens must be an integer"}})
                    return
                if keep_tokens < 0:
                    self._reply(400, {"error": {"code": 400, "message": "keep_tokens must be >= 0"}})
                    return
            self._reply(200, router.gc_sessions(session=session, keep_tokens=keep_tokens))

        def _stream(self, events: Iterator[chat_stream.StreamPart]) -> None:
            first = next(events)  # an engine that fails before its first event is still an HTTP error
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(first)
                for event in events:
                    self.wfile.write(event)
            except OSError:
                pass  # the client left; the caller closes the events, which frees the engine

        def _reply(self, status: int, payload: Mapping[str, Any]) -> None:
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: object) -> None:
            pass

    return LimitedServer((bind, port), Handler)
