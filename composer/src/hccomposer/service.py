"""Standing-service wiring: turn a TopologySnapshot into the route and
plan files `splice serve` runs on, so the front door can start without a
hand-authored config.

- `render_plan` emits one `single:<name>` mode per healthy, measured
  engine and merges hand-authored modes (xkv/specfabric stay
  parity-gated — a mode file names its identity, so it still must pass).
  Engines without a measured cost are reported, not guessed.
- `render_route` emits the endpoint section of the route file (the
  first advertised model per engine); `slot_dir`/`relay` fields stay
  with the hand-authored modes that need them.
- `write_service_files` materializes `route.json` + `plan.json` + the
  parity ledger directory under a state dir — the shape
  `deploy/splice-frontdoor.service` ExecStarts on.

Mode labels match the hand-authored convention: `single:llamacpp-8080`,
not a URL.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from hccomposer.discovery import DiscoveredEngine, TopologySnapshot, probe_sandrune
from hccomposer.planner import (
    EngineCost,
    LinkCost,
    Request,
    SpecFabric,
    specfabric_break_even_acceptance,
)
from hccomposer.system import CommandRunner, run_command

DEFAULT_SERVICE_STATE = Path.home() / ".local/state/splice"
PLAN_NAME = "plan.json"
ROUTE_NAME = "route.json"
LEDGER_NAME = "parity"
IDENTITIES_NAME = "identities"

# A spec mode emitted from discovery assumes this acceptance: low enough
# that the planner only routes spec when it wins with a mediocre draft —
# and real draft acceptance for a same-vocab pair lands above it. A pair
# whose cost model needs more than this to break even is never emitted.
AUTO_SPEC_ACCEPTANCE = 0.5
# Per-round door+rollback overhead priced into auto-emitted spec modes.
# Measured ~0.2 s/round for an in-process verify on a hybrid
# KV cache (checkpoint/restore every step); HTTP-batched verify is
# cheaper but still pays session bookkeeping. Pairs that only win
# without this cost never emit — routing stays on single = 1.0x there.
AUTO_SPEC_ROUND_OVERHEAD_S = 0.15
# Loopback draft<->target transport for --spec-local pairs.
LOCAL_LINK = {"rtt_s": 1e-4, "Bps": 4e9}
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "0.0.0.0"})
# The resolver result for each local name, without a resolver: gethostbyname maps localhost and the
# loopback literals to these, so the cache agrees with DNS while never touching it.
_LOCAL_IPS = {"127.0.0.1": "127.0.0.1", "localhost": "127.0.0.1", "::1": "::1", "0.0.0.0": "0.0.0.0"}

# The service files `splice install` copies into place. The discover pair
# stays installed but disabled — it is opt-in on hosts not mid-eval.
SYSTEMD_UNITS = (
    "splice-frontdoor.service",
    "splice-frontdoor-healthcheck.service",
    "splice-frontdoor-healthcheck.timer",
    "splice-frontdoor-restart.service",
    "splice-discover.service",
    "splice-discover.timer",
)
SYSTEMD_ENABLE = ("splice-frontdoor.service", "splice-frontdoor-healthcheck.timer")
LAUNCHD_PLISTS = ("local.splice.frontdoor.plist", "local.splice.watchdog.plist")
WINDOWS_RUN_REG_KEY = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run"
WINDOWS_FRONTDOOR_VALUE = "NeuralSpliceFrontdoor"
WINDOWS_FRONTDOOR_TASK = WINDOWS_FRONTDOOR_VALUE
WINDOWS_WATCHDOG_TASK = "NeuralSpliceWatchdog"
WINDOWS_TASKS = (WINDOWS_WATCHDOG_TASK,)
# Elevated installs used to register the door as an ONLOGON scheduled task
# under the same name as the Run value. It is deleted best-effort on install
# and uninstall so it cannot start a second door next to the watchdog.
WINDOWS_LEGACY_TASKS = (WINDOWS_FRONTDOOR_TASK,)
WINDOWS_HEALTHCHECK_SCRIPT = "splice-healthcheck.ps1"
WINDOWS_LAUNCHER_SCRIPT = "splice-frontdoor.cmd"


def deploy_dir(explicit: Path | None = None) -> Path | None:
    """The deploy dir with the service templates: `explicit`, else found
    by walking up from this module — the package ships them at
    `hccomposer/deploy/`, so a bare `pip install` finds them too."""
    if explicit is not None:
        return explicit if (explicit / "splice-frontdoor.service").is_file() else None
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "deploy"
        if (candidate / "splice-frontdoor.service").is_file():
            return candidate
    return None


def engine_name(engine: DiscoveredEngine) -> str:
    """A stable, mode-label-safe name: `llamacpp-8080`, not the URL."""
    host_port = re.sub(r"^https?://", "", engine.url).rstrip("/")
    host_port = host_port.split("/")[0].replace(":", "-")
    family = engine.family if engine.family not in ("", "unknown", "openai") else "engine"
    return f"{family}-{re.sub(r'[^A-Za-z0-9.-]', '', host_port)}"


def _plan_engine(engine: DiscoveredEngine) -> dict[str, Any]:
    cost = engine.cost
    spec: dict[str, Any] = {
        "prefill_s": list(cost.prefill_s),
        "decode_s": list(cost.decode_s),
        "basis": cost.basis,
    }
    if cost.kv_export_Bps is not None:
        spec["kv_export_Bps"] = cost.kv_export_Bps
    if cost.kv_import_Bps is not None:
        spec["kv_import_Bps"] = cost.kv_import_Bps
    return spec


def _resolve_host(name: str, cache: dict[str, str | None]) -> str | None:
    """The peer's address for link matching: IP literals and local names need no DNS lookup (this also keeps
    unit tests off the resolver); anything else resolves once per cache, failures cached as unresolvable."""
    if name not in cache:
        if name in _LOCAL_IPS:
            cache[name] = _LOCAL_IPS[name]
        else:
            try:
                ipaddress.ip_address(name)
                cache[name] = name
            except ValueError:
                try:
                    cache[name] = socket.gethostbyname(name)
                except OSError:
                    cache[name] = None
    return cache[name]


def _pair_link(
    draft: DiscoveredEngine,
    target: DiscoveredEngine,
    peer_links: Mapping[str, Mapping[str, Any]],
    *,
    include_local: bool,
    resolve: dict[str, str | None],
) -> tuple[str, Mapping[str, Any]] | None:
    """The wire a specfabric pair ships drafted tokens across, priced per
    verify round as the sum of the door's two legs: door->draft to fetch
    proposals, door->target to score them. A door-local engine's leg is
    loopback; a remote engine's leg is the measured link to its peer —
    unmeasured means the pair cannot be honestly priced, so it returns
    None. Two engines sharing one host contend for its accelerator;
    those pairs emit only under include_local."""
    d_host = urlsplit(draft.url).hostname or ""
    t_host = urlsplit(target.url).hostname or ""
    d_ip = _resolve_host(d_host, resolve)
    t_ip = _resolve_host(t_host, resolve)
    d_key = "local" if d_host in _LOCAL_HOSTS else (d_ip or d_host)
    t_key = "local" if t_host in _LOCAL_HOSTS else (t_ip or t_host)
    if d_key == t_key and not include_local:
        return None

    def leg(host: str, ip: str | None) -> tuple[str | None, Mapping[str, Any] | None]:
        if host in _LOCAL_HOSTS:
            return None, LOCAL_LINK
        for peer, spec in peer_links.items():
            if host == peer or (ip is not None and ip == _resolve_host(peer, resolve)):
                return peer, spec
        return None, None

    d_peer, d_link = leg(d_host, d_ip)
    t_peer, t_link = leg(t_host, t_ip)
    if d_link is None or t_link is None:
        return None
    if d_peer is None:
        if t_peer is None:
            return "local", LOCAL_LINK
        return f"{t_peer}+local", {"rtt_s": LOCAL_LINK["rtt_s"] + t_link["rtt_s"],
                                   "Bps": t_link["Bps"]}
    if t_peer is None:
        return f"{d_peer}+local", {"rtt_s": LOCAL_LINK["rtt_s"] + d_link["rtt_s"],
                                   "Bps": d_link["Bps"]}
    if d_peer == t_peer:
        return f"{d_peer}+{d_peer}", {"rtt_s": 2 * d_link["rtt_s"], "Bps": d_link["Bps"]}
    return (
        f"{d_peer}+{t_peer}",
        {"rtt_s": d_link["rtt_s"] + t_link["rtt_s"],
         "Bps": min(d_link["Bps"], t_link["Bps"])},
    )


# Request shapes the break-even gate sweeps; a pair must clear the margin on
# the worst shape it could serve or the planner could route a loss.
_SPEC_PROBES = (Request(256, 128), Request(4096, 128), Request(64, 512))


def spec_candidates(
    snapshot: TopologySnapshot,
    *,
    include_local: bool = False,
    acceptance: float = AUTO_SPEC_ACCEPTANCE,
    margin: float = 0.1,
    round_overhead_s: float = AUTO_SPEC_ROUND_OVERHEAD_S,
) -> tuple[list[dict[str, Any]], dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]]]:
    """Auto-emitted specfabric modes for measured draft->target pairs.

    Pairing rules — a candidate needs all of:
      - both engines healthy with a measured cost;
      - matching vocab fingerprints (the /tokenize probe — same tokenizer);
      - a draft that decodes faster than its target;
      - a link the pair can honestly be priced on (a measured peer link,
        or loopback with include_local; two engines sharing one accelerator
        contend — same-host candidates stay opt-in);
      - a break-even acceptance below `acceptance - margin` on at least
        one probe shape: request shapes where spec still loses route to
        the target's single mode, so only plausible winners get emitted.

    Returns (mode dicts, link specs to merge into the plan's links,
    identity payloads keyed by their identities/ filename)."""
    engines = [e for e in snapshot.healthy_engines() if e.cost is not None]
    peer_links = {
        link.peer: {"rtt_s": link.rtt_min_us / 1e6,
                    "Bps": min(link.up_Bps, link.down_Bps)}
        for link in snapshot.links
    }
    resolve: dict[str, str | None] = {}
    modes: list[dict[str, Any]] = []
    links: dict[str, Mapping[str, Any]] = {}
    identities: dict[str, Mapping[str, Any]] = {}
    for draft in engines:
        d_cost = draft.cost
        if d_cost is None or draft.vocab is None:
            continue
        for target in engines:
            t_cost = target.cost
            if target is draft or t_cost is None or target.vocab is None:
                continue
            d_vocab, t_vocab = draft.vocab, target.vocab
            if d_vocab[1] != t_vocab[1]:
                continue
            if d_vocab[0] and t_vocab[0] and d_vocab[0] != t_vocab[0]:
                continue
            if d_cost.decode(2048) >= t_cost.decode(2048):
                continue
            pair = _pair_link(draft, target, peer_links,
                              include_local=include_local, resolve=resolve)
            if pair is None:
                continue
            link_name, link_spec = pair
            mode = SpecFabric(
                EngineCost(engine_name(draft), d_cost.prefill_s, d_cost.decode_s,
                           d_cost.basis, d_cost.kv_export_Bps, d_cost.kv_import_Bps),
                EngineCost(engine_name(target), t_cost.prefill_s, t_cost.decode_s,
                           t_cost.basis, t_cost.kv_export_Bps, t_cost.kv_import_Bps),
                LinkCost(link_name, link_spec["rtt_s"], link_spec["Bps"]),
                acceptance,
                "batched",
                round_overhead_s=round_overhead_s,
            )
            # A pair earns a mode when it beats its own target's single
            # mode on at least one probe shape with margin — shapes where
            # it loses just keep routing to the single mode per request.
            break_evens = [
                specfabric_break_even_acceptance(mode, probe) for probe in _SPEC_PROBES]
            if all(be is None or be > acceptance - margin for be in break_evens):
                continue
            identity = {
                "type": "specfabric",
                "draft": engine_name(draft),
                "target": engine_name(target),
                "link": link_name,
                "scoring": "batched",
            }
            ident_file = f"specfabric-{engine_name(draft)}-{engine_name(target)}.json"
            identities[ident_file] = identity
            links[link_name] = link_spec
            modes.append({
                "type": "specfabric",
                "draft": engine_name(draft),
                "target": engine_name(target),
                "link": link_name,
                "acceptance": acceptance,
                "scoring": "batched",
                "round_overhead_s": round_overhead_s,
                "identity": f"{IDENTITIES_NAME}/{ident_file}",
            })
    return modes, links, identities


_PLAN_COST_KEYS = ("prefill_s", "decode_s", "basis", "kv_export_Bps", "kv_import_Bps")


def render_plan(
    snapshot: TopologySnapshot,
    extra_modes: Sequence[Mapping[str, Any]] = (),
    model: Mapping[str, Any] | None = None,
    *,
    spec_pairs: bool = True,
    include_local: bool = False,
    spec_acceptance: float = AUTO_SPEC_ACCEPTANCE,
    spec_overhead: float = AUTO_SPEC_ROUND_OVERHEAD_S,
    extra_engines: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[str], dict[str, Mapping[str, Any]]]:
    """Plan-file dict from a snapshot. Returns (plan, skipped, identities) —
    `skipped` names engines that were healthy but unmeasured — their
    single mode would run on a guessed cost basis, so they are reported
    for a `splice discover --bench` pass rather than emitted. `identities`
    maps identities/ filenames to the payloads a caller writes next to the
    plan; auto-emitted specfabric modes reference them for parity gating.
    An `extra_engines` entry that carries prefill_s+decode_s lands in the
    plan too — hand-authored engines (a local in-process verify model,
    say) are how non-discoverable split targets get a cost basis."""
    engines: dict[str, Any] = {}
    modes: list[dict[str, Any]] = []
    skipped: list[str] = []
    for engine in snapshot.healthy_engines():
        if engine.cost is None:
            skipped.append(engine.url)
            continue
        name = engine_name(engine)
        engines[name] = _plan_engine(engine)
        modes.append({"type": "single", "engine": name})
    for name, spec in (extra_engines or {}).items():
        if "prefill_s" in spec and "decode_s" in spec:
            engines[name] = {key: spec[key] for key in _PLAN_COST_KEYS if key in spec}
    links: dict[str, Any] = {
        link.peer: {"rtt_s": link.rtt_min_us / 1e6,
                    "Bps": min(link.up_Bps, link.down_Bps)}
        for link in snapshot.links
    }
    identities: dict[str, Mapping[str, Any]] = {}
    if spec_pairs:
        spec_modes, spec_links, identities = spec_candidates(
            snapshot, include_local=include_local, acceptance=spec_acceptance,
            round_overhead_s=spec_overhead)
        modes.extend(spec_modes)
        for name, spec in spec_links.items():
            links.setdefault(name, dict(spec))
    for mode in extra_modes:
        modes.append(dict(mode))
    plan: dict[str, Any] = {
        "engines": engines,
        "links": links,
        "modes": modes,
    }
    if model is not None:
        plan["model"] = dict(model)
    return plan, skipped, identities


def render_route(
    snapshot: TopologySnapshot,
    extra_engines: Mapping[str, Mapping[str, Any]] | None = None,
    specfabric_executor: bool = False,
    spec_url: str | None = None,
) -> dict[str, Any]:
    """Route-file dict: plan + ledger paths (siblings of route.json) and
    every endpoint the front door may route to — including unhealthy or
    unmeasured engines, since a down engine must stay a failover target,
    not vanish from the file. `spec_url` wires the door to a spec-fabric
    executor service and implies specfabric_executor."""
    engines: dict[str, Any] = {}
    for engine in snapshot.engines:
        models = [m for m in dict.fromkeys(engine.models) if m]
        spec: dict[str, Any] = {"url": engine.url, "model": models[0] if models else ""}
        # Strata (llama.cpp-derived, single loaded model) advertises extra ids
        # that are aliases of the canonical one — emit them as route.json
        # "aliases" so they route here while the wire model stays canonical.
        # The canonical id is the declared alias_of target when one is
        # listed, else the first id that is not itself an alias entry — an
        # alias advertised first must never hijack the wire id. Other
        # families' extra ids may be distinct models; collapsing them would
        # silently serve the wrong model, so they stay unserved.
        if len(models) > 1 and engine.family == "strata":
            alias_map = dict(engine.model_aliases or {})
            canonical = next((m for m in models if m in alias_map.values()), None)
            if canonical is None:
                canonical = next((m for m in models if m not in alias_map), models[0])
            spec["model"] = canonical
            spec["aliases"] = [m for m in models if m != canonical]
        # The router consumes family/capabilities from the route file
        # (router._endpoint -> _executor_gap), so the TensorFold zero-conflict
        # delegation gate only fires end-to-end when discovery's probe results
        # survive the render. Capabilities ride along when probed.
        if engine.family:
            spec["family"] = engine.family
        if engine.capabilities:
            spec["capabilities"] = dict(engine.capabilities)
        engines[engine_name(engine)] = spec
    for name, spec in (extra_engines or {}).items():
        # Allow --engines to add prefill_node/xkv to a discovered endpoint.
        engines.setdefault(name, {}).update(spec)
    route: dict[str, Any] = {
        "plan": PLAN_NAME,
        "ledger": LEDGER_NAME,
        "engines": engines,
        "specfabric_executor": specfabric_executor or bool(spec_url),
    }
    if spec_url:
        route["spec_url"] = spec_url
    return route


def write_service_files(
    state_dir: Path,
    snapshot: TopologySnapshot,
    extra_modes: Sequence[Mapping[str, Any]] = (),
    extra_engines: Mapping[str, Mapping[str, Any]] | None = None,
    model: Mapping[str, Any] | None = None,
    specfabric_executor: bool = False,
    spec_pairs: bool = True,
    include_local: bool = False,
    spec_acceptance: float = AUTO_SPEC_ACCEPTANCE,
    spec_overhead: float = AUTO_SPEC_ROUND_OVERHEAD_S,
    spec_url: str | None = None,
) -> dict[str, Any]:
    """Write route.json + plan.json + the ledger dir the service unit
    ExecStarts on, plus identity files for any auto-emitted specfabric
    candidates. Returns the written paths and skipped engines for the
    caller to report."""
    state_dir.mkdir(parents=True, exist_ok=True)
    plan, skipped, identities = render_plan(
        snapshot, extra_modes, model,
        spec_pairs=spec_pairs, include_local=include_local,
        spec_acceptance=spec_acceptance, spec_overhead=spec_overhead,
        extra_engines=extra_engines)
    route = render_route(snapshot, extra_engines, specfabric_executor, spec_url)
    (state_dir / LEDGER_NAME).mkdir(exist_ok=True)
    ident_dir = state_dir / IDENTITIES_NAME
    ident_dir.mkdir(exist_ok=True)
    for stale in ident_dir.glob("specfabric-*.json"):
        stale.unlink()
    for name, payload in identities.items():
        (ident_dir / name).write_text(json.dumps(dict(payload), indent=2) + "\n", encoding="utf-8")
    (state_dir / PLAN_NAME).write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    (state_dir / ROUTE_NAME).write_text(json.dumps(route, indent=2) + "\n", encoding="utf-8")
    return {
        "route": state_dir / ROUTE_NAME,
        "plan": state_dir / PLAN_NAME,
        "ledger": state_dir / LEDGER_NAME,
        "skipped": skipped,
        "spec_candidates": [f"{m['draft']}->{m['target']}" for m in plan["modes"]
                            if m.get("type") == "specfabric"
                            and str(m.get("identity", "")).startswith(f"{IDENTITIES_NAME}/")],
        "modes": [m.get("engine", m.get("type", "?")) for m in plan["modes"]],
    }


def _engines_answering(base: str, timeout_s: float) -> list[str] | None:
    """Names of the served engines that answer the door's live probe. None
    when the door has no probe (the single-model door, the Router)."""
    try:
        with urllib.request.urlopen(f"{base}/v1/splice/engines", timeout=timeout_s) as resp:
            engines = json.loads(resp.read())["engines"]
        return [engine["name"] for engine in engines if engine["answers"]]
    except TimeoutError:  # the door is still waiting on an engine: none answered in time
        return []
    except (OSError, ValueError, KeyError, TypeError):
        return None


_HEALTHY_STATUSES = {"ok", "healthy", "ready", "serving", "running", "alive"}
_UNHEALTHY_STATUSES = {
    "error", "unhealthy", "failed", "failure", "down", "dead",
    "loading", "starting", "unavailable", "busy", "not_serving",
}


def _direct_engine_health(base: str, timeout_s: float) -> Mapping[str, Any] | None:
    """Health body when `base` is a healthy engine with no splice door in
    front (a bare llama-server answers /health but 404s every /v1/splice/*
    path). None for a splice door — its /v1/splice/stats answers — or for
    anything that is not plainly healthy: the body must carry a positive
    signal and no explicit negative one (see _HEALTHY/_UNHEALTHY_STATUSES).
    """
    try:
        with urllib.request.urlopen(f"{base}/v1/splice/stats", timeout=timeout_s):
            return None  # a /v1/splice/* route exists: this is a splice door
    except urllib.error.HTTPError as error:
        if error.code != 404:
            return None
    except (OSError, ValueError):
        return None
    try:
        with urllib.request.urlopen(f"{base}/health", timeout=timeout_s) as resp:
            if resp.status != 200:
                return None
            body = json.loads(resp.read())
    except (OSError, ValueError, urllib.error.HTTPError):
        return None
    if not isinstance(body, Mapping):
        return None
    # Positive health, not a denylist: the body must say something is up
    # (status ok / healthy / ready / loaded true) and nothing may say the
    # opposite — {"status":"ok","ready":false} and {"status":"loading",
    # "loaded":false} are engines still coming up, not a clean bill.
    negative = (
        body.get("healthy") is False
        or body.get("ready") is False
        or body.get("loaded") is False
        or bool(body.get("error"))
        or (isinstance(body.get("status"), str)
            and body["status"].strip().lower() in _UNHEALTHY_STATUSES)
    )
    if negative:
        return None
    positive = (
        body.get("healthy") is True
        or body.get("ready") is True
        or body.get("loaded") is True
        or (isinstance(body.get("status"), str)
            and body["status"].strip().lower() in _HEALTHY_STATUSES)
    )
    return body if positive else None


def readiness(url: str, timeout_s: float = 3.0) -> tuple[bool, Mapping[str, Any]]:
    """What `splice doctor` reports about a running front door. True only on a
    200 /v1/splice/ready — a wrong body or a dead door is False, never raised.
    The engine door's ready reply only reads its route file, so where the door
    also offers a live engine probe, a door none of whose engines answers is
    not ready either. A healthy engine serving WITHOUT the door (bare
    llama-server: /health 200, /v1/splice/* 404) is clean, not a failure."""
    base = url.rstrip("/")
    try:
        request = urllib.request.Request(f"{base}/v1/splice/ready", method="GET")
        with urllib.request.urlopen(request, timeout=timeout_s) as resp:
            body = json.loads(resp.read())
        if not isinstance(body, Mapping):
            # a proxy or placeholder page can answer valid JSON that is not an object
            return False, {"error": f"/v1/splice/ready replied {type(body).__name__}, not an object"}
        if body.get("ready"):
            answering = _engines_answering(base, timeout_s)
            if answering is not None:
                body = {**body, "ready": bool(answering), "engines_answering": answering}
        return bool(body.get("ready")), body
    except urllib.error.HTTPError as error:
        try:
            body = json.loads(error.read())
        except (OSError, ValueError):
            body = None
        if not isinstance(body, Mapping):
            body = {"error": f"HTTP {error.code}"}
        # Only an absent managed endpoint (404) can be a healthy engine
        # serving without the door; a 401/503 means a door or proxy IS
        # there and simply not ready.
        health = (_direct_engine_health(base, timeout_s)
                  if error.code == 404 else None)
        if health is not None:
            oecp = probe_sandrune(base, timeout_s=timeout_s)
            return True, {"ready": True, "splice_door": False,
                          "engine": "direct", "health": dict(health),
                          **({"oecp": oecp} if oecp else {}),
                          "next": "healthy engine without the splice door — point clients at "
                                  "it directly, or run `splice up` to put the door in front"}
        return False, body
    except (OSError, ValueError) as error:
        return False, {"error": f"{type(error).__name__}: {error}"}


def _resolve_windows_binaries(
    splice_bin: str | None = None,
    python_exe: str | None = None,
) -> tuple[str | None, str]:
    """Pin the installing interpreter and (if present) the installed splice
    executable so the Windows Scheduled Task runs reliably without an
    activated virtualenv or custom PATH.

    Uses `os.path.abspath` (never `Path.resolve()`) so virtualenv interpreter
    symlinks keep their `pyvenv.cfg` directory and site-packages."""
    py_path = os.path.abspath(python_exe or sys.executable)
    if splice_bin:
        return os.path.abspath(splice_bin), py_path
    scripts_dir = Path(py_path).parent
    for cand_name in ("splice.exe", "splice"):
        cand = scripts_dir / cand_name
        if cand.is_file():
            return str(cand), py_path
    for cand_name in ("splice.exe", "splice"):
        found = shutil.which(cand_name)
        if found:
            return os.path.abspath(found), py_path
    return None, py_path


def render_windows_launcher(
    home: Path,
    *,
    route: Path | None = None,
    bind: str = "127.0.0.1",
    port: int = 18092,
    splice_bin: str | None = None,
    python_exe: str | None = None,
) -> str:
    """Render the unprivileged Windows batch wrapper invoked by the HKCU Run
    autostart entry and watchdog.

    - Serves the exact absolute `route` path (defaulting to
      `~/.local/state/splice/route.json`), supporting non-default `--out`
      directories and spaces in paths.
    - Pins the installed `splice` binary (when present) and the installing
      Python interpreter + `-m hccomposer.cli` fallback so autostart works
      without an activated virtualenv or `splice` on PATH.
    - Keeps `exit /b %ERRORLEVEL%` at top level (never inside a parenthesized
      `if (...)` block where cmd.exe pre-expands `%ERRORLEVEL%`)."""
    route_path = (route if route is not None else (home / ".local" / "state" / "splice" / ROUTE_NAME)).resolve()
    state_dir = route_path.parent
    log_path = state_dir / "frontdoor.log"
    resolved_splice, resolved_python = _resolve_windows_binaries(splice_bin=splice_bin, python_exe=python_exe)
    pinned_line = f'set "SPLICE_BIN={resolved_splice}"\r\n' if resolved_splice else 'set "SPLICE_BIN="\r\n'
    return (
        "@echo off\r\n"
        "setlocal\r\n"
        f'if not exist "{state_dir}" mkdir "{state_dir}"\r\n'
        f"{pinned_line}"
        'if defined SPLICE_BIN if exist "%SPLICE_BIN%" goto :run_bin\r\n'
        'set "SPLICE_BIN="\r\n'
        'for %%P in (splice.exe splice) do (\r\n'
        '    for /f "delims=" %%I in (\'where %%P 2^>nul\') do (\r\n'
        '        if not defined SPLICE_BIN set "SPLICE_BIN=%%I"\r\n'
        "    )\r\n"
        ")\r\n"
        'if defined SPLICE_BIN if exist "%SPLICE_BIN%" goto :run_bin\r\n'
        "goto :run_py\r\n"
        "\r\n"
        ":run_bin\r\n"
        f'"%SPLICE_BIN%" serve "{route_path}" --bind {bind} --port {port} >> "{log_path}" 2>&1\r\n'
        "exit /b %ERRORLEVEL%\r\n"
        "\r\n"
        ":run_py\r\n"
        f'"{resolved_python}" -m hccomposer.cli serve "{route_path}" '
        f'--bind {bind} --port {port} >> "{log_path}" 2>&1\r\n'
        "exit /b %ERRORLEVEL%\r\n"
    )


def windows_schtasks_commands(
    home: Path,
    *,
    bind: str = "127.0.0.1",
    port: int = 18092,
) -> list[list[str]]:
    """Unprivileged Windows 11 autostart + watchdog commands (no elevation).

    Windows 11 denies `schtasks /Create /SC ONLOGON` in non-elevated shells
    even with `/RL LIMITED`. Frontdoor logon autostart therefore uses
    `HKCU\\Software\\Microsoft\\Windows\\CurrentVersion\\Run`, while the
    per-minute watchdog keeps unelevated `/SC MINUTE /MO 1 /RL LIMITED`."""
    share = home / ".local" / "share" / "splice" / "deploy"
    launcher = share / WINDOWS_LAUNCHER_SCRIPT
    healthcheck = share / WINDOWS_HEALTHCHECK_SCRIPT
    # No -Launcher here: the healthcheck defaults it to the launcher beside
    # itself, which keeps this /TR under schtasks' 261-character limit even
    # for a long user name (C:\Users\Administrator\.local\... fits ~205).
    watchdog_cmd = (
        f'powershell.exe -NoProfile -NonInteractive -WindowStyle Hidden '
        f'-ExecutionPolicy Bypass -File "{healthcheck}" '
        f'-BaseUrl "http://{bind}:{port}"'
    )
    start_cmd = f'Start-Process -FilePath "{launcher}" -WindowStyle Hidden'
    return [
        [
            "reg", "add", WINDOWS_RUN_REG_KEY,
            "/v", WINDOWS_FRONTDOOR_VALUE, "/t", "REG_SZ",
            "/d", f'"{launcher}"', "/f",
        ],
        [
            "schtasks", "/Create", "/F", "/SC", "MINUTE", "/MO", "1", "/RL", "LIMITED",
            "/TN", WINDOWS_WATCHDOG_TASK, "/TR", watchdog_cmd,
        ],
        [
            "powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
            "-Command", start_cmd,
        ],
    ]


def install(
    deploy: Path,
    *,
    system: str | None = None,
    home: Path | None = None,
    route: Path | None = None,
    splice_bin: str | None = None,
    python_exe: str | None = None,
    dry_run: bool = False,
    run: CommandRunner = run_command,
) -> dict[str, Any]:
    """Copy the platform service files into place and start the door.

    Linux gets the systemd user units under ~/.config/systemd/user plus
    the healthcheck script the probe unit ExecStarts on; macOS gets the
    launchd plists under ~/Library/LaunchAgents; Windows gets an unprivileged
    HKCU Run registry autostart entry + MINUTE watchdog via
    `reg add HKCU\\...\\Run` and `schtasks /Create /SC MINUTE /MO 1 /RL LIMITED`
    plus `splice-healthcheck.ps1` and `splice-frontdoor.cmd`. Returns a report —
    `errors` collects every copy or enable failure rather than stopping,
    so a half-installed host shows exactly which step needs a hand."""
    system = system or platform.system()
    home = home or Path.home()
    report: dict[str, Any] = {
        "system": system, "dry_run": dry_run, "installed": [], "enabled": [], "errors": [],
    }
    generated: list[tuple[Path, str]] = []
    best_effort: list[list[str]] = []
    if system == "Linux":
        target = home / ".config/systemd/user"
        share = home / ".local/share/splice/deploy"
        steps = [
            ("copy", deploy / name, target / name) for name in SYSTEMD_UNITS
        ]
        steps.append(("copy", deploy / "splice-healthcheck.sh",
                      share / "splice-healthcheck.sh"))
        enables = [["systemctl", "--user", "enable", "--now", name]
                   for name in SYSTEMD_ENABLE]
        daemon_reload = ["systemctl", "--user", "daemon-reload"]
    elif system == "Darwin":
        target = home / "Library/LaunchAgents"
        share = home / ".local/share/splice/deploy"
        uid = os.getuid() if hasattr(os, "getuid") else 0
        steps = [
            ("copy", deploy / name, target / name) for name in LAUNCHD_PLISTS
        ]
        # the watchdog plist ExecStarts the shared probe script
        steps.append(("copy", deploy / "splice-healthcheck.sh",
                      share / "splice-healthcheck.sh"))
        enables = [
            ["launchctl", "bootstrap", f"gui/{uid}", str(target / name)]
            for name in LAUNCHD_PLISTS
        ]
        daemon_reload = None
    elif system == "Windows":
        share = home / ".local" / "share" / "splice" / "deploy"
        steps = [
            ("copy", deploy / WINDOWS_HEALTHCHECK_SCRIPT, share / WINDOWS_HEALTHCHECK_SCRIPT),
        ]
        generated.append((
            share / WINDOWS_LAUNCHER_SCRIPT,
            render_windows_launcher(home, route=route, splice_bin=splice_bin, python_exe=python_exe),
        ))
        enables = windows_schtasks_commands(home)
        # drop the legacy elevated ONLOGON door task if an older install left it
        best_effort = [
            ["schtasks", "/Delete", "/TN", task, "/F"] for task in WINDOWS_LEGACY_TASKS
        ]
        daemon_reload = None
    else:
        report["errors"].append(f"unsupported platform {system!r}")
        return report
    for _kind, src, dst in steps:
        report["installed"].append(str(dst))
        if dry_run:
            continue
        if not src.is_file():
            report["errors"].append(f"missing {src}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    for dst, content in generated:
        report["installed"].append(str(dst))
        if dry_run:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
    if dry_run:
        report["enabled"] = [" ".join(argv) for argv in (*best_effort, *enables)]
        return report
    for argv in best_effort:
        report["enabled"].append(" ".join(argv))
        with contextlib.suppress(OSError, subprocess.CalledProcessError):
            run(argv)
    if daemon_reload:
        try:
            run(daemon_reload)
        except (OSError, subprocess.CalledProcessError) as error:
            report["errors"].append(f"{' '.join(daemon_reload)}: {error}")
    if system == "Darwin":
        # a stale bootstrapped label makes bootstrap fail; bootout first,
        # ignoring the not-loaded error
        for name in LAUNCHD_PLISTS:
            with contextlib.suppress(OSError, subprocess.CalledProcessError):
                run(["launchctl", "bootout", f"gui/{uid}/{name.removesuffix('.plist')}"])
    for argv in enables:
        report["enabled"].append(" ".join(argv))
        try:
            run(argv)
        except (OSError, subprocess.CalledProcessError) as error:
            report["errors"].append(f"{' '.join(argv)}: {error}")
    return report


def _parse_schtasks_list(output: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for line in output.splitlines():
        if ":" not in line:
            continue
        key, _, val = line.partition(":")
        k = key.strip().lower().replace(" ", "_")
        if k and k not in parsed:
            parsed[k] = val.strip()
    return parsed


def status(
    *,
    system: str | None = None,
    home: Path | None = None,
    run: CommandRunner = run_command,
) -> dict[str, Any]:
    """Inspect standing-service registration state on Linux, macOS, or Windows."""
    system = system or platform.system()
    home = home or Path.home()
    report: dict[str, Any] = {"system": system, "installed": False, "units": {}, "errors": []}
    if system == "Windows":
        found_any = False
        reg_argv = ["reg", "query", WINDOWS_RUN_REG_KEY, "/v", WINDOWS_FRONTDOOR_VALUE]
        try:
            out = run(reg_argv) or ""
            found_any = True
            cmd_val = ""
            for line in out.splitlines():
                if WINDOWS_FRONTDOOR_VALUE in line and "REG_SZ" in line:
                    cmd_val = line.split("REG_SZ", 1)[1].strip()
                    break
            report["units"][WINDOWS_FRONTDOOR_VALUE] = {
                "exists": True,
                "status": "Registered",
                "command": cmd_val,
            }
        except (OSError, subprocess.CalledProcessError) as error:
            report["units"][WINDOWS_FRONTDOOR_VALUE] = {
                "exists": False,
                "status": "NotFound",
                "error": str(error),
            }
        for task in WINDOWS_TASKS:
            argv = ["schtasks", "/Query", "/TN", task, "/FO", "LIST"]
            try:
                out = run(argv)
                fields = _parse_schtasks_list(out or "")
                found_any = True
                report["units"][task] = {
                    "exists": True,
                    "status": fields.get("status", "Unknown"),
                    "next_run": fields.get("next_run_time", ""),
                }
            except (OSError, subprocess.CalledProcessError) as error:
                report["units"][task] = {"exists": False, "status": "NotFound", "error": str(error)}
        report["installed"] = found_any
        return report
    if system == "Linux":
        found_any = False
        for unit in SYSTEMD_ENABLE:
            argv = ["systemctl", "--user", "is-active", unit]
            try:
                out = (run(argv) or "").strip()
                found_any = True
                report["units"][unit] = {"exists": True, "status": out or "active"}
            except (OSError, subprocess.CalledProcessError) as error:
                report["units"][unit] = {"exists": False, "status": "inactive", "error": str(error)}
        report["installed"] = found_any
        return report
    if system == "Darwin":
        uid = os.getuid() if hasattr(os, "getuid") else 0
        found_any = False
        for name in LAUNCHD_PLISTS:
            label = name.removesuffix(".plist")
            argv = ["launchctl", "print", f"gui/{uid}/{label}"]
            try:
                run(argv)
                found_any = True
                report["units"][label] = {"exists": True, "status": "loaded"}
            except (OSError, subprocess.CalledProcessError) as error:
                report["units"][label] = {"exists": False, "status": "unloaded", "error": str(error)}
        report["installed"] = found_any
        return report
    report["errors"].append(f"unsupported platform {system!r}")
    return report


def uninstall(
    *,
    system: str | None = None,
    home: Path | None = None,
    port: int = 18092,
    dry_run: bool = False,
    run: CommandRunner = run_command,
) -> dict[str, Any]:
    """Stop and remove the platform standing-service registrations and scripts."""
    system = system or platform.system()
    home = home or Path.home()
    report: dict[str, Any] = {
        "system": system, "dry_run": dry_run, "disabled": [], "removed": [], "errors": [],
    }
    if system == "Windows":
        share = home / ".local" / "share" / "splice" / "deploy"
        best_effort = [
            # stop the running door before its scripts are deleted: whoever
            # holds the door port in Listen state is the door
            ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
             f"Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue"
             " | ForEach-Object { Stop-Process -Id $_.OwningProcess -Force -ErrorAction SilentlyContinue }"],
            # the legacy elevated ONLOGON door task, if an older install left it
            *(["schtasks", "/Delete", "/TN", task, "/F"] for task in WINDOWS_LEGACY_TASKS),
        ]
        disables = [
            ["reg", "delete", WINDOWS_RUN_REG_KEY, "/v", WINDOWS_FRONTDOOR_VALUE, "/f"],
            *([["schtasks", "/Delete", "/TN", task, "/F"] for task in WINDOWS_TASKS]),
        ]
        files = [share / WINDOWS_LAUNCHER_SCRIPT, share / WINDOWS_HEALTHCHECK_SCRIPT]
        post_cmd = None
    elif system == "Linux":
        target = home / ".config/systemd/user"
        share = home / ".local/share/splice/deploy"
        best_effort = []
        disables = [["systemctl", "--user", "disable", "--now", name] for name in SYSTEMD_ENABLE]
        files = [target / name for name in SYSTEMD_UNITS] + [share / "splice-healthcheck.sh"]
        post_cmd = ["systemctl", "--user", "daemon-reload"]
    elif system == "Darwin":
        target = home / "Library/LaunchAgents"
        share = home / ".local/share/splice/deploy"
        uid = os.getuid() if hasattr(os, "getuid") else 0
        best_effort = []
        disables = [
            ["launchctl", "bootout", f"gui/{uid}/{name.removesuffix('.plist')}"]
            for name in LAUNCHD_PLISTS
        ]
        files = [target / name for name in LAUNCHD_PLISTS] + [share / "splice-healthcheck.sh"]
        post_cmd = None
    else:
        report["errors"].append(f"unsupported platform {system!r}")
        return report

    if dry_run:
        report["disabled"] = [" ".join(argv) for argv in (*best_effort, *disables)]
        report["removed"] = [str(p) for p in files]
        return report

    for argv in best_effort:
        with contextlib.suppress(OSError, subprocess.CalledProcessError):
            run(argv)
    for argv in disables:
        report["disabled"].append(" ".join(argv))
        try:
            run(argv)
        except (OSError, subprocess.CalledProcessError) as error:
            report["errors"].append(f"{' '.join(argv)}: {error}")
    for path in files:
        if path.exists():
            try:
                path.unlink()
                report["removed"].append(str(path))
            except OSError as error:
                report["errors"].append(f"remove {path}: {error}")
    if post_cmd:
        try:
            run(post_cmd)
        except (OSError, subprocess.CalledProcessError) as error:
            report["errors"].append(f"{' '.join(post_cmd)}: {error}")
    return report
