"""splice-door serve — zero-flag drop-in launcher for the LSP1 door.

  splice-door serve --model <path_or_dir> [--port 8080] [--session S]
               [--budget-gb N] [--draft D] [--n-ctx N]
               [--tokenizer-url URL] [--no-tokenizer] [--splice-only] [--dry-run]

Installed as ``splice-door`` (the ``splice`` console script belongs to the
NeuralSplice package's unified front door — the two packages must never
clobber each other's entry point).

With an available native server, compare matched greedy completions on
private ports unless recurrent chat parity requires the plain reference.
Direct mode execs the native server: no proxy, and no NeuralSplice-specific
response fields or stats. Pass --splice-only for the LSP1 contract.

NeuralSplice plan:

  1. auto_router profiles the model + probes spawnable engines and picks
     monolith / specsplit+draft / layer-range split.
  2. The stage workers (target, draft, split halves) spawn under this
     supervisor with --ready-file readiness files.
  3. splice-core serve comes up with the coherence watchdog, the
     metacontroller, non-blocking /health and worker respawn+backoff
     armed; the door's --worker-cmd points at the target worker argv so
     a crashed worker is reaped, respawned and retried in-band.
  4. For llamacpp-family routes on a .gguf model the persistent
     ls-tokenizer daemon is spawned (vocab_only GGUF load, HTTP/1.1
     keep-alive) so the OpenAI endpoints accept plain text + chat
     messages without a second full llama-server process; it falls back
     to the legacy llama-server sidecar where ls-tokenizer isn't built.
  5. SIGINT/SIGTERM tears down every child; the monitor loop restarts
     non-target children the door's /proc reap kills during a respawn
     (a respawn recreates every channel file, so stale mmaps must die).

Non-goal: production process management — this is the dogfooding/
dev drop-in; a real supervisor should own restart policy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import select
import shlex
import shutil
import signal
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

from . import adapters, admission, auto_router, dspark, gpu_budget, llama_kv, persist_state, release_models
from .checkout import LS_ROOT

XKV = LS_ROOT.parent / "xkv-bridge"
TIER2 = LS_ROOT / "tier2-ane"
LLAMA_TARGETS = ("llamacpp", "llamacpp-cpu")
SUFFIX_TARGETS = ("omarchy-mlx", "mlx-lm", "mlx-serve")  # served by worker_mlx.py, which hosts --draft-spec suffix
REPO_SPLICE_CORE = LS_ROOT / "native" / "splice-core" / "zig-out" / "bin" / "splice-core"

DEFAULT_READY_WAIT_S = 120.0
PLE_READY_FLOOR_S = 300.0
PLE_READY_CAP_S = 1800.0
# Allow a slow cold page-in in addition to ordinary worker initialization.
# This is a deadline allowance, not a measurement of the host or drive.
PLE_PAGE_IN_BPS = 128 << 20


def find_splice_core() -> str | None:
    env = os.environ.get("SPLICE_CORE_BIN")
    if env and os.path.isfile(env):
        return env
    on_path = shutil.which("splice-core")
    if on_path:
        return on_path
    if REPO_SPLICE_CORE.is_file():
        return str(REPO_SPLICE_CORE)
    return None


def _resolve_host_profile(args, *, dry_run: bool, report=print) -> str:
    """The host profile path to hand the door: an explicit flag, else a cached
    profile, else one measured now. '' when the host stays unprofiled.

    Measuring is skipped on a dry run: a dry run prints a command and must not
    take seconds, write a scratch file or change any state.
    """
    explicit = getattr(args, "host_profile", "")
    if explicit:
        return explicit
    cached = str(persist_state.host_profile_path())
    if Path(cached).is_file():
        return cached
    if dry_run:
        return ""
    if _probe_host_profile(cached):
        report(f"[splice] host profile measured: {cached}")
        return cached
    return ""


def _probe_host_profile(path: str) -> str | None:
    """Measure this machine's RAM/storage bandwidth and power mode on first boot.

    Returns one summary line for the operator, or None on any failure: a host
    profile is an optimisation, and a launch must never block on it.

    The probe is implemented in the composer package, which owns `splice`. This
    package may not import another lane's (tools/test_boundaries.py), so it runs
    `splice profile-host` instead, the way it runs splice-core: one command,
    bounded, and a missing command simply leaves the host unprofiled.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = subprocess.run(["splice", "profile-host", "--profile-out", path],
                                capture_output=True, text=True, timeout=90)
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0 or not target.is_file():
        return None
    lines = result.stdout.strip().splitlines()
    return lines[-1] if lines else "host profile measured"


def _read_power_mode() -> str | None:
    """The live power mode right now, or None when it cannot be read.

    Asked of the OS directly, with the same commands the probe uses: `pmset` on
    macOS, `powerprofilesctl` on Linux, with a discharging battery limiting
    whatever the profile claims. This package may not import the composer lane
    that implements the full probe, and it does not need to: this is one short
    command, never called on the door's own request path, only from the
    supervisor loop.
    """
    system = sys.platform
    try:
        if system == "darwin":
            text = subprocess.run(["pmset", "-g"], capture_output=True, text=True,
                                  timeout=10, check=True).stdout
            low = re.search(r"^\s*lowpowermode\s+(\d)", text, re.MULTILINE | re.IGNORECASE)
            return ("low_power" if low[1] == "1" else "performance") if low else None
        if system.startswith("linux"):
            for uevent in sorted(Path("/sys/class/power_supply").glob("*/uevent")):
                try:
                    if "POWER_SUPPLY_STATUS=Discharging" in uevent.read_text(errors="replace"):
                        return "low_power"
                except OSError:
                    continue
            profile = subprocess.run(["powerprofilesctl", "get"], capture_output=True, text=True,
                                     timeout=10, check=True).stdout.strip()
            if profile in ("power-saver", "low-power"):
                return "low_power"
            if profile in ("balanced", "performance"):
                # "balanced" is the everyday profile of a plugged-in laptop and
                # limits nothing.
                return "performance"
    except (OSError, subprocess.SubprocessError):
        return None
    return None


def _write_profile_atomic(data: dict, path: str) -> None:
    """Replace a profile whole. A half-written one would leave the door unprofiled."""
    target = Path(path)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, target)


def _refresh_host_power(path: str) -> bool:
    """Bring a host profile's power mode up to date. True when it changed.

    The door reads the profile at launch and again on SIGUSR1, so a power-mode
    change only rewrites the profile: the caller sends SIGUSR1 and the door
    re-reads it in place. No restart, no teardown, no dropped request. Never
    leaves a profile corrupt: a failed write leaves the previous file untouched
    and reports no change.
    """
    mode = _read_power_mode()
    if mode is None:
        return False
    try:
        data = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict) or data.get("power") == mode:
        return False
    data["power"] = mode
    try:
        _write_profile_atomic(data, path)
    except OSError:
        return False
    return True


def _signal_power_change(profile: str) -> bool:
    """True when the power mode changed and the door must re-read its profile.

    This mirrors a contract with the door: the supervisor sends USR1 only when
    it handed the door a host profile, and the door handles USR1 exactly when
    it was handed one (``--host-profile``), with or without a metacontroller.
    An unprofiled host never reaches here, so nothing is signalled that would
    terminate an unprepared door.
    """
    return bool(profile) and _refresh_host_power(profile)


def _doors_reading(profile: str) -> list[int]:
    """PIDs of the doors that were handed this host profile.

    Only those handle SIGUSR1 (see `_signal_power_change`); to any other process
    the signal's default action is to terminate. A path with spaces does not
    match, which leaves that door unsignalled until its next start.
    """
    try:
        listing = subprocess.run(["ps", "-axww", "-o", "pid=,args="], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    doors = []
    for line in listing.stdout.splitlines():
        pid, *argv = line.split()
        if len(argv) > 2 and os.path.basename(argv[0]) == "splice-core" and argv[1] == "serve" \
                and "--host-profile" in argv[:-1] and argv[argv.index("--host-profile") + 1] == profile:
            doors.append(int(pid))
    return doors


def tune(args) -> int:
    """Re-measure this machine and hand the result to the doors serving on it.

    `serve` measures the host once, on first boot. This is the same probe on
    demand, for a machine that changed (a new disk, an eGPU, a different power
    source): the profile is replaced whole and each running door re-reads it in
    place, so the Conductor's spill and draft policy follow without a restart.
    """
    path = args.host_profile or str(persist_state.host_profile_path())
    if _probe_host_profile(path) is None:
        print(f"[splice] host not measured; {path} is unchanged "
              "(`splice profile-host` must be installed and able to run)", file=sys.stderr)
        return 1
    profile = json.loads(Path(path).read_text())
    chip = " ".join(v for v in (profile.get("chip") or {}).values() if v) or "unknown chip"
    print(f"[splice] host profile: {path}")
    print(f"  chip:         {chip}")
    if profile.get("ram_bytes"):
        print(f"  RAM:          {profile['ram_bytes'] / 2**30:.0f} GiB")
    print(f"  accelerators: {', '.join(profile.get('accelerators') or []) or 'none found'}")
    for unit in profile.get("accelerator_detail") or []:
        facts = [f"{unit['memory_bytes'] / 2**30:.1f} GiB" if unit.get("memory_bytes") else "",
                 "unified memory" if unit.get("unified_memory") else "",
                 f"compute capability {unit['compute_capability']}" if unit.get("compute_capability") else "",
                 f"{unit['cores']} cores" if unit.get("cores") else ""]
        print(f"    {unit['kind']}: {unit['name'] or unit['vendor']}" + "".join(f", {f}" for f in facts if f))
    ram, seq, rnd = (profile.get(key) or 0 for key in ("ram_read_Bps", "ssd_seq_read_Bps", "ssd_random_read_Bps"))
    print(f"  RAM read:     {f'{ram / 1e9:.1f} GB/s' if ram else 'unmeasured'}")
    print("  storage read: " + (f"{seq / 1e9:.1f} GB/s sequential, {rnd / 1e9:.1f} GB/s random"
                               if seq and rnd else "unmeasured"))
    print(f"  power:        {profile.get('power', 'unknown')}")
    print(f"  thermal:      {profile.get('thermal', 'unknown')}")
    for note in profile.get("notes") or []:
        if "unmeasured" in note:
            print(f"  note:         {note}")
    doors = _doors_reading(path)
    sigusr1 = getattr(signal, "SIGUSR1", None)
    if sigusr1 is not None:
        for pid in doors:
            with suppress(ProcessLookupError):
                os.kill(pid, sigusr1)
        print(f"[splice] {len(doors)} running door{'' if len(doors) == 1 else 's'} re-reading it"
              if doors else "[splice] no door is running; the next `splice serve` or `splice up MODEL` reads it")
    elif doors:
        print(f"[splice] {len(doors)} running door{'' if len(doors) == 1 else 's'} not signaled (SIGUSR1 unavailable on Windows); "
              "restart `splice serve` or `splice up MODEL` to apply")
    else:
        print("[splice] no door is running; the next `splice serve` or `splice up MODEL` reads it")
    moved = admission.measured_elsewhere(persist_state.state_root(), profile.get("hardware_signature") or "")
    if moved:
        print(f"[splice] {moved} recorded launch decision{'' if moved == 1 else 's'} measured on other hardware; "
              "each model measures every arm again on its next start")
    if args.model:
        # Self-profiling on any machine (the conductor's input): serve only
        # *suggests* this seed when the component profile is missing; tune is
        # the machine re-measurement pass, so it runs the same `splice-core
        # profile` probe itself and the next launch reads a real profile.
        cached = persist_state.hardware_profile_path(auto_router.profile_model(args.model), args)
        if not cached.is_file():
            core = find_splice_core()
            if core:
                result = subprocess.run([str(core), "profile", "--profile-out", str(cached)],
                                        capture_output=True, text=True, timeout=120)
                if result.returncode == 0 and cached.is_file():
                    print(f"[splice] component profile seeded: {cached}")
                else:
                    print("[splice] component profile seed failed; serve will suggest it again",
                          file=sys.stderr)
            else:
                print("[splice] splice-core binary not found; component profile not seeded",
                      file=sys.stderr)
        print(f"[splice] measuring every serving arm for {args.model}", file=sys.stderr)
        # The configuration `splice up MODEL` serves, so the decision is the one it replays.
        argv = ["serve", "--model", args.model, "--metacontroller", "online", "--retune", "--tune-only"]
        for spec, gguf in getattr(args, "draft_candidate", None) or []:
            argv += ["--draft-candidate", spec, gguf]
        return main(argv)
    return 0


class _PowerRefresh:
    """Runs the power check at most once per interval.

    The supervisor loop wakes once a second; a subprocess on every pass would be
    a steady cost for a fact that changes a few times a day.
    """

    def __init__(self, every_s: float = 30.0, clock=time.monotonic):
        self.every_s = every_s
        self.clock = clock
        self.last = self.clock()

    def __call__(self) -> bool:
        now = self.clock()
        if now - self.last < self.every_s:
            return False
        self.last = now
        return True


def find_llama_server() -> str | None:
    env = os.environ.get("LS_LLAMA_SERVER_BIN")
    if env and os.path.isfile(env):
        return env
    return shutil.which("llama-server")


def find_tokenizer() -> tuple[str | None, str | None]:
    """Resolve the tokenizer daemon: ls-tokenizer (vocab_only GGUF load,
    keep-alive HTTP) preferred; llama-server is the legacy fallback.
    Returns (path, kind) or (None, None)."""
    env = os.environ.get("LS_TOKENIZER_BIN")
    if env and os.path.isfile(env):
        return env, "ls-tokenizer"
    # beside the llamacpp worker binary (the native/ build output dir),
    # then the in-repo native/ build, then PATH
    spec_bin = adapters.SPECS.get("llamacpp", {}).get("bin", "")
    cands = [os.path.join(os.path.dirname(spec_bin), "ls-tokenizer")]
    cands.append(str(LS_ROOT / "native" / "ls-tokenizer"))
    for c in cands:
        if os.path.isfile(c):
            return c, "ls-tokenizer"
    on_path = shutil.which("ls-tokenizer")
    if on_path:
        return on_path, "ls-tokenizer"
    llama = find_llama_server()
    if llama:
        return llama, "llama-server"
    return None, None


def tokenizer_argv(kind: str, tok_bin: str, model: str,
                   tok_port: int) -> list:
    if kind == "ls-tokenizer":
        return [tok_bin, "--model", model, "--port", str(tok_port)]
    if kind == "strata-tokenizer":
        return [sys.executable, "-m", "layersplice.strata_tokenizer_srv",
                "--tokenizer", tok_bin, "--port", str(tok_port)]
    return [tok_bin, "-m", model, "--port", str(tok_port),
            "--ctx-size", "2048", "--n-gpu-layers", "0"]


def find_strata_tokenizer(model: str) -> str | None:
    env = os.environ.get("LS_STRATA_TOKENIZER")
    if env and os.path.isfile(env):
        return env
    mp = Path(model)
    for d in (mp.parent, mp.parent.parent):
        cand = d / "tokenizer.json"
        if cand.is_file():
            return str(cand)
    return None


# A .strata pack has no vision tower of its own; image chat is a verbatim
# relay to a loopback OpenAI endpoint (--strata-vision-url). These helpers
# find that endpoint with zero flags: a running server that advertises the
# served model id, plus a hint when a projector sits beside the pack.

_PROJECTOR_GLOBS = ("*mmproj*.gguf", "*vision*projector*.gguf",
                    "*projector*.gguf", "*vision*.gguf")

# Conventional vision-server ports, probed beside whatever listener discovery
# finds (it finds nothing on a host with a restricted /proc and no tools).
_VISION_PROBE_PORTS = (8080, 18100)


def find_strata_projector(model: str) -> str | None:
    """An mmproj/vision projector file adjacent to the .strata pack."""
    env = os.environ.get("LS_STRATA_MMPROJ")
    if env:
        return env if os.path.isfile(env) else None
    mp = Path(model)
    for d in (mp.parent, mp.parent.parent):
        for pat in _PROJECTOR_GLOBS:
            for cand in sorted(d.glob(pat)):
                if cand.is_file() and cand != mp:
                    return str(cand)
    return None


def _proc_listen_ports(paths=("/proc/net/tcp", "/proc/net/tcp6")) -> set[int]:
    """LISTEN ports from procfs (Linux). Empty elsewhere or on any error."""
    ports = set()
    for path in paths:
        try:
            with open(path, encoding="ascii") as f:
                next(f, None)
                for line in f:
                    parts = line.split()
                    if len(parts) < 4 or parts[3] != "0A":
                        continue
                    try:
                        ports.add(int(parts[1].rsplit(":", 1)[1], 16))
                    except (ValueError, IndexError):
                        continue
        except OSError:
            continue
    return ports


def _tool_output(argv: list[str]) -> str:
    tool = shutil.which(argv[0])
    if not tool:
        return ""
    try:
        return subprocess.run([tool, *argv[1:]], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _netstat_listen_ports() -> set[int]:
    """Windows `netstat -ano -p tcp`: `TCP  127.0.0.1:8080  0.0.0.0:0  LISTENING  1234`."""
    ports = set()
    for line in _tool_output(["netstat", "-ano", "-p", "tcp"]).splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[3].upper() == "LISTENING":
            with suppress(ValueError, IndexError):
                ports.add(int(parts[1].rsplit(":", 1)[1]))
    return ports


def _lsof_listen_ports() -> set[int]:
    """macOS/BSD `lsof -nP -iTCP -sTCP:LISTEN`: `... TCP 127.0.0.1:8080 (LISTEN)`."""
    ports = set()
    for line in _tool_output(["lsof", "-nP", "-iTCP", "-sTCP:LISTEN"]).splitlines():
        m = re.search(r":(\d+)\s+\(LISTEN\)", line)
        if m:
            ports.add(int(m.group(1)))
    return ports


def _tool_listen_ports() -> set[int]:
    """Best-effort LISTEN ports: netstat first on Windows, lsof first elsewhere (macOS
    ships netstat too, but its output is not Windows'), each falling back to the other."""
    order = ((_netstat_listen_ports, _lsof_listen_ports) if sys.platform == "win32"
             else (_lsof_listen_ports, _netstat_listen_ports))
    for scan in order:
        ports = scan()
        if ports:
            return ports
    return set()


def _vision_candidate_ports(exclude: set[int]) -> list[int]:
    ports = (_proc_listen_ports() or _tool_listen_ports()) | set(_VISION_PROBE_PORTS)
    return sorted(p for p in ports
                  if p not in exclude and 0 < p < 65536)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # the 3xx surfaces as an HTTPError: only the probed listener may answer


# The probe must reach the listener it names and nothing else: no environment proxy
# (http_proxy would send the request off the machine and take the proxy's answer as
# the listener's) and no redirect (another port's ids would be credited to this one).
_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())


def _v1_model_ids(port: int, timeout: float) -> list[str]:
    """Model ids a loopback endpoint advertises; [] on any failure."""
    try:
        with _LOOPBACK_OPENER.open(
                f"http://127.0.0.1:{port}/v1/models", timeout=timeout) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
    except Exception:
        return []
    ids = []
    for m in data.get("data") or []:
        if isinstance(m, dict) and isinstance(m.get("id"), str):
            ids.append(m["id"])
    return ids


def discover_strata_vision(model_id: str, exclude: set[int],
                           timeout: float = 0.5) -> str | None:
    """A running loopback vision server that serves `model_id`, if any."""
    ports = _vision_candidate_ports(exclude)
    if not ports:
        return None
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(24, len(ports))) as pool:
        futs = {pool.submit(_v1_model_ids, p, timeout): p for p in ports}
        for fut, port in futs.items():
            try:
                if model_id in fut.result():
                    return f"http://127.0.0.1:{port}"
            except Exception:
                continue
    return None


def resolve_strata_vision(args, door_port: int, tok_port: int | None) -> str:
    """Zero-flag vision handoff for a managed .strata route.

    Returns a loopback base URL when a running local vision server
    advertises the served model id; "" otherwise. An explicit
    --strata-vision-url always wins. LS_STRATA_VISION_PROBE=0 skips the
    listener scan for hosts where startup latency matters.

    The match is a claim, not proof of ownership: whichever loopback server
    advertises the id at the lowest port receives image requests verbatim.
    """
    explicit = (getattr(args, "strata_vision_url", "") or "").strip()
    if explicit:
        return explicit.rstrip("/")
    if os.environ.get("LS_STRATA_VISION_PROBE", "1") == "0":
        return ""
    model_id = Path(args.model).stem
    exclude = {door_port, tokenizer_port(door_port)}
    if tok_port:
        exclude.add(tok_port)
    found = discover_strata_vision(model_id, exclude)
    if found:
        print(f"[splice] vision handoff: auto-wired {found} (serves {model_id!r}); image "
              "requests go to it verbatim. Any local process that advertises this id is "
              "trusted with them: pass --strata-vision-url to choose the server, or "
              "LS_STRATA_VISION_PROBE=0 to turn the scan off", file=sys.stderr)
    elif find_strata_projector(args.model):
        print("[splice] vision projector found beside the .strata pack but no "
              "loopback vision server advertises this model; image requests "
              "will 400 — pass --strata-vision-url or start a local vision "
              "server", file=sys.stderr)
    return found or ""


def chans_spec(plan: dict) -> str:
    """plan channels -> the door's --chans 'name:dtype:d0xd1;...' spec."""
    return ";".join(
        f"{c['name']}:{c['dtype']}:{'x'.join(str(d) for d in c['shape'])}"
        for c in plan["channels"])


def port_free(port: int) -> bool:
    # A refused connect does not imply bindability (e.g. a client source port).
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except (OSError, OverflowError):
            return False
        return True


def tier2_argv(args) -> list:
    """The Neural Conductor advisory worker command: polls the door's SHM
    page, runs the compiled model, publishes advisories the metacontroller reads."""
    return [sys.executable, "-m", "tier2_ane.worker",
            "--shm", args.tier2_shm, "--pkg", args.tier2_pkg,
            "--backend", args.tier2_backend]


def tier2_env() -> dict:
    return {"PYTHONPATH": os.pathsep.join(
        [str(TIER2)] + ([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []))}


def check_tier2_args(args) -> str:
    """A failure string when --tier2-pkg/--tier2-backend cannot form a valid worker."""
    if not args.tier2_pkg:
        return "--tier2-backend needs --tier2-pkg" if args.tier2_backend != "auto" else ""
    if not args.tier2_shm:
        return "--tier2-pkg requires --tier2-shm"
    pkg = Path(args.tier2_pkg)
    if not (pkg / "tier2_package.json").is_file() and not (pkg / "weights.npz").is_file():
        return "--tier2-pkg needs tier2_package.json or weights.npz"
    return ""


def _port(text: str) -> int:
    """The door's public bind port: refuse anything that cannot bind or that
    lies about itself (0 binds an ephemeral port, then the door prints
    127.0.0.1:0 while clients cannot reach it; >65535 reports a bogus
    'already serving'). Matches hccomposer.cli._port; this package may not
    import the composer lane (tools/test_boundaries.py)."""
    try:
        port = int(text)
    except ValueError:
        port = -1
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError(f"{text!r} is not a port: use 1 to 65535")
    return port


def tokenizer_port(door: int) -> int:
    if port_free(door + 1):
        return door + 1
    # Hold the first candidate while allocating another if it is the door.
    with socket.socket() as candidate:
        candidate.bind(("127.0.0.1", 0))
        port = candidate.getsockname()[1]
        return port if port != door else probe_port()


def http_ok(url: str, timeout_s: float = 60.0, child=None) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline and (child is None or child.poll() is None):
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                return r.status == 200
        except Exception:
            time.sleep(0.4)
    return False


_SESSION_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")


def _valid_session(session: str) -> bool:
    # joins into shm/log paths and names an rmtree target: no separators,
    # no traversal, no leading dot-dash soup.
    return bool(_SESSION_RE.fullmatch(session)) and ".." not in session


def _run_log_dir(session: str) -> str:
    """Private 0700 dir for this run's child logs.

    Predictable /tmp/splice-<session>-*.log names let another local user
    pre-create the file: O_NOFOLLOW stops symlinks but not a hardlinked
    clobber target or a planted regular file."""
    return tempfile.mkdtemp(prefix=f"splice-{session}-")


def _strata_ple_bytes(stage: dict) -> int:
    """Size of the sidecar whose RAM page-in blocks this worker's ready file.

    Match ls_worker_strata_q4's explicit path, environment override, and
    ordered sibling search. Sizing is best effort: the worker still validates
    and opens the file, and its exit is reported immediately.
    """
    if stage.get("engine") != "strata-q4":
        return 0
    argv = stage["argv"]
    options = {flag: value for flag, value in zip(argv, argv[1:])
               if flag in ("--ple-gguf", "--ple-io")}
    if options.get("--ple-io") == "direct":
        return 0  # The native worker does not fault the whole table in this mode.
    env = stage.get("env") or {}
    configured = options.get("--ple-gguf") or env.get(
        "LS_STRATA_PLE_GGUF", os.environ.get("LS_STRATA_PLE_GGUF", ""))
    try:
        if configured:
            path = Path(configured)
        else:
            # Keep in sync with auto_find_sibling in ls_worker_strata_q4.cpp.
            entries = sorted(p for p in Path(stage["model"]).parent.iterdir() if p.is_file())
            path = next((p for pattern in ("ple-q8_0.gguf", "ple-q8.gguf", "ple-q4.gguf", "ple")
                         for p in entries if pattern in p.name.lower()), None)
            if path is None:
                return 0
        info = path.stat()
        return info.st_size if stat.S_ISREG(info.st_mode) else 0
    except OSError:
        return 0


class Children:
    """Supervised child processes; teardown kills all, no orphans."""

    def __init__(self, ready_wait=DEFAULT_READY_WAIT_S):
        self.ready_wait = ready_wait
        self.procs: dict[str, subprocess.Popen] = {}
        self.argvs: dict[str, tuple[list, dict | None, str]] = {}
        self.last_respawn: dict[str, float] = {}
        self.ready: dict[str, str] = {}
        self.weights: dict[str, str] = {}
        self.holders: dict[str, int] = {}
        self.target_fd: int | None = None
        self.stopping = False

    def spawn(self, name: str, argv: list, env: dict | None = None,
              supervise: bool = True, ready_file: str = "",
              log: str = "", weights: str = "") -> subprocess.Popen:
        fd = (os.open(log,
                      os.O_WRONLY | os.O_CREAT | os.O_APPEND
                      | getattr(os, "O_NOFOLLOW", 0), 0o644)
              if log else os.open(os.devnull, os.O_WRONLY))
        with os.fdopen(fd, "ab") as f:
            p = subprocess.Popen(argv, env=os.environ | env if env else None, stdin=subprocess.DEVNULL,
                                 stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
        self.procs[name] = p
        self.ready[name] = ready_file
        if weights:
            self.weights[name] = os.path.realpath(weights)
        if supervise:
            self.argvs[name] = (argv, env, ready_file)
        print(f"[splice] {name} pid={p.pid}: {' '.join(argv)[:140]}",
              file=sys.stderr)
        return p

    def _registry(self, action: str, name: str, pid: int):
        # Lane isolation: the registry owns its file format and locking.
        subprocess.run([sys.executable, "-m", "xkv.weight_registry", action,
                        str(pid), self.weights[name], name],
                       cwd=XKV if XKV.is_dir() else None, check=True)

    def _join(self, name: str, pid: int):
        if name in self.weights and self.holders.get(name) != pid:
            self._registry("join", name, pid)
            self.holders[name] = pid

    def _leave(self, name: str):
        if name in self.holders:
            self._registry("leave", name, self.holders[name])
            del self.holders[name]

    def wait_ready(self, name: str, timeout: float):
        p, ready = self.procs[name], self.ready[name]
        deadline = time.monotonic() + timeout
        while p.poll() is None:
            if not ready or Path(ready).exists():
                self._join(name, p.pid)
                return
            if time.monotonic() >= deadline:
                raise TimeoutError(f"{name} never became ready")
            time.sleep(0.05)
        raise RuntimeError(f"{name} exited rc={p.returncode} before ready")

    def _track_target(self):
        # The door, not this supervisor, spawns replacement stage0 workers.
        if "stage0" not in self.weights or self.procs["stage0"].poll() is None:
            return
        if self.target_fd is not None:
            if not select.select([self.target_fd], [], [], 0)[0]:
                return
            os.close(self.target_fd)
            self.target_fd = None
            self._leave("stage0")
        replacement = self._replacement()
        if replacement is None:
            self._leave("stage0")
            return
        pid, self.target_fd = replacement
        if self.holders.get("stage0") != pid:
            self._leave("stage0")
            self._join("stage0", pid)

    def _ready_pid(self) -> int | None:
        with open(self.ready["stage0"], "rb") as marker:
            text = marker.read(12).strip()
        if text.isdigit() and 1 < int(text) < 2**31:
            return int(text)
        return None

    def _replacement(self) -> tuple[int, int | None] | None:
        door = self.procs["door"].pid
        try:
            pid = self._ready_pid()
            if pid is None or pid == door:
                return None
            # Without pidfds, recheck group membership each tick and never signal a bare PID.
            fd = os.pidfd_open(pid) if hasattr(os, "pidfd_open") else None
        except (FileNotFoundError, ProcessLookupError):
            return None
        if not hasattr(os, "getpgid"):
            return None
        with suppress(ProcessLookupError):
            if os.getpgid(pid) == door:
                if fd is None or not select.select([fd], [], [], 0)[0]:
                    return pid, fd
        if fd is not None:
            os.close(fd)
        return None

    def respawn_dead(self) -> list[str]:
        """Restart supervised children that exited. Returns names."""
        restarted = []
        now = time.monotonic()
        for name, p in self.procs.items():
            if name not in self.argvs:
                p.poll()
        self._track_target()
        for name, (argv, env, ready) in self.argvs.items():
            p = self.procs.get(name)
            if p is not None and p.poll() is None:
                continue
            self._leave(name)
            # a crash-looping child (e.g. port-still-held sidecar) gets
            # one respawn per 5s, not one per monitor tick
            if now - self.last_respawn.get(name, -60) < 5.0:
                continue
            if ready:
                Path(ready).unlink(missing_ok=True)
            print(f"[splice] {name} exited; respawning", file=sys.stderr)
            self.spawn(name, argv, env, supervise=True, ready_file=ready)
            self.last_respawn[name] = now
            if name in self.weights:
                self.wait_ready(name, self.ready_wait)
            restarted.append(name)
        return restarted

    def stop_all(self):
        self.stopping = True
        for p in self.procs.values():
            if p.poll() is None:
                with suppress(ProcessLookupError):
                    if hasattr(os, "killpg"):
                        os.killpg(p.pid, signal.SIGTERM)
                    else:
                        p.terminate()
        grace = 5.0
        with suppress(ValueError):
            seconds = float(os.environ.get("LS_STOP_GRACE_S", "5"))
            if 0 <= seconds < float("inf"):
                grace = seconds
        deadline = time.monotonic() + grace
        for p in self.procs.values():
            try:
                p.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    if hasattr(os, "killpg"):
                        os.killpg(p.pid, signal.SIGKILL)
                    else:
                        p.kill()
                p.wait()
        # Waiting for the door alone does not wait for its replacement worker.
        if self.target_fd is not None:
            fd = self.target_fd
            with suppress(ProcessLookupError):
                if not select.select([fd], [], [], max(0, deadline - time.monotonic()))[0]:
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                    select.select([fd], [], [], 5)
            os.close(fd)
            self.target_fd = None
        for name in list(self.holders):
            try:
                self._leave(name)
            except (OSError, subprocess.CalledProcessError) as exc:
                print(f"[splice] registry cleanup failed for {name}: {exc}", file=sys.stderr)


SPLM_DIR = LS_ROOT / "splm"


def _splm_ok(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(4) == b"SPLM"
    except OSError:
        return False


def _splm_min_b(pol) -> float | None:
    """A policy row's params floor, or None when the row cannot rank.

    A non-dict row, or a min_b that is not a real number (a string like
    "20.0", a bool, null), is malformed: sorted() on a str/float mix and
    `params_b >= "x"` both raise TypeError, so one bad row would kill the
    whole selection AND the promoted.bin fallback. The bad row drops out;
    the numeric rows and the fallback still apply. NaN/inf floors can
    never match params_b, so they refuse the row too.
    """
    if not isinstance(pol, dict):
        return None
    v = pol.get("min_b", 0.0)
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    try:
        return float(v)
    except OverflowError:  # a JSON integer like 10**400 cannot become a double
        return None


def select_bundled_splm(params_b: float) -> tuple[str, str]:
    """Pick the bundled promoted policy nearest the model's scale.

    splm/manifest.json lists promoted checkpoints, each with a min_b
    floor on total params; the highest floor the model clears wins.
    Checkouts without a manifest fall back to a bare promoted.bin.
    Returns (weights_path, policy_id).
    """
    try:
        doc = json.loads((SPLM_DIR / "manifest.json").read_text())
    except (OSError, ValueError):
        doc = None
    policies = doc.get("policies", []) if isinstance(doc, dict) else []
    if not isinstance(policies, list):
        policies = []
    ranked = sorted(
        ((mb, p) for p in policies if (mb := _splm_min_b(p)) is not None),
        key=lambda t: t[0], reverse=True)
    for mb, pol in ranked:
        wname = pol.get("weights", "")
        if not isinstance(wname, str):
            continue
        w = SPLM_DIR / wname
        if params_b >= mb and _splm_ok(w):
            return str(w), pol.get("id", w.stem)
    legacy = SPLM_DIR / "promoted.bin"
    if _splm_ok(legacy):
        return str(legacy), "promoted"
    return "", ""


def resolve_meta_weights(args, params_b: float = 0.0) -> str:
    """SPLM checkpoint resolution: flag > env > model-local > bundled (opt-in).

    Default to the heuristic. The historical GB10 comparison had divergent
    outputs and cannot establish a lossless throughput win.

    Bundled promoted checkpoints are EXPERIMENTAL / Phase-2 and load only
    when the operator opts in with LS_SPLM_BUNDLED=1. Explicit
    --meta-weights, SPLM_WEIGHTS, or a per-model splm-promoted.bin still
    select a learned head on purpose.
    """
    if args.meta_weights:
        return args.meta_weights
    env = os.environ.get("SPLM_WEIGHTS")
    if env:
        return env
    mp = Path(args.model)
    cands = [mp if mp.is_dir() else mp.parent]
    root = args.models_root or os.environ.get("LS_MODELS_ROOT", "")
    if root:
        cands.append(Path(root))
    for d in cands:
        c = d / "splm-promoted.bin"
        if c.is_file():
            return str(c)
    if os.environ.get("LS_SPLM_BUNDLED") == "1":
        return select_bundled_splm(params_b)[0]
    return ""


def _xkv_spec_hash(desc: dict) -> str:
    """The u64 arm-spec hash xkv.swapgate prints for a wire Descriptor, in-process.

    xkv.swapgate.spec_hash digests ``json.dumps`` of the session-static fields
    (``xkv.swapgate.COMPAT_FIELDS``), sorted keys, default separators, through
    sha256[:8] as a u64. This mirrors that exactly — verified against the
    subprocess output for the pinned test vector (0x68887bb7c9754469) — so the
    per-admission subprocess spawn (~300 ms: interpreter + xkv package import)
    disappears. Keep the field set in lockstep with xkv.swapgate.COMPAT_FIELDS;
    the parity test in tests/unit/test_auto_router.py covers both branches.
    """
    spec = {k: desc[k] for k in
            ("n_head_kv", "head_dim", "head_dim_v", "rope_style", "rope_theta",
             "n_tokens", "pos0")}
    canon = json.dumps(spec, sort_keys=True).encode()
    return f"0x{int.from_bytes(hashlib.sha256(canon).digest()[:8], 'big'):016x}"


def alternate_env(p: auto_router.ModelProfile, r: auto_router.Route, available: bool) -> dict:
    """Both llama targets load the same GGUF with empty KV at admission."""
    if not available or r.engine not in LLAMA_TARGETS or r.mode == "split" or p.fmt != "gguf":
        raise ValueError("--alt-target requires two available full-model llama.cpp GGUF workers")
    # Match llama_model_rope_type. Hybrid, MLA and model-dependent RoPE
    # cannot be proven compatible by the v1 KV descriptor: replay on switch.
    if p.arch in release_models.FAMILIES or p.arch in {
            "qwen3next", "qwen35", "qwen35moe", "qwen4exp", "glm4", "glm4moe", "glm5_next",
            "glm-dsa", "glm_loop", "kimi-linear", "inkling2", "inkling2_loop", "deepseek2", "deepseek32", "deepseek4"}:
        return {"SPLICE_SPECHASH_PRIMARY": "0", "SPLICE_SPECHASH_ALT": "0"}
    if p.arch in {"llama", "llama4", "mistral3", "deepseek"}:
        style = "interleaved"
    elif p.arch in {"qwen", "qwen2", "qwen2moe", "qwen3", "qwen3moe", "gemma", "gemma2",
                    "gemma3", "gemma3n", "gemma4", "minimax-m2", "minimax-m3", "seed_oss", "step35"}:
        style = "split_half"
    else:
        raise ValueError(f"unknown alternate GGUF architecture: {p.arch}")
    if min(p.n_layers, p.n_kv, p.head_dim, p.head_dim_v) <= 0 or not (
            math.isfinite(p.rope_theta) and p.rope_theta > 0):
        raise ValueError("cannot verify alternate KV descriptor for this GGUF")
    desc = dict(version=1, model_id=Path(p.path).stem, n_layer=p.n_layers,
                n_head_kv=p.n_kv, head_dim=p.head_dim, head_dim_v=p.head_dim_v,
                rope_style=style, rope_theta=p.rope_theta, n_tokens=0, pos0=0,
                k={"encoding": "f16"}, v={"encoding": "f16"})
    digest = _xkv_spec_hash(desc)
    if not 0 < int(digest, 16) < 2**64:
        raise ValueError("invalid XKV descriptor hash")
    return {"SPLICE_SPECHASH_PRIMARY": digest, "SPLICE_SPECHASH_ALT": digest}


_LLAMA_KV_ALIASES = {
    "f16": "f16", "fp16": "f16", "bf16": "bf16", "f32": "f32", "fp32": "f32",
    "q8_0": "q8_0", "int8": "q8_0", "q8": "q8_0",
    "q4_0": "q4_0", "q4_1": "q4_1", "q5_0": "q5_0", "q5_1": "q5_1",
}
_LLAMA_KV_QUANTIZED = frozenset({"q8_0", "q4_0", "q4_1", "q5_0", "q5_1"})


def _norm_llama_kv(raw: str, flag: str) -> str:
    val = _LLAMA_KV_ALIASES.get(raw.strip().lower())
    if not val:
        raise ValueError(f"unsupported {flag} value {raw!r} (want f16, q8_0/int8, bf16, f32, q4_0, q4_1, q5_0, q5_1)")
    return val


def _parked_root_int8_kv(p: auto_router.ModelProfile, n_ctx: int) -> tuple[int, int, int] | None:
    """GGUF-only: symmetric q8_0 KV when the f16 KV footprint at n_ctx exceeds
    the worker's parked-root snapshot budget but q8_0 fits — INT8 KV is what
    makes large-prefix (240K-class) LSP1_ROOT_SNAP reuse possible for this
    quant. Returns (f16_bytes, q8_bytes, budget) when the gate fires."""
    if getattr(p, "fmt", "") != "gguf" or n_ctx <= 0 or getattr(p, "latent_kv", 0):
        return None  # an MLA latent cache is not the K and V planes llama_kv sizes
    f16 = llama_kv.kv_total_bytes(p, n_ctx, "f16", "f16")
    q8 = llama_kv.kv_total_bytes(p, n_ctx, "q8_0", "q8_0")
    budget = llama_kv.host_root_limit()
    if f16 > budget and 0 < q8 <= budget:
        return f16, q8, budget
    return None


def _gguf_context(p: auto_router.ModelProfile, r: auto_router.Route, args, kv_meta: dict,
                  unified: str | None = None,
                  *, split_vram: int | None = None) -> int:
    """The context for an IQ4_XS or Nano GGUF without --n-ctx: as much of its
    trained length, up to Strata's default, as free VRAM holds beside the
    fully offloaded weights, or as unified memory (`unified`: its meminfo)
    holds with a parked root of that context. Any draft model or second
    worker keeps the plain default, because the budget does not know its KV.

    `split_vram` (the card figure the arm's --n-gpu-layers is budgeted
    with) rescues one shape: weights larger than the free VRAM have no
    full offload at any context, so the answer above is the plain default
    because nothing fit, not an answer. There a recurrent plain arm -- it
    loads no drafter -- takes the largest context a partial offload can
    serve instead (issue #663)."""
    nano = getattr(p, "fmt", "") == "gguf" and p.arch in release_models.NANO
    if (not (nano or auto_router.is_iq4_xs(p)) or r.engine not in ("llamacpp", "sandrune")
            or r.mode != "monolith" or args.alt_target):
        return args.n_ctx
    budget = {"floor": args.n_ctx, "cap": adapters.STRATA_CONTEXT, "kv_k": kv_meta["k"], "kv_v": kv_meta["v"]}
    if unified:
        n_ctx = gpu_budget.unified_context_for(p, meminfo=unified, **budget)
        room = "unified memory with room to park it"
    else:
        free = gpu_budget.probe_free_vram_bytes()
        if free is None:
            return args.n_ctx
        n_ctx = gpu_budget.context_for(p, free_bytes=free, **budget)
        room = f"{free / (1 << 30):.1f} GiB of free VRAM"
        # Weights larger than the card have no full offload at any context,
        # so the answer above is the plain default because nothing fit --
        # not because the card is small. A recurrent plain arm loads no
        # drafter, so the context its own layer budget funds across a
        # partial offload is servable; staying at the floor refuses the
        # 240K-class coding follow-up outright (issue #663: the retested
        # 32 GiB IQ4_XS artifact on an idle 24 GiB RTX 3090 planned 8192
        # on every zero-flag start).
        if split_vram and n_ctx <= args.n_ctx and p.size_bytes > free:
            n_ctx = gpu_budget.split_context_for(p, vram_bytes=split_vram, **budget)
            room = f"{split_vram / (1 << 30):.1f} GiB of VRAM split across a partial offload"
    if n_ctx > args.n_ctx:
        kv = gpu_budget.snapshot_bytes(p, n_ctx, kv_meta["k"], kv_meta["v"])
        label = p.arch if nano else "IQ4_XS"
        kind = "KV/state" if nano else "KV"
        print(f"[splice] {label}: context {n_ctx} ({kv / (1 << 30):.1f} GiB of {kv_meta['k']} {kind}) fits "
              f"{room}; --n-ctx overrides", file=sys.stderr)
    return n_ctx


# Deliberate policy, not an admission model: prefer int8/q8_0 KV on
# strata-q4 once the fp16 KV pool alone reaches 2 GiB. The worker admits on
# live device/host budgets over the whole visit_prefix image (DF2 included),
# so no host-side constant predicts admission — but a multi-GiB KV pool is
# what displaces expert chunks on 16-24 GB cards at 128K+ context, and int8
# halves it (~1.94x). --kv fp16 or --cache-type-* always opt out.
STRATA_INT8_AUTO_POOL_BYTES = 2 << 30


def _strata_auto_int8_kv(p: auto_router.ModelProfile, n_ctx: int) -> tuple[int, int] | None:
    """fp16/int8 KV pool sizes when the launcher heuristic fires, else None."""
    if getattr(p, "fmt", "") != "strata" or n_ctx <= 0:
        return None
    f16 = llama_kv.strata_kv_pool_bytes(p, n_ctx, "fp16")
    i8 = llama_kv.strata_kv_pool_bytes(p, n_ctx, "int8")
    if f16 >= STRATA_INT8_AUTO_POOL_BYTES and i8 > 0:
        return f16, i8
    return None


def resolve_kv_cache(p: auto_router.ModelProfile, r: auto_router.Route, args,
                     engines: dict | None = None) -> tuple[list[str], list[str], dict]:
    """Resolve KV cache precision flags for worker and native reference arms.

    Zero-flag IQ4_XS GGUF models on llama.cpp workers automatically enable
    q8_0 INT8 KV on both ls-worker-llamacpp and the native llama-server arm
    (with flash attention on) so exactness calibration compares matched KV
    precision. Any other GGUF quant gets the same treatment when its f16 KV
    footprint at the requested context would exceed the parked-root snapshot
    budget but q8_0 fits. On strata-q4 the launcher policy prefers int8 KV
    once the fp16 pool reaches STRATA_INT8_AUTO_POOL_BYTES (a documented
    VRAM-relief heuristic; the worker itself admits on live device/host
    budgets). Explicit --kv fp16 or --cache-type-k/--cache-type-v
    always win.
    """
    kv_int8 = bool(getattr(args, "kv_int8", False))
    kv_mode = (getattr(args, "kv", "") or "").strip().lower()
    raw_k = (getattr(args, "cache_type_k", "") or "").strip()
    raw_v = (getattr(args, "cache_type_v", "") or "").strip()
    if kv_mode and kv_mode not in ("fp16", "int8"):
        raise ValueError(f"--kv must be fp16 or int8, got {kv_mode!r}")
    if kv_int8 and kv_mode == "fp16":
        raise ValueError("--kv-int8 conflicts with --kv fp16")
    if kv_mode == "int8":
        kv_int8 = True
    explicit = kv_int8 or bool(kv_mode) or bool(raw_k) or bool(raw_v)
    if r.engine == "strata-q4":
        want_int8 = kv_int8
        if raw_k or raw_v:
            k_norm = _norm_llama_kv(raw_k or "f16", "--cache-type-k")
            v_norm = _norm_llama_kv(raw_v or "f16", "--cache-type-v")
            if k_norm != v_norm or k_norm not in ("f16", "q8_0"):
                raise ValueError("strata-q4 supports symmetric fp16 or int8/q8_0 KV cache only")
            want_int8 = (k_norm == "q8_0")
        auto = False
        if not explicit:
            n_ctx = getattr(args, "n_ctx", 0) or auto_router.default_context(p)
            pools = _strata_auto_int8_kv(p, n_ctx)
            if pools is not None:
                want_int8 = True
                auto = True
        if want_int8:
            precs = (engines or {}).get("strata-q4", {}).get("kv_precisions")
            if precs is not None and "int8" not in precs:
                if not auto:
                    raise ValueError(
                        "installed ls-worker-strata-q4 does not advertise int8 KV support; "
                        "rebuild ls-worker-strata-q4 or serve an IQ4_XS GGUF on ls-worker-llamacpp with --kv-int8"
                    )
                print(f"[splice] {Path(getattr(p, 'path', 'model') or 'model').stem}: installed "
                      "ls-worker-strata-q4 predates int8 KV, serving fp16; rebuild it "
                      "(make -C layer-splice/native ls-worker-strata-q4) to enable it",
                      file=sys.stderr)
                return [], [], {"k": "fp16", "v": "fp16", "auto": False}
            if auto:
                gib = float(1 << 30)
                print(f"[splice] {Path(getattr(p, 'path', 'model') or 'model').stem}: fp16 KV "
                      f"pool at this context is ~{pools[0] / gib:.1f} GiB; int8/q8_0 KV "
                      f"(~{pools[1] / gib:.1f} GiB) halves it, leaving expert headroom "
                      "(--kv fp16 opts out)", file=sys.stderr)
            return ["--kv-int8"], [], {"k": "int8", "v": "int8", "auto": auto}
        return [], [], {"k": "fp16", "v": "fp16", "auto": False}
    if r.engine not in (*LLAMA_TARGETS, "sandrune"):
        if explicit:
            raise ValueError(f"KV cache precision flags are only supported on llama.cpp and strata-q4 workers, "
                             f"not {r.engine}")
        return [], [], {"k": "f16", "v": "f16", "auto": False}
    auto = False
    if raw_k or raw_v:
        tk = _norm_llama_kv(raw_k or ("q8_0" if kv_int8 else "f16"), "--cache-type-k")
        tv = _norm_llama_kv(raw_v or ("q8_0" if kv_int8 else "f16"), "--cache-type-v")
    elif kv_int8:
        tk, tv = "q8_0", "q8_0"
    elif kv_mode == "fp16":
        tk, tv = "f16", "f16"
    elif auto_router.is_iq4_xs(p) is True:
        tk, tv = "q8_0", "q8_0"
        auto = True
    elif (parked := _parked_root_int8_kv(
            p, getattr(args, "n_ctx", 0) or auto_router.default_context(p))) is not None:
        tk, tv = "q8_0", "q8_0"
        auto = True
        gib = float(1 << 30)
        print(f"[splice] {getattr(p, 'quant_name', '') or 'GGUF'}: f16 KV at this context is "
              f"~{parked[0] / gib:.1f} GiB, over the ~{parked[2] / gib:.1f} GiB "
              f"parked-root budget; q8_0 INT8 KV (~{parked[1] / gib:.1f} GiB) "
              f"enables prefix snapshot reuse", file=sys.stderr)
    else:
        tk, tv = "f16", "f16"
    if tk == "f16" and tv == "f16":
        return [], [], {"k": "f16", "v": "f16", "auto": False}
    precs = (engines or {}).get(r.engine, {}).get("kv_precisions")
    if precs is not None and "int8" not in precs:
        worker = adapters.SPECS[r.engine]["bin"]
        rebuild = ("rebuild against SandRunes" if r.engine == "sandrune"
                   else "rebuild it (make -C layer-splice/native ls-worker-llamacpp)")
        if not auto:
            raise ValueError(f"installed {worker} predates the KV cache flags; {rebuild} or drop them")
        label = getattr(p, "quant_name", "") or Path(getattr(p, "path", "model") or "model").stem
        print(f"[splice] {label}: installed {worker} predates q8_0 KV, serving f16; {rebuild} to enable it",
              file=sys.stderr)
        return [], [], {"k": "f16", "v": "f16", "auto": False}
    worker_flags = ["--cache-type-k", tk, "--cache-type-v", tv]
    native_flags = ["--cache-type-k", tk, "--cache-type-v", tv]
    if tv in _LLAMA_KV_QUANTIZED:
        native_flags += ["--flash-attn", "on"]
    return worker_flags, native_flags, {"k": tk, "v": tv, "auto": auto}


def dspark_block(spec: str, path: str) -> int:
    """The block a DSpark drafter was trained to propose; 0 for other methods and for a header that does not say.

    llama.cpp runs the drafter on as many slots as its draft limit, so a lower limit changes the drafter's input and
    costs acceptance. The worker gets the whole block, and the door asks for the first --spec-k tokens of it."""
    if spec != "draft-dspark" or not path:
        return 0
    try:
        return dspark.draft_len(auto_router.read_gguf_meta(path))
    except (OSError, ValueError, struct.error):
        return 0  # the worker names the problem when it loads the file


def managed_depths(args, spec: str, path: str) -> tuple[int, ...]:
    """The draft depths to measure for one candidate; 0 leaves the depth to the door.

    How many DSpark tokens pay depends on the drafter and on what a verified row costs on this card. On an RTX 3090
    three rows beat four (receipts/2026-12-16-rtx3090-qwen4-dflash2-managed). One managed VERIFY holds eight rows."""
    block = dspark_block(spec, path)
    if not block:
        return (0,)
    if pinned := getattr(args, "spec_k", 0):
        return (pinned,)
    return tuple(sorted({min(k, block) for k in (2, 4, 7)}))


def managed_flags(args) -> list:
    """Worker flags for an in-process drafter (native/ls_managed.h). Empty
    unless --draft-spec or --draft-model asked for managed decode."""
    flags = []
    for name in ("draft_spec", "draft_model"):
        if value := getattr(args, name, ""):
            flags += ["--" + name.replace("_", "-"), value]
    if getattr(args, "draft_spec", "") == "suffix":
        for name in ("draft_corpus_tokens", "draft_length"):
            if (value := getattr(args, name, None)) is not None:
                flags += ["--" + name.replace("_", "-"), str(value)]
    if block := dspark_block(getattr(args, "draft_spec", ""), getattr(args, "draft_model", "")):
        flags += ["--draft-n-max", str(block)]
    if (mib := getattr(args, "chonk_cache_mib", None)) is not None:
        flags += ["--chonk-cache-mib", str(mib)]
    return flags


def embedded_mtp_requested(args) -> bool:
    """True when draft-mtp would draft from the target's own NextN head."""
    if getattr(args, "draft_model", ""):
        return False
    specs = [s.strip() for s in (getattr(args, "draft_spec", "") or "").split(",")]
    return "draft-mtp" in specs


def format_worker_cmd(argv: list[str], *, platform: str | None = None) -> str:
    """Serialize worker argv in the quoting dialect door.workerArgs expects."""
    plat = sys.platform if platform is None else platform
    if plat == "win32":
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


def build_door_cmd(core: str, plan: dict, r: auto_router.Route,
                   args, tok_port: int | None, params_b: float = 0.0) -> list:
    sv = r.serve
    target_argv = plan["stages"][0]["argv"] if plan["stages"] else []
    strata_managed = r.engine == "strata-q4"
    engine_label = "strata" if strata_managed else r.engine
    mc_mode = "off" if strata_managed else args.metacontroller
    cmd = [core, "serve",
           "--session", plan["session"],
           "--in", sv["in"], "--out", sv["out"],
           "--chans", chans_spec(plan),
           "--listen", f"127.0.0.1:{args.port}",
           "--model", Path(args.model).stem,
           "--engine", engine_label,
           "--watchdog", "--intervene",
           "--metacontroller", mc_mode,
           "--timeout", str(args.timeout),
           "--respawn-wait", str(args.respawn_wait)]
    meta_weights = resolve_meta_weights(args, params_b) \
        if mc_mode != "off" else ""
    if meta_weights:
        cmd += ["--meta-weights", meta_weights]
    # Like --mc-state and --router-state, the host profile is written state: it
    # may not be pointed at a model, another profile, weights or a trace.
    host_profile = getattr(args, "host_profile", "")
    inputs = (args.model, r.draft_model, meta_weights, args.component_profile, args.meta_trace)
    input_paths = {Path(f).resolve() for f in inputs if f}
    for flag, persisted in (("--mc-state", args.mc_state),
                            ("--router-state", getattr(args, "router_state", "")),
                            ("--host-profile", host_profile)):
        if persisted and Path(persisted).resolve() in input_paths:
            raise ValueError(f"{flag} must not overwrite a model, profile, weights, trace or router state")
    if not strata_managed:
        if args.mc_state:
            cmd += ["--mc-state", args.mc_state]
        if args.meta_trace:
            cmd += ["--meta-trace", args.meta_trace]
        if getattr(args, "meta_max_k", None) is not None:
            cmd += ["--meta-max-k", str(args.meta_max_k)]
        if getattr(args, "tier2_shm", ""):
            cmd += ["--tier2-shm", args.tier2_shm]
        if args.component_profile:
            cmd += ["--component-profile", args.component_profile]
        if host_profile:
            cmd += ["--host-profile", host_profile]
        if getattr(args, "router_state", ""):
            cmd += ["--router-state", args.router_state]
    cmd += ["--n-ctx", str(args.n_ctx)]
    if managed_flags(args) or strata_managed:
        # One MANAGED record per round; the worker owns the drafter.
        cmd.append("--managed-decode")
        eff_k = args.spec_k or (7 if strata_managed else 8 if getattr(args, "draft_spec", "") == "suffix" else 0)
        if eff_k:
            cmd += ["--spec-k", str(eff_k)]
    if sv.get("alt_target"):
        cmd += ["--alt-target", sv["alt_target"]]
        cpu = [i for i, stage in enumerate((plan["stages"][0], plan["stages"][-1]))
               if stage["engine"] == "llamacpp-cpu"]
        if len(cpu) == 1:
            cmd += ["--kv-host-arm", str(cpu[0])]
    if sv.get("spec_k"):
        cmd += ["--spec-k", str(sv["spec_k"]), "--drafter", sv["drafter"]]
        if getattr(args, "draft_op", False) or r.draft_engine in LLAMA_TARGETS:
            cmd.append("--draft-op")
        if r.engine == r.draft_engine == "llamacpp" and os.getenv("LS_CUDA_VERIFY") != "0":
            cmd.append("--shared-gpu")
    if target_argv:
        cmd += ["--worker-cmd", format_worker_cmd(target_argv)]
    tok_base = args.tokenizer_url.rstrip("/") if args.tokenizer_url else (
        f"http://127.0.0.1:{tok_port}" if tok_port and tok_port > 0 else "")
    if tok_base:
        cmd += ["--tokenize-url", f"{tok_base}/tokenize",
                "--detokenize-url", f"{tok_base}/detokenize",
                "--template-url", f"{tok_base}/apply-template"]
    if strata_managed:
        cmd.append("--strata-chat")
    vision_base = (getattr(args, "strata_vision_url", "") or "").strip()
    if vision_base:
        if not strata_managed:
            raise ValueError("--strata-vision-url requires a managed .strata route (strata-q4)")
        cmd += ["--strata-vision-url", vision_base.rstrip("/")]
    return cmd


def banner(args, p: auto_router.ModelProfile, r: auto_router.Route,
           session: str, tok_port: int | None,
           tok_kind: str | None = None) -> None:
    """Resolved-config startup banner: what got picked, where it listens."""
    w = sys.stderr.write
    w("\n  splice serve\n")
    w(f"  model:      {p.arch or Path(args.model).name} "
      f"{'MoE' if p.is_moe else 'dense'} "
      f"{p.params_total:.1f}B total / {p.params_active:.1f}B active\n")
    w(f"  route:      {r.mode} on {r.engine}"
      + (f" (draft {os.path.basename(r.draft_model)} k={r.spec_k})"
         if r.mode == "specsplit" else "") + "\n")
    w(f"  session:    {session}\n")
    w(f"  door:       http://127.0.0.1:{args.port}"
      "  (OpenAI-compatible /v1/chat/completions, /v1/models, /health)\n")
    if tok_port and tok_port > 0:
        w(f"  tokenizer:  {tok_kind or 'daemon'} on :{tok_port}\n")
    elif args.tokenizer_url:
        w(f"  tokenizer:  external {args.tokenizer_url}\n")
    else:
        w("  tokenizer:  none (prompt_token_ids only)\n")
    w(f"  control:    watchdog+intervene, metacontroller={args.metacontroller},"
      f" respawn armed (max {2}x, ready within {args.respawn_wait:g}s)\n")
    if args.metacontroller != "off":
        mw = resolve_meta_weights(args, p.params_total)
        w(f"  splm:       {mw or 'none (deterministic policy)'}\n")
    if getattr(args, "tier2_pkg", ""):
        w(f"  tier2:      {Path(args.tier2_pkg).name} on {args.tier2_shm}"
          f" (backend {args.tier2_backend})\n")
    w("\n")


# Reserved splice-core exit after the last in-flight response has drained.
NATIVE_HANDOFF = 75


def collect_draft_candidates(args, roots, arch: str) -> list[tuple[str, str]]:
    if managed_flags(args) or args.draft or args.alt_target:
        return []
    pairs = getattr(args, "draft_candidate", ())
    if os.environ.get("LS_DFLASH2_DRAFT") or (not pairs and arch in DFLASH2_TARGETS):
        path = find_dflash2_draft(args.model, roots)
        return [("draft-dflash2", path)] if path else []

    candidates = {}
    for spec, raw in pairs:
        if spec not in admission.MANAGED_SPECS:
            raise ValueError(f"unknown draft candidate method: {spec}")
        path = Path(raw).expanduser()
        if path.suffix.lower() != ".gguf" or not path.is_file():
            raise ValueError(f"draft candidate must be a local GGUF file: {raw}")
        # HF snapshots use .gguf symlinks to extensionless blobs.
        candidates[spec, str(path.absolute())] = None
    return list(candidates)


# A DFlash2 block drafter consumes target-specific hidden taps. This is
# deliberately separate from the same-tokenizer, smaller-model draft scan.
DFLASH2_TARGETS = {
    "qwen4exp": r"qwen[-_ ]?4(?!\d)",
    "inkling2": r"inkling[-_ ]?2(?!\d)",
    "muse_glimmer": r"muse[-_ ]?glimmer",
    "nemochonk": r"nemo[-_ ]?chonk",
    "glm5_next": r"glm[-_ ]?5(?!\d|[._-]?4(?!\d))",
    "glm_loop": r"glm[-_ ]?5[._-]?4(?!\d)",
}


def _matches_dflash2(path, target):
    if not path.is_file() or path.samefile(target.path):
        return False
    meta = auto_router.read_gguf_meta(str(path))
    arch = meta.get("general.architecture")
    if arch not in ("dflash", "dflash2"):
        return False
    declared = meta.get(f"{arch}.target_architecture")
    if declared and release_models.canonical(declared) != target.arch:
        return False
    label = f"{path.name} {meta.get('general.name', '')}"
    if any(family != target.arch and re.search(pattern, label, re.I)
           for family, pattern in DFLASH2_TARGETS.items()):
        return False
    taps = meta.get(f"{arch}.target_layers")
    depth = meta.get(f"{arch}.block_count", 0)
    width = meta.get(f"{arch}.target_hidden_size", meta.get(f"{arch}.embedding_length"))
    vocab = meta.get(f"{arch}.vocab_size_unpadded") or meta.get(f"{arch}.vocab_size") or meta["_token_count"]
    if target.tokenizer_fp and meta["_token_map"] and target.tokenizer_fp != meta["_token_map"]:
        return False
    # Tap N is the state after N executed layers. A GLM-5.4 drafter also reads the last one (106).
    last = target.n_layers if target.arch == "glm_loop" else target.n_layers - 1
    return (type(depth) is int and 0 < depth < target.n_layers and (target.arch != "muse_glimmer" or depth == 5)
            and width == target.hidden and (not vocab or vocab == target.vocab)
            and isinstance(taps, list) and bool(taps)
            and all(type(i) is int and 0 <= i <= last for i in taps))


def find_dflash2_draft(model, roots):
    """Return the first compatible local or models-root GGUF, preferring Q8_0.

    LS_DFLASH2_DRAFT pins the only candidate, not an exemption from checks.
    The serve path passes its existing profile to avoid rereading the target.
    """
    target = auto_router.profile_model(str(model)) if isinstance(model, (str, os.PathLike)) else model
    if target.arch not in DFLASH2_TARGETS or target.fmt != "gguf":
        return ""
    env = os.environ.get("LS_DFLASH2_DRAFT")
    candidates = []
    if env:
        candidates.append(Path(env))
    else:
        dirs = [Path(target.path).parent, *(Path(r) for r in roots if r)]
        for directory in dict.fromkeys(dirs):
            with suppress(OSError):
                candidates.extend(p for p in directory.glob("*.gguf")
                                  if re.search(r"dflash[-_]?2(?!\d)", p.name, re.I))
        candidates.sort(key=lambda p: ("q8_0" not in p.name.lower(), p.name))
    for path in candidates:
        with suppress(OSError, ValueError, struct.error, OverflowError):
            if _matches_dflash2(path, target):
                return str(path)
    return ""


# --n-gpu-layers is already sized to the card, so llama.cpp's own fit can only warn that it gives up.
# An environment variable, because a llama-server from before --fit refuses to start on the flag.
NATIVE_ENV = {"LLAMA_ARG_FIT": "off"}


def native_commands(args, draft="", *, embedded_mtp=False, candidates=(), kv_flags=(),
                    stock_gguf=True, n_gpu_layers: int = 99, recurrent=False):
    """Only interchangeable local OpenAI servers. Explicit door contracts stay on LSP1.

    A recurrent model gets no llama-server speculation. The server checks a whole draft in one pass,
    whose logits can differ from the one-token passes of plain decode. Short completion probes
    cannot establish long, warm chat parity. ls-worker-llamacpp verifies these models one row at a time.
    """
    if (getattr(args, "splice_only", False) or args.no_tokenizer or args.tokenizer_url
            or args.meta_trace or getattr(args, "tier2_shm", "") or getattr(args, "hot_experts", 0)
            or args.metacontroller not in ("on", "online", "adaptive") or not stock_gguf):
        return []
    base = ["--model", args.model, "--host", "127.0.0.1"]
    if args.model.endswith(".strata"):
        return []
    if args.model.endswith(".gguf"):
        # dict.fromkeys keeps only distinct paths: an env-pinned llama-server
        # that is also on PATH (or a second identical probe) must not emit
        # the same candidate arm twice.
        servers = dict.fromkeys((find_llama_server(), shutil.which("llama-server")))
        # Dedupe by resolved path, not by string: env override and PATH
        # entry may spell the same binary differently.
        seen = set()
        for key in list(servers):
            resolved = os.path.realpath(key) if key else None
            if resolved in seen:
                del servers[key]
            else:
                seen.add(resolved)
        commands = []
        # The recurrent worker submits at most 2048 prompt rows with physical
        # batches of 512 (native/prompt_cuts.h). Pin the direct arm rather than
        # inheriting ambient LLAMA_ARG_BATCH/UBATCH or a server's new defaults.
        batches = ["--batch-size", "2048", "--ubatch-size", "512"] if recurrent else []
        if recurrent and not kv_flags:
            kv_flags = ("--cache-type-k", "f16", "--cache-type-v", "f16", "--flash-attn", "auto")
        for server in filter(None, servers):
            plain = [server, "--ctx-size", str(args.n_ctx), "--n-gpu-layers", str(n_gpu_layers),
                     "--parallel", "1", "--temp", "0", *batches, *kv_flags, *base]
            commands.append(plain)
            if recurrent:
                continue
            commands.append([*plain, "--spec-type", "ngram-simple"])
            if embedded_mtp:
                commands.append([*plain, "--spec-type", "draft-mtp"])
            if draft.endswith(".gguf"):
                commands.append([*plain, "--spec-type", "draft-simple", "--model-draft", draft])
            for spec, gguf in candidates:
                arm = [*plain, "--spec-type", spec, "--model-draft", gguf]
                if n_max := 4 if spec == "draft-dflash2" else dspark_block(spec, gguf):
                    arm += ["--spec-draft-n-max", str(n_max)]
                commands.append(arm)
        return commands
    mlx = shutil.which("mlx_lm.server")
    commands = [[mlx, *base]] if mlx else []
    py = os.environ.get("LS_MLX_LM_PY")
    if py or (not mlx and sys.platform == "darwin"):
        commands.append([py or sys.executable, "-m", "mlx_lm.server", *base])
    return commands


def probe_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def parity_ids(port, timeout, native):
    # llama-server's OpenAI surface omits token IDs. Never retokenize its text.
    body = dict(prompt="Explain how a sailboat can travel upwind. Describe the forces on "
                       "the keel and sails in detail, with an example from a coastal voyage.",
                max_tokens=128, temperature=0, cache_prompt=False)

    def post(path, payload):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/{path}", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            reply = json.load(response)
        if not isinstance(reply, dict):
            raise ValueError("invalid holdout response")
        return reply

    # One small untimed request first: the timed holdout then compares steady
    # decode, not a cold worker's first-request warm-up — the RTX 5060 Ti door
    # lost its own holdout 2.02s vs 1.15s to startup and handed the port back
    # to plain llama-server (receipts/2026-12-16-5060ti-adaptive-k-mixed).
    try:
        post("v1/completions", dict(body, max_tokens=8))
    except (OSError, ValueError):
        pass
    start = time.monotonic_ns()
    reply = post("v1/completions", body)
    elapsed_us = (time.monotonic_ns() - start) // 1000
    choices = reply.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return None
    text = choices[0].get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    ids = choices[0].get("token_ids")
    if native and ids is None:
        body.update(n_predict=128, return_tokens=True)
        replay = post("completion", body)
        if replay.get("content") != text:
            return None
        ids = replay.get("tokens")
    if (isinstance(ids, list) and len(ids) == 128 and all(type(t) is int and t >= 0 for t in ids)
            and len(set(ids)) > 16):
        return ids, elapsed_us
    return None


def profile_http(core, port, timeout, label, *, native=False):
    result = json.loads(subprocess.check_output(
        [core, "profile-http", "--port", str(port)], timeout=timeout))
    if not admission.timing_ok(result):
        raise ValueError("invalid profile-http timing receipt")
    result["ids"] = None
    try:
        holdout = parity_ids(port, timeout, native)
        if holdout:
            result["ids"], result["holdout_us"] = holdout
    except (OSError, ValueError) as exc:
        print(f"[splice] {label} token parity unavailable: {exc}", file=sys.stderr)
    print(f"[splice] {label} p50={result['us_per_token']} us/token "
          f"parity_ids={len(result['ids'] or [])} holdout_us={result.get('holdout_us')}", file=sys.stderr)
    return result


def _variant(cmd):
    return cmd[cmd.index("--spec-type") + 1] if "--spec-type" in cmd else "plain"


def probe_native(core, cmd, timeout):
    """One native server started alone and measured; None when it could not be."""
    kids = Children()
    port = probe_port()
    try:
        p = kids.spawn("baseline", [*cmd, "--port", str(port)], NATIVE_ENV, supervise=False)
        if not http_ok(f"http://127.0.0.1:{port}/v1/models", timeout, p):
            raise RuntimeError("standalone did not become ready")
        result = profile_http(core, port, timeout, f"{cmd[0]} {_variant(cmd)}", native=True)
        return None if p.poll() is not None else result
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        print(f"[splice] skipping native candidate {cmd[0]}: {exc}", file=sys.stderr)
        return None
    finally:
        kids.stop_all()


def fastest_native(core, commands, timeout, failed=None):
    # Sequential probes: never co-reside competing models or charge one for the other's load.
    # No LS_Q4_SPLIT_VERIFY set here: the worker defaults split VERIFY on
    # whenever a drafter flag is attached (#94), and pre-setting the env
    # leaked it onto a plain winner when a non-dflash2 arm won the probe.
    best = None
    controls = {}
    for cmd in commands:
        spec = "--spec-type" in cmd
        if spec and cmd[0] not in controls:
            continue
        result = probe_native(core, cmd, timeout)
        if result is None:
            if failed is not None:
                failed.append(cmd)
            continue
        if not spec:
            controls[cmd[0]] = result
        elif not (admission.has_holdout(controls[cmd[0]]) and admission.has_holdout(result)):
            if failed is not None:
                failed.append(cmd)
            print(f"[splice] rejecting {_variant(cmd)}: token holdout unavailable", file=sys.stderr)
            continue
        elif not splice_wins(controls[cmd[0]], result):
            print(f"[splice] rejecting {_variant(cmd)}: no verified gain over plain", file=sys.stderr)
            continue
        if not best or result["us_per_token"] < best[0]["us_per_token"]:
            best = result, cmd
    return best


# A measured arm outside the direct server needs more than a timing tie.
DOOR_MIN_GAIN_PCT = 5


def splice_wins(native, candidate, *, min_gain_pct=0):
    if not admission.same_tokens(native, candidate):
        return False
    if candidate["us_per_token"] >= native["us_per_token"]:
        return False
    if candidate["us_per_token"] * 100 > native["us_per_token"] * (100 - min_gain_pct):
        return False
    if candidate["holdout_us"] >= native["holdout_us"]:
        return False

    def total(profile):
        return sum(s["elapsed_us"] for s in profile["samples"])

    return total(candidate) < total(native)


def managed_arm(args, r, plan, spec: str, path: str, k: int = 0):
    """(args, plan) for in-worker managed decode with one admitted drafter, or None."""
    if r.mode != "monolith" or r.engine not in (*LLAMA_TARGETS, "prismml") or not r.verify:
        return None
    arm = argparse.Namespace(**{**vars(args), "draft_spec": spec, "draft_model": path,
                                "spec_k": k or getattr(args, "spec_k", 0),
                                "metacontroller": "off", "mc_state": "", "router_state": "",
                                "component_profile": "", "meta_trace": "", "meta_max_k": None})
    arm_plan = json.loads(json.dumps(plan))
    arm_plan["stages"][0]["argv"] += managed_flags(arm)
    return arm, arm_plan


@dataclass
class Launch:
    """Everything one `serve` needs to measure an arm or start one."""
    core: str
    args: argparse.Namespace
    p: auto_router.ModelProfile
    r: auto_router.Route
    plan: dict
    door_cmd: list
    door_env: dict
    tok: tuple
    draft_candidates: list[tuple[str, str]]

    def managed(self, spec: str, path: str, k: int = 0):
        """(args, plan, door command) of one managed arm, or None."""
        arm = managed_arm(self.args, self.r, self.plan, spec, path, k)
        if not arm:
            return None
        arm_args, arm_plan = arm
        return arm_args, arm_plan, build_door_cmd(self.core, arm_plan, self.r, arm_args, self.tok[0],
                                                  self.p.params_total)

    def probe_managed(self, arm):
        arm_args, arm_plan, arm_cmd = arm
        port = probe_port()
        return run_plan(arm_args, self.p, self.r, arm_plan, listen_on(arm_cmd, port), self.door_env, *self.tok, port)

    def probe_door(self):
        port = probe_port()
        probe = listen_on(self.door_cmd, port)
        with tempfile.TemporaryDirectory() as tmp:
            # Admission traffic must not train the persisted production bandits.
            for flag, persisted in (("--mc-state", self.args.mc_state),
                                    ("--router-state", getattr(self.args, "router_state", ""))):
                if persisted:
                    state = Path(tmp, f"{flag[2:]}.json")
                    if Path(persisted).is_file():
                        shutil.copyfile(persisted, state)
                    probe[probe.index(flag) + 1] = str(state)
            return run_plan(self.args, self.p, self.r, self.plan, probe, self.door_env, *self.tok, port)

    def launch(self, decision):
        """Start the decided arm. A door or managed arm hands back to the native reference
        when it falls behind it."""
        args, choice, native = self.args, decision["choice"], decision.get("native")
        if choice == "native":
            return exec_native(decision["native_cmd"], args.port)
        pace = ["--native-us-per-token", str(native["us_per_token"])] if native else []
        if choice == "managed":
            managed = decision["managed"]
            arm_args, arm_plan, arm_cmd = self.managed(managed["spec"], managed["path"], managed.get("k", 0))
            rc = run_plan(arm_args, self.p, self.r, arm_plan, arm_cmd + pace, self.door_env, *self.tok)
        else:
            self.door_cmd += pace
            rc = run_plan(args, self.p, self.r, self.plan, self.door_cmd, self.door_env, *self.tok)
        return exec_native(decision["native_cmd"], args.port) if native and rc == NATIVE_HANDOFF else rc


def admit(launch, commands):
    """Measure every arm; the decision is the fastest one token-identical to native.

    `complete` is False when a probe or required holdout was unavailable.
    Serving can fall back safely, but that decision must not pin future starts.
    """
    failed = []
    winner = fastest_native(launch.core, commands, launch.args.ready_wait, failed)
    if not winner:
        # No native reference: the door serves unmeasured, and nothing is recorded.
        return {"choice": "door", "native": None, "complete": False}
    baseline, cmd = winner
    if not admission.has_holdout(baseline):
        failed.append(cmd)
    decided = {"native": baseline, "native_cmd": cmd}
    best_managed = None
    arms = [(spec, path, k) for spec, path in launch.draft_candidates
            for k in managed_depths(launch.args, spec, path)]
    for spec, path, k in arms:
        arm = launch.managed(spec, path, k)
        if arm is None:
            continue
        depth = f" k={k}" if k else ""
        measured = launch.probe_managed(arm)
        if not admission.has_holdout(measured):
            failed.append(f"managed {spec}{depth}")
            continue
        if splice_wins(baseline, measured, min_gain_pct=DOOR_MIN_GAIN_PCT):
            if not best_managed or measured["us_per_token"] < best_managed[0]["us_per_token"]:
                best_managed = (measured, spec, path, k)
        else:
            print(f"[splice] managed decode ({spec} {os.path.basename(path)}{depth}): "
                  f"requires token parity and at least {DOOR_MIN_GAIN_PCT}% lower p50 decode latency; not used",
                  file=sys.stderr)
    if best_managed:
        measured, spec, path, k = best_managed
        depth = f" k={k}" if k else ""
        print(f"[splice] managed decode (in-worker {spec} {os.path.basename(path)}{depth}): "
              f"{measured['us_per_token']} vs native {baseline['us_per_token']} us/token, "
              "token-identical", file=sys.stderr)
        return {**decided, "choice": "managed", "winner": measured, "complete": not failed,
                "managed": {"spec": spec, "path": path, **({"k": k} if k else {})}}
    measured = launch.probe_door()
    if not admission.has_holdout(measured):
        failed.append("the door")
    elif splice_wins(baseline, measured, min_gain_pct=DOOR_MIN_GAIN_PCT):
        return {**decided, "choice": "door", "winner": measured, "complete": not failed}
    else:
        print(f"[splice] keeping direct: the door needs token parity, a faster holdout, and at least "
              f"{DOOR_MIN_GAIN_PCT}% lower p50 decode latency", file=sys.stderr)
    return {**decided, "choice": "native", "winner": baseline, "complete": not failed}


def replay(launch, record, commands):
    """(decision, '') when the recorded arm still holds, measured now; else (None, why not).

    The recorded native reference and the recorded arm are measured, nothing
    else. Both must reproduce the recorded token IDs exactly. A door or managed
    arm must still clear the same margin over native as a new arm, and may not
    be slower than its record by more than the regression tolerance.
    """
    cmd, choice, recorded = record["native_cmd"], record["choice"], record["native"]
    if cmd not in commands:
        return None, "its native reference is no longer offered"
    native = probe_native(launch.core, cmd, launch.args.ready_wait)
    if not isinstance(native, dict):
        return None, "its native reference could not be measured"
    if not admission.same_tokens(recorded, native):
        return None, "its native reference no longer answers with the recorded tokens"
    if choice == "native":
        measured = native
    elif choice == "managed":
        spec, path, k = record["managed"]["spec"], record["managed"]["path"], record["managed"].get("k", 0)
        offered = (spec, path) in launch.draft_candidates and k in managed_depths(launch.args, spec, path)
        arm = launch.managed(spec, path, k) if offered else None
        if arm is None:
            return None, "its managed arm is no longer offered"
        measured = launch.probe_managed(arm)
    else:
        measured = launch.probe_door()
    if not isinstance(measured, dict):
        return None, "it could not be measured"
    if not admission.same_tokens(recorded, measured):
        return None, "it lost 100% token parity with the recorded native reference"
    if choice != "native" and not splice_wins(native, measured, min_gain_pct=DOOR_MIN_GAIN_PCT):
        return None, f"it no longer clears the {DOOR_MIN_GAIN_PCT}% decode margin and faster holdout over native"
    if admission.regressed(record, measured):
        return None, (f"it regressed: {measured['us_per_token']} us/token against "
                      f"{record['winner']['us_per_token']} recorded")
    return {"choice": choice, "native": native, "native_cmd": cmd, "winner": measured,
            "managed": record.get("managed")}, ""


def live_signature() -> str:
    """This machine's hardware signature, read now; '' when it cannot be read.

    Read on every start rather than from the cached host profile, so a GPU
    added or swapped without `splice tune` still discards the decisions
    measured before. The inventory probe is in the composer package, which
    this one may not import, so it runs `splice probe-host`: GPU and NPU
    inventory only, no bandwidth measurement.
    """
    try:
        result = subprocess.run(["splice", "probe-host"], capture_output=True, text=True, timeout=30)
        signature = json.loads(result.stdout).get("hardware_signature") if result.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError, ValueError, AttributeError):
        return ""
    return signature if isinstance(signature, str) else ""


def _keep(write, *args, **kwargs) -> bool:
    """A record that cannot be written costs the next start a full measurement, never this serve."""
    try:
        write(*args, **kwargs)
    except OSError as exc:
        print(f"[splice] Neural Conductor: decision not recorded ({exc})", file=sys.stderr)
        return False
    return True


def conduct(launch, commands, record_file, files):
    """The launch decision: replayed from this machine's record when it still holds,
    else measured across every arm and recorded."""
    args = launch.args
    signature = live_signature() if record_file else ""
    if record_file and not getattr(args, "retune", False):
        record, why = admission.load(record_file, signature=signature, files=files)
        if record:
            decision, why = replay(launch, record, commands)
            if decision:
                print(f"[splice] Neural Conductor: {decision['choice']} arm measured {record['measured_at']} "
                      f"still holds: {decision['winner']['us_per_token']} us/token against native "
                      f"{decision['native']['us_per_token']} now, token-identical to the recorded reference "
                      f"({len(record['native']['ids'])} IDs)", file=sys.stderr)
                return decision
            _keep(admission.retire, record_file, why)
            print(f"[splice] Neural Conductor: rolled back the recorded {record['choice']} arm ({why}); "
                  "measuring every arm again", file=sys.stderr)
        elif why != "no decision recorded":
            print(f"[splice] Neural Conductor: recorded decision not used ({why}); measuring every arm",
                  file=sys.stderr)
    decision = admit(launch, commands)
    if record_file and decision["complete"] and signature:
        state = admission.run_state(getattr(args, "host_profile", "") or str(persist_state.host_profile_path()))
        if _keep(admission.save, record_file, decision, signature=signature, state=state, files=files):
            print(f"[splice] Neural Conductor: recorded the {decision['choice']} arm for this machine "
                  f"({record_file})", file=sys.stderr)
    elif record_file and decision["native"]:
        print("[splice] Neural Conductor: not recorded: "
              + ("this machine's hardware could not be read" if not signature
                 else "an arm could not be fully measured, so every arm is measured again next start"),
              file=sys.stderr)
    return decision


def report_decision(decision, record_file) -> int:
    """`splice tune MODEL`: what was measured and kept, and nothing served."""
    native, winner = decision.get("native"), decision.get("winner")
    if not native:
        print("[splice] tune: no native reference could be measured, so no decision is recorded", file=sys.stderr)
        return 1
    print(f"  serves:       {decision['choice']} arm")
    if decision["choice"] == "managed":
        depth = f" k={decision['managed']['k']}" if decision["managed"].get("k") else ""
        print(f"  drafter:      {decision['managed']['spec']} {decision['managed']['path']}{depth}")
    print(f"  native:       {native['us_per_token']} us/token ({shlex.join(decision['native_cmd'])})")
    print(f"  chosen:       {winner['us_per_token']} us/token, "
          f"{native['us_per_token'] / winner['us_per_token']:.2f}x native, token-identical")
    print(f"  recorded in:  {record_file or 'nothing (persistence is off)'}")
    return 0


def listen_on(door_cmd, port):
    probe = door_cmd.copy()
    probe[probe.index("--listen") + 1] = f"127.0.0.1:{port}"
    return probe


def exec_native(cmd, port):
    argv = [*cmd, "--port", str(port)]
    print(f"[splice] direct: {shlex.join(argv)}", file=sys.stderr, flush=True)
    os.execvpe(argv[0], argv, os.environ | NATIVE_ENV)


def serve(args) -> int:
    core = find_splice_core()
    if not core:
        print(f"splice-core binary not found (SPLICE_CORE_BIN, PATH, or {REPO_SPLICE_CORE})", file=sys.stderr)
        return 2

    default_ready_wait = args.ready_wait is None
    if default_ready_wait:
        # Only synchronous populate waits inside the native loader. Detached
        # prewarm, willneed and off do not change the general launch budget.
        populate = os.environ.get("LS_PLE_PREWARM", "").strip().lower() in ("populate", "2")
        args.ready_wait = PLE_READY_FLOOR_S if populate else DEFAULT_READY_WAIT_S

    tune_only = getattr(args, "tune_only", False)
    if not args.dry_run:
        if not tune_only and not port_free(args.port):
            print(f"[splice] 127.0.0.1:{args.port} is already serving", file=sys.stderr)
            return 1

        def teardown(_sig, _frm):
            sys.exit(0)

        signal.signal(signal.SIGINT, teardown)
        signal.signal(signal.SIGTERM, teardown)

    try:
        p = auto_router.profile_model(args.model)
    except (ValueError, OSError, struct.error) as exc:
        print(f"[splice] invalid model: {exc}", file=sys.stderr)
        return 2
    zero_flag_ctx = args.n_ctx is None
    if zero_flag_ctx:
        args.n_ctx = auto_router.default_context(p)
    if getattr(args, "chonk_cache_mib", None) is not None and args.n_ctx < 259:
        print("[splice] --chonk-cache-mib requires --n-ctx >= 259", file=sys.stderr)
        return 2
    engines = auto_router.probe_engines()
    backend = getattr(args, "gguf_backend", "auto")
    if getattr(args, "require_sandrunes_abi", False):
        if backend != "sandrune" or not engines.get(backend, {}).get("sandrunes_abi"):
            print("[splice] SandRunes OECP needs --gguf-backend sandrune and ABI 1; "
                  "build ls-worker-sandrune against SandRunes main or set LS_SANDRUNE_BIN", file=sys.stderr)
            return 2
    if backend != "auto":
        if p.fmt != "gguf" or args.hot_experts or args.alt_target:
            print("[splice] --gguf-backend needs a GGUF and no --hot-experts/--alt-target", file=sys.stderr)
            return 2
        if not engines.get(backend, {}).get("spawnable"):
            print(f"[splice] --gguf-backend {backend} needs {adapters.SPECS[backend]['bin']} "
                  f"(set LS_{backend.upper()}_BIN)", file=sys.stderr)
            return 2
        engines = {backend: engines[backend]}
    parent = os.path.dirname(os.path.abspath(args.model))
    roots = [args.models_root] if args.models_root else []
    roots += [parent, os.path.dirname(parent)]
    if os.environ.get("LS_MODELS_ROOT"):
        roots.append(os.environ["LS_MODELS_ROOT"])
    managed = managed_flags(args)
    if managed and args.draft_model and not os.path.isfile(args.draft_model):
        print(f"[splice] --draft-model {args.draft_model}: no such file", file=sys.stderr)
        return 2
    if embedded_mtp_requested(args) and getattr(p, "nextn_layers", 0) <= 0:
        print("[splice] --draft-spec draft-mtp without --draft-model needs NextN metadata "
              "in the target GGUF (nextn_predict_layers > 0)", file=sys.stderr)
        return 2
    try:
        # An in-worker drafter replaces the second draft worker a discovered draft model would get.
        draft = "" if managed else auto_router.discover_draft(p, roots, args.draft)
    except (ValueError, OSError) as exc:
        print(f"[splice] {exc}", file=sys.stderr)
        return 2
    if args.hot_experts:
        ws = auto_router.expert_working_set(p)
        if p.is_looped and args.hot_experts < ws:
            print(f"[splice] --hot-experts {args.hot_experts} < looped working set "
                  f"{ws} (~{auto_router.LOOPED_UNIQUE_FACTOR}x{p.top_k} unique "
                  f"experts/layer/token over {p.loop_count} passes); clamping to {ws}",
                  file=sys.stderr)
            args.hot_experts = ws
        if (p.fmt != "gguf" or not 0 < args.hot_experts <= p.num_experts <= 4096
                or not 0 < p.n_layers <= 512 or p.n_layers * args.hot_experts > args.n_ctx
                or args.metacontroller not in ("on", "online") or args.alt_target):
            print("--hot-experts requires an active controller and one MoE GGUF; "
                  "slots per layer must fit the expert count and total slots must fit --n-ctx", file=sys.stderr)
            return 2
        engines = {"llamacpp-cpu": engines["llamacpp-cpu"]}
    try:
        r = auto_router.decide(p, engines, draft, args.budget_gb, args.spec_k)
    except ValueError as exc:
        print(f"[splice] {exc}", file=sys.stderr)
        return 2
    if not r.engine and p.profile_only:
        print(f"[splice] {p.profile_only}", file=sys.stderr)
        return 2
    if getattr(args, "chonk_cache_mib", None) is not None:
        if (r.mode != "monolith" or r.engine != "llamacpp" or p.fmt != "gguf"
                or p.arch != "nemochonk" or not p.is_moe or p.nextn_layers):
            print("[splice] --chonk-cache-mib needs a NemoChonk trunk on one GPU worker", file=sys.stderr)
            return 2
        try:
            head = auto_router.profile_gguf(args.draft_model)
        except (OSError, ValueError, struct.error, KeyError) as exc:
            print(f"[splice] invalid --draft-model: {exc}", file=sys.stderr)
            return 2
        if (head.arch != p.arch or head.nextn_layers != 1 or head.hidden != p.hidden or head.vocab != p.vocab
                or (head.tokenizer_fp and p.tokenizer_fp and head.tokenizer_fp != p.tokenizer_fp)):
            print("[splice] --chonk-cache-mib needs a matching NemoChonk MTP head", file=sys.stderr)
            return 2
    # With a draft model, the adaptive policy beat static K=3, the on policy and the online
    # bandit on a held-out mixed panel, every leg token-identical
    # (receipts/2026-12-16-5060ti-adaptive-k-mixed).
    if (getattr(args, "metacontroller_default", False) and r.mode == "specsplit"
            and not getattr(args, "tier2_shm", "") and not args.hot_experts
            and not resolve_meta_weights(args, p.params_total)):
        args.metacontroller = "adaptive"
    if (args.mc_state or args.component_profile or getattr(args, "router_state", "")) \
            and args.metacontroller not in ("online", "adaptive"):
        print("[splice] --mc-state, --component-profile and --router-state require --metacontroller "
              "online or adaptive", file=sys.stderr)
        return 2
    hosts, needs = (*LLAMA_TARGETS, "prismml", "strata-q4"), "llama.cpp worker (or strata-q4)"
    if getattr(args, "draft_spec", "") == "suffix":
        hosts, needs = SUFFIX_TARGETS, "MLX worker"
    if managed and r.engine and (r.mode != "monolith" or r.engine not in hosts):
        print(f"[splice] --draft-spec/--draft-model need the whole model on one {needs}; "
              f"this model routes {r.mode} on {r.engine}", file=sys.stderr)
        return 2
    if r.engine == "strata-q4":
        # Strata Q4Lite runs in-worker DFlash2 managed decode natively (default-ON on sm_86).
        args.metacontroller = "off"
        args.mc_state = ""
        args.router_state = ""
        args.component_profile = ""
    try:
        candidates = collect_draft_candidates(args, roots, p.arch or "")
    except ValueError as exc:
        print(f"[splice] {exc}", file=sys.stderr)
        return 2
    try:
        kv_worker_flags, kv_native_flags, kv_meta = (
            resolve_kv_cache(p, r, args, engines) if r.engine else ([], [], {"k": "f16", "v": "f16", "auto": False})
        )
    except ValueError as exc:
        print(f"[splice] {exc}", file=sys.stderr)
        return 2
    if kv_meta["auto"]:
        # So the conductor's admission record is keyed on the precision actually served.
        args.cache_type_k, args.cache_type_v = kv_meta["k"], kv_meta["v"]
    embedded_mtp = ((p.arch == "qwen4exp" and p.nextn_layers == 1)
                    or (p.arch == "nemochonk" and p.nextn_layers in (1, 2)))
    n_layers = getattr(p, "n_layers", 0)
    native_ngl = 0 if r.engine == "llamacpp-cpu" else max(99, (n_layers if isinstance(n_layers, int) else 0) + 1)
    # VRAM-aware offload: on a card that cannot hold weights + KV(n_ctx) +
    # drafter + ~2 GiB compute slack, a blind full offload dies in cudaMalloc
    # or SIGSEGVs mid-run (the 240K RTX 3090 retest). Probe once; when no
    # dedicated VRAM figure exists every budget call returns None and the
    # legacy values stand.
    vram_bytes = gpu_budget.probe_vram_bytes()
    draft_bytes = max(gpu_budget.file_size(r.draft_model),
                      gpu_budget.file_size(getattr(args, "draft_model", "")))
    recurrent = getattr(p, "is_recurrent", False)
    # The only native arm of a recurrent model loads no drafter, so it keeps the room one would take.
    native_draft_bytes = 0 if recurrent else max(
        [draft_bytes, *(gpu_budget.file_size(gguf) for _spec, gguf in candidates)])
    unified = gpu_budget.probe_unified_memory() if vram_bytes is None else None
    nano = getattr(p, "fmt", "") == "gguf" and p.arch in release_models.NANO
    # NextN in a Nano file is not itself a live drafter. Recurrent native
    # arms run plain (native_commands emits the plain reference alone and
    # skips the embedded-MTP speculation arm), so a recurrent file's
    # embedded NextN is no live drafter either; explicit in-worker drafting
    # is covered by managed.
    has_draft = managed or candidates or draft or (embedded_mtp and not nano and not recurrent)
    if zero_flag_ctx and (vram_bytes or unified) and not has_draft:
        args.n_ctx = _gguf_context(p, r, args, kv_meta, unified,
                                   split_vram=vram_bytes if recurrent else None)
    if nano:
        snapshot = gpu_budget.snapshot_bytes(p, args.n_ctx, kv_meta["k"], kv_meta["v"])
        live = p.size_bytes + draft_bytes + snapshot + gpu_budget.HEADROOM_BYTES
        # CPU offload cannot rescue an undersized shared pool, even at
        # the default floor or an explicitly requested context.
        avail = unified and re.search(r"^MemAvailable:\s+(\d+) kB$", unified, re.M)
        if avail and live > int(avail[1]) << 10:
            print(f"[splice] {p.arch}: weights and live state with headroom need "
                  f"{live / 2**30:.1f} GiB, exceeding available unified memory", file=sys.stderr)
            return 2
    if vram_bytes is not None and r.engine != "llamacpp-cpu":
        budgeted = gpu_budget.layers_for(
            p, n_ctx=args.n_ctx, kv_k=kv_meta["k"], kv_v=kv_meta["v"],
            draft_bytes=native_draft_bytes, vram_bytes=vram_bytes,
            ceiling=native_ngl)
        if budgeted is not None:
            native_ngl = budgeted
    # Do not replace a SandRunes worker with a stock server arm.
    commands = [] if r.engine == "sandrune" else native_commands(
                               args, draft, embedded_mtp=embedded_mtp,
                               candidates=candidates, kv_flags=kv_native_flags,
                               stock_gguf=(backend == "auto" and r.engine != "sandrune"
                                           and getattr(p, "file_type", -1) not in adapters.SPECIAL_GGUF_FILE_TYPES),
                               n_gpu_layers=native_ngl, recurrent=recurrent)
    # A short cold completion cannot certify recurrent state on the next
    # chat turn. Even a clear timing win (or a saved one) is not that proof.
    # Use the same plain reference on every default start, including when
    # free VRAM changes an IQ4_XS model's automatically selected context.
    # native_commands puts the operator's binary before PATH and emits
    # only plain commands for recurrent GGUFs. Explicit managed modes
    # suppress those commands; --retune explicitly requests the trial.
    fixed_native = None
    if (commands and recurrent and p.fmt == "gguf"
            and (auto_router.is_iq4_xs(p) or args.n_ctx >= gpu_budget.CONTEXT_240K)
            and not (args.draft or args.alt_target or tune_only or getattr(args, "retune", False))):
        fixed_native = commands[0]
    if fixed_native and not args.dry_run:
        print("[splice] recurrent chat: using plain llama-server; short startup probes "
              "cannot establish warm turn parity (not accelerated)", file=sys.stderr)
        try:
            return exec_native(fixed_native, args.port)
        except OSError as exc:
            print(f"[splice] cannot start plain llama-server: {exc}", file=sys.stderr)
            return 1
    if r.engine and not r.verify:
        # The door must never send drafts to a worker that cannot verify them.
        args.metacontroller = "off"
        print(f"[splice] {r.engine}: its worker answers no VERIFY, so the door decodes plain "
              "(mode=managed-plain): not accelerated", file=sys.stderr)
    if not r.engine:
        if tune_only:
            print("[splice] tune: " + "; ".join(r.reasons), file=sys.stderr)
            return 1
        if commands and not args.dry_run:
            winner = fastest_native(core, commands, args.ready_wait)
            if winner:
                return exec_native(winner[1], args.port)
        print("route failed: " + "; ".join(r.reasons), file=sys.stderr)
        return 1

    session = args.session or f"splice{os.getpid()}"
    if not _valid_session(session):
        print(f"[splice] --session {session!r} may only contain [A-Za-z0-9._-] (no separators, no traversal)",
              file=sys.stderr)
        return 2
    door_env = {}
    if args.alt_target:
        try:
            door_env = alternate_env(p, r, engines[args.alt_target]["spawnable"])
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            print(f"[splice] alternate admission failed: {exc}", file=sys.stderr)
            return 2
    if args.hot_experts and r.mode != "monolith":
        print("--hot-experts requires a full CPU worker", file=sys.stderr)
        return 2
    gpu_plan = None
    if vram_bytes is not None:
        gpu_plan = {"vram_bytes": vram_bytes, "kv_k": kv_meta["k"],
                    "kv_v": kv_meta["v"], "headroom": gpu_budget.HEADROOM_BYTES,
                    "draft_bytes": draft_bytes, "n_ctx": args.n_ctx}
    plan = auto_router.emit_plan(p, r, session, args.n_ctx, args.alt_target,
                                 gpu=gpu_plan)
    if kv_worker_flags:
        model_path = getattr(p, "path", None)
        for st in plan["stages"]:
            if st.get("engine") in (*LLAMA_TARGETS, "sandrune", "strata-q4") and st.get("model") == model_path:
                st["argv"] += kv_worker_flags
    if managed:
        plan["stages"][0]["argv"] += managed
    # Compact loads the expert pack *before* faulting any RAM/mmap PLE
    # sidecar. Both block the same ready file. Keep the cold-start floor
    # even if sidecar discovery/stat fails. This is not the request timeout.
    args.worker_ready_wait = args.ready_wait
    if default_ready_wait and r.engine == "strata-q4":
        cold_bytes = p.size_bytes + _strata_ple_bytes(plan["stages"][0])
        page_in_s = (cold_bytes + PLE_PAGE_IN_BPS - 1) // PLE_PAGE_IN_BPS
        args.worker_ready_wait = min(PLE_READY_CAP_S, max(PLE_READY_FLOOR_S, DEFAULT_READY_WAIT_S + page_in_s))
        print(f"[splice] strata-q4: allowing up to {args.worker_ready_wait:g}s for worker readiness "
              f"(cold pack + PLE: {cold_bytes / 2**30:.2f} GiB)", file=sys.stderr)
    if args.respawn_wait is None:
        args.respawn_wait = args.worker_ready_wait
    print(f"[splice] {p.arch or args.model}: "
          f"{'MoE' if p.is_moe else 'dense'} {p.params_total:.1f}B/"
          f"{p.params_active:.1f}B -> {r.mode} on {r.engine}"
          + (f" (draft {os.path.basename(r.draft_model)} k={r.spec_k})"
             if r.mode == "specsplit" else "")
          + (f" (managed decode, in-worker drafter: {' '.join(managed[1::2])})" if managed else ""),
          file=sys.stderr)

    # tokenizer daemon: llama.cpp-family route + .gguf model + ls-tokenizer
    # (vocab_only, keep-alive); llama-server is the legacy fallback.
    # --tokenizer-url / --no-tokenizer bypass entirely.
    tok_port = None
    tok_bin = None
    tok_kind = None
    tok_base = args.tokenizer_url.rstrip("/") if args.tokenizer_url else ""
    if (not args.no_tokenizer and not tok_base
            and r.engine in (*LLAMA_TARGETS, "sandrune", "prismml")
            and args.model.endswith(".gguf")):
        tok_bin, tok_kind = find_tokenizer()
        if tok_bin:
            tok_port = tokenizer_port(args.port)
        else:
            print("[splice] no ls-tokenizer or llama-server found; "
                  "prompt_token_ids only (build native/ls-tokenizer, set "
                  "LS_TOKENIZER_BIN, or pass --tokenizer-url)",
                  file=sys.stderr)
    elif (not args.no_tokenizer and not tok_base
            and r.engine == "strata-q4"):
        st_tok = find_strata_tokenizer(args.model)
        if st_tok:
            tok_bin, tok_kind = st_tok, "strata-tokenizer"
            tok_port = tokenizer_port(args.port)
            plan["stages"][0]["argv"] += ["--tokenizer", st_tok]
        else:
            print("[splice] no tokenizer.json found beside .strata pack; "
                  "prompt_token_ids only (set LS_STRATA_TOKENIZER or pass --tokenizer-url)",
                  file=sys.stderr)

    if args.hot_experts:
        plan["stages"][0]["argv"].append("--expert-heat")
    # Default-on per-box persistence: Neural Reflex bandit state and the
    # hardware component profile survive restarts under the state dir.
    # Explicit flags win; SPLICE_NO_PERSIST=1 / --no-persist-state opts out.
    persist = (args.metacontroller in ("online", "adaptive")
               and not getattr(args, "no_persist_state", False)
               and not persist_state.persist_disabled())
    if persist:
        if not args.mc_state:
            args.mc_state = str(persist_state.reflex_state_path(p, r, args, policy=args.metacontroller))
        if not args.component_profile:
            cached = persist_state.hardware_profile_path(p, args)
            if cached.is_file():
                args.component_profile = str(cached)
            elif not args.dry_run:
                print(f"[splice] no cached hardware profile; seed it with: "
                      f"splice-core profile --profile-out {cached}", file=sys.stderr)
        # The host profile is measured on first boot, unlike the component
        # profile above, which needs real engine timings and is only suggested.
        # An explicit flag wins; a failed probe leaves the host unprofiled.
        args.host_profile = _resolve_host_profile(
            args, dry_run=args.dry_run,
            report=lambda line: print(line, file=sys.stderr))
        if not getattr(args, "router_state", ""):
            args.router_state = str(
                persist_state.state_root()
                / f"router-{persist_state.fingerprint(p.arch, getattr(p, 'size_bytes', 0), r.engine, r.mode)}.json")

    if r.engine == "strata-q4" and not args.dry_run:
        # Zero-flag vision handoff: wire --strata-vision-url when a running
        # loopback server advertises this model id. Explicit flag wins.
        vision = resolve_strata_vision(args, args.port, tok_port)
        if vision:
            args.strata_vision_url = vision

    try:
        door_cmd = build_door_cmd(core, plan, r, args, tok_port, p.params_total)
        if args.hot_experts:
            door_cmd += ["--expert-heat", f"{p.n_layers}:{p.num_experts}:{args.hot_experts}"]
    except ValueError as exc:
        print(f"[splice] {exc}", file=sys.stderr)
        return 2
    if args.dry_run:
        out = {"session": session, "plan": plan,
               "worker_ready_wait": args.worker_ready_wait,
               "kv_cache": kv_meta,
               "native_candidates": commands,
               "fixed_native": fixed_native,
               "draft_candidates": [{"method": s, "path": g} for s, g in candidates],
               "door": door_cmd, "door_env": door_env,
               "tier2": tier2_argv(args) if getattr(args, "tier2_pkg", "") else None,
               "tokenizer": (tokenizer_argv(tok_kind, tok_bin, args.model,
                                            tok_port)
                               if tok_port else None)}
        if nano:
            out["memory"] = {"architecture": p.arch, "quant_name": p.quant_name, "quant_bits": p.quant_bits,
                             "weight_bytes": p.size_bytes, "live_bytes": live, "snapshot_bytes": snapshot,
                             "recurrent_bytes": p.recurrent_bytes}
        print(json.dumps(out, indent=2))
        return 0

    launch = Launch(core, args, p, r, plan, door_cmd, door_env, (tok_port, tok_bin, tok_kind), candidates)
    # The Neural Conductor keeps the measured launch decision per machine and
    # model, bound to this machine's hardware and to every binary the arms run,
    # so a restart replays it instead of re-measuring every arm.
    record_file, files = None, {}
    if commands and not getattr(args, "no_persist_state", False) and not persist_state.persist_disabled():
        record_file = persist_state.admission_path(p, r, args)
        stages = [st["argv"][0] for st in plan["stages"] if st.get("argv")]
        files = admission.identity([shutil.which(f) or f for f in (
            core, args.model, draft, getattr(args, "draft_model", ""),
            *(path for _, path in candidates), *stages, *(cmd[0] for cmd in commands))])
    try:
        decision = conduct(launch, commands, record_file, files)
        if tune_only:
            return report_decision(decision, record_file)
        return launch.launch(decision)
    except ValueError as exc:
        print(f"[splice] {exc}", file=sys.stderr)
        return 2


def run_plan(args, p, r, plan, door_cmd, door_env, tok_port, tok_bin, tok_kind, probe=0):
    session = plan["session"]
    if not _valid_session(session):
        print(f"[splice] session {session!r} may only contain [A-Za-z0-9._-] (no separators, no traversal)",
              file=sys.stderr)
        return 2
    base = os.environ.get("LSP1_SHM_DIR", "/tmp") if sys.platform == "darwin" else "/dev/shm"
    shm_dir = os.path.join(base, f"layersplice-{session}")
    worker_ready_wait = getattr(args, "worker_ready_wait", args.ready_wait)
    kids = Children(worker_ready_wait)
    if tok_port and not port_free(tok_port):
        print(f"[splice] tokenizer port {tok_port} already serving", file=sys.stderr)
        return 1

    if os.path.islink(shm_dir):
        os.unlink(shm_dir)  # a channel dir is never a symlink
    shutil.rmtree(shm_dir, ignore_errors=True)
    for st in plan["stages"]:
        if st.get("ready_file"):
            Path(st["ready_file"]).unlink(missing_ok=True)

    # Logs live in a private 0700 dir: predictable /tmp names let another
    # local user pre-create the file (hardlink clobber survives O_NOFOLLOW).
    log_dir = _run_log_dir(session)

    def log_path(name: str) -> str:
        return os.path.join(log_dir, f"{name}.log")

    try:
        # The door answers /v1/models immediately; text must work by then.
        if tok_port:
            tok = kids.spawn("tokenizer", tokenizer_argv(tok_kind, tok_bin, args.model, tok_port),
                             log=log_path("tokenizer"))
            if not http_ok(f"http://127.0.0.1:{tok_port}/health", args.ready_wait, tok):
                raise RuntimeError("tokenizer failed to become ready; use --no-tokenizer for token IDs")

        # The door creates the channel files, workers then attach.
        door = kids.spawn("door", door_cmd, door_env, supervise=False, log=log_path("door"))
        time.sleep(0.5)
        if door.poll() is not None:
            print(f"[splice] door failed to start; see {log_path('door')}",
                  file=sys.stderr)
            return 1

        # The door created the advisory page; the worker attaches to it and
        # publishes. Supervised like any stage; a crash respawns at the 5s cap.
        if getattr(args, "tier2_pkg", ""):
            kids.spawn("tier2", tier2_argv(args), tier2_env(), supervise=True,
                       log=log_path("tier2"))

        for i, st in enumerate(plan["stages"]):
            engine, model = st["engine"], st["model"]
            share = (sys.platform == "linux"
                     and engine in (*LLAMA_TARGETS, "sandrune", "prismml")
                     and model.endswith(".gguf"))
            # Only the door may respawn stage0: two readers would violate SPSC.
            kids.spawn(f"stage{i}", st["argv"], st.get("env"),
                       supervise=(i != 0), ready_file=st.get("ready_file", ""),
                       weights=model if share else "",
                       log=log_path(f"stage{i}"))

        deadline = time.monotonic() + worker_ready_wait
        for i in range(len(plan["stages"])):
            kids.wait_ready(f"stage{i}", deadline - time.monotonic())
        if probe:
            return profile_http(door_cmd[0], probe, args.ready_wait, r.mode)
        banner(args, p, r, session, tok_port, tok_kind)

        # Live adaptation. The door reads its host profile once at launch, so a
        # change of power mode (a laptop unplugged mid-serve) rewrites it and
        # asks the door to re-read it with USR1. No teardown and no dropped
        # request: the door swaps the profile in place under its own lock.
        # Only when a profile is in use; an unprofiled host has nothing to adapt.
        power_due = _PowerRefresh()
        power_profile = getattr(args, "host_profile", "") or ""
        while door.poll() is None:
            kids.respawn_dead()
            if power_profile and power_due() and _signal_power_change(power_profile):
                sigusr1 = getattr(signal, "SIGUSR1", None)
                if sigusr1 is not None:
                    print(f"[splice] power mode changed; door re-reading {power_profile}", file=sys.stderr)
                    with suppress(ProcessLookupError, OSError):
                        door.send_signal(sigusr1)
                else:
                    print(f"[splice] power mode changed; restart door to re-read {power_profile} (SIGUSR1 unavailable on Windows)", file=sys.stderr)
            with suppress(subprocess.TimeoutExpired):
                door.wait(timeout=1)
        print(f"[splice] door exited rc={door.returncode}", file=sys.stderr)
        return door.returncode or 0
    except (OSError, RuntimeError, subprocess.SubprocessError, ValueError) as exc:
        print(f"[splice] launch or worker recovery failed: {exc}", file=sys.stderr)
        return 1
    finally:
        kids.stop_all()
        shutil.rmtree(shm_dir, ignore_errors=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="splice-door")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sv = sub.add_parser("serve", help="zero-flag model serving")
    sv.add_argument("--model", required=True, help="HF model dir or .gguf")
    sv.add_argument("--port", type=_port, default=8080)
    sv.add_argument("--session", default="")
    sv.add_argument("--draft", default="")
    sv.add_argument("--models-root", default="")
    sv.add_argument("--budget-gb", type=float, default=0.0)
    sv.add_argument("--gguf-backend", choices=("auto", "llamacpp", "sandrune"), default="auto",
                    help="pin the GGUF worker (upstream llama.cpp or SandRunes); skip stock-server trials")
    sv.add_argument("--n-ctx", type=int)
    sv.add_argument("--spec-k", type=int, default=0, choices=range(13),
                    help="try this draft depth on dense models, including below the automatic threshold")
    sv.add_argument("--meta-max-k", type=int, choices=range(1, 13),
                    help="cap adaptive draft depth (one fewer than the target VERIFY width for one batch)")
    sv.add_argument("--metacontroller", default=None, choices=["off", "on", "shadow", "online", "adaptive"],
                    help="Neural Reflex host policy (default adaptive with a draft model, else on; off with "
                         "--draft-spec); adaptive learns the draft depth from measured acceptance and round "
                         "costs, and keeps them per box")
    sv.add_argument("--kv-int8", action="store_true",
                    help="enable INT8 (q8_0) KV cache on llama.cpp and strata-q4 workers")
    sv.add_argument("--kv", default="", choices=["", "fp16", "int8"],
                    help="KV cache precision (fp16 or int8; overrides IQ4_XS zero-flag default)")
    sv.add_argument("--cache-type-k", default="",
                    help="K cache quantization type for llama.cpp/strata-q4 (e.g. f16, q8_0)")
    sv.add_argument("--cache-type-v", default="",
                    help="V cache quantization type for llama.cpp/strata-q4 (e.g. f16, q8_0)")
    sv.add_argument("--draft-spec", default="",
                    help="managed decode: suffix on an MLX target (drafts from the request and earlier answers, "
                         "no draft model), else llama.cpp speculator types the target worker hosts in-process "
                         "(draft-mtp, draft-dflash2, draft-dspark, draft-simple, ngram-simple, ...)")
    sv.add_argument("--draft-model", default="", help="managed decode: draft GGUF for --draft-spec types that need one")
    sv.add_argument("--draft-corpus-tokens", type=int,
                    help="suffix: tokens of earlier answers to draft from (default 1M in 20 MiB, 0: this request only)")
    sv.add_argument("--draft-length", choices=["adaptive", "full"],
                    help="suffix: verify as much of a draft as pays on this host (default), or all of it")
    sv.add_argument("--chonk-cache-mib", type=int, help="NemoChonk GPU expert cache in MiB; implies draft-mtp, K=2")
    sv.add_argument("--splice-only", action="store_true",
                    help="require NeuralSplice-specific endpoints/response fields; skip native handoff")
    sv.add_argument("--component-profile", default="", help="F.1 JSON from splice-core profile")
    sv.add_argument("--host-profile", default="",
                    help="measured RAM/storage bandwidth + power mode for this box (default: probe once on first boot)")
    sv.add_argument("--hot-experts", type=int, default=0,
                    help="CPU MoE GGUF only: prefetch this many hot experts per layer (0 disables)")
    sv.add_argument("--mc-state", default="", help="load/checkpoint online or adaptive policy state")
    sv.add_argument("--router-state", default="",
                    help="load/checkpoint component-router bandit state")
    sv.add_argument("--no-persist-state", action="store_true",
                    help="disable default per-box state persistence "
                         "(SPLICE_NO_PERSIST=1 does the same)")
    sv.add_argument("--tier2-shm", default="", help="Neural Conductor advisory page (fresh path; forces door)")
    sv.add_argument("--tier2-pkg", default="",
                    help="compiled Neural Conductor package dir; supervises the advisory worker beside the door")
    sv.add_argument("--tier2-backend", default="auto", choices=["auto", "ane", "hailo-usb", "cpu"],
                    help="advisory worker backend: Apple ANE, Hailo-10H USB, or CPU reference")
    sv.add_argument("--require-sandrunes-abi", action="store_true", help=argparse.SUPPRESS)
    sv.add_argument("--alt-target", default="", choices=LLAMA_TARGETS,
                    help="spawn another full target for the same GGUF (not a draft)")
    sv.add_argument("--meta-weights", default="",
                    help="SPLM checkpoint for Neural Reflex")
    sv.add_argument("--meta-trace", default="",
                    help="write Neural Reflex trace episodes (JSONL) here")
    sv.add_argument("--timeout", type=float, default=300,
                    help="seconds a request may take; restarts while the worker reports progress on a long prompt")
    sv.add_argument("--respawn-wait", type=float,
                    help="max wait for a replacement worker's ready file (s); defaults to the initial worker's budget")
    sv.add_argument("--ready-wait", type=float, default=None,
                    help="max wait for worker ready files before declaring serving "
                    "(default 120 s, 300 s for PLE prewarm populate, or 300–1800 s "
                    "for strata-q4 scaled by pack and RAM/mmap PLE size)")
    sv.add_argument("--tokenizer-url", default="",
                    help="external tokenizer base URL (skip sidecar)")
    sv.add_argument("--no-tokenizer", action="store_true")
    sv.add_argument("--strata-vision-url", default="",
                    help="managed .strata only: loopback base URL for image chat handoff (no userinfo; not this door's port)")
    sv.add_argument("--draft-op", action="store_true",
                    help="door FLAG_DRAFT worker-internal K-token drafting "
                    "(ls-worker-llamacpp >=21:29 build) — one mailbox call "
                    "per round instead of K serial ingests")
    sv.add_argument("--dry-run", action="store_true",
                    help="print plan + commands, spawn nothing")
    sv.add_argument("--retune", action="store_true",
                    help="measure every arm again instead of replaying this machine's recorded decision")
    sv.add_argument("--tune-only", action="store_true", help=argparse.SUPPRESS)
    tn = sub.add_parser("tune", help="re-measure this machine's accelerators, RAM, storage and power mode "
                                     "and hand the profile to running doors")
    tn.add_argument("--host-profile", default="", help="profile to refresh (default: this box's persisted one)")
    tn.add_argument("--model", default="",
                    help="also measure every serving arm for this model and record the fastest lossless one")
    for parser in (sv, tn):
        parser.add_argument("--draft-candidate", action="append", nargs=2, metavar=("METHOD", "PATH"), default=[],
                            help="local drafter to probe (draft-dflash2, draft-dspark or draft-eagle3)")
    args = ap.parse_args(argv)
    if args.cmd == "serve":
        if args.chonk_cache_mib is not None:
            if not 0 < args.chonk_cache_mib <= sys.maxsize >> 20:
                ap.error("--chonk-cache-mib requires a positive cache size and --n-ctx >= 259")
            if args.n_ctx is not None and args.n_ctx < 259:
                ap.error("--chonk-cache-mib requires a positive cache size and --n-ctx >= 259")
            if not args.draft_model or args.draft_spec not in ("", "draft-mtp") or args.spec_k not in (0, 2):
                ap.error("--chonk-cache-mib requires --draft-model with draft-mtp and --spec-k 2")
            args.draft_spec = "draft-mtp"
            args.spec_k = 2
        managed = bool(managed_flags(args))
        if args.draft_spec == "suffix" and args.draft_model:
            ap.error("--draft-spec suffix drafts from text it has seen and takes no --draft-model")
        if args.draft_spec != "suffix" and (args.draft_length or args.draft_corpus_tokens is not None):
            ap.error("--draft-length and --draft-corpus-tokens need --draft-spec suffix")
        if managed:
            # splice-core refuses --managed-decode beside these; say so before
            # anything loads. Managed decode already adapts K itself every
            # round (driver.zig runManagedPipeline: reflex.pick(ceiling) before
            # each round, reflex.observe(stats) after; LS_MANAGED_REFLEX=0 pins
            # the ceiling), so a second controller would only desync - the
            # refusal is the one-controller contract, not a gap.
            replaced = [flag for flag, given in (
                ("--metacontroller " + str(args.metacontroller),
                 args.metacontroller not in (None, "off")),
                ("--draft", args.draft), ("--meta-weights", args.meta_weights), ("--alt-target", args.alt_target),
                ("--hot-experts", args.hot_experts), ("--tier2-shm", args.tier2_shm), ("--tier2-pkg", args.tier2_pkg),
                ("--component-profile", args.component_profile),
                ("--router-state", args.router_state)) if given]
            if replaced:
                ap.error(f"--draft-spec/--draft-model start managed decode, which replaces "
                         f"{', '.join(replaced)} (managed decode adapts K itself via ManagedReflex)")
        # serve() picks the adaptive policy for a draft-model route unless a controller was named.
        args.metacontroller_default = args.metacontroller is None
        args.metacontroller = args.metacontroller or ("off" if managed else "on")
        if args.tier2_shm:
            if args.metacontroller not in ("on", "online"):
                ap.error("--tier2-shm requires --metacontroller on or online")
            if any(Path(args.tier2_shm).resolve() == Path(p).resolve()
                   for p in (args.mc_state, args.meta_trace) if p):
                ap.error("--tier2-shm must be distinct from state and trace paths")
        if bad := check_tier2_args(args):
            ap.error(bad)
        # Without a named controller, serve() checks this once it knows the route's default.
        if (args.mc_state or args.component_profile or args.router_state) \
                and not args.metacontroller_default and args.metacontroller not in ("online", "adaptive"):
            ap.error("--mc-state, --component-profile and --router-state require --metacontroller online or adaptive")
        if args.alt_target and args.metacontroller == "off":
            ap.error("--alt-target requires a metacontroller")
        return serve(args)
    if args.cmd == "tune":
        return tune(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
