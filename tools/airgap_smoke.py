"""Air-gapped smoke: run NeuralSplice with no network and count every outbound attempt.

The smoke fails if anything it starts tries to leave the machine, even when
the caller swallows the connection error and carries on.

How the counter works (Linux, no root): the run gets its own user, network and
mount namespace. The only interface is `lo`, and a default route sends every
address to it, so an outbound connection becomes a real packet that goes
nowhere. A packet socket on `lo` records each one whose destination is not
loopback. The kernel does the counting, so Python, the native Zig door and any
grandchild are all covered, over IPv4, IPv6 and DNS. Before the smoke starts,
the counter must catch three planted attempts; a blind counter is an error.

Not counted: connect() on a UDP socket that never sends (no packet exists), and
unix sockets to daemons on the host.

Steps, against a stub engine on loopback:
  init         `splice init --model` reads drafter cards from a local Hub cache
  router door  `splice serve` on a stateful route answers a completion
  native door  `splice up` benches the stub, streams a chat, passes `doctor`

The steps run with HF_HUB_OFFLINE=1, the documented offline setting. The native
door is skipped when it is not built; --require-native-door makes that a failure.

Exit status:
  0  every step passed and nothing tried to leave
  1  a step failed
  2  outbound attempts could not be counted here, so nothing is proven
  3  at least one outbound attempt

usage:
  python tools/airgap_smoke.py [--require-native-door] [--json report.json]
  python tools/airgap_smoke.py -- CMD ...     count outbound attempts of CMD
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import http.client
import http.server
import ipaddress
import json
import os
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parents[1]
OK, STEP_FAILED, CANNOT_COUNT, OUTBOUND = 0, 1, 2, 3

UNSHARE = ("unshare", "--user", "--map-root-user", "--net", "--mount")
# TEST-NET-1 and the IPv6 documentation prefix: never real hosts.
DNS_SERVER = "192.0.2.53"
SELF_CHECK_V4, SELF_CHECK_V6 = "192.0.2.1", "2001:db8::1"
SELF_CHECK_NAME = "airgap-self-check.example"
# Host daemons that would resolve names for us over a unix socket, out of sight.
RESOLVER_SOCKET_DIRS = ("/run/nscd", "/var/run/nscd", "/run/systemd/resolve")

ETH_P_ALL, ETH_P_IP, ETH_P_IPV6 = 0x0003, 0x0800, 0x86DD
SOL_PACKET, PACKET_STATISTICS, PACKET_OUTGOING = 263, 6, 4
SO_ATTACH_FILTER = 26
SNAP_BYTES = 512


class CannotCount(RuntimeError):
    """The sandbox or the counter does not work on this host."""


class Attempt(NamedTuple):
    protocol: str
    address: str
    port: int | None
    source_port: int | None
    query: str = ""

    def __str__(self) -> str:
        if self.query:
            return f"{self.protocol} DNS lookup of {self.query}"
        host = f"[{self.address}]" if ":" in self.address else self.address
        return f"{self.protocol} {host}" + (f":{self.port}" if self.port is not None else "")


def _dns_name(payload: bytes) -> str:
    labels, at = [], 12
    while at < len(payload) and 0 < payload[at] < 64:
        labels.append(payload[at + 1:at + 1 + payload[at]].decode("ascii", "replace"))
        at += 1 + payload[at]
    return ".".join(labels)


def parse_attempt(ethertype: int, packet: bytes) -> Attempt | None:
    """The outbound attempt a packet opens, or None for loopback traffic and replies."""
    if ethertype == ETH_P_IP and len(packet) >= 20:
        if int.from_bytes(packet[6:8], "big") & 0x1FFF:
            return None  # a later fragment; the first one was counted
        number, target, body = packet[9], packet[16:20], packet[(packet[0] & 0x0F) * 4:]
    elif ethertype == ETH_P_IPV6 and len(packet) >= 40:
        number, target, body = packet[6], packet[24:40], packet[40:]
    else:
        return Attempt(f"ethertype-{ethertype:#06x}", "unknown", None, None)
    address = ipaddress.ip_address(target)
    if address.is_loopback:
        return None
    if number == socket.IPPROTO_TCP and len(body) >= 14:
        source, port = struct.unpack("!HH", body[:4])
        # SYN without ACK opens a connection. The rest answers one already counted.
        return Attempt("tcp", str(address), port, source) if body[13] & 0x12 == 0x02 else None
    if number == socket.IPPROTO_UDP and len(body) >= 8:
        source, port = struct.unpack("!HH", body[:4])
        return Attempt("udp", str(address), port, source, _dns_name(body[8:]) if port == 53 else "")
    if number in (socket.IPPROTO_ICMP, socket.IPPROTO_ICMPV6) and body:
        # Only an echo request starts anything; the kernel sends the errors itself.
        return Attempt("icmp", str(address), None, None) if body[0] in (8, 128) else None
    return Attempt(f"ip-protocol-{number}", str(address), None, None)


def _outbound_filter() -> bytes:
    """Classic BPF: keep sent packets whose destination is not loopback, so
    ordinary loopback traffic can never fill the socket and hide an attempt."""
    word, half, byte, equal, ret = 0x20, 0x28, 0x30, 0x15, 0x06
    ancillary = 0xFFFFF000
    program = (
        (half, 0, 0, ancillary + 4),       # 0  packet type
        (equal, 0, 14, PACKET_OUTGOING),   # 1  else drop
        (half, 0, 0, ancillary),           # 2  ethertype
        (equal, 0, 2, ETH_P_IP),           # 3
        (byte, 0, 0, 16),                  # 4  IPv4 destination, first octet
        (equal, 10, 9, 127),               # 5
        (equal, 0, 8, ETH_P_IPV6),         # 6  neither family: keep
        (word, 0, 0, 24),                  # 7  IPv6 destination against ::1
        (equal, 0, 6, 0),                  # 8
        (word, 0, 0, 28),                  # 9
        (equal, 0, 4, 0),                  # 10
        (word, 0, 0, 32),                  # 11
        (equal, 0, 2, 0),                  # 12
        (word, 0, 0, 36),                  # 13
        (equal, 1, 0, 1),                  # 14
        (ret, 0, 0, SNAP_BYTES),           # 15 keep
        (ret, 0, 0, 0),                    # 16 drop
    )
    return b"".join(struct.pack("=HBBI", *row) for row in program)


class OutboundCounter:
    """Counts attempts to leave this network namespace since the last drain()."""

    def __init__(self) -> None:
        code = ctypes.create_string_buffer(_outbound_filter())
        self._socket = socket.socket(socket.AF_PACKET, socket.SOCK_DGRAM, 0)
        self._socket.setsockopt(
            socket.SOL_SOCKET, SO_ATTACH_FILTER,
            struct.pack("@HP", len(code.raw) // 8, ctypes.addressof(code)))
        self._socket.setblocking(False)
        self._socket.bind(("lo", ETH_P_ALL))

    def drain(self) -> list[Attempt]:
        found: dict[Attempt, None] = {}  # retransmits of one attempt collapse
        while True:
            try:
                packet, source = self._socket.recvfrom(SNAP_BYTES)
            except BlockingIOError:
                break
            if attempt := parse_attempt(source[1], packet):
                found[attempt] = None
        _seen, dropped = struct.unpack("@II", self._socket.getsockopt(SOL_PACKET, PACKET_STATISTICS, 8))
        if dropped and not found:
            raise CannotCount(f"the counter lost {dropped} outbound packets")
        return list(found)


def _setup(*command: str) -> None:
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise CannotCount(f"`{' '.join(command)}` failed: {done.stderr.strip()}")


def isolate(scratch: Path) -> None:
    """Send every address to `lo` and every DNS lookup to an address we count."""
    _setup("ip", "link", "set", "lo", "up")
    _setup("ip", "route", "add", "local", "default", "dev", "lo")
    _setup("ip", "-6", "route", "add", "local", "default", "dev", "lo")
    # nsswitch and resolv.conf first: resolv.conf may live in a directory hidden below.
    for name, text in (
        ("nsswitch.conf", "passwd: files\ngroup: files\nhosts: files dns\n"),
        ("resolv.conf", f"nameserver {DNS_SERVER}\noptions timeout:1 attempts:1\n"),
    ):
        source, target = scratch / name, Path("/etc") / name
        source.write_text(text)
        if target.exists():
            _setup("mount", "--bind", str(source), str(target))
        elif name == "resolv.conf":
            raise CannotCount("/etc/resolv.conf is missing, so DNS lookups cannot be redirected")
    keep = Path("/etc/resolv.conf").resolve()
    for directory in dict.fromkeys(Path(d).resolve() for d in RESOLVER_SOCKET_DIRS):
        for entry in sorted(directory.iterdir()) if directory.is_dir() else ():
            if entry != keep and entry.is_socket():
                _setup("mount", "--bind", "/dev/null", str(entry))


def self_check(counter: OutboundCounter) -> None:
    """Plant one attempt of each kind; every one must be counted."""
    counter.drain()
    for host in (SELF_CHECK_V4, SELF_CHECK_V6):
        with contextlib.suppress(OSError):
            socket.create_connection((host, 443), timeout=2).close()
    with contextlib.suppress(OSError):
        socket.getaddrinfo(SELF_CHECK_NAME, 443)
    with contextlib.suppress(OSError):
        socket.create_connection(("127.0.0.1", 9), timeout=2).close()
    found = counter.drain()
    missed = [what for what, seen in (
        ("IPv4", any(a.address == SELF_CHECK_V4 for a in found)),
        ("IPv6", any(a.address == SELF_CHECK_V6 for a in found)),
        ("DNS", any(a.query == SELF_CHECK_NAME for a in found)),
    ) if not seen]
    if missed:
        raise CannotCount(f"the counter missed its own planted {', '.join(missed)} attempt")


# --- the smoke -------------------------------------------------------------

MODEL = "airgap-stub"
BASE, DRAFT = "airgap/base", "airgap/base-dspark"


class StubEngine(http.server.BaseHTTPRequestHandler):
    """A llama.cpp-shaped completion endpoint."""

    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        replies = {"/health": {"status": "ok"},
                   "/v1/models": {"object": "list", "data": [{"id": MODEL, "object": "model"}]}}
        if self.path in replies:
            self._reply(json.dumps(replies[self.path]).encode())
        else:
            self.send_error(404)

    def do_POST(self) -> None:
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path not in ("/v1/completions", "/v1/chat/completions"):
            self.send_error(404)
            return
        if request.get("stream"):
            chunks = [{"choices": [{"index": 0, "delta": {"content": "spliced"}}]},
                      {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
            events = [json.dumps(chunk) for chunk in chunks] + ["[DONE]"]
            self._reply("".join(f"data: {event}\n\n" for event in events).encode(), "text/event-stream")
            return
        size = int(request.get("max_tokens", 1))
        prompt = len(str(request.get("prompt", "")).split())
        time.sleep(prompt * 2e-5)  # the bench fits a rate, so longer prompts must cost more
        self._reply(json.dumps({
            "choices": [{"index": 0, "text": "spliced", "token_ids": list(range(size)), "finish_reason": "length",
                         "message": {"role": "assistant", "content": "spliced"}}],
            "usage": {"prompt_tokens": prompt, "completion_tokens": size},
            "timings": {"cache_n": 0, "prompt_n": prompt, "predicted_n": size, "predicted_ms": float(size)},
        }).encode())

    def _reply(self, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: object) -> None:
        pass


class StepFailed(Exception):
    pass


class StepSkipped(Exception):
    pass


def _http(port: int, method: str, path: str, body: Mapping[str, Any] | None = None, timeout: float = 30) -> str:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request(method, path, json.dumps(body) if body is not None else None,
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        text = response.read().decode("utf-8", "replace")
    finally:
        connection.close()
    if response.status != 200:
        raise StepFailed(f"{method} {path} answered {response.status}: {text[:300]}")
    return text


def _stop(process: subprocess.Popen[Any]) -> None:
    with contextlib.suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


class Smoke:
    def __init__(self, scratch: Path, engine_port: int) -> None:
        self.scratch, self.engine = scratch, f"http://127.0.0.1:{engine_port}"
        home = scratch / "home"
        home.mkdir()
        self.env = {
            **clean_env(), "HOME": str(home), "HF_HUB_CACHE": str(scratch / "hub"), "HF_HUB_OFFLINE": "1",
            "PYTHONPATH": os.pathsep.join((str(ROOT / "composer/src"), str(ROOT / "layer-splice"))),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        for name in ("XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_DATA_HOME", "HF_HOME"):
            self.env.pop(name, None)

    def splice(self, *args: str) -> subprocess.CompletedProcess[str]:
        try:
            return subprocess.run([sys.executable, "-m", "hccomposer.cli", *args], env=self.env, cwd=self.scratch,
                                  capture_output=True, text=True, timeout=120, check=False)
        except subprocess.TimeoutExpired as error:
            raise StepFailed(f"`splice {args[0]}` did not finish in {error.timeout:.0f} s") from error

    @contextlib.contextmanager
    def door(self, *args: str) -> Iterator[int]:
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = free.getsockname()[1]
        log = self.scratch / f"{args[0]}.log"
        with log.open("w") as output:
            process = subprocess.Popen(
                [sys.executable, "-m", "hccomposer.cli", *args, "--port", str(port)], env=self.env,
                cwd=self.scratch, stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 60
            while True:
                with contextlib.suppress(OSError):
                    socket.create_connection(("127.0.0.1", port), timeout=1).close()
                    break
                if process.poll() is not None or time.monotonic() > deadline:
                    raise StepFailed(f"`splice {args[0]}` never opened its port")
                time.sleep(0.1)
            yield port
        except (StepFailed, OSError, ValueError, http.client.HTTPException) as error:
            raise StepFailed(f"{error}\n{log.read_text(errors='replace')[-2000:]}") from error
        finally:
            _stop(process)

    def init(self) -> None:
        hub = self.scratch / "hub"
        card = hub / f"models--{DRAFT.replace('/', '--')}" / "snapshots/pin/README.md"
        card.parent.mkdir(parents=True)
        card.write_text(f"---\nbase_model_relation: drafter\nbase_model: {BASE}\ntags: [dspark]\n---\n")
        cardless = hub / "models--airgap--cardless-GGUF" / "snapshots" / ("a" * 40) / "model.gguf"
        cardless.parent.mkdir(parents=True)
        cardless.touch()
        self._init_finds(BASE, [DRAFT])
        # Online, both of these ask the Hub: nothing is cached for the first,
        # and the second has no card to name its base model.
        self._init_finds("airgap/uncached", [])
        self._init_finds(str(cardless), [])

    def _init_finds(self, model: str, expected: list[str]) -> None:
        done = self.splice("init", "--model", model, "--json")
        try:
            drafters = [row["repo"] for row in json.loads(done.stdout)["drafters"]]
        except (ValueError, KeyError, TypeError) as error:
            raise StepFailed(f"`splice init` printed no plan (exit {done.returncode}): {done.stderr[-2000:]}") from error
        # Exit 1 only means this host has no engine installed.
        if done.returncode not in (0, 1) or drafters != expected:
            raise StepFailed(f"`splice init --model {model}` exit {done.returncode}, "
                             f"drafters {drafters}, expected {expected}")

    def router_door(self) -> None:
        (self.scratch / "plan.json").write_text(json.dumps({
            "model": {"n_layers": 4, "n_heads": 4, "n_kv_heads": 4, "head_dim": 32, "kv_bytes_per_elem": 2},
            "engines": {"only": {"prefill_s": [0.01, 0.0, 0], "decode_s": [0.01, 0]}},
            "links": {}, "modes": [{"type": "single", "engine": "only"}],
        }))
        route = self.scratch / "route.json"
        route.write_text(json.dumps({
            "plan": "plan.json", "ledger": "ledger", "stateful": True,
            "engines": {"only": {"url": self.engine, "model": MODEL, "slot_dir": str(self.scratch / "slots")}},
        }))
        with self.door("serve", str(route)) as port:
            reply = json.loads(_http(port, "POST", "/v1/completions",
                                     {"model": "composer", "prompt": "hello world", "max_tokens": 5}))
            if len(reply["choices"][0].get("token_ids") or reply.get("token_ids") or ()) != 5:
                raise StepFailed(f"the router door did not return 5 tokens: {reply}")

    def native_door(self) -> None:
        built = ROOT / "layer-splice/native/splice-core/zig-out/bin/splice-engine-door"
        if not (shutil.which("splice-engine-door") or built.is_file()):
            raise StepSkipped("splice-engine-door is not built")
        with self.door("up", "--endpoints", f"{self.engine}@llamacpp", "--state", str(self.scratch / "topology.json"),
                       "--out", str(self.scratch / "service")) as port:
            stream = _http(port, "POST", "/v1/chat/completions", {
                "model": MODEL, "stream": True, "max_tokens": 4, "messages": [{"role": "user", "content": "hi"}]})
            if "spliced" not in stream or not stream.rstrip().endswith("data: [DONE]"):
                raise StepFailed(f"the chat stream was cut or changed: {stream[-500:]!r}")
            doctor = self.splice("doctor", "--url", f"http://127.0.0.1:{port}")
            if doctor.returncode != 0:
                raise StepFailed(f"`splice doctor` exit {doctor.returncode}: {doctor.stdout}{doctor.stderr}")


# --- running it ------------------------------------------------------------

def clean_env() -> dict[str, str]:
    """A loopback proxy would carry traffic out under a loopback address."""
    return {k: v for k, v in os.environ.items()
            if k.lower() not in ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy")}


def run_command(command: Sequence[str]) -> None:
    try:
        process = subprocess.Popen(command, env=clean_env(), start_new_session=True)
    except OSError as error:
        raise StepFailed(str(error)) from error
    try:
        code = process.wait()
    finally:
        _stop(process)  # and anything it left behind
    if code != 0:
        raise StepFailed(f"exit {code}")


def run_steps(counter: OutboundCounter, steps: Sequence[tuple[str, Callable[[], None]]],
              required: frozenset[str] = frozenset()) -> tuple[int, dict[str, Any]]:
    rows = []
    for name, step in steps:
        verdict, detail = "PASS", ""
        try:
            step()
        except StepSkipped as why:
            verdict, detail = ("FAIL" if name in required else "SKIP"), str(why)
        except (StepFailed, OSError, ValueError, LookupError, TypeError) as why:
            verdict, detail = "FAIL", f"{why}" or type(why).__name__
        attempts = counter.drain()
        if attempts:
            verdict = "FAIL"
        rows.append({"step": name, "verdict": verdict, "detail": detail, "outbound": [str(a) for a in attempts]})
        print(f"{verdict}  {name}: {len(attempts)} outbound" + (f"  {detail}" if detail else ""), flush=True)
        for attempt in attempts:
            print(f"      OUTBOUND {attempt}", flush=True)
    total = sum(len(row["outbound"]) for row in rows)
    failed = [row["step"] for row in rows if row["verdict"] == "FAIL"]
    if total:
        print(f"FAIL: {total} outbound network attempt(s)")
    if failed:
        print(f"FAIL: {', '.join(failed)}")
    if not total and not failed:
        print("OK: 0 outbound network attempts")
    code = OUTBOUND if total else STEP_FAILED if failed else OK
    return code, {"exit": code, "outbound_attempts": total, "steps": rows}


def _checkout(repo: Path) -> dict[str, Any]:
    """The checked-out commit and whether tracked files differ from it; None when git cannot say."""
    def git(*command: str) -> str | None:
        try:
            done = subprocess.run(["git", "-C", str(repo), *command],
                                  capture_output=True, text=True, timeout=60, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    changes = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": git("rev-parse", "HEAD") or None, "modified": None if changes is None else bool(changes)}


def inside(args: argparse.Namespace) -> int:
    with tempfile.TemporaryDirectory(prefix="airgap-smoke-") as directory:
        scratch = Path(directory)
        isolate(scratch)
        counter = OutboundCounter()
        self_check(counter)
        if args.command:
            env = clean_env()
            code, report = run_steps(counter, [("command", lambda: run_command(args.command))])
        else:
            engine = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StubEngine)
            threading.Thread(target=engine.serve_forever, daemon=True).start()
            smoke = Smoke(scratch, engine.server_port)
            env = smoke.env
            code, report = run_steps(
                counter,
                [("init", smoke.init), ("router door", smoke.router_door), ("native door", smoke.native_door)],
                frozenset({"native door"} if args.require_native_door else ()))
            engine.shutdown()
    report["hf_hub_offline"] = env.get("HF_HUB_OFFLINE")
    report.update(_checkout(ROOT))
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return code


def check_host() -> None:
    if sys.platform != "linux":
        raise CannotCount("network namespaces need Linux")
    for tool in ("unshare", "ip", "mount"):
        if not shutil.which(tool):
            raise CannotCount(f"`{tool}` is not installed")
    probe = subprocess.run([*UNSHARE, "true"], capture_output=True, text=True, check=False)
    if probe.returncode != 0:
        raise CannotCount(
            f"this host refuses unprivileged namespaces: {probe.stderr.strip()} "
            "(on Ubuntu 24.04: sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0)")


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="Air-gapped smoke: fail on any outbound network attempt.")
    parser.add_argument("--require-native-door", action="store_true", help="fail when splice-engine-door is not built")
    parser.add_argument("--json", type=Path, help="write the report here")
    parser.add_argument("--inside", action="store_true", help=argparse.SUPPRESS)
    parser.epilog = "Put `-- CMD ...` last to count the outbound attempts of CMD instead of running the smoke."
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    args.command = argv[split + 1:]
    if split < len(argv) and not args.command:
        parser.error("no command after --")
    try:
        if args.inside:
            return inside(args)
        check_host()
        inner = [*UNSHARE, sys.executable, str(Path(__file__).resolve()), "--inside", *argv]
        return subprocess.run(inner, check=False).returncode
    except CannotCount as why:
        print(f"ERROR: outbound attempts cannot be counted: {why}", file=sys.stderr)
        return CANNOT_COUNT


if __name__ == "__main__":
    sys.exit(main())
