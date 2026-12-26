"""Time a shared-prefix handoff before and after per-tensor digests, in ABBA order.

digest   the digest alone, in this process: `wire.prefix_digest` (one stream) against `prefix_digest.compute`.
fetch    whole requests over loopback TCP. Each version runs its own prefill node and decode node, all in
         processes of their own. The engine answers at once with a fixed llama.cpp state, so the time is
         everything in the handoff except the model's prefill.
mixed    each version's decode node against the other version's prefill node.

    PYTHONPATH=xkv-bridge python xkv-bridge/tools/bench_prefix_digest.py --base <checkout of the base commit>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

from xkv import node, rope, wire
from xkv.engines import ggml_state
from xkv.tensor import F16, Q8_0, EncodedTensor

LAYERS, HEADS, DIM = 36, 8, 128  # the KV shape of an 8B model
TAIL = 256
CONFIG = {"num_hidden_layers": LAYERS, "num_key_value_heads": HEADS, "head_dim": DIM, "rope_theta": 1e6}


def state(n: int, encoding: str = F16) -> bytes:
    """A llama.cpp sequence state of n tokens with random KV bytes."""
    rng = np.random.default_rng(7)

    def tensor() -> EncodedTensor:
        shape = (HEADS, n, DIM)
        if encoding == Q8_0:
            data = {"d": rng.random((HEADS, n, DIM // 32), np.float32).astype("<f2"),
                    "qs": rng.integers(-128, 128, (HEADS, n, DIM // 32, 32), np.int8)}
        else:
            data = {"x": rng.integers(0, 1 << 16, shape, "<u2").view("<f2")}
        return EncodedTensor(encoding, shape, rope.HF, 0, data)

    ks, vs = [tensor() for _ in range(LAYERS)], [tensor() for _ in range(LAYERS)]
    return ggml_state.emit(ggml_state.GgmlSeqState(0, np.arange(n, dtype=np.int32), False, 0, 0, ks, vs))


def prompt(prefix: int, turn: int) -> np.ndarray:
    return np.concatenate([np.arange(prefix), 1_000_000 + turn * TAIL + np.arange(TAIL)])


class Engine:
    model_id = "bench"

    def __init__(self, n: int):
        self.blob = state(n)

    def prefill(self, tokens):
        return {"next": 7, "prefill_ms": 0.0, "export_ms": 0.0}, self.blob


def serve(prefix: int) -> None:
    with tempfile.NamedTemporaryFile("w", suffix=".json") as config:
        json.dump(CONFIG, config)
        config.flush()
        engine, listener = Engine(prefix + TAIL), socket.create_server(("127.0.0.1", 0))
        print(listener.getsockname()[1], flush=True)
        node.serve_prefill(engine, config.name, listener)


def decode(prefix: int) -> None:
    """One request per line of stdin: {"port", "turn", "forget", "check"}."""
    cache: dict = {}
    for line in sys.stdin:
        ask = json.loads(line)
        if ask.get("forget"):
            cache.clear()
        t0 = perf_counter()
        seq, first = node.fetch(("127.0.0.1", ask["port"]), prompt(prefix, ask["turn"]), prefix_tokens=prefix,
                                prefix_cache=cache)
        out = {"ms": (perf_counter() - t0) * 1e3, "first_ms": (first - t0) * 1e3, "digest": seq.desc.prefix_hash,
               "digest_ms": seq.desc.extra["digest_ms"], "hit": seq.desc.extra["prefix_hit"]}
        if ask.get("check"):
            h = hashlib.sha256()
            for t in (*seq.k, *seq.v):
                h.update(np.ascontiguousarray(t.data["x"]))
            out["kv"] = h.hexdigest()
        del seq
        print(json.dumps(out), flush=True)


class Version:
    """The prefill node and the decode node of one checkout."""

    def __init__(self, tree: Path, prefix: int):
        env = {**os.environ, "PYTHONPATH": str(tree / "xkv-bridge")}

        def start(role):
            return subprocess.Popen([sys.executable, __file__, "--role", role, "--fetch-tokens", str(prefix)], env=env,
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

        self.nodes = start("serve"), start("decode")
        self.port = int(self.nodes[0].stdout.readline())

    def fetch(self, turn: int, port: int | None = None, **ask) -> dict:
        client = self.nodes[1]
        client.stdin.write(json.dumps({"port": port or self.port, "turn": turn, **ask}) + "\n")
        client.stdin.flush()
        return json.loads(client.stdout.readline())

    def stop(self) -> None:
        for p in self.nodes:
            p.kill()
            p.wait()


def abba(cycles: int, a, b) -> tuple[list, list]:
    runs: tuple[list, list] = ([], [])
    for _ in range(cycles):
        for arm in (0, 1, 1, 0):
            runs[arm].append((a, b)[arm]())
    return runs


def row(name: str, a: list[float], b: list[float]) -> dict:
    ma, mb = statistics.median(a), statistics.median(b)
    print(f"| {name} | {ma:.1f} ({min(a):.1f}-{max(a):.1f}) | {mb:.1f} ({min(b):.1f}-{max(b):.1f}) | {ma / mb:.2f}x |",
          flush=True)
    return {"case": name, "base_ms": a, "head_ms": b, "ratio": ma / mb}


def bench_digest(n: int, cycles: int) -> list[dict]:
    from xkv import prefix_digest  # the base version has none

    ids, rows = prompt(n, 0), []
    ask = prefix_digest.NOTHING_HELD.hex()
    for encoding in (F16, Q8_0):
        blob = state(n + TAIL, encoding)
        st = ggml_state.parse(blob, HEADS, DIM)
        fmt = wire.format_of(st.k[0])
        desc = wire.Descriptor("bench", LAYERS, HEADS, DIM, DIM, "split_half", 1e6, n + TAIL, 0, fmt, fmt,
                               tail_offset_tokens=n)
        sides = [("prefill node", st.k, st.v)]
        if encoding == F16:  # what the receiver holds: one contiguous array per tensor
            held = [[replace(t, data={"x": np.ascontiguousarray(t.data["x"])}) for t in ts] for ts in (st.k, st.v)]
            sides.append(("decode node", *held))
        size = 2 * LAYERS * wire.payload_bytes(fmt, HEADS, n, DIM) / 2**20
        for side, ks, vs in sides:
            def timed(like, ks=ks, vs=vs, desc=desc):
                t0 = perf_counter()
                digest = prefix_digest.compute(desc, ids, ks, vs, like=like)
                return (perf_counter() - t0) * 1e3, digest

            for form in ("", ask):  # touch every page once before the clock counts
                timed(form)
            a, b = abba(cycles, lambda t=timed: t(""), lambda t=timed: t(ask))
            if len({d for _, d in a}) != 1 or len({d for _, d in b}) != 1:
                raise SystemExit("a digest changed between runs")
            rows.append(row(f"digest, {encoding}, {side}, {size:.0f} MiB", [t for t, _ in a], [t for t, _ in b]))
    return rows


def bench_fetch(base_tree: Path, prefix: int, cycles: int) -> list[dict]:
    base, head = Version(base_tree, prefix), Version(Path(__file__).resolve().parents[2], prefix)
    try:
        turn = iter(range(1, 1 << 20))
        seen = [v.fetch(t, check=True) for t in (0, next(turn)) for v in (base, head)]
        if [s["hit"] for s in seen] != [False, False, True, True] or len({s["kv"] for s in seen}) != 1:
            raise SystemExit(f"the versions do not agree: {seen}")
        size = 2 * LAYERS * HEADS * DIM * 2 * prefix / 2**20
        rows = []
        for name, forget, count in (("prefix resident", False, cycles), ("prefix sent", True, max(1, cycles // 2))):
            a, b = abba(count, *(lambda v=v, f=forget: v.fetch(next(turn), forget=f) for v in (base, head)))
            if any(r["hit"] is forget for r in a + b):
                raise SystemExit(f"{name}: unexpected prefix hit or miss")
            for key, what in (("ms", "whole fetch"), ("first_ms", "until the first token"),
                              ("digest_ms", "of it, the prefill node's digest")):
                rows.append(row(f"{name}, {size:.0f} MiB: {what}", [r[key] for r in a], [r[key] for r in b]))
        for name, client, server in (("base decode, head prefill", base, head),
                                     ("head decode, base prefill", head, base)):
            got = [client.fetch(next(turn), server.port, forget=not i, check=True) for i in range(2)]
            if [g["hit"] for g in got] != [False, True] or {g["kv"] for g in got} != {seen[0]["kv"]}:
                raise SystemExit(f"{name}: {got}")
            print(f"\nmixed versions, {name}: a miss, then a hit, with the same KV bytes")
        return rows
    finally:
        base.stop()
        head.stop()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path)
    ap.add_argument("--role", choices=("serve", "decode"), help=argparse.SUPPRESS)
    ap.add_argument("--digest-tokens", type=int, default=4096)
    ap.add_argument("--fetch-tokens", type=int, default=2048)
    ap.add_argument("--cycles", type=int, default=6)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    if args.role:
        return (serve if args.role == "serve" else decode)(args.fetch_tokens)
    if args.base is None:
        ap.error("--base is required")
    cpu = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        cpu = next((x.split(":", 1)[1].strip() for x in lines if x.startswith("model name")), cpu)
    elif sys.platform == "darwin":
        name = ["sysctl", "-n", "machdep.cpu.brand_string"]
        cpu = subprocess.run(name, capture_output=True, text=True, check=True).stdout.strip()
    print(f"{cpu}, {os.cpu_count()} logical CPUs, Python {platform.python_version()}, {args.cycles} ABBA cycles\n")
    print("| median ms (range) | base | head | ratio |\n|---|---:|---:|---:|")
    rows = bench_digest(args.digest_tokens, args.cycles) + bench_fetch(args.base, args.fetch_tokens, args.cycles)
    if args.json:
        args.json.write_text(json.dumps({"cpu": cpu, "cpus": os.cpu_count(), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
