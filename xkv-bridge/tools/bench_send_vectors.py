"""Compare contiguous staging vs scatter/gather on identical KV bytes.

Report isolated staging, the production sender over an AF_UNIX stream, and a
TCP loopback handoff through the full XKV receiver (no model or native build).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import socket
import statistics
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from xkv import rope, transport, wire
from xkv.tensor import BF16, EncodedTensor

ORDER = "ABBA"


def fixture(n_layers: int):
    heads, tokens, dim = 8, 4096, 128
    fmt = wire.TensorFormat(BF16)
    desc = wire.Descriptor("bf16-bench", n_layers, heads, dim, dim, "split_half", 5e5, tokens, 0, fmt, fmt)
    rng = np.random.default_rng(4023)

    def plane():
        x = rng.integers(0, 65536, size=(heads, tokens, dim), dtype="<u2")
        return EncodedTensor(BF16, x.shape, rope.HF, 0, {"x": x})

    return desc, np.arange(tokens, dtype="<u4"), [(plane(), plane()) for _ in range(n_layers)]


def encode_frames(desc, tokens, layers, tpc):
    frames = []
    writer = wire.Writer(frames.append, desc)
    writer.tokens(tokens)
    for i, (k, v) in enumerate(layers):
        writer.layer(i, k, v, tpc)
    writer.end()
    return frames


def stage_once(module, frames):
    vectors = hasattr(module, "_send_vectors")
    packer = (module._StagedPacker([module.STAGE_BYTES], iov_max=module._iov_limit()) if vectors
              else module._StagedPacker([module.STAGE_BYTES]))
    size = batches = 0
    start = perf_counter_ns()
    for frame in frames:
        batch = packer.add(frame)
        if batch is not None:
            size += batch[1] if vectors else len(batch)
            batches += 1
    if (batch := packer.flush()) is not None:
        size += batch[1] if vectors else len(batch)
        batches += 1
    return {"ns": perf_counter_ns() - start, "bytes": size, "batches": batches}


def loopback_once(module, desc, tokens, layers, tpc, *, hash_bytes=False):
    drained = {}
    a, b = socket.socketpair()
    with a, b:
        a.settimeout(30)
        b.settimeout(30)

        def drain():
            buf = memoryview(bytearray(1 << 20))
            digest = hashlib.sha256() if hash_bytes else None
            count = 0
            try:
                while (n := b.recv_into(buf)):
                    count += n
                    if digest is not None:
                        digest.update(buf[:n])
                drained.update(bytes=count, sha256=None if digest is None else digest.hexdigest())
            except OSError as exc:
                drained["error"] = str(exc)

        thread = threading.Thread(target=drain, daemon=True)
        thread.start()
        start = perf_counter_ns()
        try:
            sent = module.send(a, desc, tokens, iter(layers), tpc)
            a.shutdown(socket.SHUT_WR)
        finally:
            thread.join(32)
        elapsed = perf_counter_ns() - start
    if thread.is_alive() or drained.get("bytes") != sent:
        raise RuntimeError(f"loopback failed to drain {sent} bytes: {drained}")
    return {"ns": elapsed, **drained}


def tcp_once(module, desc, tokens, layers, tpc):
    first, stats = [], {}

    def arrived(layer, *_):
        if layer == 0:
            first.append(perf_counter_ns())

    with socket.create_server(("127.0.0.1", 0)) as listener, socket.create_connection(listener.getsockname()) as a:
        b, _ = listener.accept()
        with b, ThreadPoolExecutor(1) as pool:
            for sock in (a, b):
                sock.settimeout(30)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            received = pool.submit(module.receive, b, arrived, stats=stats)
            start = perf_counter_ns()
            try:
                sent = module.send(a, desc, tokens, iter(layers), tpc)
            finally:
                a.shutdown(socket.SHUT_WR)
            received.result()
            end = perf_counter_ns()
    if stats["rx_bytes"] != sent:
        raise RuntimeError("TCP loopback sent and received different byte counts")
    return {"ns": end - start, "bytes": sent, "first_layer_ns": first[0] - start}


def load_baseline(path):
    spec = importlib.util.spec_from_file_location("xkv._baseline_transport", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def benchmark(baseline, data, tpc, blocks):
    desc, tokens, layers = data
    frames = encode_frames(*data, tpc)
    expected = hashlib.sha256()
    expected_bytes = 0
    for frame in frames:
        for part in frame:
            expected.update(part)
            expected_bytes += memoryview(part).nbytes
    modules = {"A": baseline, "B": transport}
    for module in modules.values():
        replay = loopback_once(module, desc, tokens, layers, tpc, hash_bytes=True)
        if replay["bytes"] != expected_bytes or replay["sha256"] != expected.hexdigest():
            raise RuntimeError("production sender disagrees with the canonical wire bytes")
    result = {"tokens_per_chunk": tpc, "bytes": expected_bytes, "frames": len(frames),
              "byte_parity_sha256": expected.hexdigest()}
    for metric in ("staging", "socketpair", "tcp"):
        legs = []
        for arm in ORDER * blocks:
            if metric == "staging":
                row = stage_once(modules[arm], frames)
            elif metric == "socketpair":
                row = loopback_once(modules[arm], desc, tokens, layers, tpc)
            else:
                row = tcp_once(modules[arm], desc, tokens, layers, tpc)
            if row["bytes"] != expected_bytes:
                raise RuntimeError(f"{metric} arm {arm} sent the wrong byte count")
            legs.append({"arm": arm, **row})
        result[metric] = summarize(legs, "ns")
        if metric == "tcp":
            result["tcp_first_layer"] = summarize(legs, "first_layer_ns")
    if any(row["batches"] != result["staging"]["legs"][0]["batches"] for row in result["staging"]["legs"]):
        raise RuntimeError("isolated staging arms used different batch counts")
    return result


def summarize(legs, field):
    med = {arm: statistics.median(row[field] for row in legs if row["arm"] == arm) / 1e6 for arm in ORDER[:2]}
    return {"median_ms": med, "A_over_B": med["A"] / med["B"], "legs": legs}


def format_timing(metric):
    a, b = (metric["median_ms"][arm] for arm in ("A", "B"))
    return f"{a:.2f} to {b:.2f} ms ({a / b:.2f}x)"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True, help="original transport.py")
    ap.add_argument("--baseline-sha", required=True)
    ap.add_argument("--head-sha", required=True)
    ap.add_argument("--json", type=Path, required=True)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--layers", type=int, default=8)
    args = ap.parse_args()
    if min(args.blocks, args.layers) < 1:
        ap.error("--blocks and --layers must be positive")
    baseline = load_baseline(args.baseline)
    data = fixture(args.layers)
    cases = [benchmark(baseline, data, tpc, args.blocks) for tpc in (16, 1024)]
    report = {"baseline": args.baseline_sha, "head": args.head_sha, "arm_order": ORDER * args.blocks,
              "layers": args.layers, "cases": cases}
    args.json.write_text(json.dumps(report, indent=2) + "\n")
    print("| tokens/chunk | wire parity | staging A → B | socketpair A → B | TCP first layer A → B | TCP total A → B |")
    print("|---:|---|---:|---:|---:|---:|")
    for case in cases:
        print(f"| {case['tokens_per_chunk']} | SHA-256 identical | "
              f"{format_timing(case['staging'])} | {format_timing(case['socketpair'])} | "
              f"{format_timing(case['tcp_first_layer'])} | {format_timing(case['tcp'])} |")


if __name__ == "__main__":
    main()
