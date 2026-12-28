#!/usr/bin/env python3
"""Python-only ABBA: bench_m5_python_abba.py BASE_CHECKOUT CANDIDATE_CHECKOUT.

Prefix and OECP cases sweep prompt lengths. SSE cases hold the generated output
fixed (independently of context) and compare batched vs one HTTP chunk per event.
Reports process CPU time to avoid counting unrelated scheduling delays.
No model, network service, or native build is needed.
"""

import argparse
import http.client
import io
import json
import os
import socket
import subprocess
import sys
from functools import partial
from pathlib import Path
from statistics import median
from time import process_time
from timeit import timeit

CONTEXTS = (32_768, 65_536, 131_072, 240_000)
IMPORT_PATHS = ("composer/src", "xkv-bridge", "oecp", "layer-splice", "spec-fabric/src")


def measure(cases, name, operation, calls):
    operation()  # warm code and input pages outside the timer
    cases[name] = timeit(operation, number=calls, timer=process_time) / calls


def prefix_cases(cases):
    import numpy as np
    from xkv.node import _lcp_tokens

    for size in CONTEXTS:
        ids = np.arange(size, dtype="<u4")
        for label, mismatch in (("warm", None), ("late", size - 17), ("miss", 1)):
            cached = ids.copy()
            if mismatch is not None:
                cached[mismatch] ^= np.uint32(0x80000000)
            snapshot = cached.tobytes()
            assert _lcp_tokens(snapshot, ids, size) == (size if mismatch is None else mismatch)
            measure(cases, f"prefix/{size}/{label}", partial(_lcp_tokens, snapshot, ids, size), 3000)


def frame_cases(cases):
    from oecp.uds_bin import UDS_MAX_PAYLOAD, UdsOpcode, recv_frame, send_frame

    sender, receiver = socket.socketpair()
    with sender, receiver:
        sender.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, UDS_MAX_PAYLOAD * 4)
        sender.settimeout(2)
        receiver.settimeout(2)
        for size in (4, *CONTEXTS):
            ids = memoryview(bytes(range(256)) * ((size * 4 + 255) // 256))[:size * 4]
            parts = [ids[i:i + UDS_MAX_PAYLOAD] for i in range(0, len(ids), UDS_MAX_PAYLOAD)]

            def roundtrip(parts=parts):
                return [receive_part(i, p) for i, p in enumerate(parts)]

            def receive_part(i, part):
                send_frame(sender, UdsOpcode.OP_PREFILL, i, payload=part)
                return recv_frame(receiver).payload

            assert roundtrip() == parts
            measure(cases, f"oecp/{size}", roundtrip, 400)


class ResponseBytes(io.BytesIO):
    def makefile(self, _mode):
        return io.BufferedReader(self)


def stream_cases(cases):
    from hccomposer.chat_stream import relay

    # Fixed generated output: small deltas, keepalives, and one large tool delta.
    events = [b'data: {"choices":[{"delta":{"content":"' + b"x" * 300 + b'"}}]}\n\n'] * 256
    events[128:128] = [b": keep-alive\r\n\r\n", b'data: {"tool_arguments":"' + b"x" * 16_384 + b'"}\n\n']
    events.append(b"data: [DONE]\n\n")
    plain = b"".join(events)
    headers = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
    chunked = b"".join(b"%x\r\n" % len(e) + e + b"\r\n" for e in events) + b"0\r\n\r\n"
    for label, raw in (("batched", headers + b"\r\n" + plain),
                       ("per-event-chunk", headers + b"Transfer-Encoding: chunked\r\n\r\n" + chunked)):
        def stream(raw=raw):
            response = http.client.HTTPResponse(ResponseBytes(raw))
            response.begin()
            return relay(response, "fixture")

        assert b"".join(stream()) == plain
        measure(cases, f"sse/{label}", lambda: sum(map(len, stream())), 140)


def sample(root):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(root / p) for p in IMPORT_PATHS)}
    return json.loads(subprocess.check_output(
        [sys.executable, str(Path(__file__).resolve()), "--sample"], cwd=root, env=env,
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkouts", type=Path, nargs="*")
    parser.add_argument("--quartets", type=int, default=5)
    parser.add_argument("--sample", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.sample:
        cases = {}
        prefix_cases(cases)
        frame_cases(cases)
        stream_cases(cases)
        print(json.dumps(cases))
        return
    if len(args.checkouts) != 2 or args.quartets < 1:
        parser.error("provide baseline and candidate checkout paths and at least one ABBA quartet")
    base, candidate = (p.resolve() for p in args.checkouts)
    arms = {"A": [], "B": []}
    for _ in range(args.quartets):
        for arm in "ABBA":
            arms[arm].append(sample(base if arm == "A" else candidate))
    print("case                           A (µs)      B (µs)      A/B")
    for name in arms["A"][0]:
        a, b = (median(row[name] for row in arms[key]) * 1e6 for key in "AB")
        print(f"{name:28s} {a:10.2f} {b:11.2f} {a/b:8.2f}x")


if __name__ == "__main__":
    main()
