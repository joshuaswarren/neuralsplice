#!/usr/bin/env python3
"""ABBA of the engine door's upstream connection reuse against a fake engine.

Stands up a keep-alive HTTP/1.1 engine that counts accepted TCP connections,
then fires N sequential and N/4 parallel-8-worker /v1/chat/completions through
each door binary (--baseline / --candidate) in A, B, B, A order. Arm A runs the
baseline door (one TCP open/close per relayed request), arm B the candidate
(pooled keep-alive); each arm's two legs pool their latency samples.

  conn_reduction = 1 - upstream_conns_B / upstream_conns_A
  wall saved     = per-request wall median, A vs B

The --stale-engine check makes the fake engine drop every accepted connection
after one request while still advertising keep-alive, then fires more requests.
The candidate recovers when the close lands before it writes. A close that races
the write stays a 502: the POST may have been delivered, so it is not replayed.
Expect a small nonzero failure count for B on this arm only.
"""
import argparse
import http.server
import json
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

REPLY = {"choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                      "finish_reason": "stop"}],
         "usage": {"completion_tokens": 1}}

SSE = ("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n"
       "data: [DONE]\n\n").encode()


class Engine(http.server.ThreadingHTTPServer):
    daemon_threads = True
    accepts = 0
    lock = threading.Lock()

    def get_request(self):
        with Engine.lock:
            Engine.accepts += 1
        return super().get_request()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    close_after_reply = False  # lying keep-alive: drop the socket anyway

    def log_message(self, *a):
        pass

    def _reply(self, body, ctype="application/json"):
        self.send_response(200)
        self.send_header("content-type", ctype)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        if Handler.close_after_reply:
            self.close_connection = True

    def do_POST(self):
        n = int(self.headers.get("content-length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        if body.get("stream"):
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.send_header("content-length", str(len(SSE)))
            self.end_headers()
            self.wfile.write(SSE)
            if Handler.close_after_reply:
                self.close_connection = True
        else:
            self._reply(json.dumps(REPLY).encode())

    def do_GET(self):
        self._reply(b"{\"ok\":true}")


def wait_port(port, proc, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            if proc.poll() is not None:
                raise RuntimeError(f"door exited {proc.returncode}")
            time.sleep(0.05)
    raise TimeoutError("door never listened")


def fire(door_port, n, stream=False, workers=1):
    body = json.dumps({"model": "fake-35b", "messages": [{"role": "user",
                      "content": "say ok"}], "stream": stream}).encode()
    lat = []
    fails = []

    def one(i):
        t0 = time.perf_counter_ns()
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{door_port}/v1/chat/completions",
                data=body, headers={"content-type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                r.read()
                if r.status != 200:
                    fails.append(r.status)
        except Exception as e:
            fails.append(repr(e))
        lat.append((time.perf_counter_ns() - t0) / 1e3)

    if workers == 1:
        for i in range(n):
            one(i)
    else:
        lanes = [iter(range(i, n, workers)) for i in range(workers)]

        def lane(it):
            for i in it:
                one(i)
        threads = [threading.Thread(target=lane, args=(it,)) for it in lanes]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    return {"lat": lat, "fails": fails}


def p50(lats):
    lat = sorted(lats)
    return lat[len(lat) // 2]


def run_arm(door_bin, route_path, door_port, n, stream, stale):
    Handler.close_after_reply = stale
    Engine.accepts = 0
    proc = subprocess.Popen([door_bin, route_path, "127.0.0.1", str(door_port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_port(door_port, proc)
        seq = fire(door_port, n, stream=stream)
        par = fire(door_port, n // 4, stream=stream, workers=8)
        time.sleep(0.2)
        return {"up_conns": Engine.accepts, "seq": seq, "par": par}
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--requests", type=int, default=200)
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--stale-engine", action="store_true")
    args = ap.parse_args()

    engine = Engine(("127.0.0.1", 0), Handler)
    threading.Thread(target=engine.serve_forever, daemon=True).start()
    eng_port = engine.server_address[1]

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"engines": {"m5v": {"url": f"http://127.0.0.1:{eng_port}",
                                      "model": "fake-35b"}}}, f)
        route_path = f.name

    legs = {}
    try:
        for leg, (name, binary) in enumerate(
                (("A", args.baseline), ("B", args.candidate),
                 ("B", args.candidate), ("A", args.baseline))):
            legs.setdefault(name, []).append(
                run_arm(binary, route_path, 18099 + leg, args.requests,
                        args.stream, args.stale_engine))
        def merge(name):
            return {
                "up_conns": sum(r["up_conns"] for r in legs[name]) // 2,
                "seq": {"lat": [x for r in legs[name] for x in r["seq"]["lat"]],
                        "fails": [x for r in legs[name] for x in r["seq"]["fails"]]},
                "par": {"lat": [x for r in legs[name] for x in r["par"]["lat"]],
                        "fails": [x for r in legs[name] for x in r["par"]["fails"]]},
            }
        a, b = merge("A"), merge("B")
        a_seq, b_seq = p50(a["seq"]["lat"]), p50(b["seq"]["lat"])
        a_par, b_par = p50(a["par"]["lat"]), p50(b["par"]["lat"])
        print(f"requests={args.requests}x2 ABBA stream={args.stream} "
              f"stale_engine={args.stale_engine}")
        print(f"  upstream TCP connections: A={a['up_conns']} B={b['up_conns']} "
              f"({100 * (1 - b['up_conns'] / max(a['up_conns'], 1)):.1f}% fewer)")
        print(f"  sequential p50 wall:    A={a_seq:.0f}us "
              f"B={b_seq:.0f}us ({100 * (1 - b_seq / a_seq):.1f}% less)")
        print(f"  parallel-8 p50 wall:    A={a_par:.0f}us "
              f"B={b_par:.0f}us ({100 * (1 - b_par / a_par):.1f}% less)")
        print(f"  failures: A={len(a['seq']['fails']) + len(a['par']['fails'])} "
              f"B={len(b['seq']['fails']) + len(b['par']['fails'])}")
        if a['seq']['fails'] or a['par']['fails']:
            print(f"    A sample: {a['seq']['fails'][:3] or a['par']['fails'][:3]}")
        if b['seq']['fails'] or b['par']['fails']:
            print(f"    B sample: {b['seq']['fails'][:3] or b['par']['fails'][:3]}")
    finally:
        engine.shutdown()
        Path(route_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
