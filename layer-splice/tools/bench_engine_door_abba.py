"""Measure two native doors against one loopback SSE stand-in (Linux only).

Pass baseline and candidate binaries built with the same Zig/optimize flags.
This measures proxy CPU and loopback first-delta latency, not model TTFT.
"""
import argparse
import json
import os
import socket
import statistics
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

FIRST = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
DONE = b'data: [DONE]\n\n'
CONCURRENCY = 4


class StandIn(BaseHTTPRequestHandler):
    def do_POST(self):
        self.rfile.read(int(self.headers['Content-Length']))
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Content-Length', str(len(FIRST + DONE)))
        self.end_headers()
        self.wfile.write(FIRST + DONE)

    def log_message(self, *args):
        pass


def start_door(stack, binary, route):
    with socket.socket() as reservation:
        reservation.bind(('127.0.0.1', 0))
        port = reservation.getsockname()[1]
    proc = stack.enter_context(subprocess.Popen(
        [binary.resolve(), route, '127.0.0.1', str(port)], stdout=subprocess.DEVNULL,
    ))
    stack.callback(proc.terminate)
    deadline = time.monotonic() + 10
    while proc.poll() is None and time.monotonic() < deadline:
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=1):
                return port, proc.pid
        except ConnectionRefusedError:
            time.sleep(.02)
    raise RuntimeError(f'door did not start: {binary}')


def cpu_ms(pid):
    # /proc/<pid>/stat reports user + system jiffies for the thread group.
    stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    return 1000 * (int(stat[11]) + int(stat[12])) / os.sysconf('SC_CLK_TCK')


def sample(port, anchor, prompt, gate):
    conn = HTTPConnection('127.0.0.1', port, timeout=10)
    body = json.dumps({'model': 'chat', 'stream': True, 'messages': [
        {'role': 'user', 'content': f'{anchor}: {prompt}'},
    ]}).encode()
    try:
        gate.wait(timeout=10)
        start = time.perf_counter_ns()
        conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        first_line = response.readline()
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if response.status != 200 or first_line + response.read() != FIRST + DONE:
            raise RuntimeError(f'{anchor}: unexpected relay response (HTTP {response.status})')
        return elapsed
    finally:
        conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    with ExitStack() as stack:
        engine = stack.enter_context(ThreadingHTTPServer(('127.0.0.1', 0), StandIn))
        threading.Thread(target=engine.serve_forever, daemon=True).start()
        stack.callback(engine.shutdown)
        root = Path(stack.enter_context(TemporaryDirectory()))
        route = root / 'route.json'
        route.write_text(json.dumps({'engines': {'loop': {
            'url': f'http://127.0.0.1:{engine.server_port}', 'model': 'chat',
        }}}))
        doors = {
            'A': start_door(stack, args.baseline, route),
            'B': start_door(stack, args.candidate, route),
        }
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=CONCURRENCY))
        for n in (4096, 32768):
            prompt = ' x' * n
            samples = {'A': [], 'B': []}
            cpu = {'A': 0., 'B': 0.}
            for block, arm in enumerate('ABBA' * 2):
                port, pid = doors[arm]
                measured = []
                for wave in range(74):  # two warmup waves, then 72 measured waves
                    if wave == 2:
                        start_cpu = cpu_ms(pid)
                    gate = threading.Barrier(CONCURRENCY)
                    requests = [pool.submit(sample, port, f'{block}/{wave}/{i}', prompt, gate)
                                for i in range(CONCURRENCY)]
                    elapsed = [request.result() for request in requests]
                    if wave >= 2:
                        measured.extend(elapsed)
                used_cpu = cpu_ms(pid) - start_cpu
                cpu[arm] += used_cpu
                samples[arm].extend(measured)
                print(f'n={n} block={block} {arm} n={len(measured)} '
                      f'median_ms={statistics.median(measured):.3f} door_cpu_ms={used_cpu:.0f}', flush=True)
            a, b = (statistics.median(samples[arm]) for arm in 'AB')
            print(f'n={n} A={a:.3f}ms B={b:.3f}ms ratio={a / b:.3f} '
                  f'per_arm={len(samples["A"])} cpu_ms={cpu}', flush=True)


if __name__ == '__main__':
    main()
