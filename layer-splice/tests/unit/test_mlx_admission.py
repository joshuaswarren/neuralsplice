"""Exercise the native engine door against a bounded loopback engine."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from queue import Empty, Queue
import socket
import subprocess
import threading
import time

import pytest

BINARY = Path(__file__).resolve().parents[2] / 'native/splice-core/zig-out/bin/splice-engine-door'
FIRST = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
DONE = b'data: [DONE]\n\n'
LONG = ' x' * 32768


@pytest.fixture
def serve(tmp_path):
    if not BINARY.is_file():
        pytest.skip('build splice-engine-door first')
    seen = Queue()
    gates = {str(i): threading.Event() for i in range(6)}
    lock = threading.Lock()
    active_long = 0

    class Engine(BaseHTTPRequestHandler):
        def do_POST(self):
            nonlocal active_long
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            name, prompt = body['messages'][0]['content'].split(':', 1)
            long = prompt == LONG
            hold_head = body.get('user') == 'hold-head'
            with lock:
                active_long += int(long)
                overloaded = active_long > 2
                seen.put(name)
            try:
                with suppress(ConnectionError):
                    if overloaded:
                        self.send_error(503, 'generation_failed')
                        return
                    if hold_head:
                        assert gates[name].wait(5)
                    else:
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/event-stream')
                        self.end_headers()
                        self.wfile.write(FIRST)
                        assert gates[name].wait(5)
            finally:
                with lock:
                    active_long -= int(long)
            with suppress(ConnectionError):
                if hold_head:
                    self.send_response(200)
                    self.end_headers()
                self.wfile.write(DONE)

        def log_message(self, *args):
            pass

    procs = []

    def release(name):
        gates[name].set()

    with ThreadingHTTPServer(('127.0.0.1', 0), Engine) as engine:
        worker = threading.Thread(target=engine.serve_forever, daemon=True)
        worker.start()

        def start(*args, admission=True):
            url = f'http://127.0.0.1:{engine.server_port}'
            route = tmp_path / 'route.json'
            discovered = {'url': url, 'model': 'chat', 'family': 'omarchy-mlx'}
            if not admission:
                discovered['mlx_lm_admission'] = False
            route.write_text(json.dumps({'engines': {
                'm5': discovered,
                'same-process': {'url': url + '/v1/', 'model': 'other', 'mlx_lm_admission': admission},
            }}))
            with socket.socket() as s:
                s.bind(('127.0.0.1', 0))
                port = s.getsockname()[1]
            proc = subprocess.Popen([BINARY, route, '127.0.0.1', str(port), *args],
                                    stdout=subprocess.DEVNULL)
            procs.append(proc)
            for _ in range(100):
                try:
                    with socket.create_connection(('127.0.0.1', port), timeout=1):
                        break
                except ConnectionRefusedError:
                    time.sleep(.02)
            else:
                pytest.fail('door did not start')

            def request(name, *, prompt=LONG, priority=None, hold_head=False, model='chat'):
                conn = HTTPConnection('127.0.0.1', port, timeout=6)
                try:
                    body = {'model': model, 'stream': True, 'messages': [
                        {'role': 'user', 'content': f'{name}:{prompt}'},
                    ]}
                    if hold_head:
                        body['user'] = 'hold-head'
                    headers = {'Content-Type': 'application/json'}
                    if priority is not None:
                        headers['X-Darkhorse-Priority'] = priority
                    conn.request('POST', '/v1/chat/completions', json.dumps(body), headers)
                    response = conn.getresponse()
                    return response.status, response.read()
                finally:
                    conn.close()

            return request

        try:
            yield start, seen, release
        finally:
            for gate in gates.values():
                gate.set()
            for proc in procs:
                proc.terminate()
                proc.wait(timeout=5)
            engine.shutdown()
            worker.join()


@pytest.mark.parametrize('admission', [
    pytest.param(False, id='A1'),
    pytest.param(True, id='B1'),
    pytest.param(True, id='B2'),
    pytest.param(False, id='A2'),
])
def test_four_long_chats_abba(serve, admission):
    """Each arm starts a fresh door and the same capacity-limited fake engine."""
    start, seen, release = serve
    request = start(admission=admission)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(request, str(i), model='chat' if i % 2 else 'other') for i in range(4)]
        try:
            if admission:
                first_wave = {seen.get(timeout=3) for _ in range(2)}
                with pytest.raises(Empty):
                    seen.get(timeout=.2)
                for name in first_wave:
                    release(name)
                second_wave = {seen.get(timeout=3) for _ in range(2)}
                assert first_wave | second_wave == {'0', '1', '2', '3'}
            else:
                assert {seen.get(timeout=3) for _ in range(4)} == {'0', '1', '2', '3'}
        finally:
            for i in range(4):
                release(str(i))
        results = [f.result(timeout=3) for f in futures]
        assert [body for status, body in results if status == 200] == [FIRST + DONE] * (4 if admission else 2)
        failures = [(status, body) for status, body in results if status != 200]
        assert len(failures) == (0 if admission else 2)
        assert all(status == 503 and b'generation_failed' in body for status, body in failures)


def test_interactive_reserves_a_slot_and_overtakes_queued_batch(serve):
    start, seen, release = serve
    request = start()
    with ThreadPoolExecutor(max_workers=6) as pool:
        try:
            batch = [pool.submit(request, str(i), priority='background', prompt='short') for i in range(4)]
            running = {seen.get(timeout=3) for _ in range(3)}
            queued = (set('0123') - running).pop()
            with pytest.raises(Empty):
                seen.get(timeout=.1)
            # An ordinary (unmarked) chat can use the reserved fourth slot.
            one = pool.submit(request, '4', prompt='short')
            assert seen.get(timeout=3) == '4'
            two = pool.submit(request, '5', priority='p0/interactive', prompt='short')
            release(running.pop())
            assert seen.get(timeout=3) == '5'
            release('4')
            release('5')
            assert seen.get(timeout=3) == queued
        finally:
            for i in range(6):
                release(str(i))
        assert [f.result(timeout=3) for f in [*batch, one, two]] == [(200, FIRST + DONE)] * 6


def test_head_timeout_does_not_release_live_upstream_permit(serve):
    start, seen, release = serve
    request = start('--head-timeout', '1')
    with ThreadPoolExecutor(max_workers=3) as pool:
        try:
            a = pool.submit(request, '0', hold_head=True)
            b = pool.submit(request, '1', hold_head=True)
            assert {seen.get(timeout=3), seen.get(timeout=3)} == {'0', '1'}
            assert [a.result(timeout=3)[0], b.result(timeout=3)[0]] == [502, 502]
            c = pool.submit(request, '2')
            with pytest.raises(Empty):
                seen.get(timeout=1.05)
            release('0')
            assert seen.get(timeout=3) == '2'
            release('2')
            assert c.result(timeout=3) == (200, FIRST + DONE)
        finally:
            for i in range(3):
                release(str(i))
