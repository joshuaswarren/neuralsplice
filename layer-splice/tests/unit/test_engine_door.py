"""Run after zig build in native/splice-core; exercise the installed HTTP binary."""
import http.client
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

BINARY = Path(__file__).resolve().parents[2] / 'native/splice-core/zig-out/bin/splice-engine-door'


@pytest.fixture(scope='module')
def door(tmp_path_factory):
    if not BINARY.exists():
        pytest.skip('build splice-engine-door first')
    received = threading.Event()
    priorities = []

    class Engine(BaseHTTPRequestHandler):
        def do_GET(self):  # the door's liveness probe: GET /v1/models
            self.send_response(200 if self.path == '/v1/models' else 404)
            self.send_header('Content-Length', '2')
            self.end_headers()
            self.wfile.write(b'{}')

        def do_POST(self):
            priorities.append(self.headers.get_all('X-Darkhorse-Priority'))
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            mode = body['prompt']
            if mode == 'auth':
                if self.headers.get_all('Authorization') != ['Bearer example']:
                    self.send_error(401)
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'data: accepted\n\n' if body['stream'] else b'{"ok":true}')
            elif mode == 'redirect':
                self.send_response(307)
                self.send_header('Location', '/followed')
                self.end_headers()
            elif mode == 'large':
                self.send_response(400 if body['stream'] else 200)
                self.send_header('Content-Length', str(9 << 20))
                self.end_headers()
                with suppress(ConnectionError):
                    self.wfile.write(b'x' * (9 << 20))
            elif mode == 'slow':
                # Long buffered prefill: the head arrives only after the
                # whole generation, legitimately past the old 2 s relay
                # deadline (Wiktor's RTX 3090 retest 502'd on exactly this).
                time.sleep(2.5)
                self.send_response(200)
                self.send_header('Content-Length', '13')
                self.end_headers()
                self.wfile.write(b'{"ok":"late"}')
            elif body['stream']:
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.end_headers()
                self.wfile.write(b'data: first\r\n\r\n')
                if received.wait(5):
                    self.wfile.write(b'data: second\n\n')
                self.wfile.write(b'data: [DONE]\n\ndata: [DONE]\n\n')
            else:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok":true}')

    class GuardedEngine(BaseHTTPRequestHandler):
        # auth-protected /v1/models: 401 unless the route configured the credential
        def do_GET(self):
            if self.path == '/v1/models' and self.headers.get_all('Authorization') == ['Bearer probe-key']:
                self.send_response(200)
            else:
                self.send_response(401)
            self.send_header('Content-Length', '2')
            self.end_headers()
            self.wfile.write(b'{}')

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(('127.0.0.1', 0), Engine) as engine, \
            ThreadingHTTPServer(('127.0.0.1', 0), GuardedEngine) as guarded, \
            socket.socket() as unavailable:
        unavailable.bind(('127.0.0.1', 0))
        route = tmp_path_factory.mktemp('engine') / 'route.json'
        route.write_text(json.dumps({'engines': {
            'local': {'url': f'http://127.0.0.1:{engine.server_port}', 'model': 'test'},
            'down': {'url': f'http://127.0.0.1:{unavailable.getsockname()[1]}', 'model': 'offline'},
            'guarded': {'url': f'http://127.0.0.1:{guarded.server_port}', 'model': 'secret',
                        'authorization': 'Bearer probe-key'},
            'guarded-noauth': {'url': f'http://127.0.0.1:{guarded.server_port}', 'model': 'secret2'},
        }}))
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        threading.Thread(target=engine.serve_forever, daemon=True).start()
        threading.Thread(target=guarded.serve_forever, daemon=True).start()
        with subprocess.Popen([BINARY, route, '127.0.0.1', str(port)]) as proc:
            try:
                for _ in range(100):
                    try:
                        with socket.create_connection(('127.0.0.1', port), timeout=1):
                            break
                    except ConnectionRefusedError:
                        time.sleep(0.02)
                yield port, received, priorities
            finally:
                proc.terminate()
                engine.shutdown()
                guarded.shutdown()


@pytest.fixture
def door_factory(tmp_path):
    """Spawn a door with extra argv/env on its own port against its own
    engine — for knobs the shared module door does not carry."""
    spawned = []

    class SlowEngine(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == '/v1/models' else 404)
            self.send_header('Content-Length', '2')
            self.end_headers()
            self.wfile.write(b'{}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if body['prompt'] == 'slow':
                time.sleep(2.5)
            self.send_response(200)
            self.send_header('Content-Length', '13')
            self.end_headers()
            self.wfile.write(b'{"ok":"late"}')

        def log_message(self, *args):
            pass

    def make(env=None, args=(), handler=SlowEngine):
        if not BINARY.exists():
            pytest.skip('build splice-engine-door first')
        engine = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        threading.Thread(target=engine.serve_forever, daemon=True).start()
        route = tmp_path / f'route-{len(spawned)}.json'
        route.write_text(json.dumps({'engines': {
            'local': {'url': f'http://127.0.0.1:{engine.server_port}', 'model': 'test'},
        }}))
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        proc = subprocess.Popen(
            [BINARY, route, '127.0.0.1', str(port), *args],
            env=None if env is None else os.environ | env)
        spawned.append((proc, engine))
        for _ in range(100):
            try:
                with socket.create_connection(('127.0.0.1', port), timeout=1):
                    break
            except ConnectionRefusedError:
                time.sleep(0.02)
        return port

    yield make
    for proc, engine in spawned:
        proc.terminate()
        proc.wait(timeout=5)
        engine.shutdown()
        engine.server_close()


def request(door, model: str | None = 'test', prompt='ok', stream=False, headers=None, timeout=3):
    conn = http.client.HTTPConnection('127.0.0.1', door[0], timeout=timeout)
    try:
        if model is None:
            conn.request('GET', '/v1/splice/ready')
        else:
            body = json.dumps(dict(model=model, prompt=prompt, stream=stream))
            conn.request('POST', '/v1/completions', body, headers or {})
        resp = conn.getresponse()
        if prompt == 'ok' and stream and resp.status == 200:
            assert resp.readline() == b'data: first\r\n'
            door[1].set()
        return resp.status, resp.read()
    finally:
        conn.close()


def test_json_and_ready(door):
    status, body = request(door, None)
    assert status == 200 and json.loads(body)['ready']
    assert json.loads(body)['engine_names'] == ['local', 'down', 'guarded', 'guarded-noauth']
    status, body = request(door, 'unknown"id')
    assert status == 404 and 'unknown"id' in json.loads(body)['error']['message']
    status, body = request(door, 'offline', stream=True)
    assert status == 502 and json.loads(body)['error']
    assert request(door) == (200, b'{"ok":true}')


def test_engines_reports_which_served_engines_answer(door):
    """/v1/splice/ready only reads the route file (it says ready above with 'down'
    configured); `splice doctor` asks this to learn whether a request can succeed."""
    conn = http.client.HTTPConnection('127.0.0.1', door[0], timeout=3)
    try:
        conn.request('GET', '/v1/splice/engines')
        resp = conn.getresponse()
        assert resp.status == 200
        assert json.loads(resp.read()) == {'engines': [
            {'name': 'local', 'model': 'test', 'answers': True},
            {'name': 'down', 'model': 'offline', 'answers': False},
            {'name': 'guarded', 'model': 'secret', 'answers': True},
            {'name': 'guarded-noauth', 'model': 'secret2', 'answers': False},
        ]}
    finally:
        conn.close()


def test_engines_probe_forwards_configured_authorization(door):
    """An auth-protected engine is healthy only when the probe sends the route's
    configured credential; without it the probe's 401 must not pass as healthy."""
    conn = http.client.HTTPConnection('127.0.0.1', door[0], timeout=3)
    try:
        conn.request('GET', '/v1/splice/engines')
        resp = conn.getresponse()
        assert resp.status == 200
        answers = {e['name']: e['answers'] for e in json.loads(resp.read())['engines']}
    finally:
        conn.close()
    assert answers['guarded'] is True
    assert answers['guarded-noauth'] is False


@pytest.mark.parametrize('stream', [False, True])
def test_authorization_is_per_request(door, stream):
    result = request(door, prompt='auth', stream=stream, headers={'aUtHoRiZaTiOn': 'Bearer example'})
    assert result == (200, b'data: accepted\n\ndata: [DONE]\n\n' if stream else b'{"ok":true}')
    assert request(door, prompt='auth', stream=stream)[0] == 401
    duplicate = {'Authorization': 'Bearer a', 'authorization': 'Bearer b'}
    assert request(door, prompt='auth', stream=stream, headers=duplicate)[0] == 400


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('priority', ['p0/interactive', 'p1', 'p2', 'background'])
def test_priority_header_is_forwarded_intact(door, stream, priority):
    door[2].clear()
    assert request(door, stream=stream, headers={'x-DarkHorse-Priority': priority}) == (
        200, b'\r\ndata: second\n\ndata: [DONE]\n\n' if stream else b'{"ok":true}')
    assert door[2] == [[priority]]


def test_missing_priority_header_is_not_invented(door):
    door[2].clear()
    assert request(door) == (200, b'{"ok":true}')
    assert door[2] == [None]


def test_priority_is_per_request_under_overlap(door):
    """A stream blocked mid-flight must not leak its priority into, or take the
    priority of, a buffered request relayed while it is open."""
    door[2].clear()
    door[1].clear()
    conn = http.client.HTTPConnection('127.0.0.1', door[0], timeout=5)
    try:
        conn.request('POST', '/v1/completions',
                     json.dumps(dict(model='test', prompt='ok', stream=True)),
                     {'X-Darkhorse-Priority': 'p1'})
        resp = conn.getresponse()
        assert resp.status == 200
        assert resp.readline() == b'data: first\r\n'
        assert request(door, stream=False,
                       headers={'x-darkhorse-priority': 'p0/interactive'}) == (200, b'{"ok":true}')
        door[1].set()
        assert resp.read() == b'\r\ndata: second\n\ndata: [DONE]\n\n'
    finally:
        door[1].set()
        conn.close()
    assert door[2] == [['p1'], ['p0/interactive']]


def test_stream_before_eof_and_one_terminal(door):
    assert request(door, stream=True) == (200, b'\r\ndata: second\n\ndata: [DONE]\n\n')


@pytest.mark.parametrize('stream', [False, True])
def test_upstream_limits(door, stream):
    assert request(door, prompt='redirect', stream=stream)[0] in (307, 502)
    status, body = request(door, prompt='large', stream=stream)
    assert status == 502 and json.loads(body)['error']


def test_a_request_with_an_image_or_a_long_transcript_is_forwarded(door):
    """The door refused any body over 1 MiB with `body read`: one base64
    screenshot, or an agent's transcript, is larger than that."""
    assert request(door, prompt='x' * (2 << 20)) == (200, b'{"ok":true}')
    status, body = request(door, prompt='x' * (33 << 20))
    assert status == 413 and '32 MiB' in json.loads(body)['error']['message']


def test_mode_labels_http_proxy(door):
    """The engine door is an HTTP proxy only — health, stats,
    and the startup log must say mode=http-proxy with spec-decode inactive,
    so nobody reads proxying as NeuralSplice acceleration."""
    conn = http.client.HTTPConnection('127.0.0.1', door[0], timeout=3)
    conn.request('GET', '/health')
    health = json.loads(conn.getresponse().read())
    assert health['mode'] == 'http-proxy'

    conn.request('GET', '/v1/splice/stats')
    stats = json.loads(conn.getresponse().read())
    assert stats['mode'] == 'http-proxy'
    assert stats['spec_decode_active'] is False
    assert stats['spec']['offered'] == 0 and stats['spec']['accepted'] == 0
    assert any(e['name'] == 'local' and e['model'] == 'test' for e in stats['engines'])


def test_second_door_refuses_a_served_port(door, tmp_path):
    """Both doors used to bind (SO_REUSEPORT) and the kernel split requests
    between the old route and the new one, with no error on either side."""
    route = tmp_path / 'route.json'
    route.write_text(json.dumps({'engines': {'other': {'url': 'http://127.0.0.1:1', 'model': 'other'}}}))
    second = subprocess.run([BINARY, route, '127.0.0.1', str(door[0])], capture_output=True, text=True, timeout=5)
    assert second.returncode != 0
    assert f'127.0.0.1:{door[0]} is already serving' in second.stderr
    # the first door still answers with its own route
    assert request(door) == (200, b'{"ok":true}')


@pytest.mark.parametrize('port', ['99999', '0', 'abc'])
def test_bad_port_is_refused_not_replaced(tmp_path, port):
    """A port that did not parse used to become 18092 silently, while
    `splice up --port 99999` had already printed the URL the user asked for."""
    if not BINARY.exists():
        pytest.skip('build splice-engine-door first')
    route = tmp_path / 'route.json'
    route.write_text(json.dumps({'engines': {'other': {'url': 'http://127.0.0.1:1', 'model': 'other'}}}))
    result = subprocess.run([BINARY, route, '127.0.0.1', port], capture_output=True, text=True, timeout=5)
    assert result.returncode != 0
    assert f'bad port {port}' in result.stderr


def test_proxy_stats_and_startup_never_claim_acceleration(tmp_path):
    """A proxied door must say mode=http-proxy with an explicit
    acceleration=false and honestly zero spec counters, on the wire and at
    startup, so nobody reads an HTTP proxy as NeuralSplice-accelerated decode."""
    if not BINARY.exists():
        pytest.skip('build splice-engine-door first')
    route = tmp_path / 'route.json'
    route.write_text(json.dumps({'engines': {'local': {'url': 'http://127.0.0.1:1', 'model': 'test'}}}))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    log = tmp_path / 'door.log'
    with log.open('wb') as logf:
        proc = subprocess.Popen([BINARY, route, '127.0.0.1', str(port)], stdout=logf, stderr=logf)
        try:
            for _ in range(100):
                try:
                    with socket.create_connection(('127.0.0.1', port), timeout=1):
                        break
                except ConnectionRefusedError:
                    time.sleep(0.02)
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
            conn.request('GET', '/v1/splice/stats')
            resp = conn.getresponse()
            assert resp.status == 200
            stats = json.loads(resp.read())
            conn.close()
        finally:
            proc.terminate()
            proc.wait(timeout=5)
    assert stats['mode'] == 'http-proxy'
    assert stats['spec_decode_active'] is False
    assert stats['acceleration'] is False
    assert stats['spec'] == {'offered': 0, 'accepted': 0, 'accept_rate': 0.0}
    startup = log.read_text()
    assert 'mode=http-proxy' in startup
    assert 'acceleration=false' in startup


def test_buffered_head_past_two_seconds_not_502(door):
    """Regression: a buffered upstream whose response head arrives after the
    old fixed 2 s relay deadline must still be served — the deadline now
    covers a long buffered prefill (default 300 s)."""
    status, body = request(door, prompt='slow', timeout=10)
    assert status == 200 and json.loads(body)['ok'] == 'late'


def test_head_timeout_env_bounds_the_relay(door_factory):
    """SPLICE_RELAY_HEAD_TIMEOUT_S tunes the pre-response deadline; a 1 s
    bound abandons the 2.5 s-silent upstream with a 502 near 1 s."""
    port = door_factory(env={'SPLICE_RELAY_HEAD_TIMEOUT_S': '1'})
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    try:
        t0 = time.monotonic()
        conn.request('POST', '/v1/completions', json.dumps({'model': 'test', 'prompt': 'slow'}))
        resp = conn.getresponse()
        assert resp.status == 502
        assert time.monotonic() - t0 < 2.0
        conn.close()
    finally:
        conn.close()


def test_head_timeout_flag_bounds_the_relay(door_factory):
    """--head-timeout <seconds> does the same as the env knob."""
    port = door_factory(args=['--head-timeout', '1'])
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
    try:
        conn.request('POST', '/v1/completions', json.dumps({'model': 'test', 'prompt': 'slow'}))
        assert conn.getresponse().status == 502
    finally:
        conn.close()


def test_unknown_flag_reports_unknown_not_missing_value(tmp_path):
    """A trailing unknown flag must fail as unknown even with no value after
    it, and an explicit --head-timeout beats the env override."""
    if not BINARY.exists():
        pytest.skip('build splice-engine-door first')
    route = tmp_path / 'route.json'
    route.write_text(json.dumps({'engines': {'local': {'url': 'http://127.0.0.1:1', 'model': 'test'}}}))
    bad = subprocess.run([BINARY, route, '127.0.0.1', '18199', '--bogus'],
                         capture_output=True, text=True, timeout=10)
    assert bad.returncode != 0 and 'unknown flag' in bad.stderr
    bad = subprocess.run([BINARY, route, '127.0.0.1', '18199', '--head-timeout'],
                         capture_output=True, text=True, timeout=10)
    assert bad.returncode != 0 and 'needs a value' in bad.stderr
    bad = subprocess.run([BINARY, route, '127.0.0.1', '18199', '--head-timeout', 'nope'],
                         capture_output=True, text=True, timeout=10)
    assert bad.returncode != 0 and 'bad --head-timeout' in bad.stderr
    bad = subprocess.run([BINARY, route, '127.0.0.1', '18199', '--max-inflight-tokens', 'nope'],
                         capture_output=True, text=True, timeout=10)
    assert bad.returncode != 0 and 'bad --max-inflight-tokens' in bad.stderr
    bad = subprocess.run([BINARY, route, '127.0.0.1', '18199', '--prefix-warmup', 'bogus'],
                         capture_output=True, text=True, timeout=10)
    assert bad.returncode != 0 and 'bad --prefix-warmup' in bad.stderr


def _spawn_custom_door(tmp_path, handler_cls, engine_spec=None, args=(), env=None):
    if not BINARY.exists():
        pytest.skip('build splice-engine-door first')
    engine = ThreadingHTTPServer(('127.0.0.1', 0), handler_cls)
    threading.Thread(target=engine.serve_forever, daemon=True).start()
    spec = {'url': f'http://127.0.0.1:{engine.server_port}', 'model': 'qwen4-35b'}
    if engine_spec:
        spec.update(engine_spec)
    route = tmp_path / f'route-{engine.server_port}.json'
    route.write_text(json.dumps({'engines': {'mlx': spec}}))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen(
        [BINARY, route, '127.0.0.1', str(port), *args],
        env=None if env is None else os.environ | env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(100):
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=1):
                break
        except ConnectionRefusedError:
            time.sleep(0.02)
    return proc, engine, port


def test_32k_4_token_budget_admission_prevents_generation_failed(tmp_path):
    """4 concurrent 32K prompts hit a mock MLX-LM backend that OOMs above 80K
    active tokens (mirroring M5 Max Vulkan 32K/2 OK vs 32K/4 generation_failed).
    The door's default 81,920-token budget admits 2 at a time so 4/4 succeed."""
    import concurrent.futures

    lock = threading.Lock()
    state = {'active': 0, 'peak': 0, 'oom': 0}

    class MlxCliff(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def do_POST(self):
            raw = self.rfile.read(int(self.headers['Content-Length']))
            est = len(raw) // 4
            with lock:
                if state['active'] + est > 80_000 and state['active'] > 0:
                    state['oom'] += 1
                    err = b'{"error":{"message":"generation_failed: VK_ERROR_OUT_OF_DEVICE_MEMORY"}}'
                    self.send_response(500)
                    self.send_header('Content-Length', str(len(err)))
                    self.end_headers()
                    self.wfile.write(err)
                    return
                state['active'] += est
                state['peak'] = max(state['peak'], state['active'])
            try:
                time.sleep(0.08)
                sse = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
            finally:
                with lock:
                    state['active'] -= est

        def log_message(self, *args):
            pass

    proc, engine, port = _spawn_custom_door(tmp_path, MlxCliff)
    try:
        payloads = [
            json.dumps({
                'model': 'qwen4-35b',
                'messages': [{'role': 'user', 'content': f'p{i} ' + ('abcd ' * 26_000)}],
                'stream': True,
            }).encode()
            for i in range(4)
        ]

        def send(body):
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=15)
            try:
                conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
                resp = conn.getresponse()
                return resp.status, resp.read()
            finally:
                conn.close()

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(send, payloads))
        assert all(st == 200 and b'[DONE]' in raw for st, raw in results)
        assert state['oom'] == 0
        assert state['peak'] <= 80_000

        # Wait briefly for the final server handler thread to run defer release()
        # after flushing the terminal chunk to the client.
        adm = None
        for _ in range(50):
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
            conn.request('GET', '/v1/splice/stats')
            stats = json.loads(conn.getresponse().read())
            conn.close()
            adm = stats['engines'][0]['admission']
            if adm['active'] == 0:
                break
            time.sleep(0.02)
        assert adm is not None
        assert adm['admitted_total'] == 4
        assert adm['queued_total'] >= 2
        assert adm['active'] == 0
    finally:
        proc.terminate()
        engine.shutdown()


@pytest.mark.parametrize('sse_error', [False, True])
def test_adaptive_aimd_recovers_from_generation_failed_pre_header(tmp_path, sse_error):
    """Even when an engine's true KV cliff is tighter than configured, the door
    catches HTTP 500 or first-chunk SSE `generation_failed`, clamps its adaptive
    ceiling, retries transparently, and delivers 200 OK to every caller."""
    import concurrent.futures

    lock = threading.Lock()
    active = [0]

    class TightCliff(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def do_POST(self):
            _ = self.rfile.read(int(self.headers['Content-Length']))
            with lock:
                if active[0] >= 1:
                    if sse_error:
                        err = b'data: {"error":{"message":"generation_failed"}}\n\ndata: [DONE]\n\n'
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/event-stream')
                        self.send_header('Content-Length', str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                    else:
                        err = b'{"error":{"message":"generation_failed: out of memory"}}'
                        self.send_response(500)
                        self.send_header('Content-Length', str(len(err)))
                        self.end_headers()
                        self.wfile.write(err)
                    return
                active[0] += 1
            try:
                time.sleep(0.10)
                sse = b'data: {"choices":[{"delta":{"content":"clean"}}]}\n\ndata: [DONE]\n\n'
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Content-Length', str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
            finally:
                with lock:
                    active[0] -= 1

        def log_message(self, *args):
            pass

    proc, engine, port = _spawn_custom_door(
        tmp_path, TightCliff,
        engine_spec={'max_inflight_tokens': 200_000, 'prefix_warmup': 'off'},
    )
    try:
        payloads = [
            json.dumps({
                'model': 'qwen4-35b',
                'messages': [{'role': 'user', 'content': f'u{i} ' + ('wxyz ' * 4000)}],
                'stream': True,
            }).encode()
            for i in range(3)
        ]

        def send(body):
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=15)
            try:
                conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
                resp = conn.getresponse()
                return resp.status, resp.read()
            finally:
                conn.close()

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            results = list(ex.map(send, payloads))
        assert all(st == 200 and b'clean' in raw and b'generation_failed' not in raw for st, raw in results)

        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=5)
        conn.request('GET', '/v1/splice/stats')
        adm = json.loads(conn.getresponse().read())['engines'][0]['admission']
        conn.close()
        assert adm['overload_clamps'] >= 1
        assert adm['retries_total'] >= 1
    finally:
        proc.terminate()
        engine.shutdown()


def test_priority_queue_dispatches_p0_ahead_of_queued_background(tmp_path):
    """Under max_inflight=1, a p0/interactive request arriving while a background
    request is already queued must dispatch before the background request."""
    import concurrent.futures

    dispatch_order = []
    lock = threading.Lock()
    first_entered = threading.Event()
    release_first = threading.Event()

    class SerialEngine(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            tag = body['prompt']
            with lock:
                dispatch_order.append(tag)
            if tag == 'holder':
                first_entered.set()
                release_first.wait(5)
            out = json.dumps({'ok': tag}).encode()
            self.send_response(200)
            self.send_header('Content-Length', str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *args):
            pass

    proc, engine, port = _spawn_custom_door(
        tmp_path, SerialEngine,
        engine_spec={'max_inflight': 1, 'prefix_warmup': 'off'},
    )
    try:
        def send(tag, prio):
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
            try:
                conn.request('POST', '/v1/completions',
                             json.dumps({'model': 'qwen4-35b', 'prompt': tag}),
                             {'Content-Type': 'application/json', 'X-Darkhorse-Priority': prio})
                resp = conn.getresponse()
                return resp.status, json.loads(resp.read())['ok']
            finally:
                conn.close()

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
            f_hold = ex.submit(send, 'holder', 'p1')
            assert first_entered.wait(5)
            f_bg = ex.submit(send, 'bg-job', 'background')
            time.sleep(0.05)
            f_p0 = ex.submit(send, 'interactive', 'p0/interactive')
            time.sleep(0.05)
            release_first.set()
            assert f_hold.result() == (200, 'holder')
            assert f_p0.result() == (200, 'interactive')
            assert f_bg.result() == (200, 'bg-job')
        assert dispatch_order == ['holder', 'interactive', 'bg-job']
    finally:
        release_first.set()
        proc.terminate()
        engine.shutdown()


def test_single_flight_prefix_warmup_and_alias_fast_splice(tmp_path):
    """Concurrent requests sharing a long unwarmed system prefix wait for the
    leader's first byte so the engine warms its KV cache once; route aliases
    rewrite `model` via zero-DOM splicing without dropping messages."""
    import concurrent.futures

    lock = threading.Lock()
    warm = [False]
    cold_hits = [0]
    seen_models = []

    class WarmupEngine(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            with lock:
                seen_models.append(body['model'])
                was_warm = warm[0]
                if not was_warm:
                    cold_hits[0] += 1
            if not was_warm:
                time.sleep(0.10)
                with lock:
                    warm[0] = True
            sse = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.send_header('Content-Length', str(len(sse)))
            self.end_headers()
            self.wfile.write(sse)

        def log_message(self, *args):
            pass

    proc, engine, port = _spawn_custom_door(
        tmp_path, WarmupEngine,
        engine_spec={'aliases': ['darkhorse/assistant'], 'prefix_warmup': 'prefill'},
    )
    try:
        shared_sys = 'Long shared prefix context for single-flight warmup. ' * 40
        payloads = [
            json.dumps({
                'model': 'darkhorse/assistant',
                'messages': [
                    {'role': 'system', 'content': shared_sys},
                    {'role': 'user', 'content': f'question {i}'},
                ],
                'stream': True,
            }).encode()
            for i in range(4)
        ]

        def send(body):
            conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
            try:
                conn.request('POST', '/v1/chat/completions', body, {'Content-Type': 'application/json'})
                resp = conn.getresponse()
                return resp.status, resp.read()
            finally:
                conn.close()

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            results = list(ex.map(send, payloads))
        assert all(st == 200 and b'[DONE]' in raw for st, raw in results)
        # Only the single leader prefills cold; the 3 followers hit warm cache!
        assert cold_hits[0] == 1
        assert seen_models == ['qwen4-35b'] * 4
    finally:
        proc.terminate()
        engine.shutdown()


TOOL = Path(__file__).resolve().parents[2] / 'tools/engine_door_keepalive_abba.py'


def test_cross_family_parity_stale_engine_closes_streaming_connections():
    """The ABBA tool's lying keep-alive engine must really close SSE sockets:
    the stale-recovery evidence is meaningless if streaming replies silently
    keep the connection alive. This wire-level check needs no door binary."""
    import importlib.util

    spec = importlib.util.spec_from_file_location('abba_tool', TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    old_close_after_reply = tool.Handler.close_after_reply
    tool.Handler.close_after_reply = True
    engine = tool.Engine(('127.0.0.1', 0), tool.Handler)
    thread = threading.Thread(target=engine.serve_forever, daemon=True)
    thread.start()
    try:
        body = json.dumps({'stream': True}).encode()
        request = (
            b'POST /v1/chat/completions HTTP/1.1\r\n'
            b'Host: 127.0.0.1\r\n'
            b'Content-Type: application/json\r\n'
            b'Content-Length: ' + str(len(body)).encode() + b'\r\n'
            b'Connection: keep-alive\r\n\r\n' + body
        )
        with socket.create_connection(engine.server_address, timeout=2) as sock:
            sock.settimeout(2)
            sock.sendall(request)
            pieces = []
            while True:
                try:
                    piece = sock.recv(4096)
                except TimeoutError as err:
                    raise AssertionError('stale streaming engine kept the socket open') from err
                if not piece:
                    break
                pieces.append(piece)
        wire = b''.join(pieces)
        assert wire.startswith(b'HTTP/1.1 200')
        assert b'data: [DONE]\n\n' in wire
    finally:
        tool.Handler.close_after_reply = old_close_after_reply
        engine.shutdown()
        engine.server_close()
        thread.join(timeout=2)


@pytest.mark.skipif(os.name == 'nt', reason='the idle socket probe is POSIX-only')
def test_cross_family_parity_pool_drain_limit_never_sends_on_an_unchecked_socket(door_factory):
    # Force nine distinct idle sockets, one more than MAX_POOL_DRAIN_PASSES.
    warm = threading.Barrier(9, timeout=10)
    parked = []

    class Engine(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def handle(self):
            # Discarding an idle socket with unread bytes resets the peer.
            with suppress(ConnectionResetError):
                super().handle()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            if body['prompt'] == 'warm':
                parked.append(self.connection)
                warm.wait()
            self.send_response(200)
            self.send_header('Content-Length', '2')
            self.end_headers()
            self.wfile.write(b'{}')

        def log_message(self, *args):
            pass

    door = (door_factory(handler=Engine),)
    with ThreadPoolExecutor(max_workers=9) as pool:
        replies = [pool.submit(request, door, prompt='warm', timeout=15) for _ in range(9)]
        assert all(reply.result() == (200, b'{}') for reply in replies)
    # An unsolicited timeout is not the response to the next POST. Even
    # after the bounded drain, the door must use a clean connection.
    for sock in parked:
        sock.sendall(b'HTTP/1.1 408 Request Timeout\r\nContent-Length: 0\r\n\r\n')
    assert request(door) == (200, b'{}')


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('reset', [False, True])
def test_cross_family_parity_pooled_drop_after_delivery_does_not_repost(tmp_path, stream, reset):
    """An engine that reads the whole POST off a reused keep-alive connection
    and then drops it (FIN or RST) must see that POST exactly once."""
    if not BINARY.exists():
        pytest.skip('build splice-engine-door first')
    received = []

    class Engine(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def reply(self, body, content_type='application/json'):
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(b'{}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            received.append((body['prompt'], self.client_address[1]))
            if body['prompt'] == 'drop':
                if reset:
                    self.connection.setsockopt(
                        socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
                self.close_connection = True
            elif stream:
                self.reply(b'data: [DONE]\n\n', 'text/event-stream')
            else:
                self.reply(b'{"choices":[]}')

        def log_message(self, *args):
            pass

    class Server(ThreadingHTTPServer):
        def shutdown_request(self, request):
            # Plain close: the default shutdown(SHUT_WR) would send a FIN
            # ahead of the RST that SO_LINGER asks for.
            self.close_request(request)

    engine = Server(('127.0.0.1', 0), Engine)
    threading.Thread(target=engine.serve_forever, daemon=True).start()
    route = tmp_path / 'route.json'
    route.write_text(json.dumps({'engines': {
        'm5v': {'url': f'http://127.0.0.1:{engine.server_port}', 'model': 'fake-35b'}}}))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen([BINARY, str(route), '127.0.0.1', str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def post(prompt):
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        try:
            conn.request('POST', '/v1/completions',
                         json.dumps({'model': 'fake-35b', 'prompt': prompt, 'stream': stream}),
                         {'Content-Type': 'application/json'})
            response = conn.getresponse()
            response.read()
            return response.status
        finally:
            conn.close()

    try:
        for _ in range(200):
            try:
                socket.create_connection(('127.0.0.1', port), timeout=1).close()
                break
            except ConnectionRefusedError:
                time.sleep(0.05)
        # The client can see the end of a reply before the door parks the
        # connection, so repeat until a dropped POST really rides a reused one;
        # otherwise this would only re-test the fresh-dial path.
        for _ in range(20):
            received.clear()
            assert post('warm') == 200
            time.sleep(0.1)
            assert post('drop') == 502
            assert [prompt for prompt, _ in received] == ['warm', 'drop']
            if received[0][1] == received[1][1]:
                break
        else:
            pytest.fail('no dropped POST rode a pooled connection')
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        engine.shutdown()
        engine.server_close()


def test_cross_family_parity_stale_engine_stream_recovers(tmp_path):
    """--stream --stale-engine parity: with the tool's lying keep-alive engine
    (drops every accepted conn after one request, streaming included), the
    door must spot each dead pooled conn before writing and dial afresh.

    The pause lets the engine's FIN land first. A close that races the write
    is a 502 by design: the door cannot tell it from a delivered POST."""
    if not BINARY.exists():
        pytest.skip('build splice-engine-door first')
    import importlib.util
    spec = importlib.util.spec_from_file_location('abba_tool', TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    old_close_after_reply = tool.Handler.close_after_reply
    tool.Handler.close_after_reply = True
    tool.Engine.accepts = 0
    engine = tool.Engine(('127.0.0.1', 0), tool.Handler)
    threading.Thread(target=engine.serve_forever, daemon=True).start()
    route = tmp_path / 'route.json'
    route.write_text(json.dumps({'engines': {
        'm5v': {'url': f'http://127.0.0.1:{engine.server_address[1]}',
                'model': 'fake-35b'}}}))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen([BINARY, str(route), '127.0.0.1', str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        tool.wait_port(port, proc)
        for _ in range(6):
            result = tool.fire(port, 1, stream=True)
            assert result['fails'] == [], \
                f'stale-conn recovery failed under --stream: {result["fails"]}'
            time.sleep(0.1)
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        engine.shutdown()
        engine.server_close()
        tool.Handler.close_after_reply = old_close_after_reply


@pytest.mark.skipif(not sys.platform.startswith('linux'), reason='TCP_QUICKACK is Linux-only')
@pytest.mark.parametrize('stream', [False, True])
def test_reused_engine_connection_has_no_delayed_ack_stall(tmp_path, stream):
    """An engine with Nagle on sends the body only after the head is ACKed. On a reused
    connection a delayed ACK added about 40 ms to every request."""
    if not BINARY.exists():
        pytest.skip('build splice-engine-door first')
    import importlib.util
    spec = importlib.util.spec_from_file_location('abba_tool', TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    engine = tool.Engine(('127.0.0.1', 0), tool.Handler)
    threading.Thread(target=engine.serve_forever, daemon=True).start()
    route = tmp_path / 'route.json'
    route.write_text(json.dumps({'engines': {
        'm5v': {'url': f'http://127.0.0.1:{engine.server_address[1]}', 'model': 'fake-35b'}}}))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    proc = subprocess.Popen([BINARY, str(route), '127.0.0.1', str(port)],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        tool.wait_port(port, proc)
        result = tool.fire(port, 40, stream=stream)
        assert result['fails'] == []
        assert tool.Engine.accepts < 40, 'no request reused an engine connection'
        assert tool.p50(result['lat']) < 30_000, 'us; the stall is 40 ms'
    finally:
        proc.terminate()
        proc.wait(timeout=5)
        engine.shutdown()
        engine.server_close()
