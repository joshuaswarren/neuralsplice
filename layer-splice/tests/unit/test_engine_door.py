"""Run after zig build in native/splice-core; exercise the installed HTTP binary."""
import http.client
import json
import os
import socket
import subprocess
import threading
import time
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

    def make(env=None, args=()):
        if not BINARY.exists():
            pytest.skip('build splice-engine-door first')
        engine = ThreadingHTTPServer(('127.0.0.1', 0), SlowEngine)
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
        engine.shutdown()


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
