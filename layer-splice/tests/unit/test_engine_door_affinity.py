"""Prefix-hash replica affinity at the native engine door.

Exercises the PR that adds opt-in (route.json "replicas") deterministic
prefix-hash affinity among interchangeable replicas while pinned routing
and aliases stay untouched for engines that declare none. Run after
building splice-engine-door; spins its own fake engines and door, like
test_engine_door.py.
"""
import http.client
import json
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

BINARY = Path(__file__).resolve().parents[2] / 'native/splice-core/zig-out/bin/splice-engine-door'

FIRST = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
LAST = b'data: {"choices":[],"usage":{"completion_tokens":1}}\n\n'
DONE = b'data: [DONE]\n\n'


class FakeEngine(BaseHTTPRequestHandler):
    """Answers POSTs with a three-frame SSE stream (or a small buffered
    body for non-streaming requests) and records hits on self.server."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header('Content-Length', '2')
        self.end_headers()
        self.wfile.write(b'{}')

    def do_POST(self):
        body = self.rfile.read(int(self.headers['Content-Length']))
        wants_stream = json.loads(body).get('stream')
        self.server.hits.append(json.loads(body))
        self.send_response(200)
        payload = FIRST + LAST + DONE if wants_stream else b'{"ok":true}'
        if wants_stream:
            self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Content-Length', str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def start_engine():
    server = ThreadingHTTPServer(('127.0.0.1', 0), FakeEngine)
    server.hits = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture(scope='module')
def pool(tmp_path_factory):
    """One door, three interchangeable replicas + one unaffiliated solo
    engine, all pointing at fake engines. pin declares replicas; solo
    declares none."""
    if not BINARY.exists():
        pytest.skip('build splice-engine-door first')
    tmp = tmp_path_factory.mktemp('affinity')
    servers = {name: start_engine() for name in ('pin', 'rep-b', 'rep-c', 'solo')}
    route = tmp / 'route.json'
    route.write_text(json.dumps({'engines': {
        'pin': {'url': f'http://127.0.0.1:{servers["pin"].server_address[1]}', 'model': 'chat',
                'replicas': ['rep-b', 'rep-c']},
        'rep-b': {'url': f'http://127.0.0.1:{servers["rep-b"].server_address[1]}', 'model': 'chat',
                  'replicas': ['pin', 'rep-c']},
        'rep-c': {'url': f'http://127.0.0.1:{servers["rep-c"].server_address[1]}', 'model': 'chat',
                  'replicas': ['pin', 'rep-b']},
        'solo': {'url': f'http://127.0.0.1:{servers["solo"].server_address[1]}', 'model': 'solo-model',
                 'aliases': ['solo-alias']},
    }}))
    door = ThreadingHTTPServer(('127.0.0.1', 0), BaseHTTPRequestHandler)  # port 0 reservation
    port = door.server_address[1]
    door.server_close()
    log = (tmp / 'door.log').open('w')
    proc = subprocess.Popen([str(BINARY), str(route), '127.0.0.1', str(port)],
                            stdout=log, stderr=subprocess.STDOUT)
    for _ in range(200):
        try:
            with socket.create_connection(('127.0.0.1', port), timeout=0.2):
                break
        except ConnectionRefusedError:
            if proc.poll() is not None:
                log.close()
                raise RuntimeError('door exited: see ' + str(tmp / 'door.log'))
            time.sleep(0.05)
    else:
        raise RuntimeError('door never came up')
    yield {'port': port, 'servers': servers, 'proc': proc, 'log': log}
    proc.terminate()
    proc.wait(timeout=5)
    log.close()
    for server in servers.values():
        server.shutdown()
        server.server_close()


def pool_hits(pool):
    """Which pooled replica served the last request, with its hit cleared."""
    for name in ('pin', 'rep-b', 'rep-c'):
        if pool['servers'][name].hits:
            pool['servers'][name].hits.clear()
            return name
    return None


def stream_post(port, body, timeout=5):
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps(body),
                     {'Content-Type': 'application/json'})
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def chat_body(first_user='hello', system='You are a helpful assistant.'):
    return {'model': 'chat', 'stream': True, 'messages': [
        {'role': 'system', 'content': system},
        {'role': 'user', 'content': first_user},
    ]}


def test_opt_in_pools_route_by_prefix_hash_and_stay_deterministic(pool):
    """Same anchor -> same replica across repeated requests; distinct
    anchors stay inside the declared pool. Stock OpenAI bodies: no
    special headers, no extra fields."""
    names = set()
    for anchor in (f'question {k}' for k in range(12)):
        seen = set()
        for _ in range(3):
            status, data = stream_post(pool['port'], chat_body(first_user=anchor))
            assert status == 200, data
            assert data == FIRST + LAST + DONE  # frames relayed verbatim, [DONE] terminal
            seen.add(pool_hits(pool))
        assert len(seen) == 1 and None not in seen  # deterministic for one anchor
        names |= seen
    assert len(names) >= 2  # distinct anchors use multiple replicas
    assert names <= {'pin', 'rep-b', 'rep-c'}


def test_generic_system_prompt_does_not_pin_every_chat(pool):
    """Chats sharing one generic system prompt but differing in the first
    user turn must not all land on the same replica."""
    seen = set()
    for k in range(12):
        status, data = stream_post(pool['port'], chat_body(first_user=f'unique first turn {k}'))
        assert status == 200 and data == FIRST + LAST + DONE
        seen.add(pool_hits(pool))
    assert None not in seen
    assert len(seen) >= 2


def test_trailing_turns_keep_the_anchor_replica(pool):
    """Turn 2 (history + follow-up) hits the replica turn 1 hit."""
    status, _ = stream_post(pool['port'], chat_body(first_user='conversation anchor turn'))
    first_hit = pool_hits(pool)
    body = chat_body(first_user='conversation anchor turn')
    body['messages'] += [
        {'role': 'assistant', 'content': 'prior answer'},
        {'role': 'user', 'content': 'and the follow-up'},
    ]
    status, data = stream_post(pool['port'], body)
    assert status == 200 and data == FIRST + LAST + DONE
    second_hit = pool_hits(pool)
    assert second_hit == first_hit


def test_pinned_engine_without_replicas_ignores_affinity(pool):
    """solo serves a different model id and declares no replicas: any
    request it answers is pinned, whatever the body."""
    for k in range(6):
        body = {'model': 'solo-model', 'stream': True,
                'messages': [{'role': 'user', 'content': f'anchor {k}'}]}
        status, data = stream_post(pool['port'], body)
        assert status == 200 and data == FIRST + LAST + DONE
        assert pool['servers']['solo'].hits
        assert not pool['servers']['pin'].hits
        assert not pool['servers']['rep-b'].hits
        assert not pool['servers']['rep-c'].hits
        pool['servers']['solo'].hits.clear()


def test_alias_route_still_forwards_canonical_model(pool):
    """Alias routing contract unchanged; the forwarded body carries the
    engine's canonical model id."""
    status, data = stream_post(pool['port'], {'model': 'solo-alias', 'stream': False,
                                              'messages': [{'role': 'user', 'content': 'x'}]})
    assert status == 200 and data == b'{"ok":true}'
    hit = pool['servers']['solo'].hits.pop()
    assert hit['model'] == 'solo-model'


def test_unknown_model_is_still_a_404(pool):
    conn = http.client.HTTPConnection('127.0.0.1', pool['port'], timeout=3)
    try:
        conn.request('POST', '/v1/chat/completions', json.dumps({'model': 'nobody'}),
                     {'Content-Type': 'application/json'})
        assert conn.getresponse().status == 404
    finally:
        conn.close()


def test_pool_engines_listed_in_models(pool):
    conn = http.client.HTTPConnection('127.0.0.1', pool['port'], timeout=3)
    try:
        conn.request('GET', '/v1/models')
        models = json.loads(conn.getresponse().read())
    finally:
        conn.close()
    ids = {m['id'] for m in models['data']}
    assert ids == {'chat', 'solo-model', 'solo-alias'}


def test_bad_json_still_a_400(pool):
    conn = http.client.HTTPConnection('127.0.0.1', pool['port'], timeout=3)
    try:
        conn.request('POST', '/v1/chat/completions', b'{nope', {'Content-Type': 'application/json'})
        assert conn.getresponse().status == 400
    finally:
        conn.close()
