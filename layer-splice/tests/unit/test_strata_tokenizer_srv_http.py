"""strata-tokenizer-srv HTTP guards: a malformed request gets 400, never a dead thread."""
import http.client
import json
import threading
from contextlib import closing
from typing import ClassVar

import pytest

from layersplice.strata_tokenizer_srv import _ThreadingServer, make_handler


class _StubTokenizer:
    """Only what make_handler touches; no tokenizer.json needed."""
    n_vocab = 4
    eog: ClassVar = [3]

    def tokenize(self, text, **kwargs):
        return [1, 2]

    def detokenize(self, tokens):
        return " ".join(str(t) for t in tokens)


@pytest.fixture
def port():
    srv = _ThreadingServer(("127.0.0.1", 0), make_handler(_StubTokenizer()))
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield srv.server_port
    srv.shutdown()
    srv.server_close()
    th.join()


def post(port, path, body, headers=None):
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
        conn.request("POST", path, body=body,
                     headers=headers or {"Content-Type": "application/json"})
        response = conn.getresponse()
        return response.status, json.loads(response.read())


@pytest.mark.parametrize("body", [
    b"{nope",            # not JSON at all
    b"{} trailing",      # trailing garbage
    b"[1, 2]",           # valid JSON, but not an object
    b'"just a string"',
])
def test_malformed_body_is_400_not_a_dropped_connection(port, body):
    status, payload = post(port, "/tokenize", body)
    assert status == 400 and "error" in payload


def test_bad_content_length_is_400(port):
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=5)) as conn:
        conn.putrequest("POST", "/tokenize")
        conn.putheader("Content-Length", "bogus")
        conn.endheaders()
        response = conn.getresponse()
        assert response.status == 400
        response.read()


@pytest.mark.parametrize("path,body", [
    ("/detokenize", {"tokens": ["x"]}),         # a token id that is not an integer
    ("/detokenize", {"tokens": 5}),             # tokens is not a list
    ("/tokenize", {"content": [{"x": 1}]}),     # a mixed list member that cannot cast to int
    ("/encode-chat", {"messages": "nope"}),     # the guarded endpoints keep refusing by name
])
def test_bad_fields_are_400_not_a_dropped_connection(port, path, body):
    status, payload = post(port, path, json.dumps(body))
    assert status == 400 and "error" in payload


def test_valid_requests_still_serve(port):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.request("GET", "/health")
    assert json.loads(conn.getresponse().read()) == {"status": "ok"}
    conn.request("POST", "/tokenize", json.dumps({"content": "hi"}))
    assert json.loads(conn.getresponse().read()) == {"tokens": [1, 2]}
    conn.request("POST", "/detokenize", json.dumps({"tokens": [1, 2]}))
    assert json.loads(conn.getresponse().read()) == {"content": "1 2"}
    conn.close()
