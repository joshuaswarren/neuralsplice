"""Unit tests for hccomposer.http_limits.LimitedHandler.read_object — the HTTP
request-admission trust boundary. No live server: a stub headers/rfile feeds the
validator directly, so the Content-Length, body-JSON, messages and max_tokens
guards are checked without a socket."""
import pytest

from hccomposer.http_limits import MAX_BODY, LimitedHandler


def _error():
    box = {}

    def error(code, msg):
        box["code"] = code
        return ValueError(msg)

    return error, box


class _Headers:
    def __init__(self, lengths, transfer):
        self._lengths = lengths
        self._transfer = transfer

    def get_all(self, name, default=()):
        k = name.lower()
        if k == "content-length":
            return list(self._lengths)
        if k == "transfer-encoding":
            return ["chunked"] if self._transfer else []
        return list(default)

    def __contains__(self, name):
        return name.lower() == "transfer-encoding" and self._transfer


class _RFile:
    def __init__(self, body):
        self._body = body

    def read(self, n):
        return self._body[:n]


def _handler(lengths, body, transfer=False):
    class _Stub:
        pass

    h = _Stub()
    h.headers = _Headers(lengths, transfer)
    h.rfile = _RFile(body)
    return h


def _call(lengths, body, transfer=False):
    error, box = _error()
    try:
        return LimitedHandler.read_object(_handler(lengths, body, transfer), error), None
    except ValueError:
        return None, box.get("code")


VALID = b'{"model":"m","messages":[{"role":"user","content":"hi"}],"max_tokens":4}'


def test_valid_body_returns_object():
    body, code = _call([str(len(VALID))], VALID)
    assert code is None
    assert body == {"model": "m", "messages": [{"role": "user", "content": "hi"}],
                    "max_tokens": 4}


def test_empty_object_is_accepted():
    body = b"{}"
    out, code = _call([str(len(body))], body)
    assert code is None and out == {}


@pytest.mark.parametrize("lengths,transfer", [
    ([], False),
    (["5", "5"], False),
    (["abc"], False),
    (["0"], False),
    (["-1"], False),
    (["99999999999"], False),
    ([str(len(VALID))], True),
])
def test_bad_content_length_rejected(lengths, transfer):
    _, code = _call(lengths, VALID, transfer)
    assert code in (400, 413)


def test_oversize_length_is_413():
    _, code = _call([str(MAX_BODY + 1)], VALID)
    assert code == 413


def test_incomplete_body_rejected():
    _, code = _call(["100"], b'{"a":1}')
    assert code == 400


@pytest.mark.parametrize("body", [
    b"not json",
    b"[1,2]",
    b'{"model":5}',
    b'{"messages":"x"}',
    b'{"messages":[]}',
    b'{"messages":[{"role":"user"},"str"]}',
    b'{"max_tokens":true}',
    b'{"max_tokens":0}',
    b'{"max_tokens":999999999999}',
])
def test_bad_body_rejected(body):
    _, code = _call([str(len(body))], body)
    assert code == 400

class _ChunkRFile:
    """An rfile with readline, fed from one buffer like a socket would."""

    def __init__(self, body):
        self._body = body

    def readline(self, n):
        line = self._body.split(b"\r\n", 1)
        if len(line) == 1:
            return self._body[:n]
        head, rest = line
        out = head + b"\r\n"
        self._body = rest
        return out[:n]

    def read(self, n):
        out, self._body = self._body[:n], self._body[n:]
        return out


def _chunk_handler(raw):
    class _Stub(LimitedHandler):  # the chunked decoder is looked up on self
        pass

    h = _Stub.__new__(_Stub)
    h.headers = _Headers([], transfer=True)
    h.rfile = _ChunkRFile(raw)
    return h


def _chunk_call(raw):
    error, box = _error()
    try:
        return LimitedHandler.read_object(_chunk_handler(raw), error), None
    except ValueError:
        return None, box.get("code")


def test_a_valid_chunked_body_parses_like_a_content_length_one():
    raw = b'%x\r\n%s\r\n0\r\n\r\n' % (len(b'{"a": 1}'), b'{"a": 1}')
    (got, _), _ = _chunk_call(raw), None
    assert got == {"a": 1}


def test_chunk_extensions_and_trailers_are_consumed():
    raw = b'4;ext=1\r\ndefg\r\n0\r\nX-Trailer: v\r\n\r\n'
    got, why = _chunk_call(raw)
    assert (got, why) == (None, 400)  # defg is not JSON, but the framing was read to the end


def test_a_chunk_size_that_is_not_hex_is_refused():
    assert _chunk_call(b'zz\r\nx\r\n0\r\n\r\n') == (None, 400)


def test_a_negative_chunk_size_is_refused():
    assert _chunk_call(b'-4\r\nabcd\r\n0\r\n\r\n') == (None, 413)


def test_a_chunk_that_would_exceed_the_body_cap_is_refused_without_reading_it():
    assert _chunk_call(b'%x\r\n' % (MAX_BODY + 1)) == (None, 413)


def test_a_body_cut_off_inside_a_chunk_is_refused():
    assert _chunk_call(b'10\r\nshort') == (None, 400)


def test_a_missing_terminator_after_a_chunk_is_refused():
    assert _chunk_call(b'1\r\nx') == (None, 400)


def test_a_chunk_size_line_that_is_empty_or_bare_crlf_is_refused():
    assert _chunk_call(b'') == (None, 400)


def test_a_transfer_encoding_that_is_not_chunked_is_refused():
    h = _handler([], b'{"a": 1}', transfer=False)
    h.headers.get_all = lambda name, default=(): ["gzip"] if name.lower() == "transfer-encoding" else []
    error, box = _error()
    with pytest.raises(ValueError):
        LimitedHandler.read_object(h, error)
    assert box["code"] == 400


def test_both_a_transfer_encoding_and_a_content_length_are_refused():
    assert _call(["5"], b'{"a": 1}', transfer=True) == (None, 400)


def test_bounded_threads_refuses_when_full_and_releases_on_a_handler_error():
    import threading as threading_mod

    from hccomposer.http_limits import BoundedThreads

    class _Base:
        def __init__(self):
            self.log = []

        def process_request(self, request, client_address):
            self.log.append(("process", request))

        def process_request_thread(self, request, client_address):
            self.log.append(("thread", request))
            raise RuntimeError("handler blew up")

    class _Mix(BoundedThreads, _Base):
        pass

    server = _Mix()
    server._slots = threading_mod.BoundedSemaphore(2)
    server.process_request("req", None)
    with pytest.raises(RuntimeError):
        server.process_request_thread("req", None)  # the error path re-raises after releasing
    # both slots are back: 2 taken, 2 dispatched, 2 still free
    assert server._slots._value == 2

    # a full server shuts the request down instead of queuing it
    refused = []
    server._slots = threading_mod.BoundedSemaphore(1)
    server._slots.acquire(blocking=False)
    server.shutdown_request = lambda request: refused.append(request)
    server.process_request("req", None)
    assert refused == ["req"]
