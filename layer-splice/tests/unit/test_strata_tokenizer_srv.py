import http.client
import json
import threading

import pytest

import layersplice.strata_tokenizer_srv as srv_module
from layersplice.strata_tokenizer_srv import StrataTokenizer, _ThreadingServer, make_handler


@pytest.fixture()
def server(tmp_path):
    tok_json = tmp_path / "tokenizer.json"
    tok_json.write_text(
        json.dumps(
            {
                "model": {"vocab": {"a": 0, "b": 1}, "merges": []},
                "added_tokens": [{"id": 2, "content": "<|endoftext|>", "special": True}],
            }
        ),
        encoding="utf-8",
    )
    httpd = _ThreadingServer(("127.0.0.1", 0), make_handler(StrataTokenizer(tok_json)))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()


def post(port, path, body=None, raw=None, content_length=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    payload = raw if raw is not None else json.dumps(body).encode()
    headers = {"Content-Length": content_length} if content_length is not None else {}
    conn.request("POST", path, body=payload, headers=headers)
    resp = conn.getresponse()
    resp.read()
    code = resp.status
    conn.close()
    return code


def test_health_and_valid_requests(server):
    assert post(server, "/tokenize", body={"content": "ab"}) == 200
    assert post(server, "/detokenize", body={"tokens": [0, 1]}) == 200
    assert post(server, "/tokenize", body={"content": ["a", 1]}) == 200


_VALID_DOC = {
    "model": {"vocab": {"a": 0, "b": 1}, "merges": []},
    "added_tokens": [{"id": 2, "content": "<|endoftext|>", "special": True}],
}


def _write_tok(tmp_path, doc):
    tok_json = tmp_path / "tokenizer.json"
    tok_json.write_text(json.dumps(doc), encoding="utf-8")
    return tok_json


@pytest.mark.parametrize("doc", [
    {**_VALID_DOC, "added_tokens": [{"content": "x"}]},                # no id
    {**_VALID_DOC, "added_tokens": ["<|endoftext|>"]},                 # not an object
    {**_VALID_DOC, "added_tokens": [{"id": "2", "content": "x"}]},     # string id
    {**_VALID_DOC, "added_tokens": [{"id": 1.5, "content": "x"}]},     # float id
    {**_VALID_DOC, "added_tokens": [{"id": True, "content": "x"}]},    # bool id
    {**_VALID_DOC, "added_tokens": [{"id": 2, "content": 5}]},         # non-string content
    {**_VALID_DOC, "model": {"vocab": {"a": "0"}, "merges": []}},      # string vocab id
    {**_VALID_DOC, "added_tokens": [{"id": 2**31, "content": "x"}]},   # beyond the field
])
def test_malformed_tokenizer_ids_are_named_refusals(tmp_path, doc):
    # a string id used to raise a bare TypeError inside max(); a missing id a
    # KeyError; a non-dict entry a TypeError - all tracebacks at startup.
    with pytest.raises(ValueError, match="tokenizer.json"):
        StrataTokenizer(_write_tok(tmp_path, doc))


def test_negative_added_id_is_refused_not_written_into_the_last_slot(tmp_path):
    # id -1 passed max() (2 won), then id_to_bytes[-1] silently overwrote the
    # last real slot's bytes; decoding -1 handed back another token's text.
    doc = {**_VALID_DOC,
           "added_tokens": [{"id": -1, "content": "neg"},
                            {"id": 2, "content": "<|endoftext|>"}]}
    with pytest.raises(ValueError, match="-1"):
        StrataTokenizer(_write_tok(tmp_path, doc))


def test_unreasonable_vocab_size_is_refused(tmp_path):
    # a huge id sized id_to_bytes into a multi-gigabyte list before any check.
    doc = {**_VALID_DOC,
           "added_tokens": [{"id": 2**40, "content": "x"}]}
    with pytest.raises(ValueError, match="unreasonable"):
        StrataTokenizer(_write_tok(tmp_path, doc))


def test_a_valid_tokenizer_still_loads(tmp_path):
    tok = StrataTokenizer(_write_tok(tmp_path, _VALID_DOC))
    assert tok.n_vocab == 3
    assert tok.special_map["<|endoftext|>"] == 2


@pytest.mark.parametrize("length", ["-1", "not-a-number"])
def test_bad_content_length_is_refused_not_dropped(server, length):
    # A non-numeric or negative Content-Length used to raise inside do_POST
    # (or make read(n) wait for EOF), closing the socket with no response.
    assert post(server, "/tokenize", body={"content": "a"}, content_length=length) == 400


def test_oversized_body_is_refused(server, monkeypatch):
    monkeypatch.setattr(srv_module, "_MAX_BODY_BYTES", 8)
    assert post(server, "/tokenize", body={"content": "far too long a string"}) == 413


def test_malformed_json_is_refused(server):
    assert post(server, "/tokenize", raw=b"{not json") == 400


def test_non_object_json_is_refused(server):
    assert post(server, "/tokenize", raw=b"[1, 2, 3]") == 400


@pytest.mark.parametrize(
    "body",
    [{"content": ["a", 1.5]}, {"content": ["a", None]}, {"content": ["a", True]}, {"content": ["a", {}]}],
)
def test_tokenize_list_rejects_non_int_non_str_items(server, body):
    assert post(server, "/tokenize", body=body) == 400


@pytest.mark.parametrize(
    "body",
    [{"tokens": "abc"}, {"tokens": [1.5]}, {"tokens": [True]}, {"tokens": ["0"]}, {"tokens": 5}],
)
def test_detokenize_rejects_non_integer_tokens(server, body):
    assert post(server, "/detokenize", body=body) == 400


class _FakeEncoding:
    def __init__(self, ids):
        self.ids = ids


class _FakeCompiledHF:
    def __init__(self):
        self.encode_calls = 0
        self.decode_calls = 0

    def encode(self, text, add_special_tokens=False):
        self.encode_calls += 1
        return _FakeEncoding([0 if ch == "a" else 1 for ch in text])

    def decode(self, tokens, skip_special_tokens=False):
        self.decode_calls += 1
        return "".join("a" if t == 0 else "b" for t in tokens)


def _install_fake_tokenizers(monkeypatch, factory):
    import sys
    import types

    mod = types.ModuleType("tokenizers")

    class Tokenizer:
        @staticmethod
        def from_file(path):
            return factory(path)

    mod.Tokenizer = Tokenizer
    monkeypatch.setitem(sys.modules, "tokenizers", mod)


def test_hf_tokenizers_v1_builder_is_compiled_and_serves_chat(tmp_path, monkeypatch):
    compiled = _FakeCompiledHF()
    compile_calls = []

    class _V1Builder:
        # tokenizers >= 1.0 exposes .compile() and no direct .encode()/.decode().
        def compile(self):
            compile_calls.append(True)
            return compiled

    _install_fake_tokenizers(monkeypatch, lambda _path: _V1Builder())
    tok = StrataTokenizer(_write_tok(tmp_path, _VALID_DOC))
    assert compile_calls == [True]
    assert tok._hf is compiled
    assert tok.tokenize("ab") == [0, 1]
    assert tok.detokenize([0, 1]) == "ab"
    out = tok.encode_chat({"messages": [{"role": "user", "content": "ab"}]})
    assert out["token_ids"]
    assert compiled.encode_calls >= 2
    assert compiled.decode_calls == 1


def test_hf_tokenizers_pre_v1_used_directly_without_compile(tmp_path, monkeypatch):
    pre_v1 = _FakeCompiledHF()
    _install_fake_tokenizers(monkeypatch, lambda _path: pre_v1)
    tok = StrataTokenizer(_write_tok(tmp_path, _VALID_DOC))
    assert tok._hf is pre_v1
    assert tok.tokenize("ab") == [0, 1]
    assert tok.detokenize([0, 1]) == "ab"


@pytest.mark.parametrize("factory", [
    lambda _path: object(),  # lacks encode/decode and compile
    lambda _path: type("_BadCompile", (), {"compile": lambda self: (_ for _ in ()).throw(ValueError("bad"))})(),
])
def test_hf_tokenizers_unusable_falls_back_to_builtin_bpe(tmp_path, monkeypatch, factory):
    _install_fake_tokenizers(monkeypatch, factory)
    tok = StrataTokenizer(_write_tok(tmp_path, _VALID_DOC))
    assert tok._hf is None
    assert tok.tokenize("ab") == [0, 1]
    assert tok.detokenize([0, 1]) == "ab"
    out = tok.encode_chat({"messages": [{"role": "user", "content": "ab"}]})
    assert out["token_ids"]
