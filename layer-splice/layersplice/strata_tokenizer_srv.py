"""Lightweight HTTP tokenizer daemon for .strata models (Qwen4-35B-A3B).

Speaks the exact same endpoints as native/ls-tokenizer so splice-core's
--tokenize-url / --detokenize-url / --template-url contract works for .strata
packs without a GGUF llama-server sidecar:

  GET  /health          -> {"status": "ok"}
  GET  /vocab           -> {"n_vocab": N, "eog": [...]}
  POST /tokenize        {"content": str} -> {"tokens": [...]}
  POST /detokenize      {"tokens": [...]} -> {"content": str}
  POST /apply-template  chat request -> {"prompt": str, "template_meta": {...}}
  POST /encode-chat     chat request -> {"token_ids": [...], "template_meta": {...}}
  POST /parse-chat      chat request plus generated content -> {"message": {...}}

/encode-chat keeps literal message/tool data separate from protocol delimiters.
Both Rust tokenizers and the dependency-free ByteLevel BPE fallback are supported.
"""

from __future__ import annotations

import argparse
import http.server
import json
import re
import socketserver
import sys
import unicodedata
from pathlib import Path

from layersplice.qwen4_chat import Qwen4Chat


def _build_byte_tables() -> tuple[dict[int, str], dict[str, int]]:
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    enc = {b: chr(c) for b, c in zip(bs, cs)}
    dec = {chr(c): b for b, c in zip(bs, cs)}
    return enc, dec


# Pure-Python approximation of Qwen2/Qwen4 GPT-2 pre-tokenizer regex
# (standard `re` lacks \p{L}/\p{N}, so we use Unicode-aware word/digit classes).
_PRETOK_RE = re.compile(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|(?:_|[^\r\n\w])?[^\W\d_]+"
    r"|\d"
    r"| ?(?:_|[^\s\w])+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


_MAX_TOKEN_ID = 2**31 - 1
_MAX_VOCAB = 2**24  # real tokenizers stay well under this; a huge id would
                    # size id_to_bytes into a memory bomb before any refusal


def _valid_token_id(value) -> bool:
    # bool is an int subclass; admission.py's _number discipline excludes it.
    return type(value) is int and 0 <= value <= _MAX_TOKEN_ID


def _load_hf_tokenizer(tok_json: Path):
    """Load optional HuggingFace Rust tokenizer across pre-1.0 and >=1.0 APIs.

    tokenizers <1.0 returns an object with .encode()/.decode() directly;
    tokenizers >=1.0 returns a Tokenizer builder whose .compile() returns
    CompiledTokenizer exposing .encode()/.decode(). Falls back to None if
    tokenizers is missing, fails to load/compile, or lacks encode/decode.
    """
    try:
        from tokenizers import Tokenizer  # type: ignore

        hf = Tokenizer.from_file(str(tok_json))
        if not (callable(getattr(hf, "encode", None)) and callable(getattr(hf, "decode", None))):
            compile_fn = getattr(hf, "compile", None)
            if callable(compile_fn):
                hf = compile_fn()
        if callable(getattr(hf, "encode", None)) and callable(getattr(hf, "decode", None)):
            return hf
    except Exception:
        pass
    return None


class StrataTokenizer:
    def __init__(self, tok_json: Path):
        self.path = tok_json
        self._hf = _load_hf_tokenizer(tok_json)

        data = json.loads(tok_json.read_text(encoding="utf-8"))
        model = data.get("model", {})
        vocab = model.get("vocab", {})
        added = data.get("added_tokens", [])
        # ids come from a repo-controlled file: a string id made max() raise a
        # bare TypeError, a missing id a KeyError, and a negative id silently
        # wrote id_to_bytes[-1] - the last real slot - so decode returned the
        # wrong bytes for a valid id. Every id is a named refusal instead.
        if not isinstance(vocab, dict):
            raise ValueError("tokenizer.json: model.vocab must be an object")
        for tok, tid in vocab.items():
            if not _valid_token_id(tid):
                raise ValueError(
                    f"tokenizer.json: model.vocab[{tok!r}]: id must be an integer"
                    f" in [0, {_MAX_TOKEN_ID}], got {tid!r}")
        if not isinstance(added, list):
            raise ValueError("tokenizer.json: added_tokens must be a list")
        for i, entry in enumerate(added):
            if not isinstance(entry, dict):
                raise ValueError(
                    f"tokenizer.json: added_tokens[{i}] must be an object,"
                    f" got {type(entry).__name__}")
            tid = entry.get("id")
            if type(tid) is int and tid >= _MAX_VOCAB:
                # the unreasonable check must see huge ids before the int32
                # range check does: the range message would not name the bomb
                raise ValueError(
                    f"tokenizer.json: largest vocab id {tid} is unreasonable"
                    f" (>= {_MAX_VOCAB}); refusing to size the tables")
            if not _valid_token_id(tid):
                raise ValueError(
                    f"tokenizer.json: added_tokens[{i}]: id must be an integer"
                    f" in [0, {_MAX_TOKEN_ID}], got {entry.get('id')!r}")
            if not isinstance(entry.get("content"), str):
                raise ValueError(
                    f"tokenizer.json: added_tokens[{i}]: content must be a string,"
                    f" got {entry.get('content')!r}")
        max_id = max((max(vocab.values(), default=-1),
                      max((t["id"] for t in added), default=-1)))
        if max_id >= _MAX_VOCAB:
            raise ValueError(
                f"tokenizer.json: largest vocab id {max_id} is unreasonable"
                f" (>= {_MAX_VOCAB}); refusing to size the tables")
        self.n_vocab = max_id + 1
        self.byte_enc, byte_dec = _build_byte_tables()
        self.id_to_bytes: list[bytes] = [b""] * self.n_vocab
        self.tok_to_id: dict[str, int] = {}
        for tok, tid in vocab.items():
            self.tok_to_id[tok] = tid
            if self._hf is None:
                raw = bytearray()
                for ch in tok:
                    b = byte_dec.get(ch)
                    if b is not None:
                        raw.append(b)
                    else:
                        raw.extend(ch.encode("utf-8"))
                self.id_to_bytes[tid] = bytes(raw)

        self.bpe_ranks: dict[tuple[str, str], int] = {}
        for rank, pair in enumerate(model.get("merges", [])):
            if isinstance(pair, list) and len(pair) == 2:
                self.bpe_ranks[(pair[0], pair[1])] = rank
            elif isinstance(pair, str):
                parts = pair.split(" ", 1)
                if len(parts) == 2:
                    self.bpe_ranks[(parts[0], parts[1])] = rank
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

        self.eog: list[int] = []
        self.special_map: dict[str, int] = {}
        for t in added:
            tid = int(t["id"])
            content = str(t["content"])
            self.id_to_bytes[tid] = content.encode("utf-8")
            self.special_map[content] = tid
            if content in ("<|endoftext|>", "<|im_end|>", "<|eot_id|>"):
                self.eog.append(tid)
        self.eog = sorted(set(self.eog)) or [248044, 248046]
        if self.special_map:
            self._special_re = re.compile(
                "(" + "|".join(re.escape(k) for k in sorted(self.special_map, key=len, reverse=True)) + ")"
            )
        else:
            self._special_re = None
        self.chat = Qwen4Chat(self)

    def _bpe(self, token: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) < 2:
            self._bpe_cache[token] = word
            return word
        ranks = self.bpe_ranks
        while len(word) >= 2:
            best_rank = None
            best_pair = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = ranks.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            merged: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i + 1 < n and word[i] == a and word[i + 1] == b:
                    merged.append(a + b)
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = tuple(merged)
        if len(self._bpe_cache) < 65536:
            self._bpe_cache[token] = word
        return word

    def _tokenize_bpe_plain(self, text: str) -> list[int]:
        """Byte-level BPE with no added-token recognition (anti-injection path)."""
        if not text:
            return []
        ids: list[int] = []
        byte_enc = self.byte_enc
        tok_to_id = self.tok_to_id
        seg_nfc = unicodedata.normalize("NFC", text)
        for piece in _PRETOK_RE.findall(seg_nfc):
            encoded = "".join(byte_enc[b] for b in piece.encode("utf-8"))
            for sub in self._bpe(encoded):
                tid = tok_to_id.get(sub)
                if tid is not None:
                    ids.append(tid)
        return ids

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if not text:
            return []
        if self._hf is not None and (allow_special or not self._special_re or not self._special_re.search(text)):
            return list(self._hf.encode(text, add_special_tokens=False).ids)
        if not allow_special:
            return self._tokenize_bpe_plain(text)
        ids: list[int] = []
        segments = self._special_re.split(text) if self._special_re is not None else [text]
        for seg in segments:
            if not seg:
                continue
            sp_id = self.special_map.get(seg)
            if sp_id is not None:
                ids.append(sp_id)
                continue
            ids.extend(self._tokenize_bpe_plain(seg))
        return ids

    def tokenize(self, text: str, *, parse_special: bool = True) -> list[int]:
        if parse_special:
            if self._hf is not None:
                return list(self._hf.encode(text, add_special_tokens=False).ids)
            return self.tokenize_segment(text, allow_special=True)
        return self.tokenize_segment(text, allow_special=False)

    def encode_chat(self, body: dict) -> dict:
        return self.chat.render(body, tokenize=True)

    def detokenize(self, tokens: list[int]) -> str:
        if self._hf is not None:
            return self._hf.decode(tokens, skip_special_tokens=False)
        out = bytearray()
        for tid in tokens:
            if 0 <= tid < len(self.id_to_bytes):
                out.extend(self.id_to_bytes[tid])
        return out.decode("utf-8", errors="replace")

    def apply_template(self, messages: list[dict], **kwargs) -> str:
        body: dict = {"messages": messages, **kwargs}
        return self.chat.render(body)["prompt"]

    def parse_chat(self, body: dict) -> dict:
        return self.chat.parse(body)


class _ThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


# Chat payloads are prompts, not model weights: 64 MiB is far past any
# legitimate request and caps the memory a single connection can make a
# handler thread hold.
_MAX_BODY_BYTES = 64 * 1024 * 1024


def make_handler(tok: StrataTokenizer):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, fmt, *args):
            return

        def _send_json(self, code: int, obj: dict, *, close: bool = False):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close" if close else "keep-alive")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> dict | None:
            """The request body as a JSON object, or None after a refusal reply.

            Refusing without consuming the body leaves the peer's bytes in the
            stream, which the next request on the keep-alive connection would
            parse as its own header block — the only safe answer is to close.
            """
            try:
                n = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"}, close=True)
                self.close_connection = True
                return None
            if n < 0:
                self._send_json(400, {"error": "invalid Content-Length"}, close=True)
                self.close_connection = True
                return None
            if n > _MAX_BODY_BYTES:
                self._send_json(413, {"error": "request body too large"}, close=True)
                self.close_connection = True
                return None
            try:
                body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_json(400, {"error": "invalid JSON body"})
                return None
            if not isinstance(body, dict):
                self._send_json(400, {"error": "request body must be a JSON object"})
                return None
            return body

        def do_GET(self):
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
            elif self.path == "/vocab":
                self._send_json(200, {"n_vocab": tok.n_vocab, "eog": tok.eog})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            body = self._read_json_body()
            if body is None:
                return
            if self.path == "/tokenize":
                content = body.get("content", "")
                if isinstance(content, list):
                    ids: list[int] = []
                    for item in content:
                        if isinstance(item, str):
                            ids.extend(tok.tokenize(item))
                        elif type(item) is int:
                            ids.append(item)
                        else:
                            self._send_json(400, {"error": "content items must be strings or integers"})
                            return
                else:
                    ids = tok.tokenize(str(content))
                self._send_json(200, {"tokens": ids})
            elif self.path == "/detokenize":
                raw_tokens = body.get("tokens", [])
                if not isinstance(raw_tokens, list) or any(type(t) is not int for t in raw_tokens):
                    self._send_json(400, {"error": "tokens must be a list of integers"})
                    return
                try:
                    content = tok.detokenize(raw_tokens)
                except (TypeError, ValueError):
                    self._send_json(400, {"error": "invalid token ids"})
                    return
                self._send_json(200, {"content": content})
            elif self.path == "/encode-chat":
                try:
                    out = tok.encode_chat(body)
                except (ValueError, TypeError, AttributeError, KeyError) as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, out)
            elif self.path == "/apply-template":
                try:
                    out = tok.chat.apply_response(body)
                except (ValueError, TypeError, AttributeError, KeyError) as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, out)
            elif self.path == "/parse-chat":
                try:
                    parsed = tok.parse_chat(body)
                except (ValueError, TypeError, AttributeError, KeyError) as exc:
                    self._send_json(400, {"error": str(exc)})
                    return
                self._send_json(200, parsed)
            else:
                self._send_json(404, {"error": "not found"})

    return Handler


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="strata-tokenizer-srv")
    ap.add_argument("--tokenizer", required=True, help="Path to HuggingFace tokenizer.json")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    args = ap.parse_args(argv)
    try:
        tok = StrataTokenizer(Path(args.tokenizer))
    except ValueError as exc:
        print(f"strata-tokenizer-srv: {exc}", file=sys.stderr, flush=True)
        return 2
    srv = _ThreadingServer((args.host, args.port), make_handler(tok))
    print(f"strata-tokenizer-srv: tokenizer={args.tokenizer} n_vocab={tok.n_vocab} listen={args.host}:{args.port}",
          file=sys.stderr, flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
