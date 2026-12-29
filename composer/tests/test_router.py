"""End to end: the router in front of loopback llama-server stand-ins, on one host or across a slot relay."""

import hashlib
import importlib.util
import json
import os
import re
import select
import shutil
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Generator, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

import pytest

from hccomposer import router as router_module
from hccomposer.cli import main
from hccomposer.engine import post_json
from hccomposer.parity import ParityLedger, ParityReceipt
from hccomposer.planfile import identity_fingerprint, load_modes
from hccomposer.planner import Single, XKVBridge
from hccomposer.relay import STALE_S, make_relay
from hccomposer.router import AUTO, Endpoint, RouteError, Router, _RootPrefix, load_router, make_server

XKV = "xkv:b60->apple via shm"
SPEC = "specfabric:b60->apple via shm"
PROMPT = "Route this prompt through the composer and decode it on the engine that the plan picks"
WORDS = len(PROMPT.split())
# b60 prefills four times faster, apple decodes faster: the split wins once parity lets it, apple wins without it.
PLAN = {
    "model": {"n_layers": 36, "n_heads": 32, "n_kv_heads": 8, "head_dim": 128, "kv_bytes_per_elem": 2},
    "engines": {
        "apple": {"prefill_s": [0, 0.0032, 0], "decode_s": [0.044, 0]},
        "b60": {"prefill_s": [0, 0.0008, 0], "decode_s": [0.064, 0]},
    },
    "links": {"shm": {"rtt_s": 0, "Bps": 1e12}},
    "modes": [
        {"type": "single", "engine": "apple"},
        {"type": "single", "engine": "b60"},
        {
            "type": "xkv",
            "prefill": "b60",
            "decode": "apple",
            "link": "shm",
            "layer_pipelined": False,
            "handoff_s": 0,
            "identity": "identity.json",
        },
        {
            "type": "specfabric",
            "draft": "b60",
            "target": "apple",
            "link": "shm",
            "acceptance": 0.7,
            "scoring": "batched",
        },
    ],
}
LOGGED = ("model", "max_tokens", "id_slot", "cache_prompt", "temperature", "stop",
          "session", "root_prefix", "root_epoch")


VOCAB: dict[int, str] = {}  # every word a stand-in has tokenized or generated, by token ID


def token_id(word: str) -> int:
    key = int(hashlib.sha256(word.encode()).hexdigest()[:7], 16)
    assert VOCAB.setdefault(key, word) == word
    return key


def words_of(prompt: str | Sequence[int]) -> list[str]:
    return prompt.split() if isinstance(prompt, str) else [VOCAB.get(token, str(token)) for token in prompt]


def tokens_for(numerics: str, prompt: str | Sequence[int], count: int) -> list[str]:
    """Greedy output: each token hashes all the words before it, so a decode can resume anywhere."""
    words = words_of(prompt)
    for _ in range(count):
        words.append(hashlib.sha256(f"{numerics}|{' '.join(words)}".encode()).hexdigest()[:6])
    return words[len(words) - count:]


def _common_prefix(a: Sequence[str], b: Sequence[str]) -> int:
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b)))


class QuietServer(ThreadingHTTPServer):
    """A stand-in that answers after the router stopped waiting hits a closed socket; that is expected here."""

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


class FakeLlama:
    """A llama-server stand-in. Its output hashes the prompt with the `numerics` of the engine that computed the KV
    state the output extends, so a split matches its reference only when both engines compute alike. A request
    without id_slot uses the last slot and cache_prompt defaults to false, so the router must ask for both. A
    completion leaves its prompt and all but its last output token in the slot, as llama.cpp does; slot save and
    restore move that state through a JSON file in `save_dir`, the server's --slot-save-path."""

    def __init__(self, name: str, save_dir: Path, log: list[tuple[str, str, dict[str, Any]]], *, slots: int = 2):
        self.name, self.save_dir, self.log = name, save_dir, log
        self.numerics = "qwen3-4b"
        # llama-server must compute one prompt token even when its slot holds them all. It drops the last cell and
        # computes that token in a batch of its own, whose kernels round unlike the prompt's batch.
        self.batch_rounding = False
        self.stop_type = "limit"  # why the native surface says a completion ended
        self.cut_character = False  # native text whose one token ends inside a character
        self.slots: list[tuple[list[str], str]] = [([], self.numerics) for _ in range(slots)]
        self.healthy = True
        # engines like Ollama serve the OpenAI surface but no /health endpoint
        self.health_endpoint = True
        # "<action>-error" answers that action with 500 (actions: tokenize, complete, save, restore, erase),
        # "<action>-dies" also fails health from then on, "save-short" and "restore-short" miscount the state they
        # moved, "nocache" ignores cache_prompt, "notimings" leaves timings out of completion replies and
        # "tokenize-nolist" answers /tokenize without a token list. "<action>-cut" (complete, save, restore, erase)
        # closes the connection one byte before the end of the reply.
        self.fault: str | None = None
        self.tokenized = 0
        self.last_prompt: Any = None
        self.last_path: str | None = None
        self.hold: threading.Event | None = None  # completions wait for this event after setting `entered`
        self.entered = threading.Event()
        self.erase_hold: threading.Event | None = None  # slot erases wait for this event

    def complete(self, body: Mapping[str, Any]) -> dict[str, Any]:
        if self.hold is not None:
            self.entered.set()
            self.hold.wait(10)
        slot = body.get("id_slot", len(self.slots) - 1)
        # Real llama-server accepts a raw token-id array; keep it verbatim.
        self.last_prompt = body["prompt"]
        words = words_of(body["prompt"])
        cached, origin = self.slots[slot]
        caching = body.get("cache_prompt", False) and self.fault != "nocache"
        held = _common_prefix(cached, words) if caching else 0
        reused = min(held, len(words) - 1)
        origin = origin if reused else self.numerics
        if self.batch_rounding and reused and held == len(words):
            origin += " alone"
        out = tokens_for(origin, body["prompt"], body.get("max_tokens", 16))
        self.slots[slot] = (words + out[:-1], origin)
        reply: dict[str, Any] = {
            "choices": [
                {
                    "index": 0,
                    "text": "".join(f" {token}" for token in out),
                    "finish_reason": "length",
                    "logprobs": {"tokens": out, "token_logprobs": [-0.1] * len(out)},
                }
            ],
            "usage": {
                "prompt_tokens": len(words),
                "completion_tokens": len(out),
                "total_tokens": len(words) + len(out),
            },
        }
        if body.get("logprobs") and self.fault not in ("noids", "badids"):
            reply["choices"][0]["logprobs"]["content"] = self._probs(out)
        if self.fault != "notimings":
            reply["timings"] = {"cache_n": reused, "prompt_n": len(words) - reused, "predicted_n": len(out)}
        if self.fault == "rootrestored":
            # splice-engine-door managed reply: a measured root restore.
            reply["timings"].update({"restored": True, "root_n": 3, "root_restore_ms": 1.5})
        if self.fault == "badids":
            reply["token_ids"] = "boom"
        elif self.fault == "doorids":
            reply["choices"][0]["token_ids"] = list(range(len(out)))
        elif self.fault == "logids":
            # a real llama.cpp reply: no token_ids field, ids only inside
            # logprobs.content — and only when the request asked for them
            if body.get("logprobs"):
                reply["choices"][0]["logprobs"] = {
                    "content": [
                        {"id": i, "token": t, "logprob": -0.1,
                         "top_logprobs": [{"id": i, "logprob": -0.1}]}
                        for i, t in enumerate(out)
                    ]
                }
        elif self.fault != "noids":
            reply["token_ids"] = list(range(len(out)))
        return reply

    @staticmethod
    def _probs(words: Sequence[str]) -> list[dict[str, Any]]:
        return [{"id": token_id(word), "token": f" {word}", "logprob": -0.1,
                 "top_logprobs": [{"id": token_id(word), "logprob": -0.1}]} for word in words]

    def native_complete(self, body: Mapping[str, Any]) -> dict[str, Any]:
        """llama.cpp native /completion: same internals, native reply shape
        (content/tokens/timings, no choices); tokens only when asked."""
        r = self.complete(body)
        reply: dict[str, Any] = {
            "content": r["choices"][0]["text"], "stop": True, "truncated": False,
            # real llama.cpp: stop_type carries the reason, stop stays true
            "stop_type": self.stop_type,
            "tokens_predicted": r["usage"]["completion_tokens"],
            "tokens_evaluated": r["usage"]["prompt_tokens"],
        }
        if "timings" in r:
            reply["timings"] = r["timings"]
        words = r["choices"][0]["text"].split()
        if body.get("return_tokens") and isinstance(r.get("token_ids"), list):
            reply["tokens"] = [token_id(word) for word in words]
        if body.get("n_probs"):
            reply["completion_probabilities"] = self._probs(words)
        if self.cut_character:
            reply["content"] = "\ufffd"
        return reply

    def slot_action(self, slot: int, action: str, body: Mapping[str, Any]) -> dict[str, Any]:
        tokens, origin = self.slots[slot]
        match action:
            case "save":
                data = json.dumps({"tokens": tokens, "origin": origin}).encode()
                (self.save_dir / body["filename"]).write_bytes(data)
                saved = len(tokens) - (2 if self.fault == "save-short" else 0)
                return {"id_slot": slot, "filename": body["filename"], "n_saved": saved, "n_written": len(data)}
            case "restore":
                data = (self.save_dir / body["filename"]).read_bytes()
                state = json.loads(data)
                self.slots[slot] = (state["tokens"], state["origin"])
                read = len(data) - (1 if self.fault == "restore-short" else 0)
                return {
                    "id_slot": slot,
                    "filename": body["filename"],
                    "n_restored": len(state["tokens"]),
                    "n_read": read,
                }
            case "erase":
                if self.erase_hold is not None:
                    self.erase_hold.wait(10)
                self.slots[slot] = ([], self.numerics)
                return {"id_slot": slot, "n_erased": len(tokens)}
        raise AssertionError(f"unknown slot action {action}")

    def server(self) -> ThreadingHTTPServer:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    if fake.healthy:
                        self._send(200, {"object": "list", "data": [{"id": fake.name, "object": "model"}]})
                    else:
                        self._send(503, {"error": {"code": 503, "message": "Loading model"}})
                elif self.path == "/v1/health":
                    self._send(200 if fake.healthy else 503, {"engine": fake.name, "model": fake.name})
                elif self.path == "/health" and fake.health_endpoint:
                    self._send(200 if fake.healthy else 503, {"status": "ok"})
                else:
                    self._send(404, {"error": {"code": 404, "message": "File Not Found"}})

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                url = urllib.parse.urlsplit(self.path)
                fake.last_path = url.path
                if url.path == "/v1/decode":
                    remote = body["prefill"] is not None
                    fake.log.append((fake.name, "decode", {"remote": remote}))
                    if remote and fake.fault == "handoff-502":
                        self._send(502, {"error": "prefill unavailable"})
                    else:
                        self._send(200, {"path": "remote" if remote else "local", "tokens": [7]})
                    return
                if url.path == "/detokenize":
                    self._send(200, {"content": " ".join(words_of(body["tokens"]))})
                    return
                if url.path == "/tokenize":
                    fake.tokenized += 1
                    if fake.fault == "tokenize-error":
                        self.send_error(500, "tokenize failed")
                    elif fake.fault == "tokenize-nolist":
                        self._send(200, {})
                    else:
                        self._send(200, {"tokens": [token_id(word) for word in body["content"].split()]})
                    return
                if url.path == "/v1/chat/completions":
                    reply = fake.complete({**body, "prompt": body["messages"][-1]["content"]})
                    reply["choices"][0]["message"] = {"role": "assistant", "content": reply["choices"][0].pop("text")}
                    self._send(200, reply, cut=fake.fault == "complete-cut")
                    return
                action = ("complete" if url.path in ("/v1/completions", "/completion")
                          else urllib.parse.parse_qs(url.query)["action"][0])
                fake.log.append((fake.name, action, {key: body[key] for key in LOGGED if key in body}))
                if fake.fault == f"{action}-dies":
                    fake.healthy = False
                if fake.fault in (f"{action}-error", f"{action}-dies") or (
                    action == "complete" and fake.fault == "completions-404"
                ):
                    self.send_error(404 if fake.fault == "completions-404" else 500, f"{action} failed")
                elif action == "complete":
                    reply = fake.native_complete(body) if url.path == "/completion" else fake.complete(body)
                    self._send(200, reply, cut=fake.fault == "complete-cut")
                else:
                    reply = fake.slot_action(int(url.path.rsplit("/", 1)[1]), action, body)
                    self._send(200, reply, cut=fake.fault == f"{action}-cut")

            def _send(self, status: int, payload: Mapping[str, Any], cut: bool = False) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data[:-1] if cut else data)

            def log_message(self, format: str, *args: object) -> None:
                pass

        return QuietServer(("127.0.0.1", 0), Handler)


@contextmanager
def serving(server: socketserver.TCPServer) -> Generator[str, None, None]:
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def call(url: str, body: Any) -> tuple[int, dict[str, Any]]:
    data = body if isinstance(body, bytes) else json.dumps(body).encode()
    request = urllib.request.Request(
        f"{url}/v1/completions", data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


@dataclass
class Lab:
    root: Path
    stack: ExitStack
    log: list[tuple[str, str, dict[str, Any]]]
    engines: dict[str, FakeLlama]
    urls: dict[str, str]
    relay: str | None = None

    def router(
        self, slot_dirs: Mapping[str, Path | None] | None = None, specs: Mapping[str, Mapping[str, Any]] | None = None,
        cache_mib: float | None = None,
    ) -> tuple[Router, str]:
        """Every engine shares root/slots unless `slot_dirs` says otherwise; `specs` overrides route entries."""
        dirs = {name: self.root / "slots" for name in self.engines} | dict(slot_dirs or {})
        engines = {
            name: {"url": self.urls[name], "model": f"qwen-{name}", "slot_dir": str(path) if path else None}
            | dict((specs or {}).get(name, {}))
            for name, path in dirs.items()
        }
        route = self.root / "route.json"
        route.write_text(json.dumps({"plan": "plan.json", "ledger": "ledger", "engines": engines}))
        router = load_router(route, conversation_cache_mib=cache_mib)
        return router, self.stack.enter_context(serving(make_server(router, "127.0.0.1", 0)))

    def activate(self, label: str = XKV) -> None:
        """Records a passing parity receipt for a split, as `parity` through the router would."""
        receipt = ParityReceipt(
            mode=label,
            fingerprint=identity_fingerprint(self.root / "identity.json"),
            passed=True,
            reasons=(),
            prompts=(),
            max_new_tokens=8,
            repeats=2,
            max_logprob_delta_limit=None,
            created_at="2026-12-08T00:00:00+00:00",
            tool_version="test",
        )
        ParityLedger(self.root / "ledger").record(receipt)

    def parity(self, router_url: str, label: str = XKV) -> int:
        return main(
            [
                *("parity", "--reference", self.urls["apple"], "--reference-model", "qwen-apple"),
                *("--candidate", router_url, "--candidate-model", label, "--mode", label),
                *("--identity", str(self.root / "identity.json"), "--ledger", str(self.root / "ledger")),
                *("--max-new-tokens", "8"),
            ]
        )


@pytest.fixture
def lab(tmp_path: Path) -> Iterator[Lab]:
    (tmp_path / "plan.json").write_text(json.dumps(PLAN))
    (tmp_path / "identity.json").write_text(json.dumps({"prefill": "b60 llama.cpp", "decode": "apple llama.cpp"}))
    (tmp_path / "slots").mkdir()
    log: list[tuple[str, str, dict[str, Any]]] = []
    with ExitStack() as stack:
        engines = {name: FakeLlama(name, tmp_path / "slots", log) for name in ("apple", "b60")}
        urls = {name: stack.enter_context(serving(fake.server())) for name, fake in engines.items()}
        yield Lab(tmp_path, stack, log, engines, urls)


def test_a_split_routes_once_it_passes_parity_through_the_router(lab, capsys):
    _, url = lab.router()
    request = {"model": AUTO, "prompt": PROMPT, "max_tokens": 8}
    status, reply = call(url, request)
    assert (status, reply["model"], reply["composer"]["gated"]) == (200, "single:apple", [XKV])
    assert f"{SPEC}: SpecFabric has no executor" in reply["composer"]["unavailable"]

    assert lab.parity(url) == 0
    capsys.readouterr()
    lab.log.clear()
    status, reply = call(url, request)

    assert (status, reply["model"], reply["composer"]["forced"]) == (200, XKV, False)
    assert lab.log == [
        ("b60", "complete", {"model": "qwen-b60", "max_tokens": 1, "id_slot": 0}),
        ("b60", "save", {}),
        ("apple", "restore", {}),
        ("apple", "complete", {"model": "qwen-apple", "max_tokens": 8, "id_slot": 0, "cache_prompt": True}),
        ("apple", "erase", {}),
    ]
    stages = reply["composer"]["stages"]
    assert (stages["kv_tokens"], stages["kv_reused_tokens"]) == (WORDS, WORDS - 1)
    assert reply["choices"][0]["logprobs"]["tokens"] == tokens_for("qwen3-4b", PROMPT, 8)
    assert list((lab.root / "slots").iterdir()) == []


@pytest.mark.parametrize("fields", [{"prompt": list(range(WORDS))}, {"prompt": PROMPT, "return_tokens": True}])
def test_a_split_runs_once_when_the_engines_answer_native_completions(lab, fields):
    """llama.cpp's native /completion reply has tokens_evaluated and no usage block."""
    lab.activate()
    _, url = lab.router()
    status, reply = call(url, {**fields, "max_tokens": 8})
    assert (status, reply["model"], reply["composer"].get("fallback")) == (200, XKV, None)
    stages = reply["composer"]["stages"]
    assert (stages["kv_tokens"], stages["kv_reused_tokens"]) == (WORDS, WORDS - 1)
    assert [(name, action) for name, action, _ in lab.log] == [
        ("b60", "complete"), ("b60", "save"), ("apple", "restore"), ("apple", "complete"), ("apple", "erase"),
    ]


GREEDY = {"max_tokens": 8, "temperature": 0}


@pytest.mark.parametrize("prompt", [PROMPT, [token_id(word) for word in PROMPT.split()]], ids=["text", "ids"])
@pytest.mark.parametrize("extra", [{}, {"return_tokens": True}, {"logprobs": 2}, {"max_tokens": 1}], ids=str)
def test_a_greedy_split_answers_exactly_as_the_decode_engine_alone(lab, prompt, extra):
    """One token computed in a batch of its own rounds differently, so no engine may recompute a restored token."""
    for engine in lab.engines.values():
        engine.batch_rounding = True
    _, url = lab.router()
    body = {**GREEDY, "prompt": prompt, **extra}
    _, alone = call(url, {**body, "model": "single:apple"})
    status, split = call(url, {**body, "model": XKV})
    assert (status, split["model"]) == (200, XKV)
    assert split["choices"][0]["text"] == alone["choices"][0]["text"]
    assert split["choices"][0]["finish_reason"] == alone["choices"][0]["finish_reason"]
    assert split["usage"] == {"prompt_tokens": WORDS, "completion_tokens": body["max_tokens"],
                              "total_tokens": WORDS + body["max_tokens"]}
    out = [token_id(word) for word in tokens_for("qwen3-4b", PROMPT, body["max_tokens"])]
    if "return_tokens" in extra:
        assert split["token_ids"] == alone["token_ids"] == out
    if "logprobs" in extra:
        assert [entry["id"] for entry in split["choices"][0]["logprobs"]["content"]] == out
    if body["max_tokens"] > 1:
        assert split["composer"]["stages"]["kv_reused_tokens"] == WORDS


def test_a_greedy_split_decodes_after_the_prefill_servers_first_token(lab):
    _, url = lab.router()
    call(url, {**GREEDY, "model": XKV, "prompt": PROMPT})
    asked = [fields for _, action, fields in lab.log if action == "complete"]
    assert [fields["max_tokens"] for fields in asked] == [1, 7]
    first = token_id(tokens_for("qwen3-4b", PROMPT, 1)[0])
    assert lab.engines["apple"].last_prompt == [*(token_id(word) for word in PROMPT.split()), first]


def test_an_answer_that_ends_at_its_first_token_is_not_decoded_further(lab):
    lab.engines["b60"].stop_type = "eos"
    _, url = lab.router()
    status, reply = call(url, {**GREEDY, "model": XKV, "prompt": PROMPT, "return_tokens": True})
    assert (status, reply["choices"][0]["finish_reason"], len(reply["token_ids"])) == (200, "stop", 1)
    assert reply["composer"]["stages"]["kv_reused_tokens"] == WORDS


@pytest.mark.parametrize("prompt", [PROMPT, [token_id(PROMPT.split()[0])]], ids=["text", "one-id"])
@pytest.mark.parametrize(("max_tokens", "stop_type", "finish_reason"), [(1, "limit", "length"), (8, "eos", "stop")])
def test_a_terminal_first_token_needs_no_slot_rewind(lab, monkeypatch, prompt, max_tokens, stop_type, finish_reason):
    common_prefix = _common_prefix

    def non_rewindable_prefix(cached, words):
        held = common_prefix(cached, words)
        # LFM2 rolls back to a checkpoint with no reusable cells when forced to drop the last cell.
        return 0 if held == len(words) else held

    monkeypatch.setitem(globals(), "_common_prefix", non_rewindable_prefix)
    lab.engines["b60"].stop_type = stop_type
    _, url = lab.router()
    status, reply = call(
        url, {**GREEDY, "max_tokens": max_tokens, "model": XKV, "prompt": prompt, "return_tokens": True},
    )

    assert status == 200, reply
    first = tokens_for("qwen3-4b", prompt, 1)[0]
    assert reply["token_ids"] == [token_id(first)]
    assert reply["choices"][0]["text"] == f" {first}"
    assert reply["choices"][0]["finish_reason"] == finish_reason
    assert reply["usage"]["completion_tokens"] == 1
    assert reply["composer"]["stages"]["kv_reused_tokens"] == len(words_of(prompt))
    assert [fields["max_tokens"] for _, action, fields in lab.log if action == "complete"] == [1, 1]


@pytest.mark.parametrize("extra", [{"temperature": 0.7}, {"stop": ["x"]}, {"grammar": "g"}, {"repeat_penalty": 1.1}],
                         ids=str)
def test_a_split_that_cannot_resume_sends_the_whole_request_to_the_decode_engine(lab, extra):
    _, url = lab.router()
    status, _ = call(url, {**GREEDY, "model": XKV, "prompt": PROMPT, **extra})
    assert status == 200
    assert [fields["max_tokens"] for _, action, fields in lab.log if action == "complete"] == [1, 8]
    assert lab.engines["apple"].last_prompt == PROMPT


def test_a_character_split_across_the_handoff_is_joined_from_its_tokens(lab):
    lab.engines["b60"].cut_character = True
    _, url = lab.router()
    _, reply = call(url, {**GREEDY, "model": XKV, "prompt": PROMPT})
    assert reply["choices"][0]["text"].split() == tokens_for("qwen3-4b", PROMPT, 8)


def test_a_prefill_server_that_hides_its_first_token_fails_the_split(lab):
    lab.engines["b60"].fault = "noids"
    _, url = lab.router()
    status, reply = call(url, {**GREEDY, "model": XKV, "prompt": PROMPT})
    assert status == 502 and "did not return its first token" in json.dumps(reply)


@pytest.mark.parametrize("fields", [
    pytest.param({}, id="missing"),
    pytest.param({"tokens": "0123456"}, id="not-a-list"),
    pytest.param({"tokens": [False] * 7}, id="invalid-id"),
    pytest.param({"tokens": [0] * 6}, id="count-mismatch"),
    pytest.param({"tokens": [0] * 7, "tokens_predicted": 7.0}, id="invalid-count"),
])
def test_a_decode_server_that_returns_bad_token_ids_fails_the_split(lab, monkeypatch, fields):
    apple = lab.engines["apple"]
    apple.fault = "noids"
    complete = apple.native_complete
    monkeypatch.setattr(apple, "native_complete", lambda body: complete(body) | fields)
    _, url = lab.router()
    status, reply = call(url, {**GREEDY, "model": XKV, "prompt": PROMPT})
    assert status == 502, reply
    assert "decode server returned invalid token ids" in reply["error"]["message"]


def test_a_split_that_changes_the_output_fails_parity_and_stays_gated(lab, capsys):
    lab.engines["b60"].numerics = "b60 rounding"
    _, url = lab.router()
    assert lab.parity(url) == 1
    capsys.readouterr()
    status, reply = call(url, {"prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"], reply["composer"]["gated"]) == (200, "single:apple", [XKV])


def test_the_decode_server_keeps_no_kv_state_another_engine_computed(lab):
    lab.engines["b60"].numerics = "b60 rounding"
    apple = lab.engines["apple"]
    apple.slots = apple.slots[:1]  # --parallel 1: every request lands in slot 0, the slot the split restores into
    _, url = lab.router()
    assert call(url, {"model": XKV, "prompt": PROMPT, "max_tokens": 8})[0] == 200
    direct = post_json(
        f"{lab.urls['apple']}/v1/completions", {"prompt": PROMPT, "max_tokens": 8, "cache_prompt": True}, 5
    )
    assert direct["timings"]["cache_n"] == 0
    assert direct["choices"][0]["logprobs"]["tokens"] == tokens_for("qwen3-4b", PROMPT, 8)


@pytest.mark.parametrize(
    ("engine", "fault", "error", "single"),
    [
        ("apple", "restore-error", "restore failed", "apple"),
        ("b60", "save-short", f"saved {WORDS - 2} tokens for a {WORDS}-token prompt", "apple"),
        ("apple", "restore-short", "did not read back", "apple"),
        ("apple", "restore-dies", "restore failed", "b60"),
        ("b60", "complete-cut", "IncompleteRead", "apple"),
    ],
)
def test_a_failed_handoff_falls_back_to_the_best_healthy_single_engine(lab, engine, fault, error, single):
    lab.activate()
    lab.engines[engine].fault = fault
    _, url = lab.router()
    status, reply = call(url, {"prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"], reply["composer"]["planned"]) == (200, f"single:{single}", XKV)
    assert reply["composer"]["fallback"]["from"] == XKV
    assert error in reply["composer"]["fallback"]["error"]
    completion = (single, "complete", {"model": f"qwen-{single}", "max_tokens": 8})
    assert lab.log[-2:] == [("apple", "erase", {}), completion]
    assert list((lab.root / "slots").iterdir()) == []


@pytest.mark.parametrize(
    ("engine", "fault", "model", "error", "calls"),
    [
        (
            "b60",
            "save-error",
            XKV,
            f"{XKV} failed: HTTPError",
            [("b60", "complete"), ("b60", "save"), ("apple", "erase")],
        ),
        ("apple", "complete-error", "single:apple", "single:apple failed", [("apple", "complete")]),
    ],
)
def test_a_forced_split_or_a_single_engine_reports_its_failure_without_retrying(
    lab, engine, fault, model, error, calls
):
    lab.engines[engine].fault = fault
    _, url = lab.router()
    status, reply = call(url, {"model": model, "prompt": PROMPT, "max_tokens": 8})
    assert status == 502 and reply["error"]["message"].startswith(error)
    assert [(name, action) for name, action, _ in lab.log] == calls


def test_unhealthy_engines_leave_the_plan(lab):
    lab.activate()
    lab.engines["apple"].healthy = False
    _, url = lab.router()
    status, reply = call(url, {"prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"]) == (200, "single:b60")
    assert f"{XKV}: apple not healthy" in reply["composer"]["unavailable"]
    assert call(url, {"model": "single:apple", "prompt": PROMPT}) == (
        503,
        {"error": {"code": 503, "message": "single:apple: apple not healthy"}},
    )
    lab.engines["b60"].healthy = False
    assert call(url, {"prompt": PROMPT}) == (503, {"error": {"code": 503, "message": "no engine is healthy"}})


def test_an_engine_without_a_health_endpoint_counts_healthy_by_v1_models(lab):
    """Ollama 404s /health but answers /v1/models — the discovery health contract."""
    lab.engines["apple"].health_endpoint = False
    _, url = lab.router()
    status, reply = call(url, {"model": "single:apple", "prompt": PROMPT, "max_tokens": 8})
    assert status == 200 and reply["model"] == "single:apple"
    lab.engines["apple"].healthy = False
    status, reply = call(url, {"model": "single:apple", "prompt": PROMPT})
    assert status == 503


def test_a_split_routes_only_through_a_slot_directory_both_servers_share(lab):
    lab.activate()
    _, url = lab.router(slot_dirs={"apple": None})
    status, reply = call(url, {"prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"]) == (200, "single:apple")
    gap = f"{XKV}: no shared slot directory or slot relay joins its engines"
    assert gap in reply["composer"]["unavailable"]
    assert call(url, {"model": XKV, "prompt": PROMPT}) == (503, {"error": {"code": 503, "message": gap}})


def test_the_router_must_see_the_slot_file_the_server_saved(lab):
    lab.activate()
    elsewhere = lab.root / "elsewhere"
    elsewhere.mkdir()
    _, url = lab.router(slot_dirs={"apple": elsewhere, "b60": elsewhere})
    status, reply = call(url, {"prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"]) == (200, "single:apple")
    assert "--slot-save-path" in reply["composer"]["fallback"]["error"]


@pytest.mark.parametrize(
    ("body", "status", "message"),
    [
        ({"model": "gpt-4", "prompt": PROMPT}, 404, "unknown model 'gpt-4'"),
        ({"prompt": PROMPT, "stream": True}, 400, "streaming"),
        ({"prompt": []}, 400, "prompt must be one string or a non-empty array"),
        ({"prompt": [1, "x"]}, 400, "prompt must be one string or a non-empty array"),
        ({"prompt": [1, True]}, 400, "prompt must be one string or a non-empty array"),
        ({"prompt": [1, -1]}, 400, "prompt must be one string or a non-empty array"),
        ({"prompt": [1, 2**32]}, 400, "prompt must be one string or a non-empty array"),
        ({"prompt": PROMPT, "max_tokens": 0}, 400, "max_tokens"),
        ({"prompt": PROMPT, "max_tokens": True}, 400, "max_tokens"),
        ({"prompt": PROMPT, "n_predict": 8}, 400, "n_predict"),
        ({"prompt": PROMPT, "model": 7}, 400, "model must be a string"),
        (b"{not json", 400, "not JSON"),
        ([PROMPT], 400, "JSON object"),
    ],
)
def test_requests_the_router_cannot_plan_are_refused(lab, body, status, message):
    _, url = lab.router()
    code, reply = call(url, body)
    assert code == status and message in reply["error"]["message"]
    assert lab.log == []


def test_the_router_lists_composer_and_every_mode(lab):
    _, url = lab.router()
    with urllib.request.urlopen(f"{url}/v1/models", timeout=5) as response:
        models = json.loads(response.read())
    assert [model["id"] for model in models["data"]] == [
        AUTO, "single:apple", "single:b60", XKV, SPEC, "qwen-apple", "qwen-b60"]
    # Without a handoff block the chat path forwards by model: a missing model is
    # a client error (400) and an unknown one has no engine (404).
    with pytest.raises(urllib.error.HTTPError, match="400"):
        urllib.request.urlopen(f"{url}/v1/chat/completions", data=b"{}", timeout=5)
    with pytest.raises(urllib.error.HTTPError, match="404"):
        urllib.request.urlopen(f"{url}/v1/chat/completions",
                               data=json.dumps({"model": "nobody"}).encode(), timeout=5)


class WatchedLock:
    """A lock that records when a caller has to wait for it."""

    def __init__(self) -> None:
        self.lock, self.contended = threading.Lock(), threading.Event()

    def acquire(self, blocking: bool = True) -> bool:
        if self.lock.acquire(blocking=False):
            return True
        if blocking:
            self.contended.set()
        return self.lock.acquire(blocking=blocking)

    def release(self) -> None:
        self.lock.release()

    def __enter__(self) -> None:
        self.acquire()

    def __exit__(self, *exc: object) -> None:
        self.release()


def test_a_split_waits_until_its_engines_are_free(lab):
    router, url = lab.router()
    watched = WatchedLock()
    cast(dict[str, Any], router._locks)["apple"] = watched
    apple = lab.engines["apple"]
    apple.hold = threading.Event()
    with ThreadPoolExecutor(2) as pool:
        single = pool.submit(call, url, {"model": "single:apple", "prompt": PROMPT, "max_tokens": 8})
        assert apple.entered.wait(10)
        split = pool.submit(call, url, {"model": XKV, "prompt": PROMPT, "max_tokens": 8})
        assert watched.contended.wait(10)
        assert [name for name, _, _ in lab.log] == ["apple"]
        apple.hold.set()
        assert (single.result()[0], split.result()[0]) == (200, 200)
    assert [(name, action) for name, action, _ in lab.log] == [
        ("apple", "complete"),
        ("b60", "complete"),
        ("b60", "save"),
        ("apple", "restore"),
        ("apple", "complete"),
        ("apple", "erase"),
    ]


def test_every_planned_engine_needs_a_server(lab):
    with pytest.raises(ValueError, match=r"no endpoint: \['b60'\]"):
        Router(load_modes(lab.root / "plan.json"), {"apple": Endpoint("http://x", "m")}, ParityLedger(lab.root))


def test_a_plan_with_no_healthy_single_engine_refuses_requests(lab):
    splits = [(mode, fp) for mode, fp in load_modes(lab.root / "plan.json") if not isinstance(mode, Single)]
    endpoints = {name: Endpoint(lab.urls[name], f"qwen-{name}", lab.root / "slots") for name in lab.urls}
    router = Router(splits, endpoints, ParityLedger(lab.root / "ledger"))
    with pytest.raises(RouteError, match="no single engine can run") as refused:
        router.decide(WORDS, 8, AUTO, set(lab.urls))
    assert refused.value.status == 503


@pytest.mark.parametrize(("fault", "reused"), [("nocache", 0), ("notimings", None)])
def test_a_split_whose_decode_did_not_reuse_the_moved_state_never_passes(lab, capsys, fault, reused):
    lab.engines["apple"].fault = fault
    _, url = lab.router()
    with pytest.raises(urllib.error.HTTPError, match="502"):
        lab.parity(url)
    capsys.readouterr()
    assert ParityLedger(lab.root / "ledger").active_fingerprints() == set()
    lab.activate()
    status, reply = call(url, {"prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"]) == (200, "single:apple")
    error = f"ValueError: the decode reused {reused} of its {WORDS} prompt tokens from the restored slot"
    assert reply["composer"]["fallback"]["error"] == error


def test_a_one_token_prompt_has_no_state_to_reuse_so_its_split_falls_back(lab):
    lab.activate()
    _, url = lab.router()
    status, reply = call(url, {"prompt": "Hello", "max_tokens": 8})
    assert (status, reply["model"], reply["composer"]["planned"]) == (200, "single:apple", XKV)
    assert "reused 0 of its 1 prompt tokens" in reply["composer"]["fallback"]["error"]


def test_tokenizing_asks_a_forced_modes_engine_first_and_skips_one_that_cannot_answer(lab):
    apple, b60 = lab.engines["apple"], lab.engines["b60"]
    apple.fault = "tokenize-error"
    _, url = lab.router()
    status, reply = call(url, {"model": "single:b60", "prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"], apple.tokenized, b60.tokenized) == (200, "single:b60", 0, 1)
    status, reply = call(url, {"prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"], reply["composer"]["prompt_tokens"]) == (200, "single:apple", WORDS)
    assert (apple.tokenized, b60.tokenized) == (1, 2)
    b60.fault = "tokenize-nolist"
    status, reply = call(url, {"prompt": PROMPT})
    # OpenAI-only engines (Ollama, MLX-only) never answer /tokenize, so when every
    # healthy engine fails the planner falls back to a chars/4 estimate.
    assert (status, reply["composer"]["prompt_tokens"]) == (200, max(1, len(PROMPT) // 4))


def test_a_chat_only_engine_serves_through_the_chat_completions_shim(lab):
    """oMLX-class engines answer /v1/chat/completions but 404 /v1/completions; the door reshapes the call."""
    apple = lab.engines["apple"]
    apple.fault = "completions-404"
    _, url = lab.router()
    status, reply = call(url, {"model": "single:apple", "prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"]) == (200, "single:apple")
    assert reply["choices"][0]["text"]


def test_a_backend_model_alias_routes_to_its_engine(lab):
    """A Strata-style backend advertises a short alias next to the canonical
    id; route.json "aliases" (the same key the native door reads) must route
    and advertise it while the wire model stays canonical."""
    _, url = lab.router(specs={"apple": {"aliases": ["qwen4-35b-a3b"]}})
    status, reply = call(url, {"model": "qwen4-35b-a3b", "prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"]) == (200, "single:apple")
    # The alias routes, but the wire id stays the backend's canonical model
    # (wB on #231: never forward an alias as if it were a distinct model).
    completes = [entry for entry in lab.log if entry[0] == "apple" and entry[1] == "complete"]
    assert any(c[2].get("model") == "qwen-apple" for c in completes)
    assert not any(c[2].get("model") == "qwen4-35b-a3b" for c in completes)
    with urllib.request.urlopen(f"{url}/v1/models", timeout=10) as response:
        ids = {entry["id"] for entry in json.loads(response.read())["data"]}
    assert "qwen4-35b-a3b" in ids


def test_an_unknown_model_still_404s_with_aliases_configured(lab):
    _, url = lab.router(specs={"apple": {"aliases": ["qwen4-35b-a3b"]}})
    status, reply = call(url, {"model": "qwen4-35b-a3b-zzz", "prompt": PROMPT, "max_tokens": 8})
    assert status == 404 and "unknown model" in reply["error"]["message"]


@pytest.mark.parametrize("fault", ["erase-error", "erase-cut"])
def test_a_failed_erase_quarantines_the_decode_engine_until_an_erase_succeeds(lab, fault):
    lab.activate()
    apple = lab.engines["apple"]
    apple.fault = fault
    router, url = lab.router()
    status, reply = call(url, {"prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"]) == (200, "single:b60")
    assert "the erase of slot 0 on apple failed" in reply["composer"]["fallback"]["error"]
    quarantined = "single:apple: apple quarantined: an erase of its slot failed"
    status, reply = call(url, {"prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"]) == (200, "single:b60") and quarantined in reply["composer"]["unavailable"]
    assert call(url, {"model": "single:apple", "prompt": PROMPT}) == (
        503,
        {"error": {"code": 503, "message": quarantined}},
    )
    apple.fault = None
    router._retries["apple"].join(10)  # a retry that the requests above started may still be running
    router._healthy_engines()  # starts a retry now that erases work, unless the last one already succeeded
    router._retries["apple"].join(10)
    status, reply = call(url, {"prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"]) == (200, XKV)


def test_an_erase_retry_runs_beside_requests_and_ends_the_quarantine(lab):
    apple = lab.engines["apple"]
    apple.fault = "erase-error"
    router, url = lab.router()
    assert call(url, {"model": XKV, "prompt": PROMPT, "max_tokens": 8})[0] == 502
    apple.fault, apple.erase_hold = None, threading.Event()
    try:
        status, reply = call(url, {"model": "single:b60", "prompt": PROMPT, "max_tokens": 8})
        retry = router._retries["apple"]
        assert (status, reply["model"], retry.is_alive()) == (200, "single:b60", True)
        assert call(url, {"model": "single:b60", "prompt": PROMPT, "max_tokens": 8})[0] == 200
        assert router._retries["apple"] is retry  # one retry at a time
    finally:
        apple.erase_hold.set()
    router._retries["apple"].join(10)
    assert call(url, {"model": "single:apple", "prompt": PROMPT, "max_tokens": 8})[0] == 200


def test_an_erase_that_hangs_fails_at_its_deadline_and_keeps_the_quarantine(lab, monkeypatch):
    monkeypatch.setattr(router_module, "ERASE_TIMEOUT_S", 0.2)
    apple = lab.engines["apple"]
    apple.erase_hold = threading.Event()
    router, url = lab.router()
    try:
        status, reply = call(url, {"model": XKV, "prompt": PROMPT, "max_tokens": 8})
        assert status == 502 and "the erase of slot 0 on apple failed" in reply["error"]["message"]
        router._healthy_engines()
        router._retries["apple"].join(5)
        assert not router._retries["apple"].is_alive()
        assert call(url, {"model": "single:apple", "prompt": PROMPT})[0] == 503
    finally:
        apple.erase_hold.set()


def test_a_request_planned_before_a_quarantine_never_reaches_the_engine(lab):
    router, url = lab.router()
    watched = WatchedLock()
    cast(dict[str, Any], router._locks)["apple"] = watched
    apple = lab.engines["apple"]
    apple.hold = threading.Event()
    with ThreadPoolExecutor(2) as pool:
        split = pool.submit(call, url, {"model": XKV, "prompt": PROMPT, "max_tokens": 8})
        assert apple.entered.wait(10)
        single = pool.submit(call, url, {"model": "single:apple", "prompt": PROMPT, "max_tokens": 8})
        assert watched.contended.wait(10)
        apple.fault = "erase-error"
        apple.hold.set()
        assert split.result()[0] == 502
        status, reply = single.result()
    assert status == 502 and "apple quarantined" in reply["error"]["message"]
    assert [(name, action) for name, action, _ in lab.log].count(("apple", "complete")) == 1


REMOTE = "xkv:spark->apple via lan"
REMOTE_PLAN = {
    "model": PLAN["model"],
    "engines": {
        "apple": {"prefill_s": [0, 0.0032, 0], "decode_s": [0.044, 0]},
        "spark": {"prefill_s": [0, 0.0002, 0], "decode_s": [0.015, 0]},
    },
    "links": {"lan": {"rtt_s": 0.0005, "Bps": 2.8e8}},
    "modes": [
        {"type": "single", "engine": "apple"},
        {"type": "single", "engine": "spark"},
        {
            "type": "xkv",
            "prefill": "spark",
            "decode": "apple",
            "link": "lan",
            "layer_pipelined": False,
            "handoff_s": 0,
            "identity": "identity.json",
        },
    ],
}


@pytest.fixture
def remote(tmp_path: Path) -> Iterator[Lab]:
    """The M1 Max server on the router's host, and a GB10 server on another host whose slot relay serves its slots."""
    (tmp_path / "plan.json").write_text(json.dumps(REMOTE_PLAN))
    (tmp_path / "identity.json").write_text(json.dumps({"prefill": "spark llama.cpp", "decode": "apple llama.cpp"}))
    (tmp_path / "slots").mkdir()
    (tmp_path / "spark-slots").mkdir()
    log: list[tuple[str, str, dict[str, Any]]] = []
    with ExitStack() as stack:
        engines = {
            "apple": FakeLlama("apple", tmp_path / "slots", log),
            "spark": FakeLlama("spark", tmp_path / "spark-slots", log),
        }
        urls = {name: stack.enter_context(serving(fake.server())) for name, fake in engines.items()}
        relay = stack.enter_context(serving(make_relay(tmp_path / "spark-slots", "127.0.0.1", 0)))
        yield Lab(tmp_path, stack, log, engines, urls, relay)


def spark(lab: Lab, relay: str | None = None, roles: Sequence[str] = ("prefill",)) -> dict[str, dict[str, Any]]:
    return {"spark": {"slot_dir": None, "relay": relay or lab.relay, "roles": list(roles)}}


def test_a_prefill_only_engine_lends_its_prefill_to_another_host_through_the_relay(remote, capsys):
    _, url = remote.router(specs=spark(remote))
    status, reply = call(url, {"prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"], reply["composer"]["gated"]) == (200, "single:apple", [REMOTE])
    assert "single:spark: spark has no decode role" in reply["composer"]["unavailable"]

    assert remote.parity(url, REMOTE) == 0
    capsys.readouterr()
    remote.log.clear()
    status, reply = call(url, {"prompt": PROMPT, "max_tokens": 8})

    assert (status, reply["model"]) == (200, REMOTE)
    assert remote.log == [
        ("spark", "complete", {"model": "qwen-spark", "max_tokens": 1, "id_slot": 0}),
        ("spark", "save", {}),
        ("apple", "restore", {}),
        ("apple", "complete", {"model": "qwen-apple", "max_tokens": 8, "id_slot": 0, "cache_prompt": True}),
        ("apple", "erase", {}),
    ]
    stages = reply["composer"]["stages"]
    assert stages["kv_reused_tokens"] == WORDS - 1 and stages["transfer_s"] >= 0
    assert [*(remote.root / "slots").iterdir(), *(remote.root / "spark-slots").iterdir()] == []


def test_an_engine_with_both_roles_takes_the_whole_request_when_it_is_fastest(remote):
    remote.activate(REMOTE)
    _, url = remote.router(specs=spark(remote, roles=("prefill", "decode")))
    status, reply = call(url, {"prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"]) == (200, "single:spark")


@pytest.mark.parametrize(
    "specs",
    [
        {"spark": {"slot_dir": None, "roles": ["prefill"]}},
        {"spark": {"slot_dir": None, "relay": "http://127.0.0.1:9", "roles": ["prefill"]}, "apple": {"slot_dir": None}},
    ],
    ids=["no relay", "no decode slot_dir"],
)
def test_a_split_across_hosts_needs_a_relay_and_a_decode_slot_dir(remote, specs):
    remote.activate(REMOTE)
    _, url = remote.router(specs=specs)
    status, reply = call(url, {"prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"]) == (200, "single:apple")
    assert f"{REMOTE}: no shared slot directory or slot relay joins its engines" in reply["composer"]["unavailable"]


def _closed_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _wrong_length_relay(slot_dir: Path, extra: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        """extra < 0: promises the whole slot file and sends all but its last bytes. extra > 0: sends the file and
        extra more bytes with no Content-Length, so only the router's size check can stop it."""

        def do_GET(self) -> None:
            data = (slot_dir / self.path.removeprefix("/slots/")).read_bytes()
            self.send_response(200)
            if extra < 0:
                self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data[:extra] if extra < 0 else data + b"x" * extra)
            self.close_connection = True

        def log_message(self, format: str, *args: object) -> None:
            pass

    return QuietServer(("127.0.0.1", 0), Handler)


class NotHttp(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        self.request.recv(65536)
        self.request.sendall(b"garbage\r\n\r\n")


@pytest.mark.parametrize(
    ("relay", "error"),
    [("refused", "Connection refused"), ("short", "of the"), ("long", "more than the"),
     ("not-http", "slot relay transfer")],
)
def test_a_failed_transfer_falls_back_to_the_best_single_engine(remote, relay, error):
    remote.activate(REMOTE)
    if relay == "refused":
        url = f"http://127.0.0.1:{_closed_port()}"
    elif relay in ("short", "long"):
        extra = -1 if relay == "short" else 1 << 22
        url = remote.stack.enter_context(serving(_wrong_length_relay(remote.root / "spark-slots", extra)))
    else:
        url = remote.stack.enter_context(serving(socketserver.ThreadingTCPServer(("127.0.0.1", 0), NotHttp)))
    _, router_url = remote.router(specs=spark(remote, relay=url))
    status, reply = call(router_url, {"prompt": PROMPT, "max_tokens": 8})
    assert (status, reply["model"], reply["composer"]["planned"]) == (200, "single:apple", REMOTE)
    assert error in reply["composer"]["fallback"]["error"]
    assert list((remote.root / "slots").iterdir()) == []


def test_the_relay_serves_only_composer_slot_files_once_and_sweeps_stale_ones(tmp_path):
    name = f"composer-{'a' * 32}.bin"
    (tmp_path / name).write_bytes(b"state")
    for stale in (f"composer-{'b' * 32}.bin", f"composer-{'b' * 32}.claimed-{'c' * 32}", "composer-keep.bin"):
        (tmp_path / stale).write_bytes(b"old")
        os.utime(tmp_path / stale, (0, time.time() - STALE_S - 1))
    (tmp_path / "keep.bin").write_bytes(b"other")
    with serving(make_relay(tmp_path, "127.0.0.1", 0)) as relay:
        with urllib.request.urlopen(f"{relay}/slots/{name}", timeout=5) as response:
            assert response.read() == b"state"
        for path in (f"/slots/{name}", "/slots/keep.bin", "/slots/../keep.bin", "/keep.bin"):
            with pytest.raises(urllib.error.HTTPError, match="404"):
                urllib.request.urlopen(f"{relay}{path}", timeout=5)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["composer-keep.bin", "keep.bin"]


def test_relay_returns_404_if_claim_disappears_before_open(tmp_path, monkeypatch):
    slot = tmp_path / f"composer-{'a' * 32}.bin"
    slot.write_bytes(b"state")
    rename = Path.rename

    def claim_then_sweep(self, target):
        rename(self, target)
        target.unlink()

    monkeypatch.setattr(Path, "rename", claim_then_sweep)
    with serving(make_relay(tmp_path, "127.0.0.1", 0)) as relay, pytest.raises(urllib.error.HTTPError, match="404"):
        urllib.request.urlopen(f"{relay}/slots/{slot.name}", timeout=5)
    assert not list(tmp_path.iterdir())


def test_two_requests_for_one_slot_file_send_it_once(tmp_path, monkeypatch):
    name = f"composer-{'d' * 32}.bin"
    (tmp_path / name).write_bytes(b"state")
    both_ready = threading.Barrier(2, timeout=5)
    rename, real_open, unlink = Path.rename, Path.open, Path.unlink
    opened = {}

    def claim(self, target):
        both_ready.wait()
        return rename(self, target)

    def track_open(self, *args, **kwargs):
        file = real_open(self, *args, **kwargs)
        if self.parent == tmp_path:
            opened[self] = file
        return file

    def windows_unlink(self, *args, **kwargs):
        if self in opened and not opened[self].closed:
            raise PermissionError("Windows cannot unlink an open file")
        return unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "rename", claim)
    monkeypatch.setattr(Path, "open", track_open)
    monkeypatch.setattr(Path, "unlink", windows_unlink)
    with serving(make_relay(tmp_path, "127.0.0.1", 0)) as relay:

        def fetch(_: int) -> tuple[int, bytes]:
            try:
                with urllib.request.urlopen(f"{relay}/slots/{name}", timeout=5) as response:
                    return response.status, response.read()
            except urllib.error.HTTPError as error:
                return error.code, b""

        with ThreadPoolExecutor(2) as pool:
            results = sorted(pool.map(fetch, range(2)))
    assert results == [(200, b"state"), (404, b"")]
    assert len(opened) == 1 and ".claimed-" in next(iter(opened)).name
    assert not list(tmp_path.iterdir())


def test_the_relay_answers_only_loopback_and_allowed_peers(tmp_path, capsys):
    name = f"composer-{'c' * 32}.bin"
    (tmp_path / name).write_bytes(b"state")
    assert main(["slot-relay", str(tmp_path), "--bind", "0.0.0.0", "--port", "0"]) == 2
    assert "needs an allowed peer" in capsys.readouterr().err
    server = make_relay(tmp_path, "127.0.0.1", 0, ["192.0.2.7"])
    accept, peer = server.get_request, ["192.0.2.8"]
    server.get_request = lambda: (accept()[0], (peer[0], 1))  # type: ignore[method-assign]
    with serving(server) as relay:
        with pytest.raises(urllib.error.HTTPError, match="403"):
            urllib.request.urlopen(f"{relay}/slots/{name}", timeout=5)
        peer[0] = "192.0.2.7"
        with urllib.request.urlopen(f"{relay}/slots/{name}", timeout=5) as response:
            assert response.read() == b"state"


@pytest.mark.parametrize(
    "roles", [[], ["train"], ["prefill", "detokenize"], {"prefill": False, "decode": False}, "prefill", [["prefill"]]]
)
def test_a_route_file_refuses_unknown_roles(remote, roles):
    with pytest.raises(ValueError, match="roles must be"):
        remote.router(specs={"spark": {"roles": roles}})


def _route_with_flag(lab: Lab, flag: bool) -> Path:
    """A route file like Lab.router() builds, plus the specfabric_executor flag."""
    engines = {
        name: {"url": lab.urls[name], "model": f"qwen-{name}", "slot_dir": str(lab.root / "slots")}
        for name in lab.engines
    }
    route = lab.root / "route.json"
    route.write_text(json.dumps(
        {"plan": "plan.json", "ledger": "ledger", "engines": engines, "specfabric_executor": flag}
    ))
    return route


def test_the_route_file_flag_ungates_specfabric_for_an_external_executor(lab):
    route = _route_with_flag(lab, True)
    router = load_router(route)
    with serving(make_server(router, "127.0.0.1", 0)) as url:
        status, reply = call(url, {"model": SPEC, "prompt": PROMPT, "max_tokens": 8, "decide_only": True})
    assert status == 200
    assert (reply["mode"], reply["forced"]) == (SPEC, True)
    assert reply["specfabric"] == {
        "draft": {"engine": "b60", "url": lab.urls["b60"]},
        "target": {"engine": "apple", "url": lab.urls["apple"]},
    }
    assert reply["endpoints"] == {"b60": lab.urls["b60"], "apple": lab.urls["apple"]}
    # a decision query never runs an engine
    assert lab.log == []


def test_a_forced_specfabric_mode_still_needs_an_executor(lab):
    route = _route_with_flag(lab, False)
    router = load_router(route)
    with serving(make_server(router, "127.0.0.1", 0)) as url:
        status, reply = call(url, {"model": SPEC, "prompt": PROMPT, "max_tokens": 8, "decide_only": True})
    assert status == 503
    assert "SpecFabric has no executor" in reply["error"]["message"]


def test_a_decide_only_auto_pick_reports_endpoints_without_running_them(lab):
    route = _route_with_flag(lab, True)
    router = load_router(route)
    with serving(make_server(router, "127.0.0.1", 0)) as url:
        status, reply = call(url, {"model": AUTO, "prompt": PROMPT, "max_tokens": 8, "decide_only": True})
    assert status == 200
    assert reply["mode"] in router.modes
    assert reply["forced"] is False
    assert set(reply["endpoints"]).issubset({"apple", "b60"})
    assert all(url.startswith("http://") for url in reply["endpoints"].values())
    assert lab.log == []


XKV_BRIDGE = Path(__file__).resolve().parents[2] / "xkv-bridge"


def _xkv_python() -> list[str]:
    """Run xkv in a subprocess, preferring installed dependencies over uv resolution."""
    venv = XKV_BRIDGE / ".venv" / "bin" / "python"
    if venv.is_file():
        return [str(venv)]
    if importlib.util.find_spec("numpy") is not None:
        return [sys.executable]
    if shutil.which("uv"):
        return ["uv", "run", "--project", str(XKV_BRIDGE), "python"]
    pytest.skip("xkv-bridge has no .venv and uv is not on PATH for its dependencies")


def _offload_proof(prefill: str, decode: str) -> dict:
    """Exact fake pair. The hash is sha256(b'fake-xkv-weights'), the same bytes fake_xkv.py emits."""
    digest = "246826bfa93e7216843331994fa40d5b2ff28c7fb9baef84a2df8603720e0643"
    weight = {"scheme": "float", "type": "BF16", "content_hash": digest}
    return {
        "pair": {
            "prefill_model_id": prefill,
            "decode_model_id": decode,
            "prefill_weight": weight,
            "decode_weight": weight,
            "state_abi": {
                "n_layer": 2, "n_head_kv": 2, "head_dim": 8, "head_dim_v": 8,
                "rope_style": "split_half", "k_encoding": "f16", "v_encoding": "f16",
                "state_shapes": {},
            },
        },
        "verification": {
            "weight_identity": "content-hash", "tokens_equal": True, "state_equal": True,
            "recurrent_equal": True, "continuation_equal": True, "layout": "identity",
            "requantized": False, "kl_tolerance": 0,
        },
        "measured": {
            "source": "live-client", "prompt_lo": 1, "prompt_hi": 4096,
            "pfast_s": 0.01, "export_s": 0.01, "wire_s": 0.01, "import_s": 0.01,
            "dfast_s": 0.01, "queue_s": 0.0, "overlap_s": 0.0, "ta_s": 30.0, "tb_s": 30.0,
        },
    }


@contextmanager
def _xkv_proc(role: str, report: Path, *allowed: str, proof: Path | None = None,
              poison_digest: bool = False) -> Generator[str, None, None]:
    """xkv-bridge's tests/fake_xkv.py as a subprocess: prints `PORT <n>` once bound; yields `host:port` for
    the prefill node or an http:// URL for the decode service."""
    env = dict(os.environ, PYTHONPATH=str(XKV_BRIDGE) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    if proof is not None:
        env["XKV_OFFLOAD_PROOF"] = str(proof)
    cmd = [*_xkv_python(), str(XKV_BRIDGE / "tests" / "fake_xkv.py"), role, str(report), *allowed]
    if poison_digest:
        cmd.append("--poison-digest")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE, text=True, env=env,
        start_new_session=True,  # the fixture spawns children; kill the group
    )
    try:
        ready, _, _ = select.select([proc.stdout], [], [], 120)
        line = proc.stdout.readline().split() if ready else []
        if len(line) != 2 or line[0] != "PORT":
            proc.kill()
            proc.wait()
            pytest.fail(f"fake_xkv {role} did not report a port: {line} then {proc.stdout.read()!r}")
        port = int(line[1])
        yield f"127.0.0.1:{port}" if role == "node" else f"http://127.0.0.1:{port}"
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), 15)
        except (ProcessLookupError, PermissionError):
            proc.kill()
        proc.wait()


@pytest.fixture
def patient_health(monkeypatch):
    """Real xkv subprocesses on a loaded runner can stall past the router's 1 s health deadline."""
    monkeypatch.setattr(router_module, "HEALTH_TIMEOUT_S", 30.0)


@pytest.mark.usefixtures("patient_health")
def test_xkv_handoff_moves_kv_over_the_canonical_wire(tmp_path):
    """A cross-engine xkv mode must really run xkv-bridge: a subprocess prefill node answers node.fetch's
    REQUEST by streaming real XKV frames through transport.send, the decode endpoint is a real xkv.service
    whose engine reports the received wire.Sequence, and the router validates the echoed descriptor through
    the canonical `xkv/desc.py describe` subprocess. The lane boundary forbids importing xkv here, so the
    whole exchange crosses real processes and sockets. Skips where xkv-bridge (a sibling checkout) is absent."""
    if not (XKV_BRIDGE / "xkv" / "desc.py").is_file() or not (XKV_BRIDGE / "tests" / "fake_xkv.py").is_file():
        pytest.skip("xkv-bridge sibling checkout missing (xkv/desc.py + tests/fake_xkv.py)")
    n_head, head_dim = 2, 8
    plan = dict(PLAN)
    plan["modes"] = [
        {"type": "single", "engine": "apple"},
        {"type": "xkv", "prefill": "b60", "decode": "apple", "link": "shm",
         "layer_pipelined": False, "handoff_s": 0},
    ]
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    modes = load_modes(tmp_path / "plan.json")
    report = tmp_path / "service-report.json"
    proof = _offload_proof("fake-model", "fake-model")
    proof_path = tmp_path / "proof.json"
    proof_path.write_text(json.dumps(proof))
    with ExitStack() as stack:
        node_addr = stack.enter_context(_xkv_proc("node", tmp_path / "node-report.json"))
        svc_url = stack.enter_context(_xkv_proc("service", report, node_addr, proof=proof_path))
        prefill = FakeLlama("b60", tmp_path / "slots", [])
        prefill_url = stack.enter_context(serving(prefill.server()))
        router = Router(
            modes,
            {
                "b60": Endpoint(prefill_url, "fake-model", prefill_node=node_addr),
                "apple": Endpoint(svc_url, "fake-model", xkv=True, offload_proof=proof),
            },
            ParityLedger(tmp_path / "ledger"),
        )
        mode = next(m for m, _ in modes if isinstance(m, XKVBridge))
        body = {"prompt": PROMPT, "max_tokens": 3, "model": mode.label}
        reply = router.complete(body)
        stages = reply["composer"]["stages"]
        assert reply["content"] == "77 5 6"
        route = tmp_path / "route.json"
        route.write_text(json.dumps({"plan": "plan.json", "ledger": "ledger", "engines": {
            "b60": {"url": prefill_url, "model": "fake-model", "prefill_node": node_addr, "prefix_tokens": 8},
            "apple": {"url": svc_url, "model": "fake-model", "xkv": True, "offload_proof": "proof.json"},
        }}))
        router = load_router(route)
        cold = router.complete(body)
        warm = router.complete(body)
        assert cold["composer"]["stages"]["xkv_prefix_hit"] is False
        assert warm["composer"]["stages"]["xkv_prefix_hit"] is True
        assert warm["xkv"]["kv_bytes"] < cold["xkv"]["kv_bytes"]
        assert warm["tokens"] == cold["tokens"] == reply["tokens"]
        from hccomposer.splice_server import Splice

        checked = Splice(router).complete({**body, "parity": True})
        assert checked["splice"]["parity"] == {
            "baseline": "single:apple", "checked": True, "match": False, "tokens": 3}
        assert router.complete({**body, "decide_only": True})["mode"] == mode.label
        router.endpoints["b60"] = Endpoint(prefill_url, "fake-model")
        with pytest.raises(RouteError, match="prefill_node"):
            router.complete(body)

    # the service really fetched the KV: its engine saw the received wire.Sequence, not a re-prefill
    seen = json.loads(report.read_text())
    assert (seen["desc"]["n_layer"], seen["desc"]["next_token"]) == (2, 77)
    assert seen["k0_shape"] == [n_head, WORDS, head_dim]
    assert seen["kv_pairs"] == 2
    assert reply["xkv"]["path"] == "remote" and reply["tokens"] == [77, 5, 6]
    assert reply["usage"] == {"prompt_tokens": WORDS, "completion_tokens": 3}
    assert stages["kv_layers"] == 2 and stages["kv_bytes"] > 0 and stages["xkv_admitted"] is True


@pytest.mark.usefixtures("patient_health")
def test_xkv_delta_handoffs_miss_hit_change_evict_and_fall_back_on_a_bad_digest(tmp_path):
    """Repeated compulsory handoffs through Router.complete(): the same prompt IDs re-transfer
    only the tail, changed IDs are a miss, publishing a new prefix evicts the held snapshot,
    and a receiver that claims a digest it does not hold falls back cleanly to the full
    transfer and reseeds, so the claim never poisons the next handoff. kv_bytes is the
    descriptor-negotiated stream size (its head embeds timing floats, so assert order, not
    equality); the real per-fetch rx_bytes are unit-tested in xkv-bridge's test_delta_prefix."""
    if not (XKV_BRIDGE / "xkv" / "desc.py").is_file() or not (XKV_BRIDGE / "tests" / "fake_xkv.py").is_file():
        pytest.skip("xkv-bridge sibling checkout missing (xkv/desc.py + tests/fake_xkv.py)")
    plan = dict(PLAN)
    plan["modes"] = [
        {"type": "single", "engine": "apple"},
        {"type": "xkv", "prefill": "b60", "decode": "apple", "link": "shm",
         "layer_pipelined": False, "handoff_s": 0},
    ]
    (tmp_path / "plan.json").write_text(json.dumps(plan))
    modes = load_modes(tmp_path / "plan.json")
    proof = _offload_proof("fake-model", "fake-model")
    proof_path = tmp_path / "proof.json"
    proof_path.write_text(json.dumps(proof))
    with ExitStack() as stack:
        node_addr = stack.enter_context(_xkv_proc("node", tmp_path / "node-report.json"))
        svc_url = stack.enter_context(
            _xkv_proc("service", tmp_path / "service-report.json", node_addr, proof=proof_path))
        liar_url = stack.enter_context(
            _xkv_proc("service", tmp_path / "liar-report.json", node_addr, poison_digest=True, proof=proof_path))
        prefill = FakeLlama("b60", tmp_path / "slots", [])
        prefill_url = stack.enter_context(serving(prefill.server()))
        endpoints = {
            "b60": Endpoint(prefill_url, "fake-model", prefill_node=node_addr, prefix_tokens=8),
            "apple": Endpoint(svc_url, "fake-model", xkv=True, offload_proof=proof),
        }
        router = Router(modes, endpoints, ParityLedger(tmp_path / "ledger"))
        mode = next(m for m, _ in modes if isinstance(m, XKVBridge))
        body = {"prompt": PROMPT, "max_tokens": 3, "model": mode.label}

        cold = router.complete(body)
        assert cold["composer"]["stages"]["xkv_prefix_hit"] is False
        warm = router.complete(body)
        assert warm["composer"]["stages"]["xkv_prefix_hit"] is True
        assert 0 < warm["xkv"]["kv_bytes"] < cold["xkv"]["kv_bytes"]

        # a prompt whose 3-token prefix digest cannot match the held 8-token digest is a
        # changed-ID miss: no held prefix validates, so the whole stream re-crosses
        changed = router.complete({**body, "prompt": " ".join(PROMPT.split()[:3])})
        assert changed["composer"]["stages"]["xkv_prefix_hit"] is False
        assert changed["xkv"]["kv_bytes"] > 0 and changed["tokens"] == cold["tokens"]

        # the receiver holds a small LRU of snapshots per prefill node: a burst of
        # distinct prefixes evicts the deep one, so PROMPT still hits but only on a
        # shallower stem - it republishes the deep prefix and hits fully again
        for count in (7, 6, 5, 4):
            churn = router.complete({**body, "prompt": " ".join(PROMPT.split()[:count])})
            assert churn["composer"]["stages"]["xkv_prefix_hit"] is True
        evicted = router.complete(body)
        assert evicted["composer"]["stages"]["xkv_prefix_hit"] is True
        assert evicted["xkv"]["kv_bytes"] > warm["xkv"]["kv_bytes"]
        deep = router.complete(body)
        assert deep["composer"]["stages"]["xkv_prefix_hit"] is True
        assert deep["xkv"]["kv_bytes"] < evicted["xkv"]["kv_bytes"]

        # a receiver that claims a digest it does not hold: clean full-transfer fallback,
        # then the reseeded cache hits again
        liar = Router(modes, {**endpoints, "apple": Endpoint(liar_url, "fake-model", xkv=True, offload_proof=proof)},
                      ParityLedger(tmp_path / "ledger2"))
        bad = liar.complete(body)
        assert bad["composer"]["stages"]["xkv_prefix_hit"] is False
        assert bad["xkv"]["kv_bytes"] > warm["xkv"]["kv_bytes"] and bad["tokens"] == cold["tokens"]
        assert liar.complete(body)["composer"]["stages"]["xkv_prefix_hit"] is True


@pytest.mark.parametrize(("fault", "detail"), [("handoff-502", "prefill unavailable"), (None, "descriptor")])
def test_xkv_service_failure_retries_local_only_in_auto(lab, fault, detail):
    lab.activate()
    lab.engines["apple"].fault = fault
    proof = _offload_proof("qwen-b60", "qwen-apple")
    router, _ = lab.router(specs={
        "apple": {"xkv": True, "offload_proof": proof},
        "b60": {"prefill_node": "127.0.0.1:9876"},
    })
    body = {"prompt": PROMPT, "max_tokens": 8}
    with pytest.raises(RouteError, match=detail) as forced:
        router.complete({**body, "model": XKV})
    assert forced.value.status == 502
    reply = router.complete(body)
    assert reply["composer"]["mode"] == "single:apple"
    assert reply["composer"]["fallback"]["from"] == XKV
    assert detail in reply["composer"]["fallback"]["error"]
    assert reply["tokens"] == [7]
    assert [item["remote"] for _, action, item in lab.log if action == "decode"] == [True, True, False]


def test_an_unverified_xkv_pair_is_not_admitted(lab):
    lab.activate()
    router, _ = lab.router(specs={"apple": {"xkv": True}, "b60": {"prefill_node": "127.0.0.1:9"}})
    body = {"prompt": PROMPT, "max_tokens": 8}
    reply = router.complete(body)
    assert reply["composer"]["mode"] == "single:apple"
    assert any("unverified pair" in item for item in reply["composer"]["unavailable"])
    assert not any(item.get("remote") for _, action, item in lab.log if action == "decode")
    with pytest.raises(RouteError, match="unverified pair") as forced:
        router.complete({**body, "model": XKV})
    assert forced.value.status == 503
    assert not any(item.get("remote") for _, action, item in lab.log if action == "decode")


def test_a_label_only_proof_does_not_admit_the_pair(lab):
    lab.activate()
    proof = _offload_proof("qwen-b60", "qwen-apple")
    proof["verification"]["weight_identity"] = "label"
    router, _ = lab.router(specs={
        "apple": {"xkv": True, "offload_proof": proof},
        "b60": {"prefill_node": "127.0.0.1:9"},
    })
    with pytest.raises(RouteError, match="content hash") as forced:
        router.complete({"prompt": PROMPT, "max_tokens": 8, "model": XKV})
    assert forced.value.status == 503
    assert not any(action == "decode" for _, action, _ in lab.log)


def test_xkv_handoff_rejects_a_service_that_echoes_no_descriptor(tmp_path):
    """A reply without the wire descriptor never crossed the canonical path; the router must fail it."""
    reply = {"path": "remote", "tokens": [1], "timings": {}}
    with pytest.raises(RouteError, match="descriptor"):
        router_module._xkv_desc(reply)


def test_resolve_host_never_calls_dns_for_literals(monkeypatch):
    from hccomposer import service as service_module

    calls: list[str] = []
    monkeypatch.setattr(
        service_module.socket, "gethostbyname", lambda name: calls.append(name) or "203.0.113.9"
    )
    cache: dict[str, str | None] = {}
    assert service_module._resolve_host("127.0.0.1", cache) == "127.0.0.1"
    assert service_module._resolve_host("localhost", cache) == "127.0.0.1"
    assert service_module._resolve_host("192.0.2.3", cache) == "192.0.2.3"
    assert calls == []
    assert service_module._resolve_host("peer-x", cache) == "203.0.113.9"
    assert service_module._resolve_host("peer-x", cache) == "203.0.113.9"
    assert calls == ["peer-x"]


def test_auto_single_retries_another_engine(lab):
    lab.engines['apple'].fault = 'complete-error'
    _, url = lab.router()
    status, reply = call(url, {'prompt': PROMPT, 'max_tokens': 8})
    assert status == 200 and reply['model'] == 'single:b60'
    assert reply['composer']['fallback']['from'] == 'single:apple'


def test_named_model_never_fails_over_to_another_model(lab):
    lab.activate()
    lab.engines['apple'].fault = 'restore-dies'
    _, url = lab.router()
    status, _ = call(url, {'prompt': PROMPT, 'max_tokens': 8, 'model': 'qwen-apple'})
    assert status == 503
    assert not any(name == 'b60' and action == 'complete' and args.get('max_tokens') == 8
                   for name, action, args in lab.log)


IDS = [11, 22, 33, 44, 55]


def test_a_qwen4_reasoning_effort_change_on_a_warm_session_drops_the_radix_prefix(lab, capsys):
    """Qwen4 renders the reasoning effort into the leading system turn (token 9):
    a mid-session change rewrites that token and invalidates the whole retained
    radix KV prefix, so the router warns, drops the warm lease (no false hit)
    and re-pins the new effort."""
    router, url = lab.router()
    body = {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3,
            "reasoning_effort": "high"}
    _, first = call(url, body)
    assert first["timings"]["lease_new"] == 1
    assert "reasoning_effort_repin" not in first["composer"]
    _, warm = call(url, body)
    assert warm["timings"]["lease_new"] == 0
    assert warm["timings"]["root_epoch"] == first["timings"]["root_epoch"]
    assert "reasoning_effort_repin" not in warm["composer"]
    capsys.readouterr()

    _, changed = call(url, {**body, "reasoning_effort": "low"})
    assert changed["composer"]["reasoning_effort_repin"] == {"from": "high", "to": "low"}
    assert changed["timings"]["lease_new"] == 1
    assert changed["timings"]["root_epoch"] != first["timings"]["root_epoch"]
    warn = capsys.readouterr().err
    assert "reasoning_effort high -> low" in warn and "token 9" in warn and "radix KV prefix" in warn
    # the new effort is pinned: the same level is warm again
    _, low = call(url, {**body, "reasoning_effort": "low"})
    assert low["timings"]["lease_new"] == 0
    assert low["timings"]["root_epoch"] == changed["timings"]["root_epoch"]
    assert "reasoning_effort_repin" not in low["composer"]
    assert router.metrics()["kv_prefix_cache"]["requests"] == 4


def test_reasoning_effort_aliases_and_chat_template_kwargs_share_one_pin(lab):
    """The chat door's aliases (none->off, medium->high) and the
    chat_template_kwargs form pin to the same level; an unset effort is no change."""
    _, url = lab.router()
    body = {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3}
    _, first = call(url, {**body, "reasoning_effort": "medium"})
    assert first["timings"]["lease_new"] == 1
    for same in ({"reasoning_effort": "high"},
                 {"chat_template_kwargs": {"reasoning_effort": "high"}},
                 {}):
        _, reply = call(url, {**body, **same})
        assert reply["timings"]["lease_new"] == 0
        assert "reasoning_effort_repin" not in reply["composer"]
    _, changed = call(url, {**body, "chat_template_kwargs": {"reasoning_effort": "none"}})
    assert changed["composer"]["reasoning_effort_repin"] == {"from": "high", "to": "off"}
    _, off = call(url, {**body, "chat_template_kwargs": {"enable_thinking": False}})
    assert off["timings"]["lease_new"] == 0
    assert "reasoning_effort_repin" not in off["composer"]


def test_an_effort_change_on_a_cold_session_is_not_a_repin(lab, capsys):
    """No warm lease to invalidate: the new effort is pinned quietly."""
    router, url = lab.router()
    body = {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3,
            "reasoning_effort": "high"}
    call(url, body)
    router.drop_root("jobA")
    capsys.readouterr()
    _, second = call(url, {**body, "reasoning_effort": "low"})
    assert second["timings"]["lease_new"] == 1
    assert "reasoning_effort_repin" not in second["composer"]
    assert capsys.readouterr().err == ""


def test_an_effort_change_drops_only_the_changing_sessions_leases(lab):
    """Only the session whose effort moved loses its warm leases."""
    _, url = lab.router()
    base = {"prompt": IDS, "max_tokens": 4, "root_prefix": 3, "reasoning_effort": "high"}
    call(url, {**base, "session": "jobA"})
    _, b1 = call(url, {**base, "session": "jobB"})
    _, a2 = call(url, {**base, "session": "jobA", "reasoning_effort": "xhigh"})
    assert a2["composer"]["reasoning_effort_repin"] == {"from": "high", "to": "xhigh"}
    _, b2 = call(url, {**base, "session": "jobB"})
    assert b2["timings"]["lease_new"] == 0
    assert b2["timings"]["root_epoch"] == b1["timings"]["root_epoch"]


def test_a_blank_reasoning_effort_is_refused_on_a_root_lease(lab):
    _, url = lab.router()
    status, _ = call(url, {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3,
                           "reasoning_effort": "  "})
    assert status == 400


def test_v1_completions_accepts_a_raw_id_prompt(lab):
    """Agent contract: prompt:[int] in; raw ids + timings out, verbatim to the engine."""
    _, url = lab.router()
    status, reply = call(url, {
        "prompt": IDS, "max_tokens": 4, "temperature": 0,
        "return_tokens": True, "cache_prompt": False,
    })
    assert status == 200
    assert reply["choices"][0]["token_ids"] == reply["token_ids"]
    assert reply["choices"][0]["finish_reason"] in ("stop", "length")
    timings = reply["timings"]
    assert timings["prompt_n"] == len(IDS) and timings["cache_n"] == 0
    # No session -> no lease: the whole retention field family stays absent;
    # fabricated evidence (restored_n, root_restore_ms) is never invented.
    assert {"root_epoch", "lease_new", "root_n", "fills"} & timings.keys() == set()
    assert "root_restore_ms" not in timings and "restored_n" not in timings
    # The array reaches the engine verbatim - no detok/retok round trip.
    served = reply["model"].split(":", 1)[-1]
    assert lab.engines[served].last_prompt == IDS


def test_root_and_forwarded_prompt_use_the_same_snapshot(lab, monkeypatch):
    router, _ = lab.router()
    expected = [0, 2**32 - 1, *IDS]
    prompt = expected.copy()
    healthy = router._healthy_engines

    def probe():
        prompt[0] = 99
        return healthy()

    monkeypatch.setattr(router, "_healthy_engines", probe)
    reply = router.complete({"prompt": prompt, "session": "jobA", "root_prefix": 3, "model": "single:apple"})
    assert reply["timings"]["root_n"] == 3
    assert lab.engines["apple"].last_prompt == expected


def test_a_root_lease_counts_one_fill_per_session_root(lab):
    """Same session + same causal prefix across waves: one fill, stable epoch."""
    _, url = lab.router()
    body = {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3}
    _, first = call(url, body)
    _, second = call(url, body)
    assert first["timings"]["fills"] == 1
    assert second["timings"]["fills"] == 0
    assert second["timings"]["root_epoch"] == first["timings"]["root_epoch"]


def test_a_root_lease_pins_the_owner_engine(lab):
    """A retained root sends suffix work to its owner, not the planner's pick."""
    _, url = lab.router()
    body = {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3,
            "model": "single:apple"}
    _, first = call(url, body)
    assert first["model"] == "single:apple"
    _, second = call(url, {**body, "model": "composer"})
    assert second["model"] == "single:apple"
    assert second["timings"]["fills"] == 0


def test_grouped_prefix_is_hashed_once_even_on_engine_fallback(lab, monkeypatch):
    router, _ = lab.router()
    hashed = []
    digest = router_module._root_digest

    def track(ids, group_id=None):
        hashed.append((tuple(ids), group_id))
        return digest(ids, group_id)

    monkeypatch.setattr(router_module, "_root_digest", track)
    body = {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3, "group_id": "g1"}
    first = router.complete({**body, "model": "single:apple"})
    lab.engines["apple"].fault = "complete-error"
    second = router.complete(body)
    assert second["model"] == "single:b60"
    assert second["timings"]["root_epoch"] != first["timings"]["root_epoch"]
    assert hashed == [(tuple(IDS[:3]), "g1")] * 2


def test_a_stale_root_generation_is_rejected_after_invalidation(lab):
    """An invalidated lease never validates: the next call re-fills under a new epoch."""
    _router, url = lab.router()
    body = {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3,
            "model": "single:apple"}
    _, first = call(url, body)
    epoch = first["timings"]["root_epoch"]
    lab.engines["apple"].fault = "complete-error"
    _, second = call(url, {**body, "model": "composer"})
    assert second["model"] == "single:b60"
    assert second["timings"]["fills"] == 1
    assert second["timings"]["root_epoch"] != epoch


def test_a_dropped_root_lease_refills_with_a_new_generation(lab):
    """Cancel/drop rotates the lease; physical reuse is still honest."""
    router, url = lab.router()
    body = {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3}
    _, first = call(url, body)
    epoch = first["timings"]["root_epoch"]
    router.drop_root("jobA")
    _, second = call(url, body)
    # New lease, new epoch (lease_new=1): retention metadata rotated.
    assert second["timings"]["lease_new"] == 1
    assert second["timings"]["root_epoch"] != epoch
    # fills is a MEASURED refill: the engine's slot still held the root rows
    # (cache_prompt reuse), so no physical refill happened this call.
    assert second["timings"]["fills"] == 0


def test_a_managed_endpoint_gets_the_root_lease_verbatim(lab):
    """splice-engine-door: session/root_prefix/root_epoch ride /v1/completions
    with the raw id array - never the native /completion shortcut - and a
    measured restore surfaces as restored_n plus the real restore ms."""
    _, url = lab.router(specs={"apple": {"managed": True}})
    body = {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3,
            "model": "single:apple"}
    _, first = call(url, body)
    lab.engines["apple"].fault = "rootrestored"
    _, second = call(url, body)
    sent = [e for e in lab.log if e[0] == "apple" and e[1] == "complete"]
    assert sent[-1][2]["session"] == "jobA"
    assert sent[-1][2]["root_prefix"] == 3
    assert sent[-1][2]["root_epoch"] == first["timings"]["root_epoch"]
    assert lab.engines["apple"].last_path == "/v1/completions"
    assert lab.engines["apple"].last_prompt == IDS
    timings = second["timings"]
    assert timings["restored_n"] == 3 and timings["root_restore_ms"] == 1.5
    assert timings["root_epoch"] == first["timings"]["root_epoch"]
    # A root that consumes the whole prompt leaves no unseen suffix: 400,
    # never an engine round-trip.
    status, _ = call(url, {**body, "root_prefix": len(IDS)})
    assert status == 400


def test_an_unmanaged_endpoint_never_sees_lease_keys(lab):
    """Without managed:true the router strips session/root_* before the engine call."""
    _, url = lab.router()
    body = {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3,
            "model": "single:apple"}
    call(url, body)
    sent = [e for e in lab.log if e[0] == "apple" and e[1] == "complete"]
    assert "session" not in sent[-1][2] and "root_prefix" not in sent[-1][2]


def _acquire(router, session, ids, engine="apple", group_id=None):
    lease, fills, parked = router._root_lease(_RootPrefix(session, ids, group_id), engine)
    router._release_root(lease)
    return lease, fills, parked


def test_dead_suffix_evicted_before_live_roots(lab):
    """Rule 1: a root orphaned by a session's context rewrite dies first."""
    router, _ = lab.router()
    router._max_roots = 4
    _acquire(router, "sA", [1, 2, 3, 4, 5])
    _acquire(router, "sB", [9, 9, 9, 9])
    # sA rewrites its context: the new root forks from the old at index 1.
    _acquire(router, "sA", [1, 7, 7, 7, 7, 7])
    dead = [lease for lease in router._roots.values() if lease.dead]
    assert len(dead) == 1 and dead[0].root_ids == (1, 2, 3, 4, 5)
    # Budget pressure: the next insert evicts the dead branch, never a live root.
    router._max_roots = 3
    _acquire(router, "sC", [4, 4])
    held = {lease.root_ids for lease in router._roots.values()}
    assert held == {(9, 9, 9, 9), (1, 7, 7, 7, 7, 7), (4, 4)}


def test_revisit_gap_ranks_in_request_count_not_time(lab):
    """Rule 2: eviction picks the largest interleaved-request revisit gap."""
    router, _ = lab.router()
    router._max_roots = 2
    _acquire(router, "sA", [1, 1, 1])
    _acquire(router, "sB", [2, 2, 2])
    # Revisit A: its gap resets; B now holds the largest gap regardless of elapsed time.
    _acquire(router, "sA", [1, 1, 1])
    _acquire(router, "sC", [3, 3, 3])
    held = {lease.session for lease in router._roots.values()}
    assert held == {"sA", "sC"}


def test_duplicate_root_copies_reclaimed_before_unique(lab):
    """Rule 3: two sessions holding one digest lose a copy before any unique root."""
    router, _ = lab.router()
    router._max_roots = 3
    _acquire(router, "sA", [8, 8, 8])
    _acquire(router, "sB", [8, 8, 8])  # same digest, second copy
    _acquire(router, "sC", [5, 5])
    # Insert under pressure: one duplicate copy goes; the unique sC root must survive.
    _acquire(router, "sD", [6, 6])
    survivors = {(lease.session, lease.root_ids) for lease in router._roots.values()}
    assert (("sA", (8, 8, 8)) in survivors) or (("sB", (8, 8, 8)) in survivors)
    assert ("sC", (5, 5)) in survivors and ("sD", (6, 6)) in survivors
    assert len(router._roots) == 3


def test_an_extended_root_keeps_its_ancestor_alive(lab):
    """Forks mark dead; extensions do not - the ancestor stays a live prefix."""
    router, _ = lab.router()
    router._max_roots = 4
    _acquire(router, "sA", [1, 2, 3])
    _acquire(router, "sA", [1, 2, 3, 4, 5])  # extends the first root
    assert not any(lease.dead for lease in router._roots.values())


def _delete(url: str, path: str) -> tuple[int, dict[str, Any]]:
    request = urllib.request.Request(f"{url}{path}", method="DELETE")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_delete_sessions_drops_a_sessions_roots(lab):
    """DELETE /sessions?session=... closes the session's leases; the next
    request re-fills under a new generation."""
    router, url = lab.router()
    body = {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3}
    _, first = call(url, body)
    status, reply = _delete(url, "/sessions?session=jobA")
    assert status == 200
    assert reply["dropped"] == 1 and reply["sessions"] == {"jobA": 1}
    assert not router._roots
    _, second = call(url, body)
    assert second["timings"]["lease_new"] == 1
    assert second["timings"]["root_epoch"] != first["timings"]["root_epoch"]


def test_delete_sessions_keep_tokens_tail_gcs_overlong_roots(lab):
    """keep_tokens=N retains each lease whose root prefix fits in N tokens;
    the tail beyond N is garbage-collected."""
    router, url = lab.router()
    _acquire(router, "jobA", [1, 2, 3])
    _acquire(router, "jobA", [1, 2, 3, 4, 5])
    _acquire(router, "jobB", [9, 9, 9, 9])
    status, reply = _delete(url, "/sessions?session=jobA&keep_tokens=3")
    assert status == 200
    assert reply["dropped"] == 1 and reply["sessions"] == {"jobA": 1}
    assert reply["kv_tokens_used"] == 3 + 4
    held = {(lease.session, lease.root_ids) for lease in router._roots.values()}
    assert held == {("jobA", (1, 2, 3)), ("jobB", (9, 9, 9, 9))}


def test_delete_sessions_without_session_sweeps_all_sessions(lab):
    router, url = lab.router()
    _acquire(router, "jobA", [1, 2, 3])
    _acquire(router, "jobB", [4, 5])
    status, reply = _delete(url, "/sessions")
    assert status == 200
    assert reply["dropped"] == 2 and reply["sessions"] == {"jobA": 1, "jobB": 1}
    assert not router._roots


def test_delete_sessions_on_an_unknown_session_is_a_noop(lab):
    router, url = lab.router()
    _acquire(router, "jobA", [1, 2, 3])
    status, reply = _delete(url, "/sessions?session=ghost")
    assert status == 200 and reply["dropped"] == 0 and len(router._roots) == 1


def test_delete_sessions_rejects_bad_params_and_unknown_paths(lab):
    _, url = lab.router()
    assert _delete(url, "/sessions?keep_tokens=abc")[0] == 400
    assert _delete(url, "/sessions?keep_tokens=-1")[0] == 400
    assert _delete(url, "/sessions?keep_tokens=")[0] == 400
    assert _delete(url, "/sessions?session=")[0] == 400
    assert _delete(url, "/v1/completions")[0] == 404


def test_kv_quota_evicts_under_token_pressure(lab):
    """OECP-1 admission budget: retained root tokens, not just the lease
    count, bound the cache; pressure evicts in the CoRE/APP order."""
    router, _ = lab.router()
    router._kv_quota_tokens = 8
    _acquire(router, "sA", [1, 1, 1, 1])
    _acquire(router, "sB", [2, 2, 2, 2])
    # Revisit sA so sB holds the larger gap: pressure evicts sB first.
    _acquire(router, "sA", [1, 1, 1, 1])
    _acquire(router, "sC", [3, 3, 3, 3])  # 12 > 8: one 4-token victim goes
    held = {(lease.session, lease.root_ids) for lease in router._roots.values()}
    assert held == {("sA", (1, 1, 1, 1)), ("sC", (3, 3, 3, 3))}
    assert router._kv_tokens_used() == 8


def test_kv_quota_refusal_runs_leaseless_when_every_lease_is_held(lab):
    """Never evict an in-flight lease: a request whose admission cannot fit
    the quota runs leaseless rather than kill a live hold."""
    router, _ = lab.router()
    router._kv_quota_tokens = 4
    held_lease, _, _parked = router._root_lease(_RootPrefix("sA", [1, 1, 1, 1]), "apple")  # refcount 1
    lease, fills, _parked = router._root_lease(_RootPrefix("sB", [2, 2]), "apple")
    assert lease is None and fills == 1
    router._release_root(held_lease)


def test_kv_quota_admits_a_root_larger_than_the_budget_leaseless(lab):
    router, _ = lab.router()
    router._kv_quota_tokens = 4
    lease, fills, _parked = router._root_lease(_RootPrefix("sA", [9] * 9), "apple")
    assert lease is None and fills == 1
    assert not router._roots


def test_kv_quota_oversized_refusal_preserves_idle_leases(lab):
    """Regression (#249 review): an oversized root that can never fit must
    refuse BEFORE the eviction loop - the idle lease is not needlessly
    evicted on the way to the same (None, 1) answer."""
    router, _ = lab.router()
    router._kv_quota_tokens = 4
    _acquire(router, "sA", [1, 1, 1, 1])
    lease, fills, _parked = router._root_lease(_RootPrefix("sB", [9] * 9), "apple")
    assert lease is None and fills == 1
    assert {(l.session, l.root_ids) for l in router._roots.values()} == {("sA", (1, 1, 1, 1))}


def test_kv_quota_held_blocked_refusal_preserves_idle_leases(lab):
    """Regression (#249 review): when in-flight held leases plus the new
    root already exceed the quota, idle leases are not evicted before the
    refusal - nothing could have freed enough anyway."""
    router, _ = lab.router()
    router._kv_quota_tokens = 4
    held, _, _parked = router._root_lease(_RootPrefix("sH", [1, 1]), "apple")  # held in-flight, 2 tokens
    _acquire(router, "sI", [2, 2])                       # idle, 2 tokens
    lease, fills, _parked = router._root_lease(_RootPrefix("sB", [3, 3, 3]), "apple")  # held 2 + 3 > 4
    assert lease is None and fills == 1
    assert {(l.session, l.root_ids) for l in router._roots.values()} == {
        ("sH", (1, 1)), ("sI", (2, 2)),
    }
    router._release_root(held)


def test_route_json_kv_quota_tokens_wires_the_router(lab, tmp_path):
    route = tmp_path / "route.json"
    route.write_text(json.dumps({
        "plan": "plan.json", "ledger": "ledger", "kv_quota_tokens": 4096,
        "engines": {name: {"url": lab.urls[name], "model": f"qwen-{name}"}
                    for name in lab.engines},
    }))
    router = load_router(route)
    assert router._kv_quota_tokens == 4096


def test_splice_serve_stateful_route_uses_the_router(tmp_path):
    """`splice serve ROUTE.json` must not exec splice-engine-door when the
    route declares stateful endpoints: the Router owns xkv/slot/specfabric
    modes and their parity gating. Process-level proof: the real CLI binds
    /v1/completions through Router.complete and returns the engine's token
    arrays - a door exec cannot answer model "composer" at all."""
    log: list[tuple[str, str, dict[str, Any]]] = []
    fake = FakeLlama("apple", tmp_path / "slots", log)
    (tmp_path / "slots").mkdir()
    (tmp_path / "ledger").mkdir()
    (tmp_path / "plan.json").write_text(json.dumps({
        "engines": {"apple": {"prefill_s": [0, 0.0032, 0], "decode_s": [0.044, 0]}},
        "links": {},
        "modes": [{"type": "single", "engine": "apple"}],
    }))
    with serving(fake.server()) as url:
        config = tmp_path / "route.json"
        config.write_text(json.dumps({
            "plan": "plan.json",
            "ledger": "ledger",
            "engines": {"apple": {"url": url, "model": "fake-model",
                                  "slot_dir": str(tmp_path / "slots")}},
        }))
        src = Path(router_module.__file__).resolve().parent.parent
        env = dict(os.environ,
                   PYTHONPATH=str(src) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        proc = subprocess.Popen(
            [sys.executable, "-m", "hccomposer.cli", "serve", str(config), "--port", "0"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, env=env,
            start_new_session=True,  # the serve loop; kill the group on exit
        )
        try:
            port = None
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline and port is None:
                if proc.poll() is not None:
                    break
                ready, _, _ = select.select([proc.stderr], [], [], max(0.0, deadline - time.monotonic()))
                if not ready:
                    break
                line = proc.stderr.readline()
                match = re.search(r"127\.0\.0\.1:(\d+)", line)
                if match:
                    port = int(match.group(1))
            assert port is not None, "splice serve did not report its bound port"
            status, reply = call(
                f"http://127.0.0.1:{port}",
                {"model": AUTO, "prompt": PROMPT, "max_tokens": 4},
            )
            assert status == 200
            assert reply["model"] == "single:apple"
            assert reply["choices"][0]["logprobs"]["tokens"] == tokens_for(fake.numerics, PROMPT, 4)
            assert reply["choices"][0]["token_ids"] == list(range(4))
            assert any(name == "apple" and action == "complete" for name, action, _ in log)
        finally:
            try:
                os.killpg(os.getpgid(proc.pid), 15)
            except (ProcessLookupError, PermissionError):
                proc.kill()
            proc.wait()


def test_group_id_salts_the_lease_scope(lab):
    """ArtRL group routing: one session, same root tokens, two groups = two
    independent leases; each group keeps its own epoch and hit pattern."""
    router, url = lab.router()
    body = {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3}
    _, g1a = call(url, {**body, "group_id": "adapter-step-1"})
    _, g1b = call(url, {**body, "group_id": "adapter-step-1"})
    _, g2a = call(url, {**body, "group_id": "adapter-step-2"})
    assert g1a["timings"]["fills"] == 1 and g1b["timings"]["fills"] == 0
    # The rotated group admits its own lease: fresh epoch (lease_new=1).
    assert g2a["timings"]["lease_new"] == 1
    assert g2a["timings"]["root_epoch"] != g1a["timings"]["root_epoch"]
    assert g2a["composer"]["group_id"] == "adapter-step-2"
    # Two salted digests coexist for the session (same boundary is an
    # extension, not a fork, so the older group was not marked dead).
    assert sum(1 for lease in router._roots.values() if lease.session == "jobA") == 2
    # A hot reload that returns to g1 still hits the retained g1 lease.
    _, g1c = call(url, {**body, "group_id": "adapter-step-1"})
    assert g1c["timings"]["fills"] == 0
    assert g1c["timings"]["root_epoch"] == g1a["timings"]["root_epoch"]


def test_group_rotation_leaves_other_sessions_hot(lab):
    """The 92-97% case: one workload's adapter reload cannot flush a
    sibling's cache - ungrouped and same-group leases keep hitting."""
    _, url = lab.router()
    _, first_b = call(url, {"prompt": IDS, "max_tokens": 4, "session": "jobB",
                            "root_prefix": 3, "group_id": "stable"})
    call(url, {"prompt": IDS, "max_tokens": 4, "session": "jobA",
               "root_prefix": 3, "group_id": "v1"})
    # jobA's adapter hot-reloads: the session moves to a new group.
    _, second_a = call(url, {"prompt": IDS, "max_tokens": 4, "session": "jobA",
                             "root_prefix": 3, "group_id": "v2"})
    assert second_a["timings"]["lease_new"] == 1
    # jobB's prefix cache is untouched by jobA's rotation.
    _, second_b = call(url, {"prompt": IDS, "max_tokens": 4, "session": "jobB",
                             "root_prefix": 3, "group_id": "stable"})
    assert second_b["timings"]["fills"] == 0
    assert second_b["timings"]["root_epoch"] == first_b["timings"]["root_epoch"]


def test_group_id_requires_a_root_lease(lab):
    """group_id without the session/root contract, or a non-string, is a 400 -
    and it never reaches the engine even on a managed door."""
    _, url = lab.router(specs={"apple": {"managed": True}})
    body = {"prompt": IDS, "max_tokens": 4, "model": "single:apple"}
    status, reply = call(url, {**body, "group_id": "g1"})
    assert status == 400 and "group_id" in reply["error"]["message"]
    status, reply = call(url, {**body, "session": "s", "root_prefix": 3, "group_id": ""})
    assert status == 400
    status, reply = call(url, {**body, "session": "s", "root_prefix": 3, "group_id": 7})
    assert status == 400
    status, _ = call(url, {**body, "session": "s", "root_prefix": 3, "group_id": "g1"})
    assert status == 200
    sent = [e for e in lab.log if e[0] == "apple" and e[1] == "complete"]
    assert "group_id" not in sent[-1][2]


def test_unsalted_sessions_share_a_digest_across_absent_and_empty_group(lab):
    """Back-compat: no group_id keeps the legacy digest - grouped and
    ungrouped callers never share a lease, but two ungrouped ones do."""
    router, _ = lab.router()
    _acquire(router, "sA", [1, 2, 3])
    _acquire(router, "sB", [1, 2, 3])
    assert len(router._roots) == 2  # same digest, two sessions - dupe rule
    _acquire(router, "sA", [1, 2, 3], group_id="g1")
    assert len(router._roots) == 3  # salted digest: a distinct lease


def test_conversation_cache_parks_dropped_roots(lab):
    """--conversation-cache-mib: a dropped root leaves host-RAM evidence; the
    resumed session re-admits with root_parked and the metrics count it."""
    router, url = lab.router(cache_mib=4)
    body = {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3}
    _, first = call(url, body)
    assert "root_parked" not in first["timings"]
    router.drop_root("jobA")
    _, second = call(url, body)
    assert second["timings"]["root_parked"] == 1
    assert second["timings"]["lease_new"] == 1
    stats = second["composer"]["conversation_cache"]
    assert stats["schema"] == "conversation-cache/1"
    assert (stats["parks"], stats["hits"], stats["misses"]) == (1, 1, 1)
    assert stats["hit_rate"] == 0.5


def test_conversation_cache_recovers_evicted_roots(lab):
    """Budget-pressure eviction parks too: a re-admitted root reports the
    recovery instead of a silent cold start."""
    router, url = lab.router(cache_mib=4)
    router._max_roots = 1
    _, _ = call(url, {"prompt": IDS, "max_tokens": 4, "session": "sA", "root_prefix": 3})
    _, _ = call(url, {"prompt": [9, 9, 9, 9], "max_tokens": 4, "session": "sB", "root_prefix": 3})
    assert len(router._roots) == 1  # sA evicted under pressure
    _, reply = call(url, {"prompt": IDS, "max_tokens": 4, "session": "sA", "root_prefix": 3})
    assert reply["timings"]["root_parked"] == 1
    assert reply["composer"]["conversation_cache"]["hits"] == 1


def test_group_rotation_recovers_a_parked_boundary(lab):
    """The reload-resume case: a root parked under group g1 is recovered by
    the same session's g2 admission on the identical boundary."""
    router, url = lab.router(cache_mib=4)
    body = {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3}
    _, _ = call(url, {**body, "group_id": "v1"})
    router.drop_root("jobA")  # the reload drop parks the v1-salted root
    _, reply = call(url, {**body, "group_id": "v2"})
    # A different salt means a different lease key, but the boundary fallback
    # finds the parked v1 root: the rotation does not go cold.
    assert reply["timings"]["root_parked"] == 1
    assert reply["timings"]["lease_new"] == 1
    assert reply["composer"]["conversation_cache"]["hits"] == 1


def test_conversation_cache_stats_absent_when_disabled(lab):
    """Default keeps the parking surface out of replies entirely."""
    _, url = lab.router()
    _, reply = call(url, {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3})
    assert "conversation_cache" not in reply["composer"]
    assert "root_parked" not in reply["timings"]


def test_route_file_conversation_cache_mib_loads(lab):
    """The route file field sets the cache too; the flag value wins."""
    route = lab.root / "route.json"
    route.write_text(json.dumps({
        "plan": "plan.json", "ledger": "ledger", "conversation_cache_mib": 4,
        "engines": {name: {"url": lab.urls[name], "model": f"qwen-{name}"} for name in lab.engines},
    }))
    router = load_router(route)
    assert router._convcache is not None and router._convcache.stats()["mib_cap"] == 4
    router = load_router(route, conversation_cache_mib=8)
    assert router._convcache.stats()["mib_cap"] == 8
    router = load_router(route, conversation_cache_mib=0)
    assert router._convcache is None  # explicit 0 disables even a configured cache
    with pytest.raises(ValueError):
        load_router(route, conversation_cache_mib=-1)


def _get(url: str, path: str) -> tuple[int, bytes, str]:
    """GET helper: (status, body, content-type)."""
    request = urllib.request.Request(f"{url}{path}", method="GET")
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read(), response.headers.get_content_type()
    except urllib.error.HTTPError as error:
        return error.code, error.read(), error.headers.get_content_type() or ""


def test_metrics_json_and_prometheus_expose_prefix_cache_and_parking(lab):
    """GET /metrics.json and /metrics: the group_id-salted KV prefix cache and
    the host-RAM parking cache report requests, hits, refusals, evictions and
    occupancy with the same numbers in both formats."""
    router, url = lab.router(cache_mib=4)
    body = {"prompt": IDS, "max_tokens": 4, "session": "jobA", "root_prefix": 3}
    call(url, {**body, "group_id": "v1"})
    call(url, {**body, "group_id": "v1"})  # live hit on the v1-salted lease
    router.drop_root("jobA")              # parks the v1 root
    call(url, {**body, "group_id": "v1"}) # parked recovery (exact key)
    call(url, {**body, "group_id": "v2"}) # new salt - the boundary fallback still recovers

    status, raw, kind = _get(url, "/metrics.json")
    metrics = json.loads(raw)
    assert (status, kind) == (200, "application/json")
    assert metrics["schema"] == "composer-metrics/1"
    kv = metrics["kv_prefix_cache"]
    # 4 lease requests, 1 live hit: the v2 admission is a NEW salted lease.
    assert (kv["requests"], kv["hits"], kv["refusals"]) == (4, 1, 0)
    assert kv["hit_rate"] == 0.25
    parking = metrics["conversation_parking"]
    assert (parking["parks"], parking["hits"], parking["misses"]) == (1, 2, 1)
    assert parking["evictions"] == 0 and parking["entries"] == 1
    assert parking["cap_bytes"] == 4 * 2**20
    assert parking["occupancy_ratio"] == round(parking["bytes"] / parking["cap_bytes"], 6)

    status, raw, kind = _get(url, "/metrics")
    text = raw.decode()
    assert (status, kind) == (200, "text/plain")
    assert "# TYPE hccomposer_kv_prefix_cache_requests_total counter" in text
    for line in (
        "hccomposer_kv_prefix_cache_requests_total 4",
        "hccomposer_kv_prefix_cache_hits_total 1",
        "hccomposer_kv_prefix_cache_refusals_total 0",
        "hccomposer_kv_prefix_cache_hit_rate 0.25",
        "hccomposer_conversation_parking_parks_total 1",
        "hccomposer_conversation_parking_hits_total 2",
        "hccomposer_conversation_parking_misses_total 1",
        "hccomposer_conversation_parking_evictions_total 0",
        "hccomposer_conversation_parking_entries 1",
        f"hccomposer_conversation_parking_bytes {parking['bytes']}",
        "hccomposer_conversation_parking_capacity_bytes 4194304",
        f"hccomposer_conversation_parking_occupancy_ratio {parking['occupancy_ratio']}",
    ):
        assert f"{line}\n" in text


def test_metrics_omit_unmeasured_gauges_and_parking_when_disabled(lab):
    """No cache configured: the parking block and parking series stay out of
    both formats, and a cache with zero requests emits no fabricated rate."""
    router, url = lab.router()
    status, raw, _ = _get(url, "/metrics.json")
    metrics = json.loads(raw)
    assert status == 200 and metrics["conversation_parking"] is None
    assert metrics["kv_prefix_cache"] == {
        "requests": 0, "hits": 0, "refusals": 0, "hit_rate": None}
    status, raw, _ = _get(url, "/metrics")
    text = raw.decode()
    assert status == 200
    assert "hccomposer_kv_prefix_cache_requests_total 0\n" in text
    assert "hccomposer_kv_prefix_cache_hit_rate" not in text
    assert "hccomposer_conversation_parking_" not in text


def test_metrics_count_a_refusal_when_every_lease_is_held(lab):
    """An admission that runs leaseless (every live lease held in-flight)
    counts as a refusal, not a miss and not a hit."""
    router, _ = lab.router()
    lease, _, _ = router._root_lease(_RootPrefix("sA", [1, 2, 3]), "apple")  # held in-flight
    router._max_roots = 0
    lease_b, fills, _ = router._root_lease(_RootPrefix("sB", [4, 5, 6]), "apple")
    router._release_root(lease)
    assert lease_b is None and fills == 1
    kv = router.metrics()["kv_prefix_cache"]
    assert (kv["requests"], kv["hits"], kv["refusals"]) == (2, 0, 1)
