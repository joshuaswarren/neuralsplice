from __future__ import annotations

import http.client
import json
import math
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

from hccomposer.parity import Generation
from hccomposer.planner import EngineCost, fit_engine_cost
from hccomposer.router_pool import DEFAULT_HTTP_POOL
from hccomposer.system import Clock

PostJson = Callable[[str, Mapping[str, Any], float], Mapping[str, Any]]
FILLER = "The quick brown fox jumps over the lazy dog. "
KV_SLOT = 0  # the llama.cpp slot the KV probe prefills, saves and restores


def post_json(url: str, body: Mapping[str, Any], timeout_s: float) -> Mapping[str, Any]:
    data = json.dumps(body).encode()
    try:
        with DEFAULT_HTTP_POOL.request(
            "POST",
            url,
            body=data,
            headers={"Content-Type": "application/json"},
            timeout_s=timeout_s,
        ) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read()[:300].decode(errors="replace")
        raise urllib.error.HTTPError(
            error.url, error.code, f"{error.msg}: {detail}", error.headers, None
        ) from error
    except http.client.HTTPException as error:  # a cut or non-HTTP reply raises these; they are not OSErrors
        raise OSError(f"the reply from {url} failed: {error!r}") from error


def json_object(reply: Any) -> Mapping[str, Any]:
    if not isinstance(reply, Mapping):
        raise ValueError(f"the engine replied with JSON that is not an object: {reply!r:.200}")
    return reply


def reply_object(value: Any, what: str) -> Mapping[str, Any]:
    """One object out of an engine reply, or a named refusal. generate() reads a server's JSON: a reply whose
    choices, logprobs or logprob entries are not objects used to end the run in AttributeError, KeyError,
    IndexError or TypeError instead of this module's ValueError."""
    if not isinstance(value, Mapping):
        raise ValueError(f"the engine reply's {what} is not an object: {value!r:.200}")
    return value


def complete_json(root: str, model: str, body: Mapping[str, Any], timeout_s: float, post: PostJson = post_json) -> Mapping[str, Any]:
    """POST /v1/completions; a chat-only engine (oMLX and other OpenAI surfaces without /v1/completions) gets the
    same request re-shaped as a one-message chat, with each choice's `message.content` normalized back to `text`."""
    try:
        return json_object(post(f"{root}/v1/completions", {**body, "model": model}, timeout_s))
    except urllib.error.HTTPError as error:
        if error.code != 404 or "prompt" not in body:
            raise
    chat = {key: value for key, value in body.items() if key != "prompt"}
    chat["messages"] = [{"role": "user", "content": body["prompt"]}]
    reply = json_object(post(f"{root}/v1/chat/completions", {**chat, "model": model}, timeout_s))
    for choice in reply.get("choices") or ():
        if isinstance(choice.get("message"), Mapping):
            choice["text"] = choice["message"].get("content") or ""
    return reply


def complete_native_json(root: str, body: Mapping[str, Any], timeout_s: float, post: PostJson = post_json) -> Mapping[str, Any]:
    """llama.cpp native POST /completion: the only surface that takes token-id
    prompt arrays, honors `return_tokens` (raw generated ids incl. EOS) and
    `cache_prompt`, and reports native timings cache_n/prompt_n. The reply
    keeps the engine's own shape (content/tokens/timings); callers map what
    they need. A non-llama engine 404s - the caller falls back."""
    return json_object(post(f"{root}/completion", dict(body), timeout_s))


class OpenAICompletions:
    def __init__(self, base_url: str, model: str, *, timeout_s: float = 600.0, post: PostJson = post_json):
        self.root = base_url.rstrip("/").removesuffix("/v1")
        self.url = f"{self.root}/v1/completions"
        self.model = model
        self.timeout_s = timeout_s
        self.post = post

    def complete(self, prompt: str, max_tokens: int, **options: Any) -> Mapping[str, Any]:
        body = {"prompt": prompt, "max_tokens": max_tokens, "temperature": 0, "top_p": 1}
        return complete_json(self.root, self.model, {**body, "seed": 0, "stream": False, **options}, self.timeout_s, self.post)

    def slot(self, action: str, filename: str) -> Mapping[str, Any]:
        """llama.cpp's save or restore of KV_SLOT; the server writes and reads `filename` under --slot-save-path."""
        url = f"{self.root}/slots/{KV_SLOT}?action={action}"
        return json_object(self.post(url, {"filename": filename}, self.timeout_s))

    def generate(self, prompt: str, max_new_tokens: int) -> Generation:
        """Reads the legacy completions logprobs (`tokens`, `token_logprobs`) or llama.cpp's (`content`: one entry
        per generated token, with its `id` and `logprob`)."""
        reply = self.complete(prompt, max_new_tokens, logprobs=2)
        choices = reply.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"the engine reply has no choices: {reply!r:.200}")
        choice = reply_object(choices[0], "choices[0]")
        if "text" not in choice:
            raise ValueError(f"the engine reply's choices[0] has no text: {choice!r:.200}")
        logprobs = reply_object(choice.get("logprobs") or {}, "choices[0].logprobs")
        content = logprobs.get("content")
        if isinstance(content, list):
            for index, entry in enumerate(content):
                reply_object(entry, f"logprobs.content[{index}]")
                alternatives = entry.get("top_logprobs") or []
                if not isinstance(alternatives, list):
                    raise ValueError(
                        f"the engine reply's logprobs.content[{index}].top_logprobs is not a list: "
                        f"{alternatives!r:.200}")
                for position, alternative in enumerate(alternatives[:2]):
                    reply_object(alternative, f"logprobs.content[{index}].top_logprobs[{position}]")
            tokens = [entry.get("id") for entry in content]
            values = [entry.get("logprob") for entry in content]
            top2 = [
                tuple((alt.get("id"), alt.get("logprob")) for alt in (entry.get("top_logprobs") or [])[:2])
                for entry in content
            ]
        else:
            tokens, values = logprobs.get("tokens"), logprobs.get("token_logprobs")
            top2 = None
        return Generation(
            text=choice["text"],
            tokens=tuple(tokens) if tokens is not None and None not in tokens else None,
            logprobs=tuple(values) if values is not None and None not in values else None,
            top2=tuple(top2) if top2 is not None and all(len(t) == 2 and None not in t[0] + t[1] for t in top2) else None,
        )


@dataclass(frozen=True)
class BenchPoint:
    prompt_tokens: int
    prefill_s: float
    decode_context: float
    decode_s_per_token: float
    # "server": the engine's own generation timings; "client": the wall-clock difference of two requests.
    decode_clock: Literal["server", "client"]


@dataclass(frozen=True)
class KVHandoff:
    """One prompt's KV state leaving the engine (slot save) and entering it again (slot restore)."""

    tokens: int
    export_bytes: int
    export_s: float
    import_bytes: int
    import_s: float


def _usage(response: Mapping[str, Any]) -> Mapping[str, Any]:
    usage = response.get("usage")
    if not isinstance(usage, Mapping) or not usage:
        raise ValueError("the engine response has no usage block, so prompt and output sizes are unknown")
    return usage


def _token_count(usage: Mapping[str, Any], key: str) -> int:
    value = usage.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"the engine's usage block has no {key} count: {usage}")
    return value


def _finite(value) -> bool:
    # math.isfinite converts to a C double, so a whole number past the float
    # range (a JSON like 10**400) raises OverflowError, not False.
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _tokens_per_filler(engine: OpenAICompletions, nonce: Callable[[], str], max_tokens: int) -> float:
    usage = _usage(engine.complete(f"[{nonce()}] {FILLER * 64}", max_tokens, ignore_eos=True))
    counted = _token_count(usage, "prompt_tokens")
    if not counted or not _finite(counted):
        raise ValueError(f"the engine's usage gave no usable prompt_tokens count for the filler probe: {usage}")
    return counted / 64


def _decode_s_per_token(
    timings: Any, generated: int, prefill_s: float, total_s: float
) -> tuple[float, Literal["server", "client"]]:
    """llama.cpp times generation over its decode steps; the first token is free, it comes from the prompt's
    logits. Without those timings, two requests' wall clocks differ by the decode plus their prefill noise.
    A timings block of the wrong shape (a non-llama engine's own field) falls back to the client clock
    rather than failing the bench."""
    predicted_n = timings.get("predicted_n") if isinstance(timings, Mapping) else None
    predicted_ms = timings.get("predicted_ms") if isinstance(timings, Mapping) else None
    if _finite(predicted_n) and predicted_n >= 2 and _finite(predicted_ms) and predicted_ms > 0:
        return predicted_ms / 1000 / (predicted_n - 1), "server"
    return (total_s - prefill_s) / (generated - 1), "client"


def bench(
    engine: OpenAICompletions,
    prompt_lengths: Sequence[int],
    *,
    decode_tokens: int = 64,
    clock: Clock,
    nonce: Callable[[], str],
) -> tuple[BenchPoint, ...]:
    """The first call measures tokens per filler and warms both prefill and decode, so shader or graph
    compilation is not timed. Each call carries a fresh nonce first, so no prefix cache can shorten its prefill."""
    tokens_per_filler = _tokens_per_filler(engine, nonce, 2)

    def timed(repeats: int, max_tokens: int) -> tuple[float, Mapping[str, Any]]:
        start = clock()
        response = engine.complete(f"[{nonce()}] {FILLER * repeats}", max_tokens, ignore_eos=True)
        return clock() - start, response

    points = []
    for length in prompt_lengths:
        repeats = max(1, round(length / tokens_per_filler))
        prefill_s, first = timed(repeats, 1)
        total_s, full = timed(repeats, decode_tokens)
        generated = _token_count(_usage(full), "completion_tokens")
        if generated < 2:
            raise ValueError(f"the engine stopped after {generated} token(s); the decode rate is unmeasurable")
        decode_s, decode_clock = _decode_s_per_token(full.get("timings") or {}, generated, prefill_s, total_s)
        points.append(
            BenchPoint(
                prompt_tokens=_token_count(_usage(first), "prompt_tokens"),
                prefill_s=prefill_s,
                decode_context=_token_count(_usage(full), "prompt_tokens") + generated / 2,
                decode_s_per_token=decode_s,
                decode_clock=decode_clock,
            )
        )
    return tuple(points)


def positive_count(reply: Mapping[str, Any], key: str) -> int:
    value = reply.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"the reply has no positive {key}: {reply}")
    return value


def kv_handoff(
    engine: OpenAICompletions, prompt_tokens: int, filename: str, *, clock: Clock, nonce: Callable[[], str]
) -> KVHandoff:
    """Prefills one prompt in KV_SLOT, then times the engine saving that slot's state to `filename` and restoring
    it. Both legs include a host file copy, so the rates they give are lower bounds on the engine's own export
    and import. The server must serve only this bench: llama.cpp's slot replies carry counters, not prompts, so
    the checks below compare sizes and cannot tell another prompt of the probe's length."""
    repeats = max(1, round(prompt_tokens / _tokens_per_filler(engine, nonce, 1)))
    prompt = _token_count(
        _usage(engine.complete(f"[{nonce()}] {FILLER * repeats}", 1, id_slot=KV_SLOT)), "prompt_tokens")

    def timed(action: str) -> tuple[Mapping[str, Any], float]:
        start = clock()
        response = engine.slot(action, filename)
        return response, clock() - start

    saved, export_s = timed("save")
    tokens, written = positive_count(saved, "n_saved"), positive_count(saved, "n_written")
    if abs(tokens - prompt) > 1:
        raise ValueError(f"slot {KV_SLOT} saved {tokens} tokens, not the {prompt}-token probe's size")
    restored, import_s = timed("restore")
    if (positive_count(restored, "n_restored"), positive_count(restored, "n_read")) != (tokens, written):
        raise ValueError(f"slot restore did not read back the {tokens} tokens and {written} bytes it saved: {restored}")
    if not (export_s > 0 and import_s > 0):
        raise ValueError(f"the clock gave export {export_s} s and import {import_s} s; the KV rates are unmeasurable")
    return KVHandoff(tokens, written, export_s, written, import_s)


def cost_from_bench(name: str, points: Sequence[BenchPoint], kv: KVHandoff | None = None) -> EngineCost:
    cost = fit_engine_cost(
        name,
        [(p.prompt_tokens, p.prefill_s) for p in points],
        [(p.decode_context, p.decode_s_per_token) for p in points],
    )
    if kv is None:
        return cost
    return replace(cost, kv_export_Bps=kv.export_bytes / kv.export_s, kv_import_Bps=kv.import_bytes / kv.import_s)
