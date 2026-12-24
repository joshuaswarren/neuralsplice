"""Splice front door: one drop-in OpenAI-compatible HTTP port for the
whole composed fabric.

- `model` "splice"/"composer"/"auto" asks the planner (the same
  `Router.decide` the `route` service uses): short prompts land on the
  local fast path, long prompts cross over to the live xkv-bridge
  prefill->KV->decode handoff, and specfabric modes run when a spec
  executor is configured.
- A mode label as `model` forces that mode.
- single/xkv execution reuses `Router.complete` unchanged — the tested
  slot-save/restore/erase handoff, parity gating, quarantine and
  single-engine fallback all carry over.
- specfabric modes run through an injected `SpecExecutor` (Pillar 3
  seam). `HttpSpecExecutor` proxies to a spec-fabric front-door service
  over its own OpenAI wire; tests inject engines directly.

Surface:
  GET  /health                {"status": "ok"}
  GET  /v1/models             "splice" plus every mode label
  POST /v1/completions        OpenAI text completion (SSE on stream:true)
  POST /v1/chat/completions   OpenAI chat completion (SSE on stream:true)
  GET  /v1/splice/status      engine health, quarantine, mode runnability
  GET  /v1/splice/ready       200 when any mode can run, 503 otherwise
  GET  /v1/splice/plan        per-mode estimate and the AUTO pick for a
                              given prompt_tokens/max_tokens

`"parity": true` compares observed token IDs with an independent single
run of the output engine. Missing IDs or a missing single mode mean unchecked.
"""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from .http_limits import LimitedHandler, LimitedServer
from pathlib import Path
from typing import Any, Protocol

from . import augur
from .handoff import HANDOFF_MODEL, stream_frames
from .planner import Request, Single, XKVBridge, estimate
from .router import AUTO, RouteError, Router, load_router

SPLICE_MODEL = "splice"
AUTO_MODELS = frozenset({SPLICE_MODEL, AUTO, "auto"})
_SAMPLING_KEYS = (
    "temperature", "top_p", "top_k", "min_p", "seed", "stop",
    "presence_penalty", "frequency_penalty", "repeat_penalty", "cache_prompt",
)


@dataclass(frozen=True)
class SpecLegs:
    draft_url: str
    verify_url: str
    draft_engine: str = ""
    verify_engine: str = ""


@dataclass(frozen=True)
class SpecOutcome:
    token_ids: list[int]
    text: str
    finish: str = "stop"
    logprobs: Mapping[str, Any] | None = None


class SpecExecutor(Protocol):
    """Pillar 3 seam: runs one speculative session for a route's legs.

    `on_text` is an optional streaming callback receiving detokenized
    deltas as the session emits them."""

    def run(
        self,
        legs: SpecLegs,
        prompt: str,
        max_tokens: int,
        on_text: Callable[[str], None] | None = None,
        logprobs: bool = False,
    ) -> SpecOutcome: ...


def _upstream_status(code: Any) -> int:
    """An upstream `error.code` is an HTTP status only when it is a real
    4xx/5xx number; OpenAI-style string codes and anything else map to
    502 — the upstream failed, whatever it called the failure."""
    if isinstance(code, bool):
        return 502
    # str.isdigit() alone accepts Unicode digits ("²") that int() rejects,
    # and >4300-digit decimals hit int()'s conversion limit — only a
    # 3-digit ASCII string can be an HTTP status anyway
    if isinstance(code, int) or (
        isinstance(code, str) and len(code) == 3
        and code.isascii() and code.isdigit()
    ):
        status = int(code)
        if 400 <= status <= 599:
            return status
    return 502


def _valid_ids(value: Any) -> list[int] | None:
    """A list of ints, or None when the value is not one."""
    if not isinstance(value, list) or any(
        not isinstance(t, int) or isinstance(t, bool) for t in value
    ):
        return None
    return value


def _logprob_ids(reply: Mapping[str, Any]) -> list[int] | None:
    """Observed generated-token ids out of a `logprobs` completion reply —
    llama.cpp's OpenAI surface carries each emitted token's `id` under
    choices[0].logprobs.content. None when the reply has no such list."""
    choices = reply.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        return None
    logprobs = choices[0].get("logprobs")
    content = logprobs.get("content") if isinstance(logprobs, Mapping) else None
    if not isinstance(content, list):
        return None
    ids = [entry.get("id") if isinstance(entry, Mapping) else None for entry in content]
    return _valid_ids(ids)


class HttpSpecExecutor:
    """Spec executor over a spec-fabric front-door service's OpenAI wire.

    The upstream call streams (`"stream": true`), so text deltas reach
    `on_text` as the SF1 session emits them — and the finish reason and
    token ids are recovered from the stream's final frames."""

    def __init__(self, base_url: str, timeout: float = 600.0) -> None:
        self._base = base_url.rstrip("/")
        self._timeout = timeout

    def run(
        self,
        legs: SpecLegs,
        prompt: str,
        max_tokens: int,
        on_text: Callable[[str], None] | None = None,
        logprobs: bool = False,
    ) -> SpecOutcome:
        body = {
            "model": "specfabric",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            # asks the door to carry token_ids in a meta frame
            "splice_meta": True,
            "logprobs": logprobs,
            # the front door uses per-mode legs when the plan names them
            "spec_legs": {
                "draft_url": legs.draft_url,
                "verify_url": legs.verify_url,
                "draft_engine": legs.draft_engine,
                "verify_engine": legs.verify_engine,
            },
        }
        req = urllib.request.Request(
            f"{self._base}/v1/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            resp = urllib.request.urlopen(req, timeout=self._timeout)
        except urllib.error.HTTPError as error:
            raise RouteError(502, f"spec executor: HTTP {error.code}") from None
        except OSError as error:
            raise RouteError(502, f"spec executor: {error}") from None
        try:
            return self._consume(resp, on_text)
        finally:
            resp.close()

    def _consume(
        self,
        resp: Any,
        on_text: Callable[[str], None] | None,
    ) -> SpecOutcome:
        """Parse upstream SSE frames as they arrive. Falls back to a plain
        JSON reply for doors that ignore the stream flag."""
        text_parts: list[str] = []
        token_ids: list[int] = []
        logprobs: Mapping[str, Any] | None = None
        finish = "stop"
        saw_data = False
        terminal = False
        raw: list[str] = []
        for line_bytes in resp:
            line = line_bytes.decode("utf-8", "replace").strip()
            if not line:
                continue
            raw.append(line)
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                terminal = True
                break
            saw_data = True
            try:
                frame = json.loads(payload)
            except json.JSONDecodeError:
                raise RouteError(
                    502, "spec executor: malformed SSE data frame") from None
            if not isinstance(frame, dict):
                raise RouteError(
                    502, "spec executor: malformed SSE data frame")
            error = frame.get("error")
            if error:
                if isinstance(error, dict):
                    raise RouteError(
                        _upstream_status(error.get("code")),
                        f"spec executor: {error.get('message', '')}")
                raise RouteError(502, f"spec executor: {error}")
            if frame.get("object") == "specfabric.meta":
                # `or []` would launder invalid falsy values ({}, false) —
                # only a missing key defaults
                ids = _valid_ids(frame.get("token_ids", []))
                if ids is None:
                    raise RouteError(
                        502, "spec executor: malformed specfabric.meta frame")
                token_ids = ids
                meta_lp = frame.get("logprobs")
                if isinstance(meta_lp, dict):
                    logprobs = meta_lp
                continue
            choices = frame.get("choices")
            if choices is not None and not isinstance(choices, list):
                raise RouteError(
                    502, "spec executor: malformed SSE data frame")
            for choice in choices or []:
                if not isinstance(choice, dict):
                    raise RouteError(
                        502, "spec executor: malformed SSE data frame")
                delta_field = choice.get("delta")
                delta = str(choice.get("text") or (
                    delta_field.get("content") if isinstance(delta_field, dict) else "")
                    or "")
                if delta:
                    text_parts.append(delta)
                    if on_text is not None:
                        on_text(delta)
                if choice.get("finish_reason"):
                    finish = str(choice["finish_reason"])
                    terminal = True
        if not saw_data:
            # a door that ignores the stream flag answers one JSON reply —
            # it still has to be a real completion, not any bytes
            try:
                reply = json.loads("\n".join(raw))
            except json.JSONDecodeError:
                reply = {}
            choices = reply.get("choices") if isinstance(reply, dict) else None
            if not isinstance(choices, list) or not choices:
                raise RouteError(502, "spec executor: unreadable upstream reply")
            choice = choices[0]
            if not isinstance(choice, dict):
                raise RouteError(502, "spec executor: unreadable upstream reply")
            text = str(choice.get("text", ""))
            ids = _valid_ids(reply.get("token_ids", []))
            if ids is None:
                raise RouteError(502, "spec executor: unreadable upstream reply")
            if on_text is not None and text:
                on_text(text)
            lp = choice.get("logprobs")
            return SpecOutcome(ids, text,
                               str(choice.get("finish_reason") or "stop"),
                               lp if isinstance(lp, dict) else None)
        if not terminal:
            raise RouteError(
                502, "spec executor: stream ended before a finish frame or [DONE]")
        return SpecOutcome(token_ids, "".join(text_parts), finish, logprobs)


def _post_json(url: str, body: Mapping[str, Any], timeout: float = 30.0,
               headers: Mapping[str, str] | None = None) -> dict[str, Any]:
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(dict(headers))
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers=request_headers
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as error:
        raise RouteError(error.code, f"{url}: HTTP {error.code}") from None
    except (OSError, http.client.HTTPException) as error:
        raise RouteError(502, f"{url}: {error}") from None


_CHAT_ONLY_KEYS = ("tools", "tool_choice", "parallel_tool_calls", "response_format")


class Splice:
    """The front door: decide -> execute -> answer in OpenAI shape."""

    def __init__(
        self,
        router: Router,
        spec: SpecExecutor | None = None,
        apply_template: Callable[[str, Sequence[Mapping[str, Any]]], str] | None = None,
    ) -> None:
        self._router = router
        self._spec = spec
        if spec is not None:
            # an executor exists for specfabric modes: ungate them
            router._specfabric_executor = True
        self._apply_template = apply_template or self._llama_apply_template

    # ---- engine helpers -----------------------------------------------------

    def _llama_apply_template(self, url: str, messages: Sequence[Mapping[str, Any]]) -> str:
        prompt = _post_json(f"{url}/apply-template", {"messages": list(messages)}).get("prompt")
        if not isinstance(prompt, str):
            raise RouteError(502, "apply-template returned no prompt")
        return prompt

    def _healthy(self) -> set[str]:
        return self._router._healthy_engines()

    # ---- request handling ----------------------------------------------------

    def _prompt_text(self, body: Mapping[str, Any]) -> str:
        if isinstance(body.get("prompt"), str):
            return body["prompt"]
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise RouteError(400, "request needs a 'prompt' string or a non-empty 'messages' list")
        for name in self._healthy():
            url = self._router.endpoints[name].url
            if not url.startswith(("http://", "https://")):
                continue  # in-process engines have no HTTP surface to template with
            try:
                return self._apply_template(url, messages)
            except (RouteError, OSError):
                continue
        parts = [f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages]
        return "\n".join(parts) + "\nassistant:"

    def _decide(self, prompt: str | list[int], max_tokens: int, model: str) -> dict[str, Any]:
        body: dict[str, Any] = {
            "prompt": prompt, "max_tokens": max_tokens, "decide_only": True,
            "model": model if model not in AUTO_MODELS else AUTO,
        }
        return self._router.complete(body)

    def validate(self, body: Mapping[str, Any]) -> None:
        """Reject malformed requests before generation or response headers."""
        max_tokens = body.get("max_tokens", 16)
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise RouteError(400, "max_tokens must be a positive integer")
        model = body.get("model", SPLICE_MODEL)
        if not isinstance(model, str):
            raise RouteError(400, "model must be a string")
        for bad in ("logprobs", "top_logprobs", "n"):
            if bad in body and body[bad] not in (None, 1, False):
                raise RouteError(400, f"{bad} is not supported by the splice front door")
        if body.get("stream_options") is not None and not isinstance(body["stream_options"], Mapping):
            raise RouteError(400, "stream_options must be an object")
        if "prompt" not in body and not (
            isinstance(body.get("messages"), list) and body["messages"]
        ):
            raise RouteError(
                400, "request needs a 'prompt' string or a non-empty 'messages' list")

    def _native_chat(self, body: Mapping[str, Any]) -> bool:
        # Native chat owns tool and reasoning fields. Explicit split modes use their own executor.
        if "messages" not in body:
            return False
        if any(k in body for k in _CHAT_ONLY_KEYS) or any(
            m.get("role") == "tool" or "tool_calls" in m or "reasoning_content" in m
            for m in body["messages"]
        ):
            return True
        model = body.get("model", SPLICE_MODEL)
        return not body.get("parity") and (model not in self._router.modes or model.startswith("single:"))

    def _passthrough_engine(
        self, body: Mapping[str, Any]
    ) -> tuple[str, str, dict[str, Any]]:
        """The HTTP engine whose native chat endpoint serves a tool/format-
        bearing request and its model id (the decided single engine when it
        is HTTP and the planner picked one, else the first healthy HTTP
        engine) plus the routing decision."""
        prompt = self._prompt_text(body)
        decision = self._decide(prompt, int(body.get("max_tokens", 16)),
                                str(body.get("model", SPLICE_MODEL)))
        mode = str(decision.get("mode", ""))
        if mode.startswith("single:"):
            name = mode.split(":", 1)[1]
            endpoint = self._router.endpoints.get(name)
            if endpoint is not None and endpoint.url.startswith(("http://", "https://")):
                return endpoint.url, endpoint.model, decision
        requested = body.get("model", SPLICE_MODEL)
        for name in sorted(self._healthy()):
            endpoint = self._router.endpoints[name]
            if requested not in AUTO_MODELS and requested not in self._router.modes \
                    and requested != endpoint.model and requested not in endpoint.aliases:
                continue
            if not endpoint.xkv and endpoint.url.startswith(("http://", "https://")):
                return endpoint.url, endpoint.model, decision
        raise RouteError(503, "no HTTP engine can serve a chat passthrough request")

    def _chat_passthrough(self, body: Mapping[str, Any],
                          headers: Mapping[str, str] | None = None) -> dict[str, Any]:
        """Tool/format-bearing chat requests take the engine's native chat
        endpoint: the flatten path drops the tool protocol (tools never
        reach apply-template, the reply carries no tool_calls) and any
        response_format grammar. The splice routing decision still picks
        the engine; the wire protocol is the backend's own."""
        model = str(body.get("model", SPLICE_MODEL))
        engine, wire_model, decision = self._passthrough_engine(body)
        forward = dict(body)
        if wire_model:
            forward["model"] = wire_model
        forward["stream"] = False
        if isinstance(body.get("stream_options"), Mapping) and \
                body["stream_options"].get("include_usage"):
            forward["stream_options"] = {"include_usage": True}
        else:
            forward.pop("stream_options", None)
        reply = _post_json(f"{engine}/v1/chat/completions", forward, timeout=600.0,
                           headers=augur.forward_session_headers(headers))
        if not isinstance(reply.get("choices"), list) or not reply["choices"]:
            raise RouteError(502, "chat passthrough: engine returned no choices")
        resp = {
            "id": reply.get("id") or f"chatcmpl-{int(time.time() * 1000):x}",
            "object": "chat.completion",
            "created": reply.get("created") or int(time.time()),
            "model": model,
            "choices": reply["choices"],
        }
        usage = reply.get("usage")
        if isinstance(usage, Mapping):
            resp["usage"] = dict(usage)
        resp["splice"] = {"mode": f"chat:{engine}", "decision": decision}
        return resp

    def _chat_passthrough_stream(
        self, body: Mapping[str, Any], send: Callable[[str], None],
        headers: Mapping[str, str] | None = None,
    ) -> None:
        """Relay the engine's native chat SSE frames: deltas stream as they
        arrive, tool_call deltas pass through unmodified, and SSE comment
        heartbeats such as ': keep-alive' pass through instead of being
        dropped as malformed input."""
        engine, wire_model, _decision = self._passthrough_engine(body)
        model = str(body.get("model", SPLICE_MODEL))
        created = int(time.time())
        cid = f"chatcmpl-{created:x}"
        forward = dict(body)
        forward["stream"] = True
        if wire_model:
            forward["model"] = wire_model
        forward.setdefault("stream_options", {"include_usage": True})
        request_headers = {"Content-Type": "application/json"}
        request_headers.update(augur.forward_session_headers(headers))
        req = urllib.request.Request(
            f"{engine}/v1/chat/completions",
            data=json.dumps(forward).encode(),
            headers=request_headers)
        try:
            resp = urllib.request.urlopen(req, timeout=600.0)
        except urllib.error.HTTPError as error:
            raise RouteError(error.code, f"{engine}: HTTP {error.code}") from None
        except OSError as error:
            raise RouteError(502, f"{engine}: {error}") from None
        with resp:
            usage = None
            finish_sent = False
            for raw in resp:
                if augur.is_sse_comment(raw):
                    send(augur.sse_comment_frame(raw))
                    continue
                if not raw.startswith(b"data:"):
                    continue
                payload = raw[5:].strip()
                if payload == b"[DONE]":
                    break
                try:
                    frame = json.loads(payload)
                except ValueError as error:
                    raise RouteError(502, "malformed upstream SSE") from error
                if frame.get("error"):
                    raise RouteError(502, str(frame["error"]))
                if frame.get("usage"):
                    usage = frame["usage"]
                choices = frame.get("choices") or []
                if not choices:
                    continue
                choice = dict(choices[0])
                choice["index"] = 0
                finish_sent = finish_sent or bool(choice.get("finish_reason"))
                send("data: " + json.dumps({
                    "id": cid, "object": "chat.completion.chunk",
                    "created": created, "model": model,
                    "choices": [choice],
                }) + "\n\n")
            if not finish_sent:
                raise RouteError(502, "chat stream ended without a finish reason")
            if usage is not None:
                send("data: " + json.dumps({
                    "id": cid, "object": "chat.completion.chunk",
                    "created": created, "model": model,
                    "choices": [], "usage": usage,
                }) + "\n\n")
            send("data: [DONE]\n\n")

    def complete(
        self,
        body: Mapping[str, Any],
        on_text: Callable[[str], None] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        self.validate(body)
        max_tokens = int(body.get("max_tokens", 16))
        model = str(body.get("model", SPLICE_MODEL))
        if model == HANDOFF_MODEL and self._router.uses_handoff(model):
            answer = self._router.complete_handoff(body)
            if on_text is not None:
                on_text(answer["choices"][0]["message"]["content"])
            return answer
        if self._native_chat(body):
            return self._chat_passthrough(body, headers=headers)
        # A token-id array is the root-lease path: ids are exact already and
        # forward verbatim (never detok/retok a cache boundary), along with
        # the session contract - session, root_prefix, cache_prompt,
        # return_tokens (agent denominator).
        prompt_ids = body["prompt"] if isinstance(body.get("prompt"), list) else None
        prompt = prompt_ids if prompt_ids is not None else self._prompt_text(body)
        decision = self._decide(prompt, max_tokens, model)
        label = decision["mode"]
        if label.startswith("specfabric:"):
            if prompt_ids is not None:
                raise RouteError(400, "token-id prompts need a stateful engine; specfabric holds no session root")
            if self._spec is None:
                raise RouteError(503, f"{label}: no spec executor is configured")
            spec = decision["specfabric"]
            # spec_legs' engine fields select adapter kinds on the fabric
            # door ("", "mlx", "llamacpp" in-process); composer endpoints
            # are plain HTTP engines, so both stay "".
            legs = SpecLegs(spec["draft"]["url"], spec["target"]["url"])
            want_logprobs = bool(body.get("logprobs"))
            emitted = False

            def emit(text: str) -> None:
                nonlocal emitted
                emitted = True
                if on_text:
                    on_text(text)

            try:
                outcome = self._spec.run(legs, prompt, max_tokens, emit if on_text else None,
                                         logprobs=want_logprobs)
            except (RouteError, OSError, ValueError) as error:
                if emitted or decision["forced"] or getattr(error, "status", 502) < 500:
                    raise
                from hccomposer.planner import Request
                single = self._router._best_single(Request(decision["prompt_tokens"], max_tokens),
                                                   AUTO if model in AUTO_MODELS else model, label)
                result = self.complete({**body, "model": single}, on_text,
                                       headers=headers)
                result["model"] = model
                result["splice"]["fallback"] = {"from": label, "error": str(error)}
                return result
            usage: dict[str, int] = {"prompt_tokens": int(decision["prompt_tokens"])}
            if outcome.token_ids:
                # token_ids already carries the verified terminal id (native
                # return_tokens convention), so completion_tokens counts it.
                usage["completion_tokens"] = len(outcome.token_ids)
                usage["total_tokens"] = usage["prompt_tokens"] + len(outcome.token_ids)
            resp = self._shape(body, outcome.text, outcome.finish, model,
                               token_ids=outcome.token_ids, usage=usage)
            if want_logprobs and outcome.logprobs:
                resp["choices"][0]["logprobs"] = outcome.logprobs
            resp["splice"] = {"mode": label, "decision": decision}
            if body.get("parity"):
                resp["splice"]["parity"] = self._parity(
                    spec["target"]["engine"], {"prompt": prompt, "max_tokens": max_tokens}, outcome.token_ids)
            return resp

        forward: dict[str, Any] = {
            "prompt": prompt, "max_tokens": max_tokens,
            "model": model if model not in AUTO_MODELS else AUTO,
        }
        for key in _SAMPLING_KEYS:
            if key in body:
                forward[key] = body[key]
        for key in ("session", "root_prefix", "group_id", "return_tokens"):
            if key in body:
                forward[key] = body[key]
        reply = self._with_ids(forward) if body.get("parity") else self._router.complete(forward)
        choices = reply.get("choices")
        choice = choices[0] if (isinstance(choices, list) and choices
                                and isinstance(choices[0], dict)) else {}
        text = str(choice.get("text") or reply.get("content") or "")
        finish = str(choice.get("finish_reason", "stop"))
        if on_text is not None and text:
            on_text(text)
        usage = {
            "prompt_tokens": int(reply.get("tokens_evaluated",
                             reply.get("usage", {}).get("prompt_tokens", 0))),
            "completion_tokens": int(reply.get("tokens_predicted",
                                 reply.get("usage", {}).get("completion_tokens", 0))),
        }
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        ids = self._ids(reply)
        resp = self._shape(body, text, finish, model, token_ids=ids, usage=usage)
        used = reply.get("model", label)
        # `used` is the reply's model field: a mode label on the single
        # path, but an engine model name on the xkv handoff paths — the
        # mode actually run is the decided label.
        mode_label = used if used in self._router.modes else label
        splice = {"mode": mode_label, "composer": reply.get("composer", {})}
        if used != mode_label:
            splice["engine"] = used
        resp["splice"] = splice
        if isinstance(reply.get("timings"), Mapping):
            resp["timings"] = dict(reply["timings"])
        if body.get("parity"):
            mode_entry = self._router.modes.get(mode_label)
            mode = mode_entry[0] if mode_entry is not None else None
            if isinstance(mode, (Single, XKVBridge)):
                target = mode.engine if isinstance(mode, Single) else mode.decode
                resp["splice"]["parity"] = self._parity(target.name, forward, ids)
            else:
                resp["splice"]["parity"] = {
                    "checked": False,
                    "reason": f"reply model {used!r} names no single/xkv mode"}
        return resp

    def _with_ids(self, body: Mapping[str, Any]) -> dict[str, Any]:
        try:
            return self._router.complete({**body, "logprobs": 2})
        except RouteError as error:
            if error.status not in (400, 502):
                raise
            return self._router.complete(body)

    @staticmethod
    def _ids(reply: Mapping[str, Any]) -> list[int] | None:
        # Never retokenize rendered text as proof of what the engine generated.
        if "xkv" in reply:
            return _valid_ids(reply.get("tokens"))
        choices = reply.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict) and "token_ids" in choices[0]:
            return _valid_ids(choices[0]["token_ids"])
        return _valid_ids(reply.get("token_ids")) or _logprob_ids(reply)

    def _parity(
        self, verify_engine: str, request: Mapping[str, Any], observed: Sequence[int] | None
    ) -> dict[str, Any]:
        """Compare against an independent run of the output engine alone."""
        single_label = f"single:{verify_engine}"
        if single_label not in self._router.modes:
            return {"checked": False, "reason": f"no single mode for {verify_engine}"}
        if not observed:
            return {"checked": False, "baseline": single_label, "reason": "executor returned no token ids"}
        reply = self._with_ids({**request, "model": single_label})
        base_ids = self._ids(reply)
        if not base_ids:
            return {"checked": False, "baseline": single_label,
                    "reason": "the baseline exposes no token ids"}
        return {"checked": True, "baseline": single_label,
                "match": base_ids == list(observed), "tokens": len(observed)}

    def _shape(
        self,
        body: Mapping[str, Any],
        text: str,
        finish: str,
        model: str,
        token_ids: Sequence[int] | None = None,
        usage: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        chat = "messages" in body
        choice: dict[str, Any] = {"index": 0, "finish_reason": finish}
        if chat:
            choice["message"] = {"role": "assistant", "content": text}
            obj, ident = "chat.completion", "chatcmpl"
        else:
            choice["text"] = text
            obj, ident = "text_completion", "cmpl"
        resp: dict[str, Any] = {
            "id": f"{ident}-{int(time.time() * 1000):x}",
            "object": obj,
            "created": int(time.time()),
            "model": model,
            "choices": [choice],
        }
        if usage is not None:
            resp["usage"] = dict(usage)
        if token_ids is not None:
            resp["token_ids"] = list(token_ids)
        return resp

    def stream(self, body: Mapping[str, Any], send: Callable[[str], None],
               headers: Mapping[str, str] | None = None) -> None:
        """Streaming request: each SSE frame goes through `send` the moment
        its delta is produced (spec emits per-session deltas; buffered
        upstreams emit a single content frame)."""
        parts: list[str] = []
        chat = "messages" in body
        if body.get("model") == HANDOFF_MODEL and self._router.uses_handoff(HANDOFF_MODEL):
            for chunk in stream_frames(self.complete(body, headers=headers)):
                send(chunk)
            return
        if self._native_chat(body):
            self._chat_passthrough_stream(body, send, headers=headers)
            return
        obj = "chat.completion.chunk" if chat else "text_completion"
        model = str(body.get("model", SPLICE_MODEL))
        created = int(time.time())
        cid = f"chatcmpl-{created:x}"

        def frame(delta: str | None, finish: str | None = None) -> str:
            choice: dict[str, Any] = {"index": 0, "finish_reason": finish}
            if chat:
                choice["delta"] = {} if delta is None else {"content": delta}
            else:
                choice["text"] = delta or ""
            return "data: " + json.dumps({
                "id": cid, "object": obj,
                "created": created, "model": model,
                "choices": [choice],
            }) + "\n\n"

        def emit(text: str) -> None:
            parts.append(text)
            send(frame(text))

        resp = self.complete(body, on_text=emit, headers=headers)
        choice = resp["choices"][0]
        text = choice.get("text") or (choice.get("message") or {}).get("content") or ""
        emitted = "".join(parts)
        # send only the tail the executor never emitted — a withheld
        # suffix (e.g. an unfinished stop flush) is still the reply's text
        if text.startswith(emitted):
            tail = text[len(emitted):]
        else:
            tail = text if not emitted else ""
        if tail:
            send(frame(tail))
        send(frame(None, resp["choices"][0]["finish_reason"]))
        opts = body.get("stream_options")
        if isinstance(opts, Mapping) and opts.get("include_usage") and resp.get("usage") is not None:
            send("data: " + json.dumps({
                "id": cid, "object": obj, "created": created, "model": model,
                "choices": [], "usage": resp["usage"],
            }) + "\n\n")
        send("data: [DONE]\n\n")

    # ---- introspection -----------------------------------------------------

    def ready(self) -> tuple[bool, dict[str, Any]]:
        """Readiness for the standing service: true when at least one mode
        can actually run a request right now. A door with zero runnable
        modes answers 503 — that is what the healthcheck unit watches."""
        status = self.status()
        runnable = [m["mode"] for m in status["modes"] if m["runnable"]]
        return bool(runnable), {
            "ready": bool(runnable),
            "runnable": runnable,
            "engines_healthy": sum(1 for e in status["engines"].values() if e["healthy"]),
        }

    def status(self) -> dict[str, Any]:
        healthy = self._healthy()
        engines = {
            name: {
                "url": ep.url, "roles": sorted(ep.roles),
                "healthy": name in healthy,
                "quarantined": name in self._router._quarantined,
                **({"family": ep.family} if ep.family else {}),
                **({"capabilities": dict(ep.capabilities)} if ep.capabilities else {}),
            }
            for name, ep in self._router.endpoints.items()
        }
        modes = []
        for label, (mode, fingerprint) in self._router.modes.items():
            gap = (
                self._router._engine_gap(mode, healthy)
                or self._router._role_gap(mode)
                or self._router._executor_gap(mode)
            )
            modes.append({"mode": label, "runnable": gap is None,
                          **({"reason": gap} if gap else {})})
        return {
            "engines": engines, "modes": modes,
            "spec_executor": self._spec is not None,
            "parity_receipts": sorted(self._router.ledger.active_fingerprints()),
        }

    def plan(self, prompt_tokens: int, max_tokens: int) -> dict[str, Any]:
        healthy = self._healthy()
        request = Request(prompt_tokens, max_tokens)
        modes = []
        for label, (mode, _) in self._router.modes.items():
            gap = (
                self._router._engine_gap(mode, healthy)
                or self._router._role_gap(mode)
                or self._router._executor_gap(mode)
            )
            est = estimate(mode, request)
            modes.append({
                "mode": label, "runnable": gap is None,
                "estimate_s": {"ttft": est.ttft_s, "total": est.total_s},
                **({"reason": gap} if gap else {}),
            })
        try:
            decision = self._router.decide(prompt_tokens, max_tokens, AUTO, healthy)
            chosen = decision.mode
        except RouteError:
            chosen = None
        return {"prompt_tokens": prompt_tokens, "max_tokens": max_tokens,
                "chosen": chosen, "modes": modes}


def load_splice(
    path: Path, spec_url: str | None = None, spec: SpecExecutor | None = None
) -> Splice:
    """Route file + optional spec executor. `specfabric_executor` in the
    route file, or a configured spec service, ungates SpecFabric modes.
    A `"spec_url"` rendered into the route file wires the same executor —
    that is how a service-managed door (fixed unit ExecStart) reaches it;
    the flag wins when both are given."""
    router = load_router(path)
    if spec is None:
        if spec_url is None:
            spec_url = json.loads(path.read_text(encoding="utf-8")).get("spec_url") or None
        if spec_url:
            spec = HttpSpecExecutor(spec_url)
    return Splice(router, spec=spec)
