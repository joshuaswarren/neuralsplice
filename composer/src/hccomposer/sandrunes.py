"""Admission for a SandRunes HTTP server, not an OECP state transport.

SandRunes owns slot selection and exact token/LoRA matching. In particular,
pinning id_slot defeats its cache scheduler. A text fingerprint here only
orders arrivals; every caller still posts its full, independent chat.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from .discovery import _get_json

# Enough shared text to amortize waiting for a cold prefill. Bound the work
# independently of context length; this is NOT a token count or a cache key.
_PREFIX_CHARS = 16 * 1024


def prefix_hint(body: Mapping[str, Any]) -> bytes | None:
    if body.get("cache_prompt", True) is not True or any(
        k in body for k in ("tools", "lora", "chat_template_kwargs", "reasoning_effort", "enable_thinking")
    ):
        return None
    messages = body.get("messages")
    if not isinstance(messages, list):
        return None
    digest = hashlib.sha256()
    left = _PREFIX_CHARS
    for message in messages[:64]:
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            return None
        role, text = message["role"], message["content"]
        if role not in ("system", "user", "assistant", "developer") or not isinstance(text, str):
            return None
        chunk = text[:left].encode("utf-8", "surrogatepass")
        digest.update(role.encode())
        digest.update(len(chunk).to_bytes(4, "little"))
        digest.update(chunk)
        left -= len(text)
        if left <= 0:
            return digest.digest()
    return None


def generating(event: bytes) -> bool:
    """A ping, role announcement or prompt-progress event isn't a KV donor."""
    for line in event.splitlines():
        if line.startswith(b"data:"):
            try:
                delta = json.loads(line[5:])["choices"][0]["delta"]
            except (ValueError, KeyError, IndexError, TypeError):
                return False
            return isinstance(delta, dict) and any(delta.get(k) for k in ("content", "reasoning_content", "tool_calls"))
    return False


class SlotPool:
    """Bound chat readers; a queued handoff/erase takes priority over new readers."""

    def __init__(self, width: int, *, share: bool) -> None:
        self.width = width
        self.share = share
        self._changed = threading.Condition()
        self._active = self._writers = 0
        self._prefilling: set[bytes] = set()
        # At most one scheduling hint per slot; never store text or claim a hit.
        self._warm: OrderedDict[bytes, None] = OrderedDict()
        self._health_lock = threading.Lock()
        self._healthy_until = 0.0

    def healthy(self, check: Callable[[], bool]) -> bool:
        # One /v1/models round trip per burst. Never hold admission during I/O.
        with self._health_lock:
            if time.monotonic() < self._healthy_until:
                return True
            if not check():
                return False
            self._healthy_until = time.monotonic() + 1.0
            return True

    def invalidate_health(self) -> None:
        with self._health_lock:
            self._healthy_until = 0.0

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        with self._changed:
            self._writers += 1
            try:
                self._changed.wait_for(lambda: not self._active)
                self._active = self.width
                self._warm.clear()
            finally:
                self._writers -= 1
        try:
            yield
        finally:
            with self._changed:
                self._active = 0
                self._changed.notify_all()

    @contextmanager
    def chat(self, body: Mapping[str, Any], *, stream: bool) -> Iterator[Callable[[], None] | None]:
        # A buffered response cannot signal generation before decode finishes.
        key = prefix_hint(body) if self.share and stream else None
        with self._changed:
            self._changed.wait_for(lambda: not self._writers and self._active < self.width
                                   and key not in self._prefilling)
            self._active += 1
            if key is not None and key in self._warm:
                self._warm.move_to_end(key)
                key = None
            elif key is not None:
                self._prefilling.add(key)
            elif self._warm:
                self._warm.popitem(last=False)

        def ready() -> None:
            nonlocal key
            if key is None:
                return
            # With unified KV, KV-01 may seq_cp from a GENERATING slot, not
            # one still processing the prompt. Wake siblings before yielding
            # the delta to a possibly slow downstream client.
            with self._changed:
                self._prefilling.remove(key)
                if len(self._warm) == self.width:
                    self._warm.popitem(last=False)
                self._warm[key] = None
                key = None
                self._changed.notify_all()

        try:
            yield ready if key is not None else None
        finally:
            with self._changed:
                self._active -= 1
                if key is not None:
                    self._prefilling.remove(key)
                self._changed.notify_all()


def _native_truncate(url: str, model: str, timeout: float) -> bool:
    # KV-01 explicitly excludes recurrent/hybrid models. L0 advertises
    # checkpoint_replay for these, even with radix_prefix switched on.
    for path in ("/.well-known/oecp", "/v1/oecp/capabilities"):
        try:
            caps = _get_json(url + path, timeout)
        except (OSError, ValueError):
            continue
        engine, levels, models = caps.get("engine"), caps.get("supported_levels"), caps.get("models")
        if (caps.get("oecp_version") == "1.0" and isinstance(engine, Mapping) and engine.get("name") == "sandrune"
                and isinstance(levels, list) and any(type(level) is int and level == 0 for level in levels)
                and isinstance(models, list)):
            return any(isinstance(m, Mapping) and m.get("model_id") == model
                       and isinstance(m.get("exactness"), Mapping)
                       and m["exactness"].get("rollback_strategy") == "native_truncate" for m in models)
        return False
    return False


def probe(url: str, model: str, config: Any, timeout: float) -> SlotPool:
    """Validate opt-in once at route load. L0 alone proves neither slots nor unified KV."""
    if not isinstance(config, dict) or config.keys() - {"max_inflight", "unified_kv"}:
        raise ValueError("sandrunes_slots expects max_inflight and optional unified_kv")
    limit = config.get("max_inflight")
    unified = config.get("unified_kv", False)
    if type(limit) is not int or not 1 <= limit <= 32 or type(unified) is not bool:
        raise ValueError("sandrunes_slots requires integer max_inflight (1..32) and boolean unified_kv")
    props = _get_json(f"{url}/props", timeout)
    slots = props.get("total_slots")
    multipliers = props.get("sandrune_multipliers")
    if not isinstance(multipliers, Mapping) or type(slots) is not int or slots < 1:
        raise ValueError("sandrunes_slots requires SandRunes /props with total_slots")
    width = min(limit, slots)
    flags = multipliers.get("enabled_flags")
    share = (unified and width > 1 and isinstance(flags, Mapping) and flags.get("radix_prefix") is True
             and _native_truncate(url, model, timeout))
    return SlotPool(width, share=share)
