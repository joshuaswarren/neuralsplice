"""Slot admission for SandRunes and upstream llama-server, not an OECP state transport.

SandRunes owns slot selection and exact token/LoRA matching. In particular,
pinning id_slot defeats its cache scheduler. A text fingerprint here only
orders arrivals; every caller still posts its full, independent chat.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from . import chat_stream
from .discovery import _get_json
from .recommend import classify_model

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


# Search the relay's memoryviews directly; ordinary deltas need no copy or JSON parse.
_REPORT = re.compile(rb'"(?:completion_tokens|predicted_n|error)"')


def output_tokens(reply: Mapping[str, Any]) -> int | None:
    """Only engine counts, never prompt size, SSE frame count or estimated text tokens."""
    for block, key in (("usage", "completion_tokens"), ("timings", "predicted_n")):
        section = reply.get(block)
        count = section.get(key) if isinstance(section, dict) else None
        if type(count) is int and 0 <= count < 2**63:
            return count
    return None


@dataclass
class SlotUsage:
    tokens: int | None = None

    def relay(self, events: Iterator[chat_stream.StreamPart]) -> Iterator[chat_stream.StreamPart]:
        """Usage frames are cumulative. Commit once, and only on a clean [DONE]."""
        reported = None
        failed = False
        for event in events:
            if _REPORT.search(event):
                try:
                    frame = json.loads(chat_stream._data(bytes(event)))
                except (ValueError, RecursionError):
                    frame = None
                if isinstance(frame, dict):
                    failed |= frame.get("error") is not None
                    if (count := output_tokens(frame)) is not None:
                        reported = count
            if reported is not None and not failed and chat_stream._is_done(event):
                self.tokens = reported
            yield event


@dataclass
class _Slot:
    active: bool = False
    admissions: int = 0
    tokens: int = 0
    seconds: float = 0.0


class SlotTelemetry:
    """One row per concurrent Composer grant, not a claim about SandRunes' physical id_slot."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._slots: dict[str, list[_Slot]] = {}

    @contextmanager
    def admit(self, engine: str) -> Iterator[SlotUsage]:
        # Called only while holding a pool grant, so storage is bounded by the pool width.
        with self._lock:
            slots = self._slots.setdefault(engine, [])
            slot = next((s for s in slots if not s.active), None)
            if slot is None:
                slot = _Slot()
                slots.append(slot)
            slot.active = True
            slot.admissions += 1
        usage = SlotUsage()
        start = time.monotonic()
        try:
            yield usage
        finally:
            elapsed = time.monotonic() - start
            with self._lock:
                slot.active = False
                if usage.tokens is not None and elapsed > 0:
                    slot.tokens += usage.tokens
                    slot.seconds += elapsed

    def snapshot(self) -> dict[str, Any]:
        """Time-weight each logical slot's measured chats, then average the observed slots equally."""
        with self._lock:
            rates = {
                engine: [s.tokens / s.seconds if s.seconds else None for s in slots]
                for engine, slots in self._slots.items()
            }
            measured = [rate for row in rates.values() for rate in row if rate is not None]
            all_slots = [slot for slots in self._slots.values() for slot in slots]
            return {
                "concurrent_agent_slots": sum(s.active for s in all_slots),
                "slot_admissions_total": sum(s.admissions for s in all_slots),
                "completion_tokens_total": sum(s.tokens for s in all_slots),
                "per_slot_tokens_per_second": rates,
                "avg_tokens_per_second_per_slot": sum(measured) / len(measured) if measured else None,
            }


class SlotPool:
    """Bound chat readers; a queued handoff/erase takes priority over new readers."""

    def __init__(self, width: int, *, share: bool, replay: bool = False, upstream: bool = False) -> None:
        self.width = width
        self.upstream = upstream
        self.replay = replay
        self.share = share and not replay
        self._changed = threading.Condition()
        self._active = self._writers = 0
        self._waiting: dict[object, bytes | None] = {}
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

    def _next_chat(self) -> object | None:
        if self._writers or self._active >= self.width:
            return None
        # FIFO among eligible chats: a blocked prefix must not idle another slot.
        return next((ticket for ticket, key in self._waiting.items() if key not in self._prefilling), None)

    def _admit(self, key: bytes | None) -> bytes | None:
        """Reserve a slot and return the cold prefix whose followers must wait."""
        with self._changed:
            ticket = object()
            self._waiting[ticket] = key
            try:
                self._changed.wait_for(lambda: self._next_chat() is ticket)
                self._active += 1
                if key is not None and key in self._warm:
                    self._warm.move_to_end(key)
                    return None
                if key is not None:
                    self._prefilling.add(key)
                elif self._warm:
                    self._warm.popitem(last=False)
                return key
            finally:
                del self._waiting[ticket]
                # A single delta can unblock several slots, regardless of wake order.
                if self._next_chat() is not None:
                    self._changed.notify_all()

    @contextmanager
    def chat(self, body: Mapping[str, Any], *, stream: bool) -> Iterator[Callable[[], None] | None]:
        # A hybrid cannot copy a generating slot's KV: the GDP checkpoint
        # must match too. Wait for that slot to be idle for native replay,
        # even for buffered requests. Other prefixes can still run in parallel.
        key = self._admit(prefix_hint(body) if self.replay or (self.share and stream) else None)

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
            yield ready if key is not None and self.share else None
        finally:
            with self._changed:
                self._active -= 1
                if key is not None:
                    self._prefilling.remove(key)
                self._changed.notify_all()


def _nano(*labels: Any) -> bool:
    return any(isinstance(label, str) and classify_model(label) in {"nemochonk", "mistral5"}
               for label in labels)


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
            matches = [m for m in models if isinstance(m, Mapping) and m.get("model_id") == model]
            return (len(matches) == 1 and not _nano(matches[0].get("architecture"))
                    and isinstance(matches[0].get("exactness"), Mapping)
                    and matches[0]["exactness"].get("rollback_strategy") == "native_truncate")
        return False
    return False


def probe(url: str, model: str, config: Any, timeout: float, *,
          upstream: bool = False, aliases: tuple[str, ...] = ()) -> SlotPool:
    """Validate opt-in once at route load. L0 alone proves neither slots nor unified KV."""
    key = "llamacpp_slots" if upstream else "sandrunes_slots"
    allowed = {"max_inflight"} if upstream else {"max_inflight", "unified_kv"}
    if not isinstance(config, dict) or config.keys() - allowed:
        raise ValueError(f"{key} accepts only {sorted(allowed)}")
    limit = config.get("max_inflight")
    unified = config.get("unified_kv", False)
    if type(limit) is not int or not 1 <= limit <= 32 or type(unified) is not bool:
        raise ValueError(f"invalid {key}: max_inflight must be an integer (1..32), unified_kv a boolean")
    props = _get_json(f"{url}/props", timeout)
    slots = props.get("total_slots")
    if type(slots) is not int or slots < 1:
        raise ValueError(f"{key} requires /props with total_slots")
    width = min(limit, slots)
    replay = _nano(model, *aliases, props.get("model_path"), props.get("model_alias"), props.get("architecture"))
    if upstream:
        if "sandrune_multipliers" in props or not isinstance(props.get("default_generation_settings"), Mapping):
            raise ValueError("llamacpp_slots requires upstream llama.cpp /props")
        return SlotPool(width, share=False, replay=replay, upstream=True)
    multipliers = props.get("sandrune_multipliers")
    if not isinstance(multipliers, Mapping):
        raise ValueError("sandrunes_slots requires SandRunes /props with total_slots")
    flags = multipliers.get("enabled_flags")
    share = (not replay and unified and width > 1 and isinstance(flags, Mapping)
             and flags.get("radix_prefix") is True and _native_truncate(url, model, timeout))
    return SlotPool(width, share=share, replay=replay)
