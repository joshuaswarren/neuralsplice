"""Relay one engine's chat completion stream, one SSE event at a time and byte for byte.

The engine's own events carry what a re-framed reply loses: per-token deltas, tool-call indexes and heartbeats.
A caller takes the first event before it answers its client, so an engine that fails early is still an HTTP error.
After that the status line is gone, and a failure becomes an error event in place of [DONE].
"""
from __future__ import annotations

import json
import re
from collections.abc import Generator
from http.client import HTTPException, HTTPResponse
from typing import Any

from .handoff import MAX_REPLY, stream_frames

BROKEN = (OSError, HTTPException, ValueError)  # what a dead, non-HTTP or nonsense engine raises


_BLANK = re.compile(rb"\s*")
_DATA_FIELD = re.compile(rb"(?:\A|(?<=[\r\n]))data:")
_DONE = re.compile(rb"[ \t\v\f]*\[DONE\][ \t\v\f]*(?=[\r\n]|$)")
StreamPart = bytes | memoryview


def _is_done(event: StreamPart | bytearray) -> bool:
    field = _DATA_FIELD.search(event)
    return field is not None and _DONE.match(event, field.end()) is not None


def _lines(block: bytes, blank_prefix: bool) -> Generator[tuple[int, bool]]:
    line = 0
    while (newline := block.find(b"\n", line)) >= 0:
        end = newline + 1
        yield end, blank_prefix and block[line] <= 32 and _BLANK.fullmatch(block, line, end) is not None
        blank_prefix, line = True, end


def _finish(pending: bytearray, part: memoryview) -> StreamPart:
    if not pending:
        return part
    pending.extend(part)
    return bytes(pending)


def _check_size(size: int) -> None:
    if size > MAX_REPLY:
        raise ValueError("oversized event")


def _events(response: HTTPResponse) -> Generator[StreamPart]:
    """Read promptly available blocks; copy only events crossing a block boundary."""
    pending = bytearray()
    has_line, blank_prefix = False, True
    while block := response.read1(min(65_536, MAX_REPLY + 1)):
        view = memoryview(block)
        start = end = 0
        for end, blank in _lines(block, blank_prefix):
            if not blank:
                has_line = True
                continue
            _check_size(len(pending) + end - start)
            if has_line:
                yield _finish(pending, view[start:end])
            pending.clear()
            has_line, start = False, end
        if start < len(block):
            _check_size(len(pending) + len(block) - start)
            pending.extend(view[start:])
        blank_prefix = (end > 0 or blank_prefix) and _BLANK.fullmatch(block, end) is not None
    if _is_done(pending):  # some servers close right after it, without the blank line
        yield bytes(pending.rstrip()) + b"\n\n"


def _data(event: bytes) -> bytes:
    if event.startswith(b"data:"):
        nl = event.find(b"\n")
        if nl == -1:
            return event[5:].strip()
        return event[5:nl].strip()
    return next((line[5:].strip() for line in event.splitlines() if line.startswith(b"data:")), b"")


def checked_answer(answer: Any) -> dict[str, Any]:
    if (not isinstance(answer, dict) or answer.get("error") is not None
            or not isinstance(answer.get("choices"), list) or not answer["choices"]
            or not isinstance(answer["choices"][0], dict)
            or not isinstance(answer["choices"][0].get("message"), dict)):
        raise ValueError("malformed chat reply")
    return answer


def _buffered(response: HTTPResponse) -> Generator[bytes]:
    raw = response.read(MAX_REPLY + 1)
    if len(raw) > MAX_REPLY:
        raise ValueError("oversized reply")
    try:
        frames = [frame.encode() for frame in stream_frames(checked_answer(json.loads(raw)))]
    except LookupError as error:
        raise ValueError(f"malformed chat reply: no {error}") from error
    yield from frames


def relay(response: HTTPResponse, engine: str) -> Generator[StreamPart]:
    """Raises one of BROKEN only before the first event."""
    if response.headers.get_content_type() != "text/event-stream":
        yield from _buffered(response)  # the engine ignored "stream" and sent one JSON reply
        return
    events = _events(response)
    first = next(events, None)
    if first is None:
        raise ValueError("closed the stream without an event")
    if data := _data(bytes(first)):
        frame = json.loads(data)
        if not isinstance(frame, dict) or frame.get("error") is not None:
            raise ValueError("opened the stream with an error")
    yield first
    problem = "ended the stream before [DONE]"
    try:
        for event in events:
            yield event
            if _is_done(event):
                return
    except BROKEN as error:
        problem = f"broke off mid-stream: {error}"
    yield b"data: " + json.dumps({"error": {"code": 502, "message": f"{engine} {problem}"}}).encode() + b"\n\n"
