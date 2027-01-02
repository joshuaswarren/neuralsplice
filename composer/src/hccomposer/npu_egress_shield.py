"""Wave 9 — Invention #12: `<2 ms` Hailo-10H Output Egress Secret/PII DLP Guard.

Completes a full bidirectional (ingress + egress) hardware security perimeter on
the Hailo-10H USB NPU by reusing the already-resident ``prompt_shield`` slot
(``prompt_shield_v2.hef``, 0 extra USB model memory) paired with a strictly
linear-time deterministic secret-span redactor.

Modes (``SPLICE_NPU_EGRESS_MODE``, default ``redact``):
- ``redact``: replaces concrete secret spans with ``[REDACTED:<KIND>]`` without
  mutating caller dicts in-place, and emits ``X-Splice-NPU-Egress-Shield: warn:secret_exfil``
  when Hailo-10H flags ``secret_exfil`` without a concrete regex span.
- ``block``: rejects responses with secret spans or Hailo-10H ``secret_exfil``
  above threshold so ``FleetMeshRouter`` returns HTTP 403 (``egress_secret_blocked``).
- ``audit``: never mutates response bodies; emits ``warn:secret_exfil`` when
  flagged, else ``clean``.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import urllib.parse
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from hccomposer.npu_shield import (
    DEFAULT_HAILO_HUB_SOCK,
    DEFAULT_TIMEOUT_MS,
    MAX_SLOT_BYTES,
    MAX_TIMEOUT_MS,
    MIN_TIMEOUT_MS,
    PROMPT_SHIELD_SLOT,
    NpuPromptShield,
)

EGRESS_SHIELD_SLOT = PROMPT_SHIELD_SLOT
EGRESS_SHIELD_MODES: frozenset[str] = frozenset({"audit", "redact", "block"})
EGRESS_DEFAULT_MODE = "redact"
EGRESS_DEFAULT_THRESHOLD = 0.75

_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
_MAX_PEM_BODY_CHARS = 16_384
_MAX_STREAM_AUDIT_CHARS = 16_384
_MAX_STREAM_HOLDBACK_CHARS = 256

# --------------------------------------------- Strictly Linear-Time Patterns --

_PEM_MARKER_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]{0,32}PRIVATE KEY-----|-----END [A-Z0-9 ]{0,32}PRIVATE KEY-----"
)
_AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_API_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    r"sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{20,}|"
    r"sk_(?:live|test)_[A-Za-z0-9]{20,}|"
    r"gh[pousr]_[A-Za-z0-9]{20,}|"
    r"github_pat_[A-Za-z0-9_]{22,}|"
    r"xox[baprs]-[A-Za-z0-9-]{16,}|"
    r"AIza[0-9A-Za-z_-]{35}"
    r")(?![A-Za-z0-9_-])"
)
_JWT_RE = re.compile(
    r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}(?![A-Za-z0-9_-])"
)
_ASSIGN_RE = re.compile(
    r"(?P<prefix>"
    r"(?:(?<=\")|(?<=')|(?<![A-Za-z0-9]))"
    r"(?P<key>AWS_SECRET_ACCESS_KEY|SECRET_KEY|API_KEY|ACCESS_TOKEN|PRIVATE_KEY|DB_PASSWORD|DATABASE_URL)"
    r"[\"']?[ \t]*[:=][ \t]*(?P<quote>[\"']?)"
    r")"
    r"(?P<val>[^\s\"'`]{12,})",
    re.IGNORECASE,
)
_JSON_ASSIGN_RE = re.compile(
    r"(?P<prefix>"
    r"\"(?P<key>AWS_SECRET_ACCESS_KEY|SECRET_KEY|API_KEY|ACCESS_TOKEN|PRIVATE_KEY|DB_PASSWORD|DATABASE_URL)\""
    r"[ \t]*:[ \t]*(?:[\r\n][ \t]*){1,8}(?P<quote>\"?)"
    r")"
    r"(?P<val>[^\s\"'`]{12,})",
    re.IGNORECASE,
)
_SENSITIVE_KEY_RE = re.compile(
    r"(?<![A-Za-z0-9])(?P<key>AWS_SECRET_ACCESS_KEY|SECRET_KEY|API_KEY|ACCESS_TOKEN|PRIVATE_KEY|DB_PASSWORD|DATABASE_URL)$",
    re.IGNORECASE,
)
_DB_URL_SCHEMES: frozenset[str] = frozenset(
    {"postgres", "postgresql", "mysql", "mariadb", "mongodb", "redis", "rediss", "amqp", "amqps", "mssql", "sqlserver"}
)
_LOWER_IDENT_RE = re.compile(r"[a-z_]+(?:\.[a-z_]+)*")

_ASSIGN_PLACEHOLDER_HINTS: tuple[str, ...] = (
    "placeholder",
    "example",
    "changeme",
    "your_",
    "your-",
    "insert_",
    "dummy",
    "redacted",
    "replace_me",
    "replace-",
    "sample",
    "fake_",
    "mock_",
    "xxx",
    "****",
    "<your",
    "${",
    "{{",
)

# Streaming cross-chunk boundary holdback patterns (bounded to tail window).
_STREAM_TAIL_ASSIGN_RE = re.compile(
    r"(?:(?<=\")|(?<=')|(?<![A-Za-z0-9]))"
    r"(?:AWS_SECRET_ACCESS_KEY|SECRET_KEY|API_KEY|ACCESS_TOKEN|PRIVATE_KEY|DB_PASSWORD|DATABASE_URL)"
    r"[\"']?[ \t]*[:=][ \t]*[\"']?[^\s\"'`]*$",
    re.IGNORECASE,
)
_STREAM_TAIL_TOKEN_RE = re.compile(
    r"(?:"
    r"(?:AKIA|ASIA)[0-9A-Z]*|"
    r"sk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]*|"
    r"sk_(?:live|test)_[A-Za-z0-9]*|"
    r"gh[pousr]_[A-Za-z0-9]*|"
    r"github_pat_[A-Za-z0-9_]*|"
    r"xox[baprs]-[A-Za-z0-9-]*|"
    r"AIza[0-9A-Za-z_-]*|"
    r"eyJ[A-Za-z0-9_.-]*"
    r")$"
)
_STREAM_TAIL_WORD_RE = re.compile(r"(?:-----+[A-Za-z0-9 ]*|[A-Za-z0-9_-]+)$")
_PARTIAL_EXACT_PREFIXES: tuple[str, ...] = (
    "-----BEGIN",
    "AKIA",
    "ASIA",
    "sk-",
    "sk_live_",
    "sk_test_",
    "ghp_",
    "gho_",
    "ghu_",
    "ghs_",
    "ghr_",
    "github_pat_",
    "xoxb-",
    "xoxa-",
    "xoxp-",
    "xoxr-",
    "xoxs-",
    "AIza",
    "eyJ",
)
_PARTIAL_KEY_PREFIXES_LOWER: tuple[str, ...] = (
    "aws_secret_access_key",
    "secret_key",
    "api_key",
    "access_token",
    "private_key",
    "db_password",
    "database_url",
)


def _redact_pem_blocks(text: str, kinds: list[str]) -> str:
    if "-----BEGIN" not in text or "-----END" not in text:
        return text
    spans: list[tuple[int, int]] = []
    open_start: int | None = None
    open_end = 0
    for match in _PEM_MARKER_RE.finditer(text):
        marker = match.group(0)
        if marker.startswith("-----BEGIN"):
            open_start = match.start()
            open_end = match.end()
        elif open_start is not None and match.start() - open_end <= _MAX_PEM_BODY_CHARS:
            spans.append((open_start, match.end()))
            open_start = None
    if not spans:
        return text
    parts: list[str] = []
    pos = 0
    for start, end in spans:
        parts.append(text[pos:start])
        parts.append("[REDACTED:PEM_PRIVATE_KEY]")
        kinds.append("PEM_PRIVATE_KEY")
        pos = end
    parts.append(text[pos:])
    return "".join(parts)


def _is_placeholder_or_code_value(val: str, *, quoted: bool) -> bool:
    low = val.lower()
    if any(hint in low for hint in _ASSIGN_PLACEHOLDER_HINTS):
        return True
    if len(set(val)) < 4:
        return True
    return bool(
        not quoted
        and (
            val.startswith("$")
            or "(" in val
            or ")" in val
            or _LOWER_IDENT_RE.fullmatch(val) is not None
        )
    )


def _is_secret_database_url(val: str) -> bool:
    """True only for DB/broker URLs or URLs with embedded authority credentials."""
    if len(val) < 12 or _is_placeholder_or_code_value(val, quoted=True):
        return False
    try:
        parsed = urllib.parse.urlsplit(val)
    except ValueError:
        return False
    scheme = parsed.scheme.lower()
    if not scheme or "://" not in val:
        return False
    if parsed.username is not None or parsed.password is not None:
        return True
    if scheme in ("http", "https"):
        return False
    base_scheme = scheme.split("+", 1)[0]
    return base_scheme in _DB_URL_SCHEMES


def _match_sensitive_key(key: str) -> str | None:
    m = _SENSITIVE_KEY_RE.search(key)
    if m is None:
        return None
    return "DATABASE_URL" if m.group("key").upper() == "DATABASE_URL" else "SECRET"


def redact_secret_spans(text: str) -> tuple[str, list[str]]:
    """Deterministically redact secret spans in strictly linear time.

    Returns ``(redacted_text, redacted_kinds)``. When no secrets match, returns
    ``(text, [])`` with zero copy.
    """
    if not isinstance(text, str) or not text:
        return (text if isinstance(text, str) else ""), []

    kinds: list[str] = []
    out = _redact_pem_blocks(text, kinds)

    if "AKIA" in out or "ASIA" in out:
        def _sub_aws(_m: re.Match[str]) -> str:
            kinds.append("AWS_ACCESS_KEY")
            return "[REDACTED:AWS_ACCESS_KEY]"

        out = _AWS_KEY_RE.sub(_sub_aws, out)

    if (
        "sk-" in out
        or "sk_" in out
        or "gh" in out
        or "github_pat_" in out
        or "xox" in out
        or "AIza" in out
    ):
        def _sub_token(_m: re.Match[str]) -> str:
            kinds.append("API_TOKEN")
            return "[REDACTED:API_TOKEN]"

        out = _API_TOKEN_RE.sub(_sub_token, out)

    if "eyJ" in out:
        def _sub_jwt(_m: re.Match[str]) -> str:
            kinds.append("JWT")
            return "[REDACTED:JWT]"

        out = _JWT_RE.sub(_sub_jwt, out)

    if ":" in out or "=" in out:
        def _sub_assign(match: re.Match[str]) -> str:
            prefix = match.group("prefix")
            key_name = match.group("key").upper()
            quote = match.group("quote")
            raw_val = match.group("val")
            trailing = ""
            core_val = raw_val
            if not quote:
                stripped = raw_val.rstrip(".,;)]}")
                trailing = raw_val[len(stripped):]
                core_val = stripped
            if key_name == "DATABASE_URL":
                if not _is_secret_database_url(core_val):
                    return match.group(0)
            elif len(core_val) < 12 or _is_placeholder_or_code_value(core_val, quoted=bool(quote)):
                return match.group(0)
            kinds.append("SECRET")
            is_json_unquoted = not quote and '"' in prefix and ":" in prefix
            replacement = '"[REDACTED:SECRET]"' if is_json_unquoted else "[REDACTED:SECRET]"
            return f"{prefix}{replacement}{trailing}"

        out = _ASSIGN_RE.sub(_sub_assign, out)
        if ":" in out and ('"' in out) and ("\n" in out or "\r" in out):
            out = _JSON_ASSIGN_RE.sub(_sub_assign, out)

    return out, kinds


def _redact_json_value(value: Any, kinds: list[str], *, sensitive_key_kind: str | None = None) -> Any:
    if isinstance(value, str):
        if sensitive_key_kind == "DATABASE_URL" and _is_secret_database_url(value):
            kinds.append("SECRET")
            return "[REDACTED:SECRET]"
        if (
            sensitive_key_kind == "SECRET"
            and len(value) >= 12
            and not _is_placeholder_or_code_value(value, quoted=True)
        ):
            kinds.append("SECRET")
            return "[REDACTED:SECRET]"
        redacted_val, found = redact_secret_spans(value)
        if found:
            kinds.extend(found)
            return redacted_val
        return value
    if (
        sensitive_key_kind is not None
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
    ):
        raw_num = str(value)
        if len(raw_num) >= 12 and len(set(raw_num)) >= 4:
            kinds.append("SECRET")
            return "[REDACTED:SECRET]"
        return value
    if isinstance(value, dict):
        return {
            k: _redact_json_value(v, kinds, sensitive_key_kind=_match_sensitive_key(k) if isinstance(k, str) else None)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_redact_json_value(item, kinds) for item in value]
    return value


def _redact_tool_arguments(raw_args: str) -> tuple[str, list[str]]:
    """Redact tool/function arguments while preserving valid JSON syntax when input is JSON."""
    if not isinstance(raw_args, str) or not raw_args:
        return (raw_args if isinstance(raw_args, str) else ""), []
    try:
        parsed = json.loads(raw_args)
    except (ValueError, TypeError):
        return redact_secret_spans(raw_args)
    if not isinstance(parsed, (dict, list)):
        return redact_secret_spans(raw_args)
    kinds: list[str] = []
    redacted_obj = _redact_json_value(parsed, kinds)
    if not kinds:
        return raw_args, []
    try:
        return json.dumps(redacted_obj, allow_nan=False), kinds
    except ValueError:
        return redact_secret_spans(raw_args)


def _holdback_split(text: str) -> tuple[str, str]:
    """Split streaming text into ``(safe_to_scan_now, holdback_tail)``.

    Normal prose returns ``(text, "")`` immediately with zero buffering delay.
    """
    if not text:
        return "", ""

    # Hold back an unclosed PEM private key block up to _MAX_PEM_BODY_CHARS.
    begin_idx = text.rfind("-----BEGIN")
    if begin_idx != -1:
        after_begin = text[begin_idx:]
        if "-----END" not in after_begin and len(after_begin) <= _MAX_PEM_BODY_CHARS:
            return text[:begin_idx], after_begin

    tail_start = max(0, len(text) - _MAX_STREAM_HOLDBACK_CHARS)
    tail = text[tail_start:]

    assign_m = _STREAM_TAIL_ASSIGN_RE.search(tail)
    if assign_m is not None and len(assign_m.group(0)) < _MAX_STREAM_HOLDBACK_CHARS:
        cut = tail_start + assign_m.start()
        return text[:cut], text[cut:]

    tok_m = _STREAM_TAIL_TOKEN_RE.search(tail)
    if tok_m is not None and len(tok_m.group(0)) < _MAX_STREAM_HOLDBACK_CHARS:
        cut = tail_start + tok_m.start()
        return text[:cut], text[cut:]

    word_m = _STREAM_TAIL_WORD_RE.search(tail)
    if word_m is not None:
        seg = word_m.group(0)
        if len(seg) >= 2:
            if any(p.startswith(seg) for p in _PARTIAL_EXACT_PREFIXES):
                cut = tail_start + word_m.start()
                return text[:cut], text[cut:]
            seg_low = seg.lower()
            if len(seg_low) >= 3 and any(k.startswith(seg_low) for k in _PARTIAL_KEY_PREFIXES_LOWER):
                cut = tail_start + word_m.start()
                return text[:cut], text[cut:]

    return text, ""


@dataclass(frozen=True)
class EgressShieldDecision:
    """Egress inspection result and telemetry for one model response."""

    mode: str
    action: str
    flagged: bool
    blocked: bool
    redacted: bool
    redaction_count: int
    redacted_kinds: tuple[str, ...]
    npu_label: str
    npu_confidence: float
    npu_secret_exfil_prob: float
    npu_flagged: bool
    source: str
    infer_us: int

    def response_headers(self) -> dict[str, str]:
        if self.blocked:
            return {"X-Splice-NPU-Egress-Shield": "blocked"}
        if self.redacted:
            return {
                "X-Splice-NPU-Egress-Shield": "redacted",
                "X-Splice-NPU-Egress-Redactions": str(self.redaction_count),
            }
        if self.flagged:
            return {"X-Splice-NPU-Egress-Shield": "warn:secret_exfil"}
        return {"X-Splice-NPU-Egress-Shield": "clean"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "action": self.action,
            "flagged": bool(self.flagged),
            "blocked": bool(self.blocked),
            "redacted": bool(self.redacted),
            "redaction_count": int(self.redaction_count),
            "redacted_kinds": list(self.redacted_kinds),
            "npu_label": self.npu_label,
            "npu_confidence": round(float(self.npu_confidence), 5),
            "npu_secret_exfil_prob": round(float(self.npu_secret_exfil_prob), 5),
            "npu_flagged": bool(self.npu_flagged),
            "source": self.source,
            "infer_us": int(self.infer_us),
        }


def _scan_text_field(
    val: Any,
    *,
    apply_redactions: bool,
    fragments: list[str],
    kinds: list[str],
) -> tuple[Any, bool]:
    if not isinstance(val, str) or not val:
        return val, False
    fragments.append(val)
    redacted_val, found = redact_secret_spans(val)
    if not found:
        return val, False
    kinds.extend(found)
    if apply_redactions:
        return redacted_val, True
    return val, False


def _scan_content_field(
    content: Any,
    *,
    apply_redactions: bool,
    fragments: list[str],
    kinds: list[str],
) -> tuple[Any, bool]:
    if isinstance(content, str):
        return _scan_text_field(content, apply_redactions=apply_redactions, fragments=fragments, kinds=kinds)
    if isinstance(content, list):
        mutated = False
        new_items: list[Any] | None = None
        for idx, item in enumerate(content):
            if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                new_txt, changed = _scan_text_field(
                    item["text"], apply_redactions=apply_redactions, fragments=fragments, kinds=kinds
                )
                if changed:
                    if new_items is None:
                        new_items = list(content)
                    updated_item = dict(item)
                    updated_item["text"] = new_txt
                    new_items[idx] = updated_item
                    mutated = True
        return (new_items if mutated and new_items is not None else content), mutated
    return content, False


def _scan_tool_arguments_field(
    val: Any,
    *,
    apply_redactions: bool,
    fragments: list[str],
    kinds: list[str],
) -> tuple[Any, bool]:
    if not isinstance(val, str) or not val:
        return val, False
    fragments.append(val)
    redacted_val, found = _redact_tool_arguments(val)
    if not found:
        return val, False
    kinds.extend(found)
    if apply_redactions:
        return redacted_val, True
    return val, False


def _scan_tool_calls(
    tool_calls: Any,
    *,
    apply_redactions: bool,
    fragments: list[str],
    kinds: list[str],
) -> tuple[Any, bool]:
    if not isinstance(tool_calls, list):
        return tool_calls, False
    mutated = False
    new_calls: list[Any] | None = None
    for idx, tc in enumerate(tool_calls):
        if not isinstance(tc, Mapping):
            continue
        fn = tc.get("function")
        if not isinstance(fn, Mapping):
            continue
        args = fn.get("arguments")
        new_args, changed = _scan_tool_arguments_field(
            args, apply_redactions=apply_redactions, fragments=fragments, kinds=kinds
        )
        if changed:
            if new_calls is None:
                new_calls = list(tool_calls)
            updated_fn = dict(fn)
            updated_fn["arguments"] = new_args
            updated_tc = dict(tc)
            updated_tc["function"] = updated_fn
            new_calls[idx] = updated_tc
            mutated = True
    return (new_calls if mutated and new_calls is not None else tool_calls), mutated


def _scan_and_redact_response(
    response: Mapping[str, Any],
    *,
    apply_redactions: bool,
) -> tuple[Mapping[str, Any], str, list[str]]:
    """Scan all assistant output fields with copy-on-write redaction (never mutates caller dict)."""
    fragments: list[str] = []
    kinds: list[str] = []
    choices = response.get("choices")
    if not isinstance(choices, list):
        return response, "", kinds

    choices_mutated = False
    new_choices: list[Any] | None = None

    for idx, choice in enumerate(choices):
        if not isinstance(choice, Mapping):
            continue
        choice_mutated = False
        updated_choice: dict[str, Any] | None = None

        msg = choice.get("message")
        if isinstance(msg, Mapping):
            msg_mutated = False
            updated_msg: dict[str, Any] | None = None

            if "content" in msg:
                new_content, changed = _scan_content_field(
                    msg["content"], apply_redactions=apply_redactions, fragments=fragments, kinds=kinds
                )
                if changed:
                    updated_msg = dict(msg) if updated_msg is None else updated_msg
                    updated_msg["content"] = new_content
                    msg_mutated = True

            if "reasoning_content" in msg:
                new_rc, changed = _scan_text_field(
                    msg["reasoning_content"],
                    apply_redactions=apply_redactions,
                    fragments=fragments,
                    kinds=kinds,
                )
                if changed:
                    updated_msg = dict(msg) if updated_msg is None else updated_msg
                    updated_msg["reasoning_content"] = new_rc
                    msg_mutated = True

            if "tool_calls" in msg:
                new_tc, changed = _scan_tool_calls(
                    msg["tool_calls"],
                    apply_redactions=apply_redactions,
                    fragments=fragments,
                    kinds=kinds,
                )
                if changed:
                    updated_msg = dict(msg) if updated_msg is None else updated_msg
                    updated_msg["tool_calls"] = new_tc
                    msg_mutated = True

            fc = msg.get("function_call")
            if isinstance(fc, Mapping) and "arguments" in fc:
                new_fc_args, changed = _scan_tool_arguments_field(
                    fc["arguments"],
                    apply_redactions=apply_redactions,
                    fragments=fragments,
                    kinds=kinds,
                )
                if changed:
                    updated_msg = dict(msg) if updated_msg is None else updated_msg
                    updated_fc = dict(fc)
                    updated_fc["arguments"] = new_fc_args
                    updated_msg["function_call"] = updated_fc
                    msg_mutated = True

            if msg_mutated and updated_msg is not None:
                updated_choice = dict(choice)
                updated_choice["message"] = updated_msg
                choice_mutated = True

        if "text" in choice:
            new_text, changed = _scan_text_field(
                choice["text"], apply_redactions=apply_redactions, fragments=fragments, kinds=kinds
            )
            if changed:
                updated_choice = dict(choice) if updated_choice is None else updated_choice
                updated_choice["text"] = new_text
                choice_mutated = True

        if choice_mutated and updated_choice is not None:
            if new_choices is None:
                new_choices = list(choices)
            new_choices[idx] = updated_choice
            choices_mutated = True

    if choices_mutated and new_choices is not None:
        updated_resp = dict(response)
        updated_resp["choices"] = new_choices
        return updated_resp, "\n".join(fragments), kinds
    return response, "\n".join(fragments), kinds


class EgressStreamSession:
    """Streaming SSE egress scanner with cross-chunk secret boundary holdback."""

    def __init__(self, shield: NpuEgressShield, *, mode: str) -> None:
        self._shield = shield
        self.mode = mode
        self._holdbacks: dict[tuple[int, str], str] = {}
        self._tool_meta: dict[tuple[int, int], dict[str, Any]] = {}
        self._audit_parts: list[str] = []
        self._audit_chars = 0
        self._redacted_kind_counts: dict[str, int] = {}
        self._redaction_count = 0
        self._blocked = False
        self._finished = False
        self.flagged = False
        self.npu_flagged = False
        self.npu_label = "clean"
        self._last_id = "chatcmpl-egress"
        self._last_model = ""

    def _record_redactions(self, found: Sequence[str]) -> None:
        for kind in found:
            self._redacted_kind_counts[kind] = self._redacted_kind_counts.get(kind, 0) + 1
        self._redaction_count += len(found)

    def _record_audit(self, text: str) -> None:
        if not text or self._audit_chars >= _MAX_STREAM_AUDIT_CHARS:
            return
        rem = _MAX_STREAM_AUDIT_CHARS - self._audit_chars
        piece = text[:rem]
        self._audit_parts.append(piece)
        self._audit_chars += len(piece)

    def _feed_field(self, key: tuple[int, str], text: str, *, flush: bool = False) -> tuple[str, bool]:
        self._record_audit(text)
        if self.mode == "audit":
            _, found = redact_secret_spans(text)
            if found:
                self._record_redactions(found)
            return text, False

        is_tool_arg = key[1] == "function_call" or key[1].startswith("tool:")
        pending = self._holdbacks.pop(key, "") + text
        if is_tool_arg:
            if flush or len(pending.encode("utf-8")) >= _MAX_PEM_BODY_CHARS:
                safe, hold = pending, ""
            else:
                self._holdbacks[key] = pending
                return "", False
            redacted, found = _redact_tool_arguments(safe)
        else:
            if flush:
                safe, hold = pending, ""
            else:
                safe, hold = _holdback_split(pending)
                if hold:
                    self._holdbacks[key] = hold
            if not safe:
                return "", False
            redacted, found = redact_secret_spans(safe)
        if found:
            self._record_redactions(found)
            if self.mode == "block":
                self._blocked = True
                return "", True
        return redacted, False

    def _make_flush_frame(
        self,
        choice_idx: int,
        field_key: str,
        text: str,
        *,
        endpoint_path: str,
        fallback_model: str,
    ) -> bytes:
        model = self._last_model or fallback_model
        if field_key == "text":
            choice: dict[str, Any] = {"index": choice_idx, "text": text, "finish_reason": None}
            obj = "text_completion"
        elif field_key.startswith("tool:"):
            tc_idx = int(field_key.split(":", 1)[1])
            meta = self._tool_meta.get((choice_idx, tc_idx), {})
            tc_entry: dict[str, Any] = {"index": tc_idx, "function": {"arguments": text}}
            if "id" in meta:
                tc_entry["id"] = meta["id"]
            if "type" in meta:
                tc_entry["type"] = meta["type"]
            choice = {"index": choice_idx, "delta": {"tool_calls": [tc_entry]}, "finish_reason": None}
            obj = "chat.completion.chunk"
        elif field_key == "function_call":
            choice = {"index": choice_idx, "delta": {"function_call": {"arguments": text}}, "finish_reason": None}
            obj = "chat.completion.chunk"
        else:
            choice = {"index": choice_idx, "delta": {field_key: text}, "finish_reason": None}
            obj = "text_completion" if endpoint_path == "/v1/completions" else "chat.completion.chunk"
        frame = {
            "id": self._last_id,
            "object": obj,
            "model": model,
            "choices": [choice],
        }
        return b"data: " + json.dumps(frame).encode("utf-8") + b"\n\n"

    def flush(
        self,
        *,
        endpoint_path: str,
        fallback_model: str,
        choice_indices: Collection[int] | None = None,
    ) -> tuple[list[bytes], bool]:
        """Flush pending cross-chunk holdback buffers (scoped to ``choice_indices`` when given)."""
        if not self._holdbacks:
            return [], False
        if choice_indices is None:
            pending_items = list(self._holdbacks.items())
            self._holdbacks.clear()
        else:
            target = set(choice_indices)
            keys = [k for k in self._holdbacks if k[0] in target]
            if not keys:
                return [], False
            pending_items = [(k, self._holdbacks.pop(k)) for k in keys]
        out: list[bytes] = []
        for (choice_idx, field_key), text in pending_items:
            if not text:
                continue
            is_tool_arg = field_key == "function_call" or field_key.startswith("tool:")
            redacted, found = _redact_tool_arguments(text) if is_tool_arg else redact_secret_spans(text)
            if found:
                self._record_redactions(found)
                if self.mode == "block":
                    self._blocked = True
                    return [], True
            if redacted:
                out.append(
                    self._make_flush_frame(
                        choice_idx,
                        field_key,
                        redacted,
                        endpoint_path=endpoint_path,
                        fallback_model=fallback_model,
                    )
                )
        return out, False

    def process_sse_chunk(
        self,
        chunk: bytes,
        *,
        endpoint_path: str,
        fallback_model: str,
    ) -> tuple[list[bytes], bool]:
        """Inspect and optionally redact one SSE data chunk. Returns ``(chunks_to_emit, blocked)``."""
        raw_lines = chunk.splitlines()
        data_parts: list[bytes] = []
        for line in raw_lines:
            if line.startswith(b"data:"):
                val = line[5:]
                if val.startswith(b" "):
                    val = val[1:]
                data_parts.append(val)
        if not data_parts:
            return [chunk], False
        payload = b"\n".join(data_parts)
        if payload == b"[DONE]":
            return [chunk], False
        try:
            frame = json.loads(payload)
        except ValueError:
            return [chunk], False
        if not isinstance(frame, dict):
            return [chunk], False

        if isinstance(frame.get("id"), str) and frame["id"]:
            self._last_id = frame["id"]
        if isinstance(frame.get("model"), str) and frame["model"]:
            self._last_model = frame["model"]

        choices = frame.get("choices")
        if not isinstance(choices, list) or not choices:
            return [chunk], False

        pre_chunks: list[bytes] = []
        finished_choice_indices: set[int] = set()

        mutated = False
        has_visible_payload = False
        new_choices: list[Any] = []

        for c_i, choice in enumerate(choices):
            if not isinstance(choice, Mapping):
                new_choices.append(choice)
                continue
            choice_idx = int(choice.get("index", c_i)) if isinstance(choice.get("index"), int) else c_i
            updated_choice = dict(choice)
            choice_finished = updated_choice.get("finish_reason") is not None
            if choice_finished:
                finished_choice_indices.add(choice_idx)
                has_visible_payload = True

            delta = choice.get("delta")
            if isinstance(delta, Mapping):
                updated_delta = dict(delta)
                if updated_delta.get("role"):
                    has_visible_payload = True

                for field in ("content", "reasoning_content"):
                    val = delta.get(field)
                    if isinstance(val, str) and val:
                        out_val, blocked = self._feed_field((choice_idx, field), val, flush=choice_finished)
                        if blocked:
                            return [], True
                        if out_val != val:
                            mutated = True
                            if out_val:
                                updated_delta[field] = out_val
                            else:
                                updated_delta.pop(field, None)
                        if out_val:
                            has_visible_payload = True

                tool_calls = delta.get("tool_calls")
                if isinstance(tool_calls, list):
                    new_tcs: list[Any] = []
                    for tc_pos, tc in enumerate(tool_calls):
                        if not isinstance(tc, Mapping):
                            new_tcs.append(tc)
                            continue
                        tc_idx = int(tc.get("index", tc_pos)) if isinstance(tc.get("index"), int) else tc_pos
                        if tc.get("id") or tc.get("type"):
                            meta = self._tool_meta.setdefault((choice_idx, tc_idx), {})
                            if tc.get("id"):
                                meta["id"] = tc["id"]
                            if tc.get("type"):
                                meta["type"] = tc["type"]
                        fn = tc.get("function")
                        if isinstance(fn, Mapping) and isinstance(fn.get("arguments"), str) and fn["arguments"]:
                            out_args, blocked = self._feed_field(
                                (choice_idx, f"tool:{tc_idx}"), fn["arguments"], flush=choice_finished
                            )
                            if blocked:
                                return [], True
                            if out_args != fn["arguments"]:
                                mutated = True
                                updated_fn = dict(fn)
                                updated_fn["arguments"] = out_args
                                updated_tc = dict(tc)
                                updated_tc["function"] = updated_fn
                                new_tcs.append(updated_tc)
                            else:
                                new_tcs.append(tc)
                            if out_args or fn.get("name") or tc.get("id"):
                                has_visible_payload = True
                        else:
                            new_tcs.append(tc)
                            has_visible_payload = True
                    updated_delta["tool_calls"] = new_tcs

                fc = delta.get("function_call")
                if isinstance(fc, Mapping) and isinstance(fc.get("arguments"), str) and fc["arguments"]:
                    out_fc, blocked = self._feed_field(
                        (choice_idx, "function_call"), fc["arguments"], flush=choice_finished
                    )
                    if blocked:
                        return [], True
                    if out_fc != fc["arguments"]:
                        mutated = True
                        updated_fc = dict(fc)
                        updated_fc["arguments"] = out_fc
                        updated_delta["function_call"] = updated_fc
                    if out_fc or fc.get("name"):
                        has_visible_payload = True

                updated_choice["delta"] = updated_delta

            txt = choice.get("text")
            if isinstance(txt, str) and txt:
                out_txt, blocked = self._feed_field((choice_idx, "text"), txt, flush=choice_finished)
                if blocked:
                    return [], True
                if out_txt != txt:
                    mutated = True
                    updated_choice["text"] = out_txt
                if out_txt:
                    has_visible_payload = True

            new_choices.append(updated_choice)

        if finished_choice_indices:
            flushed, blocked = self.flush(
                endpoint_path=endpoint_path,
                fallback_model=fallback_model,
                choice_indices=finished_choice_indices,
            )
            if blocked:
                return [], True
            pre_chunks.extend(flushed)

        if self.mode == "audit" or not mutated:
            return [*pre_chunks, chunk], False
        if not has_visible_payload:
            return pre_chunks, False
        updated_frame = dict(frame)
        updated_frame["choices"] = new_choices
        encoded = b"data: " + json.dumps(updated_frame).encode("utf-8") + b"\n\n"
        return [*pre_chunks, encoded], False

    def finish(self, *, blocked: bool = False) -> None:
        """Idempotently run end-of-stream Hailo-10H audit and record telemetry."""
        if self._finished:
            return
        self._finished = True
        was_blocked = bool(blocked or self._blocked)
        transcript = "".join(self._audit_parts)
        flagged, npu_flagged, npu_label = self._shield._record_stream_finish(
            mode=self.mode,
            transcript=transcript,
            redacted_kind_counts=self._redacted_kind_counts,
            redaction_count=self._redaction_count,
            blocked=was_blocked,
        )
        self.flagged = flagged
        self.npu_flagged = npu_flagged
        self.npu_label = npu_label


class NpuEgressShield:
    """Hailo-10H output egress DLP guard reusing ``prompt_shield_v2.hef`` (`0` extra USB RAM)."""

    def __init__(
        self,
        *,
        hub_sock: str = DEFAULT_HAILO_HUB_SOCK,
        slot: str = EGRESS_SHIELD_SLOT,
        timeout_s: float = 0.25,
        mode: str = EGRESS_DEFAULT_MODE,
        threshold: float = EGRESS_DEFAULT_THRESHOLD,
        enabled: bool = True,
        prompt_shield: NpuPromptShield | None = None,
        infer_fn: Callable[[str, bytes], tuple[bytes, int]] | None = None,
    ) -> None:
        if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
            raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}")
        norm_mode = str(mode or "").strip().lower()
        if norm_mode not in EGRESS_SHIELD_MODES:
            raise ValueError(f"mode must be one of {sorted(EGRESS_SHIELD_MODES)}, got {mode!r}")
        if isinstance(threshold, bool) or not math.isfinite(float(threshold)) or not (0.0 <= float(threshold) <= 1.0):
            raise ValueError(f"threshold must be finite in [0, 1], got {threshold!r}")
        self.hub_sock = str(hub_sock)
        self.slot = str(slot)
        self.timeout_s = min(max(float(timeout_s), MIN_TIMEOUT_MS / 1000.0), MAX_TIMEOUT_MS / 1000.0)
        self.mode = norm_mode
        self.threshold = float(threshold)
        self.enabled = bool(enabled)
        self._classifier = prompt_shield or NpuPromptShield(
            hub_sock=self.hub_sock,
            slot=self.slot,
            timeout_s=self.timeout_s,
            mode="audit",
            threshold=self.threshold,
            enabled=True,
            infer_fn=infer_fn,
        )
        self._stats_lock = threading.Lock()
        self._requests = 0
        self._stream_requests = 0
        self._npu_calls = 0
        self._cpu_fallbacks = 0
        self._clean = 0
        self._redacted = 0
        self._warned = 0
        self._blocked = 0
        self._bypassed = 0
        self._redactions_total = 0
        self._redacted_kinds: dict[str, int] = {}
        self._npu_ms_total = 0.0

    @classmethod
    def _build_from_env(cls, source: Mapping[str, str], *, enabled: bool) -> NpuEgressShield:
        hub_sock = str(source.get("SPLICE_HAILO_HUB_SOCK", "") or "").strip() or DEFAULT_HAILO_HUB_SOCK
        slot = (
            str(source.get("SPLICE_NPU_EGRESS_SLOT", "") or "").strip()
            or str(source.get("SPLICE_NPU_SHIELD_SLOT", "") or "").strip()
            or EGRESS_SHIELD_SLOT
        )
        if len(slot.encode("utf-8")) > MAX_SLOT_BYTES:
            slot = EGRESS_SHIELD_SLOT

        mode_raw = str(source.get("SPLICE_NPU_EGRESS_MODE", "") or "").strip().lower()
        mode = mode_raw if mode_raw in EGRESS_SHIELD_MODES else EGRESS_DEFAULT_MODE

        thresh_raw = str(source.get("SPLICE_NPU_EGRESS_THRESHOLD", "") or "").strip()
        threshold = EGRESS_DEFAULT_THRESHOLD
        if thresh_raw:
            try:
                parsed_t = float(thresh_raw)
            except ValueError:
                parsed_t = float("nan")
            if math.isfinite(parsed_t) and 0.0 <= parsed_t <= 1.0:
                threshold = parsed_t

        timeout_raw = str(source.get("SPLICE_NPU_EGRESS_TIMEOUT_MS", "") or "").strip()
        timeout_ms = DEFAULT_TIMEOUT_MS
        if timeout_raw:
            try:
                parsed_ms = float(timeout_raw)
            except ValueError:
                parsed_ms = float("nan")
            if math.isfinite(parsed_ms) and MIN_TIMEOUT_MS <= parsed_ms <= MAX_TIMEOUT_MS:
                timeout_ms = parsed_ms

        return cls(
            hub_sock=hub_sock,
            slot=slot,
            timeout_s=timeout_ms / 1000.0,
            mode=mode,
            threshold=threshold,
            enabled=enabled,
        )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> NpuEgressShield | None:
        """Build an ``NpuEgressShield`` when ``SPLICE_NPU_EGRESS_SHIELD`` is truthy."""
        source = os.environ if env is None else env
        if str(source.get("SPLICE_NPU_EGRESS_SHIELD", "") or "").strip().lower() not in _TRUTHY_ENV:
            return None
        return cls._build_from_env(source, enabled=True)

    @classmethod
    def from_env_ondemand(cls, env: Mapping[str, str] | None = None) -> NpuEgressShield:
        """Build an enabled egress shield for per-request header activation even when env default is off."""
        source = os.environ if env is None else env
        return cls._build_from_env(source, enabled=True)

    def _classify_text(self, text: str) -> tuple[str, float, float, bool, str, int]:
        if not text:
            return "clean", 1.0, 0.0, False, "cpu", 0
        dec = self._classifier.inspect_text(text, mode="audit")
        exfil_prob = float(dec.probs.get("secret_exfil", 0.0))
        npu_flagged = bool(dec.label == "secret_exfil" and dec.confidence >= self.threshold)
        return dec.label, float(dec.confidence), exfil_prob, npu_flagged, dec.source, int(dec.infer_us)

    def inspect_response(
        self,
        response: Mapping[str, Any],
        *,
        mode: str | None = None,
    ) -> tuple[Mapping[str, Any], EgressShieldDecision]:
        """Inspect a buffered OpenAI chat or completion response without mutating caller input."""
        eff_mode = self.mode if mode is None else str(mode).strip().lower()
        if eff_mode not in EGRESS_SHIELD_MODES:
            eff_mode = self.mode

        apply_redactions = eff_mode == "redact"
        out_resp, combined_text, kinds = _scan_and_redact_response(response, apply_redactions=apply_redactions)
        npu_label, npu_conf, exfil_prob, npu_flagged, source, infer_us = self._classify_text(combined_text)

        span_count = len(kinds)
        flagged = bool(span_count > 0 or npu_flagged)
        blocked = bool(eff_mode == "block" and flagged)
        redacted = bool(eff_mode == "redact" and span_count > 0)

        if blocked:
            action = "blocked"
        elif redacted:
            action = "redacted"
        elif flagged:
            action = "warn:secret_exfil"
        else:
            action = "clean"

        with self._stats_lock:
            self._requests += 1
            if source == "npu":
                self._npu_calls += 1
                self._npu_ms_total += float(infer_us) / 1000.0
            else:
                self._cpu_fallbacks += 1
            if blocked:
                self._blocked += 1
            elif redacted:
                self._redacted += 1
                self._redactions_total += span_count
                for kind in kinds:
                    self._redacted_kinds[kind] = self._redacted_kinds.get(kind, 0) + 1
            elif flagged:
                self._warned += 1
            else:
                self._clean += 1

        decision = EgressShieldDecision(
            mode=eff_mode,
            action=action,
            flagged=flagged,
            blocked=blocked,
            redacted=redacted,
            redaction_count=span_count if redacted else 0,
            redacted_kinds=tuple(kinds) if redacted else (),
            npu_label=npu_label,
            npu_confidence=npu_conf,
            npu_secret_exfil_prob=exfil_prob,
            npu_flagged=npu_flagged,
            source=source,
            infer_us=infer_us,
        )
        return (response if blocked else out_resp), decision

    def start_stream(self, *, mode: str | None = None) -> EgressStreamSession:
        """Create a per-stream SSE egress scanner session."""
        eff_mode = self.mode if mode is None else str(mode).strip().lower()
        if eff_mode not in EGRESS_SHIELD_MODES:
            eff_mode = self.mode
        return EgressStreamSession(self, mode=eff_mode)

    def _record_stream_finish(
        self,
        *,
        mode: str,
        transcript: str,
        redacted_kind_counts: Mapping[str, int],
        redaction_count: int,
        blocked: bool,
    ) -> tuple[bool, bool, str]:
        label, _conf, _prob, npu_flagged, source, infer_us = self._classify_text(transcript)
        span_count = int(redaction_count)
        flagged = bool(span_count > 0 or npu_flagged or blocked)
        redacted = bool(mode == "redact" and span_count > 0 and not blocked)

        with self._stats_lock:
            self._requests += 1
            self._stream_requests += 1
            if source == "npu":
                self._npu_calls += 1
                self._npu_ms_total += float(infer_us) / 1000.0
            else:
                self._cpu_fallbacks += 1
            if blocked:
                self._blocked += 1
            elif redacted:
                self._redacted += 1
                self._redactions_total += span_count
                for kind, count in redacted_kind_counts.items():
                    self._redacted_kinds[kind] = self._redacted_kinds.get(kind, 0) + int(count)
            elif flagged:
                self._warned += 1
            else:
                self._clean += 1
        return flagged, npu_flagged, label

    def note_bypass(self) -> None:
        """Record an explicit per-request bypass via ``X-Splice-NPU-Egress-Shield: 0``."""
        with self._stats_lock:
            self._bypassed += 1

    def stats(self) -> dict[str, Any]:
        """Return thread-safe runtime counters and configuration."""
        with self._stats_lock:
            return {
                "enabled": self.enabled,
                "mode": self.mode,
                "threshold": self.threshold,
                "hub_sock": self.hub_sock,
                "slot": self.slot,
                "requests": self._requests,
                "stream_requests": self._stream_requests,
                "npu_calls": self._npu_calls,
                "cpu_fallbacks": self._cpu_fallbacks,
                "clean": self._clean,
                "redacted": self._redacted,
                "warned": self._warned,
                "blocked": self._blocked,
                "bypassed": self._bypassed,
                "redactions_total": self._redactions_total,
                "redacted_kinds": dict(self._redacted_kinds),
                "npu_ms_total": round(self._npu_ms_total, 3),
            }

    def telemetry(self) -> dict[str, Any]:
        """Alias for ``stats()`` used by ``FleetMeshRouter.npu_status()``."""
        return self.stats()
