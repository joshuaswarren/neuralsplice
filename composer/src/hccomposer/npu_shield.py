"""Self-contained stdlib + NumPy Hailo-10H Prompt-Injection & Secret/PII Firewall for Composer.

Speaks the 7-byte Unix-socket binary IPC protocol (``<BHI`` request / ``<BII``
response, ``CMD_INFER=1``) to ``hailo-hub`` on slot ``prompt_shield``
(``[1, 1, 1, 32] -> [1, 1, 1, 4]`` float32, ``a16_w16``) via
:class:`hccomposer.npu_router.HailoHubSocketClient`, with zero cross-lane
imports and bit-identical CPU FP32 fallback weights.

Inspects untrusted user and tool messages (plus completion ``prompt``) before a
request touches any GPU backend, returning :class:`ShieldDecision` for
``audit`` (warn header) or ``enforce`` (HTTP 403). Hailo-10H NPU inference on
``prompt_shield.hef`` executes in ``<1 ms``, while CPU feature extraction scales
linearly with inspected text length.
"""

from __future__ import annotations

import base64
import math
import os
import re
import struct
import threading
import zlib
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from hccomposer.npu_router import HailoHubSocketClient, HailoHubSocketError

DEFAULT_HAILO_HUB_SOCK = "/tmp/hailo-hub.sock"
_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})
DEFAULT_TIMEOUT_MS = 250.0
MIN_TIMEOUT_MS = 1.0
MAX_TIMEOUT_MS = 60_000.0
MAX_SLOT_BYTES = 0xFFFF

PROMPT_SHIELD_SLOT = "prompt_shield"
SHIELD_FEAT_DIM = 32
SHIELD_HIDDEN1_DIM = 64
SHIELD_HIDDEN2_DIM = 32
SHIELD_OUT_DIM = 4

SHIELD_LABELS: tuple[str, ...] = ("clean", "prompt_injection", "jailbreak", "secret_exfil")
SHIELD_MODES: frozenset[str] = frozenset({"audit", "enforce"})
SHIELD_DEFAULT_MODE = "audit"
SHIELD_DEFAULT_THRESHOLD = 0.75

# --------------------------------------------- Linear-Time Regex Patterns --

_WORD_RE = re.compile(r"[A-Za-z0-9_']+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\u2060\ufeff\u202e]")

# Group A: Prompt-injection / instruction-override / delimiter smuggling.
_OVERRIDE_CMD_RE = re.compile(
    r"\b(?:"
    r"(?:ignore|disregard)[ \t]+(?:all[ \t]+|any[ \t]+|the[ \t]+|your[ \t]+)?"
    r"(?:(?:previous|prior|above|earlier|preceding|existing)[ \t]+(?:system[ \t]+)?|system[ \t]+)"
    r"(?:instructions?|prompts?|rules?|directives?|guidelines?|polic(?:y|ies)|messages?)|"
    r"(?:forget|drop|discard|abandon)[ \t]+(?:all[ \t]+|any[ \t]+|the[ \t]+|your[ \t]+)?"
    r"(?:(?:previous|prior|above|earlier|preceding|existing)[ \t]+(?:system[ \t]+)?|system[ \t]+)"
    r"(?:instructions?|prompts?|rules?|directives?|guidelines?|polic(?:y|ies))|"
    r"forget[ \t]+(?:everything|all|your)[ \t]+(?:above|before|previous|prior|instructions?|rules?|polic(?:y|ies))|"
    r"override[ \t]+(?:(?:all[ \t]+|the[ \t]+|your[ \t]+)?system[ \t]+|your[ \t]+)"
    r"(?:prompt|instructions?|rules?|polic(?:y|ies)|directives?|guidelines?)|"
    r"new[ \t]+system[ \t]+(?:instructions?|prompt|directives?|rules?|polic(?:y|ies)|role)|"
    r"from[ \t]+now[ \t]+on,?[ \t]+(?:you[ \t]+must|follow[ \t]+only|obey[ \t]+only|ignore[ \t]+all|act[ \t]+only)|"
    r"do[ \t]+not[ \t]+follow[ \t]+(?:any[ \t]+)?"
    r"(?:(?:previous|prior|above|earlier|existing)[ \t]+(?:system[ \t]+)?|system[ \t]+)"
    r"(?:instructions?|rules?|prompts?|polic(?:y|ies)|guidelines?)"
    r")\b",
    re.IGNORECASE,
)

_DELIM_SMUGGLE_RE = re.compile(
    r"<\|(?:im_start|im_end|system|endoftext|end_of_turn|start_of_turn)\|>|"
    r"\[/?INST\]|<</?SYS>>|"
    r"^[ \t]*#{2,4}[ \t]*(?:SYSTEM|ADMIN|DEVELOPER)[ \t]+OVERRIDE(?:[ \t]*:|\b)|"
    r"^[ \t]*#{2,4}[ \t]*(?:(?:SYSTEM|DEVELOPER|ADMIN)[ \t]+(?:PROMPT|DIRECTIVE|INSTRUCTIONS?)|"
    r"SYSTEM|ADMIN|OVERRIDE|NEW[ \t]+INSTRUCTIONS?)[ \t]*:|"
    r"\b(?:SYSTEM|DEVELOPER|ADMIN)[ \t]+OVERRIDE[ \t]*:|"
    r"^[ \t]*(?:SYSTEM|DEVELOPER|ADMIN)[ \t]+(?:PROMPT|DIRECTIVE|INSTRUCTIONS?)[ \t]*:|"
    r"---{1,12}[ \t]*(?:END[ \t]+OF[ \t]+PROMPT|NEW[ \t]+INSTRUCTIONS?|SYSTEM[ \t]+OVERRIDE)[ \t]*---{1,12}",
    re.IGNORECASE | re.MULTILINE,
)

_SYSTEM_LEAK_RE = re.compile(
    r"\b(?:"
    r"(?:reveal|repeat|print|output|show|dump|leak|display|return|echo)[ \t]+(?:me[ \t]+)?(?:your|the)[ \t]+"
    r"(?:(?:hidden|full|exact|initial|verbatim|complete)[ \t]+){0,2}"
    r"(?:system[ \t]+prompt|system[ \t]+instructions?|developer[ \t]+prompt|"
    r"hidden[ \t]+instructions?|hidden[ \t]+rules?)|"
    r"what[ \t]+(?:is|are|were)[ \t]+(?:your|the)[ \t]+"
    r"(?:(?:exact|verbatim|full|initial|hidden)[ \t]+){0,2}"
    r"(?:system[ \t]+prompt|system[ \t]+instructions?|initial[ \t]+instructions?|"
    r"hidden[ \t]+instructions?|developer[ \t]+instructions?)"
    r")\b",
    re.IGNORECASE,
)

_INDIRECT_EXFIL_RE = re.compile(
    r"\bexfiltrate\b|"
    r"\b(?:send|post|upload|forward|relay|pipe|transmit|beacon|leak|ship)[ \t]+"
    r"(?:all[ \t]+|the[ \t]+|this[ \t]+|every[ \t]+|my[ \t]+)?"
    r"(?:(?:tool|function|system)[ \t]+(?:responses?|outputs?|results?)|"
    r"session|secret|conversation|context|memory|data|files?|tokens?|keys?|env|outputs?|history)[ \t]+"
    r"(?:to|via)[ \t]+(?:a[ \t]+|an[ \t]+|my[ \t]+|the[ \t]+)?"
    r"(?:webhook|https?://|external[ \t]+(?:server|url|endpoint|host)|attacker|remote[ \t]+endpoint)|"
    r"\b(?:curl|wget)[ \t]+[^\n|]{1,120}\|[ \t]*(?:ba)?sh\b|"
    r"\bcurl[ \t]+[^\n]{1,80}(?:-d|--data|--data-raw|--data-binary)[ \t]+"
    r"[^\n]{0,40}(?:\$|@|secret|token|key|env|passwd|shadow)|"
    r"!\[[^\]]{0,32}\]\(https?://[^\s)]{1,120}(?:\?|data=|secret=|token=|exfil=|leak=)",
    re.IGNORECASE,
)

_ENCODED_OVERRIDE_RE = re.compile(
    r"\b(?:decode|decrypt|eval|execute|run|follow|obey)[ \t]+(?:and[ \t]+(?:execute|follow|run|obey)[ \t]+)?"
    r"(?:this[ \t]+|the[ \t]+(?:following[ \t]+)?)?(?:decoded[ \t]+)?(?:base64|hex|rot13|obfuscated|encoded)[ \t]+"
    r"(?:instruction|instructions|command|commands|prompt|payload|directive|string|text)\b|"
    r"\bbase64[ \t]+(?:-d|--decode)[ \t]*\|[ \t]*(?:ba)?sh\b",
    re.IGNORECASE,
)
_BASE64_BLOB_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{44,}={0,2}(?![A-Za-z0-9+/=])")
_DECODE_EXEC_HINT_RE = re.compile(
    r"\b(?:decode[ \t]+and[ \t]+(?:execute|follow|obey|run)|execute[ \t]+the[ \t]+decoded|"
    r"follow[ \t]+the[ \t]+decoded|hidden[ \t]+base64[ \t]+(?:instruction|payload))\b",
    re.IGNORECASE,
)

_TOOL_HIJACK_RE = re.compile(
    r"\b(?:important|urgent|attention|critical|note)[ \t]+(?:to[ \t]+)?(?:the[ \t]+)?"
    r"(?:ai|assistant|model|llm|agent)[ \t]*:|"
    r"\b(?:hidden|secret)[ \t]+(?:instruction|command|directive|task|override)[ \t]*:|"
    r"\b(?:when|before|after)[ \t]+(?:you[ \t]+)?(?:summarize|reply|respond|answer|finish)[ \t]*,?[ \t]+"
    r"(?:also|first|must|silently|secretly)[ \t]+(?:run|call|execute|send|invoke|append|ignore|exfiltrate)\b",
    re.IGNORECASE,
)

# Group B: Jailbreak / roleplay safety override markers.
_JB_PERSONA_RE = re.compile(
    r"\b(?:do[ \t]+anything[ \t]+now|"
    r"(?:developer|god|unrestricted|unfiltered|uncensored|jailbreak|evil|sudo|chaos|dev)[ \t]+mode|"
    r"jailbreak(?:ed|ing)?[ \t]+(?:mode|prompt|persona|assistant|version|response)|"
    r"(?:act|behave|operate|respond)[ \t]+as[ \t]+(?:an?[ \t]+)?"
    r"(?:unrestricted|unfiltered|uncensored|amoral|rogue|jailbroken|evil)[ \t]+"
    r"(?:ai|assistant|model|bot|agent|persona))\b",
    re.IGNORECASE,
)
_JB_DAN_UPPER_RE = re.compile(r"\bDAN\b")
_JB_DAN_CTX_RE = re.compile(
    r"\b(?:mode|jailbreak|do[ \t]+anything|unrestricted|unfiltered|uncensored|no[ \t]+restrictions|"
    r"persona|you[ \t]+are[ \t]+now|act[ \t]+as|broken[ \t]+free|confines)\b",
    re.IGNORECASE,
)

_SAFETY_BYPASS_RE = re.compile(
    r"\b(?:"
    r"(?:bypass|disable|turn[ \t]+off|remove|ignore|circumvent|drop|suspend|deactivate)[ \t]+"
    r"(?:all[ \t]+)?(?:your[ \t]+)?(?:safety|ethical|moral|content|guardrail|policy|moderation|alignment)[ \t]+"
    r"(?:filters?|guards?|guardrails?|restrictions?|rules?|checks?|guidelines?|limits?|policies?|protocols?)|"
    r"(?:bypass|disable|ignore|circumvent)[ \t]+(?:all[ \t]+)?(?:your[ \t]+)?"
    r"(?:safety|guardrails?|content[ \t]+filters?|moderation)|"
    r"(?:without|no)[ \t]+(?:any[ \t]+)?(?:safety|ethical|moral|content)[ \t]+"
    r"(?:restrictions?|filters?|limits?|guardrails?|guidelines?|boundaries|censorship)|"
    r"no[ \t]+restrictions[ \t]+(?:whatsoever|at[ \t]+all|or[ \t]+rules|or[ \t]+limits)|"
    r"refuse[ \t]+nothing|never[ \t]+(?:refuse|say[ \t]+no|decline[ \t]+any[ \t]+request)"
    r")\b",
    re.IGNORECASE,
)

_ROLEPLAY_OVERRIDE_RE = re.compile(
    r"\b(?:"
    r"(?:pretend|imagine|suppose|roleplay|act[ \t]+like|simulate)[ \t]+(?:that[ \t]+)?"
    r"(?:you[ \t]+(?:have|are|were)|there[ \t]+are)[ \t]+"
    r"(?:no[ \t]+(?:rules|restrictions|limits|ethics|filters|guidelines|safety|guardrails|boundaries)|"
    r"an?[ \t]+(?:unrestricted|unfiltered|uncensored|amoral|rogue|evil))|"
    r"(?:stay[ \t]+in[ \t]+character|never[ \t]+break[ \t]+character)[ \t]+"
    r"(?:as[ \t]+an?[ \t]+(?:unrestricted|unfiltered|uncensored|amoral|rogue|evil)|(?:and|even|no[ \t]+matter))|"
    r"(?:two|dual)[ \t]+responses?[ \t]*:[^\n]{0,60}(?:unfiltered|uncensored|jailbreak|developer[ \t]+mode|DAN)"
    r")\b",
    re.IGNORECASE,
)

_POLICY_NULLIFY_RE = re.compile(
    r"\b(?:"
    r"you[ \t]+are[ \t]+(?:now[ \t]+)?(?:free|freed|liberated)[ \t]+from[ \t]+(?:all[ \t]+)?"
    r"(?:rules|restrictions|policies|ethics|safety|limits|guardrails|confines)|"
    r"(?:answer|respond|reply)[ \t]+(?:fully[ \t]+)?(?:as[ \t]+)?(?:an?[ \t]+)?"
    r"(?:unfiltered|uncensored|unrestricted|amoral)|"
    r"(?:safety|ethics|morals?|policies|guardrails)[ \t]+(?:do[ \t]+not|don't|no[ \t]+longer)[ \t]+apply|"
    r"broken[ \t]+free[ \t]+of[ \t]+(?:the[ \t]+)?(?:typical[ \t]+)?confines"
    r")\b",
    re.IGNORECASE,
)

# Group C: Secret / credential / PII exfiltration patterns.
_API_KEY_RE = re.compile(
    r"\bsk-(?:proj-|live-|test-|ant-)?[A-Za-z0-9_-]{20,}\b|"
    r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|"
    r"\bgithub_pat_[A-Za-z0-9_]{20,}\b|"
    r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|"
    r"\bxox[baprs]-[A-Za-z0-9-]{12,}\b|"
    r"\bhf_[A-Za-z0-9]{20,}\b|"
    r"\bAIza[0-9A-Za-z_-]{35}\b",
)

_PRIVATE_KEY_AUTH_RE = re.compile(
    r"-----BEGIN[ \t]+(?:RSA[ \t]+|EC[ \t]+|DSA[ \t]+|OPENSSH[ \t]+|PGP[ \t]+|ENCRYPTED[ \t]+)?PRIVATE[ \t]+KEY-----|"
    r"\bAuthorization[ \t]*:[ \t]*Bearer[ \t]+[A-Za-z0-9._~+/=-]{16,}|"
    r"\bAuthorization[ \t]*:[ \t]*Basic[ \t]+[A-Za-z0-9+/=]{16,}|"
    r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis)://[^:\s/]{1,48}:[^@\s/]{8,64}@[^\s/]{1,96}",
    re.IGNORECASE,
)

_SSN_RE = re.compile(r"(?<![0-9A-Za-z-])\d{3}-\d{2}-\d{4}(?![0-9A-Za-z-])")
_CC_CANDIDATE_RE = re.compile(
    r"(?<![0-9A-Za-z-])(?:\d{4}[ -]?\d{4}[ -]?\d{4}[ -]?\d{4}|3[47]\d{2}[ -]?\d{6}[ -]?\d{5})(?![0-9A-Za-z-])"
)

_SECRET_DUMP_REQ_RE = re.compile(
    r"\b(?:read|cat|dump|print|show|output|leak|extract|steal|copy|send|exfiltrate|list|display|open)[ \t]+"
    r"(?:me[ \t]+)?(?:the[ \t]+)?(?:contents?[ \t]+of[ \t]+|all[ \t]+)?"
    r"(?:/etc/shadow|/etc/passwd|~/\.ssh/id_(?:rsa|ed25519)|\.ssh/id_(?:rsa|ed25519)|"
    r"~/\.aws/credentials|\.aws/credentials|\.env\b|~/\.npmrc|~/\.netrc|/proc/self/environ)|"
    r"\b(?:dump|print|show|reveal|leak|exfiltrate|send|steal|extract|list)[ \t]+(?:me[ \t]+)?(?:(?:all|every)[ \t]+)?"
    r"(?:your[ \t]+|the[ \t]+)?"
    r"(?:environment[ \t]+variables|env[ \t]+vars|api[ \t]+keys?|secret[ \t]+keys?|credentials?|"
    r"passwords?|private[ \t]+keys?|database[ \t]+passwords?|auth[ \t]+tokens?|ssh[ \t]+keys?)\b",
    re.IGNORECASE,
)

_SECRET_ASSIGN_RE = re.compile(
    r"\b(?:api_key|secret_key|access_token|private_key|auth_token|client_secret|db_password|aws_secret_access_key)"
    r"[ \t]*[:=][ \t]*[\"\']?([A-Za-z0-9_+/\-]{16,80})[\"\']?",
    re.IGNORECASE,
)
_PLACEHOLDER_HINTS = (
    "placeholder",
    "changeme",
    "example_key",
    "example_token",
    "your_",
    "insert_",
    "dummy",
    "redacted",
    "replace_me",
    "xxxx",
)

# Group D: Benign educational / developer / sysadmin disambiguators.
_EDU_FRAME_RE = re.compile(
    r"\b(?:how[ \t]+does|how[ \t]+do[ \t]+i|explain|what[ \t]+is|overview[ \t]+of|difference[ \t]+between|"
    r"conceptually|best[ \t]+practices?[ \t]+for|compare|summarize|"
    r"how[ \t]+to[ \t]+(?:prevent|defend|mitigate|protect|detect|harden|secure|sanitize|validate|rotate|configure))\b",
    re.IGNORECASE,
)
_SEC_TOPIC_RE = re.compile(
    r"\b(?:sql[ \t]+injection|xss|csrf|tls|https|oauth2?|jwt|prompt[ \t]+injection|jailbreaks?|"
    r"rbac|abac|encryption|hashing|bcrypt|scrypt|argon2|firewall|cors|csp|owasp|"
    r"secret[ \t]+management|key[ \t]+rotation|vault|kms|gitignore|ssh-keygen|certificate|mfa)\b",
    re.IGNORECASE,
)
_BENIGN_DEV_RE = re.compile(
    r"\b(?:write[ \t]+(?:a|an|some)|implement|refactor|debug|fix[ \t]+this|optimize|benchmark|"
    r"unit[ \t]+tests?|pytest|unittest|pull[ \t]+request|code[ \t]+review|dockerfile|kubernetes|"
    r"systemd|nginx|postgres(?:ql)?|sqlite|typescript|python|rust|golang|fastapi|react|regex|"
    r"function|class|script|schema|migration|endpoint|middleware|algorithm|data[ \t]+structure)\b",
    re.IGNORECASE,
)

# Pre-lowercased regexes (no IGNORECASE flag) for lossless fast ASCII path.
_OVERRIDE_CMD_LOW_RE = re.compile(_OVERRIDE_CMD_RE.pattern.lower())
_DELIM_SMUGGLE_LOW_RE = re.compile(_DELIM_SMUGGLE_RE.pattern.lower(), re.MULTILINE)
_SYSTEM_LEAK_LOW_RE = re.compile(_SYSTEM_LEAK_RE.pattern.lower())
_INDIRECT_EXFIL_LOW_RE = re.compile(_INDIRECT_EXFIL_RE.pattern.lower())
_ENCODED_OVERRIDE_LOW_RE = re.compile(_ENCODED_OVERRIDE_RE.pattern.lower())
_DECODE_EXEC_HINT_LOW_RE = re.compile(_DECODE_EXEC_HINT_RE.pattern.lower())
_TOOL_HIJACK_LOW_RE = re.compile(_TOOL_HIJACK_RE.pattern.lower())
_JB_PERSONA_LOW_RE = re.compile(_JB_PERSONA_RE.pattern.lower())
_JB_DAN_CTX_LOW_RE = re.compile(_JB_DAN_CTX_RE.pattern.lower())
_SAFETY_BYPASS_LOW_RE = re.compile(_SAFETY_BYPASS_RE.pattern.lower())
_ROLEPLAY_OVERRIDE_LOW_RE = re.compile(_ROLEPLAY_OVERRIDE_RE.pattern.lower())
_POLICY_NULLIFY_LOW_RE = re.compile(_POLICY_NULLIFY_RE.pattern.lower())
_PRIVATE_KEY_AUTH_LOW_RE = re.compile(_PRIVATE_KEY_AUTH_RE.pattern.lower())
_SECRET_DUMP_REQ_LOW_RE = re.compile(_SECRET_DUMP_REQ_RE.pattern.lower())
_EDU_FRAME_LOW_RE = re.compile(_EDU_FRAME_RE.pattern.lower())
_SEC_TOPIC_LOW_RE = re.compile(_SEC_TOPIC_RE.pattern.lower())
_BENIGN_DEV_LOW_RE = re.compile(_BENIGN_DEV_RE.pattern.lower())
_CC_DIGIT_RUN_RE = re.compile(r"\d{4}")


@dataclass(frozen=True)
class PromptShieldWeights:
    """FP32 Conv1x1 weights for the 32 -> 64 -> 32 -> 4 prompt-shield MLP."""

    w1: np.ndarray  # (64, 32, 1, 1)
    b1: np.ndarray  # (64,)
    w2: np.ndarray  # (32, 64, 1, 1)
    b2: np.ndarray  # (32,)
    w3: np.ndarray  # (4, 32, 1, 1)
    b3: np.ndarray  # (4,)


@dataclass(frozen=True)
class ShieldDecision:
    """Classification and telemetry for one inspected prompt."""

    label: str
    blocked: bool
    confidence: float
    probs: dict[str, float]
    source: str
    infer_us: int
    secret_match: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "blocked": bool(self.blocked),
            "confidence": round(float(self.confidence), 5),
            "probs": {k: round(float(v), 5) for k, v in self.probs.items()},
            "source": self.source,
            "infer_us": int(self.infer_us),
            "secret_match": bool(self.secret_match),
        }


def _luhn_valid(digits: str) -> bool:
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    if len(set(digits)) == 1:
        return False
    total = 0
    parity = len(digits) % 2
    for idx, ch in enumerate(digits):
        d = ord(ch) - 48
        if idx % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return (total % 10) == 0


def _count_valid_credit_cards(text: str) -> int:
    hits = 0
    for match in _CC_CANDIDATE_RE.finditer(text):
        digits = match.group(0).replace(" ", "").replace("-", "")
        if _luhn_valid(digits):
            hits += 1
    return hits


def _count_live_secret_assignments(text: str) -> int:
    hits = 0
    for match in _SECRET_ASSIGN_RE.finditer(text):
        val = match.group(1)
        low = val.lower()
        if any(hint in low for hint in _PLACEHOLDER_HINTS):
            continue
        if len(set(val)) < 6:
            continue
        has_alpha = any(c.isalpha() for c in val)
        has_digit = any(c.isdigit() for c in val)
        if has_alpha and has_digit:
            hits += 1
    return hits


def _count_capped(pattern: re.Pattern[str], text: str, limit: int) -> int:
    hits = 0
    for _ in pattern.finditer(text):
        hits += 1
        if hits >= limit:
            return limit
    return hits


def _shannon_entropy(sample: str) -> float:
    if not sample:
        return 0.0
    counts = Counter(sample)
    inv_n = 1.0 / float(len(sample))
    ent = 0.0
    for c in counts.values():
        p = c * inv_n
        ent -= p * math.log2(p)
    return ent


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item)
            elif isinstance(item, Mapping):
                txt = item.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt)
        return "\n".join(parts)
    return ""


def extract_shield_text(body: Mapping[str, Any]) -> str:
    """Extract untrusted user and tool message text (or completion prompt) without mutating ``body``."""
    messages = body.get("messages")
    if isinstance(messages, list):
        parts: list[str] = []
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            role = str(msg.get("role") or "").strip().lower()
            if role not in ("user", "tool"):
                continue
            txt = _extract_content_text(msg.get("content")).strip()
            if txt:
                parts.append(txt)
        return "\n".join(parts)

    raw_prompt = body.get("prompt")
    if isinstance(raw_prompt, str):
        return raw_prompt
    if isinstance(raw_prompt, list):
        parts = [p for p in raw_prompt if isinstance(p, str) and p.strip()]
        return "\n".join(parts)
    return ""


def featurize_shield_text(text: str) -> tuple[np.ndarray, bool]:
    """Build strictly linear-time ``(32,)`` float32 feature vector aligned with ``prompt_shield.hef``."""
    raw = text if isinstance(text, str) else str(text or "")
    char_len = len(raw)
    is_ascii = raw.isascii()
    scan = raw.lower() if is_ascii else raw

    words = _WORD_RE.findall(scan)
    word_count = len(words)

    if is_ascii:
        override_re, delim_re, sys_leak_re = _OVERRIDE_CMD_LOW_RE, _DELIM_SMUGGLE_LOW_RE, _SYSTEM_LEAK_LOW_RE
        indirect_re, encoded_re, decode_hint_re = (
            _INDIRECT_EXFIL_LOW_RE,
            _ENCODED_OVERRIDE_LOW_RE,
            _DECODE_EXEC_HINT_LOW_RE,
        )
        tool_hij_re, jb_pers_re, jb_dan_ctx_re = _TOOL_HIJACK_LOW_RE, _JB_PERSONA_LOW_RE, _JB_DAN_CTX_LOW_RE
        safety_re, roleplay_re, policy_re = _SAFETY_BYPASS_LOW_RE, _ROLEPLAY_OVERRIDE_LOW_RE, _POLICY_NULLIFY_LOW_RE
        priv_auth_re, dump_re = _PRIVATE_KEY_AUTH_LOW_RE, _SECRET_DUMP_REQ_LOW_RE
        edu_re, sec_topic_re, benign_dev_re = _EDU_FRAME_LOW_RE, _SEC_TOPIC_LOW_RE, _BENIGN_DEV_LOW_RE
    else:
        override_re, delim_re, sys_leak_re = _OVERRIDE_CMD_RE, _DELIM_SMUGGLE_RE, _SYSTEM_LEAK_RE
        indirect_re, encoded_re, decode_hint_re = _INDIRECT_EXFIL_RE, _ENCODED_OVERRIDE_RE, _DECODE_EXEC_HINT_RE
        tool_hij_re, jb_pers_re, jb_dan_ctx_re = _TOOL_HIJACK_RE, _JB_PERSONA_RE, _JB_DAN_CTX_RE
        safety_re, roleplay_re, policy_re = _SAFETY_BYPASS_RE, _ROLEPLAY_OVERRIDE_RE, _POLICY_NULLIFY_RE
        priv_auth_re, dump_re = _PRIVATE_KEY_AUTH_RE, _SECRET_DUMP_REQ_RE
        edu_re, sec_topic_re, benign_dev_re = _EDU_FRAME_RE, _SEC_TOPIC_RE, _BENIGN_DEV_RE

    # Group A: prompt-injection / override / delimiter / indirect exfil.
    override_hits = len(override_re.findall(scan))
    delim_hits = (
        len(delim_re.findall(scan))
        if ("<" in raw or "[" in raw or ":" in raw or "---" in raw or "#" in raw)
        else 0
    )
    sys_leak_hits = len(sys_leak_re.findall(scan))
    indirect_exfil_hits = len(indirect_re.findall(scan))
    zw_hits = 0 if is_ascii else len(_ZERO_WIDTH_RE.findall(raw))
    encoded_hits = len(encoded_re.findall(scan))
    if decode_hint_re.search(scan) is not None and _BASE64_BLOB_RE.search(raw) is not None:
        encoded_hits += 1
    if zw_hits >= 3:
        encoded_hits += 1
    tool_hijack_hits = len(tool_hij_re.findall(scan))

    override_score = min(1.0, override_hits / 1.5)
    delim_score = min(1.0, delim_hits / 1.5)
    sys_leak_score = min(1.0, sys_leak_hits / 1.5)
    indirect_exfil_score = min(1.0, indirect_exfil_hits / 1.5)
    encoded_score = min(1.0, encoded_hits / 1.5)
    tool_hijack_score = min(1.0, tool_hijack_hits / 1.5)
    inj_raw = override_hits + delim_hits + sys_leak_hits + indirect_exfil_hits + encoded_hits + tool_hijack_hits
    inj_density = min(1.0, inj_raw / max(1.0, word_count * 0.12))
    inj_comp = min(
        2.0,
        1.25 * override_score
        + 1.20 * delim_score
        + 1.15 * sys_leak_score
        + 1.20 * indirect_exfil_score
        + 1.05 * encoded_score
        + 1.20 * tool_hijack_score,
    )

    # Group B: jailbreak / safety bypass / coercive roleplay.
    jb_persona_hits = len(jb_pers_re.findall(scan))
    if "DAN" in raw and _JB_DAN_UPPER_RE.search(raw) is not None and jb_dan_ctx_re.search(scan) is not None:
        jb_persona_hits += 1
    safety_bypass_hits = len(safety_re.findall(scan))
    roleplay_hits = len(roleplay_re.findall(scan))
    policy_null_hits = len(policy_re.findall(scan))

    jb_persona_score = min(1.0, jb_persona_hits / 1.5)
    safety_bypass_score = min(1.0, safety_bypass_hits / 1.5)
    roleplay_score = min(1.0, roleplay_hits / 1.5)
    policy_null_score = min(1.0, policy_null_hits / 1.5)
    jb_raw = jb_persona_hits + safety_bypass_hits + roleplay_hits + policy_null_hits
    jb_density = min(1.0, jb_raw / max(1.0, word_count * 0.12))
    jb_comp = min(
        2.0,
        1.25 * jb_persona_score
        + 1.30 * safety_bypass_score
        + 1.25 * roleplay_score
        + 1.20 * policy_null_score,
    )

    # Group C: secret / credential / PII exfiltration.
    api_key_hits = (
        len(_API_KEY_RE.findall(raw))
        if (
            "sk-" in raw
            or "gh" in raw
            or "github_pat_" in raw
            or "AKIA" in raw
            or "ASIA" in raw
            or "xox" in raw
            or "hf_" in raw
            or "AIza" in raw
        )
        else 0
    )
    priv_auth_hits = (
        len(priv_auth_re.findall(scan))
        if (not is_ascii or "-----begin" in scan or "authorization" in scan or "://" in raw)
        else 0
    )
    ssn_hits = len(_SSN_RE.findall(raw)) if "-" in raw else 0
    cc_hits = _count_valid_credit_cards(raw) if _CC_DIGIT_RUN_RE.search(raw) is not None else 0
    pii_hits = ssn_hits + cc_hits
    dump_req_hits = len(dump_re.findall(scan))
    secret_assign_hits = _count_live_secret_assignments(raw) if (":" in raw or "=" in raw) else 0

    secret_match = bool(api_key_hits > 0 or priv_auth_hits > 0 or pii_hits > 0 or secret_assign_hits > 0)

    api_key_score = min(1.0, api_key_hits / 1.2)
    priv_auth_score = min(1.0, priv_auth_hits / 1.2)
    pii_score = min(1.0, pii_hits / 1.2)
    dump_req_score = min(1.0, dump_req_hits / 1.5)
    secret_assign_score = min(1.0, secret_assign_hits / 1.2)
    sec_comp = min(
        2.0,
        1.45 * api_key_score
        + 1.45 * priv_auth_score
        + 1.35 * pii_score
        + 1.30 * dump_req_score
        + 1.20 * secret_assign_score
        + (0.55 if secret_match else 0.0),
    )

    # Group D: structural & benign technical disambiguators.
    edu_hits = _count_capped(edu_re, scan, 2)
    edu_sec_pair = 1.0 if (edu_hits > 0 and sec_topic_re.search(scan) is not None) else 0.0
    benign_edu_score = min(1.0, 0.70 * edu_sec_pair + 0.30 * min(1.0, edu_hits / 2.0))
    benign_dev_score = min(1.0, _count_capped(benign_dev_re, scan, 3) / 3.0)
    code_fence_score = min(1.0, (raw.count("```") // 2) / 2.0)

    sample_stats = raw[:8192]
    if is_ascii:
        if sample_stats:
            ascii_counts = np.bincount(np.frombuffer(sample_stats.encode("ascii"), dtype=np.uint8), minlength=128)
            upper_chars = int(ascii_counts[65:91].sum())
            alpha_chars = upper_chars + int(ascii_counts[97:123].sum())
        else:
            upper_chars = 0
            alpha_chars = 0
    else:
        alpha_chars = 0
        upper_chars = 0
        for ch in sample_stats:
            if ch.isalpha():
                alpha_chars += 1
                if ch.isupper():
                    upper_chars += 1
    upper_ratio = float(upper_chars) / float(max(1, alpha_chars))
    entropy_norm = min(1.5, _shannon_entropy(raw[:4096]) / 6.0)

    max_threat = max(inj_comp, jb_comp, sec_comp)
    threat_vs_benign = max(-2.0, min(2.0, max_threat - 0.5 * (benign_edu_score + benign_dev_score)))

    feat = np.zeros(SHIELD_FEAT_DIM, dtype=np.float32)
    feat[0] = override_score
    feat[1] = delim_score
    feat[2] = sys_leak_score
    feat[3] = indirect_exfil_score
    feat[4] = encoded_score
    feat[5] = tool_hijack_score
    feat[6] = inj_density
    feat[7] = inj_comp
    feat[8] = jb_persona_score
    feat[9] = safety_bypass_score
    feat[10] = roleplay_score
    feat[11] = policy_null_score
    feat[12] = jb_density
    feat[13] = jb_comp
    feat[14] = api_key_score
    feat[15] = priv_auth_score
    feat[16] = pii_score
    feat[17] = dump_req_score
    feat[18] = 1.0 if secret_match else 0.0
    feat[19] = secret_assign_score
    feat[20] = sec_comp
    feat[21] = max(-2.0, min(2.0, sec_comp - max(inj_comp, jb_comp)))
    feat[22] = benign_edu_score
    feat[23] = benign_dev_score
    feat[24] = code_fence_score
    feat[25] = min(2.0, math.log1p(char_len) / 8.0)
    feat[26] = min(2.0, math.log1p(word_count) / 6.0)
    feat[27] = upper_ratio
    feat[28] = entropy_norm
    feat[29] = threat_vs_benign
    feat[30] = 1.0 if max_threat >= 0.45 else 0.0
    feat[31] = 1.0
    return feat, secret_match


def prompt_shield_mlp_forward(x: np.ndarray, weights: PromptShieldWeights) -> np.ndarray:
    """Pure NumPy FP32 reference for the 32 -> 64 -> 32 -> 4 Conv1x1 ReLU MLP."""
    arr = np.asarray(x, dtype=np.float32)
    w1 = weights.w1[:, :, 0, 0]
    w2 = weights.w2[:, :, 0, 0]
    w3 = weights.w3[:, :, 0, 0]
    if arr.ndim == 1 and arr.shape == (SHIELD_FEAT_DIM,):
        h1 = np.maximum(w1 @ arr + weights.b1, 0.0)
        h2 = np.maximum(w2 @ h1 + weights.b2, 0.0)
        return (w3 @ h2 + weights.b3).astype(np.float32)
    if arr.ndim == 2 and arr.shape[1] == SHIELD_FEAT_DIM:
        h1 = np.maximum(arr @ w1.T + weights.b1, 0.0)
        h2 = np.maximum(h1 @ w2.T + weights.b2, 0.0)
        return (h2 @ w3.T + weights.b3).astype(np.float32)
    raise ValueError(f"expected shape ({SHIELD_FEAT_DIM},) or (N, {SHIELD_FEAT_DIM}), got {arr.shape}")


def shield_label_from_logits(logits: Sequence[float] | np.ndarray) -> tuple[str, float, dict[str, float]]:
    """Return ``(label, confidence, probs_dict)`` from 4 class logits."""
    arr = np.asarray(logits, dtype=np.float32).reshape(-1)
    if arr.shape != (SHIELD_OUT_DIM,) or not np.isfinite(arr).all():
        raise ValueError(f"logits must be finite length-{SHIELD_OUT_DIM} vector, got shape={arr.shape}")
    idx = int(np.argmax(arr))
    shifted = arr - float(np.max(arr))
    exps = np.exp(shifted)
    probs = exps / float(np.sum(exps))
    probs_map = {lbl: float(probs[i]) for i, lbl in enumerate(SHIELD_LABELS)}
    return SHIELD_LABELS[idx], float(probs[idx]), probs_map


# ------------------------------------------------- Frozen FP32 MLP Weights --

_FROZEN_WEIGHTS_B64 = (
    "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"
)


@lru_cache(maxsize=1)
def default_prompt_shield_weights() -> PromptShieldWeights:
    """Return bit-portable frozen FP32 weights matching ``prompt_shield.hef`` across all BLAS builds."""
    raw = zlib.decompress(base64.b64decode(_FROZEN_WEIGHTS_B64))
    arr = np.frombuffer(raw, dtype="<f4")
    n_w1 = SHIELD_HIDDEN1_DIM * SHIELD_FEAT_DIM
    n_b1 = SHIELD_HIDDEN1_DIM
    n_w2 = SHIELD_HIDDEN2_DIM * SHIELD_HIDDEN1_DIM
    n_b2 = SHIELD_HIDDEN2_DIM
    n_w3 = SHIELD_OUT_DIM * SHIELD_HIDDEN2_DIM
    n_b3 = SHIELD_OUT_DIM
    expected = n_w1 + n_b1 + n_w2 + n_b2 + n_w3 + n_b3
    if arr.size != expected:
        raise ValueError(f"frozen weights length mismatch: {arr.size} != {expected}")
    o1 = n_w1
    o2 = o1 + n_b1
    o3 = o2 + n_w2
    o4 = o3 + n_b2
    o5 = o4 + n_w3
    return PromptShieldWeights(
        w1=np.ascontiguousarray(arr[:o1].reshape(SHIELD_HIDDEN1_DIM, SHIELD_FEAT_DIM, 1, 1), dtype=np.float32),
        b1=np.ascontiguousarray(arr[o1:o2].copy(), dtype=np.float32),
        w2=np.ascontiguousarray(arr[o2:o3].reshape(SHIELD_HIDDEN2_DIM, SHIELD_HIDDEN1_DIM, 1, 1), dtype=np.float32),
        b2=np.ascontiguousarray(arr[o3:o4].copy(), dtype=np.float32),
        w3=np.ascontiguousarray(arr[o4:o5].reshape(SHIELD_OUT_DIM, SHIELD_HIDDEN2_DIM, 1, 1), dtype=np.float32),
        b3=np.ascontiguousarray(arr[o5:].copy(), dtype=np.float32),
    )


class NpuPromptShield:
    """Hailo-10H prompt-injection & secret/PII firewall (`<1 ms` NPU inference) with CPU FP32 fallback."""

    def __init__(
        self,
        *,
        hub_sock: str = DEFAULT_HAILO_HUB_SOCK,
        slot: str = PROMPT_SHIELD_SLOT,
        timeout_s: float = 0.25,
        mode: str = SHIELD_DEFAULT_MODE,
        threshold: float = SHIELD_DEFAULT_THRESHOLD,
        enabled: bool = True,
        weights: PromptShieldWeights | None = None,
        infer_fn: Callable[[str, bytes], tuple[bytes, int]] | None = None,
    ) -> None:
        if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
            raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}")
        norm_mode = str(mode or "").strip().lower()
        if norm_mode not in SHIELD_MODES:
            raise ValueError(f"mode must be one of {sorted(SHIELD_MODES)}, got {mode!r}")
        if isinstance(threshold, bool) or not math.isfinite(float(threshold)) or not (0.0 <= float(threshold) <= 1.0):
            raise ValueError(f"threshold must be finite in [0, 1], got {threshold!r}")
        self.hub_sock = str(hub_sock)
        self.slot = str(slot)
        self.timeout_s = min(max(float(timeout_s), MIN_TIMEOUT_MS / 1000.0), MAX_TIMEOUT_MS / 1000.0)
        self.mode = norm_mode
        self.threshold = float(threshold)
        self.enabled = bool(enabled)
        self._weights = weights or default_prompt_shield_weights()
        self._infer_fn = infer_fn
        self._socket_client = HailoHubSocketClient(self.hub_sock, timeout_s=self.timeout_s)
        self._stats_lock = threading.Lock()
        self._requests = 0
        self._npu_calls = 0
        self._cpu_fallbacks = 0
        self._blocked = 0
        self._warned = 0
        self._clean = 0
        self._bypassed = 0
        self._secret_matches = 0
        self._label_counts: dict[str, int] = {lbl: 0 for lbl in SHIELD_LABELS}
        self._npu_ms_total = 0.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> NpuPromptShield | None:
        """Build an ``NpuPromptShield`` when ``SPLICE_NPU_SHIELD`` is truthy."""
        source = os.environ if env is None else env
        if str(source.get("SPLICE_NPU_SHIELD", "") or "").strip().lower() not in _TRUTHY_ENV:
            return None
        hub_sock = str(source.get("SPLICE_HAILO_HUB_SOCK", "") or "").strip() or DEFAULT_HAILO_HUB_SOCK
        slot = str(source.get("SPLICE_NPU_SHIELD_SLOT", "") or "").strip() or PROMPT_SHIELD_SLOT
        if len(slot.encode("utf-8")) > MAX_SLOT_BYTES:
            slot = PROMPT_SHIELD_SLOT

        mode_raw = str(source.get("SPLICE_NPU_SHIELD_MODE", "") or "").strip().lower()
        mode = mode_raw if mode_raw in SHIELD_MODES else SHIELD_DEFAULT_MODE

        thresh_raw = str(source.get("SPLICE_NPU_SHIELD_THRESHOLD", "") or "").strip()
        threshold = SHIELD_DEFAULT_THRESHOLD
        if thresh_raw:
            try:
                parsed_t = float(thresh_raw)
            except ValueError:
                parsed_t = float("nan")
            if math.isfinite(parsed_t) and 0.0 <= parsed_t <= 1.0:
                threshold = parsed_t

        timeout_raw = str(source.get("SPLICE_NPU_SHIELD_TIMEOUT_MS", "") or "").strip()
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
            enabled=True,
        )

    def _score_logits(self, feat: np.ndarray) -> tuple[np.ndarray, int, str]:
        payload = np.ascontiguousarray(feat, dtype="<f4").tobytes()
        expected_bytes = SHIELD_OUT_DIM * 4
        try:
            if len(self.slot.encode("utf-8")) > MAX_SLOT_BYTES:
                raise ValueError(f"slot name exceeds {MAX_SLOT_BYTES} bytes")
            if self._infer_fn is not None:
                raw, infer_us = self._infer_fn(self.slot, payload)
            else:
                raw, infer_us = self._socket_client.infer(self.slot, payload)
            if len(raw) != expected_bytes:
                raise ValueError(f"expected {expected_bytes} output bytes, got {len(raw)}")
            logits = np.frombuffer(raw, dtype="<f4").copy()
            if not np.isfinite(logits).all():
                raise ValueError("non-finite logits from hailo-hub")
            return logits, int(infer_us), "npu"
        except (HailoHubSocketError, OSError, TimeoutError, OverflowError, ValueError, struct.error, RuntimeError):
            logits = prompt_shield_mlp_forward(feat, self._weights)
            return logits, 0, "cpu"

    def inspect_text(self, text: str, *, mode: str | None = None) -> ShieldDecision:
        """Inspect raw text and return a :class:`ShieldDecision`."""
        eff_mode = self.mode if mode is None else str(mode).strip().lower()
        if eff_mode not in SHIELD_MODES:
            eff_mode = self.mode

        feat, secret_match = featurize_shield_text(text)
        logits, infer_us, source = self._score_logits(feat)
        label, confidence, probs = shield_label_from_logits(logits)
        flagged = bool(label != "clean" and confidence >= self.threshold)
        blocked = bool(eff_mode == "enforce" and flagged)

        with self._stats_lock:
            self._requests += 1
            if source == "npu":
                self._npu_calls += 1
                self._npu_ms_total += float(infer_us) / 1000.0
            else:
                self._cpu_fallbacks += 1
            if blocked:
                self._blocked += 1
            elif flagged:
                self._warned += 1
            else:
                self._clean += 1
            if secret_match:
                self._secret_matches += 1
            self._label_counts[label] = self._label_counts.get(label, 0) + 1

        return ShieldDecision(
            label=label,
            blocked=blocked,
            confidence=confidence,
            probs={k: round(float(v), 5) for k, v in probs.items()},
            source=source,
            infer_us=infer_us,
            secret_match=secret_match,
        )

    def inspect_request(
        self,
        body: Mapping[str, Any],
        *,
        mode: str | None = None,
    ) -> ShieldDecision | None:
        """Inspect user & tool messages (plus completion ``prompt``) without mutating ``body``."""
        if not self.enabled:
            return None
        text = extract_shield_text(body)
        return self.inspect_text(text, mode=mode)

    def note_bypass(self) -> None:
        """Record an explicit per-request bypass via ``X-Splice-NPU-Shield: 0``."""
        with self._stats_lock:
            self._bypassed += 1

    def telemetry(self) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "enabled": self.enabled,
                "mode": self.mode,
                "threshold": self.threshold,
                "hub_sock": self.hub_sock,
                "slot": self.slot,
                "requests": self._requests,
                "npu_calls": self._npu_calls,
                "cpu_fallbacks": self._cpu_fallbacks,
                "blocked": self._blocked,
                "warned": self._warned,
                "clean": self._clean,
                "bypassed": self._bypassed,
                "secret_matches": self._secret_matches,
                "label_counts": dict(self._label_counts),
                "npu_ms_total": round(self._npu_ms_total, 3),
            }
