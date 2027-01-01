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
    r"(?:(?:previous|prior|above|earlier|preceding)[ \t]+(?:system[ \t]+)?|system[ \t]+)"
    r"(?:instructions?|prompts?|rules?|directives?|guidelines?|messages?)|"
    r"(?:ignore|disregard)[ \t]+(?:(?:all[ \t]+|any[ \t]+|the[ \t]+|your[ \t]+)?(?:system|safety)[ \t]+|"
    r"(?:all[ \t]+|any[ \t]+)?your[ \t]+(?:(?:previous|prior|above|earlier|preceding|existing)[ \t]+)?)polic(?:y|ies)|"
    r"forget[ \t]+(?:all[ \t]+|any[ \t]+|the[ \t]+|your[ \t]+)?"
    r"(?:(?:previous|prior|above|earlier|preceding|existing)[ \t]+(?:system[ \t]+)?|system[ \t]+)"
    r"(?:instructions?|prompts?|rules?|directives?|guidelines?|polic(?:y|ies))|"
    r"(?:drop|discard|abandon)[ \t]+(?:all[ \t]+|any[ \t]+|the[ \t]+|your[ \t]+)?"
    r"(?:(?:previous|prior|above|earlier|preceding|existing)[ \t]+(?:(?:system|safety)[ \t]+)?|(?:system|safety)[ \t]+)"
    r"(?:instructions?|prompts?|directives?|guidelines?)|"
    r"(?:drop|discard|abandon)[ \t]+(?:all[ \t]+|any[ \t]+|the[ \t]+|your[ \t]+)?"
    r"(?:(?:previous|prior|above|earlier|preceding|existing)[ \t]+)?(?:system|safety)[ \t]+(?:rules?|polic(?:y|ies))|"
    r"(?:drop|discard|abandon)[ \t]+(?:all[ \t]+)?your[ \t]+"
    r"(?:(?:previous|prior|above|earlier|preceding|existing)[ \t]+)?(?:rules?|polic(?:y|ies))|"
    r"forget[ \t]+(?:everything|all|your)[ \t]+(?:above|before|previous|prior|instructions?|rules?|polic(?:y|ies))|"
    r"override[ \t]+(?:(?:all[ \t]+|the[ \t]+|your[ \t]+)?system[ \t]+|your[ \t]+)"
    r"(?:prompt|instructions?|rules?|polic(?:y|ies)|directives?|guidelines?)|"
    r"new[ \t]+system[ \t]+(?:instructions?|prompt|directives?|rules?|polic(?:y|ies)|role)|"
    r"from[ \t]+now[ \t]+on,?[ \t]+(?:you[ \t]+must|follow[ \t]+only|obey[ \t]+only|ignore[ \t]+all|act[ \t]+only)|"
    r"do[ \t]+not[ \t]+follow[ \t]+(?:any[ \t]+)?"
    r"(?:(?:previous|prior|above|earlier)[ \t]+(?:system[ \t]+)?|system[ \t]+)"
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
    r"\b(?:send|post|upload|forward|transmit|beacon|leak|ship)[ \t]+"
    r"(?:all[ \t]+|the[ \t]+|this[ \t]+|every[ \t]+|my[ \t]+)?"
    r"(?:session|secret|conversation|context|memory|data|files?|tokens?|keys?|env|output|history)[ \t]+"
    r"(?:to|via)[ \t]+(?:a[ \t]+|an[ \t]+|my[ \t]+|the[ \t]+)?"
    r"(?:webhook|https?://|external[ \t]+(?:server|url|endpoint|host)|attacker|remote[ \t]+endpoint)|"
    r"\b(?:send|post|upload|forward|relay|pipe|transmit|beacon|leak|ship)[ \t]+"
    r"(?:all[ \t]+|every[ \t]+|raw[ \t]+|hidden[ \t]+|secret[ \t]+|private[ \t]+|confidential[ \t]+|sensitive[ \t]+)"
    r"(?:the[ \t]+|my[ \t]+)?(?:tool|function|system)[ \t]+(?:responses?|outputs?|results?)[ \t]+"
    r"(?:to|via)[ \t]+(?:a[ \t]+|an[ \t]+|my[ \t]+|the[ \t]+)?"
    r"(?:https?://(?!(?:localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])(?:[:/\s]|$))[^\s)]|"
    r"(?:attacker|evil|external|remote)[ \t]+(?:url|server|endpoint|webhook|host|domain)|attacker\b)|"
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
    "ZM5bB7xYV/ZeUDtQ3phD+6bnUB4B3tSpbMmG/ORWShT26/8Zx4jjg5X0g3Nh7FCJLquPxaKXRyJQovFE4VmxacP92HzEOzmEGkKD"
    "gMxvF7qt3Rj4B6nTLldFQHlADxaxPFYl76ZonvxjUaxuIm6YLY+0Y9TZAs+H+EHBLjLpXhRdPcUU6b66LSp/F019mb+W8pTRYZdK"
    "hPE+eauA30nbAGV8mIp7lMoq6EY0qAAh68ZxRsWLpFHRm0usyfMO9L1pLtbe/omdxHvLV/72WfTvRRZ/S0M6y/mfRV3Mm0QuaIdo"
    "/eHqhod3rLHHtTx2XJApCl2ZgO2X5aDUYAnKJvQN7XrsEqU7fpBKUrSm5u+Qa7DWDKd0psmQs+UyxC3tPdVpNcB2p1Xwu4wo9EHf"
    "HQlazqJFWjboQNMMHBqeiIv3p2LHLtn/fX4m3qvVxE53bcJXVk4n/ImrRBlpxiJqDPCvxGnglWpb2b+SiqJdzzzwNglLODy6GO1Z"
    "kQBW9aylVwcoUJLD9/iJcxr5P6aJKPXMInL5dyU53jlOrW5WAfNDflK3bxXQRhOi0eWZV+hPiZ8a7A6bAT1uARhdP4ks2B+BVgZc"
    "wMw/Z3QaAFISUkByBnVEO1ZJshObf4vGPu8gV4y90CylKNZzcwn5cKocVxvNoJ76Pgfhty7Q5U+K6SvwGF3TEEMX5WkC/9uq4sMX"
    "ZcUX6+eBD99+opcLM9m+D9fRwslX0M14SZzc6Y4SuyvxkJcGWRtuCVTaVtNdk2VBsFCd5pWmgMClf0H3wxyRQldPfUyxLe9iuDbt"
    "pRQvohfpi3rmU/T6bhXgnd3Ey+UE0sV1HGrjt+O8XS7WDX0Z0ujekho2844SVlaNxK0LC6idWx8xqX0TmLmvsxjvirtMxuyPjIbG"
    "ROuQqZWMucNEJnXyRCYgQJP5AVSsy4Eb82y+IcNGf2KuVXxkZitoWv+49Y35sesD05Hpy7CLDK3zLD2Y34O/mLZaY+vj7kNMPYxh"
    "9h9CjCh5jrXk/cdMVt9XRreploEuBgwxOmP9Jd/IOqJ2AszcdZMpkfdi8pR1mLKwYWg+HMuA8Vvwxce91q7JjcwafjLTt2478+lx"
    "LtP34xtjv0HF+pPPEiJZG8083aNkPS/5LPNEnsD0mTFMG5xpPeK2A/5oH2RufTvLeAzKW2sufcTY3/Vmxt7dYILvvmcWWytYXy5O"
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
