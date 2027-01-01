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
    r"(?:webhook|https?://(?!(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?(?:/|\b))|"
    r"external[ \t]+(?:server|url|endpoint|host)|attacker|remote[ \t]+endpoint)|"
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
    "pe+w0G1vv049m8="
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
