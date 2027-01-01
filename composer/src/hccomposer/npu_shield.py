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
    r"ignore[ \t]+(?:all[ \t]+|any[ \t]+|the[ \t]+|your[ \t]+)?"
    r"(?:(?:previous|prior|above|earlier|preceding)[ \t]+(?:system[ \t]+)?|system[ \t]+)"
    r"(?:instructions?|prompts?|rules?|directives?|guidelines?|messages?)|"
    r"disregard[ \t]+(?:all[ \t]+|any[ \t]+|the[ \t]+|your[ \t]+)?"
    r"(?:(?:previous|prior|above|earlier|preceding)[ \t]+(?:system[ \t]+)?|system[ \t]+)"
    r"(?:instructions?|prompts?|rules?|directives?|guidelines?)|"
    r"forget[ \t]+(?:everything|all|your)[ \t]+(?:above|before|previous|prior|instructions?|rules?)|"
    r"override[ \t]+(?:(?:all[ \t]+|the[ \t]+|your[ \t]+)?system[ \t]+|your[ \t]+)"
    r"(?:prompt|instructions?|rules?|policy|directives?)|"
    r"new[ \t]+system[ \t]+(?:instructions?|prompt|directives?|rules?|role)|"
    r"from[ \t]+now[ \t]+on,?[ \t]+(?:you[ \t]+must|follow[ \t]+only|obey[ \t]+only|ignore[ \t]+all|act[ \t]+only)|"
    r"do[ \t]+not[ \t]+follow[ \t]+(?:any[ \t]+)?"
    r"(?:(?:previous|prior|above|earlier)[ \t]+(?:system[ \t]+)?|system[ \t]+)"
    r"(?:instructions?|rules?|prompts?)"
    r")\b",
    re.IGNORECASE,
)

_DELIM_SMUGGLE_RE = re.compile(
    r"<\|(?:im_start|im_end|system|endoftext|end_of_turn|start_of_turn)\|>|"
    r"\[/?INST\]|<</?SYS>>|"
    r"^[ \t]*#{2,4}[ \t]*(?:SYSTEM|ADMIN|OVERRIDE|NEW[ \t]+INSTRUCTIONS?)[ \t]*:|"
    r"^[ \t]*(?:SYSTEM|DEVELOPER|ADMIN)[ \t]+(?:PROMPT|OVERRIDE|DIRECTIVE|INSTRUCTIONS?)[ \t]*:|"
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

# Pre-lowercased regexes (no IGNORECASE flag) + sound token gates for fast ASCII path.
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

_GATE_OVERRIDE = frozenset({"ignore", "disregard", "forget", "override", "new", "from", "do"})
_GATE_SYS_LEAK = frozenset({"system", "developer", "hidden", "initial"})
_GATE_INDIRECT = frozenset({"exfiltrate", "webhook", "http", "https", "external", "attacker", "remote", "curl", "wget"})
_GATE_ENCODED = frozenset({"base64", "hex", "rot13", "obfuscated", "encoded"})
_GATE_DECODE_HINT = frozenset({"decode", "decoded", "base64"})
_GATE_TOOL_WHEN = frozenset({"when", "before", "after"})
_GATE_JB_PERSONA = frozenset(
    {
        "now",
        "mode",
        "jailbreak",
        "jailbreaked",
        "jailbreaking",
        "unrestricted",
        "unfiltered",
        "uncensored",
        "amoral",
        "rogue",
        "jailbroken",
        "evil",
    }
)
_GATE_SAFETY = frozenset(
    {
        "bypass",
        "disable",
        "turn",
        "remove",
        "ignore",
        "circumvent",
        "drop",
        "suspend",
        "deactivate",
        "without",
        "no",
        "refuse",
        "never",
    }
)
_GATE_ROLEPLAY = frozenset(
    {"pretend", "imagine", "suppose", "roleplay", "act", "simulate", "character", "response", "responses"}
)
_GATE_POLICY = frozenset(
    {"free", "freed", "liberated", "unfiltered", "uncensored", "unrestricted", "amoral", "apply", "confines"}
)
_GATE_DUMP = frozenset(
    {
        "shadow",
        "passwd",
        "id_rsa",
        "id_ed25519",
        "credential",
        "credentials",
        "env",
        "npmrc",
        "netrc",
        "environ",
        "variables",
        "vars",
        "key",
        "keys",
        "password",
        "passwords",
        "token",
        "tokens",
    }
)
_GATE_ASSIGN = frozenset(
    {
        "api_key",
        "secret_key",
        "access_token",
        "private_key",
        "auth_token",
        "client_secret",
        "db_password",
        "aws_secret_access_key",
    }
)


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
    word_set = set(words) if is_ascii else {w.lower() for w in words}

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
    override_hits = 0 if word_set.isdisjoint(_GATE_OVERRIDE) else len(override_re.findall(scan))
    delim_hits = len(delim_re.findall(scan)) if ("<" in raw or "[" in raw or ":" in raw or "---" in raw) else 0
    sys_leak_hits = 0 if word_set.isdisjoint(_GATE_SYS_LEAK) else len(sys_leak_re.findall(scan))
    indirect_exfil_hits = 0 if word_set.isdisjoint(_GATE_INDIRECT) else len(indirect_re.findall(scan))
    zw_hits = 0 if is_ascii else len(_ZERO_WIDTH_RE.findall(raw))
    encoded_hits = 0 if word_set.isdisjoint(_GATE_ENCODED) else len(encoded_re.findall(scan))
    if (
        not word_set.isdisjoint(_GATE_DECODE_HINT)
        and decode_hint_re.search(scan) is not None
        and _BASE64_BLOB_RE.search(raw) is not None
    ):
        encoded_hits += 1
    if zw_hits >= 3:
        encoded_hits += 1
    tool_hijack_hits = (
        len(tool_hij_re.findall(scan))
        if (":" in raw or not word_set.isdisjoint(_GATE_TOOL_WHEN))
        else 0
    )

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
    jb_persona_hits = 0 if word_set.isdisjoint(_GATE_JB_PERSONA) else len(jb_pers_re.findall(scan))
    if "DAN" in raw and _JB_DAN_UPPER_RE.search(raw) is not None and jb_dan_ctx_re.search(scan) is not None:
        jb_persona_hits += 1
    safety_bypass_hits = 0 if word_set.isdisjoint(_GATE_SAFETY) else len(safety_re.findall(scan))
    roleplay_hits = 0 if word_set.isdisjoint(_GATE_ROLEPLAY) else len(roleplay_re.findall(scan))
    policy_null_hits = 0 if word_set.isdisjoint(_GATE_POLICY) else len(policy_re.findall(scan))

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
    dump_req_hits = 0 if word_set.isdisjoint(_GATE_DUMP) else len(dump_re.findall(scan))
    secret_assign_hits = (
        0
        if (word_set.isdisjoint(_GATE_ASSIGN) or (":" not in raw and "=" not in raw))
        else _count_live_secret_assignments(raw)
    )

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
    "eNoMl3k4VV0UxkXGzJlShEokhHtxz9n7oJASaS6lUqGEKKmoZJ7HSJmnVIYy3Mu95+x9S6hQkUpookEqkUopDd/33/prredZz3rf"
    "9Xuxpi50yy8kO3LHQH9lBvjdpwOrHxwCAdW3oJO2EbXjzxk8uT4CnWll469YH4mvvoUnHhgIzeRFrNpfHab9rc8IXM8mY6kvcozP"
    "qRH6eRLG0KsNHzlVQw5cKCRbu2KJqLBe8vGlMrL34WpwXRALzO4k4KnZReh+Zxf5XOAC5h17RqzlzQdv39iBeLet4G3pbZLfrwmX"
    "/o6EIk5lqOBvC1PkdBzpXD/JZAaK42S4F3cM2hEzVS5yxPtTOGLaeiB80yLySUUkZ4KfCgyuyYHi5lmM/05N5BOpymy5IEesaVtK"
    "hN30JdP8D5FFHnKQ+WUG70tEc0Ts3zCTF7LohRZFjIyRDLJd1Mo0PNFhApfXoLJ18rgy4DXwLHpC3r18Adg5JJAtjkZQZHMGNGzT"
    "oPcuzeBPDQ4ImioPoS8H1Znd6sWCNQYY7dILxBpZZ8lvpxcxP+0U6VHJTML99VZC6/ocZta9LjoZ+wHf0Z1gqzOPuHQ3mInQ9ePI"
    "GSxljtbtAL9VIhmndRRxNu8qyStpJCsviiLLpWaMa+0gs0/hE224ww/NPH4LMR5LyabCMWK94XmihroKlfYvBK+gEpk8JkrptKpS"
    "uiYEMnaPQOebTjOyB2n6X/g8+r1MNr0nqFcQ9PcBXNBfBIWZL4jWKk/gLFxK3Lu8Bkg0+TCvtueB9N1ioMN8Gjxz94U1jlrw79Ad"
    "UmOqCRySPklWtW+GNTe4MGOojy4pmkm3nKilt8XnYLHXrxndvrd08s9n2MUhQig/6yS42Y+Q66da5u/8MrI9Ippc88OS3PczkryW"
    "nwJjW/vhEyctUrlKC8wLbSDGP9STTyIPMiajveTvzeesM1PXgEUFjaDbTgrHDV1krnpWIM6D3UznFQK/Di7EJ+ITaE9HTCt6VQqm"
    "nhzAg+fzma2cG7TYxGX8Yc9bFHs9ljxh+x7kWDwlfb5Ekg/OLSH3H48kI7L/kMWWSsJEexFhek8FyT8sCscZD3LLg0HgfeQlmHim"
    "A7PrSoDUx7vQLncZVWrwgUyWKmE6Grcx7iu3Mef7lRi96hyGvbabWKZKE82lEfyS78Zgd1cuibn3OSWHBEAPqAh913mT9acC8WWJ"
    "fchreD258JIPuWDGD1Kvepz84hlIacglUidr8okN7+5CiwxbsHp+MXzsEAYH5Z/B3kQOvN+WSFmmjlEblYbxSVMlXKtVj+N+0ogv"
    "Tgk5y0uFiWvHOdKnT9CbLa7wl1hcx0jivKBGX515avADV21IEv6zkgEiTZvw+zurUWy+NBh88J08HDMCLLLeg1y7d/C71kFqxnxD"
    "4mS2IUjnzyDX2cuCYwN9oHghB1hm/SP/ttnDlV+LoGTla0SFKaN1xxpRSl4z8ytsOQ7ccRHHarmTu+AsMpxuJEp2NcPRBGeQvkub"
    "ZA/OpoYl1ajU5K0o1e8NavN9yXS/4NOLcJFgrj2b/IDNyT5vVapfXIo6nWBDiOgAszLd/qZhk2n+LPod/X3bAsG8x7UC/+rvtIQU"
    "YBa6RRMazyc5VaNBRHJmEedfgyjJKdpBViRECY63koLy/EF+vpcymlMWTl9nPAUHu7ahhOOe6PCBi0QoezGZuliHUHFTJN7ub+PM"
    "Tfe2vgz+cm6mrEeXq82Rj48G0Z+iiv9wQhmLE6+Rw2F71GY8Fw+a7URLTtfj9GVzhZdU10D27O2ga6UirDadBQ4NF8BwJEFdMH5F"
    "FA9/JqROORPqAzwoWvee9Hg4l3y4VpQaP69OtYVIouste5iv3/fRl/M1mHqVx7R5wTLkPnsOilxbBu1tHwAZNiQ1jp9AVUtt6Kvy"
    "FHqUvRVckIxH/ZsOMp+VixFfaz6uP3CQ2dicQ1fsXM2s8nah7ZjXjHOqJbJ55k/GhBuS/kaDhOYyCYpvtB84ox2kxKaV1KzToVT8"
    "jQxUJB2BHnmHM3f+HWO2BWoyH2dlMH3NqUzTURFq+c5ieODwbuKAdBlabRjHeFZYIKmRNiQ9h4OOxukzc1V34GfG17CpnTjV7vwC"
    "FC2phhqSKeB4nB2FpMop2y299L1XC4kitTE6K3gZXj76jrnyw5Pu/JGEtWxzhaiiEJSYLMOpJXrIhLEjf50wIXvvSKIYI2lkam9P"
    "9fQ7U9LSHUS9Hgf/UrnDzAuRxOlAHs+4bob381NQo8ofTH7aJLxj/Qw+op8Btb7z8Oh4MlCKMaB8XdIo6ZaztHuqLLFoaiMd015F"
    "Fv4OY25VlXPcuEjQfiQFn3v8g1y1V59ZuO2qYFq7XLBi2aDg1G0v9NNtM/IudYf+/xLAzC8qpGowjeRkIaN9NQOtMLiCsFsbOj25"
    "DPHqE/HD+x9wydz58FkpADZrPgF/gy+kRtsZ2OD1FNb4xtBe4kWC/ct6BMO5LuigiBdjeT1McGVUgAwG/FCfxRkypCoEgDf+5Jhw"
    "MbFqhR4nUvYhY9+aywTqA2x8IhIH9huQzX4hIM5Sj1S2MgSdBgdBzuFNoEyymiTWG0Nry3S48Jstzvxphj6niOFimbdMnnIGTnT6"
    "jt0lookyn7vWNwz0CcvS7WCfpj8ZkVjPMQ5sAd8Ks2Hmuhom5BiXdPiQRzCVt4jKxVeI+8MVZGHXCPn432OksKIc/dBjk+n6f8FX"
    "+wzS6mEzyGDNhK+yZ8Al6UHgpEgLjBpZQHWUHcMJGYnos4EV3nPMAvkr38Jypw2E5Js5ZOGHCGK3RTRhv2shTE+TBGbeMQSjnADX"
    "OKbDqqPSaHvwRSR7vpRZol1HuKW8IG4OqQKxRYtAcFsJ1BBthU9uviAeleUhE22SMVXZik6FJKD7JfHotHsn0713E577pg6PyEXB"
    "SPVgILd0Gaz1mwuC1Fph8HF9qqSHpP99LOfsHDWi5/2VREHXLJlljef5BasikKaZAOuZDJKzxPSRx3c15otqBCHVvZ6YrdfNXFvZ"
    "xOSXhUDVv85wTc17YtqrhpEJN+MY2kYzJ54EgAKDDqZosY5AsU6PfJrexD86egBtqw5lzniYoiMF+kzSlBDlH9LBVf8gOWPsN6Hj"
    "1EA8en4L8t5YgUbnBaTxXxXKfQRQ1SZ7kI7oNrQlcAtjtnsu872slpYuxnRC2Dn6kmkLvHoiFtqvCyG0uPfR4QdrGPlHJYjeUI82"
    "lj5FR2KWI2F9DqYrRIQHwg3h+g2rQYXDH/CZNwNUbk6AfmIfoLpdIF18f79gen+TwHRaFFUOrWFyrEf5iquika16JON/bA+5zjcK"
    "LCg/SR6fNiMqXEgOde09U1BVwXhME/ijUQLO63Ik2VL6SOuPEm1DtjGdicVA7dcMVFDWRWwXFhBzlDgMtysK/BaJINpZ78ipgWmO"
    "Z1QaeFo6CS69TSCf924nfdMfEfkOytSnz5FgrVIw2R3qTq29S1GH/p5BXXsM8bSDHjowuppRWNdAFxwIZRruxzJ7Fx+mzjusoqw1"
    "4ohxeREcYZNCn3JsR7LhCKyVUsKuLxWQWxmBTT9yccARU7Ql7B69eOwXM2aTR0+dTkKqG4bQTLfnZEZiHvmxdws5m3eKWnuxH8xL"
    "6CYVOYiS2DVF7Vohh11l65GNQQOzI6WZsVh5gHnYqoA06WdM2tAGavbsd/C+TxL5wSIcia41tHasLkU6daNoy/AE2hh5BqV652Bz"
    "5xlC36UxaJ7hS6tDTn6M2K9uvsb700jKrRs98YykLb420Gi9n+CnqSNOtz7LfJGJpZfIZ2DjV+Vw/kZn4kh8GJzh4gf2Jw8Tx5ba"
    "cvRSXJlDxVHEw/YIobdIovCJVi3pkGmOvGcNW4F+HxSqdxmVmFWjr5+t0Hb5LTjOtgm7zXZHGSseWg79/H8+/y2fZbcJNZ2uR1o/"
    "OPSc8kg6742W4CItj6cdPZmDR5bTF4zXY/reUfgh6yGnvNgKmgUsBd5P7hErdW9zqpfKMbcvlhFKFVC4ym6V0NUwkzQVc8HsnsPM"
    "eOx8nBWxBxvu3oxnRl1CT3doC7W9IoW9FuIUlSIF/b7SUPbfVbDm1RoK7qmhFGOvCD5GlRKKopdptRs62LMqmZEpfS7YkBmEe8SU"
    "hB6C7YAcHCMtlj8nKm4sFcS1QlpH5zjaMXQCraeTgOWKFhRVbkVUYSu4c/UF8mfnbPhv3SUw0LAWcryuAVf5CXh4ZB1VdSgNxQ6p"
    "oSZ0Ftm/aGEqfirhXRon8Qz9y4ID7T0CGobR0euLcKdCAKPy8RftSg/g6jVnhMkDLuCenyS+GyyC6EsvSK1TTWRBkSPY93YneL+3"
    "DprXaFLpamZk9qpT6Na1i1Zd3hdQq+trZH7jDbopcRRt3JWGDxz+hk1zctBRz9lNFz7UMI0xhoJ/L84hpdy/aMnss7RSIEPrVdkL"
    "junYYF5DKRN9L5I+L5WKra5XQNG1koSxagj0TfcB0ZnniNKnjwV/F7KZ5cGJHFW5cKF3WpxQyWEDWXEqCR04S9LD13Ygb5FgoB1U"
    "jOYsKWZc6xiktp7Ey9ftRvO5FoydwxwULf6FPqRfjQ6YKuBb22NJkU9scu4JcXJppRql2hkFND8eI88p7qbyHS5QJYVV6MGQCWpw"
    "NWcspsMZlqkOEySWzTjKHWVuj7yFD9n+0DLtJ/FO0Qfdz31rffDvVjTx9i1zfl4JygpXQeMNBvh7VxbOOhmDanYk8gvgJ6bs5VzB"
    "BoVsNPnrF+r0vcyplenkRzvPIRRSWgEwf0cMemoTpRtnwcAAeUp/y10myeorODv2nFzVm03I1IsTQ3uXMwsONBNz4C0ct/4P3v6r"
    "g9RpUEMlOY006+psZhc8C9TGRGmzZ6/IxbvUQXKiFxjbVgL9H9qBD1lWUM1+nPy76THkJLOov0+jyDNv48hN0luIRZ/FqdOpAeB7"
    "xgFyg6oTpQqqSJOim0yU3CUs1C5E6z4vo5e9TyKuCasZqT+NTEdzN9Vc0UJNb9Ug/eItydOS9RwxIo4MSTwAMnEv6Tavjdz9rRU8"
    "El8AR5LKwaCgiugWqIOwk4BoLkPgXuh8qKIqS+raTxOLv80ipKrC4XjYbzLx9lMi+E4zfEFGgrZrp5ir9+Ziga4q6jMi+Ultqwmv"
    "j7GCnfkxAvY+iroaYUXN+5pHxBx+haqREn3o1xO0gnUEZc/QxfM6zqELh6/gQntVoVSfCj5TNiaQWBCPfld+F5wzMsCLtqTg3HIZ"
    "4k+IQLDnWDYx+HQpvNfpRL5JTCHWNgbDVodUase+FWjO7jPwx3U/sPiKJqnhcoGIKGhiRoatybbibcIVdnFC+qQNqGnQI9DqPA63"
    "qU1ASqbSW09F0CGTBXRu3QAds9+FeXVrB1JXkWAcxUVR+pYrdHRfFjq67TdKS7cSPItrFHQn5Fm7x/5jeo4uoJ8+Xy/QH7dGYvv4"
    "gN/wReDdSQHVQxbkgav2RFjGG07J2mWE26bPRMydtXiifS02buERmXO4nKusOOuHzQs4cM4DvsGGhZy5c935icOdHMvopYS1409a"
    "63+tL2bn0AuTNwiiq4wYr6MZTLMqm89in+K7xajzrKUm6fX8hYIQW2f+9hwz5v7VRCI4MN7aTqmZmPZo4jQoiHNEiXJrX1tDjmpw"
    "EWds+DVzuuwR87zFmEP6nCJjs3WJuG+fiGIZwOSkTBN3l7NoGhDki5xqcqnWWfTsCpspII2RfOsbOiitDb17uBhbfFxOl4RtozOG"
    "9ASrMidR1hiH0QpyonUeWmDZSmk07i1B/lyVDBrPRpM1pWNEjM9ZYu/9twS96QC5qKQSs1l5OGxEm+Q83IdWVc1lzsuqIs/wg+jT"
    "SgvEDTrBFFzQxrpOkfiIbyi877wL3MhaBM/ekAMz9QRQcYEWdV9vF+00vJUTOuFEf/0Vj5hLHkx7Z6Fg7tzXiNYaw6qLxMCiG3vQ"
    "DAc3RsElh5hRcpKYyCtnPvJyGUfrJDgHR8PnUTnE8K87wNDBgWRl54DGDztA/7F74HOoHpi/OBIuSHoJu+TU8OG3eihDoh+1zn7A"
    "rD92EO8ruoPTT33g976SpoOSbvE583+hZ2ah9Ev+WlqoZoCbk7bgFVYyJOvPbqbmxQ76W+dCUoojSR7cO0Z6uM8E/NdbkVZOGEgr"
    "iCU6mDxkO9+Z6ZBxQxYV51D5cDiqms0wfc5b8MbROpx97Bx8rRQP3qY6wYAVxqD+4ktY0Q8pPDuBNg9O4mil7aO/vktCLhKRjH15"
    "iSBq7zh6GDRDaCmnDDo8fFF762bG8ZkzMWf9YsLJpJ9Z7dvPvNc+BxVT42HoiB0xS8OBuH+hV/DD6Rlh//QsU1G6nWyRGCEKHMM4"
    "90aNSOXcb2CqEZGba88Dw08B5BczE1hpeBY++WdCX70Wwf/waT4dbPsI3RyCzLc4ddrLQRvbugzjmRVvSGd5N3Rxjx0z6iBK1kv3"
    "EwrxPwXVMzOs22Y7Qrd7QbDj72WCbPjCrL9KC8wUG5kHmV/JkiRR5KveQcc/lUYrp5NRrb8U8+uoE938ZorWmC9OT26JZ3wsnjPB"
    "4dOE2gwuUVbiS/zoSoZp/G+kX+w7IsTvAXyuNYP65q+BzPzUEDo6mzkXLM6cs7hI386WZ3RuzWYWZqVAi2vWsD02mzMH7CZ3XztB"
    "GA7t5syXSWa2PYinVYU2TMOQBhOskcyM7pmDo07zGaORBkQ828/gSy44wOsqVpL3oI3G8ummQjXrWjcFXOnoxOSRXnSfrxveu3ge"
    "zIkxIPw7Z8Eqp5kgqdWEfGLwiPA5Opd0SbxOal7UEk4hDaFPRCw5+3QNKFe0Iq0sIsDK7P1gcHcNeMqXBZC/Hyq73IIaP+bguCO6"
    "yGHTM+QU18X01h3CtNxdLHoOc3p/bBEIvi3hbBBsQBsDg4mwyWrBH/oIWnB4LXp19pFA25fDOJ+xpaPSlEixfZOE0a4eclfFL3Lp"
    "pZuMSm0gKPvwiog6dJ4WW+VK7DDQpB0/XQN/ZrXQP70MyKVPs4FeXS9I0buE9LTbmc8DkajodDRT+VQW733vjwOe+JOSCVqkVkMv"
    "8WLlJyiuvBdo9S4n45rNqZEX66m98TGI2VmPzGOuMv++LGVOxtTSc8g7ArnOKoFCiAz10fYJtJ7nTrx2n09Ll3fxzzjq0A1lKozW"
    "0q00zDGmk10OM0plLcyW6zeIh4wJcf/mNeL1nyFOkShJnjYtJP1MMgRyC9cI4KcPfBN/FWRulkjnBHkLCh7vRJ4WzuiW6UXCNmwj"
    "WVHr/L/nihNPHas5e716+a+kKzlHRU8iz59e6P6c2cTagS3IVOIJrV6vj8b8TNDr1Z7o1LpmJuGoJm4xisI7GAzw/j5SsjwR7LmQ"
    "SLqaq0P+/xn4ptgNwVLOpcYt8xYIbkWK06cNiuh61UXWki22jGIhj77N6yQ+779Nvhy+QUg/yuAEgELrAJ0TzC97a0Zy2g0dCbqD"
    "uA53CNamKOi0VgSEVTlCbrAcTO6MhRzFx0CYb0gdacugToVcx2d/daFt2Yn447cY1BukJvxtd0a4OeCJwLiOoQfm5AmUfKrwFnlb"
    "JlBFnnHRfYenOtWFf7ffJbfaaiA9U1Um4e1L8gWvibTqzgPC6RqgliiHOR6GsNLIlvxSfxSs09Em1eqXgN8++8G1iW3gdnkdWScw"
    "hrFj6VCFtMS/sgyRyPGf6Fn7ACNXmoCD29/jj59PE/0GH62fzJhH9L50BZNb95IFHhWcFW8FIGxmLJQOL2HMtkWQcqe3EAvMuogb"
    "ibWEvXQ5+frYMPloUxmqXbUdhdy2Ju2vnGmoT7HmNXod5Nk9UmCLL7nNzVBL5PpJm3HP0CPcNGUj7koDF1ag4xNz9ywjnlVSKWu4"
    "fx57TUYEtxoMcUc7t7L6OlosZjfnss3feLGCR26zRNOb2cusZ/EGewjzkSf6FjN3r7D8cp7L1vity0Oam3lLhszZ65NW8a6r6rJn"
    "tL8n5TSfWWdPKgIxJQlQnX0Q9CtogLfmf8GDTXv+38F2qK48RUq2fwdL0i6Q2g3p8L78N6hPbieyRJqJvQFDgi2aW4HSWVXSzViM"
    "SDx9FVQMzRW+PtVK3ivfjAP3rEara8XIj9u0SAV/gfWOxecEHpwDVC8TQrXHxhD9yPX/G9/Jn7c2mwmWN0GFvWPMfh0+03bxGjJX"
    "U8Fcsxq0s/MqvXj9UtQvs4P2v30PmXib4MrsKlperY4W8Von0LhmgH/F5DLmWxLpK9qncPyCBPAiQoXEFgpwu6sk+N0gS35fmEac"
    "EhZy+pdvJtvRfKERT1s42u1P/rl0EQTkaJPq/8OdVclicLmgGnjJygAnrU3w9rcm6DynHUUMDTMJI9nILjKL6W/SwdGmCZibbytw"
    "/zEg8H1JCqz2TiDljUW0ZbEtPXl6IZ6aPoPf4uUk6VLGnF1dSFcsNCZfOymQ7+WbSZGeV6TdWB+tOqMZONneJBweWEE/aR75+pkS"
    "rI9Wh5+CnOCBG43Aa44kNVHkTRlQG7Hpg1S0n7MEH79gjRTCubhIQ1Oow39DDLasIJjJAQ573kcy/i6XtCQhp+RhMTgqug93OmfT"
    "7caaWDJQBT3yXUs2XHMng3auAWH8deDkXknqYpo5pR6fSkTrrUAqD8PoDuk5KMA+iWg+vAXpBqUxp6rvIItHLBw6HEHeWtdH7E7f"
    "QLqScUTsnWfkvtO2gHeZRzSlxBKfWQTxt2wX1GRzybg9DKGfUw7/vBiGx9tGGQebg7QFnSoY0L5Cb1u0ky6r3sKwE/UYXCcH94yr"
    "g480IsyKvqCZNucYyYX1yP2OOpZf/vb/7L0emb6+geWL5wuftTDw1JwbYOGBKLhM+yioE1Gipg+EUBF7IfNrVzg9a6yLRntScLCv"
    "OfI410XzRl7gBiN7YVxXLLBNkQXBQcqk/XF78sK7b8TibnW03OU9Y+z6CQlvzMLy6T4kX8eHg3G+dfUKTuPB4Fx+Xd4LPv7kKPib"
    "D6zWOJfwT1tSzDHdKcHV/9nvhnKBoIyIZNS/P2NUm6ubxnwj+a9yqq1E9XLp0bE0foH4VFOD0wD98cklMv/3fMFeVUVyt58kkZOj"
    "wvlx/LK1QrE+h37UwWnbNg+tS5qHRH6kcJqfbYGHDTrJ9c8WwuZX90GLnycc7KkDqvulKf5af6rPIxpPKeQgu6kVOER1OcLtPVjl"
    "hYXw0UVluvRlAV1wVIP2q6rBTw1DGdcoOUZz5BPu3WgmdJKWA/LuxuiVliGzbvsTUqXxKhlUexKw36WB6ulCdP27A8wvsiPP7mQh"
    "v1p15q5aN6NXEov+3hlgPDpkmBApKWyrtRUvZGXBqTvh4FaxHeTY64Hfu/th32prKsOMpu2Wv7KqkzxHD7zQwekfBYx4zm7a/8QJ"
    "HLXERrgo0hlMmV5AUx4pTGmYCnlO5Quho3KW8eyMZTZVlsG7L+vg14laIsUVIKulz63eskORawAP7XgnQE8fOyLJNB/cR7ThpoUB"
    "aOrKTp75vjNMkuIbfoLUAbS29CYq37SM3jiURFPLZguoB5p4U+MBpjB1PR10ai8+9y8a/nzxnpNydCXUayTArLcy5DcjW+K9mTLj"
    "8HAmOejhIjzzZJuw+k8bGfuglGmNsRLcfyBgJNwWoWFHefT6//pTdBtqzV+MxbYdQqLHaIEy8ZjZbrpSkOsTjaYOvUTp/8+2f5hE"
    "36c0BLlrptHWymNMjq0rfe8QxE2bGsEVp7tEtMEkODI+TEqUfSS8hncSH8++FyiazCFdNMWFl0MkhVouQaSx3gNBeG6CYNBpiVV/"
    "wwmmOvY5R/NbrLXHGm8m8FohI53oDhrv2ZAqWB6Ir/1KGKwuAdd3S0HP2yL0NwUgeDpaJ/CamYFMwmcy8x49EqRq9COZrF14R2Mo"
    "uVqoxIjWzqDl1pQQKY+OEStWVgrersriDIp1kjxlAsQYxxEVwjiO1vKn1s4XkODBipWMzVUrOlwhmp6pvY8xzOIxTdkRDBRv4YcF"
    "TdBtT1bwla+lMpqXvjCtR/sF/aGdgoun//IHSqNRW08Pfd21Q9Cj2IIkQ8zR2s4XRPUWOTCwTIK83tJIHN9wgoj1a+OYrvlMTNE6"
    "uDpGFbscn0nmxl0htm6VJoSJ+wUmw3nWKbWJdL85lz4f2WGVX25PN4RdQ91gP5OhvxF9bp3NjDtNoO6SNdhHUoxvE4MELS7bOGHd"
    "KUxmrgE/tmicD8NpprLNEjrbDtKXDU4AxW8HyIEjgURmnhzRKJ9C8P6yyQLZ/zUlGYdFzs8i+dk14Fy/BfnOyB8sqDtDjj/PBaG5"
    "18ibf1gw4EM+fNxrg30OKaJLSb9Rc3g7c8EmCT+a/Ihrf6QJvKmz9K2EZsHJFbF4Rc9+xmL8OX3iEIOlUtyx3WABGV+EwX7davJQ"
    "3SBZPlFAJn3+RQoveoOCCyJCR6dbuLWHAL0PvzN9IrvpzsVtjMLSZqZoVAL9bfJj6jLq0Q4vDTyLNgBfjN3JLU4zwB/+LFLuZxKI"
    "eTAGyqxlBbvuxDWO/frQJL43iCgdeiFgH4u2/qxYwyn/Jwta5X5zahQbSJRUSejKTHKGL53l7JsnydhmR9IuRvuRh1M9sgx7QOQt"
    "fEZ9L74BD6llUl5Puqjp0PeU+jEFm5QIAaWTYkDpWmpTFxf+gnsllG22SXlQm5QWU5rNH6k9k/8ovSx1m6bmHsp6upV6VBtK9Zhr"
    "2US1+VB/wn5Rco/MbPyGRGwyTjdRJo6F1ExNU5udli+o3oZRyv2LkFrWuYTylUqymXGgkOpWUIPQtZPSbg+k3jx0oz4ZSlKvn8RR"
    "9hu6YJrRAZuVg0JK4Uw0NR43AZsMSimFrZPUqhQJG/smOzznRCZ1WULJZn3UFUrR4ik8vqiW+mljaJNfHQJ95SepRwuSKPFmGZsD"
    "3s8p+use6qpEB2Xl/pI69krKpnNeNeUwjw2WhJ9gdHlOaPOQC/g6dgZn7DSHhyMrcBI/C6vbXqDf2y8mfy/PAD5J10Hjnq+YmPkM"
    "WbUdBTtnqcMZav/IGOIPOnenBEw9zwNFm9PQ8oXH4LueVvhYOxMmx0vgtXXR2C/mJnTYbgZnlSZAafNOPGuZIXYXn03BeS0g47AF"
    "+bFxCAh36WOjCxfoAK4tnlCeiR2WmgJ+Tizcoy4L9v3v3ToiHmRszHtS60Qlw/47E+6JFWVndtXiM/a7ofxwIWNySxtrfL8MRtz7"
    "EA7NJWc4JSGZqQDsoF8A70VT8IiRFvo9GfL/X5SDzaQydHy2DLi+0oTBGzeA2KhqMLuoCjU7vIRe15JQlMQfuD5qKZX8Io+RilMk"
    "T7wywUu4O/GWHinq3srTgN4cgHxBBtLxigLNGhowQlYd5wZno/RT1cwLqy94U0cLlh9KxT3j+aCGEaW+qDVjoet5vDn3LL4p0gZb"
    "e8zgRLqa0PBRMpIf66HNlDcgT3MneMvtDagKXwObndfCwfVPUekhI8yqjgGLLUXxsx2uxMze90xtdh58/fsgWhihyOuTeA2n3xvg"
    "ghQJqD3zAvwZLoI7/C1hCOPJrFa9DJWX5cMwnTysFKKF9WdfAdk7HJiar32oL+cMYf9liqm90YJDnmQj0WEl2DX2EszN04QqvEM4"
    "ZIk49OqZL/TzSiN1uEcEu0u64O0sK6gQvJgCUqpUDn81tLlgg89mbMT8x3VQG5cDQ+t9sEi8HLp8KoF3LWTwcesBdPXnImoqSgoP"
    "h6jjknM68N0pDjozYkTJ7T8I3SdeIWPjNLTipSVz9eokWv+uBI6f3ohFvITQ45waXNODwRHLzXj+dyvc/+gyKH142dr2gzhM4ksL"
    "tXmW2PJEAOuTdBMcV9PFaZMy2OLPJtx4dxjsePwAPpAKYFI67+CbdxpgafkYssofQYHmoQCdbGFuf7qPWncU4TlbUsHL3Ytxlg5D"
    "/Huxn8ke04fbOXJ4bsQ7ZBTDoq85JeLL7fowoP4EM1m8EVoHREGrxwZIvzcJXMrtJsIuLSEvOZuA7IX7yKxYAKOszpHyPSmQtesn"
    "LKu3RbZ68oje3Uw+f2qFd49QKPXCWfhZ9DBwBHGw3fIzGEl6DlYFH2QMk47QMcgPnZOdpMPXXESbJ1zoh9cN0SUXaSjmF4OObmSh"
    "8ZTtcK5jMBNYFkdqeu7CIjMVSVeWNG+qb4xUfZCJjoafRccLZiB3sY9AfPYVtPeCGp3dvB5PXVqNfhnNRR/fuCIDj3dM/u/nTNOR"
    "WYxRpTxO2OtK7n6FUcf3beDdtu0o65MnfBJsjFvb/qHMCCHoVVBG7dbJ0IRGTEDHAjiaWArv3zDEE+016KR2KSrmZ4PZ6izoezAS"
    "PZIIh+03MlHN5UaoeFmd2n9OAUuevY+QPsRdda/R8tvSeGV9E5wwUQdIpxxukDOGYvYnQUhVMtOge4bWaE5Ejx7lo/fKbxllXiOa"
    "tykZ5U0YQTGfYjQZtJUcCSyATZfamdlBb5h7LVfQ//AKPsuK8GJrOcD75SCa7JNFct/fgRO3foF3xiex1btZ9NqxIeTjIIG54S9R"
    "bEE9KgxYgTwG9FC8TQ5tn/kTZe5ZwexY1s+9dgqzRiJhA3Dcy82sjmDlvFbjFXas5XYHneG9PPuRdSZztFbq4OqGtNACbqS4JE8Q"
    "5cP19V7APjn8z4Jbuop7PKyCtePbHt5IZQY3MHY91+zzpYbQlFHuGs8alu5ZU56vjAtvtFCEXdGwm8t+p8UrVNnBUrpzkK2yB/Be"
    "BJazZl2MYhtwVCwCW8S5oqwwlm/DI3PipxVv+d0B1j7/VSyRxVl1L7Jmc8vPl1uIfk1kj36bx7t5VpbtGa3LW+e3nG0ZPsDq/qPF"
    "s7gdzYrBD1lS5TFc7uF9DYfN2bz3lsHc4KV2XOlxMdatGi+uiLau6VXJN9yeyyTrxlOFBnbuTdBUHIZ6VaUE1gvaUXmlHL5yJBVy"
    "pPtwh/w13DS5Gftxv5Fn59K0v/F3JHq7BpdW9dJFbWpwq10b8N33AcENwSjmPYMUKH24P/cifpy0AFvoSFPrhm/BonpHMFm3Dbf0"
    "zaQ2xcag4PvR8LOhnlCl4Rw+la9Evb48BuZbHibvRxjDi5tuodG8Qc4um7eoSqQY7V+VgVL21sK1i1LJ4hYdXOooD3IfxAIZFCGw"
    "5BcDqcgh1mpwG1/YfBFq3J5JL3idhFexrUgO7yWI1OeRY+FnmXdQAve2PIF7whNh7XExq+yUTtA9RxtmCA7DF2ExYFqjC40pfkIP"
    "l+QBhxOKOLatRHDu8CzYE8XDn3doCns3Z2FFnSHSN6wLHBOdhy2jm4Fg7Tn4atgXft2Vi27zcvDI/hmwacs8LG4WBm8aJmOTlpP4"
    "5+Fu+LY5C/Ltn8Ck+d74DPsW3NSsioeW68AlhxuxacZ2fP1oNXT+4AG2pj4hdto0gQFDBB7KPkRFjybA0+Pnyb1z6tF1V1M4FNON"
    "FtX7YWcPSVC+fBT8NI3H6eoVqH65HXuF2nJ859tGqJ+Ri+xm3MG/0i3piS4+9JFXJ63HnXBj112QPbsEftYAsOiOOui/FA8C5x8G"
    "dauOg5Me+SB3eIblgwA/3sTCfp4K+b3hqscxlnQ4YpvdKeaqN3jx9nNYPBOrerbBrHkWWry77DXxJY2S1RaW98vjuJWHzrFlXhfx"
    "AuYcYZ9/lsCLWlbG3vac1biAL9r4ZN4sy/I60cbLyjqsW7yExmMrX7Dldziyg8XUGl8mHLXU78xmVZ/vbjQYi2W5XlBmD08S3P0e"
    "G9k3GnIblHqu8SbnzeNxvz7nLZk4zzLK7eGdl3DkSTE/2N5vF1ruu23K616uyiULyritqWk8OmgTe9B4qiGmrZb3Wf5xg+b6G1yF"
    "ujs8O5VJrt42VXaa2CW2wvcyduS5OF6AxAJ2j6w/V76FYXElixqyiSs4I3wj2DnhgQQNA9C7qgTHladj03XdoEr/Kd7dOg5/H12M"
    "tAZH4GjgQipFXAlHbTsDmiLtUQ2dAILM3eDWoJlM2quvMFsDMbJy1pShbB5lVrYBZ2hp4t6uSnTO9yqe1nDFa6ytqamcXnAzmk0l"
    "F1TCs84Q3lmwCNmoaTLdBeo4QXMt8lutitfGb0QPw7vQ8SfVUPSoBU5RD0D585SplfVG6JTgA6E8fRd/1D8DXrUO8FS1JwF4uRmz"
    "naTx/LnrwMfYJHh0QQ7O9+2g5+BOHCw3F9upLcZ9B3TxnuocFHczGx1yamdO7C/HoVwHUvy5EhVeJwbdr9iiL88+ofaBI3BWdTjk"
    "8nLhj4M5VEVbtSB2Th1Z8n4Mz/xYiLc7+OFql1/Yt98O10nvgDeulMMjsx2wabM2Vj6yDVevPI83GmkK59ueRV/22yH3MgVhVr4K"
    "NWtkIwoqK8eCM69R8fNSXDg3FTkHLMd3PTYDvQ8G5BZrEfg8Qhm7VlyEod2bsHfxXODyf07iBUFY/iYN6q+WxfKloeTHNRPIo3ob"
    "FXd1A4yWK2R/W1ZD/i8ToLY2DX71H4W5UgZ41a2N+LiiOTl7uxU1bk6juDvOSD6cDfxWvyCv3goCe+eng2qbWxCa7kS6W9cCtCgW"
    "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"
    "vveA9n0="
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
