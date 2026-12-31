"""Self-contained stdlib + NumPy Hailo-10H Reasoning-Budget Predictor for Composer.

Speaks the 7-byte Unix-socket binary IPC protocol (``<BHI`` request / ``<BII``
response, ``CMD_INFER=1``) to ``hailo-hub`` on slot ``thinking_budget``
(``[1, 1, 1, 64] -> [1, 1, 1, 4]`` float32, ``a16_w16``) via
:class:`hccomposer.npu_router.HailoHubSocketClient`, with zero cross-lane
imports and bit-identical CPU FP32 fallback weights.

Predicts required reasoning effort (``minimal``, ``low``, ``medium``, ``high``)
in ``<1 ms`` and injects ``reasoning_effort`` and
``chat_template_kwargs.enable_thinking`` on an outgoing request copy when the
caller did not explicitly set either field.
"""

from __future__ import annotations

import base64
import math
import os
import re
import struct
import threading
import zlib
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

THINKING_BUDGET_SLOT = "thinking_budget"
THINKING_FEAT_DIM = 64
THINKING_HIDDEN_DIM = 32
THINKING_OUT_DIM = 4

EFFORT_LEVELS: tuple[str, ...] = ("minimal", "low", "medium", "high")
ENABLE_THINKING_EFFORTS: frozenset[str] = frozenset({"medium", "high"})

# ------------------------------------------------ Causal Lexical Patterns --

_WORD_RE = re.compile(r"[A-Za-z0-9_']+")
_CLAUSE_RE = re.compile(
    r"[,;:]|\b(?:and|but|while|unless|if|when|because|given|assuming|whereas|although|provided|subject to)\b",
    re.IGNORECASE,
)
_SENTENCE_RE = re.compile(r"[.!?]+(?:\s|$)")
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")
_IDENT_RE = re.compile(r"\b(?:[a-z]+_[a-z0-9_]+|[a-z]+[A-Z][A-Za-z0-9]*)\b")
_CODE_PUNCT_RE = re.compile(r"[{}\[\]();<>]|->|=>|::|==|!=|//|/\*|\*/|```")
_MATH_OP_RE = re.compile(r"[+\-*/=^<>]")
_BULLET_LINE_RE = re.compile(r"(?m)^[ \t]*(?:[-*•]|\d+[.)])[ \t]+")
_NUMBERED_STEP_RE = re.compile(
    r"(?m)^[ \t]*\d+[.)][ \t]+|\b(?:step[ \t]+\d+|first|second|third|finally)\b",
    re.IGNORECASE,
)
_INDENTED_CODE_RE = re.compile(r"(?m)^(?: {4}|\t)\S")
_QUOTED_TEXT_RE = re.compile(r'"[^"\n]{8,}"|\'[^\'\n]{8,}\'|«[^»]{8,}»')

_FACTOID_START_RE = re.compile(
    r"^\s*(?:what\s+(?:is|are|was|were|year|color|currency|language|does)|"
    r"who\s+(?:is|was|wrote|invented|discovered|painted)|"
    r"where\s+(?:is|are|was)|when\s+(?:did|was|is)|which\s+(?:country|city|planet|element|river)|"
    r"how\s+(?:many|much|tall|far|old|long)|is\s+\d+\s+a\s+prime|"
    r"name\s+the|capital\s+of|convert\s+\d|translate\s+|define\s+|spell\s+)",
    re.IGNORECASE,
)
_UNIT_CONV_RE = re.compile(
    r"\b\d+(?:\.\d+)?[ \t\u00a0]*(?:°[ \t\u00a0]*[cf]|[cf]|celsius|fahrenheit|kelvin|km|kilometers?|miles?|mi|"
    r"meters?|m|cm|mm|feet|ft|inches?|in|kg|kilograms?|pounds?|lbs?|oz|grams?|g|"
    r"liters?|gallons?|gb|mb|kb|tb|bytes?|hours?|minutes?|seconds?|usd|eur|gbp|jpy)\b",
    re.IGNORECASE,
)
_SIMPLE_ARITH_RE = re.compile(
    r"^(?:what[ \t\u00a0]+is[ \t\u00a0]+|calculate[ \t\u00a0]+|compute[ \t\u00a0]+)?\d+(?:\.\d+)?[ \t\u00a0]*"
    r"(?:[+\-*/x\xd7\xf7]|plus|minus|times|divided[ \t\u00a0]+by)[ \t\u00a0]*"
    r"\d+(?:\.\d+)?(?:[ \t\u00a0]*[+\-*/x\xd7\xf7][ \t\u00a0]*\d+(?:\.\d+)?)?[ \t\u00a0]*\??$",
    re.IGNORECASE,
)
_GREETING_RE = re.compile(
    r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|ok|okay|got\s+it|bye|goodbye)[!.\s]*$",
    re.IGNORECASE,
)
_EXPLICIT_SHORT_RE = re.compile(
    r"\b(?:one\s+word|one\s+sentence|single\s+sentence|just\s+the\s+answer|yes\s+or\s+no|"
    r"true\s+or\s+false|briefly|short\s+answer|in\s+\d+\s+(?:words?|sentences?)|tl;?dr)\b",
    re.IGNORECASE,
)

_MINIMAL_KW_RE = re.compile(
    r"\b(?:capital\s+of|what\s+is|who\s+is|who\s+wrote|where\s+is|when\s+did|when\s+was|"
    r"how\s+many|how\s+much|convert|celsius|fahrenheit|kilometers?|miles?|pounds?|kilograms?|"
    r"translate|synonym|antonym|acronym|stands?\s+for|define|definition|spell|spelling|"
    r"yes\s+or\s+no|true\s+or\s+false|one\s+word|just\s+the\s+answer|what\s+year|"
    r"currency\s+of|population\s+of|chemical\s+symbol|boiling\s+point|time\s+zone)\b",
    re.IGNORECASE,
)
_LOW_KW_RE = re.compile(
    r"\b(?:summarize|summary|rewrite|rephrase|paraphrase|polish|proofread|tone|polite|"
    r"concise|brief|bullet\s+points?|outline|draft\s+an?\s+(?:email|note|message|reply)|"
    r"explain\s+simply|in\s+simple\s+terms|plain\s+language|for\s+a\s+beginner|"
    r"list\s+(?:three|four|five|\d+)|give\s+me\s+(?:examples?|ideas?)|ideas?\s+for|"
    r"compare\s+briefly|overview|key\s+takeaways?|pros\s+and\s+cons|recipe|dinner|itinerary)\b",
    re.IGNORECASE,
)
_CODE_KW_RE = re.compile(
    r"\b(?:def|class|function|const|let|var|struct|enum|impl|fn|trait|pub|async|await|"
    r"import|return|python|rust|typescript|javascript|golang|c\+\+|cpp|bash|shell|regex|"
    r"parser|cli|unit\s+tests?|pytest|unittest|refactor|implement|write\s+a\s+(?:function|script|class|module|helper)|"
    r"json|yaml|docker|kubernetes|dockerfile|middleware|schema|generator|iterator|serializer|"
    r"decorator|handler|endpoint|sdk|client|server|binary\s+search|linked\s+list|lru\s+cache|rate\s+limiter)\b",
    re.IGNORECASE,
)
_DEBUG_KW_RE = re.compile(
    r"\b(?:traceback|exception|error:|segfault|segmentation\s+fault|panic|stack\s*trace|"
    r"nullpointer|typeerror|valueerror|keyerror|attributeerror|indexerror|assertionerror|"
    r"syntaxerror|runtimeerror|bug|debug|fix\s+this|why\s+does\s+this\s+fail|failing\s+test|"
    r"regression\s+test|core\s+dump|oom|memory\s+leak|off-by-one|infinite\s+loop|crash(?:es|ing)?)\b",
    re.IGNORECASE,
)
_SQL_KW_RE = re.compile(
    r"\b(?:select|inner\s+join|left\s+join|join|group\s+by|order\s+by|having|index|"
    r"postgres(?:ql)?|sqlite|mysql|sql|query|migration|foreign\s+key|primary\s+key|"
    r"window\s+function|cte|with\s+recursive|transaction|normalize|upsert|partition\s+by)\b",
    re.IGNORECASE,
)
_API_DESIGN_KW_RE = re.compile(
    r"\b(?:design\s+an?\s+api|rest\s+api|graphql|rate\s+limit(?:er|ing)?|pagination|"
    r"idempoten(?:t|cy)|retry\s+backoff|exponential\s+backoff|cache\s+invalidation|"
    r"oauth2?|jwt|webhook|message\s+queue|worker\s+pool|schema\s+validation|openapi|grpc)\b",
    re.IGNORECASE,
)
_CONSTRAINT_KW_RE = re.compile(
    r"\b(?:must|cannot|without|at\s+most|at\s+least|o\([n1logk\s*+]+\)|in-place|"
    r"constant\s+space|thread-safe|zero-copy|deterministic|strictly|edge\s+cases?|"
    r"handle\s+both|ensure\s+that|preserve|backward[- ]compatible|bounded\s+memory)\b",
    re.IGNORECASE,
)
_PROOF_KW_RE = re.compile(
    r"\b(?:prove|proof|disprove|theorem|lemma|corollary|induction|strong\s+induction|"
    r"contradiction|bijection|necessary\s+and\s+sufficient|iff|q\.?e\.?d\.?|formal(?:ly)?|"
    r"rigorous(?:ly)?|axiom|invariant|decidable|undecidable|np-complete|np-hard|"
    r"polynomial[- ]time\s+reduction|reduction|lower\s+bound|upper\s+bound|tight\s+bound|"
    r"asymptotic(?:ally)?|pigeonhole|diagonalization|halting\s+problem|completeness|soundness)\b",
    re.IGNORECASE,
)
_ADV_MATH_KW_RE = re.compile(
    r"\b(?:integral|derivative|differential\s+equation|eigenvalue|eigenvector|matrix|"
    r"determinant|singular\s+value|svd|convex(?:ity)?|lipschitz|gradient|hessian|lagrangian|"
    r"bayesian|markov|martingale|stochastic|fourier|laplace|modular\s+arithmetic|"
    r"combinatorics|recurrence|generating\s+function|expectation|variance|distribution|"
    r"polynomial|converge(?:s|nce)?|divergence|topology|manifold|group\s+theory|galois|"
    r"cauchy|taylor\s+series|diophantine|number\s+theory|real\s+analysis|measure\s+theory)\b",
    re.IGNORECASE,
)
_MATH_SYM_RE = re.compile(
    r"[∑∫∀∃∈≤≥≠→⇒⇔λαβγθσπ∞]|\\(?:frac|sum|int|forall|exists|in|leq|geq|neq|to|alpha|beta|lambda|sigma)|"
    r"\b[a-z]\([a-z0-9,+\- ]+\)|[a-z]\^\d|P\([A-Z]\|[A-Z]\)",
)
_DIST_RACE_KW_RE = re.compile(
    r"\b(?:consensus|raft|paxos|byzantine|pbft|linearizab(?:le|ility)|serializab(?:le|ility)|"
    r"liveness|safety\s+invariant|split-brain|network\s+partition|vector\s+clock|lamport|"
    r"crdt|two-phase\s+commit|2pc|deadlock|livelock|race\s+condition|data\s+race|"
    r"memory\s+ordering|acquire-release|seq_cst|lock-free|wait-free|aba\s+problem|"
    r"compare-and-swap|cas\s+loop|futex|fencing\s+token|jepsen|quorum|happens-before|"
    r"epoch\s+reclamation|hazard\s+pointer|stale\s+leader)\b",
    re.IGNORECASE,
)
_COMPILER_PERF_KW_RE = re.compile(
    r"\b(?:compiler|ssa\s+form|register\s+allocation|instruction\s+scheduling|simd|"
    r"vectoriz(?:e|ation)|warp\s+occupancy|occupancy|bank\s+conflicts?|memory\s+coalescing|"
    r"cache\s+line|false\s+sharing|branch\s+misprediction|roofline|tensor\s+core|"
    r"quantization\s+error|kernel\s+fusion|mlir|llvm|ir\s+pass|alias\s+analysis|"
    r"escape\s+analysis|jit\s+compiler|garbage\s+collector|slab\s+allocator|page\s+table|"
    r"tlb\s+shootdown|speculative\s+execution|pipeline\s+stall|cuda\s+kernel|ptx|sass)\b",
    re.IGNORECASE,
)
_DEEP_ARCH_KW_RE = re.compile(
    r"\b(?:trade-?offs?|root\s+cause|first\s+principles|failure\s+modes?|cascading\s+failure|"
    r"backpressure|tail\s+latency|multi-region|active-active|cap\s+theorem|consistency\s+model|"
    r"replication\s+lag|sharding|rebalancing|zero-downtime|distributed\s+architecture|"
    r"system\s+design|capacity\s+planning|blast\s+radius|fault\s+isolation|consensus\s+protocol)\b",
    re.IGNORECASE,
)
_MULTI_STEP_KW_RE = re.compile(
    r"\b(?:step\s+by\s+step|step-by-step|derive|derivation|verify|counterexample|"
    r"analyze|diagnose|deduce|reason\s+through|show\s+all\s+steps|explain\s+why|"
    r"what\s+happens\s+if|how\s+would\s+you\s+prove|find\s+all|optimize|minimize|maximize)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ThinkingBudgetWeights:
    """FP32 Conv1x1 weights for the 64 -> 32 -> 4 reasoning-budget predictor MLP."""

    w1: np.ndarray  # (32, 64, 1, 1)
    b1: np.ndarray  # (32,)
    w2: np.ndarray  # (4, 32, 1, 1)
    b2: np.ndarray  # (4,)


@dataclass(frozen=True)
class ThinkingBudgetDecision:
    """Predicted reasoning effort and telemetry for one request."""

    effort: str
    enable_thinking: bool
    logits: tuple[float, ...]
    confidence: float
    source: str
    infer_us: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "effort": self.effort,
            "enable_thinking": self.enable_thinking,
            "confidence": round(float(self.confidence), 5),
            "source": self.source,
            "infer_us": int(self.infer_us),
        }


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


def extract_thinking_prompt_fields(body: Mapping[str, Any]) -> tuple[str, str, int, int | None]:
    """Extract ``(prompt, system_prompt, message_count, max_tokens)`` from an OpenAI payload."""
    max_tokens: int | None = None
    for key in ("max_completion_tokens", "max_tokens"):
        raw_mt = body.get(key)
        if isinstance(raw_mt, int) and not isinstance(raw_mt, bool) and raw_mt >= 0:
            max_tokens = raw_mt
            break

    messages = body.get("messages")
    if isinstance(messages, list):
        sys_parts: list[str] = []
        user_parts: list[str] = []
        other_parts: list[str] = []
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            txt = _extract_content_text(msg.get("content")).strip()
            if not txt:
                continue
            role = str(msg.get("role") or "").strip().lower()
            if role in ("system", "developer"):
                sys_parts.append(txt)
            elif role == "user":
                user_parts.append(txt)
            else:
                other_parts.append(txt)
        prompt = "\n".join(user_parts) if user_parts else "\n".join(other_parts)
        return prompt, "\n".join(sys_parts), max(1, len(messages)), max_tokens

    raw_prompt = body.get("prompt")
    if isinstance(raw_prompt, str):
        return raw_prompt, "", 1, max_tokens
    if isinstance(raw_prompt, list):
        parts = [p for p in raw_prompt if isinstance(p, str) and p.strip()]
        return "\n".join(parts), "", 1, max_tokens
    return "", "", 1, max_tokens


def featurize_thinking_prompt(
    prompt: str,
    *,
    system_prompt: str = "",
    message_count: int = 1,
    max_tokens: int | None = None,
) -> np.ndarray:
    """Build strictly causal ``(64,)`` float32 feature vector aligned with ``thinking_budget.hef``."""
    text = prompt if isinstance(prompt, str) else str(prompt or "")
    sys_text = system_prompt if isinstance(system_prompt, str) else str(system_prompt or "")
    msg_n = min(max(1, int(message_count)), 1_000_000)
    mt = (
        min(int(max_tokens), 1_000_000_000)
        if (max_tokens is not None and not isinstance(max_tokens, bool) and int(max_tokens) >= 0)
        else None
    )

    char_len = len(text)
    words = _WORD_RE.findall(text)
    word_count = len(words)
    line_count = text.count("\n") + (1 if text else 0)
    sentence_count = max(1 if text.strip() else 0, len(_SENTENCE_RE.findall(text)))
    clause_count = len(_CLAUSE_RE.findall(text))
    paragraph_count = max(1 if text.strip() else 0, len([p for p in text.split("\n\n") if p.strip()]))
    avg_word_len = (sum(len(w) for w in words) / float(word_count)) if word_count > 0 else 0.0
    unique_ratio = (len({w.lower() for w in words}) / float(word_count)) if word_count > 0 else 0.0

    question_marks = text.count("?")
    code_fences = text.count("```") // 2
    minimal_hits = len(_MINIMAL_KW_RE.findall(text))
    low_hits = len(_LOW_KW_RE.findall(text))
    unit_conv = 1.0 if (_UNIT_CONV_RE.search(text) is not None and word_count <= 28) else 0.0
    simple_arith = 1.0 if _SIMPLE_ARITH_RE.match(text.strip()) is not None else 0.0
    greeting = 1.0 if _GREETING_RE.match(text) is not None else 0.0
    bullet_lines = len(_BULLET_LINE_RE.findall(text))
    explicit_short = 1.0 if _EXPLICIT_SHORT_RE.search(text) is not None else 0.0
    has_quoted = 1.0 if _QUOTED_TEXT_RE.search(text) is not None else 0.0

    code_hits = len(_CODE_KW_RE.findall(text))
    debug_hits = len(_DEBUG_KW_RE.findall(text))
    sql_hits = len(_SQL_KW_RE.findall(text))
    code_punct = len(_CODE_PUNCT_RE.findall(text))
    ident_hits = len(_IDENT_RE.findall(text))
    has_indented = 1.0 if _INDENTED_CODE_RE.search(text) is not None else 0.0
    api_hits = len(_API_DESIGN_KW_RE.findall(text))
    constraint_hits = len(_CONSTRAINT_KW_RE.findall(text))
    step_markers = len(_NUMBERED_STEP_RE.findall(text))

    proof_hits = len(_PROOF_KW_RE.findall(text))
    adv_math_hits = len(_ADV_MATH_KW_RE.findall(text))
    math_sym_hits = len(_MATH_SYM_RE.findall(text))
    dist_race_hits = len(_DIST_RACE_KW_RE.findall(text))
    compiler_hits = len(_COMPILER_PERF_KW_RE.findall(text))
    deep_arch_hits = len(_DEEP_ARCH_KW_RE.findall(text))
    multi_step_hits = len(_MULTI_STEP_KW_RE.findall(text))

    digit_chars = sum(1 for ch in text if ch.isdigit())
    math_ops = len(_MATH_OP_RE.findall(text))
    acronyms = len(_ACRONYM_RE.findall(text))

    word_scale = min(2.0, math.log1p(word_count) / 6.0)
    clause_norm = min(1.0, clause_count / 16.0)
    minimal_score = min(1.0, minimal_hits / 2.0)
    low_score = min(1.0, low_hits / 2.0)
    code_fence_score = min(1.0, code_fences / 2.0)
    code_score = min(1.0, code_hits / 4.0)
    debug_score = min(1.0, debug_hits / 3.0)
    sql_score = min(1.0, sql_hits / 3.0)
    code_punct_density = min(1.0, code_punct / max(1.0, word_count * 0.6))
    api_score = min(1.0, api_hits / 3.0)
    constraint_score = min(1.0, constraint_hits / 3.0)

    proof_score = min(1.0, proof_hits / 3.0)
    adv_math_score = min(1.0, adv_math_hits / 3.0)
    math_sym_score = min(1.0, math_sym_hits / 4.0)
    dist_race_score = min(1.0, dist_race_hits / 3.0)
    compiler_score = min(1.0, compiler_hits / 3.0)
    deep_arch_score = min(1.0, deep_arch_hits / 3.0)
    multi_step_score = min(1.0, multi_step_hits / 3.0)

    high_signal = min(
        2.0,
        1.15 * proof_score
        + 1.10 * adv_math_score
        + 1.15 * dist_race_score
        + 1.15 * compiler_score
        + 0.85 * deep_arch_score
        + 0.65 * multi_step_score
        + 0.55 * math_sym_score,
    )
    med_signal = min(
        2.0,
        0.95 * code_fence_score
        + 1.00 * code_score
        + 1.05 * debug_score
        + 1.00 * sql_score
        + 0.95 * api_score
        + 0.55 * constraint_score
        + 0.45 * code_punct_density
        + 0.35 * has_indented,
    )
    low_signal = min(
        2.0,
        1.15 * low_score
        + 0.40 * min(1.0, bullet_lines / 8.0)
        + 0.30 * has_quoted,
    )
    short_factoid = (
        1.0
        if (
            word_count <= 18
            and _FACTOID_START_RE.match(text) is not None
            and high_signal < 0.30
            and med_signal < 0.35
            and low_signal < 0.35
        )
        else 0.0
    )
    min_signal = min(
        2.0,
        0.95 * minimal_score
        + 0.95 * unit_conv
        + 1.15 * simple_arith
        + 1.15 * greeting
        + 0.95 * short_factoid
        + 0.55 * explicit_short,
    )

    feat = np.zeros(THINKING_FEAT_DIM, dtype=np.float32)

    # [0..7]: Length and syntactic structure.
    feat[0] = min(2.0, math.log1p(char_len) / 8.0)
    feat[1] = word_scale
    feat[2] = min(1.0, line_count / 32.0)
    feat[3] = min(1.0, sentence_count / 12.0)
    feat[4] = clause_norm
    feat[5] = min(1.0, paragraph_count / 6.0)
    feat[6] = min(1.0, avg_word_len / 10.0)
    feat[7] = min(1.0, unique_ratio)

    # [8..15]: Question and conversational buckets.
    feat[8] = min(1.0, question_marks / 3.0)
    feat[9] = short_factoid
    feat[10] = 1.0 if word_count <= 12 else 0.0
    feat[11] = 1.0 if 12 < word_count <= 35 else 0.0
    feat[12] = 1.0 if 35 < word_count <= 100 else 0.0
    feat[13] = 1.0 if word_count > 100 else 0.0
    feat[14] = min(1.0, math.log1p(max(0, msg_n - 1)) / 3.0)
    feat[15] = min(1.0, math.log1p(len(sys_text)) / 7.0)

    # [16..23]: Minimal and low intent markers.
    feat[16] = minimal_score
    feat[17] = low_score
    feat[18] = unit_conv
    feat[19] = simple_arith
    feat[20] = greeting
    feat[21] = min(1.0, bullet_lines / 8.0)
    feat[22] = explicit_short
    feat[23] = has_quoted

    # [24..33]: Medium (code, debugging, SQL, API, constraints).
    feat[24] = code_fence_score
    feat[25] = code_score
    feat[26] = debug_score
    feat[27] = sql_score
    feat[28] = code_punct_density
    feat[29] = min(1.0, ident_hits / 6.0)
    feat[30] = has_indented
    feat[31] = api_score
    feat[32] = constraint_score
    feat[33] = min(1.0, step_markers / 4.0)

    # [34..45]: High (proofs, advanced math, races, compiler/GPU perf, architecture).
    feat[34] = proof_score
    feat[35] = adv_math_score
    feat[36] = math_sym_score
    feat[37] = dist_race_score
    feat[38] = compiler_score
    feat[39] = deep_arch_score
    feat[40] = multi_step_score
    feat[41] = min(1.0, (digit_chars / max(1, char_len)) * 8.0)
    feat[42] = min(1.0, (math_ops / max(1, char_len)) * 12.0)
    feat[43] = min(1.0, acronyms / 6.0)
    feat[44] = min(1.0, math.log1p(mt or 0) / 10.0)
    feat[45] = 1.0 if (mt is not None and mt <= 64) else 0.0

    # [46..63]: Causal composite signals, contrasts, and bias anchor.
    feat[46] = high_signal
    feat[47] = med_signal
    feat[48] = low_signal
    feat[49] = min_signal
    feat[50] = max(-2.0, min(2.0, high_signal - min_signal))
    feat[51] = max(-2.0, min(2.0, med_signal - min_signal))
    feat[52] = max(-2.0, min(2.0, high_signal - med_signal))
    feat[53] = max(-2.0, min(2.0, low_signal - min_signal))
    feat[54] = 1.0 if high_signal >= 0.65 else 0.0
    feat[55] = 1.0 if (med_signal >= 0.55 and high_signal < 0.65) else 0.0
    feat[56] = 1.0 if (low_signal >= 0.45 and med_signal < 0.55 and high_signal < 0.65) else 0.0
    feat[57] = 1.0 if (min_signal >= 0.45 and low_signal < 0.45 and med_signal < 0.55 and high_signal < 0.65) else 0.0
    feat[58] = min(2.0, (high_signal + med_signal) * (1.0 + 0.4 * constraint_score))
    feat[59] = min(2.0, word_scale * (0.4 + high_signal + 0.5 * med_signal))
    feat[60] = min(2.0, clause_norm * (high_signal + med_signal))
    feat[61] = 1.0 if (word_count <= 20 and high_signal < 0.30 and med_signal < 0.35 and low_signal < 0.35) else 0.0
    feat[62] = 1.0 if (code_fences > 0 and (high_signal >= 0.45 or debug_score >= 0.65)) else 0.0
    feat[63] = 1.0
    return feat


def thinking_budget_mlp_forward(x: np.ndarray, weights: ThinkingBudgetWeights) -> np.ndarray:
    """Pure NumPy FP32 reference for the 64 -> 32 -> 4 Conv1x1 MLP."""
    arr = np.asarray(x, dtype=np.float32)
    w1 = weights.w1[:, :, 0, 0]
    w2 = weights.w2[:, :, 0, 0]
    if arr.ndim == 1 and arr.shape == (THINKING_FEAT_DIM,):
        h = np.maximum(w1 @ arr + weights.b1, 0.0)
        return (w2 @ h + weights.b2).astype(np.float32)
    if arr.ndim == 2 and arr.shape[1] == THINKING_FEAT_DIM:
        h = np.maximum(arr @ w1.T + weights.b1, 0.0)
        return (h @ w2.T + weights.b2).astype(np.float32)
    raise ValueError(f"expected shape ({THINKING_FEAT_DIM},) or (N, {THINKING_FEAT_DIM}), got {arr.shape}")


def effort_from_logits(logits: Sequence[float] | np.ndarray) -> tuple[str, float]:
    """Return ``(effort_level, softmax_confidence)`` from 4 class logits."""
    arr = np.asarray(logits, dtype=np.float32).reshape(-1)
    if arr.shape != (THINKING_OUT_DIM,) or not np.isfinite(arr).all():
        raise ValueError(f"logits must be finite length-{THINKING_OUT_DIM} vector, got shape={arr.shape}")
    idx = int(np.argmax(arr))
    shifted = arr - float(np.max(arr))
    probs = np.exp(shifted)
    probs = probs / float(np.sum(probs))
    return EFFORT_LEVELS[idx], float(probs[idx])


# ------------------------------------------------- Frozen FP32 MLP Weights --

_FROZEN_WEIGHTS_B64 = (
    "eNoll4c/lt//x5FKZDeUMhKpJBHu+zrnXLdCaJCGjAbR/KRQUlFWKbJaViSySsu+7+ucc4VQGZWGipaUJko0pPz69jv/wfPxep/n"
    "+/06NMaWK91fbil7Ulk4JWMpLpWDyORQBnC/mcb0D7eDsc4jgeUwfeGK0dZUFO+FGr6mSqT+PuNNw5G1yTBWeqkHcm5ope713Uzd"
    "jzMVDoyi0K15Npi7z5e2qZzD110m47YxMuy20BJ4Q2UjdKo+J1QcbgQ3aC9l3JVioEKjHAp1VMO3yvfRdOcKbNqYCl7rs9xXpeP4"
    "P+2RhASvIv2hhmixiz/8T+0GbNd+hF6vMIUDiTep7E8Hdsc5KX7bpVIYH9JD86dYsOI7KfzsMyp8vNoRqn5WixUun87fiP8NJ11p"
    "Ra7DdbGD/AnYpTqO+sR1C6KGesETOXW60nEK/fPrlrjA3Bze1e0hFtG3hLL5KWR0vyG0y+fA3sNCqPhrFLtDT5Z//rz3H/9GTx/6"
    "/lUpKf+4FclHLkArfXdx52dtEchXNzDXNlhwVyUOaH3AbFCo0C1c4+BHbWdX4w1b4/D7sVTS2hDO9SxYWCH8kI7HiX9hn+FY+Nbo"
    "FJmvUYnPL7jLDbvZhG1T1PHtoMnYNBbj9aNM0KyrhfCjbRh5NXkePTWzFiq5zaQWXBaVc9uKWBMxymiQ4/e/mskzB1SRd6IKlfVS"
    "o/4RmrQmpwRdjM9CF1q+UvEfTypLvMl8zWxk8s21zGzTafBz0wXYoXMBLts2V/ipegC0lmhTw7X3OMGIAdCzfRMelizAYyoMcWf1"
    "a1jVlENuz38n/B//O3tpWrCvnmb0nqGLTvShj4YZlomKqaWjO0Zy153m4o1nNqHKmxfA6JSXjLJPJ/XYGk2AWIPsvXxOcvayFNko"
    "c6Di/iJbMuHBLXLllRQYcByOKhwJZ301DodmFkn23+1gyI9WcF1nEjTeEEr9C8WkxiaYlF8V073gNBnHO6KdBQb8ikXK7FY3Szpd"
    "iqKVx79R971rWUcVAavc3gMfvv5K59gxbKHPenqy4TP9YzsHz74VRUw/rkXOY1ItkrEsXHg8iXm72hXr3Y5ifinrEak1OuTWIz0c"
    "MLQcnjEUQtythe1H7hBHnhpJtPQtoP3sF8z/+HNbpNGQTA2tUKgHJYIUcrY5odx1ZraFmriv4rr7K8m90lD883aFRO2JNxAOqNLh"
    "KzYQnTuPsEqaEOSZKZDea2XiLRtcyfbec0TesJ3x2NGF9B48g3J7JcyXdDsYErkResogmPniI8yq9oKrnz4Ge6ITyDAZTeoramcE"
    "9p7s+3lZ1Hd4Prl/JAEkdPiw7ocvUz+ZU+yht61k1HBtVim3gb5o7SIft8WBpL/zG7yhGKn66UPjjen0+Kbz5TP8NcGITzo0vd2M"
    "nnxzT3jTcRxztuszTJEvAFqj7Mm8lX/gzuzPYEKqEF6u2YsWzbGhThve/5t/dRMOdJ5sRW4Zo9lWxVba+HM/M75lkkArrJ1ZWYTA"
    "kL8qPcaE4uXxJZzJyyb0ITka1vnNgb2t25jCV2MgSJ3ETBmG4D7uObT9JYNXFwrplV5nSa3VOeA+TQlf/6qOfbcpE68fiIQmP0fP"
    "3puj8b7yMLXjHEp9pI9s3ZNpTPEkVmHEH2ph9wfd5ez5MNfhqOCSL1/D7+XDwhZTh0uDqLZLm5/jJcWuEBchj6k5ZH7wRrg3NohY"
    "eV4QBCV6wG1u65De1+3Iy36mJC33MJy2bAadk76E8W+IgPc8P2GjCafwO+/3eGboYbz47k248pXkH3/bJTt6sfUU/f1oEp840ooV"
    "GDuVzz1uaVG+5Tq34fFu3OuQgkSXBoGX/XDJ/UNS/LsD1mTf2x6c4K6HFzFX8PQBXUv/7Bb8RpJCQk48ZX5N7iZbw/OJIO89di9v"
    "xfO/vcD6jnbAJcoVo6myvFK7A7X9uh9bylRRN24Gtak/Qn2f6PF6I71Yje1v6Zn22aghwokejKtDU38XsF8u+1OJA0cnxySy/WeG"
    "6Lc3vvyEiDk0JvQZeaHchQz27S6vA5fh2IwwemLFKWoQvJgJ2DsRuvhlkHfdO8G+PzlEsdAUvZtoCGMX5EHZznlsw8BM/kfa+H/8"
    "ceoCGlM6DFy+rcsWyUaR17HRXHVQmeC5FwLyvT7M3ifSyCZtEqP9Ppp5vTWdmE2egltXVnFrUvyZ0odxzJzdcRXFLh54yMKAKwmf"
    "Kbl5PYnRN8wCd0SXmLhwN/zM+gMzy88PG+1ZhOe9kWI7W9YjxbJ8MqRyklQP90Tmm/5wy5s/EVPVBPJ1mhWrdMOB937izgc21sHX"
    "Gs781IPzcdC9HuzvJkP61s5hrTU6yQMXLfphQziW2zQfVe+7Xi5+UwKzB4xJB+9J7JgLQm/RQrCouJg4ZSLunEAJ5+rIwsF9ScwX"
    "qcNg4KQvOprsTj8ur/nnP7u+NBJs5UWbni6EhrtUkGO5I9dgf1y8pkCR+Va7hfu2pwt+nPaTuRl7i2nqW01TN44jpd+v4IyAscxH"
    "nXgc0mtnaeAsQ7q17Um8UzhzKEIWLda/AOonpnH3m/WYC8PdwX+b1gH7zi5wWskcNvW2gSs3tpBKM5Z27vkAXK94ot/eF+iv2pnI"
    "4f4gLP5YAvucuulWNRU24/UIuGvteNQ1EEmTOwPQ8oc34TTwmahHTASPrAmepZcB89UiLQLunQcXBgGK2GGPtEdKCVm/H5J6mZnk"
    "9bJjnLR3PlSKMSAru0txmVEb9tmUQpcVZ6Nb9dr//Ff41Qq+at9Ov356QbdIjqKxUWGWL72/lMUK27l9mz5xV2J3wKj/GJDnpMtE"
    "BTrTtZ1q5NICDt/L5SQbrlzF28blSLIhh0WLAsnCjFxmx9VB6KFkx9Tc18QjQQhYOFsRvO5vAwW1xtBFuZTmnFWn58k8oZ/fJPpg"
    "uzw9MbQR/XxwhipHZaOzu+/RC+pT2CPlVdA9czTrst6S9fo2ES2ZEUOtj/Lo/uoWKvutmbh7SCPdn4l4sZUNx6nMEfspFYK80n3o"
    "v9po5OllI6iZmwyoTT/UoaXg1lsOPtGxZs5GOOG8wlrMbf1Co/SU2c+vo+f+j9+m8RI0fiNB58dX0S47Nyh4MxZsNl5qPgZ94uSW"
    "ThPK3S0gR6ZdFubLL8GqnUGoXhwMY8dOhCcGbnBFzW/BqZGI8Z8QAKXjr8BWJoMz1cmjyibniNe6P8LE6Zb4jdS4v5s6B9uN9CKy"
    "0wvpCC91erloAH6q3Y0Kno2kiulK/KKyt+hQrReM6X9Ep3n8Ih9urGODncL56b1S7P7ge7T/13107Xo1cLv7kD6gNSTLbQWJnxIG"
    "9rdxcLXmeUGnQhk87BqDeo2S0KyBfoFLRB9Ipk0wUqMJrJjdDMM6s8Hz3uW4buJdHDHhDT09S5l1uNJh8T9+uVd+8MqeC6hgzDOa"
    "kq2MqkoUQb19UHlJaRI3esoRSVXXNLL9WTbzuM0B69cL0ZcGb2gROxI29rRxZssegaefZjKHu33gYj4NRow6xP3QvkhnDS8hOZfk"
    "BbaTTfGhK3okEafhTdnuJLyqmn6crkdXdn2Fq+ESVFSpSk9Lj+WD111Dx0/rotdTO+mKaV/JgdxlrNTLXXy9nC5rtO8FLdXl0bvb"
    "OggUd9BT+5xo74yjZEtuLcOHGCIYdlbgHvsVTmt8AjXjuuHRQWnJLaNoUDPuCBl7eTMXGDUS7jiiQxK0l+Fkp2zccbqCbEltgrcM"
    "GwT/43+Uspi8M55FdzzJpHOLTyOrqCMWidZ+5vpHfLkn655xM4va4PEXC0Clgb9QN8KHGkV041y9VKy5bwUXrrgRD39RIH7vchRX"
    "Prcm1038mLNn1YEMV4pPrGfwakVnbpNyOndi7kIAxbrg2LhIWjj1Ljn8UBr/2TGTZm6sIH1DT8VRAxnUfqgUbbx68K/Xw9GoZYGk"
    "8k82qkuZyK4+dBj36LhRl4UdyFgmln4R51L5kGxcs2QKWTRSDjl5zq/wixAAxSn9xKJ8BNV8oCFsS77J0VwWhm2UMMtDDUiVpgtU"
    "648Fa4d/BaWLzBGBpvStY9g//9t+G2R2vTFCqnsuos7EMBoRe0po8arSco/VccbJu4750xFN7rY+4rJs/SXnDgJ059Rj4HIjBsTo"
    "GDD5I3zBvp4VQtUr+0FtoAB6j97CdacYkn17HYC66QSg9N6Xq5olFtgLQ7HX9xO49nwM0hz/Eh75IhKu7BuNYufdhXEZ4UTv+SHk"
    "3n2SzjY4i5b4XaOqyrOJ/prz9NLCCfzv7YokRnkh0tIV08IJWcjc2hXVeg7gklOtIE4riNQer7TcpToglJHWQD+6xiFR/xXm3dp0"
    "kvLfeWSyuhkUHx+BrjT2wgI2hBGkl5ZHdrL8U0Nn9g536Z//Y0J+oy/DZNjwrtHg4EoDXmXFXGBtYFXu/XJhedDdQPA5/RaV1ZYj"
    "t/Z/5ya/s2O7TtXBe5rRcK9HEbPh8ljo52jDXLgeDzdfHo8gq4KzJA9Aa/82+Ll/BJzqYASntxwEoo0Qr9NKBPNkvZHVnQuwoMIc"
    "NYXOZJ1nYG5L01gUnZnA7m+czxsPzactJRLkk5nH/pIO5pc9V+DP9WihT86m7IwDJ3gHKYCr/HPZ5Teq0SIdfRS53YKvv/1E8MD5"
    "NIzRvEMy9rwiAe5vBA9qOjmNhG1wu8JN5lraaLJLDsDq9l1ArfEGYK2GYGHID+LJH/+Xf2d+IWg5aoN8o9NQRU8ETZjUJoxq3GMZ"
    "fzmQ6Xxfz4h+5JPZzipYO/iFRM13OdKK+w2ueOUDJR9l5pDVIVBw9JDwdEsWaC9yhOYbwrjsPX5k4IMsGP51IvhQ5M99M+uVjJE9"
    "god5F2LrH0EosLYWqu6ZBdhpU9CPyDJYt7yS2IlTUaljCh0nikb2MhXUz9MAfv/YSOeOV+aLTTaQ1BlbUEQwT920YhGJ90bZ+i/w"
    "bp1uECAdR5R11QWLv1UIQ19iMqqrhzjnOTLdKrGM43hMPJ0OSoDZe+50fSFs3DsDDJ8vC7WbLiPb6DQaGov+7b/9Ps5EOyCeKvLL"
    "UfLJCfBUTz73IHamQCozkUlrGs5dK3sEV75LZO4M0wOCfSup63EBMWo6jmuDmxgdQQkelCu07B+mR/RTNpLJ5meYVzn70UW0EQZ4"
    "moud7rqCILdekN1+HlSuWwvP8gIUs+kylPmYSzaOcqAeS7LgV/gK/f5ylSpjR2jvlIgGiyeh1Y8N+F16i9ggp1207k0m8kxIo9VF"
    "16HC0XD0g70OH2uJYYFyPtf15w+3TP1DWdeMGbDBRI/uPGJOr7bpCBPZ9WA1Z0iMS/qElSrhZOrSTXDumnJQnjgXZmrcQf3WDTTJ"
    "HPzL/5n4Nmko6RVWLPl7V2sdIY/d5bnjQ6sFbeq3mYhEBSZjdTi00dojbJmixPynokYq5mdz+n+8ue4Zskz4on7h+MDoisdb1HDS"
    "13cSPlNW8u7ZQaFX3Cyw0HwBU3F8Ei6ZBBl3G1W8dtgo/LE4Dh3W+AYDGAHRM9cizdV90HeRCXYoDiCBd5JI3ZEmFNN4j1b0v6WR"
    "9bpQtb6Pasjp4h2x2fjuibVEAVahw0fCyTaVarKmZgwu8+bguhsXzeUjHzO/EhbDHSqaUDU/irkRbEYyLx/AbqYKeIXzCSgXKAuL"
    "Ddyw3NkcztbTgCrGz0TCsMf/8m/WNUDWo67SXY1biVV8HvkQ8bysZgoo9/GIFgesbZXsOT2LxM5rkKhSB6CdfI981HEmwwNv4XV3"
    "ZoBtEcNIJbtHvOAEIHE7U0iSWTPzaHUHcnnUDBdswowg3hGCbA/oUQTgpZmd0FQpEn/3q+E63zmRaXkdxMyxGM+Rc2F95Q/SsR8k"
    "pKo1nywu38ruuY2osDiOjSm7iydun8RaJ4upzkFV+qXuNDnwW5mdbUDRbFMIlzhcoGPkYiv+m4hAcHExVNmSBOtrCxjH4DRiPRWh"
    "mZ56wKX4G0xrvgrNl13gpPX1uPn23ZRPGUQhd3P+8fe0VSF79wK4JbFQ2GL2h8b1HGXqh4h5Ut9B8+ViBTAasTTBqAAf3evIgI3N"
    "yHagGji8KAQ+vipga22McKFCTYWH3izQ5a4Pdz66KHl4MxVNqLsH6xYRAOO3wtihuVAjWAKuVp+BlSn6KNMiEl5Q2gMX3cpHq9+K"
    "hC9nabOyC4bQ08fqfHJQNRmjAdiFeuNZfowsejjnG/Wd+QOtn2mB9OZ78JemCuCc5ATWZvUbdJ8MwXiD8Xzwj8DyFz6z4NajEvhD"
    "5jZce6VGsl70H1S/pUbX74Tifa/SmfpwRVI7o56be3Y+1ihVQwknnxGdExX/P//lLvS5zQLK1hTTUSVKbOlvXcHTx0UWI6eqcA4e"
    "JjhdMQLpz+XB+pMBEnv9Rmo2OJEYO9zAIZsHuSShC57qYGYR/fEc3l279W+nSWRO9I+iCrkJJLQ4D1898AkX8fV4gt6g0JGvxbsG"
    "UinztoPstK7Bulop1G7lFTIr6ySND5DhE9YbsG+dl9PAG/dIp9dZ6lKyBR0jq9jrzvtp0uMYuuqlG/tZNYyOrV3Kj7DxoGviKFEa"
    "akF93Z7m+9aPg2aBz2DbVgmcYvGYWRhVQuJ1+uF6B2OBTq0SEq2/CHef3YxLV0SLE4y76MdlUqzrLWXwP/7MoZvoc+E8mhESjc0m"
    "PKXrpqYJnX89KOc3F5afLzzDNPbPoerbEnB5hCk4ZO+G7lacxwcqb3KfVnkC1e4qfCZmOBe6+SV+tvQdNp6ymxm/Q5GtvzQBybzP"
    "AVqDuVAl8wQ0u+EMezxUkIVqJDRTiwLqD5OFszw0//o2CYfuyWDfbJ6EGPEfWq7WQZKsk1ktnxhUEhLIKhy8QR8kO7MtIZp05T1L"
    "fsmek2SGfTqrlDCZvWg1CA8un8GzHUninNDZ8NLeBDxCMQWHdPVaTvfMYzL3p3M3At8I1zop4JwuTVAQ7yMUv5Riskwp6FsqwatT"
    "Jpb/j1/BXRl/HtARq0yzgq+tFIWTfdyEJwPlyyY2XBPkWTy2uLo5Ej/cLBDAcG3Bwaqb3GbbnZaWcp5Co/NRAvn2OcLvD7ItDcYH"
    "SCqGbgtkrg4T2n1xspQKFAvf718laH8SJwmTXySUfZcqCVWSl8wZ9wYs13AGcjvvcMYLjHDVexsgt3C5JZJMwaPylwif7NCDBsW6"
    "RDNxFUlpusysDphMWry+li0/M0PY2XqV2RQ1FpouKuFSK3Vwr7VYXIwLOO+9GRbC/+yYxx356E5eGXLMShTrnz0M4W5T4o/PgOqg"
    "F7AlU4QzzFLwTktZEheQSl2ynqL3loaW/+N3f1NPrgQZwStB5vyxqZps0e0oxibWvzw0cWKFt5UprkoWIjeTZmBhPgE/ad1EA4J+"
    "C38e9eOSW0zxBiN7xiHxlPAVmwlORI/G+fteCSdqZdGwc13E+mEsnhBTjON0hSQAn+S02maRHY6T+JoLe6jLuWMQXntDJlxdStvW"
    "jeFVVZ2pzkszdthdDb6djwI7xlYjuFVCx58oYFXNuqjSFie8e5gn23Bdh49kFvOtobOp+EMckVx8h1YnzhXocqOQbYkSFbyZRpWb"
    "zwhLXx2E90do0pADWsBaL5jEhLXAUvkO4LXWCwYom7DXmifyd55E/fv/WvZHaZOaNDWojkKvSxPR0KVzXFhavMD62ndGQ5TIpage"
    "Qb3eQWDnGYaZUpBFx935jSVZR/GhJl7y/SzHdWzysBxolODxFSp/W+1cxuT4KSKMasWGk+TxjdRWPO+SEhZ9GeIsytJwzXp7tGZV"
    "MzQuyySVr8Low23vYQI3i77puE9r2EL09dwrNM5Al48M9uCNTALQ7bBfpHSWFt2QY01TgqXYg9er0MZdY/hA071UxuMI6fN7iDxe"
    "ni7/ZnwJeqt408KLhymjkc6oLGvCzS8OE/GMw9y4OSPJ9c2j0KkcCTi6OATudx1EQpleesf9PLOnX71i7CRXoHU/jY4XK7Ivhu+h"
    "xbiFM3E+Lli8SxUEGS9l8go7wby39ZKoyANgU+pdQnwcSMjTizg0YD1YMvkeDkwQiE+nu5M1U/2IqDCJWT7sOVpg9QP2VIpAfOtI"
    "OFl6K+S5DuC/SQJHzvuK2jlnNMaqm2gVydHyv32itWEx269xiDLqRykI12Cdl9ij9BR3/lfBYVbTyIs37RrLLvuVQ1/2nKEWx9XY"
    "6PJRbEnPOvTcQgueeuVFFzeqWRpX1YHO9v2ovjgaSb+fLJRXsuH2fg+Fj96pgzOVj+G+vbdx6OxCPCn3KbZvluIvBiixwSH5FXlW"
    "wvLrdn2Qs0iBk5d/oGdH9MBCuUrG9o52xbOPcti9YQ5nabyQjN9SzFR1nOMkVomw79FRMHKRMZAuPMiFSG9mspiNQptJVwFEyUA1"
    "9bB468osEiU/gpzvO8bVeTUyGWeX4Q7Xswy77yinGF1D7xZNp1FZyfBtyCUoNNWkLQbfSbbsaHQ/cSQqm/iTFvVQlBczmZU/Hk79"
    "63TYL24Sci/5Bjza+Q5mNvbTHFEiiFhcBudW/2Eemd/E6fKdloVVK+CZoCw44VcGlBYMCEdP8sVclxYpvVnKhaxfDW2M1kh8K51x"
    "KquK8e9h9EidIgpz2cLctH9YprEkGDotjqSjqoRUacd9aLVHtWJVmpuF4hp9btWFg5x4ZQ/wK6hisuVeMKeGTaFz8qcQjborOH9c"
    "MKMSR7FlOK2w5KTI2LhAcnxYDrMywxel3JsJ01ZP46S0bwGt2bdB3sgvwOF9KCx4MpJKZ7sQ8rAL1zfJ00kSL7K4uBW9Gx1P9aYP"
    "QCu5GXTBw3FsRmcfmf/Ugj11OQ6Ru+loqcJxuvCQIpqjP5vufK+AoDSDujOzGWbFExKy7HP5lHcrQGjVBrBS6jTQOK4gjHldhNMn"
    "2KOMUSdA1679INffDIbYH2cuPq7hJjw8Qt+GnUSPc19L4kFS+X4rQzQqYAi1j2bQfvXX1FbuF6Pz83PFiqSr4vVB5uDY3xxuGFzB"
    "Pllj8JYUOXZItgR2L98Mv2atEb6eYgD3qdgw93uOQGoohxZuGYMH/NZQu0MhWPdtHJisM04SWx+Nf1QMYZc+Z1L2SwW1JQvgZ+3b"
    "8Lnfc+Qk2wf2vrlK1RctZXvtR/CPV+jAh62EaoTZsQfmnOJHO8rzYYMbKLt8MtuVPpcfeTUTPl8hzUY9uAF8itJgY9oqGlFQJHDt"
    "uAHMpf9Wo3HLye4Ce8G+y1FMbr49Lgk0FTa0nsRp7TGg1O4Bk2ToDE5If4WSY93kErIS73q7rWLq+V78Mv9p+Yeft+G15iTsQzUl"
    "q/a/sexe0CtsMNQX5talgtw6LGh7Yij8LG+JSVyV5LzhYYnk93jhmYs9gpvZSeUTXWZyPxw0JBlX3ldMWVIiqJNzZGYcCRCqhZtw"
    "zkXewo/F+py2kzbnviIHJvxQgta3XDGYZosbPZRg5PUF3M/7J/GH8hycGPAZDrP7Sc7+kaNORiuAfLQSnfbclHO9W88lz/wP/4xu"
    "h3GXz+AN4zrwly2mXHNgO1Dt1KwoX2/IqG1MpHtPnKPjG94Ls84BeN7tJVk5Vg+8nPiM7JRRR9tOm0Hz8UXw0PXVLOlYxG9NcpdE"
    "hrZboJgguv15Gz7nps2KAnfhN7PTuWNL7wmsox1AfsmAMDBpPlr3PoxBPyOZihQtenH6YRybPAlXRzGMeLois972bUXboWxcNssZ"
    "51wzEkxe3IT15n9nWvqmMzbXEzB5J2Gm2xzEgreh+PunQWRa7I0WfyHEYY8CFYl80KfNEcTIdy2dkzoLd8+bz7qO28g/qA3jY68q"
    "o5rP9nzgiV3ErD+HyHSmwkEHczY46yg98sWDqj6UJtKB6Wj1zr3ll1bth/O5BFgxLg/ubMiStMZsgcnTTIkNsgEmk/25wgsruM09"
    "isyabjH3+eFN+DjQhHh8fWjOl46xlB2hT59P7oaPFsyjP2xz0RzffUJ+doDlpD1HJXfOJ3F7o5XQFUtH4LH5A+d5bJDYds8H2hZe"
    "TIx7E6dfJwLZ4fnCgpJTwGPKOkCqgeRBdxL15C4TS//bXDj3Gm8eNZao2KXiytsriWeeBW02P0ASpV6DDy0hRO0QS7J3K/Amjblk"
    "xOhrSLv8GXHpbaeZIY+BLeqh66f/RJK7rdQiLAfaDA2inf0jqb2XDj/2zl7qqbyMHDtbjUb9mCCwdNkI62PcaMW9A/Tp101MT8Nn"
    "sO3STrKe8wLZVsEkdsIMNLVUFYoVj0GVFH32Z40Sfz5PXTJex9uydLM69UqLAEE/lNmXTSeIo9oazmv0MYFKhR5QPL+OeWN7HVKl"
    "TKbLLIBZ7GFJFsK3HBcZxgn/+DMPb4cxXODtipbfAEfL5wkW+i6T5Ff5AbnQXNDgVc4UzWPxoEsbM7p5HW5Imon7Nr1B75/bo88X"
    "4olLKkvC9WzR5m0TwYqDmeTxo3TyQt2QXfxhGp/aZ8mfd02BMcqIX6YiJbxkHoGZpauIwvDJrO7uPUTHf5A4P9fCQaPlkFYuKisq"
    "K4b9LWNEUT8Wi0R64SLO/zX7QhOK1A4Zir4d/8hG1o4RbZZ2F9nvmiLaGTBR9FqsLlr+8Du7bKCOjV7/gb17f4LIxbGEnVFzia3k"
    "77Jy71hR/I5v7Nw5USD6urHorJGVyDVwpuhU+jJRcd91dpHtCFHXzdsot9JYFKEfI3oYUMgmnYsga36fZkd/A1SQ4Eztqg+wdrnz"
    "+RVFf9joD/cQSD3Mp3il8rsG0vg4o0Gaaj2DrTTw4L+8lmdFewUsmh3Ntt+W4x9dNONNxh0hgoWn+YtNFTA35iJvlCJhlV6eY4cl"
    "VfDc+2H8/XWB1FnuLNo6a5To0zx5ZOLUxoZWJfM1Tamo/1UJ2zK6gSoU3uEHrcaKutpd+YfWYeho+EH2fvEk9m2jF5siOsSuveXH"
    "SxWPuVa8fTN/LH4RbVr5m14vLaTRVo/47tiX7MaoOv7Wl/E0I0hBpE2foW2h53nNZsSe2n4e5fue4fu3q9Jxq3X4TRUn2Js/l/IH"
    "Vv1iT9W58ucC7/BSXSf5x3dy2Go3Me+brsdPL93HJ+dM4RdaXWM9mgvZMrEW//jkHxSQryuq/9t/fYen8zck2fTTIT9+d8lGVr35"
    "IO8cNp/KGp5Brg0mRM7mDH9sVR5vKjue9d9gw0+Llxa52taQH56efGSjKlpvJ83HLljCH5Yx5ielXUJFczrY72Y+fMwmHf5IlgyP"
    "d2Sgb8q6bHazH58sd5Bv2eAD/Z+G0avS49mn+vH0dYMJOzk0jpZUvmKjFAnrJW/CS2JVRBODZpNCvTQ+38aLj63MY+9bjYamlv4s"
    "ydDgPRbkkftJIr4tKYMPLK6lSw808m1BfewG92x2WPxH/v8AyP+ZEQ=="
)


@lru_cache(maxsize=1)
def default_thinking_budget_weights() -> ThinkingBudgetWeights:
    """Return bit-portable frozen FP32 weights matching ``thinking_budget.hef`` across all BLAS builds."""
    raw = zlib.decompress(base64.b64decode(_FROZEN_WEIGHTS_B64))
    arr = np.frombuffer(raw, dtype="<f4")
    n_w1 = THINKING_HIDDEN_DIM * THINKING_FEAT_DIM
    n_b1 = THINKING_HIDDEN_DIM
    n_w2 = THINKING_OUT_DIM * THINKING_HIDDEN_DIM
    n_b2 = THINKING_OUT_DIM
    expected = n_w1 + n_b1 + n_w2 + n_b2
    if arr.size != expected:
        raise ValueError(f"frozen weights length mismatch: {arr.size} != {expected}")
    o1 = n_w1
    o2 = o1 + n_b1
    o3 = o2 + n_w2
    return ThinkingBudgetWeights(
        w1=np.ascontiguousarray(arr[:o1].reshape(THINKING_HIDDEN_DIM, THINKING_FEAT_DIM, 1, 1), dtype=np.float32),
        b1=np.ascontiguousarray(arr[o1:o2].copy(), dtype=np.float32),
        w2=np.ascontiguousarray(arr[o2:o3].reshape(THINKING_OUT_DIM, THINKING_HIDDEN_DIM, 1, 1), dtype=np.float32),
        b2=np.ascontiguousarray(arr[o3:].copy(), dtype=np.float32),
    )


def caller_set_thinking_budget(body: Mapping[str, Any]) -> bool:
    """Return True if the caller explicitly set ``reasoning_effort`` or ``chat_template_kwargs.enable_thinking``."""
    raw_effort = body.get("reasoning_effort")
    if raw_effort is not None and (not isinstance(raw_effort, str) or raw_effort.strip() != ""):
        return True
    ctk = body.get("chat_template_kwargs")
    return isinstance(ctk, Mapping) and ctk.get("enable_thinking") is not None


def inject_thinking_decision(
    body: Mapping[str, Any],
    decision: ThinkingBudgetDecision,
    *,
    endpoint_family: str | None = None,
) -> dict[str, Any]:
    """Return a shallow copy of ``body`` with engine-family-compatible thinking controls.

    - ``llamacpp``: injects only ``chat_template_kwargs.enable_thinking`` (llama.cpp Qwen/DeepSeek
      Jinja templates reject unsupported ``reasoning_effort`` strings like ``minimal``/``medium``
      with HTTP 400 and reject ``enable_thinking=False`` paired with ``reasoning_effort`` with
      HTTP 500).
    - ``tensorfold``: injects ``chat_template_kwargs.enable_thinking`` and maps ``minimal`` to
      ``reasoning_effort="none"`` (keeping ``low``/``medium``/``high`` verbatim).
    - Other / unspecified families: injects both ``reasoning_effort=decision.effort`` and
      ``chat_template_kwargs.enable_thinking``.
    """
    out = dict(body)
    family = str(endpoint_family or "").strip().lower()
    if family == "llamacpp":
        out.pop("reasoning_effort", None)
    elif family == "tensorfold":
        out["reasoning_effort"] = "none" if decision.effort == "minimal" else decision.effort
    else:
        out["reasoning_effort"] = decision.effort

    existing_ctk = body.get("chat_template_kwargs")
    if existing_ctk is None:
        out["chat_template_kwargs"] = {"enable_thinking": decision.enable_thinking}
    elif isinstance(existing_ctk, Mapping):
        ctk = dict(existing_ctk)
        ctk["enable_thinking"] = decision.enable_thinking
        out["chat_template_kwargs"] = ctk
    return out


class NpuThinkingBudgetPredictor:
    """Hailo-10H `<1 ms` reasoning-budget predictor with fail-open CPU FP32 fallback."""

    def __init__(
        self,
        *,
        hub_sock: str = DEFAULT_HAILO_HUB_SOCK,
        slot: str = THINKING_BUDGET_SLOT,
        timeout_s: float = 0.25,
        enabled: bool = True,
        weights: ThinkingBudgetWeights | None = None,
        infer_fn: Callable[[str, bytes], tuple[bytes, int]] | None = None,
    ) -> None:
        if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
            raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}")
        self.hub_sock = str(hub_sock)
        self.slot = str(slot)
        self.timeout_s = min(max(float(timeout_s), MIN_TIMEOUT_MS / 1000.0), MAX_TIMEOUT_MS / 1000.0)
        self.enabled = bool(enabled)
        self._weights = weights or default_thinking_budget_weights()
        self._infer_fn = infer_fn
        self._socket_client = HailoHubSocketClient(self.hub_sock, timeout_s=self.timeout_s)
        self._stats_lock = threading.Lock()
        self._requests = 0
        self._npu_calls = 0
        self._cpu_fallbacks = 0
        self._caller_preserved = 0
        self._effort_counts: dict[str, int] = {lvl: 0 for lvl in EFFORT_LEVELS}
        self._npu_ms_total = 0.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> NpuThinkingBudgetPredictor | None:
        """Build an ``NpuThinkingBudgetPredictor`` when ``SPLICE_NPU_THINKING_BUDGET`` is truthy."""
        source = os.environ if env is None else env
        if str(source.get("SPLICE_NPU_THINKING_BUDGET", "") or "").strip().lower() not in _TRUTHY_ENV:
            return None
        hub_sock = str(source.get("SPLICE_HAILO_HUB_SOCK", "") or "").strip() or DEFAULT_HAILO_HUB_SOCK
        slot = str(source.get("SPLICE_NPU_THINKING_SLOT", "") or "").strip() or THINKING_BUDGET_SLOT
        if len(slot.encode("utf-8")) > MAX_SLOT_BYTES:
            slot = THINKING_BUDGET_SLOT
        timeout_raw = str(source.get("SPLICE_NPU_THINKING_TIMEOUT_MS", "") or "").strip()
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
            enabled=True,
        )

    def _score_logits(self, feat: np.ndarray) -> tuple[np.ndarray, int, str]:
        payload = np.ascontiguousarray(feat, dtype="<f4").tobytes()
        expected_bytes = THINKING_OUT_DIM * 4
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
            logits = thinking_budget_mlp_forward(feat, self._weights)
            return logits, 0, "cpu"

    def predict(
        self,
        prompt: str,
        *,
        system_prompt: str = "",
        message_count: int = 1,
        max_tokens: int | None = None,
    ) -> ThinkingBudgetDecision:
        """Predict reasoning effort tier (``minimal``/``low``/``medium``/``high``) in ``<1 ms``."""
        feat = featurize_thinking_prompt(
            prompt,
            system_prompt=system_prompt,
            message_count=message_count,
            max_tokens=max_tokens,
        )
        logits, infer_us, source = self._score_logits(feat)
        effort, confidence = effort_from_logits(logits)

        with self._stats_lock:
            self._requests += 1
            if source == "npu":
                self._npu_calls += 1
                self._npu_ms_total += float(infer_us) / 1000.0
            else:
                self._cpu_fallbacks += 1
            self._effort_counts[effort] = self._effort_counts.get(effort, 0) + 1

        return ThinkingBudgetDecision(
            effort=effort,
            enable_thinking=effort in ENABLE_THINKING_EFFORTS,
            logits=tuple(round(float(v), 5) for v in logits),
            confidence=confidence,
            source=source,
            infer_us=infer_us,
        )

    def predict_for_request(
        self,
        body: Mapping[str, Any],
    ) -> ThinkingBudgetDecision | None:
        """Predict a thinking-budget decision without mutating ``body``; ``None`` if disabled or caller-set."""
        if not self.enabled:
            return None
        if caller_set_thinking_budget(body):
            with self._stats_lock:
                self._caller_preserved += 1
            return None

        prompt, system_prompt, msg_count, max_tokens = extract_thinking_prompt_fields(body)
        return self.predict(
            prompt,
            system_prompt=system_prompt,
            message_count=msg_count,
            max_tokens=max_tokens,
        )

    @staticmethod
    def inject_for_family(
        body: Mapping[str, Any],
        decision: ThinkingBudgetDecision,
        *,
        endpoint_family: str | None = None,
    ) -> dict[str, Any]:
        """Apply a precomputed decision to ``body`` using ``endpoint_family`` wire conventions."""
        return inject_thinking_decision(body, decision, endpoint_family=endpoint_family)

    def apply_to_request(
        self,
        body: Mapping[str, Any],
        *,
        endpoint_family: str | None = None,
    ) -> tuple[Mapping[str, Any], ThinkingBudgetDecision | None]:
        """Inject predicted thinking controls on a copy unless caller set them."""
        decision = self.predict_for_request(body)
        if decision is None:
            return body, None
        return inject_thinking_decision(body, decision, endpoint_family=endpoint_family), decision

    def telemetry(self) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "enabled": self.enabled,
                "hub_sock": self.hub_sock,
                "slot": self.slot,
                "requests": self._requests,
                "npu_calls": self._npu_calls,
                "cpu_fallbacks": self._cpu_fallbacks,
                "caller_preserved": self._caller_preserved,
                "effort_counts": dict(self._effort_counts),
                "npu_ms_total": round(self._npu_ms_total, 3),
            }
