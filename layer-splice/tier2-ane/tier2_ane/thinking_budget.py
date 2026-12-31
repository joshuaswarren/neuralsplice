"""Hailo-10H `<1 ms` Reasoning-Budget Predictor (`thinking_budget.hef`, `a16_w16`).

Predicts the required reasoning effort tier (`minimal`, `low`, `medium`, `high`)
from a strictly causal 64-dim prompt feature vector before a request reaches a
reasoning-capable LLM backend, enabling 3x-6x latency reductions on simple and
moderate prompts while preserving full reasoning budgets on hard math, formal
proofs, distributed-systems diagnosis, and compiler/kernel work.
"""

from __future__ import annotations

import base64
import math
import os
import re
import struct
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from .hailo import DEFAULT_HAILO_TIMEOUT_MS, HailoHubClient, HailoUnavailable

THINKING_BUDGET_SLOT = 'thinking_budget'
THINKING_FEAT_DIM = 64
THINKING_HIDDEN_DIM = 32
THINKING_OUT_DIM = 4

EFFORT_LEVELS: tuple[str, ...] = ('minimal', 'low', 'medium', 'high')
ENABLE_THINKING_EFFORTS: frozenset[str] = frozenset({'medium', 'high'})

DFC_THINKING_BUDGET_SCRIPT = (
    'model_optimization_flavor(compression_level=0)\n'
    'quantization_param(input_layer1, precision_mode=a16_w16)\n'
    'quantization_param([conv1, conv2], precision_mode=a16_w16)\n'
)

# ------------------------------------------------ Causal Lexical Patterns --

_WORD_RE = re.compile(r"[A-Za-z0-9_']+")
_CLAUSE_RE = re.compile(
    r'[,;:]|\b(?:and|but|while|unless|if|when|because|given|assuming|whereas|although|provided|subject to)\b',
    re.IGNORECASE,
)
_SENTENCE_RE = re.compile(r'[.!?]+(?:\s|$)')
_ACRONYM_RE = re.compile(r'\b[A-Z]{2,6}\b')
_IDENT_RE = re.compile(r'\b(?:[a-z]+_[a-z0-9_]+|[a-z]+[A-Z][A-Za-z0-9]*)\b')
_CODE_PUNCT_RE = re.compile(r'[{}\[\]();<>]|->|=>|::|==|!=|//|/\*|\*/|```')
_MATH_OP_RE = re.compile(r'[+\-*/=^<>]')
_BULLET_LINE_RE = re.compile(r'(?m)^[ \t]*(?:[-*•]|\d+[.)])[ \t]+')
_NUMBERED_STEP_RE = re.compile(
    r'(?m)^[ \t]*\d+[.)][ \t]+|\b(?:step[ \t]+\d+|first|second|third|finally)\b',
    re.IGNORECASE,
)
_INDENTED_CODE_RE = re.compile(r'(?m)^(?: {4}|\t)\S')
_QUOTED_TEXT_RE = re.compile(r'"[^"\n]{8,}"|\'[^\'\n]{8,}\'|«[^»]{8,}»')

_FACTOID_START_RE = re.compile(
    r'^\s*(?:what\s+(?:is|are|was|were|year|color|currency|language|does)|'
    r'who\s+(?:is|was|wrote|invented|discovered|painted)|'
    r'where\s+(?:is|are|was)|when\s+(?:did|was|is)|which\s+(?:country|city|planet|element|river)|'
    r'how\s+(?:many|much|tall|far|old|long)|is\s+\d+\s+a\s+prime|'
    r'name\s+the|capital\s+of|convert\s+\d|translate\s+|define\s+|spell\s+)',
    re.IGNORECASE,
)
_UNIT_CONV_RE = re.compile(
    r'\b\d+(?:\.\d+)?[ \t\u00a0]*(?:°[ \t\u00a0]*[cf]|[cf]|celsius|fahrenheit|kelvin|km|kilometers?|miles?|mi|'
    r'meters?|m|cm|mm|feet|ft|inches?|in|kg|kilograms?|pounds?|lbs?|oz|grams?|g|'
    r'liters?|gallons?|gb|mb|kb|tb|bytes?|hours?|minutes?|seconds?|usd|eur|gbp|jpy)\b',
    re.IGNORECASE,
)
_SIMPLE_ARITH_RE = re.compile(
    r'^(?:what[ \t\u00a0]+is[ \t\u00a0]+|calculate[ \t\u00a0]+|compute[ \t\u00a0]+)?\d+(?:\.\d+)?[ \t\u00a0]*'
    r'(?:[+\-*/x\xd7\xf7]|plus|minus|times|divided[ \t\u00a0]+by)[ \t\u00a0]*'
    r'\d+(?:\.\d+)?(?:[ \t\u00a0]*[+\-*/x\xd7\xf7][ \t\u00a0]*\d+(?:\.\d+)?)?[ \t\u00a0]*\??$',
    re.IGNORECASE,
)
_GREETING_RE = re.compile(
    r'^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|ok|okay|got\s+it|bye|goodbye)[!.\s]*$',
    re.IGNORECASE,
)
_EXPLICIT_SHORT_RE = re.compile(
    r'\b(?:one\s+word|one\s+sentence|single\s+sentence|just\s+the\s+answer|yes\s+or\s+no|'
    r'true\s+or\s+false|briefly|short\s+answer|in\s+\d+\s+(?:words?|sentences?)|tl;?dr)\b',
    re.IGNORECASE,
)

_MINIMAL_KW_RE = re.compile(
    r'\b(?:capital\s+of|what\s+is|who\s+is|who\s+wrote|where\s+is|when\s+did|when\s+was|'
    r'how\s+many|how\s+much|convert|celsius|fahrenheit|kilometers?|miles?|pounds?|kilograms?|'
    r'translate|synonym|antonym|acronym|stands?\s+for|define|definition|spell|spelling|'
    r'yes\s+or\s+no|true\s+or\s+false|one\s+word|just\s+the\s+answer|what\s+year|'
    r'currency\s+of|population\s+of|chemical\s+symbol|boiling\s+point|time\s+zone)\b',
    re.IGNORECASE,
)
_LOW_KW_RE = re.compile(
    r'\b(?:summarize|summary|rewrite|rephrase|paraphrase|polish|proofread|tone|polite|'
    r'concise|brief|bullet\s+points?|outline|draft\s+an?\s+(?:email|note|message|reply)|'
    r'explain\s+simply|in\s+simple\s+terms|plain\s+language|for\s+a\s+beginner|'
    r'list\s+(?:three|four|five|\d+)|give\s+me\s+(?:examples?|ideas?)|ideas?\s+for|'
    r'compare\s+briefly|overview|key\s+takeaways?|pros\s+and\s+cons|recipe|dinner|itinerary)\b',
    re.IGNORECASE,
)
_CODE_KW_RE = re.compile(
    r'\b(?:def|class|function|const|let|var|struct|enum|impl|fn|trait|pub|async|await|'
    r'import|return|python|rust|typescript|javascript|golang|c\+\+|cpp|bash|shell|regex|'
    r'parser|cli|unit\s+tests?|pytest|unittest|refactor|implement|write\s+a\s+(?:function|script|class|module|helper)|'
    r'json|yaml|docker|kubernetes|dockerfile|middleware|schema|generator|iterator|serializer|'
    r'decorator|handler|endpoint|sdk|client|server|binary\s+search|linked\s+list|lru\s+cache|rate\s+limiter)\b',
    re.IGNORECASE,
)
_DEBUG_KW_RE = re.compile(
    r'\b(?:traceback|exception|error:|segfault|segmentation\s+fault|panic|stack\s*trace|'
    r'nullpointer|typeerror|valueerror|keyerror|attributeerror|indexerror|assertionerror|'
    r'syntaxerror|runtimeerror|bug|debug|fix\s+this|why\s+does\s+this\s+fail|failing\s+test|'
    r'regression\s+test|core\s+dump|oom|memory\s+leak|off-by-one|infinite\s+loop|crash(?:es|ing)?)\b',
    re.IGNORECASE,
)
_SQL_KW_RE = re.compile(
    r'\b(?:select|inner\s+join|left\s+join|join|group\s+by|order\s+by|having|index|'
    r'postgres(?:ql)?|sqlite|mysql|sql|query|migration|foreign\s+key|primary\s+key|'
    r'window\s+function|cte|with\s+recursive|transaction|normalize|upsert|partition\s+by)\b',
    re.IGNORECASE,
)
_API_DESIGN_KW_RE = re.compile(
    r'\b(?:design\s+an?\s+api|rest\s+api|graphql|rate\s+limit(?:er|ing)?|pagination|'
    r'idempoten(?:t|cy)|retry\s+backoff|exponential\s+backoff|cache\s+invalidation|'
    r'oauth2?|jwt|webhook|message\s+queue|worker\s+pool|schema\s+validation|openapi|grpc)\b',
    re.IGNORECASE,
)
_CONSTRAINT_KW_RE = re.compile(
    r'\b(?:must|cannot|without|at\s+most|at\s+least|o\([n1logk\s*+]+\)|in-place|'
    r'constant\s+space|thread-safe|zero-copy|deterministic|strictly|edge\s+cases?|'
    r'handle\s+both|ensure\s+that|preserve|backward[- ]compatible|bounded\s+memory)\b',
    re.IGNORECASE,
)
_PROOF_KW_RE = re.compile(
    r'\b(?:prove|proof|disprove|theorem|lemma|corollary|induction|strong\s+induction|'
    r'contradiction|bijection|necessary\s+and\s+sufficient|iff|q\.?e\.?d\.?|formal(?:ly)?|'
    r'rigorous(?:ly)?|axiom|invariant|decidable|undecidable|np-complete|np-hard|'
    r'polynomial[- ]time\s+reduction|reduction|lower\s+bound|upper\s+bound|tight\s+bound|'
    r'asymptotic(?:ally)?|pigeonhole|diagonalization|halting\s+problem|completeness|soundness)\b',
    re.IGNORECASE,
)
_ADV_MATH_KW_RE = re.compile(
    r'\b(?:integral|derivative|differential\s+equation|eigenvalue|eigenvector|matrix|'
    r'determinant|singular\s+value|svd|convex(?:ity)?|lipschitz|gradient|hessian|lagrangian|'
    r'bayesian|markov|martingale|stochastic|fourier|laplace|modular\s+arithmetic|'
    r'combinatorics|recurrence|generating\s+function|expectation|variance|distribution|'
    r'polynomial|converge(?:s|nce)?|divergence|topology|manifold|group\s+theory|galois|'
    r'cauchy|taylor\s+series|diophantine|number\s+theory|real\s+analysis|measure\s+theory)\b',
    re.IGNORECASE,
)
_MATH_SYM_RE = re.compile(
    r'[∑∫∀∃∈≤≥≠→⇒⇔λαβγθσπ∞]|\\(?:frac|sum|int|forall|exists|in|leq|geq|neq|to|alpha|beta|lambda|sigma)|'
    r'\b[a-z]\([a-z0-9,+\- ]+\)|[a-z]\^\d|P\([A-Z]\|[A-Z]\)',
)
_DIST_RACE_KW_RE = re.compile(
    r'\b(?:consensus|raft|paxos|byzantine|pbft|linearizab(?:le|ility)|serializab(?:le|ility)|'
    r'liveness|safety\s+invariant|split-brain|network\s+partition|vector\s+clock|lamport|'
    r'crdt|two-phase\s+commit|2pc|deadlock|livelock|race\s+condition|data\s+race|'
    r'memory\s+ordering|acquire-release|seq_cst|lock-free|wait-free|aba\s+problem|'
    r'compare-and-swap|cas\s+loop|futex|fencing\s+token|jepsen|quorum|happens-before|'
    r'epoch\s+reclamation|hazard\s+pointer|stale\s+leader)\b',
    re.IGNORECASE,
)
_COMPILER_PERF_KW_RE = re.compile(
    r'\b(?:compiler|ssa\s+form|register\s+allocation|instruction\s+scheduling|simd|'
    r'vectoriz(?:e|ation)|warp\s+occupancy|occupancy|bank\s+conflicts?|memory\s+coalescing|'
    r'cache\s+line|false\s+sharing|branch\s+misprediction|roofline|tensor\s+core|'
    r'quantization\s+error|kernel\s+fusion|mlir|llvm|ir\s+pass|alias\s+analysis|'
    r'escape\s+analysis|jit\s+compiler|garbage\s+collector|slab\s+allocator|page\s+table|'
    r'tlb\s+shootdown|speculative\s+execution|pipeline\s+stall|cuda\s+kernel|ptx|sass)\b',
    re.IGNORECASE,
)
_DEEP_ARCH_KW_RE = re.compile(
    r'\b(?:trade-?offs?|root\s+cause|first\s+principles|failure\s+modes?|cascading\s+failure|'
    r'backpressure|tail\s+latency|multi-region|active-active|cap\s+theorem|consistency\s+model|'
    r'replication\s+lag|sharding|rebalancing|zero-downtime|distributed\s+architecture|'
    r'system\s+design|capacity\s+planning|blast\s+radius|fault\s+isolation|consensus\s+protocol)\b',
    re.IGNORECASE,
)
_MULTI_STEP_KW_RE = re.compile(
    r'\b(?:step\s+by\s+step|step-by-step|derive|derivation|verify|counterexample|'
    r'analyze|diagnose|deduce|reason\s+through|show\s+all\s+steps|explain\s+why|'
    r'what\s+happens\s+if|how\s+would\s+you\s+prove|find\s+all|optimize|minimize|maximize)\b',
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ThinkingBudgetWeights:
    """FP32 Conv1x1 weights for the 64 -> 32 -> 4 reasoning-budget predictor MLP."""

    w1: np.ndarray  # (32, 64, 1, 1)
    b1: np.ndarray  # (32,)
    w2: np.ndarray  # (4, 32, 1, 1)
    b2: np.ndarray  # (4,)

    def as_dict(self) -> dict[str, np.ndarray]:
        return {'w1': self.w1, 'b1': self.b1, 'w2': self.w2, 'b2': self.b2}


@dataclass(frozen=True)
class ThinkingBudgetPrediction:
    """Predicted reasoning effort and backend telemetry for one request."""

    effort: str
    enable_thinking: bool
    logits: tuple[float, ...]
    confidence: float
    backend: str
    infer_us: int
    fallback_reason: str | None = None


def _coerce_weights(weights: ThinkingBudgetWeights | Mapping[str, np.ndarray]) -> ThinkingBudgetWeights:
    if isinstance(weights, ThinkingBudgetWeights):
        w1, b1, w2, b2 = weights.w1, weights.b1, weights.w2, weights.b2
    elif isinstance(weights, Mapping):
        try:
            w1 = weights['w1']
            b1 = weights['b1']
            w2 = weights['w2']
            b2 = weights['b2']
        except KeyError as exc:
            raise ValueError(f'missing thinking budget weight tensor: {exc}') from exc
    else:
        raise TypeError(f'expected ThinkingBudgetWeights or mapping, got {type(weights).__name__}')

    w1_a = np.asarray(w1, dtype=np.float32)
    b1_a = np.asarray(b1, dtype=np.float32)
    w2_a = np.asarray(w2, dtype=np.float32)
    b2_a = np.asarray(b2, dtype=np.float32)

    if w1_a.shape == (THINKING_HIDDEN_DIM, THINKING_FEAT_DIM):
        w1_a = w1_a[:, :, None, None]
    if w2_a.shape == (THINKING_OUT_DIM, THINKING_HIDDEN_DIM):
        w2_a = w2_a[:, :, None, None]

    if w1_a.shape != (THINKING_HIDDEN_DIM, THINKING_FEAT_DIM, 1, 1):
        raise ValueError(f'w1 shape must be (32, 64, 1, 1), got {w1_a.shape}')
    if b1_a.shape != (THINKING_HIDDEN_DIM,):
        raise ValueError(f'b1 shape must be (32,), got {b1_a.shape}')
    if w2_a.shape != (THINKING_OUT_DIM, THINKING_HIDDEN_DIM, 1, 1):
        raise ValueError(f'w2 shape must be (4, 32, 1, 1), got {w2_a.shape}')
    if b2_a.shape != (THINKING_OUT_DIM,):
        raise ValueError(f'b2 shape must be (4,), got {b2_a.shape}')
    for name, arr in (('w1', w1_a), ('b1', b1_a), ('w2', w2_a), ('b2', b2_a)):
        if not np.isfinite(arr).all():
            raise ValueError(f'{name} must be finite')

    return ThinkingBudgetWeights(
        w1=np.ascontiguousarray(w1_a, dtype=np.float32),
        b1=np.ascontiguousarray(b1_a, dtype=np.float32),
        w2=np.ascontiguousarray(w2_a, dtype=np.float32),
        b2=np.ascontiguousarray(b2_a, dtype=np.float32),
    )


def _extract_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str) and item.strip():
                parts.append(item)
            elif isinstance(item, Mapping):
                txt = item.get('text')
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt)
        return '\n'.join(parts)
    return ''


def extract_thinking_prompt_fields(body: Mapping[str, Any]) -> tuple[str, str, int, int | None]:
    """Extract `(prompt, system_prompt, message_count, max_tokens)` from an OpenAI payload."""
    max_tokens: int | None = None
    for key in ('max_completion_tokens', 'max_tokens'):
        raw_mt = body.get(key)
        if isinstance(raw_mt, int) and not isinstance(raw_mt, bool) and raw_mt >= 0:
            max_tokens = raw_mt
            break

    messages = body.get('messages')
    if isinstance(messages, list):
        sys_parts: list[str] = []
        user_parts: list[str] = []
        other_parts: list[str] = []
        for msg in messages:
            if not isinstance(msg, Mapping):
                continue
            txt = _extract_content_text(msg.get('content')).strip()
            if not txt:
                continue
            role = str(msg.get('role') or '').strip().lower()
            if role in ('system', 'developer'):
                sys_parts.append(txt)
            elif role == 'user':
                user_parts.append(txt)
            else:
                other_parts.append(txt)
        prompt = '\n'.join(user_parts) if user_parts else '\n'.join(other_parts)
        return prompt, '\n'.join(sys_parts), max(1, len(messages)), max_tokens

    raw_prompt = body.get('prompt')
    if isinstance(raw_prompt, str):
        return raw_prompt, '', 1, max_tokens
    if isinstance(raw_prompt, list):
        parts = [p for p in raw_prompt if isinstance(p, str) and p.strip()]
        return '\n'.join(parts), '', 1, max_tokens
    return '', '', 1, max_tokens


def featurize_thinking_prompt(
    prompt: str,
    *,
    system_prompt: str = '',
    message_count: int = 1,
    max_tokens: int | None = None,
) -> np.ndarray:
    """Build strictly causal `(64,)` float32 feature vector for reasoning-budget prediction."""
    text = prompt if isinstance(prompt, str) else str(prompt or '')
    sys_text = system_prompt if isinstance(system_prompt, str) else str(system_prompt or '')
    msg_n = min(max(1, int(message_count)), 1_000_000)
    mt = (
        min(int(max_tokens), 1_000_000_000)
        if (max_tokens is not None and not isinstance(max_tokens, bool) and int(max_tokens) >= 0)
        else None
    )

    char_len = len(text)
    words = _WORD_RE.findall(text)
    word_count = len(words)
    line_count = text.count('\n') + (1 if text else 0)
    sentence_count = max(1 if text.strip() else 0, len(_SENTENCE_RE.findall(text)))
    clause_count = len(_CLAUSE_RE.findall(text))
    paragraph_count = max(1 if text.strip() else 0, len([p for p in text.split('\n\n') if p.strip()]))
    avg_word_len = (sum(len(w) for w in words) / float(word_count)) if word_count > 0 else 0.0
    unique_ratio = (len({w.lower() for w in words}) / float(word_count)) if word_count > 0 else 0.0

    question_marks = text.count('?')
    code_fences = text.count('```') // 2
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


def thinking_budget_mlp_forward(
    x: np.ndarray,
    weights: ThinkingBudgetWeights | Mapping[str, np.ndarray],
) -> np.ndarray:
    """Pure NumPy FP32 reference for the 64 -> 32 -> 4 Conv1x1 + ReLU + Conv1x1 MLP.

    Accepts:
      - `(64,)` single feature vector -> returns `(4,)` float32 logits
      - `(N, 64)` batch feature matrix -> returns `(N, 4)` float32 logits
      - `(B, 1, 1, 64)` NHWC tensor -> returns `(B, 1, 1, 4)` float32 tensor
      - `(B, 64, 1, 1)` NCHW tensor -> returns `(B, 4, 1, 1)` float32 tensor
    """
    w = _coerce_weights(weights)
    arr = np.asarray(x, dtype=np.float32)
    w1 = w.w1[:, :, 0, 0]  # (32, 64)
    w2 = w.w2[:, :, 0, 0]  # (4, 32)

    if arr.ndim == 1 and arr.shape == (THINKING_FEAT_DIM,):
        h = np.maximum(w1 @ arr + w.b1, 0.0)
        return (w2 @ h + w.b2).astype(np.float32)

    if arr.ndim == 2 and arr.shape[1] == THINKING_FEAT_DIM:
        h = np.maximum(arr @ w1.T + w.b1, 0.0)
        return (h @ w2.T + w.b2).astype(np.float32)

    if arr.ndim == 4 and arr.shape[1:] == (1, 1, THINKING_FEAT_DIM):
        flat = arr.reshape(-1, THINKING_FEAT_DIM)
        h = np.maximum(flat @ w1.T + w.b1, 0.0)
        y = h @ w2.T + w.b2
        return y.reshape(arr.shape[0], 1, 1, THINKING_OUT_DIM).astype(np.float32)

    if arr.ndim == 4 and arr.shape[1:] == (THINKING_FEAT_DIM, 1, 1):
        flat = arr.reshape(-1, THINKING_FEAT_DIM)
        h = np.maximum(flat @ w1.T + w.b1, 0.0)
        y = h @ w2.T + w.b2
        return y.reshape(arr.shape[0], THINKING_OUT_DIM, 1, 1).astype(np.float32)

    raise ValueError(
        f'expected shape ({THINKING_FEAT_DIM},), (N, {THINKING_FEAT_DIM}), '
        f'(B, 1, 1, {THINKING_FEAT_DIM}), or (B, {THINKING_FEAT_DIM}, 1, 1), got {arr.shape}'
    )


def effort_from_logits(logits: Sequence[float] | np.ndarray) -> tuple[str, float]:
    """Return `(effort_level, softmax_confidence)` from 4 class logits."""
    arr = np.asarray(logits, dtype=np.float32).reshape(-1)
    if arr.shape != (THINKING_OUT_DIM,) or not np.isfinite(arr).all():
        raise ValueError(f'logits must be finite length-{THINKING_OUT_DIM} vector, got shape={arr.shape}')
    idx = int(np.argmax(arr))
    shifted = arr - float(np.max(arr))
    probs = np.exp(shifted)
    probs = probs / float(np.sum(probs))
    return EFFORT_LEVELS[idx], float(probs[idx])


# -------------------------------------------- Balanced 2,000-Prompt Corpus --

_MINIMAL_BASE: tuple[str, ...] = (
    'What is the capital of Portugal?',
    'What is the capital of Japan?',
    'What is the capital of Iceland?',
    'Who wrote Pride and Prejudice?',
    'Who painted the Mona Lisa?',
    'Who invented the telephone?',
    'What year did the Apollo 11 mission land on the Moon?',
    'What is the chemical symbol for gold?',
    'What is the boiling point of water at sea level?',
    'How many continents are on Earth?',
    'How many days are in a leap year?',
    'Where is the Eiffel Tower located?',
    'What is the currency of Switzerland?',
    'What does HTTP stand for?',
    'What does DNS stand for?',
    'Convert 72 Fahrenheit to Celsius.',
    'Convert 10 kilometers to miles.',
    'Convert 5 kilograms to pounds.',
    'Convert 2500 MB to GB.',
    'Convert 3.5 hours to minutes.',
    'Translate "good morning" to Spanish.',
    'Translate "thank you very much" to French.',
    'Translate "where is the train station" to German.',
    'Define osmosis in one sentence.',
    'Define photosynthesis in one sentence.',
    'Give a synonym for concise.',
    'Give an antonym for abundant.',
    'Is 29 a prime number? Yes or no.',
    'Is Mercury closer to the Sun than Venus? True or false.',
    'What is 17 + 25?',
    'What is 14 * 8?',
    'Compute 144 / 12.',
    'What is 95 - 38?',
    'Spell accommodation.',
    'Name the largest ocean on Earth.',
    'Which planet is known as the Red Planet?',
    'Hello!',
    'Thanks!',
    'Good morning!',
    'What time zone is Lisbon in?',
)

_LOW_BASE: tuple[str, ...] = (
    'Summarize the key takeaways of this quarterly team update in three bullet points.',
    'Rewrite this customer reply so it sounds warmer and more concise: "We cannot ship before Monday."',
    'Draft a polite four-sentence email declining a Friday afternoon status meeting.',
    'Explain how HTTPS certificates work in simple terms for a newcomer.',
    'Explain what a reverse proxy does in plain language.',
    'Compare TCP and UDP briefly in plain language with one everyday example.',
    'Give me five quick weeknight dinner ideas using chicken, rice, and vegetables.',
    'List four practical tips for giving a clear five-minute lightning talk.',
    'Outline a short agenda for a 30-minute project kickoff call.',
    'Paraphrase this paragraph for a general audience: "Latency tails dominate user perception during peak traffic."',
    'Polish the tone of this release note so it reads clearly and briefly.',
    'Summarize the pros and cons of remote standups in five bullet points.',
    'Give me three engaging subject line ideas for a monthly product newsletter.',
    'Explain the difference between RAM and SSD storage in simple terms.',
    'Draft a brief thank-you note to a colleague who covered my on-call shift.',
    'Proofread this short bio and tighten repetitive wording.',
    'Create a short packing checklist for a three-day work conference.',
    'Give an overview of how version control branches help small teams collaborate.',
    'List three questions to ask during a customer discovery interview.',
    'Write a friendly two-paragraph welcome message for a new team member.',
    'Explain how browser cookies work in plain language for a beginner.',
    'Summarize the main difference between unit tests and integration tests briefly.',
    'Rephrase this technical blurb so a non-engineer can follow it easily.',
    'Give me four simple ways to structure a weekly engineering update.',
    'Create a brief outline for a blog post about keyboard shortcuts.',
    'Draft a concise out-of-office auto-reply for a week-long vacation.',
    'List five healthy desk snacks that need no refrigeration.',
    'Compare relational databases and document stores briefly in plain language.',
    'Write a short meeting recap covering decisions made and next steps.',
    'Explain why solar eclipses happen in simple terms.',
    'Suggest three polite ways to follow up on an unanswered scheduling email.',
    'Give a quick overview of how DNS lookup works for a beginner.',
    'List four low-cost team lunch ideas for ten people.',
    'Summarize this short article about urban cycling lanes in four bullet points.',
    'Draft a brief changelog entry announcing dark mode support.',
    'Rewrite this FAQ answer to be half as long while keeping the same meaning.',
)

_MEDIUM_BASE: tuple[str, ...] = (
    'Write a Python function to merge overlapping intervals and include pytest unit tests for edge cases.',
    'Implement a thread-safe LRU cache class in Python with O(1) get and put operations.',
    'Here is a Python Traceback showing KeyError in parse_config line 42; fix this bug and add a regression test.',
    'Write a PostgreSQL query using a window function to compute a 7-day rolling revenue average per account.',
    (
        'Design an idempotent REST API webhook endpoint with signature verification, retry backoff, and JSON schema '
        'validation.'
    ),
    'Implement a token-bucket rate limiter middleware in TypeScript with async storage hooks.',
    (
        'Refactor this synchronous CSV parser into a streaming Python generator with bounded memory and line-number '
        'tracking.'
    ),
    'Debug why this Rust async handler drops frames under concurrent WebSocket clients and fix the borrow issue.',
    'Write a SQL migration adding a composite index and foreign key constraint without locking active reads.',
    'Implement a CLI flag parser in Go that handles subcommands, environment fallbacks, and strict validation.',
    'Fix this JavaScript regex parser that suffers from catastrophic backtracking on malformed quoted strings.',
    'Write a Dockerfile and multi-stage build pipeline for a FastAPI service with health checks and non-root user.',
    'Debug this TypeError: cannot read properties of undefined in our React pagination hook and write a unit test.',
    'Write a CTE query in SQLite to find the top 3 orders per customer ordered by created_at descending.',
    'Implement exponential backoff with full jitter for an HTTP client wrapper in Python using only stdlib.',
    'Write a bash script that rotates compressed log archives safely while preserving the latest 7 files.',
    'Design a GraphQL pagination schema using opaque cursors and explain how to handle concurrent inserts.',
    'Fix this off-by-one bug in binary_search_range and verify boundary conditions for empty and duplicate arrays.',
    'Write a Rust struct serializer to compact JSON that handles optional fields and deterministic key ordering.',
    'Create a worker pool queue in Python that enforces per-tenant concurrency limits and clean shutdown.',
    'Debug this failing pytest integration test where mock_http_server leaks open sockets across runs.',
    'Write a PostgreSQL upsert query using ON CONFLICT DO UPDATE while preserving original created_at timestamps.',
    'Implement a zero-copy ring buffer parser for length-prefixed binary frames in C++ with unit tests.',
    (
        'Refactor this legacy Flask endpoint into an async handler with structured error responses and OAuth2 token '
        'checks.'
    ),
    'Fix a memory leak in our Python image thumbnail worker where file descriptors remain open after exceptions.',
    'Write a Kubernetes liveness and readiness probe configuration for a gRPC backend with graceful drain.',
    'Implement a deterministic topological sort function that detects cycles and reports the offending node chain.',
    'Write a SQL query joining events, sessions, and users to calculate weekly cohort retention rates.',
    'Debug why this git diff patch fails to apply cleanly and write a helper script to validate line endings.',
    'Design a cache invalidation strategy for a product catalog REST API backed by Postgres and Redis.',
    'Write a Python decorator that validates JSON request schemas and enforces strict type coercion.',
    'Implement a streaming NDJSON encoder and decoder in TypeScript that handles partial TCP chunks.',
    'Fix this ValueError raised when parsing ISO-8601 timestamps with fractional seconds and UTC offsets.',
    'Write a unit test suite covering timeout retries, circuit breaking, and 502 failover in an HTTP proxy.',
    'Implement a trie-based autocomplete index in Python that returns top-k matches in deterministic order.',
    'Write a SQL window function query to detect session gaps longer than 30 minutes per user_id.',
)

_HIGH_BASE: tuple[str, ...] = (
    (
        'Prove by strong induction that every integer n >= 2 factors uniquely into primes, and explicitly show where '
        'Euclid lemma is needed.'
    ),
    (
        'Diagnose a linearizability violation under split-brain network partitions in a Raft quorum when stale '
        'leaders reuse fencing tokens.'
    ),
    (
        'Analyze register allocation pressure, warp occupancy, shared-memory bank conflicts, and roofline '
        'bottlenecks for a fused CUDA attention kernel.'
    ),
    (
        'Prove that the halting problem is undecidable by diagonalization and construct a polynomial-time reduction '
        'to show Rice theorem.'
    ),
    (
        'Derive the Karush-Kuhn-Tucker conditions and Hessian curvature of a strongly convex Lagrangian with L1-L2 '
        'regularization.'
    ),
    (
        'Diagnose a subtle data race in a lock-free Michael-Scott queue under acquire-release memory ordering and '
        'the ABA problem with epoch reclamation.'
    ),
    (
        'Analyze active-active multi-region consensus trade-offs under cascading backpressure, replication lag, and '
        'tail latency spikes from first principles.'
    ),
    (
        'Find all continuous real functions f(x) satisfying f(x + y) = f(x) * f(y) and prove uniqueness rigorously '
        'step by step.'
    ),
    (
        'Design an MLIR/LLVM IR pass for loop tiling and kernel fusion while proving alias analysis soundness and '
        'preventing register spilling.'
    ),
    (
        'Prove that every planar graph is 5-colorable by induction on vertices and identify the exact Kempe chain '
        'swap step.'
    ),
    (
        'Analyze why a two-phase commit coordinator suffers blocking under network partitions and compare its '
        'liveness and safety invariants against Paxos.'
    ),
    (
        'Derive the exact asymptotic tight bound of the recurrence T(n) = 2T(n/2) + n log n using both a recursion '
        'tree and induction.'
    ),
    (
        'Diagnose false sharing, cache line ping-ponging, and TLB shootdowns in a multi-socket slab allocator under '
        'NUMA contention.'
    ),
    (
        'Prove that a Markov chain that is finite, irreducible, and aperiodic converges to a unique stationary '
        'distribution and bound its mixing time.'
    ),
    (
        'Construct a formal counterexample showing why snapshot isolation allows write skew anomalies whereas strict '
        'serializability prevents them.'
    ),
    (
        'Analyze quantization error propagation in a 16-bit fixed-point tensor core GEMM pipeline and derive an '
        'upper bound on accumulated drift.'
    ),
    (
        'Prove that 3-SAT reduces in polynomial time to Independent Set and verify both directions of the necessary '
        'and sufficient equivalence.'
    ),
    (
        'Diagnose a futex deadlock and priority inversion bug in a C++ work-stealing runtime using happens-before '
        'memory ordering proofs.'
    ),
    (
        'Derive the Bayesian posterior distribution and conjugate prior update for a hierarchical Poisson-Gamma '
        'stochastic process step by step.'
    ),
    (
        'Design a zero-downtime sharding and rebalancing protocol for a distributed key-value store preserving '
        'linearizability during range splits.'
    ),
    (
        'Prove that the eigenvalues of every real symmetric matrix are real and that eigenvectors for distinct '
        'eigenvalues are orthogonal.'
    ),
    (
        'Analyze compiler SSA form construction, dominator frontiers, and escape analysis interactions when lowering '
        'closures to stack allocations.'
    ),
    (
        'Evaluate the convergence rate of accelerated Nesterov gradient descent on L-smooth convex functions and '
        'derive the Lyapunov invariant.'
    ),
    (
        'Diagnose a Jepsen-style Byzantine fault mode in PBFT view changes when quorum intersections overlap across '
        'asynchronous network partitions.'
    ),
    'Derive the generating function for Catalan numbers and prove the closed-form binomial identity rigorously.',
    (
        'Analyze SIMD vectorization hazards, branch misprediction penalties, and instruction scheduling stalls in a '
        'quantized dot-product inner loop.'
    ),
    (
        'Prove that the alternating group A_5 is simple using conjugacy class sizes and normal subgroup order '
        'divisibility.'
    ),
    (
        'Analyze CAP theorem trade-offs and CRDT merge semilattice invariants for a conflict-free collaborative '
        'document engine under partitions.'
    ),
    (
        'Solve the second-order linear differential equation y\'\' - 4y\' + 4y = e^{2x} and verify stability via '
        'Laplace transform.'
    ),
    (
        'Diagnose tail latency amplification in a distributed fan-out architecture under correlated garbage '
        'collector pauses and queue backpressure.'
    ),
    (
        'Prove Cauchy-Schwarz inequality in an arbitrary inner product space and characterize the exact condition '
        'for equality.'
    ),
    (
        'Design a wait-free hazard pointer reclamation protocol and prove memory safety across concurrent CAS loops '
        'without seq_cst fences.'
    ),
    'Derive the Fourier transform of a Gaussian kernel and prove Parseval identity step by step.',
    (
        'Analyze pipeline stalls, PTX/SASS register pressure, and memory coalescing efficiency for warp-level '
        'reductions on modern GPUs.'
    ),
    'Prove via pigeonhole principle and Ramsey bounds that any 2-coloring of K_6 contains a monochromatic triangle.',
    (
        'Diagnose a livelock in optimistic concurrency control under hot-key contention and prove a fairness '
        'invariant for backoff scheduling.'
    ),
)

_MINIMAL_MODS: tuple[str, ...] = (
    '',
    ' Just the answer.',
    ' One sentence.',
    ' Briefly.',
    ' Short answer only.',
)
_LOW_MODS: tuple[str, ...] = (
    '',
    ' Keep it concise and easy to scan.',
    ' Use bullet points where helpful.',
    ' Aim for a friendly, clear tone.',
    ' Keep it to about one short paragraph.',
)
_MEDIUM_MODS: tuple[str, ...] = (
    '',
    ' Handle edge cases cleanly and keep memory bounded.',
    ' Must be thread-safe and deterministic.',
    '\n```python\ndef process(items):\n    return [x.strip() for x in items]\n```',
    ' Include input validation and clear error handling.',
)
_HIGH_MODS: tuple[str, ...] = (
    '',
    ' Show all steps rigorously and state every assumption and invariant.',
    ' Analyze failure modes, tight bounds, and counterexamples step by step.',
    '\nGiven invariant P(n) and constraint x^2 + y^2 <= R^2, derive the exact bound.',
    ' Prove both safety and liveness under asynchronous partitions.',
)


def build_thinking_budget_dataset(
    *,
    n_per_class: int = 500,
    seed: int = 20261231,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build deterministic balanced `(4*n_per_class, 64)` dataset across all 4 effort tiers."""
    if n_per_class < 1:
        raise ValueError('n_per_class must be >= 1')
    rng = np.random.default_rng(seed)
    banks = (_MINIMAL_BASE, _LOW_BASE, _MEDIUM_BASE, _HIGH_BASE)
    mods = (_MINIMAL_MODS, _LOW_MODS, _MEDIUM_MODS, _HIGH_MODS)

    total = n_per_class * THINKING_OUT_DIM
    feats = np.empty((total, THINKING_FEAT_DIM), dtype=np.float32)
    labels = np.empty(total, dtype=np.int64)
    prompts: list[str] = []

    idx = 0
    for sample_i in range(n_per_class):
        for cls_id in range(THINKING_OUT_DIM):
            base = banks[cls_id][sample_i % len(banks[cls_id])]
            mod = mods[cls_id][(sample_i // len(banks[cls_id]) + cls_id) % len(mods[cls_id])]
            prompt = f'{base}{mod}'

            # Add diverse realistic multi-turn and max_tokens context.
            if cls_id == 0:
                msg_n = int(rng.choice([1, 1, 1, 2]))
                max_tok = int(rng.choice([16, 32, 64, 128])) if (sample_i % 3 == 0) else None
                sys_p = '' if (sample_i % 2 == 0) else 'Answer concisely.'
            elif cls_id == 1:
                msg_n = int(rng.choice([1, 1, 2, 3]))
                max_tok = int(rng.choice([128, 256, 512])) if (sample_i % 3 == 0) else None
                sys_p = '' if (sample_i % 2 == 0) else 'You are a helpful writing assistant.'
            elif cls_id == 2:
                msg_n = int(rng.choice([1, 2, 3, 4]))
                max_tok = int(rng.choice([512, 1024, 2048])) if (sample_i % 3 == 0) else None
                sys_p = '' if (sample_i % 2 == 0) else 'You are a senior software engineer.'
            else:
                msg_n = int(rng.choice([1, 2, 3, 5, 6]))
                max_tok = int(rng.choice([1024, 2048, 4096])) if (sample_i % 3 == 0) else None
                sys_p = '' if (sample_i % 2 == 0) else 'Think step by step and verify every claim.'

            vec = featurize_thinking_prompt(
                prompt,
                system_prompt=sys_p,
                message_count=msg_n,
                max_tokens=max_tok,
            )
            # Mild smooth jitter on continuous features after clean anchor rows so DFC a16_w16
            # calibration spans the full operating manifold without distorting discrete flags.
            if sample_i >= len(banks[cls_id]):
                jitter = rng.normal(0.0, 0.015, THINKING_FEAT_DIM).astype(np.float32)
                for disc in (9, 10, 11, 12, 13, 18, 19, 20, 22, 23, 30, 45, 54, 55, 56, 57, 61, 62, 63):
                    jitter[disc] = 0.0
                vec = np.clip(vec + jitter, -2.5, 2.5).astype(np.float32)
                vec[63] = 1.0

            feats[idx] = vec
            labels[idx] = cls_id
            prompts.append(prompt)
            idx += 1

    return feats, labels, prompts


def build_thinking_budget_weights_and_calib(
    *,
    n_per_class: int = 500,
    calib_samples: int = 1024,
    seed: int = 20261231,
) -> tuple[ThinkingBudgetWeights, np.ndarray]:
    """Train deterministic 64->32->4 Conv1x1 MLP on 2,000 prompts and return weights + NHWC calib."""
    if calib_samples < 1:
        raise ValueError('calib_samples must be >= 1')
    feats, labels, _ = build_thinking_budget_dataset(n_per_class=n_per_class, seed=seed)

    # Structured basis initialization for ReLU hidden units + deterministic random interactions,
    # followed by L2-regularized full-batch Adam optimizing softmax cross-entropy.
    rng = np.random.default_rng(seed + 17)
    w1 = np.zeros((THINKING_HIDDEN_DIM, THINKING_FEAT_DIM), dtype=np.float32)
    b1 = np.full(THINKING_HIDDEN_DIM, 0.15, dtype=np.float32)

    basis_specs: tuple[tuple[int, float, float], ...] = (
        (1, 0.8, 0.1),   # word_scale
        (4, 0.9, 0.1),   # clause_norm
        (9, 1.0, 0.1),   # short_factoid
        (10, 0.8, 0.1),  # word_count <= 12
        (16, 1.0, 0.1),  # minimal_kw
        (17, 1.0, 0.1),  # low_kw
        (18, 1.0, 0.1),  # unit_conv
        (19, 1.0, 0.1),  # simple_arith
        (20, 1.0, 0.1),  # greeting
        (24, 1.0, 0.1),  # code_fence
        (25, 1.0, 0.1),  # code_kw
        (26, 1.0, 0.1),  # debug_kw
        (27, 1.0, 0.1),  # sql_kw
        (31, 1.0, 0.1),  # api_kw
        (32, 0.9, 0.1),  # constraint_kw
        (34, 1.0, 0.1),  # proof_kw
        (35, 1.0, 0.1),  # adv_math_kw
        (37, 1.0, 0.1),  # dist_race_kw
        (38, 1.0, 0.1),  # compiler_kw
        (39, 1.0, 0.1),  # deep_arch_kw
        (46, 0.9, 0.1),  # high_signal
        (47, 0.9, 0.1),  # med_signal
        (48, 0.9, 0.1),  # low_signal
        (49, 0.9, 0.1),  # min_signal
    )
    for row_idx, (col_idx, scale, bias) in enumerate(basis_specs):
        w1[row_idx, col_idx] = scale
        b1[row_idx] = bias
    w1[24:, :] = rng.normal(0.0, 0.12, (THINKING_HIDDEN_DIM - 24, THINKING_FEAT_DIM)).astype(np.float32)
    b1[24:] = 0.20

    w2 = rng.normal(0.0, 0.10, (THINKING_OUT_DIM, THINKING_HIDDEN_DIM)).astype(np.float32)
    b2 = np.zeros(THINKING_OUT_DIM, dtype=np.float32)

    n = float(len(feats))
    one_hot = np.zeros((len(feats), THINKING_OUT_DIM), dtype=np.float32)
    one_hot[np.arange(len(feats)), labels] = 1.0

    # Adam state for clean, bounded convergence with tight dynamic range for a16_w16.
    params = [w1, b1, w2, b2]
    m_state = [np.zeros_like(p) for p in params]
    v_state = [np.zeros_like(p) for p in params]
    lr = 0.035
    wd = 4e-3
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for step in range(1, 181):
        z1 = feats @ w1.T + b1
        h1 = np.maximum(z1, 0.0)
        logits = h1 @ w2.T + b2
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        probs = exps / np.sum(exps, axis=1, keepdims=True)

        d_logits = (probs - one_hot) / n
        gw2 = d_logits.T @ h1 + wd * w2
        gb2 = np.sum(d_logits, axis=0)
        dh1 = d_logits @ w2
        dz1 = dh1 * (z1 > 0.0)
        gw1 = dz1.T @ feats + wd * w1
        gb1 = np.sum(dz1, axis=0)

        grads = (gw1, gb1, gw2, gb2)
        b1_corr = 1.0 - (beta1 ** step)
        b2_corr = 1.0 - (beta2 ** step)
        for idx_p, (p, g) in enumerate(zip(params, grads, strict=True)):
            m_state[idx_p] = beta1 * m_state[idx_p] + (1.0 - beta1) * g
            v_state[idx_p] = beta2 * v_state[idx_p] + (1.0 - beta2) * (g * g)
            m_hat = m_state[idx_p] / b1_corr
            v_hat = v_state[idx_p] / b2_corr
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    weights = ThinkingBudgetWeights(
        w1=np.ascontiguousarray(w1[:, :, None, None], dtype=np.float32),
        b1=np.ascontiguousarray(b1, dtype=np.float32),
        w2=np.ascontiguousarray(w2[:, :, None, None], dtype=np.float32),
        b2=np.ascontiguousarray(b2, dtype=np.float32),
    )

    if calib_samples <= len(feats):
        calib = feats[:calib_samples].reshape(calib_samples, 1, 1, THINKING_FEAT_DIM).copy()
    else:
        reps = math.ceil(calib_samples / len(feats))
        tiled = np.tile(feats, (reps, 1))[:calib_samples]
        calib = tiled.reshape(calib_samples, 1, 1, THINKING_FEAT_DIM).copy()
    return weights, np.ascontiguousarray(calib, dtype=np.float32)


_FROZEN_WEIGHTS_B64 = (
    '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'
)


def _decode_frozen_weights() -> ThinkingBudgetWeights:
    raw = zlib.decompress(base64.b64decode(_FROZEN_WEIGHTS_B64))
    arr = np.frombuffer(raw, dtype='<f4')
    n_w1 = THINKING_HIDDEN_DIM * THINKING_FEAT_DIM
    n_b1 = THINKING_HIDDEN_DIM
    n_w2 = THINKING_OUT_DIM * THINKING_HIDDEN_DIM
    n_b2 = THINKING_OUT_DIM
    expected = n_w1 + n_b1 + n_w2 + n_b2
    if arr.size != expected:
        raise ValueError(f'frozen weights length mismatch: {arr.size} != {expected}')
    o1 = n_w1
    o2 = o1 + n_b1
    o3 = o2 + n_w2
    return ThinkingBudgetWeights(
        w1=np.ascontiguousarray(arr[:o1].reshape(THINKING_HIDDEN_DIM, THINKING_FEAT_DIM, 1, 1), dtype=np.float32),
        b1=np.ascontiguousarray(arr[o1:o2].copy(), dtype=np.float32),
        w2=np.ascontiguousarray(arr[o2:o3].reshape(THINKING_OUT_DIM, THINKING_HIDDEN_DIM, 1, 1), dtype=np.float32),
        b2=np.ascontiguousarray(arr[o3:].copy(), dtype=np.float32),
    )


def train_thinking_budget_weights(
    *,
    n_per_class: int = 500,
    seed: int = 20261231,
) -> ThinkingBudgetWeights:
    """Offline training helper for fitting fresh 64->32->4 Conv1x1 weights."""
    weights, _ = build_thinking_budget_weights_and_calib(
        n_per_class=n_per_class, calib_samples=1024, seed=seed,
    )
    return weights


@lru_cache(maxsize=1)
def default_thinking_budget_weights() -> ThinkingBudgetWeights:
    """Return bit-portable frozen FP32 weights matching `thinking_budget.hef` across all BLAS builds."""
    return _decode_frozen_weights()


def export_thinking_budget_onnx(
    path: str | Path,
    weights: ThinkingBudgetWeights | Mapping[str, np.ndarray] | None = None,
    *,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Export 64 -> 32 -> 4 Conv1x1 MLP ONNX (opset 13, ir_version=8) and verify FP32 parity."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    w = default_thinking_budget_weights() if weights is None else _coerce_weights(weights)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    in_edge = helper.make_tensor_value_info(
        'prompt_features', TensorProto.FLOAT, [1, THINKING_FEAT_DIM, 1, 1],
    )
    out_edge = helper.make_tensor_value_info(
        'effort_logits', TensorProto.FLOAT, [1, THINKING_OUT_DIM, 1, 1],
    )
    inits = [numpy_helper.from_array(arr, name) for name, arr in w.as_dict().items()]
    nodes = [
        helper.make_node('Conv', ['prompt_features', 'w1', 'b1'], ['c1'], name='conv1', kernel_shape=[1, 1]),
        helper.make_node('Relu', ['c1'], ['r1'], name='relu1'),
        helper.make_node('Conv', ['r1', 'w2', 'b2'], ['effort_logits'], name='conv2', kernel_shape=[1, 1]),
    ]
    graph = helper.make_graph(nodes, THINKING_BUDGET_SLOT, [in_edge], [out_edge], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, os.fspath(out_path))

    # Verify ONNX graph matches pure NumPy FP32 reference via onnxruntime (or ReferenceEvaluator).
    rng = np.random.default_rng(13)
    samples = rng.normal(0.0, 0.5, (8, THINKING_FEAT_DIM, 1, 1)).astype(np.float32)

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(os.fspath(out_path), providers=['CPUExecutionProvider'])
        evaluator = f'onnxruntime-{ort.__version__}'

        def _eval(x: np.ndarray) -> np.ndarray:
            return np.asarray(sess.run(None, {'prompt_features': x})[0], dtype=np.float32)
    except ImportError:
        from onnx.reference import ReferenceEvaluator

        ref_eval = ReferenceEvaluator(os.fspath(out_path))
        evaluator = 'onnx-reference'

        def _eval(x: np.ndarray) -> np.ndarray:
            return np.asarray(ref_eval.run(None, {'prompt_features': x})[0], dtype=np.float32)

    diffs: list[np.ndarray] = []
    for i in range(len(samples)):
        sample_nchw = samples[i:i + 1]
        expected = thinking_budget_mlp_forward(sample_nchw, w)
        actual = _eval(sample_nchw)
        if not np.isfinite(actual).all() or actual.shape != expected.shape:
            raise ValueError(
                f'ONNX parity failed for {out_path.name}: shape={actual.shape} vs {expected.shape}'
            )
        diffs.append(np.abs(actual - expected))

    all_diff = np.concatenate(diffs, axis=0)
    max_err = float(all_diff.max())
    mean_err = float(all_diff.mean())
    passed = bool(max_err <= atol)
    if not passed:
        raise ValueError(f'ONNX parity failed for {out_path.name}: max_err={max_err:.6g} > {atol}')

    return {
        'onnx_path': os.fspath(out_path),
        'onnx_sha256': sha256(out_path.read_bytes()).hexdigest(),
        'opset': 13,
        'ir_version': 8,
        'evaluator': evaluator,
        'max_abs_err': max_err,
        'mean_abs_err': mean_err,
        'passed': passed,
    }


def compile_thinking_budget_hef(
    onnx_path: str | Path,
    calib: np.ndarray | str | Path,
    out_hef: str | Path,
    *,
    hw_arch: str = 'hailo10h',
) -> dict[str, Any]:
    """Compile `thinking_budget` ONNX to a Hailo-10H full `a16_w16` HEF via Hailo DFC."""
    from hailo_sdk_client import ClientRunner

    onnx_file = Path(onnx_path)
    if not onnx_file.is_file():
        raise FileNotFoundError(f'ONNX file not found: {onnx_file}')

    calib_arr = np.load(calib) if isinstance(calib, (str, Path)) else np.asarray(calib)
    calib_arr = np.asarray(calib_arr, dtype=np.float32)
    if calib_arr.ndim == 2 and calib_arr.shape[1] == THINKING_FEAT_DIM:
        calib_arr = calib_arr.reshape(-1, 1, 1, THINKING_FEAT_DIM)
    if calib_arr.ndim != 4 or calib_arr.shape[1:] != (1, 1, THINKING_FEAT_DIM) or len(calib_arr) == 0:
        raise ValueError(
            f'calib must have shape (N, 1, 1, {THINKING_FEAT_DIM}) with N > 0, got {calib_arr.shape}'
        )
    if not np.isfinite(calib_arr).all():
        raise ValueError('calib must be finite')

    calib_size = len(calib_arr)
    batch_size = min(64, calib_size)
    script = (
        f'model_optimization_config(calibration, batch_size={batch_size}, calibset_size={calib_size})\n'
        + DFC_THINKING_BUDGET_SCRIPT
    )
    runner = ClientRunner(hw_arch=hw_arch)
    runner.translate_onnx_model(os.fspath(onnx_file), THINKING_BUDGET_SLOT)
    runner.load_model_script(script)
    runner.optimize(np.ascontiguousarray(calib_arr, dtype=np.float32))
    hef = bytes(runner.compile())

    out_path = Path(out_hef)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(hef)
    return {
        'hef_path': os.fspath(out_path),
        'hef_bytes': len(hef),
        'hef_sha256': sha256(hef).hexdigest(),
        'hw_arch': hw_arch,
        'precision_mode': 'a16_w16',
        'calib_samples': len(calib_arr),
    }


class Tier2ThinkingBudgetPredictor:
    """Hailo-10H reasoning-budget predictor backed by `hailo-hub` with CPU FP32 fallback."""

    def __init__(
        self,
        *,
        sock_path: str | Path | None = None,
        slot: str = THINKING_BUDGET_SLOT,
        timeout_ms: int = DEFAULT_HAILO_TIMEOUT_MS,
        weights: ThinkingBudgetWeights | Mapping[str, np.ndarray] | None = None,
        client: HailoHubClient | None = None,
        fail_open: bool = True,
    ) -> None:
        self.slot = slot
        self.timeout_ms = int(timeout_ms)
        self.fail_open = bool(fail_open)
        self.weights = _coerce_weights(weights) if weights is not None else default_thinking_budget_weights()
        self.client = client if client is not None else HailoHubClient(sock_path, timeout_ms=self.timeout_ms)
        self.hub_calls = 0
        self.cpu_fallback_calls = 0
        self.last_backend: str = 'idle'
        self.last_infer_us: int = 0
        self.last_fallback_reason: str | None = None

    def _infer_via_hub(self, feat: np.ndarray) -> tuple[np.ndarray, int]:
        if len(self.slot.encode('utf-8')) > 0xFFFF:
            raise ValueError(f'hailo-hub slot name exceeds 65535 bytes: {len(self.slot.encode("utf-8"))}')
        buf = np.ascontiguousarray(feat.reshape(1, 1, 1, THINKING_FEAT_DIM), dtype='<f4')
        raw, infer_us = self.client.hub_infer(self.slot, buf, timeout_ms=self.timeout_ms)
        expected_bytes = THINKING_OUT_DIM * 4
        if len(raw) != expected_bytes:
            raise ValueError(
                f'unexpected {self.slot} output bytes: got {len(raw)}, expected {expected_bytes}'
            )
        logits = np.frombuffer(raw, dtype='<f4').reshape(THINKING_OUT_DIM).copy()
        if not np.isfinite(logits).all():
            raise ValueError(f'non-finite logits from hailo-hub slot {self.slot!r}')
        return logits, int(infer_us)

    def predict(
        self,
        prompt: str,
        *,
        system_prompt: str = '',
        message_count: int = 1,
        max_tokens: int | None = None,
    ) -> ThinkingBudgetPrediction:
        """Predict reasoning effort tier (`minimal`/`low`/`medium`/`high`) in `<1 ms`."""
        feat = featurize_thinking_prompt(
            prompt,
            system_prompt=system_prompt,
            message_count=message_count,
            max_tokens=max_tokens,
        )
        try:
            logits, infer_us = self._infer_via_hub(feat)
            self.hub_calls += 1
            self.last_backend = 'hailo-hub'
            self.last_infer_us = infer_us
            self.last_fallback_reason = None
            backend = 'hailo-hub'
            reason: str | None = None
        except (HailoUnavailable, TimeoutError, RuntimeError, OSError, OverflowError, ValueError, struct.error) as exc:
            if not self.fail_open:
                raise
            logits = thinking_budget_mlp_forward(feat, self.weights)
            infer_us = 0
            self.cpu_fallback_calls += 1
            self.last_backend = 'cpu'
            self.last_infer_us = 0
            reason = f'hailo-hub fallback: {exc}'
            self.last_fallback_reason = reason
            backend = 'cpu'

        effort, conf = effort_from_logits(logits)
        return ThinkingBudgetPrediction(
            effort=effort,
            enable_thinking=effort in ENABLE_THINKING_EFFORTS,
            logits=tuple(float(v) for v in logits),
            confidence=conf,
            backend=backend,
            infer_us=infer_us,
            fallback_reason=reason,
        )
