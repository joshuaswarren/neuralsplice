"""Learned Augur + Semantic Prefix NPU Fleet-Mesh Router (Hailo-10H a16_w16).

Combines three fast, strictly causal stages to choose an inference tier, target
backend, length bucket, DFlash2 prefill flag, and warm KV-prefix stickiness:

1. Semantic prompt embedding via ``hailo-hub`` HTTP ``POST /v1/embeddings``
   (live ``tinyclip_text`` on Hailo-10H), failing open to lexical-only features
   when the hub is absent.
2. ``SemanticPrefixCache``: bounded LRU cosine-similarity index over recent
   per-backend prompt embeddings so semantically similar follow-ups hit warm
   KV caches even when phrasing is not byte-identical.
3. Learned 2-layer ``Conv 1x1`` MLP (``64 -> 32 -> 8``) executed on Hailo-10H
   at ``a16_w16`` precision via ``/tmp/hailo-hub.sock`` (``CMD_INFER`` on slot
   ``augur_cost``, <1 ms), failing open to the exact NumPy FP32 reference.
"""

from __future__ import annotations

import functools
import http.client
import json
import math
import os
import re
import socket
import struct
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

AUGUR_FEAT_DIM = 64
AUGUR_HIDDEN_DIM = 32
AUGUR_OUT_DIM = 8
EMBED_DIM = 512
EMBED_PROJ_DIM = 16

AUGUR_OUTPUT_NAMES: tuple[str, ...] = (
    "tier_compact",
    "tier_flagship",
    "tier_coding",
    "len_short",
    "len_medium",
    "len_long",
    "need_dflash2",
    "kv_sticky_bonus",
)
TIER_NAMES: tuple[str, ...] = ("compact", "flagship", "coding")
LENGTH_BUCKETS: tuple[str, ...] = ("short", "medium", "long")

AUGUR_DFC_MODEL_SCRIPT = (
    "model_optimization_flavor(compression_level=0)\n"
    "model_optimization_config(calibration, batch_size=64, calibset_size=1024)\n"
    "quantization_param([input_layer1], precision_mode=a16_w16)\n"
    "quantization_param({conv*}, precision_mode=a16_w16)\n"
)

# Binary Unix-socket protocol matching hailo_hub_core.cpp.
CMD_LIST = 0
CMD_INFER = 1
CMD_WHISPER = 2
CMD_LOAD = 3
CMD_INFER_BATCH = 5
REQ_HDR = struct.Struct("<BHI")
RESP_HDR = struct.Struct("<BII")
_MAX_HUB_RESP_BYTES = 64 * 1024 * 1024

_CODE_PATTERNS = re.compile(
    r"\b("
    r"def|class|function|const|let|var|struct|enum|impl|fn|trait|pub|async|await|"
    r"import|from|return|pytest|unittest|traceback|segfault|exception|compile|compiler|"
    r"refactor|debug|patch|git|diff|sql|migration|regex|kernel|cuda|vulkan|metal|"
    r"rust|python|typescript|javascript|golang|bash|shell|curl|docker|kubernetes|"
    r"buffer|socket|mutex|lock-free|cli|parser|benchmark|ci|test|bug|fix|code|script|"
    r"c\+\+|cpp|json|yaml|http|api|endpoint|malloc|pointer|thread|race"
    r")\b",
    re.IGNORECASE,
)
_FLAGSHIP_PATTERNS = re.compile(
    r"\b("
    r"analyze|analysis|trade-?offs?|consensus|protocol|protocols|prove|proof|theorem|"
    r"derive|derivation|liveness|safety|synchrony|partition|partitions|architecture|"
    r"architectural|distributed|multi-?region|compare|comparing|comparison|design|"
    r"strategy|strategic|strategies|roadmap|synthesize|synthesis|root cause|converge|"
    r"converges|convergence|complexity|equation|integral|probability|gradient|convex|"
    r"lipschitz|evaluate|evaluation|fault tolerance|backpressure|cascading|tail latency|"
    r"memory bandwidth|step by step|in depth|explain why|reflect|mathematical|formal"
    r")\b",
    re.IGNORECASE,
)
_COMPACT_PATTERNS = re.compile(
    r"\b("
    r"what is|who is|where is|when did|how many|capital of|convert|fahrenheit|celsius|"
    r"translate|summarize|summary|one sentence|quick|hi|hello|hey|thanks|list three|"
    r"rewrite|polite|concise|short|brief|define|definition|recipe|dinner|ideas|"
    r"time zone|weather|simple|tl;?dr"
    r")\b",
    re.IGNORECASE,
)
_CODE_PUNCT_RE = re.compile(r"[{}\[\]();<>]|->|=>|::|==|!=|//|/\*|\*/|```")
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")
_TURN_MARKER_RE = re.compile(r"(?:^|\n)\s*(?:user|assistant|system|human|ai)\s*:", re.IGNORECASE)


@functools.lru_cache(maxsize=1)
def _embedding_projection_matrix() -> np.ndarray:
    """Deterministic orthonormal (512, 16) projection scaled for crisp a16_w16 range."""
    rng = np.random.default_rng(2026123104)
    raw = rng.normal(0.0, 1.0, (EMBED_DIM, EMBED_PROJ_DIM)).astype(np.float64)
    q, _ = np.linalg.qr(raw, mode="reduced")  # (512, 16), unit-norm orthogonal columns
    # Scale by sqrt(EMBED_PROJ_DIM) so projected coordinates of a unit 512-d vector stay ~O(0.2).
    return (q * math.sqrt(EMBED_PROJ_DIM)).astype(np.float32)


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32, copy=False)


def _project_embedding(embedding: Sequence[float] | np.ndarray | None) -> np.ndarray:
    if embedding is None:
        return np.zeros(EMBED_PROJ_DIM, dtype=np.float32)
    vec = _l2_normalize(np.asarray(embedding, dtype=np.float32))
    if vec.size == 0:
        return np.zeros(EMBED_PROJ_DIM, dtype=np.float32)
    if vec.size == EMBED_DIM:
        proj = vec @ _embedding_projection_matrix()
    elif vec.size > EMBED_DIM:
        proj = vec[:EMBED_DIM] @ _embedding_projection_matrix()
    else:
        padded = np.zeros(EMBED_DIM, dtype=np.float32)
        padded[: vec.size] = vec
        proj = padded @ _embedding_projection_matrix()
    return np.clip(proj, -2.0, 2.0).astype(np.float32)


def _normalize_queue_depths(queue_depths: Mapping[str, float | int] | Sequence[float | int] | None) -> list[float]:
    if queue_depths is None:
        return []
    vals = [queue_depths[k] for k in sorted(queue_depths)] if isinstance(queue_depths, Mapping) else list(queue_depths)
    out: list[float] = []
    for v in vals:
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            fv = 0.0
        out.append(min(1.0, fv / 8.0))
    return out


def featurize_prompt_for_augur(
    prompt: str,
    *,
    embedding: Sequence[float] | np.ndarray | None = None,
    prefix_sim: float = 0.0,
    queue_depths: Mapping[str, float | int] | Sequence[float | int] | None = None,
    context_tokens: int = 0,
) -> np.ndarray:
    """Build strictly causal (64,) float32 feature vector for the Augur cost model.

    Feature layout:
      - ``0..15``:  Lexical, structural, coding/reasoning/compact markers, length & turn depth.
      - ``16..31``: Top-16 deterministic orthonormal projected TinyCLIP semantic components.
      - ``32..39``: Warm KV-prefix cosine similarity & context-length interactions.
      - ``40..55``: Fleet queue depths & saturation/imbalance statistics.
      - ``56..63``: Domain contrast, vocabulary complexity, and bias anchor.
    """
    text = prompt if isinstance(prompt, str) else str(prompt or "")
    char_len = len(text)
    words = text.split()
    word_count = len(words)
    line_count = text.count("\n") + (1 if text else 0)
    code_fences = text.count("```") // 2

    code_hits = len(_CODE_PATTERNS.findall(text))
    flagship_hits = len(_FLAGSHIP_PATTERNS.findall(text))
    compact_hits = len(_COMPACT_PATTERNS.findall(text))
    punct_hits = len(_CODE_PUNCT_RE.findall(text))
    digit_chars = sum(1 for ch in text if ch.isdigit())
    acronyms = len(_ACRONYM_RE.findall(text))
    turn_markers = len(_TURN_MARKER_RE.findall(text))
    paragraphs = max(1, len([p for p in text.split("\n\n") if p.strip()]))
    turn_depth = max(1, turn_markers if turn_markers > 0 else paragraphs)

    ctx = max(0, int(context_tokens))
    sim = float(prefix_sim) if math.isfinite(float(prefix_sim)) else 0.0
    sim = max(-1.0, min(1.0, sim))

    code_score = min(1.0, code_hits / 3.0)
    punct_density = min(1.0, punct_hits / max(1.0, word_count * 0.6))
    flagship_score = min(1.0, flagship_hits / 3.0)
    compact_score = min(1.0, compact_hits / 2.0)

    is_short = 1.0 if (word_count <= 24 and ctx < 512) else 0.0
    is_long = 1.0 if (word_count > 120 or ctx >= 4096) else 0.0
    is_medium = 1.0 if (not is_short and not is_long) else 0.0

    feat = np.zeros(AUGUR_FEAT_DIM, dtype=np.float32)

    # 0..15: lexical / structural / length / turn signals.
    feat[0] = min(2.0, math.log1p(char_len) / 8.0)
    feat[1] = min(2.0, math.log1p(word_count) / 6.0)
    feat[2] = min(1.0, line_count / 32.0)
    feat[3] = min(1.0, code_fences / 2.0)
    feat[4] = code_score
    feat[5] = punct_density
    feat[6] = flagship_score
    feat[7] = compact_score
    feat[8] = min(1.0, text.count("?") / 3.0)
    feat[9] = min(1.0, (digit_chars / max(1, char_len)) * 8.0)
    feat[10] = min(1.0, acronyms / 6.0)
    feat[11] = min(1.0, turn_depth / 8.0)
    feat[12] = min(2.0, math.log1p(ctx) / 12.0)
    feat[13] = is_short
    feat[14] = is_medium
    feat[15] = is_long

    # 16..31: projected semantic embedding components.
    has_emb = embedding is not None and np.asarray(embedding).size > 0
    if has_emb:
        feat[16:32] = _project_embedding(embedding)

    # 32..39: warm KV-prefix similarity & context signals.
    feat[32] = sim
    feat[33] = max(0.0, sim)
    feat[34] = max(0.0, (sim - 0.70) / 0.30)
    feat[35] = max(0.0, (sim - 0.85) / 0.15)
    feat[36] = 1.0 if has_emb else 0.0
    feat[37] = max(0.0, sim) * min(1.0, math.log1p(ctx) / 10.0)
    feat[38] = 1.0 if ctx >= 2048 else 0.0
    feat[39] = min(1.0, ctx / 32768.0)

    # 40..55: fleet queue pressures.
    q = _normalize_queue_depths(queue_depths)
    for idx, qv in enumerate(q[:8]):
        feat[40 + idx] = qv
    if q:
        q_mean = sum(q) / len(q)
        q_max = max(q)
        q_min = min(q)
        feat[48] = q_mean
        feat[49] = q_max
        feat[50] = q_min
        feat[51] = q_max - q_min
        feat[52] = sum(1 for v in q if v >= 0.25) / len(q)
        feat[53] = 1.0 if q_min == 0.0 else 0.0
        feat[54] = min(1.0, len(q) / 8.0)
        feat[55] = max(0.0, sim) * (1.0 - q_min)
    else:
        feat[53] = 1.0
        feat[55] = max(0.0, sim)

    # 56..63: domain contrasts, vocabulary complexity, and bias anchor.
    avg_word_len = (sum(len(w) for w in words) / word_count) if word_count else 0.0
    unique_ratio = (len({w.lower() for w in words}) / word_count) if word_count else 0.0
    feat[56] = code_score - compact_score
    feat[57] = flagship_score - compact_score
    feat[58] = code_score - flagship_score
    feat[59] = min(1.0, avg_word_len / 10.0)
    feat[60] = min(1.0, unique_ratio)
    feat[61] = 1.0 if (code_fences > 0 or punct_density > 0.35) else 0.0
    feat[62] = max(0.0, min(1.0, (word_count / 60.0) + 0.5 * flagship_score + 0.5 * code_score))
    feat[63] = 1.0
    return feat


@dataclass(frozen=True)
class AugurWeights:
    """Parameters for the 2-layer Conv 1x1 Augur cost MLP (64 -> 32 -> 8)."""

    w1: np.ndarray  # (32, 64, 1, 1) float32
    b1: np.ndarray  # (32,) float32
    w2: np.ndarray  # (8, 32, 1, 1) float32
    b2: np.ndarray  # (8,) float32

    def __post_init__(self) -> None:
        if self.w1.shape != (AUGUR_HIDDEN_DIM, AUGUR_FEAT_DIM, 1, 1):
            raise ValueError(f"w1 must have shape {(AUGUR_HIDDEN_DIM, AUGUR_FEAT_DIM, 1, 1)}, got {self.w1.shape}")
        if self.b1.shape != (AUGUR_HIDDEN_DIM,):
            raise ValueError(f"b1 must have shape {(AUGUR_HIDDEN_DIM,)}, got {self.b1.shape}")
        if self.w2.shape != (AUGUR_OUT_DIM, AUGUR_HIDDEN_DIM, 1, 1):
            raise ValueError(f"w2 must have shape {(AUGUR_OUT_DIM, AUGUR_HIDDEN_DIM, 1, 1)}, got {self.w2.shape}")
        if self.b2.shape != (AUGUR_OUT_DIM,):
            raise ValueError(f"b2 must have shape {(AUGUR_OUT_DIM,)}, got {self.b2.shape}")


def augur_cost_reference(features: np.ndarray, weights: AugurWeights) -> np.ndarray:
    """Pure NumPy FP32 reference for Conv1x1(64->32) + ReLU + Conv1x1(32->8).

    Accepts ``(64,)``, ``(N, 64)``, or NHWC ``(N, 1, 1, 64)`` and returns the
    corresponding shape with trailing dimension ``8``.
    """
    arr = np.asarray(features, dtype=np.float32)
    orig_shape = arr.shape
    if arr.ndim == 1:
        if arr.shape != (AUGUR_FEAT_DIM,):
            raise ValueError(f"expected shape ({AUGUR_FEAT_DIM},), got {arr.shape}")
        x = arr[None, :]
    elif arr.ndim == 2:
        if arr.shape[1] != AUGUR_FEAT_DIM:
            raise ValueError(f"expected shape (N, {AUGUR_FEAT_DIM}), got {arr.shape}")
        x = arr
    elif arr.ndim == 4 and arr.shape[1:] == (1, 1, AUGUR_FEAT_DIM):
        x = arr.reshape(arr.shape[0], AUGUR_FEAT_DIM)
    else:
        raise ValueError(f"unsupported augur feature shape {arr.shape}")

    w1 = weights.w1[:, :, 0, 0]  # (32, 64)
    w2 = weights.w2[:, :, 0, 0]  # (8, 32)
    h1 = np.maximum(x @ w1.T + weights.b1, 0.0)
    out = (h1 @ w2.T + weights.b2).astype(np.float32)

    if len(orig_shape) == 1:
        return out[0]
    if len(orig_shape) == 4:
        return out.reshape(orig_shape[0], 1, 1, AUGUR_OUT_DIM)
    return out


_CALIB_PROMPTS: dict[str, tuple[str, ...]] = {
    "compact": (
        "What is the capital of France?",
        "Convert 72 degrees Fahrenheit to Celsius.",
        "Hi, give me a one sentence summary of what a Unix socket is.",
        "Rewrite this short email to sound polite and concise.",
        "List three quick dinner ideas with chicken and rice.",
        "What time zone is Tokyo in?",
        "Define photosynthesis in one short sentence.",
        "Quick question: how many ounces are in a pound?",
    ),
    "flagship": (
        "Analyze the trade-offs of distributed consensus protocols and prove liveness under partial synchrony.",
        "Derive the mathematical proof for why gradient descent converges on convex Lipschitz objectives step by step.",
        "Design a multi-region system architecture comparing memory bandwidth, tail latency, and fault tolerance.",
        "Synthesize the architectural root cause of cascading retries and evaluate backpressure strategies in depth.",
        (
            "Compare Raft and Paxos safety proofs under asynchronous network partitions "
            "and explain why leader leases fail."
        ),
        (
            "Evaluate strategic roadmap trade-offs for KV-cache compression versus "
            "speculative decoding across heterogeneous nodes."
        ),
        "Explain why attention sink tokens stabilize long-context perplexity and derive the variance bound.",
        (
            "Design a fault-tolerant storage replication protocol and analyze recovery "
            "complexity under correlated failures."
        ),
    ),
    "coding": (
        (
            "```python\ndef ring_push(buf, x):\n    return buf.append(x)\n```\n"
            "Debug this Python traceback and write pytest tests."
        ),
        "Implement a C++17 lock-free ring buffer and fix the race condition in this unit test.",
        "Refactor this SQL migration script, inspect the git diff, and patch the failing CI check.",
        "Write a Rust CLI parser that decodes binary frames over a Unix domain socket and benchmarks with curl.",
        "Fix the segmentation fault in the CUDA kernel and optimize coalesced global memory reads.",
        "```bash\ncurl -s http://localhost:8080/health | jq .\n```\nDebug why this Docker endpoint returns HTTP 502.",
        "Write a TypeScript async queue with bounded concurrency and unit tests for timeout exceptions.",
        "Patch the Python regex parser bug causing catastrophic backtracking on malformed JSON payloads.",
    ),
}


def _target_logits_for_features(x: np.ndarray) -> np.ndarray:
    """Supervised smooth target logits for all 8 Augur heads given feature matrix (N, 64)."""
    word_scale = x[:, 1]
    code_fence = x[:, 3]
    code_kw = x[:, 4]
    code_punct = x[:, 5]
    flagship_kw = x[:, 6]
    compact_kw = x[:, 7]
    is_short = x[:, 13]
    is_med = x[:, 14]
    is_long = x[:, 15]
    prefix_sim = x[:, 33]
    sim_hinge = x[:, 34]
    ctx_dflash = x[:, 38]
    ctx_frac = x[:, 39]
    q_max = x[:, 49]
    q_min = x[:, 50]
    avg_wlen = x[:, 59]
    hard_code = x[:, 61]

    code_sig = 1.9 * code_kw + 1.1 * code_fence + 0.9 * code_punct + 0.7 * hard_code
    flagship_sig = 2.0 * flagship_kw + 0.55 * avg_wlen + 0.45 * ctx_dflash + 0.35 * word_scale
    compact_sig = 1.8 * compact_kw + 1.2 * is_short - 1.2 * code_kw - 1.2 * flagship_kw - 0.8 * hard_code

    y = np.zeros((x.shape[0], AUGUR_OUT_DIM), dtype=np.float32)
    y[:, 0] = compact_sig - 0.45 * flagship_sig - 0.55 * code_sig
    y[:, 1] = flagship_sig - 0.45 * compact_sig - 0.50 * code_sig
    y[:, 2] = code_sig - 0.40 * compact_sig - 0.45 * flagship_sig
    y[:, 3] = 2.2 * is_short - 0.9 * is_med - 1.4 * is_long
    y[:, 4] = 2.0 * is_med - 0.9 * is_short - 0.9 * is_long
    y[:, 5] = 2.2 * is_long - 1.2 * is_short - 0.8 * is_med + 0.5 * ctx_frac
    y[:, 6] = 1.8 * ctx_dflash + 1.4 * is_long + 0.8 * flagship_kw + 0.5 * code_kw - 1.4 * is_short - 0.35
    y[:, 7] = 2.6 * sim_hinge + 0.6 * prefix_sim - 0.9 * q_max + 0.3 * (1.0 - q_min) - 0.55
    return np.clip(y, -4.0, 4.0).astype(np.float32)


def generate_augur_calibration(n_samples: int = 1024, *, seed: int = 20261231) -> np.ndarray:
    """Generate deterministic ``(n_samples, 1, 1, 64)`` NHWC float32 calibration data."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    rng = np.random.default_rng(seed)
    tiers = TIER_NAMES
    rows = np.zeros((n_samples, AUGUR_FEAT_DIM), dtype=np.float32)

    for i in range(n_samples):
        tier = tiers[i % len(tiers)]
        prompts = _CALIB_PROMPTS[tier]
        base_prompt = prompts[(i // len(tiers)) % len(prompts)]

        # Vary length and phrasing diversity deterministically.
        variant = i % 5
        if variant == 1 and tier != "compact":
            prompt = f"{base_prompt}\nUser: Also consider memory pressure and edge cases."
        elif variant == 2 and tier == "coding":
            prompt = f"```python\nfor i in range(n):\n    acc += buf[i]\n```\n{base_prompt}"
        elif variant == 3 and tier == "flagship":
            prompt = f"System: Think carefully.\nUser: {base_prompt} Provide a complete derivation."
        else:
            prompt = base_prompt

        if tier == "compact":
            ctx = int(rng.choice([16, 32, 64, 128, 256, 384, 768]))
        elif tier == "flagship":
            ctx = int(rng.choice([512, 1024, 2048, 4096, 8192, 16384]))
        else:
            ctx = int(rng.choice([256, 512, 1024, 2048, 4096, 8192]))

        # Include both embedding-present and CPU-fallback (embedding=None) rows.
        emb: np.ndarray | None
        if i % 4 == 0:
            emb = None
        else:
            raw_emb = rng.normal(0.0, 1.0, EMBED_DIM).astype(np.float32)
            emb = raw_emb / max(1e-6, float(np.linalg.norm(raw_emb)))

        prefix_sim = float(rng.uniform(0.0, 0.99)) if (i % 3 != 0) else 0.0
        n_q = int(rng.integers(0, 6))
        queues = [int(rng.integers(0, 9)) for _ in range(n_q)] if n_q > 0 else None

        feat = featurize_prompt_for_augur(
            prompt,
            embedding=emb,
            prefix_sim=prefix_sim,
            queue_depths=queues,
            context_tokens=ctx,
        )
        # Small bounded jitter on continuous dims so DFC quantization covers smooth manifolds.
        if i >= len(tiers) * 8:
            jitter = rng.normal(0.0, 0.02, AUGUR_FEAT_DIM).astype(np.float32)
            jitter[13:16] = 0.0
            jitter[36] = 0.0
            jitter[38] = 0.0
            jitter[61] = 0.0
            jitter[63] = 0.0
            feat = np.clip(feat + jitter, -2.5, 2.5).astype(np.float32)
            feat[63] = 1.0
        rows[i] = feat

    return rows.reshape(n_samples, 1, 1, AUGUR_FEAT_DIM)


@functools.lru_cache(maxsize=1)
def _build_default_augur_weights() -> AugurWeights:
    """Fit a well-conditioned 64->32->8 Conv1x1 MLP for a16_w16 Hailo-10H execution."""
    calib = generate_augur_calibration(n_samples=1024, seed=20261231)
    x = calib.reshape(-1, AUGUR_FEAT_DIM)
    y = _target_logits_for_features(x)

    rng = np.random.default_rng(2026123199)
    w1 = np.zeros((AUGUR_HIDDEN_DIM, AUGUR_FEAT_DIM), dtype=np.float32)
    b1 = np.full(AUGUR_HIDDEN_DIM, 0.25, dtype=np.float32)

    # First 20 hidden units encode direct positive/negative feature bases so the
    # ReLU layer preserves linear separability cleanly with gentle weight scales.
    basis_specs: tuple[tuple[int, float, float], ...] = (
        (1, 0.8, 0.2),   # word_scale
        (3, 1.0, 0.1),   # code_fence
        (4, 1.0, 0.1),   # code_kw
        (5, 1.0, 0.1),   # code_punct
        (6, 1.0, 0.1),   # flagship_kw
        (7, 1.0, 0.1),   # compact_kw
        (12, 0.8, 0.1),  # log_ctx
        (13, 1.0, 0.1),  # is_short
        (14, 1.0, 0.1),  # is_medium
        (15, 1.0, 0.1),  # is_long
        (33, 1.0, 0.1),  # prefix_sim+
        (34, 1.0, 0.1),  # sim_hinge
        (38, 1.0, 0.1),  # ctx_dflash
        (39, 1.0, 0.1),  # ctx_frac
        (49, 1.0, 0.1),  # q_max
        (50, 1.0, 0.1),  # q_min
        (56, 0.8, 0.8),  # code - compact
        (57, 0.8, 0.8),  # flagship - compact
        (59, 1.0, 0.1),  # avg_word_len
        (61, 1.0, 0.1),  # hard_code
    )
    for row_idx, (col_idx, scale, bias) in enumerate(basis_specs):
        w1[row_idx, col_idx] = scale
        b1[row_idx] = bias

    # Remaining 12 hidden units mix interactions (including semantic embedding dims)
    # with small bounded weights for smooth generalization and tight a16_w16 parity.
    w1[20:, :] = rng.normal(0.0, 0.08, (AUGUR_HIDDEN_DIM - 20, AUGUR_FEAT_DIM)).astype(np.float32)
    b1[20:] = 0.25

    h1 = np.maximum(x @ w1.T + b1, 0.0)
    aug = np.concatenate([h1, np.ones((len(h1), 1), dtype=np.float32)], axis=1)
    gram = aug.T @ aug + 0.5 * np.eye(aug.shape[1], dtype=np.float32)
    sol = np.linalg.solve(gram, aug.T @ y).astype(np.float32)  # (33, 8)
    w2 = sol[:AUGUR_HIDDEN_DIM, :].T.copy()  # (8, 32)
    b2 = sol[AUGUR_HIDDEN_DIM, :].copy()  # (8,)

    return AugurWeights(
        w1=w1[:, :, None, None].copy(),
        b1=b1.copy(),
        w2=w2[:, :, None, None].copy(),
        b2=b2.copy(),
    )


def default_augur_weights() -> AugurWeights:
    """Return the deterministic default Augur 64->32->8 Conv1x1 weights."""
    return _build_default_augur_weights()


def export_augur_cost_onnx(path: str | Path, weights: AugurWeights | None = None) -> Path:
    """Export the 64->32->8 Conv1x1 Augur cost MLP as opset-13, ir_version=8 ONNX."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    w = weights or default_augur_weights()
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    in_edge = helper.make_tensor_value_info("augur_features", TensorProto.FLOAT, [1, AUGUR_FEAT_DIM, 1, 1])
    out_edge = helper.make_tensor_value_info("augur_logits", TensorProto.FLOAT, [1, AUGUR_OUT_DIM, 1, 1])
    inits = [
        numpy_helper.from_array(np.ascontiguousarray(w.w1, dtype=np.float32), "w1"),
        numpy_helper.from_array(np.ascontiguousarray(w.b1, dtype=np.float32), "b1"),
        numpy_helper.from_array(np.ascontiguousarray(w.w2, dtype=np.float32), "w2"),
        numpy_helper.from_array(np.ascontiguousarray(w.b2, dtype=np.float32), "b2"),
    ]
    nodes = [
        helper.make_node("Conv", ["augur_features", "w1", "b1"], ["c1"], kernel_shape=[1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("Conv", ["r1", "w2", "b2"], ["augur_logits"], kernel_shape=[1, 1]),
    ]
    graph = helper.make_graph(nodes, "augur_cost", [in_edge], [out_edge], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, os.fspath(out_path))
    return out_path


def validate_augur_cost_onnx(
    onnx_path: str | Path,
    weights: AugurWeights | None = None,
    sample_nhwc: np.ndarray | None = None,
    *,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Validate ``augur_cost.onnx`` with ``onnx.checker`` and ORT FP32 parity."""
    import onnx

    w = weights or default_augur_weights()
    path = Path(onnx_path)
    model = onnx.load(os.fspath(path))
    onnx.checker.check_model(model, full_check=True)

    samples = generate_augur_calibration(n_samples=8) if sample_nhwc is None else np.asarray(sample_nhwc, np.float32)
    if samples.ndim == 1:
        samples = samples.reshape(1, 1, 1, AUGUR_FEAT_DIM)
    elif samples.ndim == 2:
        samples = samples.reshape(samples.shape[0], 1, 1, AUGUR_FEAT_DIM)

    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(os.fspath(path), providers=["CPUExecutionProvider"])
        evaluator = f"onnxruntime-{ort.__version__}"

        def _run(x_nchw: np.ndarray) -> np.ndarray:
            return np.asarray(sess.run(None, {"augur_features": x_nchw})[0], dtype=np.float32)
    except ImportError:
        from onnx.reference import ReferenceEvaluator

        ref_eval = ReferenceEvaluator(os.fspath(path))
        evaluator = "onnx-reference"

        def _run(x_nchw: np.ndarray) -> np.ndarray:
            (out,) = ref_eval.run(None, {"augur_features": x_nchw})
            return np.asarray(out, dtype=np.float32)

    errs: list[float] = []
    for row in samples:
        x_nchw = np.transpose(row[None, :, :, :], (0, 3, 1, 2)).astype(np.float32, copy=False)
        actual = _run(x_nchw).reshape(AUGUR_OUT_DIM)
        expected = augur_cost_reference(row[0, 0], w)
        if not np.isfinite(actual).all():
            raise ValueError(f"non-finite ONNX output for {path.name}")
        errs.append(float(np.max(np.abs(actual - expected))))

    max_err = max(errs) if errs else 0.0
    mean_err = (sum(errs) / len(errs)) if errs else 0.0
    passed = max_err <= atol
    if not passed:
        raise ValueError(f"ONNX FP32 parity failed for {path.name}: max_abs_err={max_err:.6g} > {atol}")
    return {
        "evaluator": evaluator,
        "samples": len(errs),
        "max_abs_err": max_err,
        "mean_abs_err": mean_err,
        "passed": passed,
    }


def compile_augur_cost_hef(
    onnx_path: str | Path,
    calib: np.ndarray | str | Path,
    out_hef: str | Path,
    *,
    hw_arch: str = "hailo10h",
    model_name: str = "augur_cost",
    model_script: str = AUGUR_DFC_MODEL_SCRIPT,
) -> dict[str, Any]:
    """Compile ``augur_cost.onnx`` to a Hailo-10H ``a16_w16`` HEF via Hailo DFC."""
    from hailo_sdk_client import ClientRunner

    onnx_file = Path(onnx_path)
    out_file = Path(out_hef)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    calib_arr = np.load(calib) if isinstance(calib, (str, Path)) else np.asarray(calib)
    calib_arr = np.ascontiguousarray(calib_arr, dtype=np.float32)
    if calib_arr.ndim == 2 and calib_arr.shape[1] == AUGUR_FEAT_DIM:
        calib_arr = calib_arr.reshape(-1, 1, 1, AUGUR_FEAT_DIM)
    if calib_arr.ndim != 4 or calib_arr.shape[1:] != (1, 1, AUGUR_FEAT_DIM):
        raise ValueError(f"calibration array must have shape (N, 1, 1, {AUGUR_FEAT_DIM}), got {calib_arr.shape}")

    runner = ClientRunner(hw_arch=hw_arch)
    runner.translate_onnx_model(os.fspath(onnx_file), model_name)
    runner.load_model_script(model_script)
    runner.optimize(calib_arr)
    hef_bytes = bytes(runner.compile())
    out_file.write_bytes(hef_bytes)

    return {
        "model_name": model_name,
        "hw_arch": hw_arch,
        "precision": "a16_w16",
        "calib_samples": int(calib_arr.shape[0]),
        "hef_path": os.fspath(out_file),
        "hef_bytes": len(hef_bytes),
        "hef_sha256": sha256(hef_bytes).hexdigest(),
    }


@dataclass(frozen=True)
class PrefixMatch:
    """Warm semantic KV-prefix match returned by :class:`SemanticPrefixCache`."""

    backend: str
    similarity: float
    key: str
    prompt_tokens: int


@dataclass
class _PrefixEntry:
    backend: str
    embedding: np.ndarray
    key: str
    prompt_tokens: int
    seq: int = 0
    namespace: str = "tinyclip"


class SemanticPrefixCache:
    """Bounded LRU cosine-similarity cache of recent per-backend prompt embeddings."""

    def __init__(
        self,
        *,
        max_entries: int = 256,
        similarity_threshold: float = 0.72,
    ) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        if not -1.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be in [-1, 1]")
        self.max_entries = max_entries
        self.similarity_threshold = similarity_threshold
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, _PrefixEntry] = OrderedDict()
        self._seq = 0
        self.records = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def record(
        self,
        backend: str,
        embedding: Sequence[float] | np.ndarray,
        *,
        key: str | None = None,
        prompt_tokens: int = 0,
        namespace: str = "tinyclip",
    ) -> str:
        """Insert or refresh a backend's prompt embedding, evicting LRU over cap."""
        unit = _l2_normalize(np.asarray(embedding, dtype=np.float32))
        if unit.size == 0 or float(np.linalg.norm(unit)) <= 1e-12:
            return ""
        ns = str(namespace or "").strip().lower() or "tinyclip"
        with self._lock:
            self._seq += 1
            entry_key = (key if ns == "tinyclip" else f"{ns}\x00{key}") if key else f"{ns}:{backend}#{self._seq}"
            self._entries[entry_key] = _PrefixEntry(
                backend=backend,
                embedding=unit,
                key=entry_key,
                prompt_tokens=max(0, int(prompt_tokens)),
                seq=self._seq,
                namespace=ns,
            )
            self._entries.move_to_end(entry_key)
            self.records += 1
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self.evictions += 1
            return entry_key

    def best_match(
        self,
        embedding: Sequence[float] | np.ndarray | None,
        *,
        allowed_backends: Collection[str] | None = None,
        namespace: str | None = None,
    ) -> PrefixMatch | None:
        """Return the highest-cosine entry regardless of threshold (no hit/miss side effects)."""
        if embedding is None:
            return None
        query = _l2_normalize(np.asarray(embedding, dtype=np.float32))
        if query.size == 0 or float(np.linalg.norm(query)) <= 1e-12:
            return None
        allowed = set(allowed_backends) if allowed_backends is not None else None
        ns = str(namespace).strip().lower() if namespace is not None else None
        best_key: str | None = None
        best_entry: _PrefixEntry | None = None
        best_sim = -math.inf
        best_seq = -1
        with self._lock:
            for k, entry in self._entries.items():
                if ns is not None and entry.namespace != ns:
                    continue
                if allowed is not None and entry.backend not in allowed:
                    continue
                if entry.embedding.shape != query.shape:
                    continue
                sim = float(np.dot(query, entry.embedding))
                if (sim, entry.seq) > (best_sim, best_seq):
                    best_sim = sim
                    best_seq = entry.seq
                    best_key = k
                    best_entry = entry
            if best_entry is None or best_key is None:
                return None
            return PrefixMatch(
                backend=best_entry.backend,
                similarity=max(-1.0, min(1.0, best_sim)),
                key=best_key,
                prompt_tokens=best_entry.prompt_tokens,
            )

    def lookup(
        self,
        embedding: Sequence[float] | np.ndarray | None,
        *,
        allowed_backends: Collection[str] | None = None,
        min_similarity: float | None = None,
        namespace: str | None = None,
    ) -> PrefixMatch | None:
        """Find the warmest semantic match at or above ``similarity_threshold``."""
        thresh = self.similarity_threshold if min_similarity is None else min_similarity
        with self._lock:
            match = self.best_match(embedding, allowed_backends=allowed_backends, namespace=namespace)
            if match is None or match.similarity < thresh:
                self.misses += 1
                return None
            if match.key in self._entries:
                self._entries.move_to_end(match.key)
            self.hits += 1
            return match

    def stats(self) -> dict[str, Any]:
        with self._lock:
            backends: dict[str, int] = {}
            for entry in self._entries.values():
                backends[entry.backend] = backends.get(entry.backend, 0) + 1
            lookups = self.hits + self.misses
            return {
                "entries": len(self._entries),
                "max_entries": self.max_entries,
                "records": self.records,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "hit_rate": round(self.hits / lookups, 4) if lookups else None,
                "backends": backends,
            }


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    if n == 0:
        return b""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(view[got:])
        if r == 0:
            raise ConnectionError("hailo-hub socket closed unexpectedly")
        got += r
    return bytes(buf)


class HailoHubSocketError(RuntimeError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"hailo-hub error status={status}: {message}")
        self.status = status
        self.message = message


def _is_unsupported_batch_error(exc: HailoHubSocketError) -> bool:
    if exc.status != 1:
        return False
    msg = exc.message.lower()
    return any(
        tok in msg
        for tok in (
            "unknown cmd",
            "unsupported cmd",
            "unsupported command",
            "invalid cmd",
            "invalid command",
            "bad cmd",
        )
    )


class HailoHubSocketClient:
    """Lock-guarded persistent Unix-domain client for ``hailo_hub_core``.

    Reuses a single keep-alive ``AF_UNIX`` connection across threads and
    requests, transparently reconnecting once when a reused socket hits
    EOF/reset (supporting both keep-alive and 1-shot servers).
    """

    def __init__(self, sock_path: str = "/tmp/hailo-hub.sock", timeout_s: float = 2.0) -> None:
        self.sock_path = sock_path
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self._batch_supported = True

    def _connect_locked(self) -> socket.socket:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout_s)
        try:
            sock.connect(self.sock_path)
        except BaseException:
            with suppress(OSError):
                sock.close()
            raise
        self._sock = sock
        return sock

    def _close_locked(self) -> None:
        sock = self._sock
        self._sock = None
        if sock is not None:
            with suppress(OSError):
                sock.close()

    def close(self) -> None:
        with self._lock:
            self._close_locked()
            self._batch_supported = True

    def _call(self, cmd: int, name: str = "", payload: bytes = b"") -> tuple[bytes, int]:
        name_b = name.encode("utf-8")
        frame = REQ_HDR.pack(cmd, len(name_b), len(payload)) + name_b
        with self._lock:
            for attempt in range(2):
                reused = self._sock is not None
                try:
                    sock = self._sock if reused else self._connect_locked()
                    sock.sendall(frame)
                    if payload:
                        sock.sendall(payload)
                    hdr = _recv_exact(sock, RESP_HDR.size)
                    status, out_len, infer_us = RESP_HDR.unpack(hdr)
                    if out_len > _MAX_HUB_RESP_BYTES:
                        self._close_locked()
                        raise ValueError(f"hailo-hub response too large: {out_len} bytes")
                    data = _recv_exact(sock, out_len)
                    if status != 0:
                        raise HailoHubSocketError(status, data.decode("utf-8", errors="replace"))
                    return data, infer_us
                except HailoHubSocketError:
                    raise
                except TimeoutError:
                    self._close_locked()
                    raise
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, ConnectionError, EOFError):
                    self._close_locked()
                    if not reused or attempt == 1:
                        raise
                except OSError:
                    self._close_locked()
                    raise
            raise ConnectionError("hailo-hub socket call failed")

    def list_slots(self) -> dict[str, Any]:
        data, _ = self._call(CMD_LIST)
        return json.loads(data.decode("utf-8"))

    def infer(self, slot: str, raw_input: bytes) -> tuple[bytes, int]:
        return self._call(CMD_INFER, slot, raw_input)

    def infer_batch(self, slot: str, inputs: Sequence[bytes]) -> tuple[list[bytes], int]:
        """Run ``CMD_INFER_BATCH`` (cmd=5) for >1 inputs, falling back to sequential ``CMD_INFER``."""
        items = list(inputs)
        if not items:
            return [], 0
        if len(items) == 1:
            raw, infer_us = self.infer(slot, items[0])
            return [raw], infer_us

        with self._lock:
            try_batch = self._batch_supported

        if try_batch:
            payload = struct.pack("<I", len(items)) + b"".join(items)
            try:
                raw_all, total_us = self._call(CMD_INFER_BATCH, slot, payload)
            except HailoHubSocketError as exc:
                if not _is_unsupported_batch_error(exc):
                    raise
                with self._lock:
                    self._batch_supported = False
            else:
                if len(raw_all) == 0 or (len(raw_all) % len(items)) != 0:
                    raise ValueError(
                        f"CMD_INFER_BATCH output length {len(raw_all)} incompatible with batch size {len(items)}"
                    )
                stride = len(raw_all) // len(items)
                return [raw_all[i * stride : (i + 1) * stride] for i in range(len(items))], total_us

        outputs: list[bytes] = []
        total_us = 0
        for item in items:
            raw, infer_us = self.infer(slot, item)
            outputs.append(raw)
            total_us += int(infer_us)
        return outputs, total_us

    def load_slot(self, slot: str, hef_path: str, in_fmt: str = "float32", out_fmt: str = "float32") -> dict[str, Any]:
        spec = f"{hef_path}|{in_fmt}|{out_fmt}".encode()
        data, _ = self._call(CMD_LOAD, slot, spec)
        return json.loads(data.decode("utf-8"))


@dataclass(frozen=True)
class RouteDecision:
    """Routing decision emitted by :class:`NpuFleetRouter`."""

    tier: str
    target_backend: str
    semantic_prefix_sim: float
    expected_length_bucket: str
    dflash2_prefill: bool
    embed_ms: float
    augur_us: float
    source: str
    scores: tuple[float, ...] = ()
    prefix_backend: str | None = None
    sticky_hit: bool = False


_TRUTHY_ENV = frozenset({"1", "true", "yes", "on"})


def parse_npu_tier_endpoints(env: Mapping[str, str] | None = None) -> dict[str, str] | None:
    """Parse ``SPLICE_NPU_TIER_ENDPOINTS`` as JSON object or ``tier=ep,...`` pairs."""
    source = os.environ if env is None else env
    raw = str(source.get("SPLICE_NPU_TIER_ENDPOINTS", "") or "").strip()
    if not raw:
        return None
    out: dict[str, str] = {}
    if raw.startswith("{"):
        parsed = json.loads(raw)
        if not isinstance(parsed, Mapping):
            raise ValueError("SPLICE_NPU_TIER_ENDPOINTS JSON must be an object")
        for k, v in parsed.items():
            ks, vs = str(k).strip(), str(v).strip()
            if not ks or not vs:
                raise ValueError("SPLICE_NPU_TIER_ENDPOINTS keys and values must be non-empty")
            out[ks] = vs
    else:
        for item in raw.split(","):
            part = item.strip()
            if not part:
                continue
            if "=" not in part:
                raise ValueError(f"invalid SPLICE_NPU_TIER_ENDPOINTS entry: {part!r}")
            k, v = part.split("=", 1)
            ks, vs = k.strip(), v.strip()
            if not ks or not vs:
                raise ValueError(f"invalid SPLICE_NPU_TIER_ENDPOINTS entry: {part!r}")
            out[ks] = vs
    return out or None


DEFAULT_EMBED_MODEL = "tinyclip"
SUPPORTED_EMBED_MODELS: frozenset[str] = frozenset(
    {"local-embeddings", "tinyclip", "siglip2", "siglip2-b-16", "siglip2_text"}
)


def normalize_embed_model(value: str | None) -> str:
    """Validate and normalize an NPU embedding model selector (default ``tinyclip``)."""
    raw = str(value or "").strip().lower()
    if not raw:
        return DEFAULT_EMBED_MODEL
    if raw not in SUPPORTED_EMBED_MODELS:
        raise ValueError(f"embed_model must be one of {sorted(SUPPORTED_EMBED_MODELS)}, got {value!r}")
    return raw


class NpuFleetRouter:
    """Semantic prefix + Hailo-10H Augur cost router with fail-open CPU fallback."""

    def __init__(
        self,
        *,
        hub_sock: str = "/tmp/hailo-hub.sock",
        hub_http_url: str = "http://127.0.0.1:8895",
        embed_model: str = DEFAULT_EMBED_MODEL,
        augur_slot: str = "augur_cost",
        weights: AugurWeights | None = None,
        tier_backends: Mapping[str, str] | None = None,
        prefix_cache: SemanticPrefixCache | None = None,
        prefix_sim_threshold: float = 0.72,
        timeout_s: float = 2.0,
        embed_fn: Callable[[str], tuple[np.ndarray, float]] | None = None,
        infer_fn: Callable[[np.ndarray], tuple[np.ndarray, float]] | None = None,
    ) -> None:
        self.hub_sock = hub_sock
        self.hub_http_url = hub_http_url.rstrip("/")
        self.embed_model = normalize_embed_model(embed_model)
        self.augur_slot = augur_slot
        self.weights = weights if weights is not None else default_augur_weights()
        self.tier_backends = (
            dict(tier_backends)
            if tier_backends is not None
            else {"compact": "compact", "flagship": "flagship", "coding": "coding"}
        )
        self.prefix_cache = (
            prefix_cache
            if prefix_cache is not None
            else SemanticPrefixCache(similarity_threshold=prefix_sim_threshold)
        )
        self.prefix_sim_threshold = prefix_sim_threshold
        self.timeout_s = timeout_s
        self._embed_fn = embed_fn
        self._infer_fn = infer_fn
        self._socket_client = HailoHubSocketClient(hub_sock, timeout_s=timeout_s)
        self._thread_state = threading.local()
        self._stats_lock = threading.Lock()
        self._requests = 0
        self._npu_calls = 0
        self._cpu_fallbacks = 0
        self._sticky_hits = 0
        self._tier_counts: dict[str, int] = {t: 0 for t in TIER_NAMES}
        self._npu_ms_total = 0.0
        self._embed_ms_total = 0.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> NpuFleetRouter | None:
        """Build an ``NpuFleetRouter`` when ``SPLICE_NPU_ROUTER`` is truthy, else ``None``."""
        source = os.environ if env is None else env
        flag = str(source.get("SPLICE_NPU_ROUTER", "") or "").strip().lower()
        if flag not in _TRUTHY_ENV:
            return None
        hub_sock = str(source.get("SPLICE_HAILO_HUB_SOCK", "") or "").strip() or "/tmp/hailo-hub.sock"
        hub_url = str(source.get("SPLICE_NPU_HUB_URL", "") or "").strip() or "http://127.0.0.1:8895"
        embed_model = normalize_embed_model(source.get("SPLICE_NPU_EMBED_MODEL"))
        thresh_raw = str(source.get("SPLICE_NPU_PREFIX_THRESHOLD", "") or "").strip()
        threshold = float(thresh_raw) if thresh_raw else 0.72
        if not math.isfinite(threshold) or not -1.0 <= threshold <= 1.0:
            raise ValueError(f"SPLICE_NPU_PREFIX_THRESHOLD must be in [-1, 1], got {thresh_raw!r}")
        tier_endpoints = parse_npu_tier_endpoints(source)
        return cls(
            hub_sock=hub_sock,
            hub_http_url=hub_url,
            embed_model=embed_model,
            tier_backends=tier_endpoints,
            prefix_sim_threshold=threshold,
        )

    def telemetry(self) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "enabled": True,
                "hub_sock": self.hub_sock,
                "hub_http_url": self.hub_http_url,
                "embed_model": self.embed_model,
                "augur_slot": self.augur_slot,
                "prefix_sim_threshold": self.prefix_sim_threshold,
                "requests": self._requests,
                "npu_calls": self._npu_calls,
                "cpu_fallbacks": self._cpu_fallbacks,
                "sticky_hits": self._sticky_hits,
                "tier_counts": dict(self._tier_counts),
                "npu_ms_total": round(self._npu_ms_total, 3),
                "embed_ms_total": round(self._embed_ms_total, 3),
                "prefix_cache": self.prefix_cache.stats(),
            }

    def _fetch_embedding(self, prompt: str) -> tuple[np.ndarray | None, float]:
        if self._embed_fn is not None:
            try:
                vec, ms = self._embed_fn(prompt)
                return _l2_normalize(np.asarray(vec, dtype=np.float32)), float(ms)
            except Exception:
                return None, 0.0
        if not self.hub_http_url:
            return None, 0.0
        payload = json.dumps({"model": self.embed_model, "input": prompt}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.hub_http_url}/v1/embeddings",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                doc = json.loads(resp.read().decode("utf-8"))
        except (OSError, ValueError, TypeError, urllib.error.URLError, http.client.HTTPException):
            return None, 0.0
        wall_ms = (time.perf_counter() - t0) * 1000.0
        if not isinstance(doc, Mapping):
            return None, 0.0
        data = doc.get("data")
        if not isinstance(data, list) or not data or not isinstance(data[0], Mapping):
            return None, 0.0
        raw_emb = data[0].get("embedding")
        if not isinstance(raw_emb, list) or not raw_emb:
            return None, 0.0
        try:
            arr = np.asarray(raw_emb, dtype=np.float32)
        except (ValueError, TypeError, OverflowError):
            return None, 0.0
        if arr.size == 0 or not np.isfinite(arr).all():
            return None, 0.0
        vec = _l2_normalize(arr)
        if float(np.linalg.norm(vec)) <= 1e-12:
            return None, 0.0
        raw_ms = doc.get("infer_ms", wall_ms)
        embed_ms = wall_ms
        if isinstance(raw_ms, (int, float)) and not isinstance(raw_ms, bool):
            try:
                cand_ms = float(raw_ms)
                if math.isfinite(cand_ms) and cand_ms >= 0.0:
                    embed_ms = cand_ms
            except (ValueError, TypeError, OverflowError):
                embed_ms = wall_ms
        return vec, embed_ms

    def _score_augur(self, feat: np.ndarray) -> tuple[np.ndarray, float, str]:
        if self._infer_fn is not None:
            try:
                logits, augur_us = self._infer_fn(feat)
                arr = np.asarray(logits, dtype=np.float32).ravel()
                if arr.size == AUGUR_OUT_DIM and np.isfinite(arr).all():
                    return arr, float(augur_us), "npu"
            except Exception:
                pass
        elif self.hub_sock and os.path.exists(self.hub_sock):
            try:
                raw_in = np.ascontiguousarray(feat, dtype="<f4").tobytes()
                raw_out, infer_us = self._socket_client.infer(self.augur_slot, raw_in)
                arr = np.frombuffer(raw_out, dtype="<f4").copy()
                if arr.size == AUGUR_OUT_DIM and np.isfinite(arr).all():
                    return arr, float(infer_us), "npu"
            except (OSError, HailoHubSocketError, ValueError):
                pass

        # Fail open to the exact CPU FP32 reference MLP.
        t0 = time.perf_counter_ns()
        logits = augur_cost_reference(feat, self.weights)
        cpu_us = (time.perf_counter_ns() - t0) / 1000.0
        return logits, cpu_us, "cpu-fallback"

    def route(
        self,
        prompt: str,
        *,
        queue_depths: Mapping[str, float | int] | Sequence[float | int] | None = None,
        context_tokens: int = 0,
        available_backends: Collection[str] | None = None,
        record_prefix: bool = True,
        use_prefix_cache: bool = True,
    ) -> RouteDecision:
        """Compute an end-to-end semantic prefix + Augur cost route decision."""
        emb, embed_ms = self._fetch_embedding(prompt)
        self._thread_state.last_embedding = emb
        if use_prefix_cache:
            match = self.prefix_cache.lookup(
                emb,
                allowed_backends=available_backends,
                min_similarity=self.prefix_sim_threshold,
                namespace=self.embed_model,
            )
            best_any = match or self.prefix_cache.best_match(
                emb,
                allowed_backends=available_backends,
                namespace=self.embed_model,
            )
            prefix_sim = best_any.similarity if best_any is not None else 0.0
            prefix_backend = match.backend if match is not None else None
        else:
            prefix_sim = 0.0
            prefix_backend = None

        feat = featurize_prompt_for_augur(
            prompt,
            embedding=emb,
            prefix_sim=prefix_sim,
            queue_depths=queue_depths,
            context_tokens=context_tokens,
        )
        logits, augur_us, source = self._score_augur(feat)

        tier = TIER_NAMES[int(np.argmax(logits[0:3]))]
        length_bucket = LENGTH_BUCKETS[int(np.argmax(logits[3:6]))]
        dflash2_prefill = bool(logits[6] > 0.0)
        kv_sticky_ok = bool(logits[7] > 0.0)

        target_backend = self.tier_backends.get(tier, tier)
        sticky_hit = bool(prefix_backend is not None and prefix_sim >= self.prefix_sim_threshold and kv_sticky_ok)
        if sticky_hit and prefix_backend is not None:
            target_backend = prefix_backend

        if available_backends is not None:
            avail = list(available_backends)
            if avail and target_backend not in avail:
                if isinstance(queue_depths, Mapping):
                    target_backend = min(avail, key=lambda b: float(queue_depths.get(b, 0.0)))
                else:
                    target_backend = avail[0]

        if record_prefix and use_prefix_cache and emb is not None:
            self.prefix_cache.record(
                target_backend,
                emb,
                prompt_tokens=context_tokens,
                namespace=self.embed_model,
            )

        with self._stats_lock:
            self._requests += 1
            if source == "npu":
                self._npu_calls += 1
                self._npu_ms_total += float(augur_us) / 1000.0
            else:
                self._cpu_fallbacks += 1
            if sticky_hit:
                self._sticky_hits += 1
            self._tier_counts[tier] = self._tier_counts.get(tier, 0) + 1
            self._embed_ms_total += float(embed_ms)

        return RouteDecision(
            tier=tier,
            target_backend=target_backend,
            semantic_prefix_sim=round(float(prefix_sim), 5),
            expected_length_bucket=length_bucket,
            dflash2_prefill=dflash2_prefill,
            embed_ms=round(float(embed_ms), 3),
            augur_us=round(float(augur_us), 2),
            source=source,
            scores=tuple(round(float(v), 5) for v in logits),
            prefix_backend=prefix_backend,
            sticky_hit=sticky_hit,
        )
