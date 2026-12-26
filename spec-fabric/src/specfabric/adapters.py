"""Engine adapters: the two sides of the fabric.

A *draft engine* proposes tokens and commits its sampling distribution;
a *verify engine* scores drafted positions with the target model and
hands the verifier either an argmax stream (greedy mode) or full
per-position distributions (sampled mode).

LocalReference* engines are deterministic synthetic engines used by the
test suite and by `--selftest` runs; they implement the same interfaces
as the live HTTP adapters so every protocol property is proven against
the exact code path a real deployment takes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import threading
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Final, Protocol

from .protocol import DraftStep, ProtocolError, VerifyVerdict, VocabFingerprint
from .sampling import sample_from, verify_greedy, verify_sampled

VOCAB_SIZE: Final = 64  # reference-engine vocab; keeps tables small and tests fast

_MLX_MODEL_LOCK = threading.Lock()
_MLX_MODELS: dict[str, object] = {}


def _load_mlx(model_path: str):
    """Uncached mlx_lm.load — module-level so tests can patch it."""
    from mlx_lm import load  # noqa: PLC0415 - optional engine dep

    return load(model_path)


def _load_mlx_cached(model_path: str):
    """Load each mlx model directory once per process; concurrent callers
    share the first result instead of racing mlx_lm.load per request."""
    with _MLX_MODEL_LOCK:
        hit = _MLX_MODELS.get(model_path)
        if hit is None:
            hit = _load_mlx(model_path)
            _MLX_MODELS[model_path] = hit
        return hit


_PREFIX_COMPARE_BLOCK = 2048


def _matching_fed_prefix(fed: list[int], context: list[int], want: int) -> int:
    """Locate the committed boundary without a Python walk of the whole prefix.

    List equality compares runs of token IDs in C. Bound the temporary
    slices and inspect tokens individually only in the first unequal block.
    The final context token is not part of the reusable cache.
    """
    end = min(len(fed), want)
    for lo in range(0, end, _PREFIX_COMPARE_BLOCK):
        hi = min(lo + _PREFIX_COMPARE_BLOCK, end)
        old, new = fed[lo:hi], context[lo:hi]
        if old == new:
            continue
        for pos, (a, b) in enumerate(zip(old, new, strict=True), lo):
            if a != b:
                return pos
    return end


def _cache_needs_snapshot(cache, rows: int) -> bool:
    """One cache's rewind hazard: already non-trimmable now, or a bounded
    window the speculative rows cross (RotatingKVCache reports max_size)."""
    if not getattr(cache, "is_trimmable", lambda: True)():
        return True
    max_size = getattr(cache, "max_size", 0)
    offset = getattr(cache, "offset", 0)
    return (
        isinstance(max_size, int)
        and isinstance(offset, int)
        and bool(max_size)
        and offset + rows >= max_size
    )


def _is_arrays_cache(cache) -> bool:
    """True for mlx_lm ArraysCache-shaped caches whose slots hold immutable
    tensor handles replaced on update (`cache[i] = x`)."""
    slots = getattr(cache, "cache", None)
    if not isinstance(slots, list):
        return False
    if getattr(cache, "is_trimmable", lambda: True)():
        return False
    d = getattr(cache, "__dict__", None)
    if d is not None and not set(d).issubset({"cache", "left_padding", "lengths"}):
        return False
    return all(
        v is None or not isinstance(v, (list, dict, set, bytearray))
        for v in slots
    )


def _clone_arrays_cache(cache):
    """O(1) structural clone of an ArraysCache without deep-copying GPU arrays.

    mlx.core.array buffers are immutable and updated only by replacing slots in
    `cache.cache`. On 30-layer hybrid Qwen4-35B-A3B (`linear_attention`),
    `copy.deepcopy` copied 60 recurrent state tensors on every speculative
    draft/verify step; copying the slot list preserves full rollback isolation.
    """
    clone = type(cache).__new__(type(cache))
    clone.cache = list(cache.cache)
    if hasattr(cache, "left_padding"):
        lp = cache.left_padding
        clone.left_padding = list(lp) if isinstance(lp, list) else lp
    if hasattr(cache, "lengths"):
        ln = cache.lengths
        clone.lengths = list(ln) if isinstance(ln, list) else ln
    return clone


def _copy_cache(cache):
    if _is_arrays_cache(cache):
        return _clone_arrays_cache(cache)
    return copy.deepcopy(cache)


def _collect_cache_arrays(obj, out: list) -> None:
    if obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_cache_arrays(item, out)
    else:
        out.append(obj)


def _eval_prompt_caches(mx, caches) -> None:
    """Materialize cache tensors between long-prefill chunks so MLX runs each
    512-token slice independently instead of building one 32K lazy graph."""
    leaves: list = []
    for cache in caches:
        if hasattr(cache, "state"):
            _collect_cache_arrays(cache.state, leaves)
            continue
        slots = getattr(cache, "cache", None)
        if isinstance(slots, list):
            _collect_cache_arrays(slots, leaves)
            continue
        keys = getattr(cache, "keys", None)
        values = getattr(cache, "values", None)
        if keys is not None:
            leaves.append(keys)
        if values is not None:
            leaves.append(values)
    if leaves:
        mx.eval(*leaves)


def _snapshot_caches(caches, rows: int):
    """Compact rollback checkpoint: snapshot only the caches that cannot
    rewind in place after the speculative feed — trimmable ones stay live
    and roll back with a trim, and ArraysCache entries use O(1) structural
    cloning instead of deep-copying immutable GPU tensors."""
    return [
        _copy_cache(cache) if _cache_needs_snapshot(cache, rows) else None
        for cache in caches
    ]


def _restore_caches(caches, ckpt, over: int):
    """Rebuild the cache list at the committed boundary: snapshotted
    entries get a fresh copy (O(1) list clone for ArraysCache, deepcopy
    otherwise), entries left live roll back by trimming the `over` tokens
    fed since the checkpoint. None when a live entry can no longer rewind —
    the caller falls back to a full reset rather than eval stale state."""
    restored = []
    for snap, cache in zip(ckpt, caches):
        if snap is not None:
            restored.append(_copy_cache(snap))
        elif getattr(cache, "is_trimmable", lambda: True)():
            cache.trim(over)
            restored.append(cache)
        else:
            return None
    return restored


class MlxLocalDraft:
    """Greedy draft engine loaded in-process via mlx_lm.

    Same family and lazy-KV discipline as MlxVerifyGreedy, one process:
    a small checkpoint proposes k tokens by sequential argmax over its
    own persistent prompt cache. Greedy steps carry no committed tables
    (the delta contract — acceptance is argmax match), so nothing is
    sampled and nothing is lossy: rejected tokens are simply rolled back
    on the next propose (same trim rule as the verifier).
    """

    def __init__(
        self,
        model_path: str,
        vocab_size: int,
        fingerprint: int,
        depth: int = 4,
        max_kv: int = 0,
    ) -> None:
        from mlx_lm.models.cache import make_prompt_cache  # noqa: PLC0415

        self._model, self._tokenizer = _load_mlx_cached(model_path)
        self._cache = make_prompt_cache(self._model)
        self._depth = depth
        self._max_kv = max_kv
        self._fed: list[int] = []
        # _ckpt snapshots the caches that cannot rewind (iSWA rotating
        # windows, recurrent state) at the committed boundary so they
        # restore instead of re-evaling the prefix — the O(T)-per-step
        # reset that otherwise makes draft quadratic on those models.
        # Trimmable entries stay None and roll back with a trim.
        self._ckpt: list | None = None
        self._ckpt_len = 0
        self.vocab = VocabFingerprint(vocab_size=vocab_size, fingerprint=fingerprint)
        self.name = f"mlx-local-draft({model_path})"

    def _rewind(self, target: int) -> None:
        """Cache state = _fed[:target], or a shorter prefix the caller refills.

        Trimmable caches back up in place; an unrewindable cache restores
        the committed-boundary checkpoint, but only one that ends at or
        before target: a longer one still holds tokens the caller is about
        to feed again. Otherwise it falls back to a full reset."""
        n = len(self._fed) - target
        if n <= 0:
            return
        if all(getattr(cache, "is_trimmable", lambda: True)() for cache in self._cache):
            for cache in self._cache:
                cache.trim(n)
            del self._fed[target:]
        elif self._ckpt is not None and self._ckpt_len <= target:
            restored = _restore_caches(
                self._cache, self._ckpt, len(self._fed) - self._ckpt_len
            )
            if restored is None:
                self._reset_cache()
            else:
                self._cache = restored
                del self._fed[self._ckpt_len :]
        else:
            self._reset_cache()

    def _checkpoint_needed(self, rows: int) -> bool:
        """Snapshot when the speculative feed could leave any cache
        unrewindable: already non-trimmable now, or a bounded window the
        rows cross (RotatingKVCache reports max_size)."""
        return any(_cache_needs_snapshot(cache, rows) for cache in self._cache)

    def _reset_cache(self) -> None:
        from mlx_lm.models.cache import make_prompt_cache  # noqa: PLC0415

        self._cache = make_prompt_cache(self._model)
        self._fed = []
        self._ckpt = None
        self._ckpt_len = 0

    def _forward(self, tokens) -> "object":
        import mlx.core as mx  # noqa: PLC0415 - optional engine dep

        # A device row (the draft loop's on-GPU token feed) forwards as is;
        # a host list wraps once. Anything else was never a token row.
        rows = mx.array([tokens]) if isinstance(tokens, (list, tuple)) else tokens
        return self._model(rows, cache=self._cache)

    def _ensure(self, context: list[int]) -> None:
        want = len(context) - 1  # cache covers context[:-1]; the draft loop
        # feeds context[-1] itself — pre-feeding it double-counts the token
        keep = _matching_fed_prefix(self._fed, context, want)
        if keep < len(self._fed):
            self._rewind(keep)
        if len(self._fed) < want:
            import mlx.core as mx  # noqa: PLC0415 - optional engine dep

            gap = context[len(self._fed) : want]
            chunked = len(gap) > 512
            for off in range(0, len(gap), 512):
                self._forward(gap[off : off + 512])
                if chunked:
                    _eval_prompt_caches(mx, self._cache)
            self._fed.extend(gap)

    def propose(self, context: Sequence[int], depth: int, step_id: int) -> DraftStep:
        import mlx.core as mx  # noqa: PLC0415 - optional engine dep

        context = list(context)
        if self._max_kv and len(context) + depth > self._max_kv:
            raise ProtocolError("context exceeds the draft engine KV cap")
        self._ensure(context)
        k = min(depth, self._depth)
        if len(self._fed) == len(context) - 1 and self._checkpoint_needed(k):
            self._ckpt = _snapshot_caches(self._cache, k)
            self._ckpt_len = len(self._fed)
        # Each drafted token feeds the next forward as a device row, so the
        # k-step loop runs with zero host syncs: argmax stays on-GPU and only
        # the emitted ids come back once. One .item() per token was one queue
        # drain per token — the stall between draft passes this removes.
        chosen = []
        feed = context[-1:]  # first row is host data; later rows stay on-device
        for _ in range(k):
            logits = self._forward(feed)
            nxt = mx.argmax(logits[0, -1, :]).astype(mx.int32)
            chosen.append(nxt)
            feed = nxt.reshape(1, 1)
        tokens = mx.stack(chosen).tolist() if chosen else []
        # the loop forwarded context[-1] then tokens[:-1] — record exactly
        # that so _fed tracks the real KV contents (optimistic; trimmed on
        # divergence)
        self._fed.extend(context[-1:] + tokens[:-1])
        return DraftStep(step_id=step_id, vocab=self.vocab, tokens=tuple(tokens), engine=self.name)

    def tokenize(self, text: str) -> list[int]:
        return [int(t) for t in self._tokenizer.encode(text)]


def mlx_model_vocab(model_path: str) -> tuple[int, int]:
    """(n_vocab, fingerprint) from an mlx model directory's own tokenizer
    artifacts — the fingerprint is the sha256 of vocab.json/tokenizer.json,
    the scheme the mlx_lan driver agrees on. Deriving it from a remote
    endpoint instead makes the vocab-match guard vacuous."""
    import os.path

    vocab_file = os.path.join(model_path, "vocab.json")
    if not os.path.exists(vocab_file):
        vocab_file = os.path.join(model_path, "tokenizer.json")
    with open(vocab_file, "rb") as f:
        canonical = f.read()
    with open(os.path.join(model_path, "config.json")) as f:
        cfg = json.load(f)
    if "vocab_size" not in cfg and isinstance(cfg.get("text_config"), dict):
        # composite checkpoints (e.g. mtp variants) carry vocab in text_config
        cfg = cfg["text_config"]
    return int(cfg["vocab_size"]), int.from_bytes(
        hashlib.sha256(canonical).digest()[:8], "little"
    )


def mlx_probe_tokens(model_path: str, text: str) -> list[int]:
    """Tokenize with a model dir's tokenizer alone (no weights load) —
    the same artifacts mlx_model_vocab fingerprints."""
    from mlx_lm.tokenizer_utils import load  # noqa: PLC0415

    tokenizer = load(Path(model_path).expanduser())
    return [int(t) for t in tokenizer.encode(text)]


class DraftEngine(Protocol):
    vocab: VocabFingerprint
    name: str

    def propose(self, context: Sequence[int], depth: int, step_id: int) -> DraftStep: ...


class VerifyEngine(Protocol):
    vocab: VocabFingerprint
    name: str

    def verify(
        self, context: Sequence[int], drafted: Sequence[int]
    ) -> tuple[Sequence[int], list[dict[int, float]] | None]:
        """Return (argmax stream of length len(drafted)+1, full
        distributions or None in greedy-only mode). A greedy engine may
        instead return per-position sparse top-k diagnostics — dicts of
        {token: logprob} holding only the engine's top candidates —
        which travel the verdict as `position_topk` for the parity
        gate's near-tie margin check."""


def _reference_logits(context_end: int, token: int, vocab_size: int) -> dict[int, float]:
    """Deterministic pseudo-logits: stable across processes, keyed by
    (position, token). Not a language model — a controlled distribution
    generator with known analytic form."""

    raw = {}
    for candidate in range(vocab_size):
        digest = hashlib.sha256(f"{context_end}:{token}:{candidate}".encode()).digest()
        raw[candidate] = ((digest[0] << 8) | digest[1]) / 65535.0
    peak = max(raw.values())
    return {t: math.exp(v - peak) for t, v in raw.items()}


def _softmax(logits: Mapping[int, float]) -> dict[int, float]:
    total = math.fsum(logits.values())
    return {t: v / total for t, v in logits.items()}


class LocalReferenceDraft:
    """Samples from a committed top-k (cover fraction `cover`), i.e. the
    exact wire-commitment scheme SF1 losslessness rests on."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, depth: int = 4, cover: float = 0.8, seed: int = 7) -> None:
        self.vocab = VocabFingerprint(vocab_size=vocab_size, fingerprint=self._fingerprint(vocab_size))
        self.name = "local-reference-draft"
        self._depth = depth
        self._cover = cover
        self._rng = random.Random(seed)

    @staticmethod
    def _fingerprint(vocab_size: int) -> int:
        return int.from_bytes(hashlib.sha256(f"ref-vocab-{vocab_size}".encode()).digest()[:8], "little")

    def _committed_table(self, position: int, last: int) -> dict[int, float]:
        logits = _reference_logits(position, last, self.vocab.vocab_size)
        ordered = sorted(logits, key=lambda t: (-logits[t], t))[:8]
        probs = _softmax({t: logits[t] for t in ordered})
        # keep top mass up to `cover`, renormalize: the committed q
        table: dict[int, float] = {}
        for t in ordered:
            table[t] = probs[t] * self._cover
        norm = sum(table.values())
        return {t: v / norm for t, v in table.items()}

    def propose(self, context: Sequence[int], depth: int, step_id: int) -> DraftStep:
        k = min(depth, self._depth)
        tokens: list[int] = []
        selected: list[float] = []
        tables: list[tuple[tuple[int, float], ...]] = []
        last = context[-1] if context else 0
        for i in range(k):
            # same state key the verify engine scores: the next-token
            # distribution after context + drafted[:i]
            table = self._committed_table(len(context) - 1 + i, last)
            token = sample_from(table, self._rng.random())
            tokens.append(token)
            selected.append(math.log(table[token]))
            tables.append(tuple(sorted(((t, math.log(v)) for t, v in table.items()), key=lambda kv: (-kv[1], kv[0]))))
            last = token
        return DraftStep(
            step_id=step_id,
            vocab=self.vocab,
            tokens=tuple(tokens),
            selected_logprobs=tuple(selected),
            topk=tuple(tables),
            engine=self.name,
        )


class LocalReferenceVerify:
    """Full-distribution target engine: the exactness oracle."""

    def __init__(self, vocab_size: int = VOCAB_SIZE, greedy: bool = False) -> None:
        self.vocab = VocabFingerprint(vocab_size=vocab_size, fingerprint=LocalReferenceDraft._fingerprint(vocab_size))
        self.name = "local-reference-verify"
        self._greedy = greedy

    def verify(self, context: Sequence[int], drafted: Sequence[int]):
        argmax: list[int] = []
        dists: list[dict[int, float]] | None = None if self._greedy else []
        run = list(context)
        for offset in range(len(drafted) + 1):
            logits = _reference_logits(len(run) - 1, run[-1], self.vocab.vocab_size)
            probs = _softmax(logits)
            best = max(sorted(probs), key=lambda t: probs[t])
            argmax.append(best)
            if dists is not None:
                dists.append(probs)
            run.append(drafted[offset] if offset < len(drafted) else best)
        return argmax, dists


def make_verdict(
    step: DraftStep,
    verify: VerifyEngine,
    mode: str,
    rng,
    context: Sequence[int],
) -> VerifyVerdict:
    """Protocol-level verify: adapters decode a step, call this, encode
    the verdict. One code path for tests, drivers, and servers."""

    if step.vocab != verify.vocab:
        raise ProtocolError(
            f"vocab fingerprint mismatch: draft {step.vocab} vs verify {verify.vocab}"
        )
    argmax, dists = verify.verify(context, step.tokens)
    if mode == "greedy":
        # dists doubles as per-position sparse top-k diagnostics in
        # greedy mode (<= 16 entries a table); a full-distribution reply
        # is not a diagnostic and must not travel the verdict.
        position_topk = (
            tuple(
                tuple(sorted(((int(t), float(lp)) for t, lp in table.items()), key=lambda kv: (-kv[1], kv[0])))
                for table in dists
            )
            if dists is not None and all(len(table) <= 16 for table in dists)
            else None
        )
        return verify_greedy(step.step_id, step.vocab, argmax, step.tokens, position_topk=position_topk)
    if mode == "sampled":
        if dists is None:
            raise ProtocolError("sampled mode requires a full-distribution verify engine")
        tables = (step.topk if step.topk is not None else
                  (((token, lp),) for token, lp in zip(step.tokens, step.selected_logprobs)))
        q_linear = ({t: math.exp(lp) for t, lp in table} for table in tables)
        return verify_sampled(
            step.step_id, step.vocab, dists, step.tokens, q_linear, rng
        )
    raise ProtocolError(f"unknown verify mode {mode!r} (greedy|sampled)")


class LlamaCppDraft:
    """Draft side over llama.cpp HTTP (/completion) with logprobs.

    The draft engine samples itself; this adapter reads back the chosen
    tokens and their logprobs and COMMITTS the returned top-k (times
    `cover`, renormalized) as q — the wire's losslessness contract.
    Requires the server to run with temperature 0 (greedy draft) or to
    return consistent logprobs for its sample.
    """

    def __init__(self, base_url: str, vocab_size: int, fingerprint: int, depth: int = 4, cover: float = 0.9, timeout: float = 60.0) -> None:
        self._base = base_url.rstrip("/")
        self._depth = depth
        self._cover = cover
        self._timeout = timeout
        self.vocab = VocabFingerprint(vocab_size=vocab_size, fingerprint=fingerprint)
        self.name = f"llama-cpp-draft({base_url})"

    def propose(self, context: Sequence[int], depth: int, step_id: int) -> DraftStep:
        k = min(depth, self._depth)
        prompt_ids = list(context)[-4096:]
        body = json.dumps(
            {
                "prompt": prompt_ids,
                "n_predict": k,
                "temperature": 0.0,
                "n_probs": 16,
                "cache_prompt": True,
            }
        ).encode()
        req = urllib.request.Request(
            f"{self._base}/completion",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            payload = json.load(resp)
        tokens = tuple(int(e["id"]) for e in (payload.get("completion_probabilities") or [])[:k])
        probs = payload.get("completion_probabilities") or []
        if not tokens:
            raise ProtocolError("llama.cpp draft produced no tokens (immediate stop?)")
        if len(probs) < len(tokens):
            raise ProtocolError(
                f"llama.cpp returned {len(probs)} probability entries for {len(tokens)} tokens"
            )
        selected: list[float] = []
        tables: list[tuple[tuple[int, float], ...]] = []
        for entry in probs[: len(tokens)]:
            table = self._committed_table(entry)
            drafted_id = int(entry["id"])
            # the accept ratio consumes the COMMITTED q at the drafted
            # token; the raw engine logprob only moves acceptance rates
            selected.append(next(lp for t, lp in table if t == drafted_id))
            tables.append(table)
        return self.build_step(step_id, tokens, tuple(selected), tuple(tables))

    def build_step(
        self,
        step_id: int,
        tokens: tuple[int, ...],
        selected: tuple[float, ...],
        tables: tuple[tuple[tuple[int, float], ...], ...],
    ) -> DraftStep:
        return DraftStep(
            step_id=step_id,
            vocab=self.vocab,
            tokens=tokens,
            selected_logprobs=tuple(selected),
            topk=tuple(tables),
            engine=self.name,
        )

    def _committed_table(self, entry: dict) -> tuple[tuple[int, float], ...]:
        """Commit the served id-level top-k, renormalized to `cover`
        mass: the wire's losslessness contract (q is fully committed;
        truncation only lowers acceptance)."""

        pairs = [
            (int(t["id"]), float(t["logprob"]))
            for t in entry.get("top_logprobs") or []
            if float(t.get("logprob", 0.0)) > -1e9
        ]
        if not pairs:
            return ((int(entry["id"]), float(entry["logprob"])),)
        mass = math.fsum(math.exp(lp) for _, lp in pairs)
        norm = self._cover / max(mass, 1e-12)
        return tuple(
            sorted(
                ((t, math.log(max(math.exp(lp) * norm, 1e-300))) for t, lp in pairs),
                key=lambda kv: (-kv[1], kv[0]),
            )
        )


class LlamaCppVerifyGreedy:
    """Target side over llama.cpp HTTP in greedy mode.

    Runs ONE completion over context + drafted tokens at temperature 0
    and reads back the argmax stream; exact parity needs no logprobs.
    """

    def __init__(self, base_url: str, vocab_size: int, fingerprint: int,
                 eos_token: int | None = None, timeout: float = 120.0) -> None:
        self._base = base_url.rstrip("/")
        self._timeout = timeout
        self._eos = eos_token
        self.vocab = VocabFingerprint(vocab_size=vocab_size, fingerprint=fingerprint)
        self.name = f"llama-cpp-verify({base_url})"

    def verify(self, context: Sequence[int], drafted: Sequence[int]):
        """Greedy argmax stream for len(drafted)+1 positions.

        One /completion call: the engine's own greedy continuation of the
        committed context yields the same argmax — at every position up to
        the first draft reject the conditioning is identical, and
        verify_greedy never consults positions past it. `cache_prompt`
        keeps the shared prefix warm across steps; `n_probs` keeps the
        per-position top-2 the parity gate's margin check reads.
        """
        need = len(drafted) + 1
        body = json.dumps(
            {
                "prompt": list(context),
                "n_predict": need,
                "temperature": 0.0,
                "n_probs": 2,
                "cache_prompt": True,
            }
        ).encode()
        req = urllib.request.Request(
            f"{self._base}/completion",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            payload = json.load(resp)
        probs = payload.get("completion_probabilities") or []
        if not probs:
            raise ProtocolError("llama.cpp verify produced no scored position (immediate stop?)")
        argmax: list[int] = []
        top2: list[dict[int, float]] = []
        for pos in probs[:need]:
            chosen = int(pos["id"])
            table: dict[int, float] = {chosen: float(pos["logprob"])}
            for alt in pos.get("top_logprobs") or []:
                table[int(alt["id"])] = float(alt["logprob"])
            argmax.append(chosen)
            top2.append(table)
        if len(argmax) < need:
            # The engine stopped short (EOS) inside the draft window. The
            # positions past a committed EOS are never consulted — pad with
            # the EOS id so the protocol's k+1 contract still holds and the
            # session ends in `stop` instead of erroring out.
            if not payload.get("stop") or self._eos is None:
                raise ProtocolError(
                    f"llama.cpp verify returned {len(argmax)} of {need} argmax positions"
                )
            argmax.extend([self._eos] * (need - len(argmax)))
            top2.extend([{self._eos: 0.0}] * (need - len(top2)))
        return argmax, top2


class MlxVerifyGreedy:
    """In-process mlx verify engine: the whole draft window in ONE forward.

    The llama.cpp HTTP verifier scores each drafted position with a
    separate completion call — k+1 forwards per step, which is the M3
    structural blocker (composed can never beat baseline that way).
    This engine keeps a persistent KV cache and scores
    [last committed token] + drafted tokens in a single model call:
    every fed row yields the next-position argmax, so k+1 rows give the
    full argmax stream verify_greedy needs.

    Rollback is lazy: the cache may hold rejected draft tokens past the
    committed context, but the NEXT verify call trims back to
    context[:-1] before feeding — the TLA CatchUp rule expressed
    through KVCache.trim. Session state is derived from the committed
    context each call, so a client reconnect (fresh prompt frame)
    resynchronizes automatically.

    mlx/mlx_lm are imported lazily so adapters.py stays stdlib-only
    for hosts that never run this engine.

    The model weights load once per process (see _load_mlx_cached);
    each instance keeps its own prompt cache and fed-token ledger —
    those are per-session state and must never be shared.
    """

    def __init__(
        self,
        model_path: str,
        vocab_size: int,
        fingerprint: int,
        max_kv: int = 0,
    ) -> None:
        from mlx_lm.models.cache import make_prompt_cache  # noqa: PLC0415

        self._model, self._tokenizer = _load_mlx_cached(model_path)
        self._cache = make_prompt_cache(self._model)
        self._max_kv = max_kv  # 0 = unlimited; otherwise hard context cap
        self._fed: list[int] = []  # token ids the cache currently holds
        # _ckpt snapshots the caches that cannot rewind (iSWA rotating
        # windows, recurrent state) at the committed boundary so they
        # restore instead of re-evaling the prefix — the O(T)-per-step
        # reset that otherwise makes verify quadratic on those models.
        # Trimmable entries stay None and roll back with a trim.
        self._ckpt: list | None = None
        self._ckpt_len = 0
        self.vocab = VocabFingerprint(vocab_size=vocab_size, fingerprint=fingerprint)
        self.name = f"mlx-verify({model_path})"

    def _rewind(self, target: int) -> None:
        """Cache state = _fed[:target], or a shorter prefix the caller
        refills. Same contract as MlxLocalDraft: trimmable caches back up
        in place, an unrewindable cache restores the committed-boundary
        checkpoint (ckpt_len <= target), else reset."""
        n = len(self._fed) - target
        if n <= 0:
            return
        if all(getattr(cache, "is_trimmable", lambda: True)() for cache in self._cache):
            for cache in self._cache:
                cache.trim(n)
            del self._fed[target:]
        elif self._ckpt is not None and self._ckpt_len <= target:
            restored = _restore_caches(
                self._cache, self._ckpt, len(self._fed) - self._ckpt_len
            )
            if restored is None:
                self._reset_cache()
            else:
                self._cache = restored
                del self._fed[self._ckpt_len :]
        else:
            self._reset_cache()

    def _checkpoint_needed(self, rows: int) -> bool:
        """Snapshot when the speculative feed could leave any cache
        unrewindable: already non-trimmable now, or a bounded window the
        rows cross (RotatingKVCache reports max_size)."""
        return any(_cache_needs_snapshot(cache, rows) for cache in self._cache)

    def _reset_cache(self) -> None:
        from mlx_lm.models.cache import make_prompt_cache  # noqa: PLC0415

        self._cache = make_prompt_cache(self._model)
        self._fed = []
        self._ckpt = None
        self._ckpt_len = 0

    def _forward(self, tokens: list[int]) -> "object":
        import mlx.core as mx  # noqa: PLC0415 - optional engine dep

        rows = mx.array([tokens])
        return self._model(rows, cache=self._cache)

    def verify(self, context: Sequence[int], drafted: Sequence[int], *, diagnostics: bool = True):
        """diagnostics=False skips the top-2 packet: baseline `step` only
        needs the argmax stream, and paying the gather+pull there bought
        nothing."""
        context = list(context)
        drafted = list(drafted)
        if self._max_kv and len(context) + len(drafted) > self._max_kv:
            raise ProtocolError("context exceeds the verify engine KV cap")
        want = len(context) - 1  # cache must cover context[:-1]
        keep = _matching_fed_prefix(self._fed, context, want)
        if keep < len(self._fed):
            self._rewind(keep)
        if len(self._fed) < want:
            import mlx.core as mx  # noqa: PLC0415 - optional engine dep

            gap = context[len(self._fed) : want]
            # feed in chunks and materialize caches per slice so a long prompt
            # doesn't chain one giant lazy graph across all 32K tokens
            chunked = len(gap) > 512
            for off in range(0, len(gap), 512):
                self._forward(gap[off : off + 512])
                if chunked:
                    _eval_prompt_caches(mx, self._cache)
            self._fed.extend(gap)
        rows = context[want:] + drafted
        if len(self._fed) == want and self._checkpoint_needed(len(rows)):
            self._ckpt = _snapshot_caches(self._cache, len(rows))
            self._ckpt_len = want
        logits = self._forward(rows)
        import mlx.core as mx  # noqa: PLC0415

        argmax = mx.argmax(logits[0], axis=-1)
        if not diagnostics:
            mx.eval(argmax)
            self._fed.extend(rows)
            return argmax.tolist(), None
        # One device-side packet, one eval: the old per-row loop pulled
        # top2_idx[j].tolist() plus three float() reads per row — ~5 queue
        # drains per row between draft and verify passes. gather + argsort
        # keep ids and values paired, sorted desc per row, exactly as the
        # host-side sort did.
        lse = mx.logsumexp(logits[0], axis=-1)
        top2_idx = mx.argpartition(-logits[0], kth=1, axis=-1)[:, :2]
        vals = mx.take_along_axis(logits[0], top2_idx, axis=-1)
        order = mx.argsort(-vals, axis=-1)
        ids_sorted = mx.take_along_axis(top2_idx, order, axis=-1)
        vals_sorted = mx.take_along_axis(vals, order, axis=-1)
        mx.eval(argmax, ids_sorted, vals_sorted, lse)
        self._fed.extend(rows)
        id_rows, val_rows, shifts = ids_sorted.tolist(), vals_sorted.tolist(), lse.tolist()
        top2 = [
            {int(t): float(v) - shifts[j] for t, v in zip(ir, vr)}
            for j, (ir, vr) in enumerate(zip(id_rows, val_rows))
        ]
        return argmax.tolist(), top2

    def step(self, context: Sequence[int]) -> int:
        """Baseline decode: one token per call — the honest standalone
        arm the composed speedup is measured against."""

        argmax, _ = self.verify(context, [], diagnostics=False)
        return int(argmax[0])


class LlamaCppPyVerifyGreedy:
    """In-process llama.cpp verify engine through llama-cpp-python.

    Same contract as MlxVerifyGreedy for a GGUF target: one
    `Llama.eval` over context-tail + drafted tokens yields the
    next-position argmax for every fed row — the k+1 HTTP loop
    expressed as a single batched forward. KV state persists across
    steps; a divergent rollback truncates `n_tokens` to the shared
    prefix, and a prefix the cache never held re-evals from scratch.

    llama_cpp is imported lazily so adapters.py stays stdlib-only
    for hosts that never run this engine.
    """

    def __init__(
        self,
        model_path: str,
        vocab_size: int,
        fingerprint: int,
        n_ctx: int = 16384,
        n_gpu_layers: int = -1,
    ) -> None:
        from llama_cpp import Llama  # noqa: PLC0415 - optional engine dep

        # n_ctx must cover committed + checkpoint cells (seq_id 1 shadows
        # the committed prefix) plus one batch of scratch rows.
        self._model = Llama(
            model_path=model_path,
            logits_all=True,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )
        # _fed tracks only the committed prefix (context before the last
        # token) whose KV is checkpointed into seq_id 1. Speculative rows
        # eval into seq 0 as scratch; the next call restores the checkpoint
        # rather than deleting them — unified-memory KV caches (iSWA
        # variants, e.g. Qwen3.x GGUFs on llama.cpp's newer backends) refuse
        # partial seq_rm, so `n_tokens` rewind alone corrupts the cache.
        self._fed: list[int] = []
        self._scratched = False
        self.vocab = VocabFingerprint(vocab_size=vocab_size, fingerprint=fingerprint)
        self.name = f"llamacpp-py-verify({model_path})"

    def _restore_committed(self) -> None:
        ctx = self._model._ctx  # noqa: SLF001 - no public seq API
        if not ctx.kv_cache_seq_rm(0, 0, -1):
            ctx.kv_cache_clear()
            self._fed = []
        else:
            ctx.kv_cache_seq_cp(1, 0, 0, -1)
        self._model.n_tokens = len(self._fed)
        self._scratched = False

    def _checkpoint(self) -> None:
        ctx = self._model._ctx  # noqa: SLF001 - no public seq API
        ctx.kv_cache_seq_rm(1, 0, -1)
        ctx.kv_cache_seq_cp(0, 1, 0, -1)

    def verify(self, context: Sequence[int], drafted: Sequence[int]):
        context = list(context)
        drafted = list(drafted)
        want = len(context) - 1
        keep = 0
        for a, b in zip(self._fed, context[:want]):
            if a != b:
                break
            keep += 1
        if keep < len(self._fed):
            # Real divergence (new session or rebased context): partial
            # removal may be refused, so wipe and re-eval the kept prefix.
            self._fed = self._fed[:keep]
            ctx = self._model._ctx  # noqa: SLF001 - no public seq API
            if not ctx.kv_cache_seq_rm(0, 0, -1):
                ctx.kv_cache_clear()
            ctx.kv_cache_seq_rm(1, 0, -1)
            self._model.n_tokens = 0
            self._scratched = False
            if self._fed:
                self._model.eval(self._fed)
            self._checkpoint()
        elif self._scratched:
            self._restore_committed()
        gap = context[len(self._fed) : want]
        if gap:
            self._model.eval(gap)
            self._fed.extend(gap)
            self._checkpoint()
        rows = context[want:] + drafted
        self._model.eval(rows)
        self._scratched = True
        scores = self._model.scores
        argmax = [
            int(scores[want + j].argmax()) for j in range(len(rows))
        ]
        top2 = [self._top2(scores[want + j]) for j in range(len(rows))]
        return argmax, top2

    @staticmethod
    def _top2(row) -> dict[int, float]:
        """Top-2 {token: logprob} of one scores row — the near-tie
        diagnostic the parity gate's margin check reads."""
        import numpy as np  # noqa: PLC0415 - rides the llama_cpp dep

        r = np.asarray(row, dtype=np.float64)
        pair = r.argpartition(-2)[-2:]
        hi, lo = int(pair[0]), int(pair[1])
        if r[lo] > r[hi]:
            hi, lo = lo, hi
        peak = float(r[hi])
        lse = peak + float(np.log(np.exp(r - peak).sum()))
        return {hi: peak - lse, lo: float(r[lo]) - lse}

    def step(self, context: Sequence[int]) -> int:
        """Baseline decode: one token per call — the honest standalone
        arm the composed speedup is measured against."""

        argmax, _ = self.verify(context, [])
        return int(argmax[0])


class SockDraftProxy:
    """Draft engine over a persistent SF1 TCP socket to a draft proxy.

    Same contract as LlamaCppDraft (the proxy serves the identical
    committed top-k tables) but the LAN leg carries SF1 framing on one
    persistent connection instead of a per-step HTTP/JSON round trip.
    """

    def __init__(
        self, host: str, port: int, vocab_size: int, fingerprint: int, depth: int = 4
    ) -> None:
        import socket as _socket
        import struct as _struct

        self._socket_mod = _socket
        self._u32 = _struct.Struct("<I")
        self._addr = (host, int(port))
        self._depth = depth
        self.vocab = VocabFingerprint(vocab_size=vocab_size, fingerprint=fingerprint)
        self.name = f"sf1-sock-draft({host}:{port})"
        self._sock: "_socket.socket | None" = None

    def _connect(self) -> None:
        self._sock = self._socket_mod.create_connection(self._addr, timeout=180)

    def _read_exact(self, n: int) -> bytes:
        assert self._sock is not None
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ProtocolError("draft proxy closed mid-frame")
            buf.extend(chunk)
        return bytes(buf)

    def propose(self, context: Sequence[int], depth: int, step_id: int) -> DraftStep:
        from .draft_proxy import encode_draft_request
        from .protocol import decode_draft_step

        k = min(depth, self._depth)
        if self._sock is None:
            self._connect()
        assert self._sock is not None
        tail = list(context)[-4096:]
        body = encode_draft_request(step_id, tail, k)
        self._sock.sendall(body)
        (blen,) = self._u32.unpack(self._read_exact(4))
        step = decode_draft_step(self._read_exact(blen))
        if step.vocab != self.vocab:
            raise ProtocolError(
                f"draft proxy vocab mismatch: {step.vocab} vs {self.vocab}"
            )
        return step

    def close(self) -> None:
        if self._sock is not None:
            self._sock.close()
            self._sock = None


def llama_vocab(base_url: str, timeout: float = 10.0) -> tuple[int, int]:
    """(n_vocab, fingerprint) from llama.cpp GET /props. Builds that do not
    report n_vocab fingerprint the endpoint's tokenize of a fixed probe
    instead: the same tokenizer returns the same ids on any host, which is
    what the SF1 handshake actually needs."""
    with urllib.request.urlopen(f"{base_url.rstrip('/')}/props", timeout=timeout) as resp:
        props = json.load(resp)
    model_path = props.get("model_path", "")
    n_vocab = int(props.get("n_vocab", 0) or 0)
    if n_vocab:
        return n_vocab, int.from_bytes(
            hashlib.sha256(f"{model_path}:{n_vocab}".encode()).digest()[:8], "little"
        )
    probe = llama_tokenize(base_url, "spec fabric vocab probe 0123456789", timeout)
    return 0, int.from_bytes(
        hashlib.sha256(json.dumps(probe).encode()).digest()[:8], "little"
    )


def llama_tokenize(base_url: str, text: str, timeout: float = 30.0) -> list[int]:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/tokenize",
        data=json.dumps({"content": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return [int(t) for t in json.load(resp)["tokens"]]


def llama_detokenize(base_url: str, tokens: Sequence[int], timeout: float = 30.0) -> str:
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/detokenize",
        data=json.dumps({"tokens": list(tokens)}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return str(json.load(resp).get("content", ""))


def llama_apply_template(
    base_url: str, messages: Sequence[Mapping[str, object]], timeout: float = 30.0
) -> str:
    """Chat-template rendering on the engine that owns the tokenizer."""
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/apply-template",
        data=json.dumps({"messages": list(messages)}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        prompt = json.load(resp).get("prompt")
    if not isinstance(prompt, str):
        raise ProtocolError("apply-template returned no prompt")
    return prompt
