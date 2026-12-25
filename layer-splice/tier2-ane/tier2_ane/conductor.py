"""Active control plane: the device scores actions while the target verifies; the target alone commits.

The conductor never advances a cache or picks a token. Every boundary it answers four
questions — how deep to speculate, which scorer may propose, whether the page rescoring
for the next KV block should already run, and how large a certified page budget to buy —
and hands the answers to the same exact verifier every arm uses. A wrong answer can only
waste a proposal; it cannot move the committed stream off the target's greedy path.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from time import perf_counter_ns as clock
from typing import Mapping, Sequence

import numpy as np

from .horizon import WIDTH

# Feature layout inside the 256-wide fp16 query row. Groups are one-hot bins.
LAGS = 3
SUFFIX_CLASSES = 32
GROUPS = dict(
    suffix=(0, LAGS * SUFFIX_CLASSES),   # 96: three lag positions, 32 token classes each
    entropy=(96, 104),                   # 8: last committed row softmax entropy (nats)
    accept=(104, 112),                   # 8: live acceptance EMA bin
    commit=(112, 120),                   # 8: last committed span length bin
    pending=(120, 124),                  # 4: page-rescore jobs still in flight
    phase=(124, 132),                    # 8: position inside the current KV block
    pressure=(132, 140),                 # 8: KV watermark bin
    miss=(140, 148),                     # 8: consecutive missed policy deadlines
    conf=(148, 156),                     # 8: last span's mean drafter confidence
)

# Action layout inside the 256-wide fp16 score row. Argmax is taken per group.
WIDTHS = (0, 1, 2, 3, 4)   # what every host gets. Deeper drafts lost on an M1 Ultra (8-row p50
                           # 37ms vs ~18ms at 4, mac-desktop 2026-12-19): see paying_widths
MAX_WIDTH = 7              # exact_rows verifies at most 8 rows; the score row has 8 width slots
WIDE_ACCEPT = 0.95         # a host gets a deeper width if it pays while nearly every token is accepted
ACCEPT_MEMORY = 0.9        # what each round leaves of the older evidence for the live acceptance rate
PREFETCH = (0, 1, 2)          # rescore blocks ahead of demand
SOURCES = ('auto', 'bank', 'mlp', 'none')
BUDGETS = (4, 8, 12, 16, 24, 32, 48, 64)
ACTION_GROUPS = dict(
    width=(0, MAX_WIDTH + 1),   # a policy uses the first len(widths) slots
    prefetch=(8, 8 + len(PREFETCH)),
    source=(11, 11 + len(SOURCES)),
    budget=(15, 15 + len(BUDGETS)),
)

# Entropy of the committed row's softmax, in nats. Edges chosen so a near-deterministic
# continuation (peak > ~0.95) lands in bins 0-1 and uniform over ~150k sits past bin 6.
ENTROPY_EDGES = (0.02, 0.1, 0.3, 0.7, 1.5, 3.0, 6.0)
# Live rows carry a geometric-acceptance benefit: each bin implies a per-token proposal
# accept probability p, and a width column scores scale * sum(p**k for k in 1..w). The
# sum saturates, so the argmax lands inside the width set instead of only 0 or 8.
_BENEFIT_P = {
    'accept': (0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95, 0.99),
    'entropy': (0.97, 0.90, 0.75, 0.60, 0.45, 0.30, 0.15, 0.05),
    'commit': (0.10, 0.25, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90),
    'conf': (0.05, 0.20, 0.40, 0.55, 0.70, 0.80, 0.90, 0.97),
}
_BENEFIT_SCALE = {'accept': 1.0, 'entropy': 0.8, 'commit': 0.5, 'conf': 0.5}
_MISS_W = (0.0, -0.05, -0.10, -0.20, -0.30, -0.40, -0.50, -0.60)
_BUDGET_PRESSURE = 0.05

MISS_LIMIT = 3
SLEEP_ROUNDS = 8
EVICT_AFTER = 8
PROBE_EVERY = 8      # refusal rounds before one exploratory probe round
PROBE_MAX_WAIT = 64  # each unrecovered probe doubles the wait, capped here
PROBE_WIDTH = 1      # the cheapest real evidence: one proposed row


@dataclass(frozen=True)
class Decision:
    """Everything the conductor is allowed to move. Proposals and scheduling only."""

    width: int
    source: str
    prefetch: int
    budget: int
    probe: bool = False


DEFAULT = Decision(width=3, source='auto', prefetch=0, budget=16)


def paying_widths(verify_ms: Mapping[int, float], accept: float = WIDE_ACCEPT) -> tuple[int, ...]:
    """WIDTHS plus every deeper width that this host's own verify times make worthwhile.

    verify_ms maps a row count, the anchor plus its drafts, to the wall time of one verify
    batch. A deeper width stays only if it commits more tokens per ms than every shallower
    one when each token is accepted with probability accept. The chip's name is not evidence:
    the cap of 4 was measured on an Ultra.
    """
    rate = {}
    for width in range(MAX_WIDTH + 1):
        elapsed = verify_ms[width + 1]
        if not (np.isfinite(elapsed) and elapsed > 0):
            raise ValueError('verify times must be positive and finite')
        rate[width] = sum(accept ** k for k in range(width + 1)) / elapsed
    deeper = range(WIDTHS[-1] + 1, MAX_WIDTH + 1)
    return WIDTHS + tuple(w for w in deeper if rate[w] > max(rate[v] for v in range(w)))


def _bin(value: float, edges: Sequence[float]) -> int:
    return int(np.searchsorted(np.asarray(edges), value))


def row_entropy(logits_row: np.ndarray) -> float:
    """Softmax entropy of one committed row, in nats. The fp64 reference for exact_rows.row_entropies."""
    logits = np.asarray(logits_row, dtype=np.float64)
    logits -= logits.max()
    p = np.exp(logits)
    p /= p.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def _match_lengths(tokens: Sequence[int]) -> list[tuple[tuple[int, ...], int]]:
    """For each position, how many tokens the most recent earlier same-suffix continuation matched.

    Supervision is prompt-local: an earlier context that kept matching predicts how far a
    proposal under this suffix is likely to run before the verifier cuts it.
    """
    last: dict[tuple[int, ...], int] = {}
    out = []
    for pos in range(LAGS, len(tokens)):
        ctx = tuple(tokens[pos - LAGS:pos])
        j = last.get(ctx)
        n = 0
        if j is not None:
            while pos + n < len(tokens) and j + n < pos and tokens[j + n] == tokens[pos + n]:
                n += 1
        last[ctx] = pos
        out.append((ctx, n))
    return out


class Policy:
    """One 256x256 fp16 action tile. Same weights on the device and on CPU."""

    def __init__(self, prompt: Sequence[int], *, verify_cost_us: float = 900.0,
                 widths: Sequence[int] = WIDTHS):
        tokens = tuple(prompt)
        self.widths = tuple(widths)
        deeper = self.widths[len(WIDTHS):]
        if (self.widths != WIDTHS + tuple(sorted({*deeper}))
                or any(not WIDTHS[-1] < w <= MAX_WIDTH for w in deeper)):
            raise ValueError(f'expected {WIDTHS} plus increasing widths up to {MAX_WIDTH}')
        if len(tokens) < LAGS + 2 or verify_cost_us <= 0:
            raise ValueError('expected a prompt longer than the feature lags and a positive verify cost')
        # Marginal verify cost per proposed row, in decision-score units.
        self._width_cost = 0.4 * verify_cost_us / 1000.0
        self.weights = self._build(tokens, self.widths)
        if not np.isfinite(self.weights).all():
            raise ValueError('non-finite policy weights')

    @staticmethod
    def _build(tokens: Sequence[int], widths: Sequence[int]) -> np.ndarray:
        """score(action | features) = expected accepted tokens minus verify cost.

        Suffix rows carry the prompt's own continuation statistics, factored per lag
        (disclosed: order-insensitive). Unseen contexts score zero — the live accept
        EMA decides there, not a zero-match pessimism. Live rows carry the documented
        control-law priors.
        """
        w = np.zeros((WIDTH, WIDTH), dtype=np.float64)
        samples = _match_lengths(tokens)
        seen = [m for _, m in samples if m > 0]

        def gain(match, width):
            return min(match, width) * 0.5

        # Global prior over seen contexts only — keeps unseen suffixes neutral.
        for col, width in enumerate(widths):
            if seen:
                w[0, col] = 0.5 * float(np.mean([gain(m, width) for m in seen]))
        # Factored per-lag context tables.
        for lag in range(LAGS):
            for cls in range(SUFFIX_CLASSES):
                rows = [m for (ctx, m) in samples if ctx[lag] % SUFFIX_CLASSES == cls and m > 0]
                if not rows:
                    continue
                row = lag * SUFFIX_CLASSES + cls
                for col, width in enumerate(widths):
                    w[row, col] = 0.5 * float(np.mean([gain(m, width) for m in rows]))
        # Live priors: concave geometric-acceptance benefit per live feature.
        for name, probs in _BENEFIT_P.items():
            scale = _BENEFIT_SCALE[name]
            for b, p in enumerate(probs):
                row = GROUPS[name][0] + b
                for col, width in enumerate(widths):
                    w[row, col] = scale * sum(p ** k for k in range(1, width + 1))
        for b in range(8):
            base = GROUPS['miss'][0] + b
            for col, width in enumerate(widths):
                w[base, col] = _MISS_W[b] * width
        for b in range(4):
            row = GROUPS['pending'][0] + b
            # A rescore still in flight argues against starting deeper prefetch.
            for col, pf in enumerate(PREFETCH):
                w[row, 8 + col] = (0.2, 0.0, -0.4)[pf] * (b + 1) / 4.0
        for b in range(8):
            row = GROUPS['pressure'][0] + b
            for col, k in enumerate(BUDGETS):
                w[row, 15 + col] = -_BUDGET_PRESSURE * k * (b / 7.0)
            row = GROUPS['phase'][0] + b
            # Late in a block, prefetching the next rescore is most valuable.
            w[row, 8 + 1] = 0.3 * (b / 7.0)
            w[row, 8 + 2] = 0.15 * (b / 7.0)
        # Source priors: auto is neutral; pinning a source needs its EMA to argue for it.
        for col in range(*ACTION_GROUPS['source']):
            w[:, col] = 0.0
        return w.astype(np.float16)

    def features(self, history: Sequence[int], live: 'LiveStats') -> np.ndarray:
        x = np.zeros(WIDTH, dtype=np.float16)
        tail = (0,) * LAGS + tuple(history[-LAGS:])
        for lag, token in enumerate(tail[-LAGS:]):
            x[lag * SUFFIX_CLASSES + token % SUFFIX_CLASSES] = 1
        x[GROUPS['entropy'][0] + _bin(live.entropy, ENTROPY_EDGES)] = 1
        x[GROUPS['accept'][0] + min(7, int(live.accept_ema * 8))] = 1
        x[GROUPS['commit'][0] + min(7, live.last_commit)] = 1
        x[GROUPS['pending'][0] + min(3, live.kv_pending)] = 1
        x[GROUPS['phase'][0] + min(7, live.phase * 8 // 128)] = 1
        x[GROUPS['pressure'][0] + min(7, int(live.kv_pressure * 8))] = 1
        x[GROUPS['miss'][0] + min(7, live.miss_streak)] = 1
        x[GROUPS['conf'][0] + min(7, int(live.confidence * 8))] = 1
        return x

    def cpu(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float32) @ self.weights.astype(np.float32)

    def decide(self, scores: np.ndarray) -> Decision:
        scores = np.asarray(scores, dtype=np.float32).copy()
        if scores.shape != (WIDTH,) or not np.isfinite(scores).all():
            raise ValueError('invalid policy scores')
        groups = {**ACTION_GROUPS, 'width': (0, len(self.widths))}
        a, b = groups['width']
        scores[a:b] -= [w * self._width_cost for w in self.widths]
        pick = {name: int(np.argmax(scores[a:b])) for name, (a, b) in groups.items()}
        return Decision(width=self.widths[pick['width']], source=SOURCES[pick['source']],
                        prefetch=PREFETCH[pick['prefetch']], budget=BUDGETS[pick['budget']])


class LiveStats:
    """The mutable feature inputs a caller updates at each boundary."""

    def __init__(self):
        self.entropy = 1.0
        self.accept_ema = 0.5
        self.kept = self.tried = 0.0  # draft tokens accepted, and compared with the target
        self.last_commit = 1
        self.kv_pending = 0
        self.phase = 0
        self.kv_pressure = 0.0
        self.miss_streak = 0
        self.confidence = 0.0

    def note_outcome(self, accepted: int, offered: int, committed: int, entropy: float) -> None:
        # offered == 0 is no observation — a refused or undrafted round carries no
        # acceptance evidence, so it must not move the EMA either direction.
        if offered:
            self.accept_ema = 0.75 * self.accept_ema + 0.25 * (accepted / offered)
            # The first rejected token is compared, the ones behind it are not.
            self.kept = ACCEPT_MEMORY * self.kept + accepted
            self.tried = ACCEPT_MEMORY * self.tried + min(accepted + 1, offered)
        self.last_commit = committed
        self.entropy = entropy

    @property
    def token_accept(self) -> float:
        """How likely the target is to accept one more draft token. Zero until a draft was compared.

        accept_ema is the accepted share of a whole draft, which falls as drafts get deeper
        even when the drafter is no worse. Break-even widths need the rate per token.
        """
        return self.kept / self.tried if self.tried else 0.0


class _Source:
    """One proposal engine with live health. Sleeps after repeated missed deadlines."""

    def __init__(self, name, worker):
        self.name = name
        self.worker = worker
        self.offered = self.accepted = self.missed = 0
        self.asleep_until = 0

    def awake(self, step: int) -> bool:
        return step >= self.asleep_until


class Conductor:
    """The owner of every boundary decision. Fail-closed: any miss lands on DEFAULT."""

    def __init__(self, policy: Policy, project, sources=None, *, miss_limit=MISS_LIMIT,
                 sleep_rounds=SLEEP_ROUNDS, verify_ms: Mapping[int, float] | None = None):
        self.policy = policy
        self.project = project
        self.verify_ms = verify_ms  # this host's time per row count. Without it no draft passes WIDTHS.
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='conductor')
        self.miss_limit = miss_limit
        self.sleep_rounds = sleep_rounds
        self.sources = {name: _Source(name, w) for name, w in (sources or {}).items()}
        self.live = LiveStats()
        self.pending = None
        self._fresh = False  # pending belongs to the current round
        self.ticket = None
        self._offered = None
        self.step_count = 0
        self.missed = 0
        self.decisions: list[Decision] = []
        self.policy_us: list[float] = []
        self.evict_streaks: dict[int, int] = {}
        # Measured round costs. Both lazily seeded — a wrong seed would bend the learned
        # ratio for many rounds, so each EWM starts on its first real observation.
        self._step_ms: float | None = None
        self._row_ms: float | None = None
        self._refusal_streak = 0
        self._probe_wait = PROBE_EVERY

    def observe_round(self, elapsed_ms: float, width: int) -> None:
        """Fold one measured verify batch's wall time back into the width-cost term.

        A width-0 batch costs one decode step; extra rows add a marginal cost each.
        The ratio row/step is the true price of a proposed token in saved-token units —
        the prior badly undercharges it when verify batches are expensive.
        """
        if not np.isfinite(elapsed_ms) or elapsed_ms < 0:
            raise ValueError('a round observation needs a finite non-negative elapsed ms')
        if width <= 0:
            self._step_ms = elapsed_ms if self._step_ms is None else 0.9 * self._step_ms + 0.1 * elapsed_ms
        elif self._step_ms is not None:
            # Amortized price of one proposed row: its share of the whole batch. Wide
            # batches are superlinear on real hardware, and this measures that directly.
            ratio = elapsed_ms / ((width + 1) * self._step_ms)
            self._row_ms = ratio if self._row_ms is None else 0.9 * self._row_ms + 0.1 * ratio
        if self._step_ms is not None and self._row_ms is not None:
            self.policy._width_cost = max(0.05, min(4.0, self._row_ms))

    def _paying(self, width: int) -> int:
        """The deepest width up to this one that pays at the acceptance seen so far.

        The policy's own width scores do not know this host's break-even points. Left alone they
        keep drafting deep on a repetitive prompt whose drafts are mostly rejected.
        """
        if width <= WIDTHS[-1]:
            return width
        if self.verify_ms is None:
            return WIDTHS[-1]
        paying = paying_widths(self.verify_ms, min(self.live.token_accept, WIDE_ACCEPT))
        return max(w for w in paying if w <= width)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.pool.shutdown()
        for src in self.sources.values():
            close = getattr(src.worker, '__exit__', None)
            if close:
                src.worker.__exit__(None, None, None)

    def _score(self, suffix):
        start = clock()
        x = self.policy.features(suffix, self.live)
        scores = self.project(x.astype(np.float16))
        return start, clock(), scores

    def begin(self, history: Sequence[int]):
        """Submit the policy score, then start every awake source. Call while the GPU verifies.

        At most one policy job is in flight. A late one still holds the engine, so queueing
        another behind it would only make the next boundary late too: this round goes without,
        and commit counts the miss once.
        """
        self._fresh = self.pending is None or self.pending.done()
        if self._fresh:
            if self.pending is not None:
                self.pending.result()  # Surface faults even if the last result missed its deadline.
            # First on the engine: commit never waits for the policy, but it does join a source.
            self.pending = self.pool.submit(self._score, tuple(history))
        ticket = {}
        for src in self.sources.values():
            if src.awake(self.step_count):
                ticket[src.name] = src.worker.start(history)
        self.ticket = ticket
        return ticket

    def commit(self, committed: Sequence[int], entropy: float) -> tuple[tuple[int, ...], Decision]:
        """Consume the boundary. Returns the next draft and the decision that produced it."""
        self.step_count += 1
        fresh, self._fresh = self._fresh, False
        if not fresh or not self.pending.done():
            self.missed += 1
            self.live.miss_streak += 1
            decision = DEFAULT
        else:
            start, end, scores = self.pending.result()
            self.pending = None
            self.policy_us.append((end - start) / 1000)
            self.live.miss_streak = 0
            try:
                decision = self.policy.decide(scores)
            except ValueError:
                decision = DEFAULT
            decision = replace(decision, width=self._paying(decision.width))
        if decision.width == 0:
            self._refusal_streak += 1
            if self._refusal_streak >= self._probe_wait:
                # Refusal earns no evidence — a probe round re-samples the true
                # acceptance rate so a workload that turns speculatable is found.
                decision = replace(decision, width=PROBE_WIDTH, probe=True)
                self._refusal_streak = 0
                self._probe_wait = min(self._probe_wait * 2, PROBE_MAX_WAIT)
        else:
            self._refusal_streak = 0
            self._probe_wait = PROBE_EVERY
        src = self._steer(decision.source)
        draft: tuple[int, ...] = ()
        if src is not None and decision.width > 0:
            job = self.ticket.pop(src.name, None)
            if job is not None:
                draft = tuple(src.worker.finish(job, committed, decision.width))
                if not draft:
                    src.missed += 1
                    if src.missed >= self.miss_limit:
                        src.asleep_until = self.step_count + self.sleep_rounds
                        src.missed = 0
                else:
                    src.offered += len(draft)
                    src.missed = 0
        # Jobs from sources the steering did not pick this round are dropped, not missed:
        # their scorers were not late, their proposals simply went unused.
        self.ticket = {}
        self.decisions.append(decision)
        self._offered = (src.name, draft) if src is not None and draft else None
        return draft, decision

    def settle(self, committed: Sequence[int], entropy: float) -> None:
        """Score the previous draft against what the target actually committed."""
        offered = self._offered
        self._offered = None
        accepted = 0
        if offered is not None:
            name, draft = offered
            for a, b in zip(draft, committed, strict=False):
                if a != b:
                    break
                accepted += 1
            self.sources[name].accepted += accepted
        self.live.note_outcome(accepted, len(draft) if offered else 0, len(committed), entropy)

    def decide_page(self, history: Sequence[int]) -> Decision:
        """Synchronous CPU policy call for the KV boundary, where the device is busy rescoring."""
        x = self.policy.features(history, self.live)
        try:
            return self.policy.decide(self.policy.cpu(x))
        except ValueError:
            return DEFAULT

    def _steer(self, asked: str) -> _Source | None:
        awake = {n: s for n, s in self.sources.items() if s.awake(self.step_count)}
        if not awake:
            return None
        if asked != 'auto':
            return awake.get(asked) or next(iter(awake.values()))
        def rate(s):
            return (s.accepted / s.offered) if s.offered else 0.5
        return max(awake.values(), key=rate)

    def note_selection(self, selected: np.ndarray, candidates: int) -> None:
        """One certified selection per step; pages absent for EVICT_AFTER steps become evictable."""
        present = set(int(p) for p in selected)
        for page in list(self.evict_streaks):
            if page in present:
                del self.evict_streaks[page]
        for page in range(candidates):
            if page not in present:
                self.evict_streaks[page] = self.evict_streaks.get(page, 0) + 1

    def evictable(self) -> list[int]:
        return sorted(p for p, streak in self.evict_streaks.items() if streak >= EVICT_AFTER)
