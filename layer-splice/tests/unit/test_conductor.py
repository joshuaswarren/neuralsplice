"""The conductor steers proposals and scheduling only; its decisions can never move the commit."""

import sys
from pathlib import Path
from threading import Event

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tier2-ane'))
from tier2_ane.conductor import (  # noqa: E402
    BUDGETS, DEFAULT, MAX_WIDTH, Conductor, Policy, PROBE_EVERY, PROBE_WIDTH, WIDTHS,
    paying_widths, row_entropy,
)
from tier2_ane.horizon import WIDTH  # noqa: E402

PROMPT = [3, 7, 8, 21, 4, 7, 8, 22, 3, 7, 8, 23, 4, 7, 8, 24, 3, 7, 8, 25, 9, 9, 9, 9]


class Scorer:
    """A source whose proposals and latency are fully scripted."""

    def __init__(self, drafts, gate=None):
        self.drafts = list(drafts)
        self.gate = gate
        self.started = []
        self.finished = []

    def start(self, history):
        self.started.append(tuple(history))
        return object()

    def finish(self, job, committed, limit):
        self.finished.append((tuple(committed), limit))
        if self.gate is not None:
            assert self.gate.wait(3)
        if not self.drafts:
            return ()
        return tuple(self.drafts.pop(0))[:limit]


def conductor(project=None, sources=None, widths=WIDTHS, **options):
    policy = Policy(PROMPT, widths=widths)
    return Conductor(policy, project or policy.cpu, sources, **options)


def test_policy_tile_is_fp16_finite_and_prompt_shaped():
    policy = Policy(PROMPT)
    assert policy.weights.shape == (WIDTH, WIDTH)
    assert policy.weights.dtype == np.float16
    assert np.isfinite(policy.weights).all()
    x = policy.features(PROMPT[-3:], policy_live())
    np.testing.assert_allclose(policy.cpu(x), x @ policy.weights.astype(np.float32))


def test_short_history_pads_suffix_rows():
    policy = Policy(PROMPT)
    x = policy.features([7], policy_live())
    assert x[0:96].sum() == 3


def policy_live():
    from tier2_ane.conductor import LiveStats
    return LiveStats()


def test_entropy_separates_peaked_from_flat():
    rng = np.random.default_rng(1)
    flat = rng.random(1000) * 8 - 4
    peaked = np.zeros(1000)
    peaked[42] = 20
    assert row_entropy(peaked) < 0.05
    assert row_entropy(flat) > 5
    assert row_entropy(np.zeros(10)) == pytest.approx(np.log(10))


def test_decide_reads_each_action_group_by_argmax():
    policy = Policy(PROMPT)
    scores = np.full(WIDTH, -9.0, dtype=np.float32)
    scores[3] = 1.0    # width group: WIDTHS[3] == 3
    scores[9] = 1.0    # prefetch group: PREFETCH[1] == 1
    scores[13] = 1.0   # source group: SOURCES[2] == 'mlp'
    scores[19] = 1.0   # budget group: BUDGETS[4] == 24
    decision = policy.decide(scores)
    assert (decision.width, decision.prefetch, decision.source, decision.budget) == (3, 1, 'mlp', 24)


# Row count -> verify ms. The M1 Ultra receipt of 2026-12-19 has only ~18 ms at 4 and 37 ms at 8,
# plus 88.8 tok/s for plain decode. The other counts are filled in between them, not measured.
ULTRA_2026_12_19 = {1: 11, 2: 14, 3: 16, 4: 18, 5: 22, 6: 27, 7: 32, 8: 37}
FLAT = dict.fromkeys(range(1, MAX_WIDTH + 2), 10)


@pytest.mark.parametrize(('verify_ms', 'deeper'), [
    (ULTRA_2026_12_19, ()),
    (FLAT, (5, 6, 7)),
    ({**FLAT, 6: 30, 7: 30}, (7,)),  # only a full batch pays
    ({**FLAT, 6: 12.5, 7: 14, 8: 15.5}, ()),  # wins only if every token is accepted
])
def test_deeper_widths_need_a_measured_win(verify_ms, deeper):
    assert paying_widths(verify_ms) == WIDTHS + deeper


@pytest.mark.parametrize('bad', [0, -1, float('nan'), float('inf')])
def test_bad_verify_times_are_rejected(bad):
    with pytest.raises(ValueError, match='positive and finite'):
        paying_widths({**FLAT, 3: bad})


@pytest.mark.parametrize('widths', [
    (0, 1, 2, 3), (0, 1, 2, 3, 4, 8), (0, 1, 2, 3, 4, 6, 5), (0, 1, 2, 3, 4, 5, 5)])
def test_a_policy_rejects_widths_the_verifier_or_tile_cannot_hold(widths):
    with pytest.raises(ValueError, match='increasing widths'):
        Policy(PROMPT, widths=widths)


def test_deeper_widths_add_columns_and_leave_the_rest_of_the_tile_alone():
    base, wide = Policy(PROMPT), Policy(PROMPT, widths=(*WIDTHS, 5, 7))
    changed = np.flatnonzero((base.weights != wide.weights).any(axis=0))
    assert changed.tolist() == [5, 6]


def test_a_confident_wide_policy_drafts_to_its_deepest_width():
    live = policy_live()
    live.entropy, live.accept_ema, live.last_commit, live.confidence = 0.01, 1.0, 8, 1.0
    picked = []
    for widths in (WIDTHS, (*WIDTHS, 5, 6, 7)):
        policy = Policy(PROMPT, widths=widths)
        picked.append(policy.decide(policy.cpu(policy.features((), live))).width)
    assert picked == [4, 7]


RISING = {rows: 10 + rows for rows in range(1, MAX_WIDTH + 2)}  # each extra row costs a tenth of a plain step
EVERY_WIDTH = (*WIDTHS, 5, 6, 7)


def ask_for_seven(verify_ms, kept, tried):
    """The width a round gets when the policy asks for 7 and this many draft tokens were accepted so far."""
    scores = np.full(WIDTH, -9.0, dtype=np.float16)
    scores[7] = 9.0
    with conductor(lambda x: scores, {'a': Scorer([range(7)])}, EVERY_WIDTH, verify_ms=verify_ms) as c:
        c.live.kept, c.live.tried = kept, tried
        c.begin([3, 7])
        c.pending.result(timeout=3)
        draft, decision = c.commit((8,), 0.1)
        assert len(draft) == decision.width
        return decision.width


@pytest.mark.parametrize(('verify_ms', 'kept', 'tried', 'width'), [
    (RISING, 19, 20, 7),
    (RISING, 16, 20, 6),    # at 80% the seventh token no longer pays for its row
    (RISING, 6, 20, 4),
    (FLAT, 6, 20, 7),       # extra rows are free here, so even poor drafts may be deep
    (RISING, 0, 0, 4),      # nothing was compared yet
    (None, 20, 20, 4),      # nobody timed this host
])
def test_a_deep_draft_has_to_pay_at_the_live_acceptance(verify_ms, kept, tried, width):
    assert ask_for_seven(verify_ms, kept, tried) == width


def test_live_acceptance_is_per_token_whatever_the_draft_depth():
    """accept_ema calls the same drafter worse when it drafts deeper. token_accept must not."""
    rates = {}
    for width in (1, 4, 7):
        live, rng = policy_live(), np.random.default_rng(3)
        seen = []
        for _ in range(4000):
            kept = int(np.argmin(np.append(rng.random(width) < 0.8, False)))
            live.note_outcome(kept, width, kept + 1, 0.1)
            seen.append((live.token_accept, live.accept_ema))
        rates[width] = np.mean(seen, axis=0)
    assert [rates[w][0] for w in rates] == pytest.approx([0.8] * 3, abs=0.03)
    assert rates[1][1] - rates[7][1] > 0.25


@pytest.mark.parametrize('accept', [0.3, 0.7, 0.95])
def test_measured_deep_widths_do_not_lose_to_the_cap_of_four(accept):
    """Whole rounds on a repetitive prompt, whose statistics always ask for the deepest draft."""
    def tokens_per_ms(widths):
        policy = Policy(PROMPT * 8, widths=widths)
        rng, tokens, ms, draft = np.random.default_rng(5), 0, 0, ()
        with Conductor(policy, policy.cpu, {'a': Scorer([[1] * 7] * 400)}, verify_ms=RISING) as c:
            for _ in range(400):
                c.begin(PROMPT[-3:])
                c.pending.result(timeout=3)
                elapsed = RISING[len(draft) + 1]
                c.observe_round(elapsed, len(draft))
                kept = int(np.argmin(np.append(rng.random(len(draft)) < accept, False)))
                committed = (1,) * kept + (2,)
                c.settle(committed, 0.3)
                tokens, ms = tokens + len(committed), ms + elapsed
                draft, _ = c.commit(committed, 0.3)
        return tokens / ms

    capped, deep = tokens_per_ms(WIDTHS), tokens_per_ms(EVERY_WIDTH)
    assert deep > 0.97 * capped
    if accept == 0.95:
        assert deep > 1.15 * capped


def test_decide_rejects_bad_scores():
    policy = Policy(PROMPT)
    with pytest.raises(ValueError):
        policy.decide(np.full(WIDTH, np.nan, dtype=np.float32))
    with pytest.raises(ValueError):
        policy.decide(np.zeros(8, dtype=np.float32))


def test_missed_policy_deadline_falls_back_to_default():
    release = Event()
    policy = Policy(PROMPT)

    def stalled(x):
        assert release.wait(3)
        return x @ policy.weights.astype(np.float32)

    with conductor(stalled, {'a': Scorer([(5, 6)])}) as c:
        c.begin([3, 7])
        draft, decision = c.commit((8,), 0.1)
        assert decision == DEFAULT
        assert c.missed == 1
        release.set()


def test_a_late_policy_job_blocks_no_one_and_counts_one_miss_per_round():
    policy = Policy(PROMPT)
    release = Event()
    scored = []

    def stalled(x):
        scored.append(x)
        if len(scored) == 1:
            assert release.wait(3)
        return policy.cpu(x)

    with conductor(stalled) as c:
        for rounds in (1, 2, 3):  # the first job never lands in time
            c.begin([3, 7])
            assert c.commit((8,), 0.1)[1] == DEFAULT
            assert c.missed == c.live.miss_streak == rounds
        release.set()
        c.pending.result(timeout=3)
        # Its scores belong to round 1, so round 4 must not act on them.
        assert c.commit((8,), 0.1)[1] == DEFAULT
        assert len(scored) == 1
        c.begin([3, 7])
        c.pending.result(timeout=3)
        c.commit((8,), 0.1)
        assert len(scored) == 2 and c.live.miss_streak == 0


def test_device_entropy_lands_in_the_same_bin_as_the_reference():
    mx = pytest.importorskip("mlx.core")
    pytest.importorskip("mlx_lm")
    from tier2_ane.conductor import ENTROPY_EDGES
    from tier2_ane.exact_rows import row_entropies

    rng = np.random.default_rng(14)
    rows = rng.standard_normal((12, 50_000)) * np.linspace(0.1, 9, 12)[:, None]
    rows[0, 7] = 60  # one certain token
    rows[1, ::2] = -np.inf  # masked tokens carry no probability
    got = row_entropies(mx.array(rows.astype(np.float16))).tolist()
    want = [row_entropy(row) for row in rows.astype(np.float16)]
    # The narrowest bin is 0.08 nats. MLX's CPU sums run in order and drift about 1e-4 here; Metal's, 1e-5.
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-3)
    assert list(np.searchsorted(ENTROPY_EDGES, got)) == list(np.searchsorted(ENTROPY_EDGES, want))


def test_consumed_policy_score_drives_the_width():
    policy = Policy(PROMPT)
    scores = np.full(WIDTH, -9.0, dtype=np.float16)
    scores[0] = 1.0  # width 0: no speculation
    with conductor(lambda x: scores, {'a': Scorer([(5, 6, 7, 8)])}) as c:
        c.begin([3, 7])
        c.pending.result(timeout=3)
        draft, decision = c.commit((8,), 0.1)
        assert decision.width == WIDTHS[0] == 0
        assert draft == ()


def test_auto_steering_follows_measured_acceptance():
    good = Scorer([(5, 6, 7)])
    bad = Scorer([(50, 60)])
    scores = np.full(WIDTH, -9.0, dtype=np.float16)
    scores[3] = 1.0   # width 3
    scores[11] = 1.0  # source 'auto'
    with conductor(lambda x: scores, {'bad': bad, 'good': good}) as c:
        c.sources['good'].offered, c.sources['good'].accepted = 10, 9
        c.sources['bad'].offered, c.sources['bad'].accepted = 10, 1
        c.begin([3, 7])
        c.pending.result(timeout=3)
        draft, _ = c.commit((8,), 0.1)
        assert draft == (5, 6, 7)
        assert good.finished and not bad.finished


def test_empty_proposals_sleep_a_source_instead_of_stalling():
    dry = Scorer([(), (), ()])
    scores = np.full(WIDTH, -9.0, dtype=np.float16)
    scores[3] = 1.0
    scores[12] = 1.0  # pin 'bank'; unknown to the source map, so the only awake source serves
    with conductor(lambda x: scores, {'dry': dry}) as c:
        for _ in range(3):
            c.begin([3, 7])
            c.pending.result(timeout=3)
            c.commit((8,), 0.1)
            c.settle((8, 9), 0.1)
        assert c.sources['dry'].asleep_until > c.step_count


def test_eviction_ledger_marks_only_persistent_absentees():
    with conductor() as c:
        selected = np.array([1, 2, 3])
        for _ in range(8):
            c.note_selection(selected, 8)
        assert set(c.evictable()) == {0, 4, 5, 6, 7}
        c.note_selection(np.array([0, 1, 2, 3]), 8)
        assert 0 not in c.evictable()


def test_decide_page_stays_inside_the_action_space():
    with conductor() as c:
        for entropy in (0.0, 0.05, 2.0, 7.0):
            c.live.entropy = entropy
            decision = c.decide_page(())
            assert decision.width in WIDTHS
            assert decision.budget in BUDGETS
            assert decision.prefetch in (0, 1, 2)
            assert decision.source in ('auto', 'bank', 'mlp', 'none')


def test_high_entropy_shrinks_the_width_choice():
    with conductor() as c:
        c.live.entropy = 0.01
        low = c.decide_page(()).width
        c.live.entropy = 7.0
        high = c.decide_page(()).width
    assert low > high


def test_observe_round_learns_true_row_cost():
    c = conductor()
    prior = c.policy._width_cost
    # rounds where a 3-wide batch costs ~4x a plain step teach the ratio ~1.0
    for _ in range(20):
        c.observe_round(10.0, 0)
        c.observe_round(40.0, 3)
    assert c.policy._width_cost > prior
    assert 0.5 < c.policy._width_cost <= 4.0


def test_observe_round_clamps_and_ignores_bad_rows():
    c = conductor()
    c.observe_round(1000.0, 6)
    c.observe_round(1000.0, 6)
    assert c.policy._width_cost <= 4.0
    c.observe_round(0.0, 3)  # row <= 0 is dropped, never NaNs the cost
    assert c.policy._width_cost > 0


def test_refusal_rounds_do_not_decay_accept_ema():
    scores = np.full(WIDTH, -9.0, dtype=np.float16)
    scores[0] = 1.0  # the policy keeps refusing
    with conductor(lambda x: scores, {'a': Scorer([(5,)])}) as c:
        c.live.accept_ema = 0.8
        for _ in range(4):  # below PROBE_EVERY, so no probe muddies the check
            c.begin([3, 7])
            c.pending.result(timeout=3)
            draft, decision = c.commit((8,), 0.1)
            assert decision.width == 0 and draft == ()
            c.settle((8,), 0.1)
        assert c.live.accept_ema == 0.8


def test_probe_round_resamples_acceptance_after_refusals():
    scores = np.full(WIDTH, -9.0, dtype=np.float16)
    scores[0] = 1.0  # refusing; the probe still asks the source for one row
    with conductor(lambda x: scores, {'a': Scorer([(5,)])}) as c:
        c.live.accept_ema = 0.0
        for i in range(PROBE_EVERY):
            c.begin([3, 7])
            c.pending.result(timeout=3)
            draft, decision = c.commit((8,), 0.1)
            if i < PROBE_EVERY - 1:
                assert decision.width == 0 and not decision.probe
                c.settle((8,), 0.1)
        assert decision.probe and decision.width == PROBE_WIDTH
        assert draft == (5,)
        c.settle((5, 8), 0.1)  # the probe row is accepted
        assert c.live.accept_ema == 0.25  # 0.75*0 + 0.25*1 — real evidence landed
        assert c._probe_wait == PROBE_EVERY * 2


def test_unrecovered_probe_backoff_doubles_and_caps():
    scores = np.full(WIDTH, -9.0, dtype=np.float16)
    scores[0] = 1.0
    dry = Scorer([() for _ in range(8)])  # source never offers — probes earn nothing
    with conductor(lambda x: scores, {'a': dry}) as c:
        waits = []
        for _ in range(PROBE_EVERY + 16 + 32):
            c.begin([3, 7])
            c.pending.result(timeout=3)
            _, decision = c.commit((8,), 0.1)
            if decision.probe:
                waits.append(c._probe_wait)
            c.settle((8,), 0.1)
        assert waits == [16, 32, 64]


def test_observe_round_refuses_non_finite_or_negative_elapsed():
    # One NaN poisoned _step_ms/_row_ms forever (the EMAs never recover) and
    # locked _width_cost at the 4.0 clamp; a negative wall bent the learned
    # cost the other way. Both are refused now.
    c = conductor()
    for bad in (float('nan'), float('inf'), -float('inf'), -1.0):
        with pytest.raises(ValueError):
            c.observe_round(bad, 0)
    c.observe_round(10.0, 0)
    c.observe_round(40.0, 3)
    assert c._step_ms == 10.0 and 0 < c.policy._width_cost <= 4.0
