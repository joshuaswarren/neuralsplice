"""The conductor steers proposals and scheduling only; its decisions can never move the commit."""

import sys
from pathlib import Path
from threading import Event

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tier2-ane'))
from tier2_ane.conductor import (  # noqa: E402
    BUDGETS, DEFAULT, Conductor, Policy, PROBE_EVERY, PROBE_WIDTH, WIDTHS, row_entropy,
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


def conductor(project=None, sources=None):
    policy = Policy(PROMPT)
    return Conductor(policy, project or policy.cpu, sources)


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
