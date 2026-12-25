"""A reused drafter costs no training or load, and never changes a committed token."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tier2-ane'))
from tier2_ane.branch_cache import MAX_EXACT_ENDS, BranchCache  # noqa: E402
from tier2_ane.branch_mlp import BranchMLP  # noqa: E402
from tier2_ane.horizon import WIDTH, verified  # noqa: E402

PROMPT = [*range(11, 19), 7, 8, 9, 41, 42, 43, 44, 3, 7, 8, 9]
LONG = [i % 7 for i in range(3 * WIDTH)]


class Device:
    """Stands in for the ANE: records which nets are loaded."""

    def __init__(self):
        self.open, self.loads = [], 0

    @contextmanager
    def load(self, net):
        self.loads += 1
        self.open.append(net)
        try:
            yield net
        finally:
            self.open.remove(net)


@pytest.fixture
def device():
    return Device()


@pytest.fixture
def stub_training(monkeypatch):
    """For tests about reuse, not about the weights."""
    monkeypatch.setattr('tier2_ane.branch_cache.BranchMLP',
                        lambda prompt, width: SimpleNamespace(prompt=tuple(prompt), width=width))


def bits(net):
    return [w.view(np.uint32) for w in net.weights]


def test_an_exact_hit_has_the_weights_a_retrain_would_give(device):
    with BranchCache(device.load, 3) as cache:
        first = cache.get(PROMPT)
        again = cache.get(list(PROMPT))
        assert (first.hit, again.hit, again.stale) == ('miss', 'exact', 0)
        assert (again.train_ms, again.load_ms) == (0, 0) and device.loads == 1
        for cached, retrained in zip(bits(again.net), bits(BranchMLP(PROMPT, 3)), strict=True):
            np.testing.assert_array_equal(cached, retrained)


def test_a_reused_net_changes_proposals_but_not_the_committed_stream(device):
    target = [41, 42, 43, 44, 3, 7, 8, 9, 60, 61, 41, 42, 43, 44, 3]  # 60 and 61 are new to every net

    def decode(net):
        history, draft, out, offered = [*PROMPT, 5, 9], (), [], 0
        while len(out) < len(target):
            rows = target[len(out):len(out) + len(draft) + 1]
            draft = draft[:len(rows) - 1]
            committed = verified(draft, rows)
            offered += len(draft)
            suffix = tuple(history[-3:])
            history += committed
            out += committed
            draft = ()
            if net and committed[0] in net.index:
                draft = net.pick(net.cpu(net.inputs(suffix, committed[0])), committed, 3)
        return out, offered

    with BranchCache(device.load, 3) as cache:
        cache.get(PROMPT)
        reused = cache.get([*PROMPT, 5, 9])
        assert (reused.hit, reused.stale) == ('prefix', 2) and device.loads == 1
        out, offered = decode(reused.net)
    assert offered > 0
    assert out == decode(None)[0] == target


@pytest.mark.parametrize(('prompt', 'hit'), [
    (LONG + [9] * 4, 'prefix'),
    (LONG + [9] * 5, 'miss'),            # too many tokens the net has not seen
    (LONG[:-1] + [9] * 3, 'miss'),       # the training window itself was edited
    (LONG[:-1], 'miss'),                 # shorter than the prompt it was trained on
    ([9] * 5 + LONG[5:] + [9], 'prefix'),  # an edit before the window cannot have shaped the net
])
def test_only_a_short_extension_of_the_training_window_is_reused(device, stub_training, prompt, hit):
    with BranchCache(device.load, 3, max_stale=4) as cache:
        cache.get(LONG)
        assert cache.get(prompt).hit == hit


def test_staleness_counts_from_training_not_from_the_last_turn(device, stub_training):
    with BranchCache(device.load, 3, max_stale=4) as cache:
        hits = [cache.get(PROMPT + [1] * n).hit for n in (0, 2, 4, 6, 8)]
    assert hits == ['miss', 'prefix', 'prefix', 'miss', 'prefix']


def test_an_exact_hit_at_a_new_length_can_be_extended(device, stub_training):
    longer = [9] * WIDTH + LONG
    with BranchCache(device.load, 3, max_stale=4) as cache:
        hits = [cache.get(p).hit for p in (LONG, longer, [*longer, 9])]
    assert hits == ['miss', 'exact', 'prefix']


def test_shared_window_keeps_both_conversations_ready_to_extend(device, stub_training):
    longer = [9] * WIDTH + LONG
    with BranchCache(device.load, 3, max_stale=4) as cache:
        first = cache.get(LONG)
        assert cache.get(longer).hit == 'exact'
        for prompt in (LONG, longer, LONG):
            extension = cache.get([*prompt, 9])
            assert (extension.hit, extension.stale, extension.project) == ('prefix', 1, first.project)
        assert device.loads == 1


def test_only_recent_exact_anchors_are_kept_for_each_loaded_model(device, stub_training):
    prompts = [[9] * (WIDTH * i) + LONG for i in range(MAX_EXACT_ENDS + 1)]
    with BranchCache(device.load, 3, max_stale=4) as cache:
        for prompt in prompts:
            cache.get(prompt)
        assert device.loads == 1
        for prompt in prompts[1:]:
            assert cache.get([*prompt, 9]).hit == 'prefix'
        assert cache.get([*prompts[0], 9]).hit == 'miss'


@pytest.mark.parametrize('extend_first', [True, False])
def test_exact_hits_at_other_lengths_do_not_forget_an_earlier_anchor(device, stub_training, extend_first):
    longer = [99] * WIDTH + LONG  # different history, identical training window
    with BranchCache(device.load, 3, max_stale=4) as cache:
        original = cache.get(LONG)
        same = cache.get(longer)
        assert same.hit == 'exact' and same.project is original.project
        if not extend_first:
            assert cache.get(LONG).hit == 'exact'  # revisit the shorter prompt
        prompt = LONG if extend_first else longer
        hit = cache.get([*prompt, 99, 98])
        assert (hit.hit, hit.stale, hit.train_ms, hit.load_ms) == ('prefix', 2, 0, 0)
        assert hit.project is original.project and device.loads == 1


def test_anchor_history_is_bounded_and_exact_hits_refresh_it(device, stub_training):
    def prompt(i):
        return [99] * (8 * i) + LONG  # no two anchors within the staleness bound

    with BranchCache(device.load, 3, max_stale=4) as cache:
        for i in range(MAX_EXACT_ENDS):
            cache.get(prompt(i))
        cache.get(prompt(0))  # the recently revisited anchor survives the next exact hit
        assert cache.get(prompt(MAX_EXACT_ENDS)).hit == 'exact'
        assert cache.get([*prompt(0), 99]).hit == 'prefix'
        assert device.loads == 1
        assert cache.get([*prompt(1), 99]).hit == 'miss'
        assert device.loads == 2


def test_the_freshest_matching_net_wins(device, stub_training):
    with BranchCache(device.load, 3, max_stale=0) as cache:
        cache.get(PROMPT)
        assert cache.get([*PROMPT, 1]).hit == 'miss'  # zero allows only exact reuse
        cache.max_stale = 4
        assert cache.get([*PROMPT, 1, 1]).stale == 1


def test_the_least_recently_used_model_is_closed_before_the_next_loads(device, stub_training):
    a, b, c = [1, 2, 3], [4, 5, 6], [7, 8, 9]
    with BranchCache(device.load, 3, limit=2) as cache:
        for prompt in (a, b, a, c):
            cache.get(prompt)
            assert len(device.open) <= 2
        assert [net.prompt for net in device.open] == [tuple(a), tuple(c)]
        assert cache.get(b).hit == 'miss'
    assert device.open == []


def test_a_failed_load_is_not_cached(device, stub_training):
    @contextmanager
    def broken(net):
        raise RuntimeError('compile failed')
        yield

    with BranchCache(broken, 3) as cache:
        with pytest.raises(RuntimeError, match='compile failed'):
            cache.get(PROMPT)
        cache.load = device.load
        assert cache.get(PROMPT).hit == 'miss'


def test_every_model_is_closed_when_one_fails_to_close(stub_training):
    closed = []

    @contextmanager
    def load(net):
        try:
            yield
        finally:
            closed.append(net.prompt)
            if net.prompt == (1, 2, 3):
                raise RuntimeError('close failed')

    with pytest.raises(RuntimeError, match='close failed'), BranchCache(load, 3) as cache:
        cache.get([1, 2, 3])
        cache.get([4, 5, 6])
    assert sorted(closed) == [(1, 2, 3), (4, 5, 6)]


def test_decode_failure_is_delivered_to_the_loaded_drafter_context(stub_training):
    seen = []

    @contextmanager
    def load(net):
        try:
            yield net
        except RuntimeError as error:
            seen.append(error)
            raise

    failure = RuntimeError('decode failed while using a cached drafter')
    cache = BranchCache(load, 3)
    with pytest.raises(RuntimeError) as caught, cache:
        assert cache.get(PROMPT).hit == 'miss'
        assert cache.get(PROMPT).hit == 'exact'
        raise failure
    assert caught.value is failure and seen == [failure] and not cache.entries


@pytest.mark.parametrize('options', [
    {'limit': 0}, {'limit': 1.5}, {'limit': float('inf')}, {'limit': float('nan')}, {'limit': True},
    {'max_stale': -1}, {'max_stale': 1.5}, {'max_stale': float('inf')}, {'max_stale': float('nan')},
])
def test_bad_bounds_are_rejected(options):
    with pytest.raises(ValueError, match='expected room'):
        BranchCache(None, 3, **options)


def test_the_benchmark_reuses_the_net_for_a_second_turn(device, capsys):
    from horizon_bench import turns

    seen = []

    def decode_turn(prompt, mlp):
        seen.append((prompt, mlp[0]))
        return [60, 61]

    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: [70])
    with BranchCache(device.load, 3) as cache:
        turns(PROMPT, tokenizer, SimpleNamespace(then='next'), cache, decode_turn)
    assert [prompt for prompt, _ in seen] == [PROMPT, [*PROMPT, 60, 61, 70]]
    assert seen[0][1] is seen[1][1] and device.loads == 1
    first, second = map(json.loads, capsys.readouterr().out.splitlines())
    assert (first['hit'], second['hit'], second['stale']) == ('miss', 'prefix', 3)
    assert second['train_ms'] == second['load_ms'] == 0 < first['train_ms']
