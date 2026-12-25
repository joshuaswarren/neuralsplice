"""Real BranchMLP training and cache ownership against a CPU-only device double."""
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tier2-ane'))
from tier2_ane.branch_cache import BranchCache  # noqa: E402


class Device:
    def __init__(self, refuse=()):
        self.open, self.closed, self.loads = [], [], 0
        self.refuse = set(refuse)

    @contextmanager
    def load(self, net):
        self.loads += 1
        if net.ids in self.refuse:
            raise RuntimeError('device refused the net')
        self.open.append(net)
        try:
            yield net.cpu
        finally:
            self.open.remove(net)
            self.closed.append(net)


def test_cache_requires_active_ownership_and_reopens_empty():
    device = Device()
    cache = BranchCache(device.load, 3)
    with pytest.raises(RuntimeError, match='open BranchCache'):
        cache.get([1, 2, 3, 4])
    assert not device.open and device.loads == 0
    with cache:
        first = cache.get([1, 2, 3, 4])
        with pytest.raises(RuntimeError, match='already open'):
            with cache:
                pytest.fail('a nested context must not close its outer owner')
        assert device.open == [first.net]
    assert device.closed == [first.net] and device.loads == 1
    with pytest.raises(RuntimeError, match='open BranchCache'):
        cache.get([4, 3, 2, 1])
    assert not device.open and device.loads == 1
    with cache:
        fresh = cache.get([1, 2, 3, 4])
        assert fresh.hit == 'miss' and fresh.net is not first.net
    assert not device.open and device.closed == [first.net, fresh.net]


def test_training_fault_does_not_evict_the_loaded_drafter():
    device = Device()
    prompt = [1, 2, 3, 4]
    with BranchCache(device.load, 3, limit=1) as cache:
        first = cache.get(prompt)
        with pytest.raises(ValueError):  # an empty window cannot train
            cache.get([])
        assert device.open == [first.net]
        retry = cache.get(prompt)
        assert retry.hit == 'exact' and retry.net is first.net and device.loads == 1
    assert not device.open and device.closed == [first.net]


def test_refused_load_leaves_only_the_survivor_open_and_can_retry():
    rejected = (11, 12, 13, 14, 15)
    device = Device(refuse={rejected})
    with BranchCache(device.load, 3, limit=2) as cache:
        a = cache.get([1, 2, 3, 4])
        b = cache.get([5, 6, 7, 8])
        with pytest.raises(RuntimeError, match='device refused'):
            cache.get(rejected)
        assert device.open == [b.net] and device.closed == [a.net]
        device.refuse.clear()
        retry = cache.get(rejected)
        assert retry.hit == 'miss' and device.open == [b.net, retry.net]
    assert not device.open and set(device.closed) == {a.net, b.net, retry.net}
    assert len(device.closed) == 3
