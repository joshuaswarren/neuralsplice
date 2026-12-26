"""Tests for layersplice/kv_slab.py: lease invariants, coalescing, named
refusals, and parity with the naive scan allocator's observable state."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "layer-splice"))
import layersplice.kv_slab as ks


def test_single_run_lifecycle():
    slab = ks.KVSlab(16)
    assert slab.free_blocks() == 16
    lease = slab.alloc(16)
    assert lease.start == 0 and slab.free_blocks() == 0
    with pytest.raises(ks.SlabExhausted):
        slab.alloc(1)
    lease.release()
    assert slab.free_blocks() == 16
    assert slab.free_runs() == [(0, 16)]


def test_split_then_merge_roundtrip():
    slab = ks.KVSlab(32)
    a = slab.alloc(8)
    b = slab.alloc(8)
    assert (a.start, b.start) == (0, 8)
    assert slab.free_runs() == [(16, 16)]
    a.release()
    assert slab.free_runs() == [(0, 8), (16, 16)]
    b.release()          # coalesces with both neighbors into one run
    assert slab.free_runs() == [(0, 32)]
    assert slab.free_blocks() == 32


def test_best_fit_takes_smallest_sufficient_run():
    slab = ks.KVSlab(64)
    a = slab.alloc(16)
    b = slab.alloc(16)
    c = slab.alloc(32)
    c.release()          # free run [32, 64) of length 32
    a.release()          # free run [0, 16) of length 16
    lease = slab.alloc(8)
    assert lease.start == 0          # the 16-block run splits, not the 32
    assert sorted(slab.free_runs()) == [(8, 8), (32, 32)]


def test_double_release_refused():
    slab = ks.KVSlab(8)
    lease = slab.alloc(4)
    lease.release()
    with pytest.raises(ks.SlabError, match="released twice"):
        lease.release()


def test_alloc_split_frauds_cannot_double_allocate():
    slab = ks.KVSlab(16)
    a = slab.alloc(16)
    with pytest.raises(ks.SlabExhausted):
        slab.alloc(1)
    a.release()
    lease = slab.alloc(16)
    assert lease.start == 0


def test_bad_arguments_refused():
    with pytest.raises(ValueError, match="positive whole number"):
        ks.KVSlab(0)
    slab = ks.KVSlab(4)
    with pytest.raises(ValueError, match="positive whole number"):
        slab.alloc(0)


def test_workload_preserves_capacity_under_churn():
    import random
    rng = random.Random(42)
    slab = ks.KVSlab(512)
    live = []
    for step in range(2000):
        if live and rng.random() < 0.55:
            lease = live.pop(rng.randrange(len(live)))
            lease.release()
        elif live or rng.random() < 0.9:
            want = rng.randint(1, 24)
            try:
                live.append(slab.alloc(want))
            except ks.SlabExhausted:
                pass
        assert slab.live_blocks_consistent()
        assert 0 <= slab.free_blocks() <= 512
        for start, length in slab.free_runs():
            end = start + length
            assert end not in slab._free_by_start   # no adjacent uncoalesced runs
    for lease in live:
        lease.release()
    assert slab.free_runs() == [(0, 512)]


def test_parity_with_naive_allocator_state():
    """Same seeded workload against the naive scan allocator: both must end
    with the same free-block total and the same set of live starts."""
    import random

    class Naive:
        def __init__(self, n):
            self.free = [(0, n)]
            self.live = {}

        def alloc(self, length):
            for i, (start, run_len) in enumerate(self.free):
                if run_len >= length:
                    self.free.pop(i)
                    if run_len > length:
                        self.free.insert(i, (start + length, run_len - length))
                    self.live[start] = length
                    return start
            raise ks.SlabExhausted("no fit")

        def live_items(self):
            return self.live.items()

        def free_run(self, start, length):
            del self.live[start]
            runs = sorted(self.free + [(start, length)])
            merged = []
            for run_start, run_len in runs:
                if merged and merged[-1][0] + merged[-1][1] == run_start:
                    merged[-1] = (merged[-1][0], merged[-1][1] + run_len)
                else:
                    merged.append((run_start, run_len))
            self.free = merged

    rng_a = random.Random(99)
    rng_b = random.Random(99)
    slab = ks.KVSlab(256)
    naive = Naive(256)
    live_a, live_b = [], []
    for _ in range(1500):
        for rng, live, is_slab in ((rng_a, live_a, True), (rng_b, live_b, False)):
            if live and rng.random() < 0.5:
                lease = live.pop(rng.randrange(len(live)))
                if is_slab:
                    lease.release()
                else:
                    naive.free_run(lease[0], lease[1])
            elif rng.random() < 0.8:
                want = rng.randint(1, 12)
                try:
                    if is_slab:
                        live_a.append(slab.alloc(want))
                    else:
                        live_b.append((naive.alloc(want), want))
                except ks.SlabExhausted:
                    pass
    assert slab.free_blocks() == sum(r[1] for r in naive.free)
    assert sorted(slab.live_runs.items()) == sorted(naive.live.items())
