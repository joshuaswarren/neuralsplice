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


@pytest.mark.parametrize("bad", [0, -1, True, False, 1.0])
def test_bad_arguments_refused(bad):
    with pytest.raises(ValueError, match="positive whole number"):
        ks.KVSlab(bad)
    slab = ks.KVSlab(4)
    with pytest.raises(ValueError, match="positive whole number"):
        slab.alloc(bad)
    assert slab.free_runs() == [(0, 4)]


def test_neighbor_removal_preserves_fifo_and_the_sorted_size_index():
    slab = ks.KVSlab(16)
    leases = [slab.alloc(2) for _ in range(8)]
    for i in (4, 0, 2, 6):
        leases[i].release()
    assert slab._lens_sorted == [2]
    assert list(slab._free_by_len[2]) == [8, 0, 4, 12]

    leases[3].release()  # removes starts 4 and 8 from the same size bucket
    assert slab._lens_sorted == [2, 6]
    assert list(slab._free_by_len[2]) == [0, 12]
    assert slab.alloc(2).start == 0
    assert slab._lens_sorted == [2, 6]
    assert slab.alloc(2).start == 12
    assert slab._lens_sorted == [6]

    assert slab.alloc(3).start == 4  # drop length 6 and insert its length-3 remainder
    assert slab._lens_sorted == [3]
    assert slab.live_blocks_consistent()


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


def test_seeded_trace_matches_list_based_fifo_best_fit():
    """Check policy and state after every operation against an independent scan."""
    import random

    class Reference:
        def __init__(self, n):
            self.free = [(0, n)]  # insertion order across all sizes

        def alloc(self, length):
            fits = [(i, start, size) for i, (start, size) in enumerate(self.free) if size >= length]
            if not fits:
                raise ks.SlabExhausted("no fit")
            i, start, size = min(fits, key=lambda run: run[2])
            self.free.pop(i)
            if size > length:
                self.free.append((start + length, size - length))
            return start

        def release(self, start, length):
            lo, hi = start, start + length
            rest = []
            for at, size in self.free:
                if at + size == start:
                    lo = at
                elif at == start + length:
                    hi = at + size
                else:
                    rest.append((at, size))
            self.free = rest + [(lo, hi - lo)]

    rng = random.Random(99)
    slab = ks.KVSlab(256)
    reference = Reference(256)
    live = []
    for _ in range(2000):
        if live and rng.random() < 0.48:
            lease = live.pop(rng.randrange(len(live)))
            reference.release(lease.start, lease.length)
            lease.release()
        else:
            length = rng.randint(1, 32)
            try:
                want = reference.alloc(length)
            except ks.SlabExhausted:
                with pytest.raises(ks.SlabExhausted):
                    slab.alloc(length)
            else:
                lease = slab.alloc(length)
                assert (lease.start, lease.length) == (want, length)
                live.append(lease)
        assert slab.free_runs() == sorted(reference.free)
        assert slab.live_runs == {lease.start: lease.length for lease in live}
        assert slab._lens_sorted == sorted({size for _, size in reference.free})
        assert slab.live_blocks_consistent()
