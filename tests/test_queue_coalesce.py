"""Tests for layersplice/queue_coalesce.py: per-key FIFO, the shared
bucket-selection rule, no loss or duplication, and exact drain-sequence
parity with the flat-list baseline under a shared seeded workload."""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "layer-splice"))
import layersplice.queue_coalesce as qc  # noqa: E402

KEYS = [f"class-{i}".encode() for i in range(8)]


def run_workload(queue, rng_seed=5, ticks=400):
    """Identical submit/drain script for both arms; returns all drained items."""
    rng = random.Random(rng_seed)
    counter = 0
    drained_total = []
    for _ in range(ticks):
        arrivals = rng.randint(0, 6)
        for _ in range(arrivals):
            queue.submit(rng.choice(KEYS), counter)
            counter += 1
        drained_total.extend(queue.drain(rng.randint(1, 12)))
    while queue.pending():
        drained_total.extend(queue.drain(64))
    return drained_total, counter


def test_no_loss_no_duplication_fifo_per_key():
    queue = qc.Coalescer()
    drained, submitted = run_workload(queue)
    assert sorted(drained) == list(range(submitted))      # nothing lost or duplicated
    assert queue.pending() == 0


def test_fifo_order_preserved_within_a_key():
    queue = qc.Coalescer()
    per_key_seen = {key: [] for key in KEYS}
    rng = random.Random(9)
    counter = 0
    for _ in range(300):
        for _ in range(rng.randint(0, 4)):
            key = rng.choice(KEYS)
            queue.submit(key, (key, counter))
            counter += 1
        for item in queue.drain(rng.randint(1, 8)):
            per_key_seen[item[0]].append(item[1])
    for key, seen in per_key_seen.items():
        assert seen == sorted(seen)                        # exact per-key FIFO


def test_largest_bucket_rule_with_lowest_key_tiebreak():
    queue = qc.Coalescer()
    for _ in range(3):
        queue.submit(b"bbb", 1)
    for _ in range(5):
        queue.submit(b"aaa", 2)
    for _ in range(5):
        queue.submit(b"ccc", 3)
    batch = queue.drain(64)
    assert len(batch) == 5 and all(item == 2 for item in batch)   # aaa and ccc tie at 5; aaa wins
    batch = queue.drain(64)
    assert batch == [3, 3, 3, 3, 3]                                # ccc(5) beats bbb(3)
    assert queue.drain(64) == [1, 1, 1]


def test_parity_with_flat_baseline_shared_workload():
    coalescer_drained, submitted = run_workload(qc.Coalescer(), rng_seed=17)
    flat_drained, flat_submitted = run_workload(qc.FlatQueue(), rng_seed=17)
    assert submitted == flat_submitted
    assert coalescer_drained == flat_drained              # identical batch sequences


def test_pending_accounting():
    queue = qc.Coalescer()
    queue.submit(b"a", 1)
    queue.submit(b"a", 2)
    queue.submit(b"b", 3)
    assert queue.pending() == 3 and queue.pending_keys() == 2
    queue.drain(2)
    assert queue.pending() == 1 and queue.pending_keys() == 1
    queue.drain(8)
    assert queue.pending() == 0 and queue.pending_keys() == 0


def test_empty_drain_is_empty():
    queue = qc.Coalescer()
    assert queue.drain(4) == []
    flat = qc.FlatQueue()
    assert flat.drain(4) == []


def test_nonpositive_drain_preserves_pending_counts_and_fifo():
    for kind in (qc.Coalescer, qc.FlatQueue):
        queue = kind()
        assert queue.drain(-5) == []
        queue.submit(b"a", 1)
        queue.submit(b"a", 2)
        queue.submit(b"b", 3)
        for limit in (-1, -200, 0):
            assert queue.drain(limit) == []
            assert queue.pending() == 3
            assert queue.pending_keys() == 2
        assert queue.drain(1) == [1]
        assert queue.drain(8) == [2]
        assert queue.drain(8) == [3]
        assert queue.pending() == 0
        assert queue.pending_keys() == 0
