"""The batches that the real ls-worker-llamacpp cuts a recurrent model's prompt into, on a tiny model.
test_prompt_cuts.py checks the arithmetic; this checks the worker that uses it. Skipped where the worker is not
built, which includes CI."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tiny_recurrent as tiny

IDS = tiny.prompt(8192)
ORDINARY = [2048, 2048, 2048, 1532, 512, 4]


@pytest.fixture(params=["0", "1"], ids=["cold", "prefix-reuse"])
def worker(tmp_path, request):
    tiny.need_worker()
    with tiny.Worker(tmp_path, LS_LCP=request.param) as w:
        yield w


def seed(worker, root: int, total: int = len(IDS)) -> list[int]:
    """What the door sends for a rooted request: the reset with the whole length, the root, and the snapshot."""
    worker.send([tiny.ALL, total], tiny.RESET | tiny.COMMIT)
    worker.ask(IDS[:root])
    return worker.ask([0], tiny.SNAP)[:2]


@pytest.mark.parametrize("root", [2048, 4096, 6144])
def test_a_rooted_prompt_is_read_in_the_batches_of_an_ordinary_one(worker, root):
    assert seed(worker, root) == [0, root]
    token = worker.ask(IDS[root:])[0]
    assert worker.batches() == ORDINARY
    answer = worker.decode(token, 6)
    worker.batches()

    assert worker.ask([0], tiny.RESTORE)[:2] == [0, root]
    assert worker.decode(worker.ask(IDS[root:])[0], 6) == answer
    assert worker.batches()[:-6] == ORDINARY[root // 2048:]


def test_a_root_the_worker_could_not_park_still_leads_into_its_suffix(tmp_path):
    tiny.need_worker()
    with tiny.Worker(tmp_path, LS_LCP="0", LS_ROOT_MAX_BYTES="1") as w:
        assert seed(w, 4096) == [2, 4096]
        w.ask(IDS[4096:])
        assert w.batches() == ORDINARY


def test_the_announced_length_serves_one_prompt_only(worker):
    seed(worker, 4096)
    worker.ask(IDS[4096:])
    worker.batches()
    worker.send([tiny.ALL], tiny.RESET | tiny.COMMIT)  # an ordinary request, shorter than the announced one
    worker.ask(tiny.prompt(3000, seed=2))
    assert worker.batches() == [2048, 436, 512, 4]


def rewind_past_the_snapshot(worker, token: int) -> list[int]:
    """The batches of a rewind behind the prompt's end, given the prompt's first token: a replay from row 0."""
    out = worker.decode(token, 3)
    worker.send([1], tiny.COMMIT)  # resolved from the snapshot at the prompt's end
    worker.ask([out[2]])
    worker.batches()
    worker.send([2], tiny.COMMIT)
    assert worker.ask([out[1]])[0] == out[2]
    return worker.batches()[:-2]


def test_a_longer_turn_reuses_only_compatible_batches_and_rewinds_like_a_fresh_prompt(tmp_path):
    tiny.need_worker()
    extended = IDS + tiny.prompt(32, seed=3)
    with tiny.Worker(tmp_path, LS_LCP="1") as w:
        w.ask(IDS)
        assert w.batches() == ORDINARY
        w.send([tiny.ALL], tiny.RESET | tiny.COMMIT)
        token = w.ask(extended)[0]
        # Reuse the three full batches, not the prior prompt's short tail.
        assert w.batches() == [1564, 512, 4]
        assert rewind_past_the_snapshot(w, token) == [2048, 2048, 2048, 1564, 512, 4]
    with tiny.Worker(tmp_path, LS_LCP="0") as fresh:
        assert fresh.ask(extended)[0] == token
        assert fresh.batches() == [2048, 2048, 2048, 1564, 512, 4]


def test_a_rewind_repeats_the_batches_of_the_prompt_read_after_a_restored_root(tmp_path):
    tiny.need_worker()
    with tiny.Worker(tmp_path, LS_LCP="0") as w:
        assert seed(w, 4095) == [0, 4095]
        root = w.batches()
        w.decode(w.ask(IDS[4095:])[0], 3)
        w.batches()
        assert w.ask([0], tiny.RESTORE)[:2] == [0, 4095]
        token = w.ask(tiny.prompt(3000, seed=2))[0]  # another prompt on the same root
        read = root + w.batches()
        assert read == [2048, 2047, 2048, 436, 512, 4]
        assert rewind_past_the_snapshot(w, token) == read


@pytest.mark.parametrize("root", [None, 4096, 4095, 7000])
def test_a_rewind_reads_the_prompt_again_in_the_batches_it_was_first_read_in(tmp_path, root):
    """Batch shape changes greedy IDs. A root off a batch boundary adds a cut, and the replay must make it too."""
    tiny.need_worker()
    with tiny.Worker(tmp_path, LS_LCP="0") as w:
        if root:
            seed(w, root)
        token = w.ask(IDS[root or 0:])[0]
        read = w.batches()
        assert rewind_past_the_snapshot(w, token) == read
        # The root must not cut the next, ordinary prompt.
        w.send([tiny.ALL], tiny.RESET | tiny.COMMIT)
        assert rewind_past_the_snapshot(w, w.ask(IDS)[0]) == ORDINARY
