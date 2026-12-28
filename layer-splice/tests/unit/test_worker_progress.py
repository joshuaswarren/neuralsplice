"""The prompt progress that the door's deadline waits for (ABI.md §2, offset 56), from the real worker on a tiny model.
Skipped where ls-worker-llamacpp is not built, which includes CI."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tiny_recurrent as tiny

OFF_PROGRESS = 56


@pytest.fixture
def worker(tmp_path):
    tiny.need_worker()
    with tiny.Worker(tmp_path, LS_LCP="0") as w:
        yield w


def progress(worker) -> int:
    return worker.r._v.u32(OFF_PROGRESS)


def test_every_prompt_batch_before_the_reply_is_reported_and_decode_reports_nothing(worker):
    assert progress(worker) == 0
    token = worker.ask(tiny.prompt(8192))[0]
    assert worker.batches() == [2048, 2048, 2048, 1532, 512, 4]
    assert progress(worker) == 5  # the reply itself says that the last one is done
    worker.decode(token, 4)
    assert progress(worker) == 5
    worker.send([tiny.ALL], tiny.RESET | tiny.COMMIT)
    worker.ask(tiny.prompt(3))
    assert progress(worker) == 5  # one batch, nothing to report


def test_a_rewind_that_reads_the_prompt_again_reports_it(worker):
    """A trim behind the last snapshot replays from row 0. On a long prompt that takes as long as reading it did."""
    out = worker.decode(worker.ask(tiny.prompt(8192))[0], 3)
    worker.send([1], tiny.COMMIT)  # resolved from the snapshot at the prompt's end
    worker.ask([out[2]])
    worker.batches()
    before = progress(worker)
    worker.send([2], tiny.COMMIT)  # behind it
    assert worker.ask([out[1]])[0] == out[2]
    replayed = worker.batches()
    assert replayed[:6] == [2048, 2048, 2048, 1532, 512, 4]
    assert progress(worker) - before >= 6
