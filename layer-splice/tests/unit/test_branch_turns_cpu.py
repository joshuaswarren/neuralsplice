"""Two verified turns through the real BranchCache and branch worker, without an ANE."""
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tier2-ane"))

from horizon_bench import turns  # noqa: E402
from tier2_ane.branch_cache import BranchCache  # noqa: E402
from tier2_ane.branch_mlp import BranchWorker  # noqa: E402
from tier2_ane.horizon import verified  # noqa: E402

PROMPT = [1, 2, 3, 5] * 6
REPLY = (5, 6)
SECOND = [*PROMPT, *REPLY, 7]


class MockDevice:
    def __init__(self, fault=None):
        self.fault = fault
        self.live = None
        self.loaded = []
        self.projected = []
        self.released = []
        self.closed = []

    @contextmanager
    def load(self, net):
        assert self.live is None
        self.loaded.append(net)
        self.live = net

        @contextmanager
        def project(suffix):
            assert self.live is net
            self.projected.append(net)
            try:
                scores = net.cpu(net.inputs(suffix))
                if self.fault == "projection" and len(self.projected) == 2:
                    scores[:] = float("nan")
                yield scores
            finally:
                self.released.append(net)

        try:
            yield project
        finally:
            assert self.projected == self.released
            self.closed.append(net)
            self.live = None


def run_turns(device, max_stale, fault=None):
    decoded = []

    def tokenize(text, *, add_special_tokens):
        assert text == "next" and not add_special_tokens
        if fault == "tokenizer":
            raise RuntimeError("could not encode follow-up")
        return [7]

    def decode(ids, model):
        net, project = model
        decoded.append(list(ids))
        # The second proposal is rejected: the next turn must use the
        # committed correction, not the candidate token.
        reply = verified((5, 999), (5, 6, 999))
        assert reply == REPLY
        with BranchWorker(net, "mlp_ane", project, audit=True) as worker:
            ticket = worker.start(ids)
            worker.finish(ticket, reply, limit=2)
        return reply

    with BranchCache(device.load, 2, limit=1, max_stale=max_stale) as cache:
        turns(PROMPT, SimpleNamespace(encode=tokenize), SimpleNamespace(then="next"), cache, decode)
    return decoded


@pytest.mark.parametrize("max_stale,hit,stale,loads", [
    (3, "prefix", 3, 1), (2, "miss", 0, 2),
])
def test_two_turns_keep_only_verified_tokens_and_obey_staleness(max_stale, hit, stale, loads, capsys):
    device = MockDevice()
    assert run_turns(device, max_stale) == [PROMPT, SECOND]
    first, second = (json.loads(line) for line in capsys.readouterr().out.splitlines())
    assert first["hit"] == "miss"
    assert (second["hit"], second["stale"]) == (hit, stale)
    assert len(device.loaded) == loads
    assert device.projected == [device.loaded[0], device.loaded[-1]]
    assert device.closed == device.loaded and device.live is None
    if hit == "prefix":
        assert (second["train_ms"], second["load_ms"]) == (0.0, 0.0)


@pytest.mark.parametrize("fault,error,match,projects", [
    ("tokenizer", RuntimeError, "could not encode follow-up", 1),
    ("projection", ValueError, "non-finite branch scores", 2),
])
def test_turn_failure_releases_the_cached_projector(fault, error, match, projects):
    device = MockDevice(fault)
    with pytest.raises(error, match=match):
        run_turns(device, 3, fault)
    assert len(device.loaded) == 1 and len(device.projected) == projects
    assert device.projected == device.released
    assert device.closed == device.loaded and device.live is None
